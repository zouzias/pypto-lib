# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3.8 MTP input projection over the next-token embedding and target hidden state."""

from math import gcd

import pypto.language as pl

import out_proj
import rmsnorm
from config import DECODE_BATCH_TILE, QWEN3_8_27B

# model config
C = QWEN3_8_27B.hidden_size

# tiling
ROW_TILE = DECODE_BATCH_TILE
COPY_TILE = 512


def build_kernel(rows: int):
    norm = rmsnorm.build_kernel(tok_tile=ROW_TILE, inline=True)
    # One cube-to-vector slot avoids corrupted projection tiles on A2/A3.
    project = out_proj.build_kernel(
        rows, 2 * C, C, inline=True, m_tile=gcd(rows, 64),
        name="mtp_fc", k_stagger=0, ring_slots=1, cluster_capped=True,
    )

    @pl.jit.inline
    def mtp_projection(
        target_hidden: pl.Tensor[[rows, C], pl.BF16],
        next_embedding: pl.Tensor[[rows, C], pl.BF16],
        hidden_norm_w: pl.Tensor[[C], pl.BF16],
        embedding_norm_w: pl.Tensor[[C], pl.BF16],
        fc_w: pl.Tensor[[C, 2 * C], pl.BF16],
        projected: pl.Tensor[[rows, C], pl.BF16],
    ):
        hidden_normed = pl.create_tensor([rows, C], dtype=pl.BF16)
        embed_normed = pl.create_tensor([rows, C], dtype=pl.BF16)
        norm(target_hidden, hidden_norm_w, hidden_normed)
        norm(next_embedding, embedding_norm_w, embed_normed)

        joined = pl.create_tensor([rows, 2 * C], dtype=pl.BF16)
        tasks = (rows // ROW_TILE) * (C // COPY_TILE)
        blocks = pl.min(tasks, pl.cast(pl.system.available_aiv_count(), pl.INDEX))
        for core in pl.spmd(blocks, name_hint="mtp_fc_input"):
            workers = pl.cast(pl.tile.get_block_num(), pl.INDEX)
            for task in pl.range(core, tasks, workers):
                r0 = task // (C // COPY_TILE) * ROW_TILE
                c0 = task % (C // COPY_TILE) * COPY_TILE
                e = embed_normed[r0 : r0 + ROW_TILE, c0 : c0 + COPY_TILE]
                h = hidden_normed[r0 : r0 + ROW_TILE, c0 : c0 + COPY_TILE]
                joined[r0 : r0 + ROW_TILE, c0 : c0 + COPY_TILE] = e
                joined[r0 : r0 + ROW_TILE, C + c0 : C + c0 + COPY_TILE] = h
        project(joined, fc_w, projected)
        return projected

    return mtp_projection


def golden_projection(tensors):
    import torch

    import reference

    eps = QWEN3_8_27B.rms_norm_eps
    e = reference.rmsnorm(tensors["next_embedding"], tensors["embedding_norm_w"], eps).bfloat16()
    h = reference.rmsnorm(tensors["target_hidden"], tensors["hidden_norm_w"], eps).bfloat16()
    return (torch.cat((e, h), dim=-1).float() @ tensors["fc_w"].float().T).bfloat16()


def projection_specs(rows: int):
    """Deterministic inputs shared by the draft and cache validation cases."""
    import torch

    from golden import TensorSpec

    def draw(shape, seed, scale):
        values = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
        return (values * scale).bfloat16()

    return [
        TensorSpec("target_hidden", [rows, C], torch.bfloat16, init_value=lambda: draw((rows, C), 21, 1.0)),
        TensorSpec("next_embedding", [rows, C], torch.bfloat16, init_value=lambda: draw((rows, C), 22, 1.0)),
        TensorSpec("hidden_norm_w", [C], torch.bfloat16, init_value=lambda: draw((C,), 23, 0.1)),
        TensorSpec("embedding_norm_w", [C], torch.bfloat16, init_value=lambda: draw((C,), 24, 0.1)),
        TensorSpec("fc_w", [C, 2 * C], torch.bfloat16, init_value=lambda: draw((C, 2 * C), 25, 0.01)),
        TensorSpec("norm_in_w", [C], torch.bfloat16, init_value=lambda: draw((C,), 26, 0.1)),
    ]


def rope_tables(positions):
    import torch

    rot = QWEN3_8_27B.rotary_dim
    inv_freq = QWEN3_8_27B.rope_theta ** (-torch.arange(0, rot, 2).float() / rot)
    angles = positions.float()[:, None] * inv_freq[None, :]
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()
