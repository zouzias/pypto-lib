# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Append one Qwen3.8 MTP position per request and produce its draft logits."""

import pypto.language as pl

import decode_layer
import decode_projection
import mtp_projection
import rms_lm_head
from config import DECODE_BATCH_TILE, KV_PAGE_SIZE, QWEN3_8_27B

# model config
C = QWEN3_8_27B.hidden_size
D = QWEN3_8_27B.head_dim
ROT = QWEN3_8_27B.rotary_dim
KV_WIDTH = QWEN3_8_27B.attention_kv_width
ATT_WIDTH = QWEN3_8_27B.attention_q_width
QKV_WIDTH = decode_projection.ATTN_QKV_WIDTH
INTER = QWEN3_8_27B.intermediate_size
VOCAB = QWEN3_8_27B.vocab_size
PAGE = KV_PAGE_SIZE

# tiling
COL_TILE = 512


def build_kernel(batch: int, *, max_pages: int, kv_rows: int, splits: int | None = None):
    """Build the full MTP-1 step at the padded batch and resident cache size."""
    if batch < 1:
        raise ValueError("MTP decode batch must be positive")
    m = decode_projection.padded_batch(batch)
    decode_projection.check_batch(m)
    if max_pages < 1 or kv_rows < max_pages * PAGE or kv_rows % PAGE:
        raise ValueError("MTP cache extents must accommodate the block table")

    project = mtp_projection.build_kernel(m)
    layer = decode_layer.build_attn_kernel(m, max_pages, splits=splits, inline=True)
    head = rms_lm_head.build_kernel(inline=True)

    @pl.jit
    def qwen3_decode_mtp(
        target_hidden: pl.Tensor[[m, C], pl.BF16],
        next_embedding: pl.Tensor[[m, C], pl.BF16],
        hidden_norm_w: pl.Tensor[[C], pl.BF16],
        embedding_norm_w: pl.Tensor[[C], pl.BF16],
        fc_w: pl.Tensor[[C, 2 * C], pl.BF16],
        norm_in_w: pl.Tensor[[C], pl.BF16],
        norm_post_w: pl.Tensor[[C], pl.BF16],
        w_qkv: pl.Tensor[[QKV_WIDTH, C], pl.INT8],
        w_qkv_scale: pl.Tensor[[QKV_WIDTH], pl.FP32],
        q_norm_w: pl.Tensor[[D], pl.BF16],
        k_norm_w: pl.Tensor[[D], pl.BF16],
        rope_cos: pl.Tensor[[m, ROT], pl.FP32],
        rope_sin: pl.Tensor[[m, ROT], pl.FP32],
        block_table: pl.Tensor[[m, max_pages], pl.INT32],
        seq_lens: pl.Tensor[[m], pl.INT32],
        tail_mask: pl.Tensor[[PAGE + 1, PAGE], pl.FP32],
        w_out: pl.Tensor[[C, ATT_WIDTH], pl.INT8],
        w_out_scale: pl.Tensor[[C], pl.FP32],
        w_gate: pl.Tensor[[INTER, C], pl.INT8],
        w_gate_scale: pl.Tensor[[INTER], pl.FP32],
        w_up: pl.Tensor[[INTER, C], pl.INT8],
        w_up_scale: pl.Tensor[[INTER], pl.FP32],
        w_down: pl.Tensor[[C, INTER], pl.INT8],
        w_down_scale: pl.Tensor[[C], pl.FP32],
        final_norm_w: pl.Tensor[[C], pl.BF16],
        lm_w: pl.Tensor[[VOCAB, C], pl.BF16],
        k_pages: pl.InOut[pl.Tensor[[kv_rows, KV_WIDTH], pl.BF16]],
        v_pages: pl.InOut[pl.Tensor[[kv_rows, KV_WIDTH], pl.BF16]],
        logits: pl.Out[pl.Tensor[[m, VOCAB], pl.FP32]],
    ):
        projected = pl.create_tensor([m, C], dtype=pl.BF16)
        project(target_hidden, next_embedding, hidden_norm_w, embedding_norm_w, fc_w, projected)

        zero_residual = pl.create_tensor([m, C], dtype=pl.FP32)
        tasks = m // DECODE_BATCH_TILE * (C // COL_TILE)
        blocks = pl.min(tasks, pl.cast(pl.system.available_aiv_count(), pl.INDEX))
        for core in pl.spmd(blocks, name_hint="mtp_residual_zero"):
            workers = pl.cast(pl.tile.get_block_num(), pl.INDEX)
            for task in pl.range(core, tasks, workers):
                r0 = task // (C // COL_TILE) * DECODE_BATCH_TILE
                c0 = task % (C // COL_TILE) * COL_TILE
                zero = pl.full([DECODE_BATCH_TILE, COL_TILE], dtype=pl.FP32, value=0.0)
                zero_residual[r0 : r0 + DECODE_BATCH_TILE, c0 : c0 + COL_TILE] = zero

        residual = pl.create_tensor([m, C], dtype=pl.FP32)
        mlp = pl.create_tensor([m, C], dtype=pl.BF16)
        layer(
            zero_residual, projected,
            norm_in_w, norm_post_w,
            w_qkv, w_qkv_scale, q_norm_w, k_norm_w,
            rope_cos, rope_sin, block_table, seq_lens, tail_mask,
            w_out, w_out_scale, w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale,
            k_pages, v_pages, residual, mlp,
        )
        head(residual, mlp, final_norm_w, lm_w, logits, batch)
        return k_pages, v_pages, logits

    return qwen3_decode_mtp


def build_l3_kernel(batch: int, *, max_pages: int, kv_rows: int, splits: int | None = None):
    """Build the serving HOST entry over device-resident MTP buffers."""
    m = decode_projection.padded_batch(batch)
    kernel = build_kernel(batch, max_pages=max_pages, kv_rows=kv_rows, splits=splits)

    @pl.jit.host
    def l3_decode_mtp(
        target_hidden: pl.Tensor[[m, C], pl.BF16],
        next_embedding: pl.Tensor[[m, C], pl.BF16],
        hidden_norm_w: pl.Tensor[[C], pl.BF16],
        embedding_norm_w: pl.Tensor[[C], pl.BF16],
        fc_w: pl.Tensor[[C, 2 * C], pl.BF16],
        norm_in_w: pl.Tensor[[C], pl.BF16],
        norm_post_w: pl.Tensor[[C], pl.BF16],
        w_qkv: pl.Tensor[[QKV_WIDTH, C], pl.INT8],
        w_qkv_scale: pl.Tensor[[QKV_WIDTH], pl.FP32],
        q_norm_w: pl.Tensor[[D], pl.BF16],
        k_norm_w: pl.Tensor[[D], pl.BF16],
        rope_cos: pl.Tensor[[m, ROT], pl.FP32],
        rope_sin: pl.Tensor[[m, ROT], pl.FP32],
        block_table: pl.Tensor[[m, max_pages], pl.INT32],
        seq_lens: pl.Tensor[[m], pl.INT32],
        tail_mask: pl.Tensor[[PAGE + 1, PAGE], pl.FP32],
        w_out: pl.Tensor[[C, ATT_WIDTH], pl.INT8],
        w_out_scale: pl.Tensor[[C], pl.FP32],
        w_gate: pl.Tensor[[INTER, C], pl.INT8],
        w_gate_scale: pl.Tensor[[INTER], pl.FP32],
        w_up: pl.Tensor[[INTER, C], pl.INT8],
        w_up_scale: pl.Tensor[[INTER], pl.FP32],
        w_down: pl.Tensor[[C, INTER], pl.INT8],
        w_down_scale: pl.Tensor[[C], pl.FP32],
        final_norm_w: pl.Tensor[[C], pl.BF16],
        lm_w: pl.Tensor[[VOCAB, C], pl.BF16],
        k_pages: pl.InOut[pl.Tensor[[kv_rows, KV_WIDTH], pl.BF16]],
        v_pages: pl.InOut[pl.Tensor[[kv_rows, KV_WIDTH], pl.BF16]],
        logits: pl.Out[pl.Tensor[[m, VOCAB], pl.FP32]],
    ):
        return kernel(
            target_hidden, next_embedding, hidden_norm_w, embedding_norm_w, fc_w,
            norm_in_w, norm_post_w, w_qkv, w_qkv_scale, q_norm_w, k_norm_w,
            rope_cos, rope_sin, block_table, seq_lens, tail_mask,
            w_out, w_out_scale, w_gate, w_gate_scale, w_up, w_up_scale, w_down, w_down_scale,
            final_norm_w, lm_w,
            k_pages, v_pages, logits,
        )

    return l3_decode_mtp


def build_tensor_specs():
    import torch

    import decode_attention
    from golden import TensorSpec

    m = DECODE_BATCH_TILE
    lengths = torch.zeros(m, dtype=torch.int32)
    lengths[:2] = torch.tensor([PAGE + 1, 19], dtype=torch.int32)
    table = torch.full((m, 2), -1, dtype=torch.int32)
    table[:2] = torch.tensor([[2, 0], [1, 3]], dtype=torch.int32)
    cos, sin = mtp_projection.rope_tables(lengths)

    def rng(seed):
        return torch.Generator().manual_seed(seed)

    def int8_weight(shape, seed):
        return torch.randint(-64, 64, shape, dtype=torch.int8, generator=rng(seed))

    def bf16_data(shape, seed, scale=0.1):
        return (torch.randn(shape, generator=rng(seed)) * scale).bfloat16()

    def matrix_specs(name, n, k, seed):
        return [
            TensorSpec(name, [n, k], torch.int8, init_value=lambda: int8_weight((n, k), seed)),
            TensorSpec(name + "_scale", [n], torch.float32, init_value=lambda: torch.full((n,), 0.0003)),
        ]

    return [
        *mtp_projection.projection_specs(m),
        TensorSpec("norm_post_w", [C], torch.bfloat16, init_value=lambda: bf16_data((C,), 31)),
        *matrix_specs("w_qkv", QKV_WIDTH, C, 38),
        TensorSpec("q_norm_w", [D], torch.bfloat16, init_value=lambda: bf16_data((D,), 32)),
        TensorSpec("k_norm_w", [D], torch.bfloat16, init_value=lambda: bf16_data((D,), 33)),
        TensorSpec("rope_cos", [m, ROT], torch.float32, init_value=cos),
        TensorSpec("rope_sin", [m, ROT], torch.float32, init_value=sin),
        TensorSpec("block_table", [m, 2], torch.int32, init_value=table),
        TensorSpec("seq_lens", [m], torch.int32, init_value=lengths),
        TensorSpec("tail_mask", [PAGE + 1, PAGE], torch.float32, init_value=decode_attention.build_tail_mask),
        *matrix_specs("w_out", C, ATT_WIDTH, 39),
        *matrix_specs("w_gate", INTER, C, 40),
        *matrix_specs("w_up", INTER, C, 41),
        *matrix_specs("w_down", C, INTER, 42),
        TensorSpec("final_norm_w", [C], torch.bfloat16, init_value=lambda: bf16_data((C,), 34)),
        TensorSpec("lm_w", [VOCAB, C], torch.bfloat16,
                   init_value=lambda: rms_lm_head._banded_normal(VOCAB, C, 35, scale=C ** -0.5)),
        TensorSpec("k_pages", [4 * PAGE, KV_WIDTH], torch.bfloat16,
                   init_value=lambda: bf16_data((4 * PAGE, KV_WIDTH), 36, 0.8)),
        TensorSpec("v_pages", [4 * PAGE, KV_WIDTH], torch.bfloat16,
                   init_value=lambda: bf16_data((4 * PAGE, KV_WIDTH), 37, 0.8)),
        TensorSpec("logits", [m, VOCAB], torch.float32),
    ]


def golden_decode_mtp(tensors):
    import torch

    import decode_gated_attention
    import reference

    reference.host_torch_setup()
    active = tensors["seq_lens"] > 0
    projected = mtp_projection.golden_projection(tensors)[active]
    weights = decode_gated_attention.attn_weights(tensors)

    def mixer(x):
        return reference.attn_w8a8_decode(
            x, weights, tensors["rope_cos"][active], tensors["rope_sin"][active], QWEN3_8_27B,
            tensors["k_pages"], tensors["v_pages"], tensors["block_table"][active], tensors["seq_lens"][active], PAGE,
        )

    layer = reference.residual_layer(
        torch.zeros_like(projected, dtype=torch.float32), projected, tensors["norm_in_w"],
        tensors["norm_post_w"], mixer, tensors, QWEN3_8_27B,
    )
    rms_lm_head.golden_qwen3_rms_lm_head(dict(
        residual=layer["residual_out"].float(), delta=layer["mlp_out"].bfloat16(),
        norm_w=tensors["final_norm_w"], lm_w=tensors["lm_w"],
        logits=tensors["logits"], valid_rows=int(active.sum()),
    ))


def compare_mtp_cache(actual, expected, inputs=None, **kwargs):
    import torch

    from golden import mapped_pool_ratio_allclose

    lengths = inputs["seq_lens"].long()
    live = lengths > 0
    positions = lengths[live] - 1
    pages = inputs["block_table"][live, positions // PAGE]
    slots = torch.full_like(lengths, -1)
    slots[live] = pages * PAGE + positions % PAGE
    compare = mapped_pool_ratio_allclose(
        "slots", mapping_shape=tuple(slots.shape), block_size=1,
        atol=0.035, rtol=0.02, max_error_ratio=0.001,
    )
    return compare(actual.unsqueeze(1), expected.unsqueeze(1), inputs={"slots": slots}, **kwargs)


# From the repository root, validate one MTP draft step on the A2/A3 simulator.
# PYTHONPATH="$PWD:$PYTHONPATH" python models/qwen3_8_27b/decode_mtp.py -p a2a3 --sim
if __name__ == "__main__":
    import argparse

    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a2a3",), default="a2a3")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--sim", action="store_true")
    args = parser.parse_args()
    compare_logits = ratio_allclose(atol=0.035, rtol=0.02, max_error_ratio=0.005, valid_rows=2)
    result = run(
        fn=build_l3_kernel(2, max_pages=2, kv_rows=4 * PAGE),
        specs=build_tensor_specs(),
        golden_fn=golden_decode_mtp,
        config=dict(backend_type=args.platform, execution_mode=args.sim, device_id=args.device),
        compare_fn={"k_pages": compare_mtp_cache, "v_pages": compare_mtp_cache, "logits": compare_logits},
    )
    if not result.passed:
        raise SystemExit(result.error)
