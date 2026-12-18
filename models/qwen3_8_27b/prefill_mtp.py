# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Populate Qwen3.8 MTP paged keys and values for historical prompt tokens."""

from math import gcd

import pypto.language as pl

import a8w8_linear
import mtp_projection
import quant_x
import rmsnorm
from config import DECODE_BATCH_TILE, KV_PAGE_SIZE, MAX_PREFILL_TOKENS, QWEN3_8_27B
from qk_rmsnorm_rope import build_k_kernel

# model config
C = QWEN3_8_27B.hidden_size
D = QWEN3_8_27B.head_dim
HKV = QWEN3_8_27B.num_key_value_heads
KV_WIDTH = HKV * D
ROT = QWEN3_8_27B.rotary_dim

# tiling
ROW_TILE = DECODE_BATCH_TILE


def build_kernel(t: int, *, kv_rows: int):
    """Build the historical cache pass over aligned rows and their physical slots."""
    if not ROW_TILE <= t <= MAX_PREFILL_TOKENS or t % ROW_TILE:
        raise ValueError(f"MTP prefill extent must be a multiple of {ROW_TILE} up to {MAX_PREFILL_TOKENS}")
    if kv_rows < KV_PAGE_SIZE or kv_rows % KV_PAGE_SIZE:
        raise ValueError("MTP cache must contain one or more complete pages")

    project = mtp_projection.build_kernel(t)
    norm = rmsnorm.build_kernel(tok_tile=ROW_TILE, inline=True)
    quant = quant_x.build_kernel(tok_tile=ROW_TILE, inline=True)
    kv = a8w8_linear.build_kernel(
        t, C, 2 * KV_WIDTH, name="mtp_kv_proj", inline=True,
        m_tile=gcd(t, 64), n_tile=128, k_tile=256,
        m_group=1, n_group=2, cluster_capped=True,
    )

    rotate_k = build_k_kernel(2 * KV_WIDTH, 0, ROW_TILE, t // ROW_TILE * HKV)

    @pl.jit
    def qwen3_prefill_mtp(
        target_hidden: pl.Tensor[[t, C], pl.BF16],
        next_embedding: pl.Tensor[[t, C], pl.BF16],
        hidden_norm_w: pl.Tensor[[C], pl.BF16],
        embedding_norm_w: pl.Tensor[[C], pl.BF16],
        fc_w: pl.Tensor[[C, 2 * C], pl.BF16],
        norm_in_w: pl.Tensor[[C], pl.BF16],
        w_kv: pl.Tensor[[2 * KV_WIDTH, C], pl.INT8],
        w_kv_scale: pl.Tensor[[2 * KV_WIDTH], pl.FP32],
        k_norm_w: pl.Tensor[[D], pl.BF16],
        rope_cos: pl.Tensor[[t, ROT], pl.FP32],
        rope_sin: pl.Tensor[[t, ROT], pl.FP32],
        slots: pl.Tensor[[t], pl.INT32],
        k_pages: pl.InOut[pl.Tensor[[kv_rows, KV_WIDTH], pl.BF16]],
        v_pages: pl.InOut[pl.Tensor[[kv_rows, KV_WIDTH], pl.BF16]],
    ):
        projected = pl.create_tensor([t, C], dtype=pl.BF16)
        project(target_hidden, next_embedding, hidden_norm_w, embedding_norm_w, fc_w, projected)
        normalized = pl.create_tensor([t, C], dtype=pl.BF16)
        norm(projected, norm_in_w, normalized)

        x_q = pl.create_tensor([t, C], dtype=pl.INT8)
        x_scale = pl.create_tensor([1, t], dtype=pl.FP32)
        quant(normalized, x_q, x_scale)
        k_and_v = pl.create_tensor([t, 2 * KV_WIDTH], dtype=pl.BF16)
        kv(x_q, x_scale, w_kv, w_kv_scale, k_and_v)

        k_rot = pl.create_tensor([t, KV_WIDTH], dtype=pl.BF16)
        rotate_k(k_and_v, k_norm_w, rope_cos, rope_sin, k_rot)

        writers = pl.min(t, pl.cast(pl.system.available_aiv_count(), pl.INDEX))
        for core in pl.spmd(writers, name_hint="mtp_kv_scatter"):
            workers = pl.cast(pl.tile.get_block_num(), pl.INDEX)
            for row in pl.range(core, t, workers):
                slot = pl.cast(pl.read(slots, [row]), pl.INDEX)
                if slot >= 0:
                    k_pages[slot : slot + 1, :] = k_rot[row : row + 1, :]
                    v_pages[slot : slot + 1, :] = k_and_v[row : row + 1, KV_WIDTH : 2 * KV_WIDTH]

        return k_pages, v_pages

    return qwen3_prefill_mtp


def build_l3_kernel(t: int, *, kv_rows: int):
    """Build the serving HOST entry over device-resident MTP buffers."""
    kernel = build_kernel(t, kv_rows=kv_rows)

    @pl.jit.host
    def l3_prefill_mtp(
        target_hidden: pl.Tensor[[t, C], pl.BF16],
        next_embedding: pl.Tensor[[t, C], pl.BF16],
        hidden_norm_w: pl.Tensor[[C], pl.BF16],
        embedding_norm_w: pl.Tensor[[C], pl.BF16],
        fc_w: pl.Tensor[[C, 2 * C], pl.BF16],
        norm_in_w: pl.Tensor[[C], pl.BF16],
        w_kv: pl.Tensor[[2 * KV_WIDTH, C], pl.INT8],
        w_kv_scale: pl.Tensor[[2 * KV_WIDTH], pl.FP32],
        k_norm_w: pl.Tensor[[D], pl.BF16],
        rope_cos: pl.Tensor[[t, ROT], pl.FP32],
        rope_sin: pl.Tensor[[t, ROT], pl.FP32],
        slots: pl.Tensor[[t], pl.INT32],
        k_pages: pl.InOut[pl.Tensor[[kv_rows, KV_WIDTH], pl.BF16]],
        v_pages: pl.InOut[pl.Tensor[[kv_rows, KV_WIDTH], pl.BF16]],
    ):
        return kernel(
            target_hidden, next_embedding, hidden_norm_w, embedding_norm_w, fc_w, norm_in_w,
            w_kv, w_kv_scale, k_norm_w, rope_cos, rope_sin, slots,
            k_pages, v_pages,
        )

    return l3_prefill_mtp


def build_tensor_specs():
    import torch

    from golden import TensorSpec

    page = KV_PAGE_SIZE
    t, kv_rows = page + 2 * ROW_TILE, 4 * page
    # Request 0 fills a page. Request 1 starts on a different physical page.
    slots = torch.full((t,), -1, dtype=torch.int32)
    slots[:page] = torch.arange(2 * page, 3 * page, dtype=torch.int32)
    slots[page : page + 18] = torch.arange(page, page + 18, dtype=torch.int32)
    positions = torch.cat((torch.arange(1, page + 1), torch.arange(1, t - page + 1)))
    cos, sin = mtp_projection.rope_tables(positions)

    def kv_weight():
        rng = torch.Generator().manual_seed(27)
        return torch.randint(-64, 64, (2 * KV_WIDTH, C), dtype=torch.int8, generator=rng)

    return [
        *mtp_projection.projection_specs(t),
        TensorSpec("w_kv", [2 * KV_WIDTH, C], torch.int8, init_value=kv_weight),
        TensorSpec("w_kv_scale", [2 * KV_WIDTH], torch.float32, init_value=lambda: torch.full((2 * KV_WIDTH,), 0.0004)),
        TensorSpec("k_norm_w", [D], torch.bfloat16, init_value=lambda: torch.linspace(-0.2, 0.2, D).bfloat16()),
        TensorSpec("rope_cos", [t, ROT], torch.float32, init_value=cos),
        TensorSpec("rope_sin", [t, ROT], torch.float32, init_value=sin),
        TensorSpec("slots", [t], torch.int32, init_value=slots),
        TensorSpec("k_pages", [kv_rows, KV_WIDTH], torch.bfloat16, init_value=torch.ones),
        TensorSpec("v_pages", [kv_rows, KV_WIDTH], torch.bfloat16, init_value=torch.ones),
    ]


def golden_prefill_mtp(tensors):
    import torch

    import reference

    reference.host_torch_setup()
    eps = QWEN3_8_27B.rms_norm_eps
    live = tensors["slots"] >= 0
    slots = tensors["slots"][live].long()
    projected = mtp_projection.golden_projection(tensors)[live]
    normalized = reference.rmsnorm(projected, tensors["norm_in_w"], eps).bfloat16()
    q, scale = reference.quantize_rows(normalized)
    w = reference.dequantize(tensors["w_kv"], tensors["w_kv_scale"])
    k, v = (reference.dequantize(q, scale) @ w.T).bfloat16().split(KV_WIDTH, dim=-1)
    k_norm = reference.rmsnorm(k.reshape(-1, HKV, D), tensors["k_norm_w"], eps)
    k_rot = reference._apply_partial_rope(k_norm, tensors["rope_cos"][live], tensors["rope_sin"][live])
    tensors["k_pages"].index_copy_(0, slots, k_rot.reshape(-1, KV_WIDTH).to(torch.bfloat16))
    tensors["v_pages"].index_copy_(0, slots, v)


def compare_mtp_cache(actual, expected, inputs=None, **kwargs):
    from golden import mapped_pool_ratio_allclose

    compare = mapped_pool_ratio_allclose(
        "slots", mapping_shape=tuple(inputs["slots"].shape), block_size=1,
        atol=0.035, rtol=0.02, max_error_ratio=0.001,
    )
    return compare(actual.unsqueeze(1), expected.unsqueeze(1), inputs=inputs, **kwargs)


# From the repository root, validate MTP prefill on the A2/A3 simulator.
# PYTHONPATH="$PWD:$PYTHONPATH" python models/qwen3_8_27b/prefill_mtp.py -p a2a3 --sim
if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a2a3",), default="a2a3")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--sim", action="store_true")
    args = parser.parse_args()
    specs = build_tensor_specs()
    t = specs[0].shape[0]
    result = run(
        fn=build_l3_kernel(t, kv_rows=specs[-1].shape[0]),
        specs=specs,
        golden_fn=golden_prefill_mtp,
        config=dict(backend_type=args.platform, execution_mode=args.sim, device_id=args.device),
        compare_fn={"k_pages": compare_mtp_cache, "v_pages": compare_mtp_cache},
    )
    if not result.passed:
        raise SystemExit(result.error)
