# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""BF16 Qwen4 Gated DeltaNet prefill and decode with shared Qwen kernels."""

from functools import lru_cache
from math import gcd

import pypto.language as pl

from models.qwen3_8_27b import decode_delta_rule, decode_gate, decode_short_conv, gated_rmsnorm, in_proj_ab, out_proj
from models.qwen4_35b_a3b.config import LINEAR_HEAD_DIM, LINEAR_KEY_HEADS, LINEAR_VALUE_HEADS


H = LINEAR_VALUE_HEADS
HG = LINEAR_KEY_HEADS
D = LINEAR_HEAD_DIM
QKV_WIDTH = (2 * HG + H) * D
VALUE_WIDTH = H * D
CONV_TAPS = 4

TOKEN_TILE = 16


@lru_cache(maxsize=8)
def build_kernel(rows: int, hidden: int):
    """Build GDN for one sequence, with the live length passed at runtime."""
    k_tile = gcd(hidden, 256)
    n_tile = gcd(hidden // 2, 128)
    tile = dict(m_tile=TOKEN_TILE, inline=True, cluster_capped=True)
    qkv_proj = out_proj.build_kernel(rows, hidden, QKV_WIDTH, k_tile=k_tile, name="gdn_qkv", **tile)
    z_proj = out_proj.build_kernel(rows, hidden, VALUE_WIDTH, k_tile=k_tile, name="gdn_z", **tile)
    ab_proj = in_proj_ab.build_kernel(TOKEN_TILE, k_tile, inline=True, hidden=hidden, heads=H)
    gate = decode_gate.build_kernel(inline=True, heads=H, round_beta=True)
    conv, _ = decode_short_conv.build_kernel(tok_tile=1, key_heads=HG, value_heads=H, round_before_silu=True)
    recurrence, _ = decode_delta_rule.build_kernel(
        head_tile=2, key_heads=HG, value_heads=H, output_dtype=pl.BF16,
    )
    norm = gated_rmsnorm.build_fanned_bf16_kernel(rows, inline=True, heads=H, core_dtype=pl.BF16, sigmoid_gate=True)
    output_proj = out_proj.build_kernel(rows, VALUE_WIDTH, hidden, n_tile=n_tile, name="gdn_out", **tile)

    @pl.jit(auto_scope=False)
    def gdn(
        x: pl.Tensor[[rows, hidden], pl.BF16],
        w_qkv: pl.Tensor[[QKV_WIDTH, hidden], pl.BF16],
        w_z: pl.Tensor[[VALUE_WIDTH, hidden], pl.BF16],
        w_ab: pl.Tensor[[2 * H, hidden], pl.BF16],
        conv_w: pl.Tensor[[CONV_TAPS, QKV_WIDTH], pl.FP32],
        a_log: pl.Tensor[[H], pl.BF16],
        dt_bias: pl.Tensor[[H], pl.BF16],
        norm_w: pl.Tensor[[D], pl.BF16],
        w_out: pl.Tensor[[hidden, VALUE_WIDTH], pl.BF16],
        state_row: pl.Tensor[[1], pl.INT32],
        live: pl.Scalar[pl.INT64],
        conv_state: pl.InOut[pl.Tensor[[1, CONV_TAPS - 1, QKV_WIDTH], pl.BF16]],
        state: pl.InOut[pl.Tensor[[1, H, D, D], pl.FP32]],
        qkv: pl.Out[pl.Tensor[[rows, QKV_WIDTH], pl.BF16]],
        out: pl.Out[pl.Tensor[[rows, hidden], pl.BF16]],
    ):
        qkv_proj(x, w_qkv, qkv)

        a = pl.create_tensor([rows, H], dtype=pl.BF16)
        b = pl.create_tensor([rows, H], dtype=pl.BF16)
        ab_proj(x, w_ab, a, b)

        beta = pl.create_tensor([rows, H], dtype=pl.FP32)
        g = pl.create_tensor([rows, H], dtype=pl.FP32)
        gate(a, b, a_log, dt_bias, beta, g)

        core = pl.create_tensor([rows, H, D], dtype=pl.BF16)
        for t in pl.range(pl.cast(live, pl.INDEX)):
            with pl.scope():
                q = pl.create_tensor([1, HG, D], dtype=pl.BF16)
                k = pl.create_tensor([1, HG, D], dtype=pl.BF16)
                v = pl.create_tensor([1, H, D], dtype=pl.BF16)
                conv(qkv[t : t + 1, :], conv_w, state_row, conv_state, q, k, v)

                step_out = pl.slice(core, [1, H, D], [t, 0, 0])
                recurrence(q, k, v, beta[t : t + 1, :], g[t : t + 1, :], state_row, state, step_out)

        if live < rows:
            flat = pl.reshape(core, [rows, VALUE_WIDTH])
            pad_start = pl.cast(live, pl.INDEX)
            blocks = pl.min(H, pl.cast(pl.system.available_aiv_count(), pl.INDEX))
            for block in pl.spmd(blocks, name_hint="zero_gdn_tail"):
                workers = pl.cast(pl.tile.get_block_num(), pl.INDEX)
                zeros = pl.full([1, D], dtype=pl.BF16, value=0.0)
                for head in pl.range(block, H, workers):
                    col = head * D
                    for t in pl.range(pad_start, rows):
                        flat[t : t + 1, col : col + D] = zeros

        z = pl.create_tensor([rows, VALUE_WIDTH], dtype=pl.BF16)
        z_proj(x, w_z, z)
        y = pl.create_tensor([rows, VALUE_WIDTH], dtype=pl.BF16)
        norm(core, z, norm_w, y)
        output_proj(y, w_out, out)
        return conv_state, state, qkv, out

    return gdn


def golden_gdn(tensors):
    """Update the BF16 projection outputs and both caches with a Torch reference."""
    import torch
    import torch.nn.functional as F

    from models.qwen3_8_27b.reference import l2norm, recurrent_delta_rule

    live = int(tensors["live"])
    x = tensors["x"]
    qkv = F.linear(x, tensors["w_qkv"])
    window = torch.cat((tensors["conv_state"][0], qkv[:live]), dim=0)
    weights = tensors["conv_w"].T.unsqueeze(1)
    convolved = F.conv1d(window.T.unsqueeze(0).float(), weights, groups=QKV_WIDTH)
    convolved = F.silu(convolved.to(x.dtype))[0].T
    q, k, v = convolved.split((HG * D, HG * D, VALUE_WIDTH), dim=-1)

    a, b = F.linear(x[:live], tensors["w_ab"]).chunk(2, dim=-1)
    beta = b.sigmoid()
    g = -tensors["a_log"].float().exp() * F.softplus(a.float() + tensors["dt_bias"])
    q = l2norm(q.reshape(live, HG, D)) * D ** -0.5
    k = l2norm(k.reshape(live, HG, D))
    state_kv = tensors["state"][0].transpose(-1, -2)
    core, state_kv = recurrent_delta_rule(q, k, v.reshape(live, H, D), beta, g, state_kv)

    core = core.to(x.dtype).float()
    inverse_rms = torch.rsqrt(core.square().mean(dim=-1, keepdim=True) + 1e-6)
    weighted = (core * inverse_rms).to(x.dtype) * tensors["norm_w"]
    z = F.linear(x[:live], tensors["w_z"]).reshape(live, H, D)
    gated = (weighted * z.float().sigmoid()).to(x.dtype).reshape(live, VALUE_WIDTH)

    tensors["qkv"].copy_(qkv)
    tensors["conv_state"][0].copy_(window[-(CONV_TAPS - 1):])
    tensors["state"][0].copy_(state_kv.transpose(-1, -2))
    tensors["out"].zero_()
    tensors["out"][:live].copy_(F.linear(gated, tensors["w_out"]))


def build_tensor_specs(live: int, hidden: int, resume: bool):
    import torch

    from golden import ScalarSpec, TensorSpec

    rows = (live + TOKEN_TILE - 1) // TOKEN_TILE * TOKEN_TILE
    bf, fp = torch.bfloat16, torch.float32
    generator = torch.Generator().manual_seed(4103)

    def sample(shape, scale):
        return torch.randn(shape, generator=generator) * scale

    history_shape = [1, CONV_TAPS - 1, QKV_WIDTH]
    state_shape = [1, H, D, D]
    conv_state = sample(history_shape, 0.1) if resume else None
    state = sample(state_shape, 0.05) if resume else None
    return [
        TensorSpec("x", [rows, hidden], bf, sample([rows, hidden], 0.3)),
        TensorSpec("w_qkv", [QKV_WIDTH, hidden], bf, sample([QKV_WIDTH, hidden], hidden ** -0.5)),
        TensorSpec("w_z", [VALUE_WIDTH, hidden], bf, sample([VALUE_WIDTH, hidden], hidden ** -0.5)),
        TensorSpec("w_ab", [2 * H, hidden], bf, sample([2 * H, hidden], hidden ** -0.5)),
        TensorSpec("conv_w", [CONV_TAPS, QKV_WIDTH], fp, sample([CONV_TAPS, QKV_WIDTH], 0.5)),
        TensorSpec("a_log", [H], bf, sample([H], 0.5)),
        TensorSpec("dt_bias", [H], bf, sample([H], 0.5)),
        TensorSpec("norm_w", [D], bf, 1),
        TensorSpec("w_out", [hidden, VALUE_WIDTH], bf, sample([hidden, VALUE_WIDTH], VALUE_WIDTH ** -0.5)),
        TensorSpec("state_row", [1], torch.int32, 0),
        ScalarSpec("live", torch.int64, live, compile_runtime=True),
        TensorSpec("conv_state", history_shape, bf, conv_state),
        TensorSpec("state", state_shape, fp, state),
        TensorSpec("qkv", [rows, QKV_WIDTH], bf),
        TensorSpec("out", [rows, hidden], bf),
    ]


def main():
    import argparse

    from golden import run
    from models.qwen3_8_27b.utils import rel_frobenius
    from models.qwen4_35b_a3b.config import HIDDEN_SIZE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a2a3",), default="a2a3")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--sim", action="store_true")
    args = parser.parse_args()
    for live, resume in ((5, False), (1, True)):
        specs = build_tensor_specs(live, HIDDEN_SIZE, resume)
        result = run(
            fn=build_kernel(TOKEN_TILE, HIDDEN_SIZE),
            specs=specs,
            golden_fn=golden_gdn,
            config=dict(backend_type=args.platform, execution_mode=args.sim, device_id=args.device),
            compare_fn={
                "qkv": rel_frobenius(3e-3, "qkv"), "conv_state": rel_frobenius(3e-3, "conv_state"),
                "state": rel_frobenius(7e-3, "state"), "out": rel_frobenius(1e-2, "out"),
            },
        )
        if not result.passed:
            raise SystemExit(f"Gated DeltaNet validation failed at {live} tokens: {result.error}")


if __name__ == "__main__":
    main()
