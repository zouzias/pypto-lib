# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run Qwen3.5-0.8B text prefill and decode with the shared Qwen kernels."""

import argparse
import json
from itertools import accumulate
from pathlib import Path

import torch

from pypto.ir import DistributedConfig

from golden import ScalarSpec, TensorSpec, run
from models.qwen3_8_27b import (
    decode_fwd, gated_rmsnorm, prefill_text_fwd, qk_norm_gate, reference, rms_lm_head, short_conv,
)
from models.qwen3_8_27b.config import KV_PAGE_SIZE, LINEAR_ATTENTION, MAX_DECODE_BATCH, PREFILL_REQUEST_ALIGN
from models.qwen3_8_27b.decode_gdn_block import STATE_RTOL
from models.qwen3_8_27b.decode_projection import padded_batch
from models.qwen3_8_27b.serving_contract import QWEN3_8_27B_SERVING_CONTRACT
from models.qwen3_8_27b.utils import rel_frobenius
from models.qwen3_8_27b.weights import TEXT_TENSORS
from models.qwen3_5_0_8b.config import QWEN3_5_0_8B as CONFIG
from models.qwen3_5_0_8b.weights import load_checkpoint, pack_layers, stack_weights


GROUPS = CONFIG.num_full_attention_layers
CACHE_NAMES = ("conv_state", "final_state", "k_pages", "v_pages")


def _gdn_reference(x, layer, prefix):
    """Use chunked prefill precision for the prefix and carry its state into recurrent decode."""
    xq, scale = reference.quantize_rows(x)

    def project(name):
        return reference.w8a8_linear(xq, scale, layer[name], layer[name + "_scale"]).bfloat16()

    qkv, z = project("w_qkv"), project("w_z")
    a, b = reference.linear(x, layer["w_ab"], torch.float32).bfloat16().chunk(2, dim=-1)
    history = CONFIG.linear_conv_kernel_dim - 1
    padded = torch.nn.functional.pad(qkv, (0, 0, history, 0))
    convolved = short_conv.golden_y(padded, layer["conv_w"])
    q, k, v = convolved.reshape(len(x), 3, CONFIG.linear_num_value_heads, CONFIG.linear_value_head_dim).unbind(1)
    q, k, beta, g = qk_norm_gate.golden_parts(q.bfloat16(), k.bfloat16(), a, b, layer["a_log"], layer["dt_bias"])
    outputs = []
    state = None
    if prefix:
        pre = slice(0, prefix)
        chunked = reference.delta_rule(q[pre].half(), k[pre].half(), v[pre].half(), beta[pre], g[pre],
                                       prefill_text_fwd.CHUNK_TILE, narrow=True)
        outputs.append(chunked["o"].half())
        state = chunked["final_state"].float()
    if prefix < len(x):
        post = slice(prefix, None)
        current, state = reference.recurrent_delta_rule(q[post], k[post], v[post].bfloat16(), beta[post],
                                                        g[post], state, narrow_state=True)
        outputs.append(current.half())
    y = gated_rmsnorm.golden_y(torch.cat(outputs), z, layer["norm_w"]).bfloat16()
    return reference.linear(y, layer["w_out"], torch.float32).bfloat16(), padded[-history:], state


def _check_request(request, token_ids, tensors, layers, positions, actual, conv_state, final_state, prefix):
    """Check one request against the W8A8 and source-weight Torch references."""
    embed = tensors[TEXT_TENSORS["embed_weight"]]
    residual = embed[token_ids].float()
    delta = torch.zeros_like(residual, dtype=torch.bfloat16)
    cos, sin = reference.rotary_cos_sin(torch.arange(len(token_ids)), CONFIG)
    for index, (layer, kind) in enumerate(zip(layers, CONFIG.layer_types)):
        if kind == LINEAR_ATTENTION:
            def mixer(x):
                output, history, state = _gdn_reference(x, layer, prefix)
                if index == 0:
                    caches = ((conv_state, history, reference.FTOL, "convolution"),
                              (final_state, state.transpose(-1, -2), STATE_RTOL, "recurrence"))
                    for got, expected, tolerance, name in caches:
                        passed, detail = rel_frobenius(tolerance, name)(got, expected)
                        if not passed:
                            raise ValueError(f"Request {request} first-layer cache: {detail}")
                return output
        else:
            def mixer(x):
                return reference.attn_w8a8(x, layer, cos, sin, CONFIG)

        out = reference.residual_layer(
            residual, delta, layer["norm_in_w"], layer["norm_post_w"], mixer, layer, CONFIG,
        )
        residual, delta = out["residual_out"], out["mlp_out"]

    expected = torch.empty(len(positions), CONFIG.vocab_size)
    rms_lm_head.golden_qwen3_rms_lm_head(dict(
        residual=residual[positions], delta=delta[positions], norm_w=tensors[TEXT_TENSORS["final_norm_w"]],
        lm_w=embed, logits=expected, valid_rows=len(positions),
    ))
    truth = reference.text_prefill(torch.tensor(token_ids), tensors, CONFIG,
                                   chunk=min(prefill_text_fwd.CHUNK_TILE, len(token_ids)),
                                   logit_positions=positions)["logits"]
    compare = prefill_text_fwd.compare_fns()["logits"]
    passed, detail = compare(torch.stack(actual), expected, {"valid_rows": len(positions)}, truth=truth)
    if not passed:
        raise ValueError(f"Request {request} logits at token positions {positions.tolist()}: {detail}")


def _execute(kernel, specs, runtime):
    result = run(fn=kernel, specs=specs, config=runtime, return_tensors=True)
    if not result.passed:
        raise RuntimeError(result.error)
    return result.tensors


def _prefill(prompts, weights, stacks, specs, pages, state_rows, block_table, runtime):
    lengths = [len(row) for row in prompts]
    starts = tuple(accumulate(lengths, initial=0))
    total, rows = starts[-1], len(prompts)
    states = specs["final_state"].shape[0]
    stride = specs["k_pages"].shape[0] // GROUPS
    kernel = prefill_text_fwd.build_l3_kernel(total, rows=rows, max_pages=pages, kv_layer_stride=stride,
                                               state_count=states, config=CONFIG)
    prepared = dict(stacks, **{name: weights[key] for name, key in TEXT_TENSORS.items()})
    prepared.update({name: specs[name] for name in CACHE_NAMES})
    prepared.update(state_rows=state_rows[:, :rows].flatten(), block_table=block_table[:rows])
    prefill_specs = prefill_text_fwd.build_tensor_specs(
        total, groups=GROUPS, logit_rows=rows, starts=starts[:-1], max_pages=pages,
        kv_layer_stride=stride, config=CONFIG, prepared=prepared,
    )
    by_name = {s.name: s for s in prefill_specs}
    ids = [token for row in prompts for token in row]
    by_name["input_ids"].init_value = torch.tensor(ids, dtype=torch.int32)
    runtime = dict(runtime, ring_heap=prefill_text_fwd.text_ring_heap(total))
    outputs = _execute(kernel, prefill_specs, runtime)
    for name in CACHE_NAMES:
        specs[name].init_value = outputs[name]
    return outputs["logits"][:rows]


def text_forward(prompts, weights, *, device=0, sim=False, packed=False, decode_steps=0, check=False):
    """Return one final logit row per request after its prefix and optional greedy continuation."""
    runtime = dict(backend_type="a2a3", execution_mode=sim,
                   distributed_config=DistributedConfig(device_ids=[device], num_sub_workers=0))
    rows = len(prompts)
    if not 1 <= rows <= MAX_DECODE_BATCH or any(not row for row in prompts):
        raise ValueError(f"Expected 1 to {MAX_DECODE_BATCH} nonempty token sequences")
    if any(type(token) is not int or not 0 <= token < CONFIG.vocab_size for row in prompts for token in row):
        raise ValueError(f"Token IDs must be integers in [0, {CONFIG.vocab_size})")
    lengths = [len(row) for row in prompts]
    capacity = max(lengths) + decode_steps
    if decode_steps < 0 or capacity > CONFIG.max_position_embeddings:
        raise ValueError("Invalid decode step count or context length")
    if packed:
        if any(n % PREFILL_REQUEST_ALIGN for n in lengths):
            raise ValueError(f"Each packed prompt must be aligned to {PREFILL_REQUEST_ALIGN} tokens")
        QWEN3_8_27B_SERVING_CONTRACT.validate_prefill_tokens(sum(lengths))
    elif len(set(lengths)) > 1:
        raise ValueError("Stepwise decode expects equal prefix lengths")
    m = padded_batch(rows)
    pages = (capacity + KV_PAGE_SIZE - 1) // KV_PAGE_SIZE
    kv_rows, states = decode_fwd.smoke_pools(rows, GROUPS, pages)
    stride = kv_rows // GROUPS
    decoder = decode_fwd.build_l3_kernel(rows, max_pages=pages, kv_rows=kv_rows, state_count=states,
                                        active_rows=rows, config=CONFIG)
    decoder_specs = decode_fwd.build_tensor_specs(rows, GROUPS, max_pages=pages,
                                                  context=capacity, config=CONFIG)
    specs = {spec.name: spec for spec in decoder_specs}
    layers = pack_layers(weights)
    stacks = stack_weights(layers)
    for name in specs.keys() & stacks.keys():
        specs[name].init_value = stacks[name]
    state_rows = torch.arange(CONFIG.num_linear_layers * m, dtype=torch.int32).reshape(-1, m)
    block_table = torch.arange(m * pages, dtype=torch.int32).reshape(m, pages)
    specs["state_rows"].init_value = state_rows.flatten()
    tables = [block_table + g * (stride // KV_PAGE_SIZE) for g in range(GROUPS)]
    specs["block_tables"].init_value = torch.cat(tables)
    for name in (*CACHE_NAMES, "delta"):
        specs[name].init_value = None

    embed = weights[TEXT_TENSORS["embed_weight"]]
    sequences = [list(row) for row in prompts]
    lens = torch.ones(m, dtype=torch.int32)
    residual = torch.zeros(m, CONFIG.hidden_size, dtype=torch.float32)
    head = rms_lm_head.build_l3_kernel(m, hidden=CONFIG.hidden_size)

    def decode(ids):
        residual[:rows] = embed[ids].float()
        cos, sin = reference.rotary_cos_sin(lens.long() - 1, CONFIG)
        specs["seq_lens"].init_value = lens
        specs["residual"].init_value = residual
        specs["rope_cos"].init_value = cos.float()
        specs["rope_sin"].init_value = sin.float()
        outputs = _execute(decoder, decoder_specs, runtime)
        for name in CACHE_NAMES:
            specs[name].init_value = outputs[name]
        inputs = dict(residual=outputs["residual_out"], delta=outputs["mlp_out"],
                      norm_w=weights[TEXT_TENSORS["final_norm_w"]], lm_w=embed)
        head_specs = [TensorSpec(k, list(v.shape), v.dtype, init_value=v) for k, v in inputs.items()]
        head_specs.append(TensorSpec("logits", [m, CONFIG.vocab_size], torch.float32))
        head_specs.append(ScalarSpec("valid_rows", torch.int64, rows))
        return _execute(head, head_specs, runtime)["logits"][:rows]

    if packed:
        logits = _prefill(prompts, weights, stacks, specs, pages, state_rows, block_table, runtime)
        lens[:rows] = torch.tensor(lengths)
    else:
        for pos, tokens in enumerate(zip(*prompts)):
            lens[:rows] = pos + 1
            logits = decode(list(tokens))
    history = [logits.clone()] if check else []
    for _ in range(decode_steps):
        ids = logits.argmax(dim=1).tolist()
        for seq, token in zip(sequences, ids):
            seq.append(token)
        lens[:rows] += 1
        logits = decode(ids)
        if check:
            history.append(logits.clone())
    if check:
        recurrence = specs["final_state"].init_value
        active_pool = recurrence[:state_rows.numel()].unflatten(0, state_rows.shape)
        if torch.count_nonzero(active_pool[:, rows:]):
            raise ValueError("Decode modified an inactive request's recurrent state")
        for i, sequence in enumerate(sequences):
            positions = torch.arange(lengths[i] - 1, len(sequence))
            owner = state_rows[0, i]
            conv = specs["conv_state"].init_value[owner]
            scores = [step[i] for step in history]
            prefix = lengths[i] if packed else 0
            _check_request(i, sequence, weights, layers, positions, scores, conv, recurrence[owner], prefix)
    return logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="HF snapshot directory or shard")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tokens", type=int, nargs="+", action="append", help="Token IDs for one request")
    source.add_argument("--prompts", type=Path, help="JSON array of token-ID arrays")
    parser.add_argument("--packed", action="store_true", help="Prefill packed token sequences")
    parser.add_argument("--decode-steps", type=int, default=0, help="Greedy continuation tokens to consume")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--check", action="store_true", help="Check logits and GDN caches against Torch")
    parser.add_argument("-d", "--device", type=int, default=0)
    args = parser.parse_args()
    prompts = json.loads(args.prompts.read_text()) if args.prompts else args.tokens
    reference.host_torch_setup()
    weights = load_checkpoint(args.checkpoint)
    logits = text_forward(prompts, weights, device=args.device, sim=args.sim, packed=args.packed,
                          decode_steps=args.decode_steps, check=args.check)
    if args.check:
        print("[GOLDEN] PASS logits and GDN caches")
    print("Top token IDs per request", logits.topk(5).indices.tolist())


if __name__ == "__main__":
    main()
