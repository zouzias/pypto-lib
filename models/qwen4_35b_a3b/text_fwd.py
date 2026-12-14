# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run Qwen4-35B-A3B text prefill and cached greedy decode."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from models.qwen4_35b_a3b.config import CHECKPOINT, LINEAR_HEAD_DIM, LINEAR_KEY_HEADS, LINEAR_VALUE_HEADS


def load_checkpoint(checkpoint: str | Path):
    """Load BF16 text weights from a local Hugging Face checkpoint."""
    from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

    path = Path(checkpoint)
    if not (path / "config.json").is_file():
        raise ValueError(f"{path} must be a local checkpoint directory containing config.json")
    config = Qwen4MoeTextConfig.from_pretrained(path, local_files_only=True)
    model, loading = Qwen4MoeForCausalLM.from_pretrained(
        path, config=config, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="eager", use_kernels=False, output_loading_info=True,
        key_mapping={r"^model\.language_model\.": "model."},
    )
    for field in ("missing_keys", "mismatched_keys", "error_msgs"):
        if loading.get(field):
            raise ValueError(f"Unable to load Qwen4 text weights ({field}): {loading[field]}")
    return model.eval()


class PyptoGatedDeltaNet(nn.Module):
    """Run the cached, single-token recurrence with the shared PyPTO operator."""

    def __init__(self, layer, dispatch):
        super().__init__()
        self.layer = layer
        self.dispatch = dispatch

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_mask_to_padding_states,
            causal_conv1d_forward,
        )

        layer = self.layer
        layer_idx = layer.layer_idx
        state = cache.get_recurrent_state(layer_idx, state_idx=0) if cache is not None else None
        if state is None or hidden_states.shape[1] != 1:
            return layer(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

        x = apply_mask_to_padding_states(hidden_states, attention_mask)
        qkv = layer.in_proj_qkv(x).transpose(1, 2)
        qkv = causal_conv1d_forward(layer.conv1d, qkv, cache, layer_idx, activation=layer.activation, **kwargs)
        q, k, v = qkv.squeeze(-1).split((layer.key_dim, layer.key_dim, layer.value_dim), dim=1)
        batch = x.shape[0]
        q = q.reshape(batch, LINEAR_KEY_HEADS, LINEAR_HEAD_DIM).contiguous()
        k = k.reshape(batch, LINEAR_KEY_HEADS, LINEAR_HEAD_DIM).contiguous()
        v = v.reshape(batch, LINEAR_VALUE_HEADS, LINEAR_HEAD_DIM).contiguous()
        beta = layer.in_proj_b(x).squeeze(1).sigmoid().float()
        a = layer.in_proj_a(x).squeeze(1).float()
        g = -layer.A_log.float().exp() * F.softplus(a + layer.dt_bias)
        rows = torch.arange(batch, dtype=torch.int32)

        # Transformers stores [key, value] and PyPTO stores [value, key].
        state_vk = state.transpose(-1, -2).contiguous()
        out = torch.empty(v.shape, dtype=torch.float16)
        self.dispatch(q, k, v, beta, g, rows, state_vk, out)
        cache.update_recurrent_state(state_vk.transpose(-1, -2).contiguous(), layer_idx)
        z = layer.in_proj_z(x).reshape(-1, LINEAR_HEAD_DIM)
        out = layer.norm(out.reshape(-1, LINEAR_HEAD_DIM).to(z.dtype), z)
        return layer.out_proj(out.reshape(batch, 1, layer.value_dim))


def use_pypto_decode(model, dispatch):
    """Install PyPTO Gated DeltaNet decode on a CPU-resident BF16 text model."""
    config = model.config
    geometry = (config.linear_num_key_heads, config.linear_num_value_heads,
                config.linear_key_head_dim, config.linear_value_head_dim)
    if geometry != (LINEAR_KEY_HEADS, LINEAR_VALUE_HEADS, LINEAR_HEAD_DIM, LINEAR_HEAD_DIM):
        raise ValueError(f"Unsupported Gated DeltaNet geometry for PyPTO decode: {geometry}")
    if model.device.type != "cpu" or model.dtype != torch.bfloat16:
        raise ValueError("PyPTO decode requires CPU-resident BF16 model weights")
    for layer in model.model.layers:
        if layer.layer_type == "linear_attention":
            layer.linear_attn = PyptoGatedDeltaNet(layer.linear_attn, dispatch)


@torch.inference_mode()
def text_forward(model, tokens: list[int], *, decode_steps: int = 0):
    """Return consumed continuation token IDs and the final next-token logits."""
    if not tokens or any(type(token) is not int or not 0 <= token < model.config.vocab_size for token in tokens):
        raise ValueError("tokens must be a nonempty list of IDs in the checkpoint vocabulary")
    if decode_steps < 0 or len(tokens) + decode_steps > model.config.max_position_embeddings:
        raise ValueError("invalid decode step count or total sequence length")

    ids = torch.tensor([tokens], dtype=torch.long, device=model.device)
    output = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    generated = []
    for _ in range(decode_steps):
        ids = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        generated.append(int(ids.item()))
        output = model(input_ids=ids, cache=output.cache, use_cache=True, logits_to_keep=1)
    return generated, output.logits[0, -1].float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help=f"Local snapshot of {CHECKPOINT}")
    parser.add_argument("--tokens", type=int, nargs="+", required=True)
    parser.add_argument("--decode-steps", type=int, default=0)
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--sim", action="store_true", help="Run the GDN decode recurrence on the simulator")
    execution.add_argument("-d", "--device", type=int, help="Run the GDN decode recurrence on Ascend A2/A3")
    args = parser.parse_args()
    if args.decode_steps < 0:
        parser.error("--decode-steps must be nonnegative")
    if (args.sim or args.device is not None) and args.decode_steps == 0:
        parser.error("PyPTO decode requires --decode-steps of at least one")
    model = load_checkpoint(args.checkpoint)

    if args.sim or args.device is not None:
        from golden import normalize_config
        from pypto.runtime import ChipWorker

        from models.qwen4_35b_a3b.decode_gdn import decode_delta_rule

        config = normalize_config(dict(backend_type="a2a3", execution_mode=args.sim, device_id=args.device or 0))
        compiled = decode_delta_rule.compile(config=config)
        with ChipWorker(config=config, runtime=compiled.runtime_name) as worker:
            use_pypto_decode(model, worker.register(compiled))
            generated, logits = text_forward(model, args.tokens, decode_steps=args.decode_steps)
    else:
        generated, logits = text_forward(model, args.tokens, decode_steps=args.decode_steps)

    print("Continuation token IDs", generated)
    print("Top next-token IDs", logits.topk(min(5, logits.numel())).indices.tolist())


if __name__ == "__main__":
    main()
