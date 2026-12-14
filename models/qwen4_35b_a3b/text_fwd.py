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
    """Run Gated DeltaNet on PyPTO and publish its state to the Transformers cache."""

    def __init__(self, layer, dispatch):
        super().__init__()
        self.layer = layer
        self.dispatch = dispatch
        self.w_ab = torch.cat((layer.in_proj_a.weight, layer.in_proj_b.weight)).detach()
        self.conv_w = layer.conv1d.weight[:, 0, :].T.float().contiguous().detach()
        self.state_row = torch.zeros(1, dtype=torch.int32)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_mask_to_padding_states

        from models.qwen4_35b_a3b.gdn import CONV_TAPS, QKV_WIDTH, TOKEN_TILE

        layer = self.layer
        layer_idx = layer.layer_idx
        batch, live, hidden = hidden_states.shape
        if batch != 1:
            raise ValueError("PyPTO Gated DeltaNet expects one sequence")
        x = apply_mask_to_padding_states(hidden_states, attention_mask)[0]
        rows = (live + TOKEN_TILE - 1) // TOKEN_TILE * TOKEN_TILE
        padded_x = x.new_zeros(rows, hidden)
        padded_x[:live].copy_(x)

        history = cache.get_conv_state(layer_idx, state_idx=0) if cache is not None else None
        state = cache.get_recurrent_state(layer_idx, state_idx=0) if cache is not None else None
        # PyPTO consumes the newest three convolution rows and stores recurrent state in [V, K] order.
        if history is None:
            conv_state = x.new_zeros(1, CONV_TAPS - 1, QKV_WIDTH)
        else:
            conv_state = history[..., 1:].transpose(-1, -2).contiguous()
        if state is None:
            state_vk = torch.zeros((1, LINEAR_VALUE_HEADS, LINEAR_HEAD_DIM, LINEAR_HEAD_DIM), dtype=torch.float32)
        else:
            state_vk = state.transpose(-1, -2).contiguous()

        qkv = x.new_empty(rows, QKV_WIDTH)
        out = x.new_empty(rows, hidden)
        self.dispatch(
            padded_x, layer.in_proj_qkv.weight, layer.in_proj_z.weight, self.w_ab,
            self.conv_w, layer.A_log, layer.dt_bias, layer.norm.weight, layer.out_proj.weight,
            self.state_row, live, conv_state, state_vk, qkv, out,
        )
        if cache is not None:
            cache.update_conv_state(qkv[:live].T.unsqueeze(0), layer_idx, conv_kernel_size=CONV_TAPS)
            cache.update_recurrent_state(state_vk.transpose(-1, -2).contiguous(), layer_idx)
        return out[:live].unsqueeze(0)


def use_pypto_gdn(model, worker, config):
    """Install PyPTO Gated DeltaNet on a CPU-resident BF16 text model."""
    from models.qwen4_35b_a3b.gdn import CONV_TAPS, build_kernel

    model_config = model.config
    geometry = (model_config.linear_num_key_heads, model_config.linear_num_value_heads,
                model_config.linear_key_head_dim, model_config.linear_value_head_dim,
                model_config.linear_conv_kernel_dim)
    if geometry != (LINEAR_KEY_HEADS, LINEAR_VALUE_HEADS, LINEAR_HEAD_DIM, LINEAR_HEAD_DIM, CONV_TAPS):
        raise ValueError(f"Unsupported Gated DeltaNet geometry for PyPTO: {geometry}")
    if (model_config.hidden_size % 32 or model_config.hidden_act != "silu"
            or model_config.output_gate_type != "sigmoid" or model_config.rms_norm_eps != 1e-6):
        raise ValueError("Unsupported hidden width, activations, or RMSNorm epsilon for PyPTO Gated DeltaNet")
    if model.device.type != "cpu" or model.dtype != torch.bfloat16:
        raise ValueError("PyPTO Gated DeltaNet requires CPU-resident BF16 model weights")

    def dispatch(*args):
        compiled = build_kernel(*args[0].shape).compile(config=config)
        worker.run(compiled, *args)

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
    execution.add_argument("--sim", action="store_true", help="Run Gated DeltaNet layers on the simulator")
    execution.add_argument("-d", "--device", type=int, help="Run Gated DeltaNet layers on Ascend A2/A3")
    args = parser.parse_args()
    if args.decode_steps < 0:
        parser.error("--decode-steps must be nonnegative")
    model = load_checkpoint(args.checkpoint)

    if args.sim or args.device is not None:
        from golden import normalize_config
        from pypto.runtime import ChipWorker

        config = normalize_config(dict(backend_type="a2a3", execution_mode=args.sim, device_id=args.device or 0))
        with ChipWorker(config=config) as worker:
            use_pypto_gdn(model, worker, config)
            generated, logits = text_forward(model, args.tokens, decode_steps=args.decode_steps)
    else:
        generated, logits = text_forward(model, args.tokens, decode_steps=args.decode_steps)

    print("Continuation token IDs", generated)
    print("Top next-token IDs", logits.topk(min(5, logits.numel())).indices.tolist())


if __name__ == "__main__":
    main()
