# Qwen4-35B-A3B

`models/qwen4_35b_a3b/` runs the BF16 text decoder from the official
Qwen4-35B-A3B checkpoint. Its 40 layers alternate groups of three Gated
DeltaNet (GDN) layers with one Qwen Sparse Attention (QSA) layer.
GatedResidual connections, per-layer n-gram embeddings, and 8-of-256
routed experts with a shared expert follow the checkpoint configuration.
[Official checkpoint and configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)

## Development priorities

- **Performance target.** Correct text prefill and cached single-token decode.
  Ascend A2/A3 and its simulator run the full GDN layer using Qwen3.8's
  BF16 projections, short convolution, gated delta rule, and gated RMSNorm.
  Qwen4 uses 16 key heads, 32 value heads, and a sigmoid output gate.
- **Deferred performance work.** Prefill uses the serial GDN recurrence.
  PyTorch runs QSA, the routed and shared experts, GatedResidual connections,
  and per-layer embeddings. GDN caches cross the host/device boundary between
  model calls.
- **Compatibility requirements.** Use the official BF16 safetensors checkpoint
  for text-only inference. The entry accepts one prompt with integer token IDs
  and runs greedy decoding for a fixed number of steps. Vision, video,
  speculative decoding, and serving integration are outside this entry's scope.

## Run a text forward

Run from the repository root with PyTorch, Transformers 5.26 or later, and
safetensors installed. Point `CHECKPOINT` at a local snapshot with `config.json`,
the safetensors index and its referenced shards. Allow host memory for the
BF16 text weights, concatenation of the n-gram embedding shards, and inference
caches. The eager QSA path applies its sparse mask to a dense attention matrix,
so prefill memory grows quadratically with prompt length.

```bash
python -m models.qwen4_35b_a3b.text_fwd \
    --checkpoint "$CHECKPOINT" --tokens 9701 9701 --decode-steps 2
```

The command prints the continuation token IDs and the five highest-scoring
next-token IDs after the final step. Add `--sim` to run the GDN layers on the
Ascend A2/A3 simulator, or `-d <device-id>` for an allocated A2/A3 device.

The Makefile target runs the same prompt and two decode steps. Set
`QWEN4_RUN_FLAGS=--sim` for the simulator or `QWEN4_TOKENS` to supply a different prompt.

```bash
make test-qwen4-35b-a3b CHECKPOINT="$CHECKPOINT" TASK_DEVICE=0
```

## Validate Gated DeltaNet

The full-layer check compares BF16 outputs, projected QKV, convolution
history, and FP32 recurrent state against PyTorch. It covers prefill and a
decoded token with nonzero initial state. The recurrence check exercises
distinct cache rows at batches 1 and 5.

```bash
python -m models.qwen4_35b_a3b.gdn --sim
python -m models.qwen4_35b_a3b.decode_gdn --sim
```
