# Qwen3.5-0.8B

The A2/A3 text runner loads the official Qwen3.5-0.8B checkpoint and uses the Qwen3.8-27B kernels for packed prefill and token-by-token decode. Its 24 layers form six groups, each with three Gated DeltaNet layers and one gated full-attention layer. Hidden width is 1024 and MLP width is 3584. The embedding and vocabulary head share one checkpoint tensor. [Upstream configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) · [Shared kernel architecture](../qwen3_8_27b/index.md)

## Run a text forward

Pass a local Hugging Face snapshot directory containing the safetensors index and its referenced shards, or the official single safetensors file. The loader reads the language-model tensors and prepares the shared mixed W8A8/BF16 layouts in memory. Inputs are token IDs from the checkpoint tokenizer. [Checkpoint and tokenizer](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/main)

From the repository root, run a short prompt on device 7. The runner prints the five highest-scoring next-token IDs per request. Add `--sim` for the A2/A3 simulator.

```bash
python models/qwen3_5_0_8b/text_fwd.py \
    --checkpoint /path/to/Qwen3.5-0.8B --tokens 9707 1879 -d 7 --check
```

By default the runner consumes each prefix one token at a time. Decode gathers the active token embeddings on the host and runs the decoder and vocabulary head on the selected device. Repeat `--tokens` for a batch of equal-length prefixes. For packed prefill, pass `--packed` and either repeated `--tokens` or a JSON array of token-ID arrays. Each prompt must contain a multiple of 256 tokens and the packed total must be a multiple of 2048, up to 32768. The example prefills two 1024-token requests and consumes two greedy continuation tokens for each. The continuation uses the GDN state and paged KV cache written by prefill.

```bash
python -c 'import json; print(json.dumps([[9707, 1879, 13, 220] * 256, [785, 35, 279, 25] * 256]))' > prompts.json
python models/qwen3_5_0_8b/text_fwd.py \
    --checkpoint /path/to/Qwen3.5-0.8B --prompts prompts.json \
    --packed --decode-steps 2 -d 7 --check
```

The Python entry `text_forward` returns the final vocabulary logits for each request. `--check` compares device logits with the shared W8A8 Torch reference at the end of the prefix and after each continuation token. The check uses the same quantization-aware bounds as Qwen3.8-27B, verifies the first Gated DeltaNet layer’s final cache for each request, and checks that inactive recurrence rows stay zero. [Text runner](../../../models/qwen3_5_0_8b/text_fwd.py)
