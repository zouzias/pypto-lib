# Qwen3.5-0.8B

`models/qwen3_5_0_8b/` runs the text decoder from the official Qwen3.5-0.8B
checkpoint on one Ascend A2/A3 device or its simulator. The decoder uses the
shared Qwen3.8-27B kernels at the 0.8B model dimensions. Each of its six
groups contains three Gated DeltaNet (GDN) layers followed by one gated
full-attention layer. The hidden width is 1024 and the MLP width is 3584.
[Upstream configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)
· [Shared kernel architecture](../qwen3_8_27b/index.md)

## Run a text forward

Run from the repository root with PyPTO and the Python `safetensors` package
installed. Set `CHECKPOINT` to a local snapshot directory containing
`model.safetensors.index.json` and its referenced shards. If all the weights
are in one safetensors file, you can pass the file path directly. Supply
integer token IDs from the checkpoint tokenizer.
[Environment setup](../../get-started/installation.md) ·
[Checkpoint and tokenizer](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/main)

To check a short prompt, run the two-token prefix on the simulator. The CLI
prints the five highest-scoring next-token IDs for each request. To run on
hardware, replace `--sim` with `-d <device-id>` for your allocated device.

```bash
CHECKPOINT=/path/to/Qwen3.5-0.8B
python -m models.qwen3_5_0_8b.text_fwd \
    --checkpoint "$CHECKPOINT" --tokens 9707 1879 --sim --check
```

## Batch inputs and continue decoding

Pass one `--tokens` argument per request or use `--prompts` with a JSON array
of token-ID arrays. Both modes accept 1 to 128 nonempty requests.

| Prefix mode | Prompt lengths | Execution |
| --- | --- | --- |
| Stepwise (default) | All prompts have the same length. | Decode consumes one token per request at each step. The host looks up the embeddings and the device runs the decoder and vocabulary head. |
| Packed (`--packed`) | Each length is a multiple of 256. The batch total is a multiple of 2048, from 2048 through 32768. | One prefill processes the batch. Each request keeps its own GDN state and paged KV cache for subsequent decode steps. |

`--decode-steps N` consumes N greedy continuation tokens per request after
the prefix. The default is zero. Set `TASK_DEVICE` to your allocated device
ID to prefill two 1024-token prompts and consume two more tokens per request.

```bash
python -c 'import json; print(json.dumps([[9707, 1879, 13, 220] * 256, [785, 35, 279, 25] * 256]))' > prompts.json
python -m models.qwen3_5_0_8b.text_fwd \
    --checkpoint "$CHECKPOINT" --prompts prompts.json \
    --packed --decode-steps 2 -d "$TASK_DEVICE" --check
```

## Outputs and validation

The Python entry `text_forward(prompts, weights, ...)` takes the weights
returned by `load_checkpoint`. It returns FP32 next-token logits of shape
`[requests, 248320]` after the last token consumed.

`--check` compares logits at the end of each prefix and after every
continuation step against a W8A8 Torch reference, using the original
checkpoint weights to measure quantization error. It also checks each
request's final convolution and recurrent state in the first GDN layer and
verifies that inactive recurrent-state rows stay zero. A passing run prints
`[GOLDEN] PASS logits and GDN caches`.

## Files

| File | Role |
| --- | --- |
| [config.py](../../../models/qwen3_5_0_8b/config.py) | Sets the 0.8B dimensions and attention head counts for the shared kernels. |
| [weights.py](../../../models/qwen3_5_0_8b/weights.py) | Loads the text tensors, ties the vocabulary head to the embedding weight, and packs the mixed W8A8/BF16 decoder weights in memory. |
| [text_fwd.py](../../../models/qwen3_5_0_8b/text_fwd.py) | Provides the CLI and `text_forward`, manages per-request caches, and checks results against Torch. |
