# Qwen3.5-0.8B text integration plan

Give Qwen3.5-0.8B its own model directory, `models/qwen3_5_0_8b/`. It owns the 0.8B preset, checkpoint preparation, and executable text entry. The entry calls the shared forward factories in `models/qwen3_8_27b/`. Both models repeat three Gated DeltaNet (GDN) layers and one gated full-attention layer. The text runner covers text prefill and decode on Ascend A2/A3, with the official checkpoint prepared for the existing mixed W8A8/BF16 execution path. Vision, video, and multi-token prediction would require separate integration work. [Model card](https://huggingface.co/Qwen/Qwen3.5-0.8B) · [Existing model interface](../../docs/models/qwen3_8_27b/index.md)

For checkpoint preparation, supported inputs, and commands, see the [model guide](../../docs/models/qwen3_5_0_8b/index.md).

## What varies between the two builds

| Property | Qwen3.8-27B | Qwen3.5-0.8B |
| --- | ---: | ---: |
| Hidden / MLP intermediate width | 5120 / 17408 | 1024 / 3584 |
| Four-layer groups (GDN / full-attention layers) | 16 (48 / 16) | 6 (18 / 6) |
| GDN key / value heads | 16 / 48 | 16 / 16 |
| GDN QKV / output projection input width | 10240 / 6144 | 6144 / 2048 |
| Full-attention query / KV heads | 24 / 4 | 8 / 2 |
| Embedding and LM head | Separate tensors | Tied |

Both use 128-wide GDN heads, four convolution taps, 256-wide full-attention heads, 64 rotary channels, and a 248320-token vocabulary. The existing dimension and layer-index helpers already express both geometries. With the 0.8B dimensions, all 320 language-model tensor names and shapes in the checkpoint header match the existing contract after excluding its quantization metadata and separate LM head. The raw dtypes and weight preparation still differ. [Repository configuration](../qwen3_8_27b/config.py) · [Upstream text configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) · [Checkpoint index](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/model.safetensors.index.json)

## Integration steps

1. **Specialize the existing factories.** Define the 0.8B preset by overriding the seven differing fields of the 27B config. Pass it into the shared embedding, decoder, attention, GDN, MLP, and head factories. Derive their tensor shapes and head mappings from the preset. Keep 27B as the default. [0.8B preset](config.py) · [Shared decoder](../qwen3_8_27b/decode_fwd.py)
2. **Prepare the official checkpoint once.** Read either the safetensors shard or its Hugging Face index. Validate the 320 text tensors against the shared weight contract and their source dtypes. Tie the LM head to the embedding. Use the existing ModelSlim quantizer, A/B packing, and fused Q/K/V layout. Prefill and decode consume the same prepared weights. [Checkpoint adapter](weights.py) · [Shared contract](../qwen3_8_27b/contract.py)
3. **Run text prefill and decode.** For short prompts, gather each active embedding row on the host and call the shared device decoder and head. For packed prompts, call the shared text prefill entry. Pass its convolution state, recurrent state, paged K/V tensors, and request-to-cache mappings directly into decode. [Text runner](text_fwd.py) · [Packed prefill](../qwen3_8_27b/prefill_text_fwd.py)

## Acceptance checks

- **Checkpoint and host reference.** Verify the raw tensor names, shapes, dtypes, and tied storage. Compare the source-weight Torch reference with Hugging Face Transformers. Use the W8A8 reference to measure the quantization error.
- **Simulator and device.** Run short decode on the A2/A3 simulator. On hardware, prefill two distinct 1024-token prompts together and decode two more tokens per request. Check logits after the prefix and each continuation against the 27B bounds. Check live GDN state, inactive request isolation, and the K/V rows across the 1024-token page boundary.
- **27B compatibility.** Run the original one-group packed prefill and decode cases with the default 27B dimensions and run the existing serving-contract tests. [Serving contract tests](../../tests/contract/test_qwen38_serving_contract.py)
