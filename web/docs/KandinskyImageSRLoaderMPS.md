# Load Kandinsky ImageSR 2.0

Loads the original BF16 Kandinsky ImageSR 2.0 Diffusers pipeline.

## Inputs

- **model**: Local Diffusers bundles found under configured `models/diffusers`
  paths. A remote download choice appears only when no local bundle exists.
- **device**: `auto`, `mps`, `cuda`, or `cpu`. `auto` prefers MPS on Apple
  Silicon.
- **free_comfy_models**: Unload other ComfyUI-managed models before loading
  the 7.4 GiB transformer.
- **keep_loaded**: Cache the pipeline between prompts.

## Output

- **pipeline**: Reusable pipeline object for the upscale node.

## Notes

The node reports memory preparation, weight loading, device transfer, and
ready states. A cached model completes immediately.

Only the original BF16 model is supported. GGUF and INT8 ConvRot checkpoints
use different quantized backends.
