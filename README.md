# Kandinsky ImageSR 2.0 MPS for ComfyUI

ComfyUI nodes for running the original BF16
[Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)
Diffusers model with native Apple Silicon MPS support.

The official `kandinsky-imagesr` ComfyUI node currently requires a CUDA device.
This package provides a separate loader and upscaler that call the upstream
`KandinskyImageSRPipeline` directly. It does not overwrite or modify the
official node.

## Features

- Apple Silicon MPS inference through PyTorch and Diffusers.
- Original BF16 model with native-resolution `x1` and `x2`/`x4` upscaling.
- Automatic local model discovery under configured `models/diffusers` paths.
- Model caching and optional ComfyUI memory cleanup.
- Native progress bars and readable status for model loading, image batches,
  and individual tiles.
- Standard ComfyUI `IMAGE` input and output.
- Example workflow and localized in-app help pages.

## Compatibility

| Item | Support |
|---|---|
| Model | Original BF16 `kandinskylab/Kandinsky-ImageSR-2.0` |
| Apple Silicon | MPS |
| NVIDIA | CUDA |
| Fallback | CPU, much slower |
| GGUF | Not supported |
| INT8 ConvRot | Not supported |

ComfyUI MPS was tested on an Apple M2 Max with 64 GB unified memory. Smaller
machines may work for `x1` or `x2`, but `x4` can require substantially more
memory. A CUDA device with native BF16 support is recommended for the fastest
inference.

## Installation

### ComfyUI Manager

Install the package from the Comfy Registry after it is published, then restart
ComfyUI.

### Manual

From the ComfyUI directory:

```bash
git clone https://github.com/Leozhou4135/kandinsky-imagesr-mps.git \
  custom_nodes/kandinsky-imagesr-mps
python -m pip install -r \
  custom_nodes/kandinsky-imagesr-mps/requirements.txt
```

Restart ComfyUI after installing dependencies.

## Model Setup

The preferred local model path is:

```text
ComfyUI/models/diffusers/Kandinsky-ImageSR-2.0
```

The loader scans every configured `diffusers` model directory at ComfyUI
startup and lists folders containing `model_index.json`. When a local bundle is
available, the model widget contains only local choices. A clearly labelled
remote option appears only when no local model is found.

For a resumable download and SHA-256 verification:

```bash
bash custom_nodes/kandinsky-imagesr-mps/download_model.sh
```

The helper requires `hf` (installed with the Python dependencies), `aria2c`,
and `shasum`. On macOS, install aria2 with `brew install aria2`. The model
revision and transformer hash are pinned in the script.

Expected transformer SHA-256:

```text
ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af
```

## Nodes

### Load Kandinsky ImageSR 2.0 (MPS/BF16)

| Parameter | Description |
|---|---|
| `model` | Local Diffusers bundle discovered under `models/diffusers`. |
| `device` | `auto` prefers MPS, then CUDA, then CPU. |
| `free_comfy_models` | Unload ComfyUI-managed models before loading this 7.4 GiB transformer. |
| `keep_loaded` | Cache the pipeline between prompts. Disable to release memory after each run. |

The loader reports memory preparation, weight loading, device transfer, and
ready states. Cache hits complete immediately with a cached-pipeline message.

### Upscale with Kandinsky ImageSR 2.0 (MPS/BF16)

| Parameter | Description |
|---|---|
| `pipeline` | Output from the loader node. |
| `image` | ComfyUI image input. Batches are processed sequentially. |
| `scale` | `x1` preserves dimensions; `x2`/`x4` double or quadruple width and height. |
| `creativity` | Detail strength from `0` to `8`. Higher values may alter faces, text, and texture. |
| `overlap` | Tile overlap ratio. Higher values reduce seams and increase processing time. |

During execution, the node shows the current image and tile, for example
`Image 1/2 | Tile 3/8 | x2 | MPS`. The progress bar covers all tiles in the
batch. Cancellation is checked between tile forwards.

## Quick Start

1. Download the model or let the remote fallback download it.
2. Restart ComfyUI so the model dropdown refreshes.
3. Open
   [`example_workflows/Kandinsky_ImageSR_2_MPS.json`](example_workflows/Kandinsky_ImageSR_2_MPS.json).
4. Select an input image.
5. Keep `device` at `auto`.
6. Start with `scale=x2`, `creativity=4`, and `overlap=0.25`.

## Recommended Settings

- Faithful repair: `x1`, creativity `0-2`, overlap `0.25`.
- General enhancement: `x2`, creativity `3-4`, overlap `0.25`.
- Detail generation: `x4`, creativity `2-4`, overlap `0.25-0.4`.
- Visible tile seams: increase overlap to `0.35-0.45`.

The model has no prompt, seed, sampler, CFG, or step-count settings. It is a
one-step image enhancement model, not a text-to-image sampler.

## Troubleshooting

### The local model does not appear in the dropdown

Confirm that this file exists:

```text
models/diffusers/Kandinsky-ImageSR-2.0/model_index.json
```

Restart ComfyUI after adding the model or changing model paths.

### MPS reports an unsupported operation

Try updating PyTorch and macOS. As a last-resort compatibility mode, launch
ComfyUI with:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py
```

CPU fallback can be much slower.

### Memory pressure or an out-of-memory error

- Keep `free_comfy_models` enabled.
- Disable `keep_loaded` when switching between large workflows.
- Try `x1` or `x2` before `x4`.
- Close other applications using substantial unified memory.

### A PyTorch RMSNorm dtype warning appears

This warning means PyTorch skipped a fused MPS kernel because the activation
and weight dtypes differ. It is non-fatal in the tested MPS path.

## Development

Package validation:

```bash
python -m py_compile __init__.py nodes.py
python -m unittest discover -s tests -v
python -m json.tool \
  example_workflows/Kandinsky_ImageSR_2_MPS.json > /dev/null
```

The package is versioned with semantic versioning. Update both
`pyproject.toml` and `__init__.py` before publishing a new release.
See [`RELEASING.md`](RELEASING.md) for the Registry release checklist.

## License and Credits

The wrapper code is licensed under MIT. See [`LICENSE`](LICENSE) and
[`NOTICE.md`](NOTICE.md) for third-party attribution.

- Kandinsky ImageSR model and runtime:
  <https://github.com/kandinskylab/kandinsky-image-sr>
- Model weights:
  <https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0>
