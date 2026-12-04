<p align="center">
  <strong>English</strong> |
  <a href="README.zh-CN.md">简体中文</a>
</p>

<h1 align="center">Kandinsky ImageSR 2.0 MPS for ComfyUI</h1>

<p align="center">
  Native Apple Silicon support for the original BF16 Kandinsky ImageSR 2.0
  Diffusers model.
</p>

<p align="center">
  <a href="https://www.comfy.org/">
    <img alt="ComfyUI custom node" src="https://img.shields.io/badge/ComfyUI-Custom%20Node-2f80ed?style=flat-square">
  </a>
  <a href="https://pytorch.org/">
    <img alt="PyTorch 2.6+" src="https://img.shields.io/badge/PyTorch-2.6%2B-ee4c2c?style=flat-square&logo=pytorch&logoColor=white">
  </a>
  <img alt="Apple Silicon MPS" src="https://img.shields.io/badge/Apple%20Silicon-MPS-111111?style=flat-square&logo=apple&logoColor=white">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white">
  <a href="LICENSE">
    <img alt="MIT License" src="https://img.shields.io/github/license/Leozhou4135/kandinsky-imagesr-mps?style=flat-square">
  </a>
  <a href="https://github.com/Leozhou4135/kandinsky-imagesr-mps/stargazers">
    <img alt="GitHub stars" src="https://img.shields.io/github/stars/Leozhou4135/kandinsky-imagesr-mps?style=flat-square&logo=github">
  </a>
</p>

This package provides ComfyUI loader and upscaler nodes for the original BF16
[Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)
model. It calls the upstream `KandinskyImageSRPipeline` directly and does not
overwrite the official `kandinsky-imagesr` node.

> [!NOTE]
> This is the original Diffusers model, not a text-to-image sampler. It has no
> prompt, seed, sampler, CFG, or step-count controls. Inference is one-step
> image enhancement with native-resolution `x1` and `x2`/`x4` super-resolution.

## ✨ Features

- Apple Silicon MPS inference through PyTorch and Diffusers.
- Native-resolution `x1` enhancement and `x2`/`x4` upscaling.
- Automatic local model discovery under configured `models/diffusers` paths.
- Pipeline caching with optional release after every run.
- Native ComfyUI progress bars for model loading, image batches, and image tiles.
- Cancellation checks between tile forwards.
- Standard ComfyUI `IMAGE` input and output.
- English and Chinese documentation, in-app help, and an example workflow.

## ✅ Compatibility

| Item | Support |
|---|---|
| Model | Original BF16 `kandinskylab/Kandinsky-ImageSR-2.0` |
| Apple Silicon | MPS |
| NVIDIA | CUDA with native BF16 support |
| Fallback | CPU, much slower |
| GGUF | Not supported |
| INT8 ConvRot | Not supported |

> [!IMPORTANT]
> MPS was tested on an Apple M2 Max with 64 GB unified memory. `x1` and `x2`
> may work on smaller machines. `x4` can require substantially more memory.

## 📦 Installation

### ComfyUI Manager

Install `kandinsky-imagesr-mps` from the Comfy Registry after it is published,
then restart ComfyUI.

### Manual

From the ComfyUI directory:

```bash
git clone https://github.com/Leozhou4135/kandinsky-imagesr-mps.git \
  custom_nodes/kandinsky-imagesr-mps
python -m pip install -r \
  custom_nodes/kandinsky-imagesr-mps/requirements.txt
```

Restart ComfyUI after installing dependencies.

## 🧠 Model Setup

The preferred local model path is:

```text
ComfyUI/models/diffusers/Kandinsky-ImageSR-2.0
```

The loader scans every configured `diffusers` directory at ComfyUI startup and
lists folders containing `model_index.json`. When a local bundle is available,
the model widget contains only local choices. A clearly labelled remote option
appears only when no local model is found.

### Download and Verify

```bash
bash custom_nodes/kandinsky-imagesr-mps/download_model.sh
```

The helper requires:

- `hf`, installed with the Python dependencies
- `aria2c`, installable on macOS with `brew install aria2`
- `shasum`

The model revision and transformer hash are pinned in the script.

```text
Expected transformer SHA-256:
ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af
```

## 🧩 Nodes

### Load Kandinsky ImageSR 2.0 (MPS/BF16)

| Parameter | Description |
|---|---|
| `model` | Local Diffusers bundle discovered under `models/diffusers`. |
| `device` | `auto` prefers MPS, then CUDA, then CPU. |
| `free_comfy_models` | Unload ComfyUI-managed models before loading the 7.4 GiB transformer. |
| `keep_loaded` | Cache the pipeline between prompts. Disable to release memory after each run. |

The loader reports memory preparation, weight loading, device transfer, and
ready states. Cache hits complete immediately with a cached-pipeline message.

### Upscale with Kandinsky ImageSR 2.0 (MPS/BF16)

| Parameter | Description |
|---|---|
| `pipeline` | Output from the loader node. |
| `image` | Standard ComfyUI image input. Batches are processed sequentially. |
| `scale` | `x1` preserves dimensions; `x2`/`x4` double or quadruple width and height. |
| `tile_size` | Output tile side in pixels. The pinned model bundle requires `1024`; compatible non-baked bundles may use other values divisible by the selected scale. |
| `creativity` | Detail strength from `0` to `8`. Higher values may alter faces, text, and texture. |
| `overlap` | Tile overlap ratio. Higher values reduce seams and increase processing time. |

For the pinned model, keep `tile_size=1024`. Non-baked compatible bundles may
support smaller or larger tiles; smaller tiles reduce peak memory, while larger
tiles can improve throughput and continuity at the cost of memory.

During execution, the node shows the current image and tile:

```text
Image 1/2 | Tile 3/8 | x2 | MPS
```

The progress bar covers all tiles in the batch. Cancellation is checked between
tile forwards.

## 🚀 Quick Start

1. Download the model or let the remote fallback download it.
2. Restart ComfyUI so the model dropdown refreshes.
3. Open
   [`example_workflows/Kandinsky_ImageSR_2_MPS.json`](example_workflows/Kandinsky_ImageSR_2_MPS.json).
4. Select an input image.
5. Keep `device` at `auto`.
6. Start with `scale=x2`, `tile_size=1024`, `creativity=4`, and
   `overlap=0.25`.

## ⚙️ Recommended Settings

| Goal | Scale | Creativity | Overlap |
|---|---:|---:|---:|
| Faithful repair | `x1` | `0-2` | `0.25` |
| General enhancement | `x2` | `3-4` | `0.25` |
| Detail generation | `x4` | `2-4` | `0.25-0.4` |
| Reduce visible tile seams | Current scale | Current value | `0.35-0.45` |

## 🛠️ Troubleshooting

### The local model does not appear in the dropdown

Confirm that this file exists:

```text
models/diffusers/Kandinsky-ImageSR-2.0/model_index.json
```

Restart ComfyUI after adding the model or changing model paths.

### MPS reports an unsupported operation

Update PyTorch and macOS. As a last-resort compatibility mode, launch ComfyUI
with:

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

PyTorch skipped a fused MPS kernel because the activation and weight dtypes
differ. This warning is non-fatal in the tested MPS path.

## 🧪 Development

```bash
python -m py_compile __init__.py nodes.py
python -m unittest discover -s tests -v
python -m json.tool \
  example_workflows/Kandinsky_ImageSR_2_MPS.json > /dev/null
comfy node validate
```

The package uses semantic versioning. Update `pyproject.toml`, `__init__.py`,
and `CHANGELOG.md` before a release. See
[`RELEASING.md`](RELEASING.md) for the Registry checklist.

## 🤝 Contributing

Issues and pull requests are welcome. Include your macOS version, Apple Silicon
model, unified memory, PyTorch version, scale, and relevant ComfyUI logs when
reporting a problem.

- [Report a bug](https://github.com/Leozhou4135/kandinsky-imagesr-mps/issues)
- [Open a pull request](https://github.com/Leozhou4135/kandinsky-imagesr-mps/pulls)

## 📄 License and Credits

The wrapper code is licensed under MIT. See [`LICENSE`](LICENSE) and
[`NOTICE.md`](NOTICE.md) for third-party attribution.

- Kandinsky ImageSR model and runtime:
  <https://github.com/kandinskylab/kandinsky-image-sr>
- Model weights:
  <https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0>
