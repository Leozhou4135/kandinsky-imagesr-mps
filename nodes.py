from __future__ import annotations

import gc
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from types import MethodType

import folder_paths
import numpy as np
import torch
from PIL import Image

try:
    from comfy import model_management
except ImportError:
    model_management = None

try:
    from comfy.utils import ProgressBar
except ImportError:
    ProgressBar = None


LOGGER = logging.getLogger(__name__)
HF_MODEL_ID = "kandinskylab/Kandinsky-ImageSR-2.0"
HF_MODEL_REVISION = "124c46dec91d01085e2f13cb791bb8ca04ff5722"
REMOTE_MODEL_CHOICE = f"Remote download: {HF_MODEL_ID}"
LOCAL_MODEL_DIR = "Kandinsky-ImageSR-2.0"
PIPE_TYPE = "KANDINSKY_IMAGESR_PIPE"

_PIPELINE_CACHE = None
_PIPELINE_CACHE_KEY = None
_PIPELINE_CACHE_DEVICE = None
_PIPELINE_LOCK = threading.Lock()


@dataclass
class LoadedKandinskyImageSR:
    pipeline: object | None
    device: torch.device
    model: str
    keep_loaded: bool
    free_comfy_models: bool = False


def _normalize_node_id(node_id):
    if isinstance(node_id, (list, tuple)):
        return node_id[0] if node_id else None
    return node_id


def _send_progress_text(node_id, text: str) -> None:
    node_id = _normalize_node_id(node_id)
    if node_id is None:
        return
    try:
        from server import PromptServer

        server = getattr(PromptServer, "instance", None)
        if server is not None:
            server.send_progress_text(text, node_id)
    except Exception:
        LOGGER.debug("Unable to send Kandinsky progress text", exc_info=True)


def _new_progress_bar(total: int, node_id=None):
    if ProgressBar is None:
        return None
    node_id = _normalize_node_id(node_id)
    try:
        return ProgressBar(total, node_id=node_id)
    except TypeError:
        return ProgressBar(total)
    except Exception:
        LOGGER.debug("Unable to create Kandinsky progress bar", exc_info=True)
        return None


def _update_progress(progress_bar, value: int, total: int) -> None:
    if progress_bar is None:
        return
    try:
        progress_bar.update_absolute(value, total)
    except Exception:
        LOGGER.debug("Unable to update Kandinsky progress bar", exc_info=True)


def _throw_if_interrupted() -> None:
    if model_management is not None and hasattr(model_management, "throw_exception_if_processing_interrupted"):
        model_management.throw_exception_if_processing_interrupted()


def _device_label(device: torch.device) -> str:
    label = str(device).upper()
    return "MPS" if label.startswith("MPS") else label


def _model_label(model: str) -> str:
    return HF_MODEL_ID if model == HF_MODEL_ID else Path(model).name


def _diffusers_roots() -> list[Path]:
    try:
        return [Path(path).expanduser() for path in folder_paths.get_folder_paths("diffusers")]
    except Exception:
        return []


def _default_model() -> str:
    for root in _diffusers_roots():
        candidate = root / LOCAL_MODEL_DIR
        if (candidate / "model_index.json").is_file():
            return candidate.name
    return REMOTE_MODEL_CHOICE


def _model_choices() -> list[str]:
    choices = []
    seen = set()
    for root in _diffusers_roots():
        if not root.is_dir():
            continue
        for candidate in sorted(root.iterdir()):
            if not candidate.is_dir() or not (candidate / "model_index.json").is_file():
                continue
            if candidate.name not in seen:
                choices.append(candidate.name)
                seen.add(candidate.name)
    if not choices:
        choices.append(REMOTE_MODEL_CHOICE)
    return choices


def _resolve_model(model: str) -> str:
    value = str(model or "").strip()
    if not value:
        return _default_model()
    if value == REMOTE_MODEL_CHOICE:
        return HF_MODEL_ID

    expanded = Path(value).expanduser()
    if expanded.is_absolute() or expanded.exists():
        return str(expanded.resolve())

    for root in _diffusers_roots():
        candidate = root / expanded
        if (candidate / "model_index.json").is_file():
            return str(candidate)

    return value


def _resolve_device(requested: str) -> torch.device:
    requested = str(requested).lower()
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available in this Python environment.")
        return torch.device("mps")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available in this Python environment.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device: {requested}")


def _empty_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _drop_cached_pipeline_locked(expected=None) -> None:
    global _PIPELINE_CACHE, _PIPELINE_CACHE_KEY, _PIPELINE_CACHE_DEVICE
    if expected is not None and _PIPELINE_CACHE is not expected:
        return
    old = _PIPELINE_CACHE
    device = _PIPELINE_CACHE_DEVICE or torch.device("cpu")
    _PIPELINE_CACHE = None
    _PIPELINE_CACHE_KEY = None
    _PIPELINE_CACHE_DEVICE = None
    del old
    _empty_device_cache(device)


def _drop_cached_pipeline(expected=None) -> None:
    with _PIPELINE_LOCK:
        _drop_cached_pipeline_locked(expected)


def _load_pipeline(
    model: str,
    device: torch.device,
    free_comfy_models: bool,
    keep_loaded: bool,
    node_id=None,
) -> LoadedKandinskyImageSR:
    global _PIPELINE_CACHE, _PIPELINE_CACHE_KEY, _PIPELINE_CACHE_DEVICE

    model = _resolve_model(model)
    cache_key = (model, device.type, device.index)
    model_label = _model_label(model)
    with _PIPELINE_LOCK:
        if _PIPELINE_CACHE is not None and _PIPELINE_CACHE_KEY == cache_key:
            _send_progress_text(node_id, f"Using cached pipeline | {model_label} | {_device_label(device)}")
            cached_bar = _new_progress_bar(1, node_id)
            _update_progress(cached_bar, 1, 1)
            return LoadedKandinskyImageSR(_PIPELINE_CACHE, device, model, keep_loaded)

        if _PIPELINE_CACHE is not None:
            LOGGER.info("Unloading the previous Kandinsky ImageSR pipeline before loading a replacement")
            _drop_cached_pipeline_locked()

        try:
            from kandinsky_image_sr import KandinskyImageSRPipeline
        except ImportError as error:
            requirements = Path(__file__).with_name("requirements.txt")
            raise RuntimeError(
                "kandinsky-image-sr is not installed in ComfyUI's Python environment. "
                f'Run: python -m pip install -r "{requirements}"'
            ) from error

        progress_bar = _new_progress_bar(4, node_id)
        _send_progress_text(node_id, f"Preparing memory (1/4) | {model_label} | {_device_label(device)}")
        _update_progress(progress_bar, 1, 4)
        if free_comfy_models and model_management is not None:
            LOGGER.info("Unloading ComfyUI-managed models before loading Kandinsky ImageSR")
            _send_progress_text(node_id, f"Unloading ComfyUI models (1/4) | {model_label} | {_device_label(device)}")
            model_management.unload_all_models()
        _empty_device_cache(device)

        LOGGER.info("Loading Kandinsky ImageSR from %s on %s", model, device)
        _send_progress_text(node_id, f"Loading model weights (2/4) | {model_label} | {_device_label(device)}")
        _update_progress(progress_bar, 2, 4)
        load_kwargs = {"dtype": torch.bfloat16}
        if model == HF_MODEL_ID:
            load_kwargs["revision"] = HF_MODEL_REVISION
        pipeline = KandinskyImageSRPipeline.from_pretrained(model, **load_kwargs)
        _send_progress_text(node_id, f"Moving model to device (3/4) | {model_label} | {_device_label(device)}")
        _update_progress(progress_bar, 3, 4)
        pipeline = pipeline.to(device)
        if hasattr(pipeline, "set_progress_bar_config"):
            pipeline.set_progress_bar_config(disable=True)

        _PIPELINE_CACHE = pipeline
        _PIPELINE_CACHE_KEY = cache_key
        _PIPELINE_CACHE_DEVICE = device
        _empty_device_cache(device)
        _send_progress_text(node_id, f"Pipeline ready (4/4) | {model_label} | {_device_label(device)}")
        _update_progress(progress_bar, 4, 4)
        return LoadedKandinskyImageSR(pipeline, device, model, keep_loaded)


def _image_tensor_to_pil(image: torch.Tensor) -> Image.Image:
    array = image.detach().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()
    if array.ndim == 3 and array.shape[-1] == 4:
        array = array[..., :3]
    return Image.fromarray(array, mode="RGB")


def _pil_to_image_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array.copy()).unsqueeze(0)


def _tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def _count_image_tiles(
    pipeline_obj,
    image: torch.Tensor,
    factor: int,
    overlap: float,
    tile_size: int | None = None,
) -> int:
    tile_size = int(tile_size or getattr(pipeline_obj.config, "tile_size", 1024) or 1024)
    lq_tile = tile_size // factor
    stride = max(1, int(lq_tile * (1.0 - overlap)))
    if image.ndim == 3:
        height, width = int(image.shape[0]), int(image.shape[1])
    else:
        height, width = int(image.shape[-3]), int(image.shape[-2])
    padded_height = max(height, lq_tile)
    padded_width = max(width, lq_tile)
    return len(_tile_positions(padded_height, lq_tile, stride)) * len(
        _tile_positions(padded_width, lq_tile, stride)
    )


def _run_with_tile_progress(
    pipeline_obj,
    image: Image.Image,
    *,
    factor: int,
    creativity: int,
    overlap: float,
    tile_size: int,
    scale_label: str,
    image_index: int,
    image_total: int,
    tile_count: int,
    completed_before: int,
    total_tiles: int,
    progress_bar,
    node_id=None,
):
    original_predictions = pipeline_obj._tile_predictions
    had_instance_method = "_tile_predictions" in getattr(pipeline_obj, "__dict__", {})
    instance_method = pipeline_obj.__dict__.get("_tile_predictions") if had_instance_method else None
    prepared_tiles = 0
    completed_tiles = 0
    device = _device_label(pipeline_obj._execution_device)

    def tracked_predictions(_self, chunks, prepare, timestep, device_arg, timestep_index, secondary_pipeline):
        nonlocal completed_tiles

        def tracked_prepare(chunk):
            nonlocal prepared_tiles
            _throw_if_interrupted()
            first_tile = prepared_tiles + 1
            last_tile = min(prepared_tiles + len(chunk), tile_count)
            prepared_tiles += len(chunk)
            tile_label = (
                f"{first_tile}/{tile_count}"
                if first_tile == last_tile
                else f"{first_tile}-{last_tile}/{tile_count}"
            )
            _send_progress_text(
                node_id,
                f"Image {image_index}/{image_total} | Tile {tile_label} | {scale_label} | {device}",
            )
            return prepare(chunk)

        for chunk, predictions in original_predictions(
            chunks, tracked_prepare, timestep, device_arg, timestep_index, secondary_pipeline
        ):
            yield chunk, predictions
            completed_tiles += len(chunk)
            _update_progress(progress_bar, completed_before + completed_tiles, total_tiles)

    pipeline_obj._tile_predictions = MethodType(tracked_predictions, pipeline_obj)
    try:
        return pipeline_obj(
            image,
            upscale_factor=factor,
            creativity=creativity,
            overlap=overlap,
            tile_size=tile_size,
            output_type="pil",
        )
    finally:
        if had_instance_method:
            pipeline_obj._tile_predictions = instance_method
        else:
            del pipeline_obj._tile_predictions


class KandinskyImageSRLoaderMPS:
    @classmethod
    def INPUT_TYPES(cls):
        choices = _model_choices()
        return {
            "required": {
                "model": (
                    choices,
                    {
                        "default": _default_model(),
                        "tooltip": "Local Diffusers bundles are preferred. Remote download is shown only when no local bundle exists.",
                    },
                ),
                "device": (
                    ["auto", "mps", "cpu", "cuda"],
                    {
                        "default": "auto",
                        "tooltip": "Inference device. auto prefers Apple MPS, then CUDA, then CPU.",
                    },
                ),
                "free_comfy_models": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Unload ComfyUI-managed models before loading the 7.4 GiB ImageSR transformer.",
                    },
                ),
                "keep_loaded": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Keep the pipeline cached between prompts. Disable to release memory after each run.",
                    },
                ),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = (PIPE_TYPE,)
    RETURN_NAMES = ("pipeline",)
    FUNCTION = "load"
    CATEGORY = "Kandinsky ImageSR/MPS"
    DESCRIPTION = "Load the original BF16 Kandinsky ImageSR 2.0 pipeline with Apple Silicon MPS support."

    def load(
        self,
        model: str,
        device: str,
        free_comfy_models: bool,
        keep_loaded: bool,
        unique_id=None,
    ):
        resolved_device = _resolve_device(device)
        loaded = _load_pipeline(model, resolved_device, free_comfy_models, keep_loaded, unique_id)
        # ComfyUI can cache this output; keep large weights only in _PIPELINE_CACHE.
        handle = LoadedKandinskyImageSR(
            None,
            loaded.device,
            loaded.model,
            keep_loaded,
            free_comfy_models,
        )
        return (handle,)


class KandinskyImageSRUpscaleMPS:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": (PIPE_TYPE,),
                "image": ("IMAGE",),
                "scale": (
                    ["x1", "x2", "x4"],
                    {
                        "default": "x4",
                        "tooltip": "x1 enhances at native resolution; x2/x4 double or quadruple width and height.",
                    },
                ),
                "tile_size": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 32,
                        "max": 4096,
                        "step": 32,
                        "tooltip": (
                            "Output tile side in pixels. The pinned model bundle requires 1024. "
                            "Compatible non-baked bundles may accept other values divisible by the selected scale."
                        ),
                    },
                ),
                "creativity": (
                    "INT",
                    {
                        "default": 4,
                        "min": 0,
                        "max": 8,
                        "tooltip": "Higher values add more generated detail and may alter faces, text, or original texture.",
                    },
                ),
                "overlap": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.0,
                        "max": 0.75,
                        "step": 0.05,
                        "tooltip": "Tile overlap. Higher values reduce seams but use more time.",
                    },
                ),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "upscale"
    CATEGORY = "Kandinsky ImageSR/MPS"
    DESCRIPTION = "Native-resolution enhancement and x2/x4 upscaling with Kandinsky ImageSR 2.0."

    def upscale(
        self,
        pipeline: LoadedKandinskyImageSR,
        image: torch.Tensor,
        scale: str,
        creativity: int,
        overlap: float,
        tile_size: int = 1024,
        unique_id=None,
    ):
        factor = {"x1": 1, "x2": 2, "x4": 4}[scale]
        tile_size = int(tile_size)
        if tile_size <= 0 or tile_size % factor:
            raise ValueError(f"tile_size must be positive and divisible by {factor}, got {tile_size}.")
        pipeline_obj = pipeline.pipeline
        if pipeline_obj is None:
            pipeline_obj = _load_pipeline(
                pipeline.model,
                pipeline.device,
                pipeline.free_comfy_models,
                pipeline.keep_loaded,
                unique_id,
            ).pipeline
        try:
            baked_latent_size = getattr(pipeline_obj.transformer.config, "baked_latent_size", None)
            if baked_latent_size is not None:
                required_tile_size = int(baked_latent_size) * 8
                if tile_size != required_tile_size:
                    raise ValueError(
                        f"This model bundle requires tile_size={required_tile_size}, got {tile_size}."
                    )
            if factor not in pipeline_obj.upscale_factors:
                raise ValueError(f"This model bundle does not support {scale}.")

            tile_counts = [
                _count_image_tiles(pipeline_obj, item, factor, overlap, tile_size)
                for item in image
            ]
            total_tiles = sum(tile_counts)
            progress_bar = _new_progress_bar(total_tiles, unique_id)
            _update_progress(progress_bar, 0, total_tiles)
            _send_progress_text(
                unique_id,
                f"Preparing {len(tile_counts)} image(s) | {total_tiles} tile(s) | {scale} | {_device_label(pipeline.device)}",
            )
            completed_before = 0
            outputs = []
            with torch.inference_mode():
                for image_index, item in enumerate(image, start=1):
                    result = _run_with_tile_progress(
                        pipeline_obj,
                        _image_tensor_to_pil(item),
                        factor=factor,
                        creativity=creativity,
                        overlap=overlap,
                        tile_size=tile_size,
                        scale_label=scale,
                        image_index=image_index,
                        image_total=len(tile_counts),
                        tile_count=tile_counts[image_index - 1],
                        completed_before=completed_before,
                        total_tiles=total_tiles,
                        progress_bar=progress_bar,
                        node_id=unique_id,
                    )
                    outputs.append(_pil_to_image_tensor(result.images[0]))
                    if pipeline.device.type == "mps" and hasattr(torch, "mps"):
                        torch.mps.synchronize()
                    completed_before += tile_counts[image_index - 1]
                    _send_progress_text(
                        unique_id,
                        f"Image {image_index}/{len(tile_counts)} | complete | "
                        f"{tile_counts[image_index - 1]} tile(s) | {scale} | {_device_label(pipeline.device)}",
                    )

            output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
            _send_progress_text(
                unique_id,
                f"Complete | {len(tile_counts)} image(s) | {total_tiles} tile(s) | "
                f"{scale} | {_device_label(pipeline.device)}",
            )
            return (output,)
        finally:
            if not pipeline.keep_loaded:
                _drop_cached_pipeline(pipeline_obj)


NODE_CLASS_MAPPINGS = {
    "KandinskyImageSRLoaderMPS": KandinskyImageSRLoaderMPS,
    "KandinskyImageSRUpscaleMPS": KandinskyImageSRUpscaleMPS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KandinskyImageSRLoaderMPS": "Load Kandinsky ImageSR 2.0 (MPS/BF16)",
    "KandinskyImageSRUpscaleMPS": "Upscale with Kandinsky ImageSR 2.0 (MPS/BF16)",
}
