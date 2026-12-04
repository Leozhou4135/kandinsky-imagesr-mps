# Changelog

## 0.1.1 - 2026-12-04

- Added native ComfyUI progress bars and readable node status for loader
  stages, image batches, and individual tiles.
- Added cancellation checks between tile forwards.
- Added regression tests for tile counting, batch progress, single-tile runs,
  and progress-hook restoration after exceptions.
- Fixed repeated and fan-out execution with `keep_loaded=False`, including
  identity-checked cleanup after errors and ComfyUI cancellation.
- Released old pipelines before model/device switches to reduce peak memory.
- Pinned the publishing action and model download revision, and clarified
  download prerequisites and installation paths.
- Added a bilingual README with language switching, compatibility callouts,
  status badges, and contribution links.
- Exposed `tile_size` as a regular upscaler input and synchronized progress
  calculation, the example workflow, and documentation with the selected size.

## 0.1.0 - 2026-12-04

- Added ComfyUI loader and upscaler nodes for the original BF16 Kandinsky
  ImageSR 2.0 pipeline.
- Added Apple Silicon MPS support through the upstream Diffusers runtime.
- Added automatic local model discovery for `models/diffusers`.
- Added resumable model download and SHA-256 verification helper.
- Added an importable example workflow.
- Added English and Chinese node help pages.
