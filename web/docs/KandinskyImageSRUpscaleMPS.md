# Upscale with Kandinsky ImageSR 2.0

Enhances an image at native resolution or upscales it by 2x or 4x.

## Inputs

- **pipeline**: Output from the Kandinsky ImageSR loader.
- **image**: Standard ComfyUI image input. Batches are processed one image at
  a time.
- **scale**: `x1`, `x2`, or `x4`.
- **tile_size**: Output tile side in pixels. The pinned model bundle requires
  `1024`; compatible non-baked bundles may use other values divisible by the
  selected scale.
- **creativity**: Detail and generation strength from `0` to `8`.
- **overlap**: Tile overlap ratio. Higher values reduce seams and increase
  processing time.

## Output

- **image**: Enhanced or upscaled ComfyUI image.

For the pinned model, keep `tile_size=1024`. Non-baked compatible bundles may
support other sizes.

## Progress

The node reports the current image and tile, such as
`Image 1/2 | Tile 3/8 | x2 | MPS`. Its progress bar covers all tiles in the
batch, and cancellation is checked between tile forwards.

## Recommended Settings

- Faithful restoration: `x1`, creativity `0-2`, overlap `0.25`.
- General enhancement: `x2`, creativity `3-4`, overlap `0.25`.
- Aggressive detail generation: `x4`, creativity `2-4`, overlap `0.25-0.4`.
