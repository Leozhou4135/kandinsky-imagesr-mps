# Kandinsky ImageSR 2.0 放大

对图片进行原分辨率增强，或按 2 倍、4 倍放大。

## 输入

- **pipeline**：Kandinsky ImageSR 加载节点的输出。
- **image**：ComfyUI 标准图片输入，批次会逐张处理。
- **scale**：`x1`、`x2` 或 `x4`。
- **tile_size**：输出图块边长。当前 pinned 模型要求 `1024`；兼容的非 baked
  bundle 可使用能被所选倍率整除的其他值。
- **creativity**：创意强度，范围 `0-8`。数值越高，补充的生成细节越多。
- **overlap**：分块重叠比例。数值越高，接缝越少，但处理越慢。

## 输出

- **image**：增强或放大后的 ComfyUI 图片。

当前 pinned 模型请保持 `tile_size=1024`。兼容的非 baked bundle 可以支持其他
尺寸。

## 进度

节点会显示当前图片和图块，例如 `Image 1/2 | Tile 3/8 | x2 | MPS`。进度条覆盖批次中的所有图块，并会在图块推理之间检查取消请求。

## 推荐设置

- 忠实修复：`x1`，creativity `0-2`，overlap `0.25`。
- 常规增强：`x2`，creativity `3-4`，overlap `0.25`。
- 强化细节：`x4`，creativity `2-4`，overlap `0.25-0.4`。
