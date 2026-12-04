# 加载 Kandinsky ImageSR 2.0

加载原版 BF16 Kandinsky ImageSR 2.0 Diffusers pipeline。

## 输入

- **model**：从配置的 `models/diffusers` 路径自动检测到的本地模型。只有找不到本地模型时才显示远程下载选项。
- **device**：`auto`、`mps`、`cuda` 或 `cpu`。Apple Silicon 上 `auto` 优先使用 MPS。
- **free_comfy_models**：加载 7.4 GiB Transformer 前卸载 ComfyUI 管理的其他模型。
- **keep_loaded**：在多次运行之间缓存 pipeline。

## 输出

- **pipeline**：传给放大节点的 pipeline 对象。

## 注意

节点会显示内存准备、权重加载、设备转移和就绪状态。命中缓存时会直接完成。

本节点只支持原版 BF16 模型。GGUF 和 INT8 ConvRot 权重使用不同的量化后端。
