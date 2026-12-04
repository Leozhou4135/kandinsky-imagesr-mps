<p align="center">
  <a href="README.md">English</a> |
  <strong>简体中文</strong>
</p>

<h1 align="center">Kandinsky ImageSR 2.0 MPS for ComfyUI</h1>

<p align="center">
  在 Apple Silicon 上原生运行原版 BF16 Kandinsky ImageSR 2.0 Diffusers 模型。
</p>

<p align="center">
  <a href="https://www.comfy.org/">
    <img alt="ComfyUI 自定义节点" src="https://img.shields.io/badge/ComfyUI-Custom%20Node-2f80ed?style=flat-square">
  </a>
  <a href="https://pytorch.org/">
    <img alt="PyTorch 2.6+" src="https://img.shields.io/badge/PyTorch-2.6%2B-ee4c2c?style=flat-square&logo=pytorch&logoColor=white">
  </a>
  <img alt="Apple Silicon MPS" src="https://img.shields.io/badge/Apple%20Silicon-MPS-111111?style=flat-square&logo=apple&logoColor=white">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white">
  <a href="LICENSE">
    <img alt="MIT 许可证" src="https://img.shields.io/github/license/Leozhou4135/kandinsky-imagesr-mps?style=flat-square">
  </a>
  <a href="https://github.com/Leozhou4135/kandinsky-imagesr-mps/stargazers">
    <img alt="GitHub stars" src="https://img.shields.io/github/stars/Leozhou4135/kandinsky-imagesr-mps?style=flat-square&logo=github">
  </a>
</p>

本项目为原版 BF16
[Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)
模型提供 ComfyUI 加载器与放大节点。节点直接调用上游
`KandinskyImageSRPipeline`，不会覆盖官方 `kandinsky-imagesr` 节点。

> [!NOTE]
> 这不是文生图采样模型。它没有提示词、种子、采样器、CFG 或步数参数，而是
> 一次性完成原分辨率增强，以及 `x2`/`x4` 超分辨率。

## ✨ 功能特点

- 通过 PyTorch 和 Diffusers 在 Apple Silicon MPS 上推理。
- 支持原分辨率 `x1` 增强，以及 `x2`/`x4` 放大。
- 自动扫描 `models/diffusers` 中配置的本地模型。
- 支持 pipeline 缓存，也可以每次运行后释放内存。
- 原生 ComfyUI 进度条，覆盖模型加载、图片批次和图块处理。
- 在每个图块开始前检查取消请求。
- 使用 ComfyUI 标准 `IMAGE` 输入与输出。
- 提供中英文文档、应用内帮助和示例工作流。

## ✅ 兼容性

| 项目 | 支持情况 |
|---|---|
| 模型 | 原版 BF16 `kandinskylab/Kandinsky-ImageSR-2.0` |
| Apple Silicon | MPS |
| NVIDIA | 支持原生 BF16 的 CUDA |
| 回退 | CPU，速度明显更慢 |
| GGUF | 不支持 |
| INT8 ConvRot | 不支持 |

> [!IMPORTANT]
> MPS 已在 64 GB 统一内存的 Apple M2 Max 上测试。内存较小的设备可能可以运行
> `x1` 或 `x2`；`x4` 可能需要更多内存。

## 📦 安装

### ComfyUI Manager

节点发布到 Comfy Registry 后，可在 Manager 中安装
`kandinsky-imagesr-mps`，然后重启 ComfyUI。

### 手动安装

在 ComfyUI 根目录执行：

```bash
git clone https://github.com/Leozhou4135/kandinsky-imagesr-mps.git \
  custom_nodes/kandinsky-imagesr-mps
python -m pip install -r \
  custom_nodes/kandinsky-imagesr-mps/requirements.txt
```

安装依赖后重启 ComfyUI。

## 🧠 模型配置

推荐的本地模型路径：

```text
ComfyUI/models/diffusers/Kandinsky-ImageSR-2.0
```

加载器会在 ComfyUI 启动时扫描所有配置的 `diffusers` 目录，并列出包含
`model_index.json` 的文件夹。存在本地模型时，模型下拉框只显示本地选项；
只有未找到本地模型时才显示远程下载选项。

### 下载与校验

```bash
bash custom_nodes/kandinsky-imagesr-mps/download_model.sh
```

脚本需要：

- `hf`，随 Python 依赖一起安装
- `aria2c`，macOS 可使用 `brew install aria2` 安装
- `shasum`

脚本已固定模型 revision 和主 Transformer 的 SHA-256。

```text
Transformer 预期 SHA-256：
ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af
```

## 🧩 节点

### 加载 Kandinsky ImageSR 2.0（MPS/BF16）

| 参数 | 说明 |
|---|---|
| `model` | 从 `models/diffusers` 自动发现的本地 Diffusers 模型。 |
| `device` | `auto` 依次优先选择 MPS、CUDA、CPU。 |
| `free_comfy_models` | 加载 7.4 GiB Transformer 前，卸载 ComfyUI 管理的其他模型。 |
| `keep_loaded` | 在多次运行间缓存 pipeline；关闭后每次运行结束都会释放模型。 |

加载节点会显示内存准备、权重加载、设备转移和就绪状态。命中缓存时会直接显示
缓存加载完成。

### 使用 Kandinsky ImageSR 2.0 放大（MPS/BF16）

| 参数 | 说明 |
|---|---|
| `pipeline` | 加载节点的输出。 |
| `image` | ComfyUI 标准图片输入；批次会逐张处理。 |
| `scale` | `x1` 保持尺寸；`x2`/`x4` 将宽高放大 2 倍或 4 倍。 |
| `tile_size` | 输出图块边长。当前 pinned 模型要求 `1024`；兼容的非 baked bundle 可使用能被所选倍率整除的其他值。 |
| `creativity` | 细节增强强度，范围 `0-8`。数值越高，越可能改变人脸、文字和纹理。 |
| `overlap` | 图块重叠比例。数值越高，接缝越少，但处理越慢。 |

当前 pinned 模型请保持 `tile_size=1024`。兼容的非 baked bundle 可以支持其他
尺寸；较小图块降低峰值内存，较大图块有利于吞吐和连续性，但会占用更多内存。

运行时会显示当前图片和图块：

```text
Image 1/2 | Tile 3/8 | x2 | MPS
```

进度条覆盖整个批次的所有图块，并会在图块推理之间检查取消请求。

## 🚀 快速开始

1. 下载模型，或让远程回退自动下载。
2. 重启 ComfyUI，使模型下拉框刷新。
3. 打开
   [`example_workflows/Kandinsky_ImageSR_2_MPS.json`](example_workflows/Kandinsky_ImageSR_2_MPS.json)。
4. 选择输入图片。
5. 保持 `device=auto`。
6. 从 `scale=x2`、`tile_size=1024`、`creativity=4`、`overlap=0.25` 开始。

## ⚙️ 推荐参数

| 目标 | Scale | Creativity | Overlap |
|---|---:|---:|---:|
| 忠实修复 | `x1` | `0-2` | `0.25` |
| 常规增强 | `x2` | `3-4` | `0.25` |
| 强化细节 | `x4` | `2-4` | `0.25-0.4` |
| 减少图块接缝 | 当前倍率 | 当前值 | `0.35-0.45` |

## 🛠️ 故障排查

### 本地模型没有出现在下拉框

确认以下文件存在：

```text
models/diffusers/Kandinsky-ImageSR-2.0/model_index.json
```

添加模型或修改模型路径后，需要重启 ComfyUI。

### MPS 报告不支持的操作

尝试更新 PyTorch 和 macOS。作为最后的兼容方案，可使用以下命令启动：

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python main.py
```

CPU 回退会明显更慢。

### 内存压力或内存不足

- 保持 `free_comfy_models` 开启。
- 在大型工作流之间切换时，关闭 `keep_loaded`。
- 优先尝试 `x1` 或 `x2`，再尝试 `x4`。
- 关闭其他占用大量统一内存的应用。

### 出现 PyTorch RMSNorm dtype 警告

这表示 PyTorch 因激活值和权重 dtype 不同，跳过了融合 MPS 内核。该警告在
已测试的 MPS 路径中不会中断推理。

## 🧪 开发

```bash
python -m py_compile __init__.py nodes.py
python -m unittest discover -s tests -v
python -m json.tool \
  example_workflows/Kandinsky_ImageSR_2_MPS.json > /dev/null
comfy node validate
```

项目使用语义化版本。发布前同步更新 `pyproject.toml`、`__init__.py` 和
`CHANGELOG.md`。Registry 发布步骤见 [`RELEASING.md`](RELEASING.md)。

## 🤝 参与贡献

欢迎提交 Issue 和 Pull Request。反馈问题时，请附上 macOS 版本、Apple Silicon
型号、统一内存大小、PyTorch 版本、使用的 Scale，以及相关 ComfyUI 日志。

- [报告问题](https://github.com/Leozhou4135/kandinsky-imagesr-mps/issues)
- [提交 Pull Request](https://github.com/Leozhou4135/kandinsky-imagesr-mps/pulls)

## 📄 许可证与致谢

本项目封装代码采用 MIT 许可证。第三方归属信息见 [`LICENSE`](LICENSE) 和
[`NOTICE.md`](NOTICE.md)。

- Kandinsky ImageSR 模型与运行时：
  <https://github.com/kandinskylab/kandinsky-image-sr>
- 模型权重：
  <https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0>
