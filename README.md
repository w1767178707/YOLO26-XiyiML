# YOLO26 · Rust + XiyiML

[![Windows and Linux](https://github.com/w1767178707/YOLO26-XiyiML/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/w1767178707/YOLO26-XiyiML/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/w1767178707/YOLO26-XiyiML?label=Release)](https://github.com/w1767178707/YOLO26-XiyiML/releases/tag/v0.2.0)
[![XiyiML](https://img.shields.io/badge/XiyiML-0.1.5--alpha-006A74)](https://github.com/w1767178707/XiyiML)
[![License](https://img.shields.io/badge/License-AGPL--3.0-4169A0)](LICENSE)

[English](README.en.md) · [下载 v0.2.0 程序](https://github.com/w1767178707/YOLO26-XiyiML/releases/tag/v0.2.0) · [25 份权重](#模型与数据) · [训练指南](docs/TRAINING.zh-CN.md) · [GPU 实测](docs/GPU.zh-CN.md) · [实现与验证](docs/TASKS.zh-CN.md)

用纯 Rust 和 [XiyiML](https://github.com/w1767178707/XiyiML) 在 Windows 和 Linux 上训练、验证和部署 YOLO26。五种任务均提供 **n、s、m、l、x** 五档模型。默认使用 CPU，可通过 Vulkan 加速网络前向与反向传播。

项目直接读写 **SafeTensors**，训练断点和部署权重使用同一种文件格式。运行时无需 Python、PyTorch 或 CUDA 工具包。

| 目标检测 | 实例分割 | 人体姿态估计 |
| :---: | :---: | :---: |
| ![检测到人物和雨伞](docs/prediction.png) | ![分别标出人物和雨伞的实例掩码](docs/images/segment.png) | ![人体关键点与骨架](docs/images/pose.png) |

同一张 [COCO8](https://docs.ultralytics.com/datasets/detect/coco8/) 验证图 `000000000036.jpg` 的三种预测结果。实例分割还会为每个目标单独保存二值掩码。

**v0.2.0** 将 CPU 和 Vulkan 后端同步到 [XiyiML 0.1.5-alpha](https://github.com/w1767178707/XiyiML/releases/tag/v0.1.5-alpha)，支持多输出求导、单卡 GPU 优化器、混合精度注意力和单机多卡训练。旧版 [v0.1.0](https://github.com/w1767178707/YOLO26-XiyiML/releases/tag/v0.1.0) 的 25 份权重和训练断点可直接复用，无需转换或重新下载。

## 快速开始

只做推理时，下载一个平台程序和一份权重即可。将一张待测图片命名为 `photo.jpg`，放入当前目录。以下示例运行 n 档目标检测，结果写入 `runs/detect/predict*`。

| 系统 | 程序 | 环境 |
| --- | --- | --- |
| Windows x64 | [yolo26.exe](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.2.0/yolo26.exe) | PowerShell |
| Linux x86-64 | [yolo26](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.2.0/yolo26) | glibc 2.28 或更高 |

### Windows PowerShell

```powershell
$release = "https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.2.0"
$weights = "https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0"
New-Item -ItemType Directory -Path bin, weights -Force | Out-Null
Invoke-WebRequest "$release/yolo26.exe" -OutFile bin/yolo26.exe
Invoke-WebRequest "$weights/yolo26n.safetensors" -OutFile weights/yolo26n.safetensors
.\bin\yolo26.exe predict source=photo.jpg
```

### Linux Bash

```bash
release=https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.2.0
weights=https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0
mkdir -p bin weights
curl -fL "$release/yolo26" -o bin/yolo26
curl -fL "$weights/yolo26n.safetensors" -o weights/yolo26n.safetensors
chmod +x bin/yolo26
./bin/yolo26 predict source=photo.jpg
```

`source` 可传单张图片或包含图片的目录，支持 JPEG、PNG、BMP 和 WebP。使用 `out=results` 指定目录，`predictions.json` 和标注图会一起保存。输入可以是原始图片，程序自动缩放和填充，并将坐标映射回原图。

## 模型与数据

点击表中规格下载对应的 `.safetensors`，保持文件名不变并放入 `weights/`。源码仓库只包含模型定义、配置和校验清单。训练和验证的示例数据按需下载，解压到 `datasets/` 下，例如 `datasets/coco8/images/val/`。

| 任务 | 命令 | n | s | m | l | x | 示例数据 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| 目标检测 | `detect` | [n](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26n.safetensors) | [s](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26s.safetensors) | [m](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26m.safetensors) | [l](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26l.safetensors) | [x](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26x.safetensors) | [COCO8](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip) |
| 实例分割 | `segment` | [n](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26n-seg.safetensors) | [s](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26s-seg.safetensors) | [m](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26m-seg.safetensors) | [l](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26l-seg.safetensors) | [x](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26x-seg.safetensors) | [COCO8-seg](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-seg.zip) |
| 姿态估计 | `pose` | [n](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26n-pose.safetensors) | [s](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26s-pose.safetensors) | [m](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26m-pose.safetensors) | [l](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26l-pose.safetensors) | [x](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26x-pose.safetensors) | [COCO8-pose](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-pose.zip) |
| 旋转框 | `obb` | [n](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26n-obb.safetensors) | [s](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26s-obb.safetensors) | [m](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26m-obb.safetensors) | [l](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26l-obb.safetensors) | [x](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26x-obb.safetensors) | [DOTA8](https://github.com/ultralytics/assets/releases/download/v0.0.0/dota8.zip) |
| 语义分割 | `semantic` | [n](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26n-sem.safetensors) | [s](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26s-sem.safetensors) | [m](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26m-sem.safetensors) | [l](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26l-sem.safetensors) | [x](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26x-sem.safetensors) | [Cityscapes8](https://github.com/ultralytics/assets/releases/download/v0.0.0/cityscapes8.zip) |

显式传入 `model` 时，程序会根据张量名称和形状识别任务、规格和类别数。省略 `model` 时，预测和验证默认使用所选任务的 n 档。以下命令在仓库根目录运行，Windows 将 `./bin/yolo26` 替换为 `.\bin\yolo26.exe`。

```bash
./bin/yolo26 segment predict source=photo.jpg conf=0.35
./bin/yolo26 predict model=weights/yolo26s-pose.safetensors source=photo.jpg
./bin/yolo26 obb predict source=aerial.jpg
./bin/yolo26 semantic predict source=street.jpg
./bin/yolo26 pose info --scale m
```

| 任务 | 预测文件中的字段 | 验证指标 |
| --- | --- | --- |
| 目标检测 | `class`、`score`、原图像素坐标 `xyxy` | 框 mAP |
| 实例分割 | 每个目标的 `mask` PNG 路径 | 掩码和框 mAP |
| 姿态估计 | `keypoints`，每个点为 `[x, y, score]` | OKS mAP 和框 mAP |
| 旋转框 | `obb` 为中心、宽高、弧度，`corners` 为四角坐标 | ProbIoU mAP |
| 语义分割 | 类别 ID 灰度图 `mask`、调色板 `palette` 和像素统计 `pixels` | 像素准确率、mIoU |

## 训练、验证与导出

先下载源码、`yolo26n-seg.safetensors` 与表中的 COCO8-seg 样例，确认 [数据配置](cfg/datasets/coco8-seg.yaml) 能找到 `datasets/coco8-seg/`。下面用两轮小尺寸训练检查断点恢复和部署流程。

```bash
./bin/yolo26 segment train model=weights/yolo26n-seg.safetensors epochs=1 batch=2 imgsz=128 out=runs/segment/demo
./bin/yolo26 train resume=runs/segment/demo/weights/last.safetensors epochs=2
./bin/yolo26 val model=runs/segment/demo/weights/best.safetensors
./bin/yolo26 export model=runs/segment/demo/weights/best.safetensors out=runs/segment/demo/deploy.safetensors
./bin/yolo26 predict model=runs/segment/demo/deploy.safetensors source=datasets/coco8-seg/images/val
```

- `epochs` 是目标总轮数。从零训练时省略 `model` 并指定 `scale`。自定义数据通过 `data=路径/data.yaml` 指定。
- `last.safetensors` 保存模型、EMA 和优化器状态。`best.safetensors` 对应最佳验证指标。部署导出会折叠 BN 并删除训练专用分支。
- 详见 [自有数据格式与微调](docs/TRAINING.zh-CN.md)、[默认训练参数](cfg/default.yaml) 和 [模型 YAML](cfg/models/26)。

## 使用 GPU

```bash
./bin/yolo26 devices
./bin/yolo26 predict source=photo.jpg device=gpu
./bin/yolo26 pose val device=gpu adapter=3050
```

先运行 `devices`，再按名称片段或编号选卡。下列训练示例使用 COCO8 和 n 档检测权重。两种训练方式任选其一。

```bash
./bin/yolo26 train device=gpu 'adapter=#0' gpu_optimizer=true optimizer=adamw amp=true model=weights/yolo26n.safetensors batch=2 imgsz=128 epochs=1
./bin/yolo26 train device=gpu 'adapter=#0,#1' model=weights/yolo26n.safetensors batch=4 imgsz=128 epochs=1
```

| 设置 | 计算位置和限制 |
| --- | --- |
| `device=gpu` | Vulkan 执行网络前向和反向，默认 CPU 更新参数。显卡初始化失败时明确报错。 |
| `gpu_optimizer=true` | 单卡 AdamW 或 SGD。参数、梯度累积、优化器状态和 EMA 驻留显存。检测类任务的分类 BCE 也在 GPU 计算。标签分配、其他损失、姿态流模型与解码仍在 CPU。 |
| `amp=true` | 在支持 `SHADER_F16` 的显卡上启用注意力前向的 F16 矩阵乘法，使用 F32 累加。卷积、参数和反向传播保持 F32。 |
| `'adapter=#0,#1'` | 单机多卡按样本拆分训练批次，各卡独立计算 BN，CPU 汇总梯度、更新参数并验证。与 `gpu_optimizer=true` 互斥。 |

这些选项在每次运行时指定，续训可切换设备。完整示例和显存注意事项见 [GPU 指南](docs/GPU.zh-CN.md)。

以下为 v0.2.0 在 Windows、i7-12700H 与 RTX 3050 Ti Laptop 4 GiB 上的 [n 档前向耗时](docs/benchmark-v0.2.0.log)。单张 640×640 合成输入，F32 部署模式，各预热一次后测五次取中位数。计入输入上传和输出读回，不计模型加载、解码或绘图。

| 任务 | CPU | Vulkan |
| --- | ---: | ---: |
| 目标检测 | 368.69 ms | 14.45 ms |
| 实例分割 | 508.47 ms | 22.73 ms |
| 姿态估计 | 429.11 ms | 20.76 ms |
| 旋转框 | 390.86 ms | 14.34 ms |
| 语义分割 | 283.56 ms | 10.13 ms |

[完整性能报告](docs/GPU.zh-CN.md) 包含各档测量与 CPU 对照。Linux 在无 GPU 直通的 QEMU 客机里验证了 CPU 路径，尚未实测 Linux 硬件 Vulkan。

## 从源码构建

需要 Rustup 和系统链接器。工程通过 [rust-toolchain.toml](rust-toolchain.toml) 固定 Rust 1.100.1。Windows 建议使用 MSVC C++ 生成工具，Linux 需安装系统编译工具链。

```bash
git clone https://github.com/w1767178707/YOLO26-XiyiML.git
cd YOLO26-XiyiML
cargo build --release --locked
cargo run --release --locked -- detect info --scale n
cargo test --release --locked -- --test-threads=1
```

构建结果位于 `target/release/`。只需要 CPU 时可用 `cargo build --release --locked --no-default-features`。默认测试不依赖模型下载或显卡。完整验收需要 25 份权重、五套示例数据和两张可用的 Vulkan 显卡，默认显卡还需支持 `SHADER_F16`。单卡或不支持 F16 时可按 [GPU 指南](docs/GPU.zh-CN.md) 分项测试。

```bash
cargo test --release --locked -- --include-ignored --nocapture --test-threads=1
cargo run --release --locked --example native
cargo run --release --locked --example gpu -- weights/yolo26n-seg.safetensors 640 3
```

[原生加载示例](examples/native.rs) 使用 XiyiML 的 `load_with_limits`。大模型需要同时提高文件字节数和元素数上限。[weights::open](src/weights.rs) 已处理这些限制、任务识别与断点加载。

## 验证记录

- Windows 版通过了 [75 项测试](docs/validation-v0.2.0.log)。25 份权重在融合前后共做了 50 组参考张量对照，最大绝对误差为 0.0003910。五个 n 档模型均从旧版第 2 轮断点在 GPU 上续训到第 3 轮，完成导出和混合精度验证。
- RTX 3050 Ti Laptop 与 Iris Xe 联合完成五类任务的双卡前向和反向。检测与语义分割还验证了在 CPU、单卡和双卡之间切换并续训。
- Linux x86-64 在 QEMU 中完成 [五任务推理与检测训练](docs/linux-v0.2.0.log)。使用相同输入和 n 档权重时，13 份图片与 JSON 的 SHA-256 均与 v0.1.0 一致。
- 样例验证集每项仅 4 张图片，用来检查工作流。尚未进行全数据集重训或完整基准评测。实现细节见 [YOLO26 和 XiyiML 调研](docs/RESEARCH.zh-CN.md) 与 [多任务结构和损失](docs/TASKS.zh-CN.md)。

## 来源、校验与许可

本工程参考 [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics/tree/v8.4.244/ultralytics) 和 [YOLO26 论文](https://arxiv.org/abs/2606.03748)。检测权重基于 [Ultralytics 预训练模型](https://github.com/ultralytics/assets/releases/tag/v8.4.0) 的 SafeTensors 归档，其余 20 份来自 [wzh19960613 的社区转存](https://huggingface.co/wzh19960613/yolo26-safetensors)，已比对仓库 LFS 摘要。程序不读取 `.pt`。

下载后可按 [程序摘要](cfg/binaries.sha256) 与 [权重摘要](cfg/weights.sha256) 核对 SHA-256。Windows 使用 `Get-FileHash`，Linux 使用 `sha256sum`。

项目采用 [AGPL-3.0](LICENSE)。随附的 [XiyiML Vulkan 扩展](vendor/xiyiml-gpu/UPSTREAM.md) 保留 [Apache-2.0](vendor/xiyiml-gpu/LICENSE) 许可。模型与数据另遵循各自来源的条款，参见 [Ultralytics](https://www.ultralytics.com/license)、[COCO](https://cocodataset.org/)、[Cityscapes](https://www.cityscapes-dataset.com/) 与 [DOTA](https://captain-whu.github.io/DOTA/)。
