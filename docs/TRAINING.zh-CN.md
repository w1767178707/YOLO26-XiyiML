# YOLO26 训练、验证与部署

从 [Release](https://github.com/w1767178707/YOLO26-XiyiML/releases/tag/v0.1.0) 下载对应平台的程序与任务权重，分别放进工程根目录的 `bin/` 和 `weights/`。从源码构建的程序位于 `target/release/`。运行示例前将所需数据集解压到 `datasets/`。请在仓库根目录执行命令。

以下为 Windows 的短程微调示例。Linux 将程序名换为 `./bin/yolo26`。切换任务时替换权重文件，默认数据集见 [任务表](../README.md#模型与数据)。自有数据通过 `--data datasets/myset/data.yaml` 指定。

```powershell
.\bin\yolo26.exe segment train model=weights/yolo26n-seg.safetensors epochs=1 batch=2 imgsz=128 device=gpu out=runs/segment/demo
.\bin\yolo26.exe train resume=runs/segment/demo/weights/last.safetensors epochs=2 device=gpu
.\bin\yolo26.exe val model=runs/segment/demo/weights/best.safetensors device=gpu
.\bin\yolo26.exe export model=runs/segment/demo/weights/best.safetensors out=runs/segment/demo/deploy.safetensors
.\bin\yolo26.exe predict model=runs/segment/demo/deploy.safetensors source=datasets/coco8-seg/images/val
```

* 从零训练时省略 `--model`，例如 `pose train --scale s --epochs 50 --batch 2 --imgsz 320 --device gpu`。预训练模式保留分类塔宽度，按去掉首尾空白并转小写的名称迁移重合类别。新类别采用初始化参数。纯数字占位类别表在数量一致时沿用原顺序。姿态数据改变骨架大小或维数时重新初始化关键点分支。
* 训练默认写入 `runs/<task>/train*`，生成 `args.yaml`、`results.csv`、`weights/best.safetensors` 与 `weights/last.safetensors`。最佳指标为检测或旋转框的 mAP50–95、实例分割或姿态的任务 mAP50–95 与框 mAP50–95 之和、语义分割的 mIoU。
* `--resume` 恢复原始参数、EMA、优化器、学习率配置、更新次数与已完成轮数。`--epochs` 表示总轮数。跨机器时用 `--data` 指明数据集的当前路径。改变总轮数会改变后续学习率及 ProgLoss 日程。
* `export` 折叠卷积与 BN，去掉训练专用分支并冻结参数。部署文件可直接供本工程的 `predict`、`val`、`weights::open` 使用。继续训练须保留未融合的权重。
* [默认训练参数](../cfg/default.yaml) 编译进程序。传 `--cfg cfg/default.yaml` 可在运行时改用文件配置，命令行参数优先。图结构来自 [五份模型 YAML](../cfg/models/26)，修改这部分需要重新构建。
* 可选优化器为 `musgd`、`sgd`、`adamw`。自动模式估算迭代次数，超过 10,000 次选择 MuSGD，其余使用 AdamW。训练包括 warmup、线性学习率、梯度累积、梯度裁剪和 EMA。每轮结束提交剩余梯度。
* 输入边长须为 32 的倍数，训练至少 64。默认增强包含缩放平移、HSV 和水平翻转。检测类任务支持四图 Mosaic，最后 10 轮关闭。短训练可用 `--close-mosaic 0` 保留 Mosaic。`--no-augment` 关闭增强。姿态水平翻转需要 `flip_idx`。

## 数据集格式

```text
datasets/myset/
  data.yaml
  images/train/001.jpg
  images/val/002.jpg
  labels/train/001.txt
  labels/val/002.txt
```

```yaml
path: .
train: images/train
val: images/val
names: [person, helmet]
```

`path` 相对于数据 YAML 所在目录。训练和验证可指定目录、图像路径列表或清单文件，清单相对路径基于清单目录。类别编号从 0 开始。文本标注每行一个实例，位置按原图宽高归一化。具体可对照 [样例配置](../cfg/datasets)。

| 任务 | 标注 |
| --- | --- |
| 检测 | `class cx cy width height` |
| 实例分割 | `class x1 y1 x2 y2 x3 y3 ...`，沿边界依次列出至少三个顶点 |
| 姿态 | 水平框后接 K 组 `x y v` 或 `x y`。在 YAML 定义 `kpt_shape: [K, 3]` 或 `[K, 2]`。`v` 为 0、1、2，0 表示未标注 |
| 旋转框 | `class x1 y1 x2 y2 x3 y3 x4 y4`，依次给出四个角，允许 DOTA 切片越界 |
| 语义分割 | 在 `masks/train`、`masks/val` 放同名 8 位单通道 PNG，0 起的类别 ID，255 忽略。单通道二分类为 0 背景、1 前景。可写 `masks_dir` 与 `label_mapping`。没有掩码目录时支持从实例多边形生成语义标签，多类自动追加背景 |

## 结果文件

| 文件 | 内容 |
| --- | --- |
| `args.yaml` | 当前实验的参数 |
| `results.csv` | 每轮训练损失、学习率与对应任务的验证指标 |
| `weights/best.safetensors` | 验证指标最佳的 EMA 权重 |
| `weights/last.safetensors` | 支持续训的最近一轮断点 |
| `predictions.json` | 原图尺寸、类别名和预测结果，掩码路径相对于 JSON 所在目录 |

## 迁移训练检查

1. 用 `info` 确认模型结构和大小，数据 YAML 的任务格式要和权重匹配。
2. 先以 `epochs=1 batch=2 imgsz=128` 跑通数据加载、反向传播和验证。输入边长须为 32 的倍数。小尺寸短训只用于检查流程。
3. 用 `val model=... data=...` 检查导出前后的结果。自有数据验证需要显式传入同一份数据 YAML。
4. 恢复训练用 `train resume=... epochs=...`，不要同时传入 `model` 和 `resume`。对跨系统迁移的断点，用 `data` 指定当前平台路径。
