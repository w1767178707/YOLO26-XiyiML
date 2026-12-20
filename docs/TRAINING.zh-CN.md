# YOLO26 训练、验证与部署

v0.2.0 使用 XiyiML `0.1.5-alpha`。从仓库根目录运行 `cargo build --release --locked`，程序位于 `target/release/`。从 [模型与数据](../README.md#模型与数据) 下载所需任务的 SafeTensors 和示例数据，分别放入 `weights/` 和 `datasets/`。已有 v0.1.0 的权重可以直接使用。

以下 PowerShell 示例用 COCO8-seg 做短程微调，第一轮在单卡上运行 AdamW，第二轮通过同一份断点切换到 CPU 更新参数。Linux 使用 Bash 时，将 `$yolo = ...` 换成 `yolo=./target/release/yolo26`，其余命令行首的 `& $yolo` 换成 `"$yolo"`。自有数据通过 `--data datasets/myset/data.yaml` 指定。

```powershell
$yolo = "./target/release/yolo26.exe"
& $yolo devices
& $yolo segment train --device gpu --adapter '#0' --gpu-optimizer --optimizer adamw --model weights/yolo26n-seg.safetensors --epochs 1 --batch 2 --imgsz 128 --out runs/segment/demo
& $yolo train --resume runs/segment/demo/weights/last.safetensors --epochs 2 --device gpu
& $yolo val --model runs/segment/demo/weights/best.safetensors --device gpu
& $yolo export --model runs/segment/demo/weights/best.safetensors --out runs/segment/demo/deploy.safetensors
& $yolo predict --model runs/segment/demo/deploy.safetensors --source datasets/coco8-seg/images/val
```

* 从零训练时省略 `--model`，例如 `pose train --scale s --epochs 50 --batch 2 --imgsz 320 --device gpu`。预训练模式保留分类塔宽度，按去掉首尾空白并转小写的名称迁移重合类别。新类别采用初始化参数。纯数字占位类别表在数量一致时沿用原顺序。姿态数据改变骨架大小或维数时重新初始化关键点分支。
* 训练默认写入 `runs/<task>/train*`，生成 `args.yaml`、`results.csv`、`weights/best.safetensors` 与 `weights/last.safetensors`。最佳指标为检测或旋转框的 mAP50–95、实例分割或姿态的任务 mAP50–95 与框 mAP50–95 之和、语义分割的 mIoU。
* `--resume` 恢复原始参数、EMA、优化器、学习率配置、更新次数与已完成轮数。`--epochs` 表示总轮数。跨机器时用 `--data` 指明数据集的当前路径。改变总轮数会改变后续学习率及 ProgLoss 日程。
* `export` 折叠卷积与 BN，去掉训练专用分支并冻结参数。部署文件可直接供本工程的 `predict`、`val`、`weights::open` 使用。继续训练须保留未融合的权重。
* [默认训练参数](../cfg/default.yaml) 编译进程序。传 `--cfg cfg/default.yaml` 可在运行时改用文件配置，命令行参数优先。图结构来自 [五份模型 YAML](../cfg/models/26)，修改这部分需要重新构建。
* 可选优化器为 `musgd`、`sgd`、`adamw`。自动模式估算迭代次数，超过 10,000 次选择 MuSGD，其余使用 AdamW。训练包括 warmup、线性学习率、梯度累积、梯度裁剪和 EMA。每轮结束提交剩余梯度。
* 输入边长须为 32 的倍数，训练至少 64。默认增强包含缩放平移、HSV 和水平翻转。检测类任务支持四图 Mosaic，最后 10 轮关闭。短训练可用 `--close-mosaic 0` 保留 Mosaic。`--no-augment` 关闭增强。姿态水平翻转需要 `flip_idx`。

## 训练设备与断点

- `--device gpu` 将网络前向与反向交给 Vulkan。常规训练在 CPU 上运行优化器。全程使用 CPU 时，省略所有 GPU 选项即可。
- `--gpu-optimizer` 仅限单卡。推荐显式指定 `--optimizer adamw` 或 `--optimizer sgd`。自动模式选到 MuSGD 时，去掉 `--gpu-optimizer` 即可继续使用 MuSGD。单卡驻留模式把参数、梯度、动量和动态 EMA 保留在显存，分类 BCE 也在 GPU 上计算。标签分配、姿态流模型、独立语义分割损失以及框回归、掩码和关键点损失仍使用 CPU。
- 单机多卡使用 `--device gpu --adapter '#0,#1'`。`--batch` 是所有显卡合计的样本数。各卡独立计算本地 BN，CPU 按分片大小合并统计量并汇总梯度。多卡训练不能与 `--gpu-optimizer` 同用。多卡训练每轮结束后由 CPU 做验证。单独执行 `predict` 或 `val` 时可以选择一张显卡。
- 选中支持 `SHADER_F16` 的 GPU 后，可用 `--amp` 在注意力前向中启用原生 F16 矩阵乘法。其他计算范围及硬件要求见 [GPU 指南](GPU.zh-CN.md)。
- 断点保存优化器种类和训练进度。每次运行需重新指定设备、显卡编号、`--amp` 和 `--gpu-optimizer` 等执行选项。上例第二轮仍在 GPU 运行网络，优化器切回 CPU。若想继续在显卡上更新参数，在续训命令中补上 `--gpu-optimizer`。
- 保持相同的优化器种类和有效权重衰减，AdamW 和 SGD 断点可以在 CPU 与 GPU 优化器之间切换。设备端使用 F32 动量，保存时转换为 CPU 兼容的 F64，跨设备续训会有舍入差异。更改批量可能改变按梯度累积缩放的权重衰减。需要更换优化器或重新安排训练时，可用 `--model` 载入未融合的权重启动新实验。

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
