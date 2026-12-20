# YOLO26 多任务实现和验收

v0.2.0 使用 [XiyiML 0.1.5-alpha](https://github.com/w1767178707/XiyiML/releases/tag/v0.1.5-alpha) 和同版本的 Vulkan 扩展，沿用 [Ultralytics 8.4.244](https://pypi.org/project/ultralytics/8.4.244/) 的模型定义与损失逻辑。架构、任务头和训练项分别对照 [YOLO26 配置](https://github.com/ultralytics/ultralytics/tree/v8.4.244/ultralytics/cfg/models/26)、[head.py](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/nn/modules/head.py)、[block.py](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/nn/modules/block.py)、[loss.py](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/utils/loss.py)、[tal.py](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/utils/tal.py) 和 [ops.py](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/utils/ops.py)。

## 模型尺寸和分支

下表为有训练分支的模型参数个数，含可训练参数，不含 BN 运行缓冲与优化器状态。按原始类别数统计。调整类别表或关键点形状后会发生变化。

| 规格 | Detect 80 类 | Segment26 80 类 | Pose26 17 点 | OBB26 15 类 | SemanticSegment 19 类 |
| --- | ---: | ---: | ---: | ---: | ---: |
| n | 2,572,280 | 3,126,280 | 3,679,464 | 2,652,984 | 1,632,902 |
| s | 10,009,784 | 11,505,800 | 11,809,352 | 10,531,832 | 6,503,142 |
| m | 21,896,248 | 27,112,072 | 24,222,664 | 23,493,688 | 14,317,670 |
| l | 26,299,704 | 31,515,528 | 28,626,120 | 27,897,144 | 17,867,110 |
| x | 58,993,368 | 70,693,800 | 62,731,860 | 62,661,528 | 40,157,702 |

[模型解析](../src/model/config.rs) 按各任务 YAML 计算深度、宽度和重复次数，复用 [XiyiML 模块](../src/model/blocks.rs)。水平框、实例分割、姿态与 OBB 共用 P3、P4、P5 特征和双头训练流程。步幅为 8、16、32，回归四个连续距离。训练时一对一分支对输入特征执行 detach。ProgLoss 将一对多分支权重从 0.8 线性降至 0.1，一对一取互补值。推理只走一对一分支，全局按类别分数选 top-k，无 NMS。

### XiyiML 多输出接口

[`Module::forward_multi`](../src/model/mod.rs) 接收单个 RGB 图像批次，调用形式为 `model.forward_multi(&[&x])?`，使用前引入 `xiyiml::nn::Module`。输入是 F32 的 `[B, 3, H, W]` 张量。返回值按下表排列，每组三个尺度都按 P3、P4、P5 排序。训练输出保留梯度依赖，推理时可在 `xiyiml::no_grad` 中调用，也可以使用 `infer_task` 或 `semantic`。

| 任务 | 推理输出 | 训练输出 |
| --- | --- | --- |
| 检测、姿态与旋转框 | 3 张一对一预测图 | 3 张一对一、3 张一对多预测图，姿态训练额外通道包含关键点不确定性 |
| 实例分割 | 3 张一对一预测图、原型图 | 3 张一对一、3 张一对多预测图、原型图和辅助语义输出 |
| 语义分割 | P3 主输出 | P3 主输出、P4 辅助输出 |

检测类任务的 `forward_train` 把同一批输出整理为具名字段。`Module::forward` 只用于推理，检测类任务返回按位置拼接的一对一预测，实例分割需要原型图时请选用多输出接口。

### 实例分割

[Proto26](../src/model/blocks.rs) 将 P4、P5 投影并上采样到 P3 后融合。转置卷积生成步幅 4 的 32 张原型图。每个候选位置有 32 个系数，P3 到 P5 各预测 116 通道。[训练](../src/loss/segment.rs) 结合掩码匹配、目标框内按面积归一的二元交叉熵以及辅助语义 BCE 和 Dice。一对一分支使用断开梯度的共享原型及辅助输出。

[预测](../src/detect.rs) 以 XiyiML 矩阵乘法组合系数和原型，双线性插值后按正值二值化，在预测框内裁剪，移除空掩码。还原到原始图像后以 0 和 255 编码。JSON 中每个实例的 `mask` 指向独立 PNG。验证以原型分辨率计算掩码 IoU，同时报告水平框指标。

### 姿态估计

COCO 模型每个位置预测 4 个距离、1 个分类分数和 17×3 个关键点数值。关键点坐标由原始偏移加网格中心再乘步幅得到，可见性使用 sigmoid。训练另有每个点 2 个不确定性分量。[关键点损失](../src/loss/pose.rs) 使用 OKS、可见性 BCE 和基于 [RealNVP](../src/loss/flow.rs) 的残差似然。导出时移除 sigma 和流模型。无可见度的自定义骨架支持二维坐标。17 点采用 COCO 连线，任意其他点数绘制散点。

输出 `keypoints` 为每个目标的 `[x, y, score]` 数组，坐标为原图像素。标签只有框面积，验证 OKS 使用框面积的 0.53 倍估计实例面积。COCO 17 点使用逐点 sigma，自定义点数采用均匀 sigma。

### 旋转框

[OBB26](../src/loss/obb.rs) 直接回归弧度。先旋转局部坐标中的中心偏移，再求图像中心和宽高。候选分配在目标局部轴判断内部点，损失包含 ProbIoU、局部距离 L1 和方向项。验证也用 ProbIoU 进行匹配。变换标签时在原始像素比例下拟合最小面积矩形。

JSON 中 `obb` 为 `[cx, cy, width, height, radians]`，角度规范到 `[0, π/2)`，跨越四分之一圆周时交换宽高。`corners` 是四个有序的原图角点，`xyxy` 为裁剪到图像范围的外接框。跨出切片的角点保留实际位置。

### 语义分割

独立的 [SemanticSegment](../cfg/models/26/yolo26-sem.yaml) 在 P3 输出每像素类别分数，训练另带 P4 辅助分支。[损失](../src/semantic.rs) 将 logits 按半像素中心双线性插值到输入尺寸，以交叉熵与整批 Dice 监督主头，辅助头交叉熵的系数为 0.4。XiyiML 自定义算子提供解析反向传播，忽略 ID 255。对 19 类且数据配置名为 cityscapes 或 cityscapes8 的数据启用类别权重。单通道时采用二元交叉熵和前景 Dice。

多类在上采样后取 argmax，二分类阈值为零。撤销填充后用最近邻还原类别 ID，原图叠加图与灰度 ID 图分开保存。验证统计有效像素准确率和真值中出现类别的 mIoU，二分类仅计算前景 IoU。

## 验证方式

混合精度、单机多卡、单卡驻留优化器和跨设备断点测试命令见 [GPU 指南](GPU.zh-CN.md)。

### v0.2.0 Linux CPU 验证

[Linux 验证日志](linux-v0.2.0.log) 包含输入文件摘要、运行输出和版本对照。最终 ELF 依赖的最高 glibc 符号版本为 `GLIBC_2.28`。实际运行使用 QEMU TCG、x86-64 客机、Linux 6.12.115 和 glibc 2.36。客机没有硬件 Vulkan 适配器，本次升级未实测 Linux GPU。

- **五任务推理**使用 n 档权重和 128×128 输入。逐一核对各任务的样例图片和 SafeTensors 文件后，运行检测、实例分割、姿态、旋转框和语义分割。输出的 5 个 JSON、5 张标注图、2 张实例掩码和 1 张语义 ID 图共 13 个文件，SHA-256 全部与 [v0.1.0 的相同输入](linux-all.log) 匹配。
- **训练和重载**使用 COCO8 的训练图 `000000000009.jpg` 和验证图 `000000000036.jpg`。检测 n 档、SGD、64×64、批量 1、关闭增强。第 1 轮保存最佳权重和训练断点，导出融合模型后在 128×128 下重载预测，再从 `last.safetensors` 续训到第 2 轮。最佳权重、导出模型与重载预测的 PNG 和 JSON 均匹配[历史记录](linux-train.log)。
- **跨版本续训**分别用 v0.1.0 和 v0.2.0 生成第 1 轮的 SGD 断点，再用 v0.2.0 恢复，两次都成功完成第 2 轮。两份 `results.csv` 逐字节相同，各轮含优化器状态的 `last.safetensors` 摘要存在差异。

这组检查覆盖文件兼容、模型执行和断点恢复。样本数量和输入尺寸不足以判断训练收敛或推理性能。

### v0.1.0 历史记录

以下日志和小样本结果保存自 2026 年 12 月 18 日的验证，使用 XiyiML `0.1.4-alpha`。对应模型规模和预训练权重保持不变。

1. 使用社区预训练 SafeTensors 和原检测 SafeTensors，在工程外用固定版本的官方模型严格匹配键和形状，生成 [参考张量](../tests/fixtures)。参考环境使用 PyTorch，项目构建、运行和回归测试只使用 Rust。固定输入为 `[1,3,64,96]`，第 i 个元素为 `((i*37+11)%256)/255`。检测类按锚点连接三个尺度。实例分割另比较全部原型，语义分割比较整张主分支输出。
2. [检测对照](../tests/model.rs) 和 [多任务对照](../tests/tasks.rs) 同时验证参数量、未融合与融合后输出。本次 50 组最大绝对误差为 0.0003910。数值对照检验的是相同权重下的网络计算，权重仓库来源另见 [README](../README.md)。
3. [损失检查](../src/loss/checks.rs) 含空样本、重叠掩码、不可见关键点、二维点、细长旋转目标和官方损失与梯度统计。独立语义损失测试覆盖二分类、多类和 19 类。n 档四个新增任务加载预训练权重后，CPU 与 Vulkan 的单批损失最大绝对差约 0.0001。
4. [Windows 全量测试日志](validation.log) 包含 25 个模型在 RTX 3050 Ti Laptop GPU 上各用两张真实样例、96×96 输入做前向、反向并遍历参数梯度的记录。另以 n 档、128×128、batch 2 完成五项任务的 [单轮微调、续训到第 2 轮、部署导出及 CPU 回读](gpu-train.log)。详见 [Vulkan 实现与分项测速](GPU.zh-CN.md)。
5. Linux 使用 x86-64 ELF，glibc 所需最高版本符号为 2.28。在 QEMU TCG、Linux 6.12.115、glibc 2.36 客机实跑 [五任务预测](linux-all.log)、[检测训练](linux-train.log)、[其余四任务训练](linux-task-training.log)。各用一张训练图和一张验证图做 64×64 单轮 SGD，保存最佳与断点权重，导出并重载预测。OBB 短训后样例的最高分约 0.1704，默认阈值下为空，[降低阈值至 0.01](linux-obb-training-001.log) 后得到 9 个候选。训练流程测试不用于评价收敛。
6. [两平台 CPU 对照](windows-compare.log) 用相同 n 档预训练权重、五张同名输入图片和 128×128 输入，13 个结果文件 SHA-256 一致。不同硬件和驱动下的浮点结果可能有差异。Linux 虚拟机未提供硬件 Vulkan 适配器，GPU 性能和反向测试由 Windows 实机完成。

### v0.1.0 Windows Vulkan 小样本结果

五套数据各取 4 张验证图。每档使用预训练权重、方形 640×640、批量 1。前四项为各自 mAP50–95，阈值 0.001，最多 300 个候选。最后一列为语义 mIoU。[原始日志](validation-640.log) 还记录了 precision、recall、mAP50、伴随框指标与像素准确率。这个样例规模只适合检验工作流。

| 规格 | 水平框 | 实例掩码 | 关键点 | 旋转框 | 语义 mIoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| n | 0.70088 | 0.55391 | 0.47026 | 0.90198 | 0.52877 |
| s | 0.66899 | 0.58905 | 0.47070 | 0.87937 | 0.57906 |
| m | 0.75435 | 0.56867 | 0.55813 | 0.91007 | 0.61191 |
| l | 0.73406 | 0.57836 | 0.64898 | 0.91081 | 0.63185 |
| x | 0.75191 | 0.63619 | 0.70408 | 0.90165 | 0.64895 |

数据分配、图像重采样、掩码栅格化、AP 匹配和数值精度均可能影响结果。这里没有跑完整 COCO、DOTA 或 Cityscapes 基准，也没有在 4 GiB 显卡上验证每一档的 640×640 训练显存。
