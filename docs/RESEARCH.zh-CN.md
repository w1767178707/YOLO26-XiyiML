# YOLO26 与 XiyiML 技术核对

模型结构和训练配方的初次核对日期为 2026 年 12 月 17 日。本文保留当时使用的 YOLO26 参考版本，并将 XiyiML 依赖与执行路径更新至本工程 v0.2.0。五个规格共享网络定义，训练保留双分支，部署只执行一对一分支。操作命令见 [README](../README.md)。

## 1. 版本与范围

| 核对对象 | 本次使用的依据 | 解决的问题 |
| --- | --- | --- |
| YOLO26 方法 | Jocher 等，[论文 v1](https://arxiv.org/html/2606.03748v1)，2026-06-02 | 架构动机、消融、训练配方和 COCO 基准 |
| Ultralytics | [8.4.244 发布包](https://pypi.org/project/ultralytics/8.4.244/) 与 [同版本源码](https://github.com/ultralytics/ultralytics/tree/v8.4.244/ultralytics) | 固定模型解析、标签分配、损失和后处理的具体行为 |
| 检测预训练权重 | [Ultralytics 官方模型库](https://huggingface.co/Ultralytics/YOLO26/tree/main) 与 [官方资产发布](https://github.com/ultralytics/assets/releases/tag/v8.4.0) | 核对模型命名、参数布局与实际权重。资产发布号和库版本号分别记录 |
| XiyiML | [crates.io 0.1.5-alpha](https://crates.io/crates/xiyiml/0.1.5-alpha)、[官方预发布](https://github.com/w1767178707/XiyiML/releases/tag/v0.1.5-alpha) 与 [源码版本 55c42a7](https://github.com/w1767178707/XiyiML/tree/55c42a71c798733f642c27142b4dec244e13f61e) | 核对 Rust 接口、CPU 包、Vulkan 扩展与本地适配 |

v0.2.0 将 [CPU 核心](../Cargo.toml) 和 [Vulkan 扩展](../vendor/xiyiml-gpu/Cargo.toml) 从 `0.1.4-alpha` 同步升级至 `0.1.5-alpha`，要求 Rust 1.100 或更高版本。[Cargo.lock](../Cargo.lock) 锁定 crates.io 的 CPU 包。Vulkan 扩展取自同一版本的官方源码压缩包。两份文件的 SHA-256 和本地修改清单见 [UPSTREAM.md](../vendor/xiyiml-gpu/UPSTREAM.md)。训练端沿用本项目的 SafeTensors 断点格式，预训练权重无需转换。

本文重点说明 [P3–P5 Detect](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/cfg/models/26/yolo26.yaml#L7-L54) 的共同骨干和检测分支。2026 年 12 月 18 日增补了 [四项任务的结构、损失与验证](TASKS.zh-CN.md) 和 [GPU 实测](GPU.zh-CN.md)。当前支持检测、实例与语义分割、姿态和旋转框。分类、深度、开放词汇及 P2/P6 等其他变体没有纳入。

## 2. 五个规格如何生成

下表按 80 类、标准三通道输入统计。双头参数列由交付的五份 SafeTensors 文件头逐项汇总 `weight` 和 `bias` 得到，与官方 YAML 逐档一致。部署参数列已在 Rust 中移除一对多分支、折叠 BatchNorm 后实际统计。两列均排除运行均值、运行方差和批次计数。GFLOPs 是官方 YAML 对双头结构的标注。

| 规格 | 深度 / 宽度 / 通道上限 | P3 / P4 / P5 输入 Detect 的通道数 | 双头参数 | 融合部署参数 | YAML GFLOPs |
| --- | --- | --- | ---: | ---: | ---: |
| n | 0.50 / 0.25 / 1024 | 64 / 128 / 256 | 2,572,280 | 2,408,932 | 6.1 |
| s | 0.50 / 0.50 / 1024 | 128 / 256 / 512 | 10,009,784 | 9,496,140 | 22.8 |
| m | 0.50 / 1.00 / 512 | 256 / 512 / 512 | 21,896,248 | 20,411,132 | 75.4 |
| l | 1.00 / 1.00 / 512 | 256 / 512 / 512 | 26,299,704 | 24,807,420 | 93.8 |
| x | 1.00 / 1.50 / 512 | 384 / 768 / 768 | 58,993,368 | 55,725,948 | 209.5 |

[Rust 构建器](../src/model/config.rs) 读取[随包 YAML](../cfg/models/26/yolo26.yaml)，遵循上游 [parse_model 第 2174–2196 行](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/nn/tasks.py#L2174-L2196)。先对基础通道取上限，再乘宽度系数，最后向上对齐到 8 的倍数。重复数按深度缩放，取整时遵循偶数舍入，至少保留一次。

有三处仅比较模型名称或输出形状很容易遗漏。

* **m 与 l 的输出通道相同**，两者通过内部重复次数区分。以第 2 层为例，l 包含第二个子块，m 只包含一个。m、l、x 还会把早期 C3k2 的内部结构切到 C3k。
* **x 的 P5 有 768 个通道**，计算式为 `min(1024, 512) × 1.5`。把上限放在缩放之后会使权重形状错误。
* 所有规格都在**第 22 层启用注意力**。[C3k2 第 1079–1116 行](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/nn/modules/block.py#L1079-L1116) 中，`attn` 的优先级高于 `c3k`。该层使用 Bottleneck 接 PSABlock。

## 3. 沿一张 640 × 640 图检查网络

| YAML 层号 | 运算与关键连接 | 空间尺寸 |
| --- | --- | --- |
| 0–8 | 卷积下采样、C3k2。保留第 4、6 层供后续拼接 | 320 → 160 → 80 → 40 → 20 |
| 9–10 | 带残差的 SPPF、C2PSA | 20 × 20 |
| 11–16 | 两次最近邻上采样，分别与第 6、4 层拼接，C3k2 融合 | 40 → 80 |
| 17–22 | 两次步幅 2 卷积，分别与第 13、10 层拼接，最后加入注意力 | 40 → 20 |
| 23 | 同时读取第 16、19、22 层，步幅依次为 8、16、32 | 80² + 40² + 20² = 8,400 个位置 |

[SPPF 第 211–252 行](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/nn/modules/block.py#L211-L252) 的入口卷积关闭激活，连续三次 5 × 5 最大池化，拼接原特征和三个池化结果，投影后与输入相加。官方 CPU 路径可拆成横、竖两次池化，Rust 直接使用方形池化。两者的最大值定义相同，反向时需注意并列最大值的位置选择。

[C2PSA](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/nn/modules/block.py#L1452-L1503) 只在一半隐藏通道上做空间注意力。[Attention](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/nn/modules/block.py#L1310-L1345) 按头拆 Q、K、V，Q 和 K 各用半个头宽，V 用完整头宽。V 还进入深度卷积，提供局部位置信息。对应的 [Rust 网络块](../src/model/blocks.rs) 和 [XiyiML 张量执行逻辑](../src/model/mod.rs) 共同决定这些运算。将输入边长翻倍会使该层位置数变为 4 倍，显式注意力分数矩阵的元素数变为 16 倍，评估大分辨率时应额外测量峰值内存。

### 检测头与坐标

[上游 Detect](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/nn/modules/head.py#L121-L204) 在每个尺度上分别预测框和类别。分类路径由两组深度卷积与逐点卷积组成。训练使用同构、参数独立的两套头，一对多分支向主干提供梯度，一对一分支读取切断梯度的特征，仍可更新自身参数。

`reg_max=1` 让框回归直接输出左、上、右、下四个距离。每个位置含 `4 + nc` 个数，80 类时为 84，不额外预测目标存在概率。Rust 的 `infer` 返回三张原始特征图，`Module::forward` 将其展平拼成 `[B, 84, 8400]`。二者都在解码之前。

例如，步幅 8、从零开始的第 2 列第 3 行，其位置中心为 `(2.5, 3.5)`。若四个距离恰好均为 1，输入图像上的框为 `[12, 20, 28, 36]`。解码后再减去填充偏移、除以缩放倍率并裁到原图边界。

[官方后处理](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/nn/modules/head.py#L249-L296) 先按每个位置最高类分选位置，再对类别展开取前 k。[本工程](../src/detect.rs) 将类别 logits 过 sigmoid，筛掉低分条目，在全部位置与类别组合上选前 k。对默认按类别选择的路径，两种方法在无并列分数时给出相同结果。一个位置可能有多个类别入选，分数相同时排序可有差异。默认一对一推理不做 NMS。

## 4. 训练中影响复现的细节

### 两个分支如何选择正样本

[E2ELoss 第 1270–1302 行](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/utils/loss.py#L1270-L1302) 给一对多头设置前 10 个候选，一对一头先取 7 个，解决多个真值争夺同一位置的冲突后，再为每个真值保留至多 1 个。分配分数为 `sqrt(目标类概率) × max(CIoU, 0)^6`。详见 [TAL 打分](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/utils/tal.py#L229-L256) 和 [冲突处理](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/utils/tal.py#L363-L385)。

### STAL 的候选窗口在论文和源码中有何差别

[论文第 4.1 节](https://arxiv.org/html/2606.03748v1#S4.SS1) 描述的是将小于 8 像素的边扩大到 16 像素。8.4.244 [取第二级步幅作为下限](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/utils/tal.py#L54-L59)，[对小于该值的边统一扩张](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/utils/tal.py#L324-L351)。[Rust 损失实现](../src/loss.rs) 采用后者，因此 12 × 20 的真值框会使用同中心的 16 × 20 窗口筛选位置，计算重叠和回归时仍使用 12 × 20。扩大窗口有助于覆盖小目标，低重叠和多目标冲突仍会影响最终正样本。

### 三项损失与渐进权重

每个分支分别计算 CIoU 损失、带 logits 的二元交叉熵、按图像宽高归一化的四边 L1 损失。默认系数分别为 7.5、0.5、1.5。上游仍沿用 [配置键 dfl](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/cfg/default.yaml#L105-L108)，在这个模型中它控制 [L1 项](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/utils/loss.py#L137-L157)。ProgLoss 按训练轮数线性调整两个分支的贡献，一对多从 0.8 降至 0.1，一对一从 0.2 升至 0.9。只有一轮时使用初始系数。

### MuSGD 的参数分组和计算精度

上游 [训练器参数分组](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/engine/trainer.py#L1236-L1289) 给矩阵及卷积核加入 Muon 修正，两个分类头的学习率设为基础值的 3 倍。权重更新先加 0.2 倍 Muon 分量，再执行 1.0 倍 SGD 更新。[Rust 优化器](../src/optim.rs) 在 XiyiML 的 SGD 上实现该顺序，按[上游五轮 Newton–Schulz 迭代](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/optim/muon.py#L37-L50) 处理矩阵，使用 BF16 舍入与 F32 矩阵乘法。运算顺序和累加精度会影响多步训练，不能据此推断逐位相同。

## 5. XiyiML 的能力与部署边界

### CPU 与自动求导

[框架源码](https://github.com/w1767178707/XiyiML/tree/55c42a71c798733f642c27142b4dec244e13f61e/src) 提供张量、自动求导、卷积、归一化、优化器、检查点及 SafeTensors。工程在 Rust 内管理分支依赖与中间值生命周期，卷积、池化、上采样、矩阵乘法、softmax 和反向传播由 XiyiML 完成。模型输入为 RGB、NCHW、F32，高宽均为 32 的正整数倍。推理在 eval 模式下关闭梯度记录。

[模型](../src/model/mod.rs) 实现 XiyiML 的 [`Module::forward_multi`](https://github.com/w1767178707/XiyiML/blob/55c42a71c798733f642c27142b4dec244e13f61e/src/nn/mod.rs#L188)，接收一批图像 `&[&x]`。多输出接口保留各尺度、训练头和分割附加输出，顺序见[任务说明](TASKS.zh-CN.md)。单输出 `forward` 继续提供推理用拼接结果。调用两种接口会分别执行一次前向，训练中应复用同一组输出，避免重复推进 BN 统计量。

[CPU 内核配置](https://github.com/w1767178707/XiyiML/blob/55c42a71c798733f642c27142b4dec244e13f61e/src/cpu.rs) 区分线程上限和矩阵乘法累加精度。x 的双头参数仅按 F32 存储约占 225 MiB，训练还需计入梯度、动量、激活、注意力和临时缓冲。权重文件大小无法代表训练所需内存。

### 原生权重与部署

本工程只读写 `.safetensors`。[权重管理](../src/weights.rs) 通过 [XiyiML SafeTensors 接口](https://github.com/w1767178707/XiyiML/blob/55c42a71c798733f642c27142b4dec244e13f61e/src/safetensors.rs#L461-L487) 处理文件，校验名称、形状、类型和数值。五份检测预训练文件的元数据保留来源摘要 `source_sha256`，校验本地文件本身需另外计算文件摘要。部署时折叠 Conv 与 BatchNorm，只保留一对一头并冻结参数。需要继续训练时应保留双头权重和优化器状态。

### GPU 扩展的适配条件

[上游 GPU 扩展](https://github.com/w1767178707/XiyiML/tree/55c42a71c798733f642c27142b4dec244e13f61e/crates/xiyiml-gpu) 通过 wgpu 和 WGSL 使用 Vulkan。YOLO26 的训练图保留一次前向中的激活，各输出按需接收梯度，支持多尺度预测、分割原型和一对一分支的 `detach`。执行路径的选择取决于训练需求。

- 常规单卡路径使用 XiyiML 自定义求导接口，在 GPU 执行网络前向与反向，在 CPU 计算任务损失、裁剪梯度和更新参数。MuSGD 走这条路径或 CPU 训练。
- 可选单卡驻留路径保留 GPU 权重、梯度、AdamW 或 Nesterov SGD 动量与动态 EMA，按参数组应用学习率和权重衰减。分类分支的 BCE 可在 GPU 计算。标签分配、其他任务损失和 Pose 的 RealNVP 仍在 CPU 执行。
- 单机多卡使用独立的 Vulkan 会话和各卡本地 BN，CPU 汇总梯度并执行一次全局优化。各卡按本地样本分配标签并计算损失，多卡与同批量单卡的训练结果可能不同。

[GPU 指南](GPU.zh-CN.md) 说明了混合精度范围、训练模式限制、验证命令和历史测速条件。

## 6. 官方指标怎么读

以下数据取自[论文表 7](https://arxiv.org/html/2606.03748v1#S4.T7)，输入为 640 × 640，精度是 COCO val2017 的 mAP50–95，按百分数显示。速度是论文所列 Intel Xeon 2.00 GHz 上的 ONNX 和 NVIDIA T4 上的 TensorRT 10 数据。动态更新的[产品文档](https://docs.ultralytics.com/models/yolo26/) 已采用其他硬件，跨表比较需同时核对执行后端和测量条件。

| 规格 | 一对一 E2E AP | 一对多 + NMS AP | CPU ONNX 毫秒 | T4 TRT10 毫秒 |
| --- | ---: | ---: | ---: | ---: |
| n | 40.1 | 40.9 | 38.9 | 1.7 |
| s | 47.8 | 48.6 | 87.2 | 2.5 |
| m | 52.5 | 53.1 | 220.0 | 4.7 |
| l | 54.4 | 55.0 | 286.2 | 6.2 |
| x | 56.9 | 57.5 | 525.8 | 11.8 |

本实现使用一对一推理，应以左侧精度列作为复现实验的参考。n 到 s 的官方 E2E AP 增加 7.7 点，双头参数约增至 3.9 倍。m 和 l 的主要差异在深度，增加约 440 万参数带来 1.9 点官方 E2E AP 增益。可先在目标机器上测 n、s 和 m，再决定增加深度或宽度的收益是否值得。

[论文训练细节与补充材料 S3](https://arxiv.org/html/2606.03748v1#S4.SS1) 给出的配方包含 Objects365-v1 预训练 150 轮，随后在 COCO 上按 n、s、m、l、x 分别微调 245、70、80、60、40 轮，两个阶段全局批量均为 128。论文表 2 的逐项消融还包含超参数搜索。直接采用通用默认超参数或小数据集短训无法复现这些条件。上表没有任何 XiyiML 本机测速或本工程重训成绩。

## 7. 如何判断“对齐”到了哪一步

| 验证层次 | 复核方法 | 能支持的结论 |
| --- | --- | --- |
| 结构 | 对五个规格检查 24 个 YAML 节点、三路特征通道、参数名、形状和数量，再加载对应 SafeTensors | 网络布局、权重与类别数能否匹配 |
| 数值 | 固定同一份预处理后的 F32 输入，按 P3、P4、P5 对比未融合及融合前向，分别记录分类 logits 与距离的最大绝对误差 | 识别 BN 折叠、注意力排列或解码偏差。跨框架比较还需独立上游参考张量 |
| 训练 | 检查无目标、微小目标、重叠目标和不同图像尺寸，核对梯度方向、优化器单步与断点恢复 | 判断梯度和状态更新是否按设计执行 |
| 数据与指标 | [数据处理](../src/data.rs) 记录缩放与填充，[验证模块](../src/metrics.rs) 按类别和置信度匹配，使用 10 个 IoU 阈值和 101 个召回采样点，参照[上游 AP 实现](https://github.com/ultralytics/ultralytics/blob/v8.4.244/ultralytics/utils/metrics.py#L823-L845) | 检查标签、坐标还原、重复框和空预测。普通 YOLO 文本标签缺少 COCO 的 crowd 等标志 |
| 完整评测 | 在相同验证集、输入形状、置信度、最大检测数及后处理下独立评测。测速固定线程数和批量，预热后分别报告预处理、前向及后处理的中位数和 P95 | 支持精度或性能结论。COCO8 只有 4 张训练图与 4 张验证图，适合检查流程 |

[模型集成测试](../tests/model.rs) 中的 `parity` 使用 64 × 96 的固定输入，三层位置数为 96、24、6，合计 126。每档将融合前后的一对一原始输出分别与对应的参考数组比较，共检查 84 × 126 个数。测试要求最大绝对误差低于 0.0005、平均绝对误差低于 0.00002。这能检查该输入上的前向计算，无法覆盖全部分辨率或真实数据分布。

本次调研没有完成 Objects365 到 COCO 的全量重训或全量 COCO val2017 评测。五档参数一致只能回答结构问题。尤其在比较检测结果时，图像解码、双线性插值的舍入、矩形与方形填充、并列分数选取都可能使最终框发生变化，应先比较同输入的原始输出，再定位差异。
