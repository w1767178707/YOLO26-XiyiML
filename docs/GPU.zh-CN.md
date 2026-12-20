# 用 XiyiML 在 Vulkan 上运行 YOLO26

YOLO26-XiyiML v0.2.0 将 [Vulkan 扩展](https://github.com/w1767178707/XiyiML/tree/55c42a71c798733f642c27142b4dec244e13f61e/crates/xiyiml-gpu) 和 [CPU 核心](https://crates.io/crates/xiyiml/0.1.5-alpha) 固定为 `0.1.5-alpha`。Windows 与 Linux 使用相同的 Rust 接口。默认构建启用 Cargo 的 `gpu` 功能，运行时默认选择 CPU。使用 GPU 需要支持 Vulkan 计算的硬件和驱动，初始化失败会返回错误。纯 CPU 构建使用 `cargo build --release --locked --no-default-features`。

## 命令行选择设备

```powershell
cargo run --release --locked -- devices
cargo run --release --locked -- predict --device gpu --model weights/yolo26n-seg.safetensors --source datasets/coco8-seg/images/val/000000000036.jpg
```

给 `predict`、`val` 或 `train` 加上 `--device gpu`，默认优先选择独显。`devices` 按当前设备顺序列出从零开始的编号。可以按名称片段选卡，如 `--adapter 3050`，也可以按编号指定 `--adapter '#0'`。建议在 PowerShell 和 Bash 中都给编号加引号，避免 `#` 被解释成注释。更换驱动或设备后请重新查看编号。

### 选择训练方式

| 命令选项 | 网络前向与反向 | 梯度累积、优化器与 EMA |
| --- | --- | --- |
| `--device cpu` | CPU | CPU，支持 AdamW、SGD、MuSGD |
| `--device gpu` | 单张 Vulkan 显卡 | CPU，支持全部三种优化器 |
| `--device gpu --gpu-optimizer --optimizer adamw` | 单张 Vulkan 显卡 | GPU 原位更新，可将 `adamw` 换为 `sgd` |
| `--device gpu --adapter '#0,#1'` | 多张显卡各处理一部分样本 | CPU 汇总梯度，支持全部三种优化器 |

假定已经下载检测权重并将 COCO8 解压到 `datasets/coco8`，可以分别测试单卡驻留和双卡训练。两条命令会使用各自的训练目录。

```powershell
cargo run --release --locked -- train --device gpu --adapter '#0' --gpu-optimizer --optimizer adamw --model weights/yolo26n.safetensors --epochs 1 --batch 2 --imgsz 128
cargo run --release --locked -- train --device gpu --adapter '#0,#1' --model weights/yolo26n.safetensors --epochs 1 --batch 2 --imgsz 128
```

**混合精度**适用于 GPU 上的训练、预测和验证。加 `--amp` 后，[注意力前向](../src/model/gpu/precision.rs) 中 Q 与 K、V 与注意力权重的矩阵乘积使用原生 F16 乘法与 F32 累加。参数存储、卷积、softmax 和网络反向保持 F32。每张选中的卡都须支持 `SHADER_F16`。按头拆分矩阵有额外开销，建议在目标输入尺寸下对比启用前后的速度和精度。

## Rust 中选择设备

```rust
use std::path::Path;
use xiyiml::{DType, Tensor};
use yolo26::{model::gpu, weights};

fn main() -> anyhow::Result<()> {
    println!("{:?}", gpu::devices()?);
    let session = gpu::enable(None)?;
    println!("GPU {session}");
    let (model, _) = weights::open(Path::new("weights/yolo26n.safetensors"))?;
    let model = model.into_deploy()?;
    let x = Tensor::full(&[1, 3, 640, 640], 0.5, DType::F32)?;
    let y = model.infer(&x)?;
    println!("{:?}", y.map(|t| t.shape()));
    Ok(())
}
```

- `enable(None)` 使用默认显卡。可传 `Some("3050")` 忽略大小写匹配，或使用 `gpu::enable_with_precision(Some("#0"), true)?` 在第 0 张卡上启用混合精度。
- `Session` 在当前线程内生效。把它保留到训练或推理循环结束，离开作用域时自动释放。工作线程各自选择设备。
- 检测、姿态和旋转框的 `infer_task` 返回三个尺度的特征图。实例分割还会返回掩膜原型。语义分割使用 `semantic`。各任务共用同一个 Vulkan 执行模块。
- 使用 Rust 训练接口时，可向 [`engine::train_with_options`](../src/engine.rs) 传入 `TrainOptions { adapters: Some(vec!["#0".into()]), amp: false, gpu_optimizer: true }`。由该函数创建 GPU 会话时，请先释放当前线程已有的 `Session`。

## 计算与数据传输

- 推理时，XiyiML 将网络记录成 `BoundCompute`。当前线程缓存最近一次的执行计划，复用时只上传本次输入，将本次所有输出一起读回。输入形状、输出节点、权重或 BN 缓冲版本发生变化时重建计划。固定分辨率连续推理可省去反复上传权重和录制图的开销。
- [常规单卡训练](../src/model/gpu/vulkan.rs) 每批上传当前权重，在 GPU 完成卷积、转置卷积、BN、SiLU、池化、上采样、拼接和注意力等运算。输出接入 XiyiML 自动求导。CPU 计算损失后，反向使用该批保留的中间激活，在设备端合并分支梯度，再将参数梯度和 BN 状态同步给 CPU。
- [单卡驻留训练](../src/model/gpu/vulkan/resident.rs) 在设备上保留权重、累积梯度、BN 运行统计、优化器状态与动态 EMA。检测、实例分割、姿态与旋转框的[类别分支](../src/loss/device.rs)在 GPU 上计算 BCE。预测图仍需读回进行标签分配和其余损失计算，反向所需的输出梯度会传回显卡。独立语义分割损失和姿态 RealNVP 由 CPU 计算，姿态流模型每次参数更新后同步。每轮验证和保存前同步原始模型、EMA 与 BN 计数。
- [设备优化器](../src/optim/device.rs) 在更新前检查梯度有限性并按全局 L2 范数上限 10 裁剪。每次有梯度的更新只需回读两个 F32 统计量，共 8 字节。该计数仅覆盖梯度范数检查，整批训练还有上面列出的数据传输。AdamW 使用解耦权重衰减，SGD 使用 Nesterov 动量。
- [单机多卡训练](../src/engine/parallel.rs) 按样本顺序拆分全局批量，各卡使用同一份初始参数，在本卡做 BN 和损失归一化。CPU 将各卡梯度相加，按分片样本数加权合并 BN 的运行均值与方差，每个全局批次递增一次计数。局部 BN 和跨卡同步 BN 的结果可能不同。若末批只有一张图，只有列表中的第一张卡参与。多卡时不能再开 `--gpu-optimizer`。
- 图像预处理、解码与绘图都在 CPU 上运行。小批次下初始化、同步或数据复制耗时可能较高。显存紧张时可先调小 `--batch` 和 `--imgsz`，或使用 CPU 优化器。上游版本、原生 AdamW 与 EMA 内核、本地分类 BCE、Nesterov SGD 和归约着色器的来源见 [UPSTREAM.md](../vendor/xiyiml-gpu/UPSTREAM.md)。

## 测量与验证

```powershell
cargo test --release --locked --lib gpu::tests:: -- --ignored --nocapture --test-threads 1
cargo test --release --locked --lib optim::device:: -- --ignored --nocapture --test-threads 1
cargo test --release --locked --lib loss::checks::device_bce -- --ignored --nocapture --test-threads 1
cargo test --release --locked --lib resident_accumulation -- --ignored --nocapture --test-threads 1
cargo test --release --locked --test gpu -- --ignored --nocapture --test-threads 1
cargo run --release --locked --example gpu -- weights/yolo26n.safetensors 640 3
```

以上 `cargo test` 命令需要真实 Vulkan 设备，可在没有权重文件时运行。最后一条对照命令需要指定的 SafeTensors 文件。优化器测试对照 CPU 和 GPU 的多步更新、EMA、缺失梯度的参数计数和 SafeTensors 双向恢复，也检查非有限梯度在更新前被拒绝。驻留训练测试检查梯度累积和传输量。分类 BCE 测试覆盖空标注、各任务梯度与 640×640 下的极小损失。五项任务的 n 档测试会核对推理和训练的各输出，并对分支的均方值求导。其他检查覆盖分割转置卷积、检测双头、BN 状态和推理缓存失效。

如设备支持 F16，可额外运行第一条命令。有两张可用显卡时可运行第二条，检查五个任务的并行反向。

```powershell
cargo test --release --locked --lib gpu::precision:: -- --ignored --nocapture --test-threads 1
cargo test --release --locked --lib engine::parallel:: -- --ignored --nocapture --test-threads 1
```

[对照程序](../examples/gpu.rs) 按顺序接收权重路径、单边尺寸、测量次数和可选设备名称。可替换为其他任务的 SafeTensors。它对 CPU 和 GPU 使用相同的固定输入，先各预热一次，再统计推理耗时中位数，同时比较全部原始输出。耗时包含输入上传和输出读回，排除设备初始化、首次图录制、文件读写、解码和绘图。

## v0.2.0 实测

[Windows 测试记录](validation-v0.2.0.log) 包含设备梯度与 CPU 损失的对照、双卡训练、单卡驻留训练和从 v0.1.0 续训后的导出验证。[前向测速](benchmark-v0.2.0.log) 使用各任务的 n 档预训练权重，单张 640×640 F32 合成图，预热一次后取五次中位数。检测模型的 CPU 和 Vulkan 分别为 368.692 ms、14.453 ms。

以下是 [单卡传输测试](../src/model/gpu/vulkan/resident/tests.rs) 统计的 CPU 与 GPU 间传输量。为隔离网络参数与梯度的传输开销，使用随机初始化的 n 档模型、两个类别、一个姿态关键点、64×64 图像及每批两张。统计覆盖连续两批前向、任务损失和反向累积，排除初始化、参数更新、验证与存盘。实际传输量随图像尺寸、任务和类别数变化。

| 任务 | 模型参数字节数 | 两批上传字节数 | 两批下载字节数 |
| --- | ---: | ---: | ---: |
| 检测 | 10,018,320 | 218,112 | 16,136 |
| 实例分割 | 12,214,040 | 437,248 | 235,272 |
| 姿态估计 | 10,808,424 | 661,824 | 29,576 |
| 旋转框 | 10,591,656 | 220,800 | 18,824 |
| 语义分割 | 6,522,768 | 199,168 | 2,560 |

## v0.1.0 历史测速

以下表格和训练损失取自 Windows 上的 v0.1.0 与 XiyiML 0.1.4-alpha。v0.2.0 引入的混合精度、设备优化器和多卡训练均未计入这些数字。本次升级尚未在 Linux 硬件 Vulkan 上实测。

以下为本机检测模型的一轮测量，输入为单张 640×640 F32 合成图，使用部署模式和 COCO 权重，各计时 3 次。设备为 i7-12700H 和 RTX 3050 Ti Laptop GPU 4 GiB，驱动 610.91，Rust 1.100.1，release 构建。不同设备、负载和驱动会影响耗时。误差在三张原始预测图共 705,600 个浮点数上统计。

| 检测模型 | CPU 毫秒 | Vulkan 毫秒 | 最大绝对误差 | 平均绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| n | 432.859 | 16.813 | 0.0002289 | 0.0000035 |
| s | 988.886 | 37.612 | 0.0017204 | 0.0000084 |
| m | 2429.693 | 98.603 | 0.0001450 | 0.0000050 |
| l | 3028.626 | 120.634 | 0.0005953 | 0.0000082 |
| x | 5811.038 | 258.779 | 0.0003910 | 0.0000103 |

同一设备上，检测训练测试以固定随机种子构造 n 档三分类模型，在两张 64×64 合成图上运行一次前向和反向。CPU 损失为 11.665683，Vulkan 为 11.665583。梯度与运行缓冲在 [测试设定的误差范围](../tests/gpu.rs)内通过。该结果仅验证计算一致性。实际精度和训练收敛需在相应数据集上另行评估。

### 其他四个任务的五档部署验证

在同一台机器上，用各任务的正式 SafeTensors 权重逐一构建部署图，输入为单张 128×128 的 F32 合成图。每个模型分别启动进程，各设备预热一次，计时三次取中位数。对照范围包含实例分割的掩膜原型、姿态关键点、旋转角度和语义分割的像素分类分数。输出数列出每个模型比较的浮点数总量。这个小尺寸用例主要用于验证数值一致性，初始化后 GPU 仍可能受驱动、频率或系统负载影响，例如本轮实例分割 n 档耗时高于 CPU。

```powershell
cargo build --release --locked --example gpu
foreach ($size in 'n','s','m','l','x') {
    foreach ($task in 'seg','pose','obb','sem') {
        & ./target/release/examples/gpu.exe "weights/yolo26$size-$task.safetensors" 128 3
    }
}
```

| 任务 | 规模 | 输出数 | CPU 毫秒 | Vulkan 毫秒 | 最大绝对误差 | 平均绝对误差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 实例分割 | n | 71744 | 32.010 | 47.600 | 0.0001097 | 0.0000015 |
| 实例分割 | s | 71744 | 119.360 | 14.681 | 0.0000629 | 0.0000022 |
| 实例分割 | m | 71744 | 257.836 | 25.420 | 0.0002213 | 0.0000022 |
| 实例分割 | l | 71744 | 291.945 | 31.375 | 0.0002196 | 0.0000038 |
| 实例分割 | x | 71744 | 590.459 | 46.997 | 0.0001469 | 0.0000024 |
| 姿态估计 | n | 18816 | 35.208 | 7.463 | 0.0000629 | 0.0000018 |
| 姿态估计 | s | 18816 | 92.877 | 13.376 | 0.0001278 | 0.0000011 |
| 姿态估计 | m | 18816 | 188.250 | 21.152 | 0.0003986 | 0.0000016 |
| 姿态估计 | l | 18816 | 250.556 | 27.590 | 0.0000696 | 0.0000014 |
| 姿态估计 | x | 18816 | 461.829 | 41.975 | 0.0001945 | 0.0000010 |
| 旋转框 | n | 6720 | 28.757 | 6.995 | 0.0000610 | 0.0000052 |
| 旋转框 | s | 6720 | 78.590 | 13.164 | 0.0003319 | 0.0000092 |
| 旋转框 | m | 6720 | 185.298 | 19.249 | 0.0000553 | 0.0000041 |
| 旋转框 | l | 6720 | 226.556 | 26.054 | 0.0000668 | 0.0000055 |
| 旋转框 | x | 6720 | 558.536 | 41.857 | 0.0001917 | 0.0000048 |
| 语义分割 | n | 4864 | 23.513 | 3.686 | 0.0000085 | 0.0000019 |
| 语义分割 | s | 4864 | 59.419 | 6.547 | 0.0000172 | 0.0000030 |
| 语义分割 | m | 4864 | 134.685 | 11.970 | 0.0000126 | 0.0000023 |
| 语义分割 | l | 4864 | 176.715 | 14.939 | 0.0000162 | 0.0000024 |
| 语义分割 | x | 4864 | 390.151 | 25.843 | 0.0000172 | 0.0000023 |

对四份 n 档权重再以 640×640 测量，其他条件保持一致。

| 任务 | 输出数 | CPU 毫秒 | Vulkan 毫秒 | 最大绝对误差 | 平均绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 实例分割 | 1793600 | 625.222 | 22.925 | 0.0002174 | 0.0000016 |
| 姿态估计 | 470400 | 477.899 | 20.808 | 0.0001755 | 0.0000029 |
| 旋转框 | 168000 | 453.529 | 14.344 | 0.0001125 | 0.0000065 |
| 语义分割 | 121600 | 321.433 | 10.392 | 0.0000200 | 0.0000028 |
