# XiyiML GPU extension

This directory vendors `crates/xiyiml-gpu/src/` and the [Apache-2.0 license](LICENSE) from [XiyiML v0.1.5-alpha](https://github.com/w1767178707/XiyiML/releases/tag/v0.1.5-alpha), commit [55c42a7](https://github.com/w1767178707/XiyiML/tree/55c42a71c798733f642c27142b4dec244e13f61e/crates/xiyiml-gpu). The source archive includes Vulkan support. The crates.io package supplies the CPU library.

| Upstream artifact | SHA-256 |
| --- | --- |
| [xiyiml-0.1.5-alpha-source.zip](https://github.com/w1767178707/XiyiML/releases/download/v0.1.5-alpha/xiyiml-0.1.5-alpha-source.zip) | `56395aa4cc0c2b0531d0a1f6833ac0e0ad7fd19f6704f784b86ecc94c4bc2345` |
| [xiyiml 0.1.5-alpha](https://crates.io/crates/xiyiml/0.1.5-alpha) CPU crate | `d17df2c06eb9c567a173b995fa4710c731506e2951febc0b81ced440bb882e01` |

## Local changes for YOLO26

- [Cargo.toml](Cargo.toml) pins the CPU crate to the same exact version as the root package, replacing the workspace path dependency.
- [src/accelerate.rs](src/accelerate.rs) and [src/lib.rs](src/lib.rs) register the local YOLO module and re-export its public types. The GPU context in `src/lib.rs` also caches the classification pipeline after its first use.
- [src/commands.rs](src/commands.rs) adds `BoundCompute::download` to read all bound graph outputs in one call.
- [src/accelerate/yolo.rs](src/accelerate/yolo.rs) exposes command recording through `Gpu::segment_ops` and adds `BatchNorm2dOp`. It supports forward, backward and bulk state synchronization. Its `parameters()` and `statistics()` methods expose the live affine tensors and floating running statistics for in-place updates. The packed integer batch counter is synchronized separately.
- [src/accelerate/yolo/optimizer.rs](src/accelerate/yolo/optimizer.rs) binds persistent parameters, optimizer moments and moving averages. It reuses the upstream Adam and EMA pipelines. [optimizer.wgsl](src/accelerate/yolo/optimizer.wgsl) adds a scaled global norm reduction with nonfinite detection, gradient clipping and Nesterov SGD.
- [src/accelerate/yolo/bce.rs](src/accelerate/yolo/bce.rs) adds `Gpu::yolo_bce`. The local [bce.wgsl](src/accelerate/yolo/bce.wgsl) kernel computes weighted binary cross-entropy and its gradients over the six detection maps. The upstream shader files remain unchanged.

The [Rust optimizer adapter](../../src/optim/device.rs) owns parameter grouping, schedules and CPU-compatible SafeTensors state. See the [GPU guide](../../docs/GPU.zh-CN.md) for execution modes and hardware tests.
