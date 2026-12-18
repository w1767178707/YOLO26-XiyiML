# YOLO26 · Rust + XiyiML

[![Windows and Linux](https://github.com/w1767178707/YOLO26-XiyiML/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/w1767178707/YOLO26-XiyiML/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/w1767178707/YOLO26-XiyiML?label=Release)](https://github.com/w1767178707/YOLO26-XiyiML/releases/tag/v0.1.0)
[![XiyiML](https://img.shields.io/badge/XiyiML-0.1.4--alpha-006A74)](https://github.com/w1767178707/XiyiML)
[![License](https://img.shields.io/badge/License-AGPL--3.0-4169A0)](LICENSE)

[简体中文](README.md) · [Release files](https://github.com/w1767178707/YOLO26-XiyiML/releases/tag/v0.1.0) · [Native Rust example](examples/native.rs) · [Vulkan benchmark](examples/gpu.rs)

Train, resume, evaluate and deploy YOLO26 in Rust on Windows and Linux. [XiyiML](https://github.com/w1767178707/XiyiML) runs the network on CPU or Vulkan. All five tasks support the **n, s, m, l and x** model sizes.

The runtime loads native SafeTensors, including training checkpoints and fused deployment models. No Python, PyTorch or CUDA toolkit is required.

| Object detection | Instance segmentation | Human pose estimation |
| :---: | :---: | :---: |
| ![Person and umbrella](docs/prediction.png) | ![Separate masks for the person and umbrella](docs/images/segment.png) | ![Human keypoints and skeleton](docs/images/pose.png) |

Three predictions on validation image `000000000036.jpg` from [COCO8](https://docs.ultralytics.com/datasets/detect/coco8/).

## Run your first prediction

Put an image named `photo.jpg` in the current directory. These commands download the executable and the smallest detector. You can also download the files manually for [Windows x64](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26.exe) or [Linux x86-64](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26) with glibc 2.28 or newer.

**Windows PowerShell**

```powershell
$release = "https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0"
New-Item -ItemType Directory -Path bin, weights -Force | Out-Null
Invoke-WebRequest "$release/yolo26.exe" -OutFile bin/yolo26.exe
Invoke-WebRequest "$release/yolo26n.safetensors" -OutFile weights/yolo26n.safetensors
.\bin\yolo26.exe predict source=photo.jpg
```

**Linux Bash**

```bash
release=https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0
mkdir -p bin weights
curl -fL "$release/yolo26" -o bin/yolo26
curl -fL "$release/yolo26n.safetensors" -o weights/yolo26n.safetensors
chmod +x bin/yolo26
./bin/yolo26 predict source=photo.jpg
```

The CLI saves annotated images and `predictions.json` under `runs/<task>/predict*`. Use `out=results` to select a different directory. A source can be a single JPEG, PNG, BMP or WebP file, or a directory of images. Coordinates refer to the original image.

## Models and datasets

Select a size to download a SafeTensors checkpoint and save it under `weights/`. The sample datasets are separate downloads. Extract the ones you need into `datasets/` at the root of the checkout. For example, the [COCO8-seg config](cfg/datasets/coco8-seg.yaml) expects `datasets/coco8-seg/images/val/`.

| Task | CLI | n | s | m | l | x | Sample dataset |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| Object detection | `detect` | [n](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26n.safetensors) | [s](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26s.safetensors) | [m](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26m.safetensors) | [l](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26l.safetensors) | [x](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26x.safetensors) | [COCO8](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip) |
| Instance segmentation | `segment` | [n](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26n-seg.safetensors) | [s](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26s-seg.safetensors) | [m](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26m-seg.safetensors) | [l](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26l-seg.safetensors) | [x](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26x-seg.safetensors) | [COCO8-seg](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-seg.zip) |
| Pose estimation | `pose` | [n](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26n-pose.safetensors) | [s](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26s-pose.safetensors) | [m](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26m-pose.safetensors) | [l](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26l-pose.safetensors) | [x](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26x-pose.safetensors) | [COCO8-pose](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-pose.zip) |
| Oriented boxes | `obb` | [n](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26n-obb.safetensors) | [s](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26s-obb.safetensors) | [m](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26m-obb.safetensors) | [l](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26l-obb.safetensors) | [x](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26x-obb.safetensors) | [DOTA8](https://github.com/ultralytics/assets/releases/download/v0.0.0/dota8.zip) |
| Semantic segmentation | `semantic` | [n](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26n-sem.safetensors) | [s](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26s-sem.safetensors) | [m](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26m-sem.safetensors) | [l](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26l-sem.safetensors) | [x](https://github.com/w1767178707/YOLO26-XiyiML/releases/download/v0.1.0/yolo26x-sem.safetensors) | [Cityscapes8](https://github.com/ultralytics/assets/releases/download/v0.0.0/cityscapes8.zip) |

The CLI infers task and scale from the weights. When you omit the model for prediction or validation, it selects the n model for the specified task. On Windows use `.\bin\yolo26.exe` in place of `./bin/yolo26`.

```bash
./bin/yolo26 segment predict source=photo.jpg conf=0.35
./bin/yolo26 predict model=weights/yolo26s-pose.safetensors source=photo.jpg
./bin/yolo26 obb predict source=aerial.jpg
./bin/yolo26 semantic predict source=street.jpg
./bin/yolo26 pose info --scale m
```

| Task | Output | Validation |
| --- | --- | --- |
| Detection | Class, score and pixel coordinates in `xyxy` | Box mAP |
| Instance segmentation | A separate binary PNG for each instance | Mask and box mAP |
| Pose | Keypoints as `[x, y, score]` | OKS and box mAP |
| Oriented boxes | Center, width, height, angle in radians and four corners | ProbIoU mAP |
| Semantic segmentation | Class-ID PNG, palette and pixel counts | Pixel accuracy and mIoU |

## Training and deployment

Run these commands in a checkout containing `weights/yolo26n-seg.safetensors` and the extracted COCO8-seg sample. The small resolution and two epochs are intended for a workflow check.

```bash
./bin/yolo26 segment train model=weights/yolo26n-seg.safetensors epochs=1 batch=2 imgsz=128 out=runs/segment/demo
./bin/yolo26 train resume=runs/segment/demo/weights/last.safetensors epochs=2
./bin/yolo26 val model=runs/segment/demo/weights/best.safetensors
./bin/yolo26 export model=runs/segment/demo/weights/best.safetensors out=runs/segment/demo/deploy.safetensors
./bin/yolo26 predict model=runs/segment/demo/deploy.safetensors source=datasets/coco8-seg/images/val
```

- To train from scratch, omit `model` and specify `scale`. Set `data=path/to/data.yaml` for a custom dataset. The [dataset configs](cfg/datasets) show the expected layout and keypoint conventions.
- `epochs` is the target total. Resume from `last.safetensors` to recover model weights, EMA and optimizer state. Use `best.safetensors` for the best validation checkpoint.
- Export folds batch normalization and removes training-only branches. Keep an unfused checkpoint if you intend to continue training.
- Use `devices` to list Vulkan hardware and `device=gpu` for training or prediction. Use `adapter=3050` to match a particular device name. GPU initialization errors are reported to the caller.

## Build and test

Install Rustup and a system linker. The project pins Rust 1.100.1 and XiyiML 0.1.4-alpha. The executable goes into `target/release/`. For CPU-only builds, add `--no-default-features` to the build command.

```bash
git clone https://github.com/w1767178707/YOLO26-XiyiML.git
cd YOLO26-XiyiML
cargo build --release --locked
cargo run --release --locked -- detect info --scale n
cargo test --release --locked -- --test-threads=1
```

Default tests run without external datasets, weights or GPU hardware. For the complete suite, install a Vulkan driver, download all checkpoints and extract all five sample datasets.

```bash
cargo test --release --locked -- --include-ignored --nocapture --test-threads=1
cargo run --release --locked --example native
cargo run --release --locked --example gpu -- weights/yolo26n-seg.safetensors 640 3
```

## Validation and limitations

- [Windows test log](docs/validation.log) covers 57 tests. All 25 models were checked against reference tensors, evaluated on small datasets at [640×640](docs/validation-640.log) and run through a GPU backward pass at 96×96.
- On an RTX 3050 Ti Laptop 4 GiB, the n detector took 16.81 ms and the n instance segmenter took 22.93 ms for a forward pass. These medians use three runs after one warm-up on a single 640×640 synthetic input. Timings include transfers and exclude image processing, decoding and rendering. See the [benchmark report in Chinese](docs/GPU.zh-CN.md).
- Vulkan runs network forward and backward operations. Data processing, assignment, losses, optimizer updates and postprocessing run on CPU.
- The Linux x86-64 guest ran [inference](docs/linux-all.log), [detector training](docs/linux-train.log) and [training for the other four tasks](docs/linux-task-training.log). All 13 files in a [CPU output comparison](docs/windows-compare.log) matched byte for byte between the two platforms. The Linux guest had no GPU passthrough, so Linux Vulkan hardware remains untested.
- The sample validation splits have four images each. Full training runs and full benchmark evaluations have not been performed.

## Attribution and license

This project implements the [Ultralytics YOLO26 architecture](https://github.com/ultralytics/ultralytics/tree/v8.4.244/ultralytics) under [AGPL-3.0](LICENSE). The [vendored XiyiML GPU extension](vendor/xiyiml-gpu/UPSTREAM.md) retains its [Apache-2.0 license](vendor/xiyiml-gpu/LICENSE).

Detection checkpoints are SafeTensors archives of [Ultralytics models](https://github.com/ultralytics/assets/releases/tag/v8.4.0). The other 20 files come from the [community SafeTensors mirror](https://huggingface.co/wzh19960613/yolo26-safetensors) and were checked against its LFS hashes. Consult the relevant [model](https://www.ultralytics.com/license) and dataset terms before reuse. SHA-256 manifests are available for [executables](cfg/binaries.sha256) and [weights](cfg/weights.sha256).
