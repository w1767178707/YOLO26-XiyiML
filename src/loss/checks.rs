//! CPU references from Ultralytics 8.4.244 E2ELoss, after two updates in
//! five epochs. Only the opt-in Vulkan integration test needs model weights.
use super::*;
use xiyiml::{DType, nn::Module};

fn sample(task: Task, keypoint_shape: [usize; 2]) -> (TrainingOutput, Vec<Label>) {
    let [k, d] = keypoint_shape;
    let channels = match task {
        Task::Detect => 6,
        Task::Segment => 38,
        Task::Pose => 6 + k * (d + 2),
        Task::Obb => 7,
        _ => unreachable!(),
    };
    let tensor = |c: usize, h: usize, w: usize, start: usize, pyramid: bool| {
        let values = (0..2 * c * h * w)
            .map(|i| {
                let v = ((i * 17 + start) % 101) as f64;
                match (pyramid, i / (h * w) % c) {
                    (true, 0..=3) => v / 64. + 0.5,
                    (true, 4..=5) => v / 32. - 6.,
                    _ => v / 64. - 0.75,
                }
            })
            .collect();
        let t = Tensor::new_with_dtype(values, [2, c, h, w], DType::F32).unwrap();
        t.set_requires_grad(true).unwrap();
        t
    };
    let branch =
        |start| STRIDES.map(|stride| tensor(channels, 64 / stride, 96 / stride, start, true));
    let out = TrainingOutput {
        task,
        nc: 2,
        keypoint_shape,
        proto: (task == Task::Segment).then(|| tensor(32, 16, 24, 19, false)),
        semantic: (task == Task::Segment).then(|| tensor(2, 8, 12, 13, false)),
        one2many: branch(7),
        one2one: branch(29),
    };
    (out, sample_labels(task, k))
}

fn sample_labels(task: Task, k: usize) -> Vec<Label> {
    let mut labels = Vec::new();
    for (i, xyxy) in [[8., 8., 40., 40.], [40., 8., 72., 52.]]
        .into_iter()
        .enumerate()
    {
        let [x1, y1, x2, y2] = xyxy;
        let mut l = Label::from(Target {
            batch: i,
            class: i,
            xyxy,
        });
        match task {
            Task::Detect => (),
            Task::Segment => l.polygon = vec![[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            Task::Pose => {
                l.keypoints = (0..k)
                    .map(|j| {
                        [
                            (12 + (j * 9 % 24) + 32 * i) as f32,
                            (16 + (j * 7 % 24)) as f32,
                            (j % 3) as f32,
                        ]
                    })
                    .collect()
            }
            Task::Obb => {
                l.obb = Some(if i == 0 {
                    [24., 24., 32., 24., 0.37]
                } else {
                    [56., 30., 42., 24., -0.24]
                })
            }
            _ => unreachable!(),
        }
        labels.push(l);
    }
    labels
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a hardware Vulkan adapter"]
fn device_bce_preserves_small_tails_at_640() -> Result<()> {
    let gpu = xiyiml_gpu::Gpu::new()?;
    // A complete 80-class pyramid exercises multiple iterations per lane.
    // For these confident logits the naive F32 log(1 + exp(-24)) is zero.
    let mut maps = Vec::new();
    let mut rows = 0;
    for stride in STRIDES {
        let side = 640 / stride;
        let plane = side * side;
        rows += plane;
        let mut values = vec![-24.; 84 * plane];
        values[4 * plane..5 * plane].fill(24.);
        maps.push(gpu.upload(&Tensor::from_f32_values(values, vec![1, 84, side, side])?)?);
    }
    maps.extend_from_within(..);
    let targets = gpu.upload(&Tensor::from_f32_values(
        [0., 1.].repeat(2 * rows),
        vec![2, rows, 2],
    )?)?;
    let (total, gradients) = gpu.yolo_bce(&maps, &targets, 80, [1., 0.5])?;
    let actual = gpu.download(&[&total, &gradients[0], &gradients[3]])?;
    let e = (-24_f64).exp();
    let expected = 1.5 * (rows * 80) as f64 * e.ln_1p();
    assert!((actual[0].item()? / expected - 1.).abs() < 1e-5);
    for (grad, gain) in actual[1..].iter().zip([1., 0.5]) {
        let slope = gain * e / (1. + e);
        let data = grad.data();
        assert_eq!(data[0], 0.);
        let positive = data[4 * 80 * 80];
        let negative = data.last().unwrap();
        assert!(
            (positive / slope + 1.).abs() < 1e-5,
            "{positive:e} vs -{slope:e}"
        );
        assert!(
            (negative / slope - 1.).abs() < 1e-5,
            "{negative:e} vs {slope:e}"
        );
    }
    Ok(())
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a hardware Vulkan adapter"]
fn device_bce_matches_task_losses_and_gradients() -> Result<()> {
    let gpu = xiyiml_gpu::Gpu::new()?;
    for task in [Task::Detect, Task::Segment, Task::Pose, Task::Obb] {
        for empty in [false, true] {
            let (out, mut labels) = sample(task, [3, 3]);
            if empty {
                labels.clear();
            }
            let epoch = if empty { 4 } else { 0 };
            let flow = (task == Task::Pose).then(|| Flow::new(3)).transpose()?;
            let leaves = out
                .one2one
                .iter()
                .chain(&out.one2many)
                .chain(&out.proto)
                .chain(&out.semantic)
                .cloned()
                .collect::<Vec<_>>();
            let maps = leaves
                .iter()
                .map(|t| gpu.upload(t))
                .collect::<xiyiml::Result<Vec<_>>>()?;
            let reference = task_loss(&out, &labels, flow.as_ref(), epoch, 5)?;
            let expected = reference.gradients_optional(&leaves, None, false)?;
            let before = gpu.transfer_stats();
            let (value, contribution) =
                task_loss_device(&out, &labels, flow.as_ref(), epoch, 5, &gpu, &maps)?;
            let delta = gpu.transfer_stats().since(before);
            assert_eq!(delta.downloaded_bytes, 4);
            assert_eq!(
                delta.uploaded_bytes,
                2 * 2 * (8 * 12 + 4 * 6 + 2 * 3) * 2 * 4
            );
            close(value.item()?, reference.item()?);
            assert!(value.requires_grad());
            let cpu_grads = value.gradients_optional(&leaves, None, false)?;
            let mut seeds = cpu_grads
                .iter()
                .map(|g| gpu.upload(g.as_ref().unwrap()))
                .collect::<xiyiml::Result<Vec<_>>>()?;
            contribution.apply(&gpu, &mut seeds)?;
            let combined = gpu.download(&seeds.iter().collect::<Vec<_>>())?;
            for (i, (actual, target)) in combined.iter().zip(expected).enumerate() {
                let target = target.unwrap();
                assert_eq!(actual.shape(), target.shape());
                for (a, b) in actual.data().iter().zip(target.data()) {
                    assert!(
                        (a - b).abs() <= 2e-6 * (1. + b.abs()),
                        "{task:?} map {i} {a} vs {b}"
                    );
                }
            }
            eprintln!(
                "{task:?} empty={empty} CPU {:.7} Vulkan {:.7}",
                reference.item()?,
                value.item()?
            );
        }
    }
    Ok(())
}

fn l1(t: &Tensor) -> f64 {
    t.grad().unwrap().iter().map(|v| v.abs()).sum()
}
fn branch_gradient(levels: &[Tensor; 3]) -> [f64; 3] {
    let mut norm = [0.; 3];
    for t in levels {
        let shape = t.shape();
        for (i, v) in t.grad().unwrap().iter().enumerate() {
            let c = i / (shape[2] * shape[3]) % shape[1];
            norm[usize::from(c >= 4) + usize::from(c >= 6)] += v.abs();
        }
    }
    norm
}

fn close(value: f64, reference: f64) {
    assert!(
        (value - reference).abs() < 1e-4 * reference.abs().max(1.),
        "{value} != {reference}"
    );
}
// Gradient magnitudes are separate for distances, class logits and task-specific channels.
fn compare(
    task: Task,
    shape: [usize; 2],
    expected: f64,
    norms: [[f64; 3]; 2],
    flow_l1: f64,
) -> Result<()> {
    let (out, labels) = sample(task, shape);
    let flow = (task == Task::Pose).then(|| Flow::new(7)).transpose()?;
    if let Some(f) = &flow {
        for p in f.parameters() {
            p.assign(&vec![0.01; p.numel()])?;
        }
    }
    let loss = task_loss(&out, &labels, flow.as_ref(), 2, 5)?;
    loss.backward()?;
    close(loss.item()?, expected);
    for (levels, values) in [&out.one2many, &out.one2one].into_iter().zip(norms) {
        for (x, y) in branch_gradient(levels).into_iter().zip(values) {
            close(x, y);
        }
    }
    if let Some(f) = flow {
        assert_eq!(f.named_parameters().len(), 72);
        close(f.parameters().iter().map(l1).sum(), flow_l1);
    }
    if let Some(p) = out.proto {
        close(l1(&p), 19.398870);
        close(l1(&out.semantic.unwrap()), 2.023168);
    }
    Ok(())
}

#[test]
fn segment_loss_and_gradients() -> Result<()> {
    compare(
        Task::Segment,
        [0, 0],
        39.974453,
        [
            [8.730969, 3.250776, 8.935620],
            [9.372111, 4.908916, 8.703537],
        ],
        0.,
    )
}

#[test]
fn pose_loss_and_gradients() -> Result<()> {
    compare(
        Task::Pose,
        [17, 3],
        83.763451,
        [
            [3.011866, 4.023131, 44.983963],
            [1.173263, 4.832627, 49.859604],
        ],
        344.357611,
    )
}
#[test]
fn pose_without_visibility_logits() -> Result<()> {
    compare(
        Task::Pose,
        [3, 2],
        37.149426,
        [
            [4.440579, 0.895918, 25.760548],
            [4.076253, 2.894345, 12.241964],
        ],
        62.232105,
    )
}

#[test]
fn obb_loss_and_gradients() -> Result<()> {
    compare(
        Task::Obb,
        [0, 0],
        14.615848,
        [
            [2.793373, 1.309834, 1.095168],
            [3.338387, 3.887404, 0.602686],
        ],
        0.,
    )
}

#[test]
fn overlapping_masks_and_empty_second_image() -> Result<()> {
    let (out, mut labels) = sample(Task::Segment, [0, 0]);
    labels[0].target.xyxy = [24., 12., 56., 44.];
    labels[0].polygon = vec![[24., 12.], [56., 12.], [56., 44.], [24., 44.]];
    labels[1].target.batch = 0;
    // The smaller mask owns the overlap, even when it comes first in the file.
    let loss = task_loss(&out, &labels, None, 2, 5)?;
    close(loss.item()?, 41.885284);
    loss.backward()?;
    close(l1(&out.proto.unwrap()), 23.709852);
    close(l1(&out.semantic.unwrap()), 2.019121);
    Ok(())
}

#[test]
fn invisible_joints_use_box_assignment_and_zero_flow() -> Result<()> {
    let (out, mut labels) = sample(Task::Pose, [17, 3]);
    for label in &mut labels {
        label.keypoints.fill([0.; 3]);
    }
    let flow = Flow::new(2)?;
    let loss = task_loss(&out, &labels, Some(&flow), 2, 5)?;
    close(loss.item()?, 17.228716);
    loss.backward()?;
    close(branch_gradient(&out.one2many)[2], 0.458647);
    close(branch_gradient(&out.one2one)[2], 0.559053);
    for t in flow.parameters() {
        assert_eq!(l1(&t), 0.);
    }
    Ok(())
}

#[test]
fn rotated_assignment_enlarges_short_sides_and_filters_tiny_objects() {
    let point = Anchor {
        x: 12.,
        y: 4.,
        stride: 8.,
    };
    let mut box_ = [12., 20., 40., 4., 0.];
    assert!(!obb::contains(box_, point));
    box_[4] = std::f32::consts::FRAC_PI_2;
    assert!(obb::contains(box_, point));
    assert!(obb::contains(box_, Anchor { x: 18., ..point }));
    box_[3] = 1.9;
    assert!(!obb::contains(box_, point));
}

#[test]
fn no_instances_keeps_zero_gradients_connected() -> Result<()> {
    for task in [Task::Segment, Task::Pose, Task::Obb] {
        let (out, _) = sample(task, [3, 3]);
        let flow = (task == Task::Pose).then(|| Flow::new(3)).transpose()?;
        let loss = task_loss(&out, &[], flow.as_ref(), 0, 1)?;
        loss.backward()?;
        for branch in [&out.one2many, &out.one2one] {
            let [boxes, cls, extra] = branch_gradient(branch);
            assert!(cls.is_finite() && cls > 0.);
            assert_eq!((boxes, extra), (0., 0.));
        }
        for t in out.proto.iter().chain(out.semantic.iter()) {
            assert_eq!(l1(t), 0.);
        }
        if let Some(f) = flow {
            for t in f.parameters() {
                assert_eq!(l1(&t), 0.);
            }
        }
    }
    Ok(())
}

/// Run the actual training objectives, including the host-side assignment
/// and both heads, through XiyiML's device boundary using the same weights.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires Vulkan and the four YOLO26n task SafeTensors files"]
fn pretrained_task_losses_on_vulkan() -> Result<()> {
    fn step(task: Task) -> Result<(f64, f64)> {
        let path = format!("weights/yolo26n{}.safetensors", task.suffix());
        let (mut model, _) = crate::weights::open(path.as_ref())?;
        model.train();
        let (width, mul, modulus, divisor) = if task == Task::Semantic {
            (64, 23, 113, 113.)
        } else {
            (96, 13, 101, 100.)
        };
        let input = Tensor::new_with_dtype(
            (0..2 * 3 * 64 * width)
                .map(|i| ((i * mul) % modulus) as f64 / divisor)
                .collect(),
            [2, 3, 64, width],
            DType::F32,
        )?;
        let loss = if task == Task::Semantic {
            let (main, aux) = model.semantic(&input)?;
            let labels: Vec<_> = (0..2 * 64 * width)
                .map(|i| {
                    if i % 13 == 0 {
                        255
                    } else {
                        (i % model.nc()) as u8
                    }
                })
                .collect();
            crate::semantic::loss(&main, aux.as_ref(), &labels, 64, true)?
        } else {
            let out = model.forward_train(&input)?;
            task_loss(&out, &sample_labels(task, 17)[..1], model.flow(), 1, 2)?
        };
        loss.backward()?;
        let mut norm = 0.;
        for (name, param) in model.named_parameters() {
            let grad = param
                .grad()
                .with_context(|| format!("missing gradient for {name}"))?;
            assert!(grad.iter().all(|x| x.is_finite()), "{task:?} {name}");
            norm += grad.iter().map(|v| v.abs()).sum::<f64>();
        }
        assert!(norm > 0.);
        Ok((loss.item()?, norm))
    }
    let tasks = [Task::Segment, Task::Pose, Task::Obb, Task::Semantic];
    let cpu = tasks.into_iter().map(step).collect::<Result<Vec<_>>>()?;
    let session = crate::model::gpu::enable(None)?;
    for (task, (expected, grad)) in tasks.into_iter().zip(cpu) {
        let (value, g) = step(task)?;
        eprintln!("{session} {task:?} loss {value} vs {expected}, gradient L1 {g} vs {grad}");
        close(value, expected);
        assert!((g - grad).abs() < 0.01 * grad, "{task:?} gradient L1");
    }
    Ok(())
}
