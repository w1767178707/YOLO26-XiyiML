//! GPU integration tests are opt-in so CPU-only CI can build the same project.
#![cfg(feature = "gpu")]
use anyhow::Result;
use xiyiml::{Tensor, nn::Module};
use yolo26::{
    Scale, Task, Yolo26,
    loss::{Target, detection_loss},
    model::gpu,
};

fn input(batch: usize, h: usize, w: usize) -> Result<Tensor> {
    Ok(Tensor::from_f32_values(
        (0..batch * 3 * h * w)
            .map(|i| (i * 13 % 251) as f32 / 251.)
            .collect(),
        vec![batch, 3, h, w],
    )?)
}

fn close(a: &[f64], b: &[f64], atol: f64, rtol: f64, name: &str) {
    assert_eq!(a.len(), b.len(), "{name}");
    let err = a
        .iter()
        .zip(b)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let norm = a.iter().map(|a| a * a).sum::<f64>().sqrt();
    let bound = atol * (a.len() as f64).sqrt() + rtol * norm;
    assert!(err <= bound, "{name}: error {err} exceeds {bound}");
}

fn train_batch() -> Result<(Yolo26, f64)> {
    let mut model = Yolo26::new(Scale::N, 3, 5)?;
    model.train();
    let out = model.forward_train(&input(2, 64, 64)?)?;
    let loss = detection_loss(
        &out.one2many,
        &out.one2one,
        &[Target {
            batch: 1,
            class: 2,
            xyxy: [7., 9., 31., 41.],
        }],
        0,
        2,
    )?;
    loss.backward()?;
    Ok((model, loss.item()?))
}

#[test]
#[ignore = "requires a hardware Vulkan adapter"]
fn training_backward_and_inference() -> Result<()> {
    let (mut cpu, reference) = train_batch()?;
    cpu.eval();
    let x = input(1, 64, 96)?;
    let input2 = input(1, 96, 64)?;
    let eval = cpu.infer(&x)?;

    let deployed = Yolo26::new(Scale::N, 3, 11)?.into_deploy()?;
    let fused = deployed.infer(&input2)?;
    let session = gpu::enable(None)?;
    let (mut trained, loss) = train_batch()?;
    eprintln!("{session} CPU loss {reference:.6}, Vulkan loss {loss:.6}");
    assert!((loss - reference).abs() < 0.02);
    // Separate model instances keep each device's
    // running statistics and gradient buffers independent.
    for ((name, a), (key, b)) in cpu
        .named_parameters()
        .iter()
        .zip(trained.named_parameters())
    {
        assert_eq!(name, &key);
        close(&a.grad().unwrap(), &b.grad().unwrap(), 1e-4, 0.02, name);
    }
    for ((name, a), (key, b)) in cpu.named_buffers().iter().zip(trained.named_buffers()) {
        assert_eq!(name, &key);
        close(&a.data(), &b.data(), 2e-5, 0.005, name);
    }

    trained.eval();
    for (cpu, gpu) in eval.iter().zip(trained.infer(&x)?) {
        close(&cpu.data(), &gpu.data(), 2e-4, 0.005, "eval");
    }
    deployed.infer(&input2)?;
    let before = gpu::transfer_stats().unwrap();
    for (cpu, gpu) in fused.iter().zip(deployed.infer(&input2)?) {
        close(&cpu.data(), &gpu.data(), 2e-5, 1e-4, "deploy");
    }
    let delta = gpu::transfer_stats().unwrap().since(before);
    assert_eq!(delta.uploaded_bytes, (input2.numel() * 4) as u64);
    assert_eq!(
        delta.downloaded_bytes,
        (fused.iter().map(Tensor::numel).sum::<usize>() * 4) as u64
    );
    assert_eq!(delta.waits, 1);
    Ok(())
}

/// Compare every emitted tensor and the gradient at the input. The squared
/// means provide smooth seeds for all branches independently of assignment,
/// thresholding and task-specific data loading.
fn task_outputs(task: Task) -> Result<Vec<Tensor>> {
    let x = input(2, 64, 64)?;
    x.set_requires_grad(true)?;
    let mut model = Yolo26::for_task(Scale::N, task, task.default_nc(), [17, 3], 5)?;
    let mut outputs = if task == Task::Semantic {
        vec![model.semantic(&x)?.0]
    } else {
        let pred = model.infer_task(&x)?;
        pred.maps.into_iter().chain(pred.proto).collect::<Vec<_>>()
    };
    model.train();
    let train = if task == Task::Semantic {
        let (main, aux) = model.semantic(&x)?;
        vec![main, aux.unwrap()]
    } else {
        let y = model.forward_train(&x)?;
        y.one2one
            .into_iter()
            .chain(y.one2many)
            .chain(y.proto)
            .chain(y.semantic)
            .collect::<Vec<_>>()
    };
    let mut loss = train[0].mul(&train[0])?.mean()?;
    for out in &train[1..] {
        loss = loss.add(&out.mul(out)?.mean()?)?;
    }
    loss.backward()?;
    outputs.extend(train.into_iter().map(|t| t.detach()));
    outputs.push(Tensor::from_f32_values(
        x.grad().unwrap().into_iter().map(|v| v as f32).collect(),
        x.shape(),
    )?);
    Ok(outputs)
}

#[test]
#[ignore = "requires a hardware Vulkan adapter"]
fn all_heads_and_input_gradients() -> Result<()> {
    let cpu = Task::ALL
        .into_iter()
        .map(task_outputs)
        .collect::<Result<Vec<_>>>()?;
    let session = gpu::enable(None)?;
    for (task, reference) in Task::ALL.into_iter().zip(cpu) {
        let actual = task_outputs(task)?;
        assert_eq!(reference.len(), actual.len());
        for (i, (a, b)) in reference.iter().zip(actual).enumerate() {
            assert_eq!(a.shape(), b.shape());
            close(
                &a.data(),
                &b.data(),
                1e-4,
                0.005,
                &format!("{task:?} output {i}"),
            );
        }
        eprintln!("{session} {task:?} forward and input gradient agree");
    }
    Ok(())
}
