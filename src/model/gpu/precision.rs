use xiyiml::{Error, Result};
use xiyiml_gpu::GpuTensor;

/// XiyiML's native F16 kernel accepts matrices only. The leading dimension
/// folds images and heads, so each slice must remain a separate product.
pub(super) fn attention_product(lhs: &GpuTensor, rhs: &GpuTensor, amp: bool) -> Result<GpuTensor> {
    if !amp {
        return lhs.bmm(rhs);
    }
    let ([batch, m, k], [other, inner, n]) = (lhs.shape(), rhs.shape()) else {
        return Err(Error::InvalidShape(
            "attention requires rank-3 inputs".into(),
        ));
    };
    if batch != other || k != inner || *batch == 0 {
        return Err(Error::InvalidShape("invalid attention product".into()));
    }

    // Balanced concatenation avoids quadratic copying with many heads.
    fn product(
        lhs: &GpuTensor,
        rhs: &GpuTensor,
        start: usize,
        count: usize,
        [m, k, n]: [usize; 3],
    ) -> Result<GpuTensor> {
        if count == 1 {
            let a = lhs.narrow(0, start, 1)?.reshape(&[m, k])?;
            let b = rhs.narrow(0, start, 1)?.reshape(&[k, n])?;
            return a.matmul_f16(&b)?.reshape(&[1, m, n]);
        }
        let mid = count / 2;
        let first = product(lhs, rhs, start, mid, [m, k, n])?;
        let last = product(lhs, rhs, start + mid, count - mid, [m, k, n])?;
        first.concat(&last, 0)
    }
    product(lhs, rhs, 0, *batch, [*m, *k, *n])
}

#[cfg(test)]
mod tests {
    use super::attention_product;
    use crate::{
        Scale, Task, Yolo26,
        model::{Op, Step, gpu},
    };
    use anyhow::Result;
    use xiyiml::{DType, Tensor, nn::Module, no_grad};

    #[test]
    fn invalid_device_indices_are_rejected_before_open() {
        for invalid in ["#", "#-1", "#+1", "#gpu", "#1.5", "#18446744073709551616"] {
            let err = gpu::enable(Some(invalid)).unwrap_err();
            assert!(err.to_string().contains("invalid GPU index"));
            assert!(!gpu::enabled());
        }
    }

    #[test]
    #[ignore = "requires a hardware Vulkan adapter"]
    fn device_indices_follow_enumeration() -> Result<()> {
        let devices = gpu::devices()?;
        assert!(!devices.is_empty());
        for (i, name) in devices.iter().take(2).enumerate() {
            let session = gpu::enable(Some(&format!("#{i}")))?;
            assert_eq!(session.name(), name);
            assert!(!gpu::mixed_precision());
            eprintln!("#{i} opened {session}");
            let missing = format!("#{}", devices.len());
            assert!(gpu::enable(Some(&missing)).is_err());
            assert_eq!(gpu::active_device()?.name(), name);
        }
        Ok(())
    }

    fn attention_outputs() -> Result<[Vec<f64>; 3]> {
        let x = Tensor::from_f32_values(
            (0..384 * 3 * 5)
                .map(|i| (i * 37 % 251) as f32 / 125. - 1.)
                .collect(),
            vec![1, 384, 3, 5],
        )?;
        x.set_requires_grad(true)?;
        let steps = [
            Step {
                inputs: vec![0],
                op: Op::Values,
            },
            Step {
                inputs: vec![0, 1],
                op: Op::Attention,
            },
        ];
        let eval = no_grad(|| gpu::run(&x, &steps, &[2], false))?;
        let train = gpu::run(&x, &steps, &[2], true)?;
        train[0].mul(&train[0])?.sum()?.backward()?;
        Ok([eval[0].data(), train[0].data(), x.grad().unwrap()])
    }

    #[test]
    #[ignore = "requires a hardware Vulkan adapter"]
    fn native_half_attention_and_session() -> Result<()> {
        let full = gpu::enable(None)?;
        assert!(!gpu::mixed_precision());
        let device = gpu::active_device()?;
        if !device.supports_f16() {
            let error = gpu::enable_with_precision(None, true).unwrap_err();
            assert!(error.to_string().contains("SHADER_F16"));
            assert!(gpu::enabled() && !gpu::mixed_precision());
            return Ok(());
        }
        let reference = attention_outputs()?;
        // Non-tile sizes and an odd head count exercise both slicing and
        // concatenation. The fractional part rounds away only in F16.
        let a = device.upload(&Tensor::from_f32_values(
            (0..42).map(|i| (i / 14 + 1) as f32 + 0.0001).collect(),
            vec![3, 2, 7],
        )?)?;
        let b = device.upload(&Tensor::from_f32_values(vec![1.; 105], vec![3, 7, 5])?)?;
        let f32 = attention_product(&a, &b, false)?;
        let mixed = gpu::enable_with_precision(None, true)?;
        drop(full);
        assert!(gpu::mixed_precision());
        let f16 = attention_product(&a, &b, true)?;
        let data = device.download(&[&f32, &f16])?;
        assert_eq!(data[1].shape(), [3, 2, 5]);
        for (i, (full, half)) in data[0].data().iter().zip(data[1].data()).enumerate() {
            assert_eq!(half, (7 * (i / 10 + 1)) as f64);
            assert!(*full > half);
        }
        for ((a, b), name) in
            reference
                .iter()
                .zip(attention_outputs()?)
                .zip(["inference", "training", "gradient"])
        {
            assert_eq!(a.len(), b.len());
            let diff = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
            let norm = a.iter().map(|v| v * v).sum::<f64>();
            let relative = (diff / norm).sqrt();
            eprintln!("attention {name} relative L2 error {relative:.6}");
            assert!(relative > 0. && relative < 0.005, "{name}: {relative}");
        }
        drop(mixed);
        assert!(!gpu::enabled() && !gpu::mixed_precision());
        Ok(())
    }

    #[test]
    #[ignore = "requires a Vulkan device with SHADER_F16"]
    fn all_tasks_half_training_and_deploy() -> Result<()> {
        let session = gpu::enable_with_precision(None, true)?;
        let x = Tensor::from_f32_values(
            (0..2 * 3 * 64 * 96)
                .map(|i| (i * 13 % 251) as f32 / 251.)
                .collect(),
            vec![2, 3, 64, 96],
        )?;
        for task in Task::ALL {
            let mut model = Yolo26::for_task(Scale::N, task, task.default_nc(), [17, 3], 5)?;
            model.train();
            let inputs = x.detach();
            inputs.set_requires_grad(true)?;
            let outputs = model.run(&inputs, true)?;
            let mut loss = outputs[0].mul(&outputs[0])?.mean()?;
            for out in &outputs[1..] {
                loss = loss.add(&out.mul(out)?.mean()?)?;
            }
            assert!(loss.item()?.is_finite());
            loss.backward()?;
            let grad = inputs.grad().unwrap();
            assert!(grad.iter().all(|v| v.is_finite()));
            assert!(grad.iter().any(|&v| v != 0.));
            assert!(model.parameters().iter().all(|p| p.dtype() == DType::F32));
            let deploy = model.into_deploy()?;
            let first = no_grad(|| deploy.run(&x, false))?;
            let replay = no_grad(|| deploy.run(&x, false))?;
            for (a, b) in first.iter().zip(replay) {
                assert_eq!(a.dtype(), DType::F32);
                assert!(a.data().iter().all(|v| v.is_finite()));
                assert_eq!(a.data(), b.data());
            }
            eprintln!("{session} {task:?} AMP backward and deployment replay passed");
        }
        Ok(())
    }
}
