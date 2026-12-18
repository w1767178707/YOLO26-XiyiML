//! Requires a hardware Vulkan adapter. Run these tests with --ignored.
use super::{enable, enabled, run};
use crate::model::{Op, Step};
use xiyiml::{
    DType, Result, Tensor,
    nn::{ConvNdConfig, ConvTranspose2d, Module},
    no_grad,
    random::Rng,
};

fn close(reference: &[f64], gpu: &[f64], context: &str) {
    assert_eq!(reference.len(), gpu.len(), "{context}");
    for (i, (&a, &b)) in reference.iter().zip(gpu).enumerate() {
        assert!(
            (a - b).abs() <= 2e-5 * (1. + a.abs()),
            "{context} [{i}] {a} vs {b}"
        );
    }
}

fn input() -> Result<Tensor> {
    let x = Tensor::from_f32_values(
        (0..2 * 4 * 3 * 5)
            .map(|i| ((i * 13) % 67) as f32 / 67. - 0.5)
            .collect(),
        vec![2, 4, 3, 5],
    )?;
    x.set_requires_grad(true)?;
    Ok(x)
}

fn graph() -> Result<Vec<Step>> {
    let mut config = ConvNdConfig::new(4, 4, [2; 2]);
    config.stride = vec![2; 2];
    let conv = ConvTranspose2d::new(config, &mut Rng::new(42))?;
    conv.to_dtype(DType::F32)?;
    Ok(vec![
        Step {
            inputs: vec![0],
            op: Op::Transpose(Box::new(conv)),
        },
        Step {
            inputs: vec![1],
            op: Op::Detach,
        },
        Step {
            inputs: vec![1, 2],
            op: Op::Add,
        },
    ])
}

fn gradients(device: bool) -> Result<Vec<Vec<f64>>> {
    let x = input()?;
    let steps = graph()?;
    let (a, b) = if device {
        let y = run(&x, &steps, &[1, 3], true)?;
        (y[0].clone(), y[1].clone())
    } else {
        let a = steps[0].op.run(std::slice::from_ref(&x), true)?;
        let detached = steps[1].op.run(std::slice::from_ref(&a), true)?;
        let b = steps[2].op.run(&[a.clone(), detached], true)?;
        (a, b)
    };
    let loss = a.mul(&b)?.sum()?;
    loss.backward()?;
    let Op::Transpose(ref layer) = steps[0].op else {
        unreachable!()
    };
    Ok(vec![
        a.data(),
        b.data(),
        x.grad().unwrap(),
        layer.weight.grad().unwrap(),
        layer.bias.as_ref().unwrap().grad().unwrap(),
    ])
}

#[test]
#[ignore = "requires a hardware Vulkan device"]
fn transpose_multi_output_and_cache() -> Result<()> {
    let cpu = gradients(false)?;
    let session = enable(None)?;
    assert!(enabled());
    let gpu = gradients(true)?;
    for ((a, b), name) in cpu.iter().zip(&gpu).zip([
        "first output",
        "second output",
        "input gradient",
        "weight gradient",
        "bias gradient",
    ]) {
        close(a, b, name);
    }

    let x = input()?;
    let steps = graph()?;
    let predict = || no_grad(|| run(&x, &steps, &[3], false));
    let first = predict()?;
    let replay = predict()?;
    close(&first[0].data(), &replay[0].data(), "cached forward");
    let Op::Transpose(ref layer) = steps[0].op else {
        unreachable!()
    };
    let bias = layer.bias.as_ref().unwrap();
    let updated = bias.data().iter().map(|v| v + 0.75).collect::<Vec<_>>();
    bias.assign(&updated)?;
    let refreshed = predict()?;
    let expected = first[0].data().iter().map(|v| v + 1.5).collect::<Vec<_>>();
    close(&expected, &refreshed[0].data(), "updated weights");
    drop(session);
    assert!(!enabled());
    Ok(())
}
