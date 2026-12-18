//! Compare CPU and Vulkan on a deployed model with the same SafeTensors
//! file. No dataset needed. Excludes file I/O, warm-up, decode and drawing.
#[cfg(feature = "gpu")]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use std::{path::Path, time::Instant};
    use xiyiml::Tensor;
    use yolo26::{Task, model::gpu, weights};

    let mut args = std::env::args().skip(1);
    let file = args
        .next()
        .unwrap_or_else(|| "weights/yolo26n.safetensors".into());
    let size = args.next().as_deref().unwrap_or("640").parse::<usize>()?;
    let iterations = args.next().as_deref().unwrap_or("5").parse::<usize>()?;
    let adapter = args.next();
    ensure!(
        (32..=2048).contains(&size) && size % 32 == 0,
        "size must be a multiple of 32 in [32, 2048]"
    );
    ensure!(
        (1..=1000).contains(&iterations),
        "iterations must be in [1, 1000]"
    );
    let model = weights::open(Path::new(&file))?.0.into_deploy()?;
    let input = Tensor::from_f32_values(
        (0..3 * size * size)
            .map(|i| ((i * 37 + 11) % 256) as f32 / 255.)
            .collect(),
        vec![1, 3, size, size],
    )?;
    let predict = || -> anyhow::Result<Vec<Tensor>> {
        if model.task() == Task::Semantic {
            return Ok(vec![model.semantic(&input)?.0]);
        }
        let pred = model.infer_task(&input)?;
        Ok(pred.maps.into_iter().chain(pred.proto).collect())
    };
    let measure = || -> anyhow::Result<_> {
        let outputs = predict()?;
        let mut times = Vec::with_capacity(iterations);
        for _ in 0..iterations {
            let start = Instant::now();
            std::hint::black_box(predict()?);
            times.push(start.elapsed());
        }
        times.sort_unstable();
        let mid = times.len() / 2;
        let median_ms =
            (times[mid].as_secs_f64() + times[(times.len() - 1) / 2].as_secs_f64()) * 500.;
        Ok((outputs, median_ms))
    };
    let (cpu, cpu_ms) = measure()?;
    let session = gpu::enable(adapter.as_deref())?;
    let (gpu, gpu_ms) = measure()?;
    let stats = gpu::transfer_stats().context("missing GPU transfer statistics")?;
    let mut max_err = 0.0_f64;
    let mut sum_err = 0.0;
    let mut count = 0;
    ensure!(cpu.len() == gpu.len(), "output counts differ");
    for (a, b) in cpu.iter().zip(&gpu) {
        ensure!(a.shape() == b.shape(), "output shapes differ");
        for (x, y) in a.data().iter().zip(b.data()) {
            let err = (x - y).abs();
            ensure!(err.is_finite(), "non-finite prediction");
            sum_err += err;
            max_err = max_err.max(err);
            count += 1;
        }
    }
    let mean = sum_err / count as f64;
    println!("{session}   {file}   1x3x{size}x{size}   {iterations} measured iterations");
    println!("Median CPU {cpu_ms:.3} ms   Vulkan {gpu_ms:.3} ms");
    println!("Raw output error max {max_err:.7}   mean {mean:.7}   {count} values");
    println!("Device transfers including warm-up {stats:?}");
    Ok(())
}

#[cfg(not(feature = "gpu"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("build with --features gpu to run this example")
}
