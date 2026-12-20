//! YOLO training with XiyiML Vulkan tensors. Weights and moments remain
//! resident until a checkpoint is explicitly requested.

use super::{Group, Kind};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
use xiyiml::{DType, Tensor};
use xiyiml_gpu::{Gpu, GpuTensor, YoloOptimizerKernels};

#[derive(Debug)]
struct Slot {
    name: String,
    group: Group,
    shape: Vec<usize>,
}

#[derive(Debug)]
pub struct DeviceOptimizer {
    kind: Kind,
    decay: f64,
    slots: Vec<Slot>,
    // Global step followed by per-parameter counters in CPU checkpoint order.
    steps: Vec<i64>,
    kernels: YoloOptimizerKernels,
}

impl DeviceOptimizer {
    pub fn new(
        gpu: &Gpu,
        kind: Kind,
        decay: f64,
        mut parameters: BTreeMap<String, GpuTensor>,
        mut ema: BTreeMap<String, GpuTensor>,
    ) -> Result<Self> {
        ensure!(kind != Kind::MuSgd, "MuSGD requires the CPU optimizer");
        ensure!(
            (decay as f32).is_finite() && decay >= 0.,
            "invalid weight decay"
        );
        ensure!(
            parameters.keys().eq(ema.keys()),
            "EMA parameter names mismatch"
        );
        let mut slots: Vec<_> = parameters
            .iter()
            .map(|(name, p)| Slot {
                name: name.clone(),
                group: Group::for_parameter(name, kind),
                shape: p.shape().to_vec(),
            })
            .collect();
        // The input map is already sorted by name; preserve that order within groups.
        slots.sort_by_key(|s| s.group);
        let pairs = slots
            .iter()
            .map(|s| {
                (
                    parameters.remove(&s.name).unwrap(),
                    ema.remove(&s.name).unwrap(),
                )
            })
            .collect();
        Ok(Self {
            kind,
            decay,
            steps: vec![0; slots.len() + 1],
            slots,
            kernels: YoloOptimizerKernels::new(gpu, pairs, kind == Kind::AdamW)?,
        })
    }

    /// Called outside command capture because the finite check synchronizes
    /// once, before any parameter, moment, EMA or counter can be changed.
    pub fn step(
        &mut self,
        grads: &BTreeMap<String, GpuTensor>,
        lr: f64,
        momentum: f64,
        bias_offset: f64,
        ema_decay: f64,
    ) -> Result<()> {
        ensure!(
            lr >= 0. && bias_offset >= 0. && ((lr + bias_offset) as f32).is_finite(),
            "invalid learning rate or warmup bias"
        );
        ensure!(self.steps[0] < i64::MAX, "optimizer step overflow");
        let mut ordered = Vec::with_capacity(self.slots.len());
        let mut schedule = Vec::with_capacity(self.slots.len());
        for (slot, &step) in self.slots.iter().zip(&self.steps[1..]) {
            let g = grads.get(&slot.name);
            ensure!(
                g.is_none_or(|g| g.shape() == slot.shape),
                "gradient shape mismatch for {}",
                slot.name
            );
            ordered.push(g);
            schedule.push((
                slot.group.rate(lr, bias_offset),
                if slot.group.decay { self.decay } else { 0. },
                step as u64 + 1,
            ));
        }
        ensure!(
            ordered.iter().flatten().count() == grads.len(),
            "gradient for an unknown parameter"
        );
        self.kernels
            .step(&ordered, &schedule, momentum, ema_decay)?;
        self.steps[0] += 1;
        for (n, g) in self.steps[1..].iter_mut().zip(ordered) {
            *n += i64::from(g.is_some());
        }
        Ok(())
    }

    /// Floating-point running statistics are updated separately from weights.
    pub fn update_buffers(
        &self,
        parameters: &BTreeMap<String, GpuTensor>,
        ema: &BTreeMap<String, GpuTensor>,
        decay: f64,
    ) -> Result<()> {
        ensure!(
            parameters.keys().eq(ema.keys()),
            "EMA buffer names mismatch"
        );
        self.kernels
            .update_buffers(parameters.values().zip(ema.values()), decay)?;
        Ok(())
    }

    fn moment_keys(&self) -> &'static [&'static str] {
        match self.kind {
            Kind::AdamW => &["first", "second"],
            _ => &["first"],
        }
    }

    /// Checkpoint moments use the CPU optimizer's F64 format.
    pub fn state(&self) -> Result<BTreeMap<String, Tensor>> {
        let mut state = BTreeMap::new();
        state.insert(
            format!("optim.{:?}.steps", self.kind),
            Tensor::from_i64(self.steps.clone(), [self.steps.len()])?,
        );
        state.insert("optim.decay".into(), Tensor::scalar(self.decay));
        let mut moments = self.kernels.moments()?.into_iter();
        for slot in &self.slots {
            for key in self.moment_keys() {
                let t = moments.next().context("missing GPU moment")?;
                state.insert(
                    format!("optim.{key}.{}", slot.name),
                    t.to_dtype(DType::F64)?,
                );
            }
        }
        Ok(state)
    }

    pub fn restore(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        let get = |k: &str| {
            state
                .get(k)
                .with_context(|| format!("missing {k} in checkpoint"))
        };
        ensure!(
            get("optim.decay")?.item()? == self.decay,
            "optimizer weight decay mismatch"
        );
        let steps = get(&format!("optim.{:?}.steps", self.kind))?.data_i64()?;
        ensure!(
            steps.len() == self.steps.len() && steps.iter().all(|&n| n >= 0 && n <= steps[0]),
            "invalid optimizer counters"
        );
        let mut moments = Vec::new();
        for (slot, &step) in self.slots.iter().zip(&steps[1..]) {
            for &key in self.moment_keys() {
                let name = format!("optim.{key}.{}", slot.name);
                let t = get(&name)?;
                ensure!(
                    t.dtype() == DType::F64 && t.shape() == slot.shape,
                    "invalid {name} tensor"
                );
                ensure!(
                    t.data().iter().all(|&v| (v as f32).is_finite()
                        && (key != "second" || v >= 0.)
                        && (step > 0 || v == 0.)),
                    "invalid {name} values"
                );
                moments.push(t.to_dtype(DType::F32)?);
            }
        }
        self.kernels.restore_moments(&moments)?;
        self.steps = steps;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::Optimizer;
    use xiyiml::safetensors::{SafeTensors, decode, encode};

    fn close(lhs: &[f64], rhs: &[f64]) {
        assert_eq!(lhs.len(), rhs.len());
        for (&a, &b) in lhs.iter().zip(rhs) {
            assert!((a - b).abs() < 2e-6 * (1. + b.abs()), "{a} vs {b}");
        }
    }

    fn upload(gpu: &Gpu, data: &[f32]) -> Result<GpuTensor> {
        Ok(gpu.upload(&Tensor::from_f32_values(data.to_vec(), vec![data.len()])?)?)
    }

    fn round_trip(tensors: BTreeMap<String, Tensor>) -> Result<BTreeMap<String, Tensor>> {
        let bytes = encode(&SafeTensors::new(tensors, Default::default())?)?;
        Ok(decode(&bytes)?.tensors)
    }

    #[test]
    #[ignore = "requires a hardware Vulkan adapter"]
    fn cpu_parity_and_bidirectional_resume() -> Result<()> {
        let gpu = Gpu::new()?;
        for kind in [Kind::AdamW, Kind::Sgd] {
            let names = ["a.bias", "w.weight", "z.bn.weight"];
            let mut params = BTreeMap::new();
            let mut ema = BTreeMap::new();
            let mut host = Vec::new();
            let mut expected_ema = [[1., -2.]; 3];
            for name in names {
                let p = Tensor::from_f32_values(vec![1., -2.], vec![2])?;
                p.set_requires_grad(true)?;
                params.insert(name.to_string(), gpu.upload(&p)?);
                ema.insert(name.to_string(), gpu.upload(&p)?);
                host.push((name.to_owned(), p));
            }
            let mut cpu = Optimizer::new(host.clone(), kind, 0.2)?;
            let mut opt = DeviceOptimizer::new(&gpu, kind, 0.2, params.clone(), ema.clone())?;
            for (i, (lr, beta, offset, d, values)) in [
                (0., 0.8, 0.07, 0.1, &[[30., -30.], [40., 0.]][..]),
                (0.01, 0.9, 0.04, 0.7, &[[1., 2.], [2., -3.], [4., -2.]][..]),
                (0.1, 0.9, 0., 0.8, &[[0., 0.], [0., 0.], [0., 0.]][..]),
            ]
            .into_iter()
            .enumerate()
            {
                let mut grads = BTreeMap::new();
                for ((name, p), g) in host.iter().zip(values) {
                    p.set_grad(g.iter().map(|&v| v as f64).collect())?;
                    grads.insert(name.clone(), upload(&gpu, g)?);
                }
                cpu.step_with_bias(lr, beta, offset)?;
                let before = gpu.transfer_stats();
                opt.step(&grads, lr, beta, offset, d)?;
                let after = gpu.transfer_stats();
                assert_eq!(after.uploaded_bytes, before.uploaded_bytes);
                assert_eq!(after.downloaded_bytes - before.downloaded_bytes, 8);
                for ((name, p), avg) in host.iter().zip(&mut expected_ema) {
                    let weights = p.data();
                    close(&params[name].to_cpu()?.data(), &weights);
                    for (v, w) in avg.iter_mut().zip(weights) {
                        *v = d * *v + (1. - d) * w;
                    }
                    close(&ema[name].to_cpu()?.data(), avg);
                }
                let cpu_state = cpu.state()?;
                let device_state = opt.state()?;
                assert!(cpu_state.keys().eq(device_state.keys()));
                for (key, v) in &cpu_state {
                    let got = &device_state[key];
                    assert_eq!(v.dtype(), got.dtype());
                    assert_eq!(v.shape(), got.shape());
                    if v.dtype() == DType::I64 {
                        assert_eq!(v.data_i64()?, got.data_i64()?);
                    } else {
                        close(&v.data(), &got.data());
                    }
                }
                if i == 0 {
                    let mut bad = cpu_state.clone();
                    bad.insert(
                        "optim.first.w.weight".into(),
                        Tensor::new(vec![9.; 2], [2])?,
                    );
                    bad.remove("optim.first.a.bias");
                    assert!(opt.restore(&bad).is_err());
                    assert_eq!(
                        opt.state()?["optim.first.w.weight"].data(),
                        device_state["optim.first.w.weight"].data()
                    );
                    cpu = Optimizer::new(host.clone(), kind, 0.2)?;
                    cpu.restore(&round_trip(device_state)?)?;
                    opt = DeviceOptimizer::new(&gpu, kind, 0.2, params.clone(), ema.clone())?;
                    opt.restore(&round_trip(cpu_state)?)?;
                }
            }
            let src = BTreeMap::from([("bn.mean".into(), upload(&gpu, &[2.])?)]);
            let avg = BTreeMap::from([("bn.mean".into(), upload(&gpu, &[6.])?)]);
            opt.update_buffers(&src, &avg, 0.75)?;
            close(&avg["bn.mean"].to_cpu()?.data(), &[5.]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a hardware Vulkan adapter"]
    fn finite_check_before_update_and_large_norm() -> Result<()> {
        let gpu = Gpu::new()?;
        let n = 8193;
        let param = upload(&gpu, &vec![1.; n])?;
        let ema = upload(&gpu, &vec![2.; n])?;
        let single = |t| BTreeMap::from([("w".to_owned(), t)]);
        let mut opt = DeviceOptimizer::new(
            &gpu,
            Kind::Sgd,
            0.,
            single(param.clone()),
            single(ema.clone()),
        )?;
        let mut g = vec![f32::MAX; n];
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            g[n - 1] = invalid;
            assert!(
                opt.step(&single(upload(&gpu, &g)?), 1., 0.5, 0., 0.)
                    .is_err()
            );
            assert_eq!(opt.state()?["optim.Sgd.steps"].data_i64()?, [0, 0]);
            assert_eq!(param.to_cpu()?.data(), vec![1.; n]);
            assert_eq!(ema.to_cpu()?.data(), vec![2.; n]);
        }
        g[n - 1] = f32::MAX;
        opt.step(&single(upload(&gpu, &g)?), 1., 0.5, 0., 0.)?;
        close(
            &param.to_cpu()?.data(),
            &vec![1. - 15. / (n as f64).sqrt(); n],
        );
        Ok(())
    }
}
