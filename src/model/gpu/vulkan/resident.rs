//! Single-adapter training. The device owns mutable parameters and moments.
//! Only the task boundary and the small pose flow need CPU tensors per batch.
use super::{
    BatchNorm2dOp, DeviceTensor, Gpu, Op, Prepared, active_device, forward_cached, mixed_precision,
};
use crate::{
    Task, Yolo26,
    data::Label,
    optim::{Kind, device::DeviceOptimizer},
    semantic,
};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
use xiyiml::{DType, Tensor, nn::Module, no_grad};

type Devices = BTreeMap<String, DeviceTensor>;
#[cfg(test)]
mod tests;
type Mirror = (Tensor, DeviceTensor);

pub(crate) struct Resident {
    gpu: Gpu,
    amp: bool,
    layers: Vec<Prepared>,
    names: BTreeMap<usize, String>,
    // Raw parameters and EMA weights/statistics downloaded at epoch boundaries.
    mirrors: Vec<Mirror>,
    flow: Vec<Mirror>,
    counters: Vec<(Tensor, Tensor)>,
    buffers: Devices,
    ema_buffers: Devices,
    grads: Devices,
    optimizer: DeviceOptimizer,
}

fn sync_values(gpu: &Gpu, mirrors: &[Mirror]) -> Result<()> {
    let data = gpu.download(&mirrors.iter().map(|(_, d)| d).collect::<Vec<_>>())?;
    for ((t, _), v) in mirrors.iter().zip(data) {
        t.assign_tensor(&v)?;
    }
    Ok(())
}

impl Resident {
    pub(crate) fn new(model: &Yolo26, ema: &Yolo26, kind: Kind, decay: f64) -> Result<Self> {
        ensure!(
            model.is_training() && !ema.is_training(),
            "expected a training model and an eval EMA"
        );
        let gpu = active_device()?;
        let mut layers = Vec::new();
        let mut slots = Vec::new();
        let mut stats = BTreeMap::new();
        for step in &model.steps {
            if !matches!(step.op, Op::Conv(_) | Op::Transpose(_)) {
                continue;
            }
            let p = Prepared::new(&gpu, step)?;
            slots.push(p.kernel.weight.clone());
            slots.extend(p.kernel.bias.iter().cloned());
            if let Some(bn) = &p.norm {
                slots.extend_from_slice(bn.parameters());
                for (host, device) in bn.statistics() {
                    stats.insert(host.id(), device.clone());
                }
            }
            layers.push(p);
        }
        let mut flow = Vec::new();
        if let Some(f) = model.flow() {
            for t in f.parameters() {
                let v = gpu.upload(&t)?;
                slots.push(v.clone());
                flow.push((t, v));
            }
        }
        let mut names = BTreeMap::new();
        let mut mirrors = Vec::new();
        let params = model.named_parameters();
        ensure!(params.len() == slots.len(), "parameter count mismatch");
        let mut raw = Devices::new();
        for ((key, t), device) in params.into_iter().zip(slots) {
            ensure!(t.shape() == device.shape(), "unexpected shape for {key}");
            names.insert(t.id(), key.clone());
            raw.insert(key, device.clone());
            mirrors.push((t, device));
        }
        let mut averages = Devices::new();
        for (key, t) in ema.named_parameters() {
            let device = gpu.upload(&t)?;
            averages.insert(key, device.clone());
            mirrors.push((t, device));
        }
        let optimizer = DeviceOptimizer::new(&gpu, kind, decay, raw, averages)?;
        let mut counters = Vec::new();
        let mut buffers = Devices::new();
        let mut ema_buffers = Devices::new();
        let mut ema_cpu: BTreeMap<_, _> = ema.named_buffers().into_iter().collect();
        for (key, t) in model.named_buffers() {
            let dest = ema_cpu
                .remove(&key)
                .with_context(|| format!("missing EMA buffer {key}"))?;
            if !t.dtype().is_floating() {
                counters.push((t, dest));
                continue;
            }
            let value = match stats.remove(&t.id()) {
                Some(v) => v,
                // Pose flow includes constant Gaussian parameters and masks.
                None => gpu.upload(&t)?,
            };
            buffers.insert(key.clone(), value);
            let device = gpu.upload(&dest)?;
            ema_buffers.insert(key, device.clone());
            mirrors.push((dest, device));
        }
        ensure!(
            stats.is_empty() && ema_cpu.is_empty(),
            "unexpected training buffers"
        );
        Ok(Self {
            gpu,
            amp: mixed_precision(),
            layers,
            names,
            mirrors,
            flow,
            counters,
            buffers,
            ema_buffers,
            grads: Devices::new(),
            optimizer,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward(
        &mut self,
        model: &Yolo26,
        input: &Tensor,
        labels: &[Label],
        ids: &[u8],
        city: bool,
        epoch: usize,
        epochs: usize,
    ) -> Result<f64> {
        let gpu = &self.gpu;
        let input = gpu.upload(input)?;
        let graph = gpu.segment_ops(|| {
            forward_cached(
                gpu,
                &input,
                &model.steps,
                true,
                self.amp,
                Some(&self.layers),
            )
        })?;
        let maps = graph.outputs(&model.train_outputs);
        let mut leaves = gpu.download(&maps.iter().collect::<Vec<_>>())?;
        for t in &leaves {
            t.set_requires_grad(true)?;
        }
        let (loss, classification) = if model.task() == Task::Semantic {
            let loss = semantic::loss(&leaves[0], leaves.get(1), ids, input.shape()[2], city)?;
            (loss, None)
        } else {
            let outputs = model.training_outputs(leaves.clone());
            let (loss, cls) = crate::loss::task_loss_device(
                &outputs,
                labels,
                model.flow(),
                epoch,
                epochs,
                gpu,
                &maps,
            )?;
            (loss, Some(cls))
        };
        let value = loss.item()?;
        ensure!(value.is_finite(), "nonfinite loss");
        leaves.extend(self.flow.iter().map(|(t, _)| t.clone()));
        // Functional VJP avoids mutating leaf .grad() or retaining old graphs.
        // Accumulate only once, on the device, even for the shared pose flow.
        let gradients = loss.gradients_optional(&leaves, None, false)?;
        let (seeds, flow_grads) = gradients.split_at(maps.len());
        let mut seeds = seeds
            .iter()
            .zip(&maps)
            .map(|(g, t)| match g {
                Some(g) => gpu.upload(g),
                None => gpu.upload(&Tensor::full(t.shape(), 0., DType::F32)?),
            })
            .collect::<xiyiml::Result<Vec<_>>>()?;
        if let Some(cls) = classification {
            cls.apply(gpu, &mut seeds)?;
        }
        let mut contributions = Vec::new();
        for ((t, _), g) in self.flow.iter().zip(flow_grads) {
            if let Some(g) = g {
                contributions.push((t, gpu.upload(g)?));
            }
        }
        gpu.segment_ops(|| {
            let grads = graph.backward(gpu, &model.train_outputs, &seeds, false)?;
            contributions.extend(
                graph
                    .params
                    .iter()
                    .zip(grads)
                    .filter_map(|(t, v)| v.map(|v| (t, v))),
            );
            for (t, g) in contributions {
                let name = &self.names[&t.id()];
                if let Some(acc) = self.grads.get_mut(name) {
                    *acc = acc.add(&g)?;
                } else {
                    self.grads.insert(name.clone(), g);
                }
            }
            Ok(())
        })?;
        Ok(value)
    }

    pub(crate) fn step(
        &mut self,
        lr: f64,
        momentum: f64,
        bias_offset: f64,
        ema_decay: f64,
    ) -> Result<()> {
        self.optimizer
            .step(&self.grads, lr, momentum, bias_offset, ema_decay)?;
        self.grads.clear();
        self.optimizer
            .update_buffers(&self.buffers, &self.ema_buffers, ema_decay)?;
        no_grad(|| sync_values(&self.gpu, &self.flow))
    }

    pub(crate) fn sync(&self) -> Result<()> {
        ensure!(
            self.grads.is_empty(),
            "flush accumulated gradients before saving"
        );
        no_grad(|| {
            let norms = self
                .layers
                .iter()
                .filter_map(|p| p.norm.as_ref())
                .collect::<Vec<_>>();
            BatchNorm2dOp::sync(&self.gpu, &norms)?;
            for (src, dst) in &self.counters {
                dst.assign_tensor(src)?;
            }
            sync_values(&self.gpu, &self.mirrors)
        })
    }

    pub(crate) fn state(&self) -> Result<BTreeMap<String, Tensor>> {
        self.optimizer.state()
    }

    pub(crate) fn restore(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        self.optimizer.restore(state)
    }
}
