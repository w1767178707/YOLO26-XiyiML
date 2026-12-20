//! The CPU still performs assignment, box regression and task-specific losses.
//! The two heads share one upload of compact soft targets and one scalar read.
use super::{Classes, Flow, Label, TrainingOutput, many_gain, task_loss_with};
use anyhow::{Result, ensure};
use xiyiml::{DType, Tensor};
use xiyiml_gpu::{Gpu, GpuTensor};

pub(crate) struct DeviceClassification(Vec<GpuTensor>);

impl DeviceClassification {
    /// Add the BCE derivative to the CPU objective's seeds. Auxiliary outputs
    /// follow the six pyramid maps and have no direct classification term.
    pub(crate) fn apply(self, gpu: &Gpu, seeds: &mut [GpuTensor]) -> Result<()> {
        ensure!(
            seeds.len() >= self.0.len()
                && seeds
                    .iter()
                    .zip(&self.0)
                    .all(|(a, b)| a.shape() == b.shape()),
            "classification seed shapes do not match the detector outputs"
        );
        let combined = gpu.segment_ops(|| {
            seeds
                .iter()
                .zip(self.0)
                .map(|(a, b)| a.add(&b))
                .collect::<xiyiml::Result<Vec<_>>>()
        })?;
        for (seed, value) in seeds.iter_mut().zip(combined) {
            *seed = value;
        }
        Ok(())
    }
}

/// Return the complete scalar and the device contribution to its unit VJP.
/// The caller differentiates the CPU part and then calls `apply` exactly once.
pub(crate) fn task_loss_device(
    out: &TrainingOutput,
    labels: &[Label],
    flow: Option<&Flow>,
    epoch: usize,
    epochs: usize,
    gpu: &Gpu,
    outputs: &[GpuTensor],
) -> Result<(Tensor, DeviceClassification)> {
    let heads = out.one2one.iter().chain(&out.one2many);
    ensure!(
        outputs.len() >= 6
            && heads
                .zip(outputs)
                .all(|(a, b)| a.dtype() == DType::F32 && a.shape() == b.shape()),
        "expected six matching F32 detector maps"
    );
    let mut packed = Vec::new();
    let mut scales = [0.; 2];
    let gain = many_gain(epoch, epochs);
    let mut collect = |data: Classes<'_>, one: bool, scale: f64| -> Result<Tensor> {
        let branch = usize::from(!one);
        let rows = data.flat.shape()[0];
        packed.resize(4 * rows, 0.);
        for p in data.positives {
            let pos = 2 * (branch * rows + p.row);
            packed[pos] = data.targets[p.target].class as f32;
            packed[pos + 1] = p.weight as f32;
        }
        scales[branch] = (0.5 * scale * if one { 1. - gain } else { gain }) as f32;
        // Empty batches still need a differentiable CPU objective with zero
        // output gradients, even when BCE is the only nonzero term.
        Ok(data
            .flat
            .narrow(0, 0, 1)?
            .narrow(1, 0, 1)?
            .sum()?
            .scale(0.)?)
    };
    let cpu = task_loss_with(out, labels, flow, epoch, epochs, &mut collect)?;
    let rows = packed.len() / 4;
    let targets = gpu.upload(&Tensor::from_f32_values(packed, vec![2, rows, 2])?)?;
    let (bce, gradients) = gpu.yolo_bce(&outputs[..6], &targets, out.nc, scales)?;
    let value = gpu.download(&[&bce])?[0].item()?;
    Ok((cpu.add_scalar(value)?, DeviceClassification(gradients)))
}
