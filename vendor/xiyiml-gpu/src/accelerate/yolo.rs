//! Local, typed access to existing XiyiML kernels for a multi-output detector.
use super::*;

impl Gpu {
    /// Record an arbitrary set of device operations in a single submission.
    /// Host reads are disallowed inside the closure.
    pub fn segment_ops<T>(&self, run: impl FnOnce() -> Result<T>) -> Result<T> {
        self.segment(run)
    }
}

#[derive(Clone, Debug)]
pub struct BatchNorm2dOp(batch_norm::BatchNorm);

impl BatchNorm2dOp {
    pub fn from_cpu(gpu: &Gpu, layer: &nn::BatchNorm2d) -> Result<Self> {
        let bn = batch_norm::BatchNorm::lower(gpu, layer)?
            .ok_or_else(|| invalid("expected BatchNorm2d"))?;
        if bn.params.len() != 2 || bn.running.len() != 3 {
            return Err(invalid("expected affine BatchNorm2d with running statistics"));
        }
        Ok(Self(bn))
    }

    /// Live affine weights, in the same order as nn::BatchNorm2d.
    pub fn parameters(&self) -> &[GpuTensor] {
        &self.0.params
    }

    /// Running mean and variance. The packed integer counter is synced separately.
    pub fn statistics(&self) -> &[(Tensor, GpuTensor)] {
        &self.0.running[..2]
    }

    pub fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        self.0.params[0].gpu.check(x)?;
        self.0.forward(x)
    }

    pub fn backward(&self, x: &GpuTensor, dy: &GpuTensor) -> Result<(GpuTensor, [GpuTensor; 2])> {
        self.0.params[0].gpu.check(x)?;
        x.gpu.check(dy)?;
        if x.shape() != dy.shape() {
            return Err(invalid("batch norm seed must match the input shape"));
        }
        let (dx, grads) = self.0.gradients(x, dy, true)?;
        Ok((dx.expect("requested input gradient"), grads))
    }

    /// Collectively read back running means, variances and counters.
    pub fn sync(gpu: &Gpu, layers: &[&Self]) -> Result<()> {
        let running: Vec<_> = layers
            .iter()
            .flat_map(|layer| &layer.0.running)
            .map(|(_, value)| value)
            .collect();
        let data = gpu.download(&running)?;
        for (layer, chunk) in layers.iter().zip(data.as_chunks::<3>().0) {
            let [mean, var, count] = chunk;
            let count = batch_norm::decode_count(count)?;
            for ((dest, _), source) in layer.0.running.iter().zip([mean, var, &count]) {
                dest.assign_tensor(source)?;
            }
        }
        Ok(())
    }
}

mod optimizer;
pub use optimizer::YoloOptimizerKernels;

mod bce;
