use super::*;
use std::collections::HashSet;

/// In-place optimizer for a named graph, with one device allocation per
/// moment. Each slot holds the original weight and its moving average.
#[derive(Debug)]
pub struct YoloOptimizerKernels {
    gpu: Gpu,
    parameters: Vec<(GpuTensor, GpuTensor)>,
    bound: HashSet<Buffer>,
    moments: Vec<GpuTensor>,
    partials: GpuTensor,
    total: GpuTensor,
    clipped: Option<GpuTensor>,
    norm: ComputePipeline,
    update: ComputePipeline,
}

fn blocks(t: &GpuTensor) -> u32 {
    t.numel().div_ceil(4096).min(128) as u32
}

fn grid(t: &GpuTensor) -> [u32; 2] {
    let n = t.numel().div_ceil(256) as u32;
    [n.min(65535), n.div_ceil(65535)]
}

fn bits(value: f64) -> u32 {
    (value as f32).to_bits()
}

fn check_pair(gpu: &Gpu, a: &GpuTensor, b: &GpuTensor) -> Result<()> {
    gpu.check(a)?;
    gpu.check(b)?;
    if a.shape != b.shape || a.tokens.is_some() || b.tokens.is_some() || a.buffer == b.buffer {
        return Err(invalid(
            "expected distinct, matching floating-point GPU tensors",
        ));
    }
    Ok(())
}

impl YoloOptimizerKernels {
    /// Each pair consists of a trainable weight and its separate EMA buffer.
    pub fn new(gpu: &Gpu, parameters: Vec<(GpuTensor, GpuTensor)>, adamw: bool) -> Result<Self> {
        let largest = parameters
            .iter()
            .map(|(p, _)| p.numel())
            .max()
            .ok_or_else(|| invalid("expected trainable parameters"))?;
        let mut bound = HashSet::new();
        let mut moments = Vec::new();
        for (p, ema) in &parameters {
            check_pair(gpu, p, ema)?;
            if !bound.insert((*p.buffer).clone()) || !bound.insert((*ema.buffer).clone()) {
                return Err(invalid("duplicate parameter or EMA buffer"));
            }
            moments.push(gpu.allocate(p.shape())?);
            if adamw {
                moments.push(gpu.allocate(p.shape())?);
            }
        }
        let count = parameters.iter().map(|(p, _)| blocks(p) as usize).sum();
        let device = &gpu.0.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("YOLO optimizer"),
            source: wgpu::ShaderSource::Wgsl(include_str!("optimizer.wgsl").into()),
        });
        let compile = |name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let norm = compile("norm");
        let update = compile(if adamw { "clip" } else { "nesterov" });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(backend(error));
        }
        Ok(Self {
            gpu: gpu.clone(),
            parameters,
            bound,
            moments,
            partials: gpu.allocate(&[count, 2])?,
            total: gpu.allocate(&[2])?,
            clipped: adamw.then(|| gpu.allocate(&[largest])).transpose()?,
            norm,
            update,
        })
    }

    /// Read one momentum tensor per parameter, or first/second pairs for AdamW.
    pub fn moments(&self) -> Result<Vec<Tensor>> {
        self.gpu.download(&self.moments.iter().collect::<Vec<_>>())
    }

    /// Overwrite existing buffers only after checking every source.
    pub fn restore_moments(&mut self, values: &[Tensor]) -> Result<()> {
        if self.moments.len() != values.len() {
            return Err(invalid("invalid GPU optimizer moments"));
        }
        for (p, t) in self.moments.iter().zip(values) {
            if p.shape() != t.shape()
                || !t.cpu_read(|v| v.iter().all(|x| x.is_finite()), |_| false)?
            {
                return Err(invalid("invalid GPU optimizer moments"));
            }
        }
        for (p, value) in self.moments.iter().zip(values) {
            p.write_slot(value)?;
        }
        Ok(())
    }

    // A single submission and an eight-byte readback. Missing gradients do
    // not contribute and never leave stale partial sums in the reduction.
    fn clip_factor(&self, gradients: &[Option<&GpuTensor>]) -> Result<f64> {
        if gradients.iter().all(Option::is_none) {
            return Ok(1.);
        }
        let gpu = &self.gpu;
        let result = gpu.compute_host(|| {
            gpu.record(|enc| {
                let mut offset = 0;
                for grad in gradients.iter().flatten() {
                    let n = blocks(grad);
                    gpu.dispatch(
                        enc,
                        &self.norm,
                        &[offset, 0, 0, 0, 0, 0, 0],
                        &[&grad.buffer, &self.partials.buffer],
                        [n, 1],
                    )?;
                    offset += n;
                }
                gpu.dispatch(
                    enc,
                    &self.norm,
                    &[0, offset, 0, 0, 0, 0, 0],
                    &[&self.partials.buffer, &self.total.buffer],
                    [1, 1],
                )
            })?;
            Ok(self.total.clone())
        })?;
        let pair = result.data();
        let norm = pair[0] * pair[1].sqrt();
        if pair[0] < 0. || !norm.is_finite() {
            return Err(invalid("nonfinite GPU gradient"));
        }
        Ok((10. / (norm + 1e-6)).min(1.))
    }

    fn average(
        &self,
        enc: &mut CommandEncoder,
        p: &GpuTensor,
        ema: &GpuTensor,
        decay: f64,
    ) -> Result<()> {
        self.gpu.dispatch(
            enc,
            &self.gpu.0.ema,
            &[p.numel() as u32, bits(decay), bits(1. - decay)],
            &[&p.buffer, &ema.buffer],
            grid(p),
        )
    }

    /// Average additional floating-point state, e.g. BatchNorm running statistics.
    pub fn update_buffers<'a>(
        &self,
        pairs: impl IntoIterator<Item = (&'a GpuTensor, &'a GpuTensor)>,
        decay: f64,
    ) -> Result<()> {
        if !(0.0..=1.0).contains(&decay) {
            return Err(invalid("invalid EMA decay"));
        }
        self.gpu.record(|enc| {
            for (p, ema) in pairs {
                check_pair(&self.gpu, p, ema)?;
                self.average(enc, p, ema, decay)?;
            }
            Ok(())
        })
    }

    /// The schedule gives (learning rate, weight decay, next parameter step)
    /// in binding order. Only participating parameters advance their moments.
    /// EMA includes all parameters, even when a branch had no gradient.
    pub fn step(
        &mut self,
        gradients: &[Option<&GpuTensor>],
        schedule: &[(f64, f64, u64)],
        momentum: f64,
        ema_decay: f64,
    ) -> Result<()> {
        if gradients.len() != self.parameters.len()
            || schedule.len() != gradients.len()
            || !(0.0..=1.0).contains(&ema_decay)
            || !(0.0..1.0).contains(&momentum)
            || (self.clipped.is_none() && momentum == 0.)
        {
            return Err(invalid("invalid GPU optimizer schedule"));
        }
        for (((p, _), grad), &(lr, decay, step)) in
            self.parameters.iter().zip(gradients).zip(schedule)
        {
            if lr < 0. || decay < 0. || !(lr as f32 * decay as f32).is_finite() || step == 0 {
                return Err(invalid("invalid learning rate, decay or step"));
            }
            if let Some(g) = grad {
                self.gpu.check(g)?;
                if g.shape != p.shape || g.tokens.is_some() || self.bound.contains(&*g.buffer) {
                    return Err(invalid("invalid or aliased GPU gradient"));
                }
            }
        }
        let clip = self.clip_factor(gradients)?;
        // Split extreme coefficients on devices which flush subnormals to zero.
        let (a, b) = if clip < f32::MIN_POSITIVE as f64 {
            (clip.sqrt(), clip.sqrt())
        } else {
            (clip, 1.)
        };
        let gpu = &self.gpu;
        gpu.record(|enc| {
            for (i, (p, ema)) in self.parameters.iter().enumerate() {
                if let Some(grad) = gradients[i] {
                    let (lr, decay, step) = schedule[i];
                    let cfg = [
                        0,
                        0,
                        bits(a),
                        bits(b),
                        bits(lr),
                        bits(decay),
                        bits(momentum),
                    ];
                    if let Some(scratch) = &self.clipped {
                        let g = if clip < 1. {
                            gpu.dispatch(
                                enc,
                                &self.update,
                                &cfg,
                                &[&grad.buffer, &scratch.buffer],
                                grid(p),
                            )?;
                            scratch
                        } else {
                            grad
                        };
                        // Use XiyiML's Adam shader, decoupled decay, no AMSGrad.
                        let beta2: f64 = 0.999;
                        let args = [
                            bits(lr),
                            bits(momentum),
                            bits(beta2),
                            bits(1e-8),
                            bits(1. - momentum.powf(step as f64)),
                            bits(1. - beta2.powf(step as f64)),
                            bits(decay),
                            1,
                            0,
                            bits(1. - momentum),
                            bits(1. - beta2),
                            0,
                        ];
                        gpu.dispatch(
                            enc,
                            &gpu.0.adam,
                            &args,
                            &[
                                &g.buffer,
                                &p.buffer,
                                &self.moments[2 * i].buffer,
                                &self.moments[2 * i + 1].buffer,
                                &gpu.0.dummy,
                            ],
                            grid(p),
                        )?;
                    } else {
                        gpu.dispatch(
                            enc,
                            &self.update,
                            &cfg,
                            &[&grad.buffer, &p.buffer, &self.moments[i].buffer],
                            grid(p),
                        )?;
                    }
                }
                self.average(enc, p, ema, ema_decay)?;
            }
            Ok(())
        })
    }
}
