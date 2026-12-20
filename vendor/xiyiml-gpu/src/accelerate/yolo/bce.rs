use super::*;

impl Gpu {
    fn yolo_bce_pipeline(&self) -> Result<&ComputePipeline> {
        let slot = &self.0.yolo_bce;
        if let Some(pipeline) = slot.get() {
            return Ok(pipeline);
        }
        let device = &self.0.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("YOLO classification"),
            source: wgpu::ShaderSource::Wgsl(include_str!("bce.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("YOLO classification"),
            layout: None,
            module: &module,
            entry_point: Some("bce"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(backend(error));
        }
        Ok(slot.get_or_init(|| pipeline))
    }

    /// Stable, weighted BCE on the six BCHW maps (one-to-one, then
    /// one-to-many). Targets are [2, batch * anchors, 2] class/weight pairs,
    /// with each image's P3/P4/P5 anchors concatenated in spatial order.
    /// Return the scalar and full output derivatives, zero outside classes.
    pub fn yolo_bce(
        &self,
        maps: &[GpuTensor],
        labels: &GpuTensor,
        classes: usize,
        scales: [f32; 2],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        self.check(labels)?;
        if maps.len() != 6
            || !(1..=1 << 24).contains(&classes)
            || labels.tokens.is_some()
            || !scales.iter().all(|s| s.is_finite())
        {
            return Err(invalid("invalid detector BCE configuration"));
        }
        let mut anchors = 0;
        let mut groups = Vec::with_capacity(6);
        for (i, t) in maps.iter().enumerate() {
            self.check(t)?;
            let [b, c, h, w] = t.shape() else {
                return Err(invalid("expected BCHW detector maps"));
            };
            if t.tokens.is_some()
                || *c < 4 + classes
                || *b != maps[0].shape()[0]
                || maps[i % 3].shape() != t.shape()
            {
                return Err(invalid("inconsistent detector maps"));
            }
            if i < 3 {
                anchors += h * w;
            }
            groups.push(t.numel().div_ceil(256).min(1024));
        }
        let rows = maps[0].shape()[0] * anchors;
        if labels.shape() != [2, rows, 2] {
            return Err(invalid("invalid detector class targets"));
        }
        let pipe = self.yolo_bce_pipeline()?;
        let partials = self.allocate(&[groups.iter().sum()])?;
        self.segment(|| {
            let gradients = self.record(|enc| {
                let mut gradients = Vec::with_capacity(6);
                let mut offset = 0;
                let mut start = 0;
                for (i, (x, blocks)) in maps.iter().zip(groups).enumerate() {
                    if i == 3 {
                        start = rows;
                    }
                    let plane = x.shape()[2] * x.shape()[3];
                    let dx = self.allocate(x.shape())?;
                    self.dispatch(
                        enc,
                        pipe,
                        &[
                            x.numel() as u32,
                            x.shape()[1] as u32,
                            plane as u32,
                            classes as u32,
                            anchors as u32,
                            start as u32,
                            offset as u32,
                            scales[i / 3].to_bits(),
                        ],
                        &[&x.buffer, &labels.buffer, &dx.buffer, &partials.buffer],
                        [blocks as u32, 1],
                    )?;
                    offset += blocks;
                    start += plane;
                    gradients.push(dx);
                }
                Ok(gradients)
            })?;
            Ok((partials.sum()?, gradients))
        })
    }
}
