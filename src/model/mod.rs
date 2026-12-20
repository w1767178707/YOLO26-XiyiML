//! YOLO26 P3–P5 detector. The bundled architecture is compiled once at construction.
mod blocks;
pub mod gpu;
use crate::{Task, loss::Flow};
mod config;
use anyhow::{Result, ensure};
pub use config::{LayerInfo, Scale};
use xiyiml::{
    DType, Tensor,
    nn::{self, BatchNorm2d, Conv2d, Module},
    no_grad,
};

#[derive(Debug, Copy, Clone)]
struct Value {
    id: usize,
    c: usize,
}

#[derive(Debug)]
struct Layer {
    path: String,
    conv: Conv2d,
    bn: Option<BatchNorm2d>,
    act: bool,
}

#[derive(Debug)]
enum Op {
    Conv(Box<Layer>),
    Transpose(Box<nn::ConvTranspose2d>),
    Add,
    Cat,
    Up,
    Pool,
    Half(usize),
    Detach,
    Values,
    Attention,
}

#[derive(Debug)]
struct Step {
    inputs: Vec<usize>,
    op: Op,
}

impl Op {
    fn run(&self, xs: &[Tensor], train: bool) -> xiyiml::Result<Tensor> {
        let x = &xs[0];
        match self {
            Op::Conv(m) => {
                let mut out = m.conv.forward(x)?;
                if let Some(bn) = &m.bn {
                    out = bn.forward(&out)?
                }
                if m.act {
                    out = out.silu()?
                }
                Ok(out)
            }
            Op::Transpose(layer) => {
                // Stride equals the 2x2 kernel, so each output pixel has a
                // single spatial contributor. Lower it to a dense projection.
                let s = x.shape();
                let (b, c, h, w) = (s[0], s[1], s[2], s[3]);
                let y = x
                    .permute(&[0, 2, 3, 1])?
                    .reshape(&[b * h * w, c])?
                    .matmul(&layer.weight.reshape(&[c, c * 4])?)?;
                y.reshape(&[b, h, w, c, 2, 2])?
                    .permute(&[0, 3, 1, 4, 2, 5])?
                    .reshape(&[b, c, h * 2, w * 2])?
                    .add(&layer.bias.as_ref().unwrap().reshape(&[1, c, 1, 1])?)
            }
            Op::Add => x.add(&xs[1]),
            Op::Cat => Tensor::concat(xs, 1),
            Op::Up => {
                let s = x.shape();
                nn::functional::upsample_nearest(x, &[s[2] * 2, s[3] * 2])
            }
            Op::Pool => nn::MaxPool2d::new([5; 2], [1; 2], [2; 2])?.forward(x),
            Op::Half(start) => x.narrow(1, *start, x.shape()[1] / 2),
            Op::Detach => Ok(if train { x.detach() } else { x.clone() }),
            Op::Values | Op::Attention => {
                let s = x.shape();
                let (b, c, h, w) = (s[0], s[1] / 2, s[2], s[3]);
                let heads = (c / 64).max(1);
                let d = c / heads;
                let n = h * w;
                let qkv = x.reshape(&[b * heads, 2 * d, n])?;
                if matches!(self, Op::Values) {
                    return qkv.narrow(1, d, d)?.reshape(&[b, c, h, w]);
                }
                let q = qkv
                    .narrow(1, 0, d / 2)?
                    .scale(1. / ((d / 2) as f64).sqrt())?;
                let k = qkv.narrow(1, d / 2, d / 2)?;
                let attn = q.transpose(1, 2)?.bmm(&k)?.softmax(2)?;
                let v = xs[1].reshape(&[b * heads, d, n])?;
                v.bmm(&attn.transpose(1, 2)?)?.reshape(&[b, c, h, w])
            }
        }
    }
}

/// Both branches contain [B, 4+nc+extras, H/stride, W/stride] in P3, P4, P5 order.
#[derive(Debug)]
pub struct TrainingOutput {
    pub task: Task,
    pub nc: usize,
    pub keypoint_shape: [usize; 2],
    pub proto: Option<Tensor>,
    pub semantic: Option<Tensor>,
    pub one2many: [Tensor; 3],
    pub one2one: [Tensor; 3],
}

#[derive(Debug)]
pub struct Predictions {
    pub maps: [Tensor; 3],
    pub proto: Option<Tensor>,
}

#[derive(Debug)]
pub struct Yolo26 {
    scale: Scale,
    nc: usize,
    training: bool,
    steps: Vec<Step>,
    info: Vec<LayerInfo>,
    task: Task,
    keypoint_shape: [usize; 2],
    flow: Option<Flow>,
    infer_outputs: Vec<usize>,
    train_outputs: Vec<usize>,
    infer_end: usize,
}

impl Yolo26 {
    pub fn task(&self) -> Task {
        self.task
    }
    pub fn keypoint_shape(&self) -> [usize; 2] {
        self.keypoint_shape
    }
    pub fn flow(&self) -> Option<&Flow> {
        self.flow.as_ref()
    }
    pub fn scale(&self) -> Scale {
        self.scale
    }
    pub fn nc(&self) -> usize {
        self.nc
    }
    pub fn layers(&self) -> &[LayerInfo] {
        &self.info
    }
    pub fn is_deployed(&self) -> bool {
        self.train_outputs.is_empty()
    }
    pub fn num_parameters(&self) -> usize {
        self.parameters().iter().map(Tensor::numel).sum()
    }

    /// Fold BN into Conv and drop the auxiliary head. Consumes the trainable model.
    pub fn into_deploy(mut self) -> Result<Self> {
        self.eval();
        self.train_outputs.clear();
        self.flow = None;
        self.steps.truncate(self.infer_end);
        for s in &mut self.steps {
            if let Op::Transpose(t) = &s.op {
                for p in t.parameters() {
                    p.set_requires_grad(false)?;
                }
            }
            if let Op::Conv(m) = &mut s.op {
                if let Some(bn) = m.bn.take() {
                    m.conv = nn::fuse_conv_bn_eval(&m.conv, &bn)?;
                }
                for t in m.conv.parameters() {
                    t.set_requires_grad(false)?;
                }
            }
        }
        Ok(self)
    }
    fn set_mode(&mut self, train: bool) {
        self.training = train && !self.is_deployed();
        for step in &mut self.steps {
            if let Op::Conv(m) = &mut step.op
                && let Some(bn) = m.bn.as_mut()
            {
                if self.training { bn.train() } else { bn.eval() }
            }
        }
    }
    fn named(&self, buffers: bool) -> Vec<(String, Tensor)> {
        let mut items = vec![];
        for s in &self.steps {
            if !buffers && let Op::Transpose(t) = &s.op {
                for (k, tensor) in t.named_parameters() {
                    items.push((format!("model.23.proto.upsample.{k}"), tensor));
                }
            }
            if let Op::Conv(m) = &s.op {
                if !buffers {
                    let suffix = if m.bn.is_some() { ".conv" } else { "" };
                    for (k, t) in m.conv.named_parameters() {
                        items.push((format!("{}{suffix}.{k}", m.path), t));
                    }
                }
                if let Some(bn) = &m.bn {
                    let list = if buffers {
                        bn.named_buffers()
                    } else {
                        bn.named_parameters()
                    };
                    for (k, t) in list {
                        items.push((format!("{}.bn.{k}", m.path), t));
                    }
                }
            }
        }
        if let Some(flow) = &self.flow {
            items.extend(if buffers {
                flow.named_buffers()
            } else {
                flow.named_parameters()
            });
        }
        items
    }
    fn run(&self, input: &Tensor, dual: bool) -> xiyiml::Result<Vec<Tensor>> {
        let dims = input.shape();
        if !matches!(dims.as_slice(),[b,3,h,w] if *b>0 && *h>=32 && *w>=32 && h%32==0 && w%32==0)
            || input.dtype() != DType::F32
        {
            return Err(xiyiml::Error::InvalidShape(
                "expected F32 NCHW RGB, positive spatial multiples of 32".into(),
            ));
        }
        let stop = if dual {
            self.steps.len()
        } else {
            self.infer_end
        };
        let steps = &self.steps[..stop];
        let output_ids = if dual {
            &self.train_outputs
        } else {
            &self.infer_outputs
        };
        if gpu::enabled() {
            return gpu::run(input, steps, output_ids, self.training);
        }
        // Release each intermediate after its last reader; autograd keeps its own references.
        let mut remaining = vec![0usize; stop + 1];
        for &id in output_ids {
            remaining[id] += 1;
        }
        for s in steps {
            for &id in &s.inputs {
                remaining[id] += 1;
            }
        }
        let mut cache = vec![None; stop + 1];
        cache[0] = Some(input.clone());
        let mut args = Vec::with_capacity(4);
        for (i, s) in steps.iter().enumerate() {
            args.clear();
            for &id in &s.inputs {
                remaining[id] -= 1;
                let t = if remaining[id] == 0 {
                    cache[id].take()
                } else {
                    cache[id].clone()
                };
                args.push(t.expect("topologically ordered inputs"));
            }
            cache[i + 1] = Some(s.op.run(&args, self.training)?);
        }
        Ok(output_ids
            .iter()
            .map(|&id| cache[id].as_ref().unwrap().clone())
            .collect())
    }
    pub fn forward_train(&self, x: &Tensor) -> Result<TrainingOutput> {
        ensure!(
            self.training && self.task != Task::Semantic,
            "expected unfused dual-head training mode"
        );
        Ok(self.training_outputs(self.forward_multi(&[x])?))
    }

    fn training_outputs(&self, maps: Vec<Tensor>) -> TrainingOutput {
        debug_assert_eq!(maps.len(), self.train_outputs.len());
        let mut outputs = maps.into_iter();
        let one2one = std::array::from_fn(|_| outputs.next().unwrap());
        let one2many = std::array::from_fn(|_| outputs.next().unwrap());
        TrainingOutput {
            one2one,
            one2many,
            task: self.task,
            nc: self.nc,
            keypoint_shape: self.keypoint_shape,
            proto: outputs.next(),
            semantic: outputs.next(),
        }
    }
    pub fn infer_task(&self, x: &Tensor) -> Result<Predictions> {
        ensure!(
            !self.training && self.task != Task::Semantic,
            "expected eval mode for a detection-based model"
        );
        let mut outputs = no_grad(|| self.forward_multi(&[x]))?.into_iter();
        Ok(Predictions {
            maps: std::array::from_fn(|_| outputs.next().unwrap()),
            proto: outputs.next(),
        })
    }
    pub fn infer(&self, x: &Tensor) -> Result<[Tensor; 3]> {
        Ok(self.infer_task(x)?.maps)
    }
    /// Per-pixel logits at stride 8, with auxiliary stride-16 logits in training.
    pub fn semantic(&self, x: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        ensure!(self.task == Task::Semantic, "expected semantic model");
        let mut out = if self.training {
            self.forward_multi(&[x])?
        } else {
            no_grad(|| self.forward_multi(&[x]))?
        }
        .into_iter();
        Ok((out.next().unwrap(), out.next()))
    }
}

impl Module for Yolo26 {
    /// Raw XiyiML output ports. P3/P4/P5 one-to-one maps precede the
    /// training-only one-to-many maps, then mask prototypes and auxiliary
    /// segmentation logits when present. Semantic models return main and
    /// (only in training) auxiliary logits.
    fn forward_multi(&self, inputs: &[&Tensor]) -> xiyiml::Result<Vec<Tensor>> {
        let [input] = inputs else {
            return Err(xiyiml::Error::InvalidArgument(
                "YOLO26 expects exactly one RGB image batch".into(),
            ));
        };
        self.run(input, self.training)
    }

    /// Packed one-to-one predictions [B, 4 + nc + extras, anchors], before decode.
    fn forward(&self, x: &Tensor) -> xiyiml::Result<Tensor> {
        if self.training {
            return Err(xiyiml::Error::InvalidArgument(
                "use forward_train() for dual-head training".into(),
            ));
        }
        let mut maps = self.forward_multi(&[x])?.into_iter();
        if self.task == Task::Semantic {
            return Ok(maps.next().unwrap());
        }
        let mut levels = Vec::new();
        for t in maps.take(3) {
            let s = t.shape();
            levels.push(t.reshape(&[s[0], s[1], s[2] * s[3]])?);
        }
        Tensor::concat(&levels, 2)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named(false).into_iter().map(|(_, t)| t).collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.named(false)
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.named(true)
    }
    fn train(&mut self) {
        self.set_mode(true)
    }
    fn eval(&mut self) {
        self.set_mode(false)
    }
    fn is_training(&self) -> bool {
        self.training
    }
}
