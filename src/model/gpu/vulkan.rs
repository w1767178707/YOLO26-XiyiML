//! All neural-network stages use XiyiML Vulkan tensors. Inference records
//! one fixed-shape program; training exposes one differentiable CPU boundary
//! for the entire multi-output graph, with explicit XiyiML device VJPs.
use super::super::{Op, Step};
pub(crate) mod resident;
use super::{Session, precision::attention_product};
use std::{cell::RefCell, rc::Rc};
use xiyiml::{
    DType, Error, Result, Tensor,
    nn::{InterpolationMode, Module, PaddingMode},
};
use xiyiml_gpu::{
    Activation, BatchNorm2dOp, BoundCompute, Gpu, GpuConv2d, GpuTensor as DeviceTensor,
    TransferStats,
};

struct Runtime {
    gpu: Gpu,
    amp: bool,
    inference: Option<Inference>,
    token: Rc<()>,
}
struct Inference {
    shape: Vec<usize>,
    outputs: Vec<usize>,
    // Keep the tensors alive while their identities are used as cache keys.
    versions: Vec<(Tensor, u64)>,
    plan: BoundCompute,
}
thread_local! {
    static ACTIVE: RefCell<Option<Runtime>> = const { RefCell::new(None) };
}

/// Return the available hardware Vulkan adapters, discrete GPUs first.
pub fn devices() -> Result<Vec<String>> {
    Gpu::available_devices()
}

/// Initialize a hardware adapter. An optional case-insensitive name substring
/// can pin a specific GPU. A failed selection returns an error.
pub fn enable(adapter: Option<&str>) -> Result<Session> {
    enable_with_precision(adapter, false)
}

/// Optionally use native F16 products in forward attention. Accumulation,
/// softmax, weights and the entire backward graph stay in F32.
/// Use a case-insensitive name substring or a zero-based index such as
/// `#0` from [devices] to select between identically named adapters.
pub fn enable_with_precision(adapter: Option<&str>, amp: bool) -> Result<Session> {
    let selector = adapter.unwrap_or("").trim();
    let gpu = if let Some(digits) = selector.strip_prefix('#') {
        let index = digits
            .parse::<usize>()
            .ok()
            .filter(|_| digits.bytes().all(|c| c.is_ascii_digit()))
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "invalid GPU index {selector:?}, expected #0, #1, ..."
                ))
            })?;
        Gpu::at_index(index)?
    } else {
        Gpu::matching(selector)?
    };
    let name = gpu.name().to_owned();
    if amp && !gpu.supports_f16() {
        return Err(Error::InvalidArgument(format!(
            "GPU {name} does not support SHADER_F16 required for --amp"
        )));
    }
    let token = Rc::new(());
    ACTIVE.set(Some(Runtime {
        gpu,
        amp,
        inference: None,
        token: token.clone(),
    }));
    Ok(Session {
        name,
        _token: token,
    })
}

pub(super) fn close(token: &Rc<()>) {
    // On Windows the Vulkan driver must be released before TLS destruction.
    let _ = ACTIVE.try_with(|ctx| {
        let mut current = ctx.borrow_mut();
        if current
            .as_ref()
            .is_some_and(|r| Rc::ptr_eq(&r.token, token))
        {
            current.take();
        }
    });
}

/// Release the thread's inference cache and switch new forwards back to CPU.
pub fn disable() {
    ACTIVE.set(None)
}
pub fn enabled() -> bool {
    ACTIVE.with_borrow(Option::is_some)
}
pub(crate) fn active_device() -> Result<Gpu> {
    ACTIVE.with_borrow(|ctx| {
        ctx.as_ref()
            .map(|runtime| runtime.gpu.clone())
            .ok_or_else(|| Error::InvalidArgument("Vulkan has not been enabled".into()))
    })
}
pub(crate) fn mixed_precision() -> bool {
    ACTIVE.with_borrow(|ctx| ctx.as_ref().is_some_and(|runtime| runtime.amp))
}
pub fn transfer_stats() -> Option<TransferStats> {
    ACTIVE.with_borrow(|ctx| ctx.as_ref().map(|c| c.gpu.transfer_stats()))
}

pub(super) fn run(
    input: &Tensor,
    steps: &[Step],
    outputs: &[usize],
    train: bool,
) -> Result<Vec<Tensor>> {
    ACTIVE.with_borrow_mut(|ctx| {
        let runtime = ctx
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("Vulkan has not been enabled".into()))?;
        if train || xiyiml::is_grad_enabled() {
            runtime.inference = None;
            train_graph(&runtime.gpu, input, steps, outputs, train, runtime.amp)
        } else {
            runtime.infer(input, steps, outputs)
        }
    })
}

impl Runtime {
    fn infer(&mut self, input: &Tensor, steps: &[Step], outputs: &[usize]) -> Result<Vec<Tensor>> {
        let mut tensors = Vec::new();
        for step in steps {
            match &step.op {
                Op::Conv(layer) => {
                    tensors.extend(layer.conv.parameters());
                    if let Some(bn) = &layer.bn {
                        tensors.extend(bn.parameters());
                        tensors.extend(bn.named_buffers().into_iter().map(|(_, t)| t));
                    }
                }
                Op::Transpose(layer) => tensors.extend(layer.parameters()),
                _ => (),
            }
        }
        let plan = if let Some(cache) = self.inference.as_mut()
            && cache.shape == input.shape()
            && cache.outputs == outputs
            && cache.versions.len() == tensors.len()
            && cache
                .versions
                .iter()
                .zip(&tensors)
                .all(|((p, v), t)| p.id() == t.id() && *v == t.version())
        {
            cache.plan.write_input(0, input)?;
            &mut cache.plan
        } else {
            self.inference = None;
            let gpu = &self.gpu;
            let plan = gpu.bind_compute_host(&[input], |slots| {
                let graph = forward(gpu, &slots[0], steps, false, self.amp)?;
                Ok(graph.outputs(outputs))
            })?;
            let versions = tensors
                .into_iter()
                .map(|t| {
                    let v = t.version();
                    (t, v)
                })
                .collect();
            &mut self
                .inference
                .insert(Inference {
                    shape: input.shape(),
                    outputs: outputs.to_vec(),
                    versions,
                    plan,
                })
                .plan
        };
        plan.replay()?;
        plan.download()
    }
}

// Saved activations and the exact device layers that produced them. GPU
// parameters are immutable snapshots; XiyiML checks all parent versions.
struct Graph {
    values: Vec<DeviceTensor>,
    records: Vec<Record>,
    params: Vec<Tensor>,
}
struct Record {
    inputs: Vec<usize>,
    op: Backward,
}
enum Backward {
    Conv(Box<Conv>),
    Add,
    Cat,
    Up,
    Pool,
    Half(usize),
    Detach(bool),
    Values,
    Attention(DeviceTensor),
}
struct Conv {
    kernel: GpuConv2d,
    // Index of this layer's first parameter in the custom operation.
    first: usize,
    norm: Option<(BatchNorm2dOp, DeviceTensor)>,
    pre_activation: Option<DeviceTensor>,
}

// A clone shares the original device buffers. Ordinary autograd creates
// fresh snapshots, while resident training reuses them across batches.
#[derive(Clone)]
struct Prepared {
    kernel: GpuConv2d,
    norm: Option<BatchNorm2dOp>,
}

impl Prepared {
    fn new(gpu: &Gpu, step: &Step) -> Result<Self> {
        match &step.op {
            Op::Conv(layer) => Ok(Self {
                kernel: GpuConv2d::from_cpu(gpu, &layer.conv)?,
                norm: layer
                    .bn
                    .as_ref()
                    .map(|bn| BatchNorm2dOp::from_cpu(gpu, bn))
                    .transpose()?,
            }),
            Op::Transpose(layer) => Ok(Self {
                kernel: GpuConv2d::from_nd(gpu, layer)?,
                norm: None,
            }),
            _ => Err(Error::InvalidArgument("expected convolution".into())),
        }
    }
}

fn qkv_layout(x: &DeviceTensor) -> Result<DeviceTensor> {
    let s = x.shape();
    let channels = s[1] / 2;
    let heads = (channels / 64).max(1);
    x.reshape(&[s[0] * heads, 2 * channels / heads, s[2] * s[3]])
}

fn forward(
    gpu: &Gpu,
    input: &DeviceTensor,
    steps: &[Step],
    train: bool,
    amp: bool,
) -> Result<Graph> {
    forward_cached(gpu, input, steps, train, amp, None)
}

fn forward_cached(
    gpu: &Gpu,
    input: &DeviceTensor,
    steps: &[Step],
    train: bool,
    amp: bool,
    prepared: Option<&[Prepared]>,
) -> Result<Graph> {
    let mut values = Vec::with_capacity(steps.len() + 1);
    values.push(input.clone());
    let mut records = Vec::with_capacity(steps.len());
    let mut params = vec![];
    let mut prepared = prepared.map(<[Prepared]>::iter);
    for step in steps {
        let x = &values[step.inputs[0]];
        let s = x.shape();
        let mut convolution = || match &mut prepared {
            Some(layers) => layers
                .next()
                .cloned()
                .ok_or_else(|| Error::InvalidArgument("incomplete convolution cache".into())),
            None => Prepared::new(gpu, step),
        };
        let (y, op) = match &step.op {
            Op::Conv(layer) => {
                let Prepared {
                    kernel,
                    norm: device_norm,
                } = convolution()?;
                let first = params.len();
                params.extend(layer.conv.parameters());
                let mut y = kernel.forward(x)?;
                let mut norm = None;
                if let Some(bn) = &layer.bn {
                    let device = device_norm.expect("prepared affine layer");
                    params.extend([bn.weight.clone(), bn.bias.clone()]);
                    let normalized = device.forward(&y)?;
                    norm = Some((device, y));
                    y = normalized;
                }
                let pre_activation = if layer.act {
                    let activated = y.silu()?;
                    Some(std::mem::replace(&mut y, activated))
                } else {
                    None
                };
                (
                    y,
                    Backward::Conv(Box::new(Conv {
                        kernel,
                        first,
                        norm,
                        pre_activation,
                    })),
                )
            }
            Op::Transpose(layer) => {
                let kernel = convolution()?.kernel;
                let first = params.len();
                params.extend(layer.parameters());
                (
                    kernel.forward(x)?,
                    Backward::Conv(Box::new(Conv {
                        kernel,
                        first,
                        norm: None,
                        pre_activation: None,
                    })),
                )
            }
            Op::Add => (x.add(&values[step.inputs[1]])?, Backward::Add),
            Op::Cat => {
                let mut y = x.clone();
                for &id in &step.inputs[1..] {
                    y = y.concat(&values[id], 1)?;
                }
                (y, Backward::Cat)
            }
            Op::Up => (
                x.interpolate(&[2 * s[2], 2 * s[3]], InterpolationMode::Nearest, false)?,
                Backward::Up,
            ),
            Op::Pool => (gpu.max_pool2d(x, [5; 2], [1; 2], [2; 2])?, Backward::Pool),
            Op::Half(start) => (x.narrow(1, *start, s[1] / 2)?, Backward::Half(*start)),
            Op::Detach => (x.clone(), Backward::Detach(train)),
            Op::Values => {
                let qkv = qkv_layout(x)?;
                let d = qkv.shape()[1] / 2;
                (
                    qkv.narrow(1, d, d)?
                        .reshape(&[s[0], s[1] / 2, s[2], s[3]])?,
                    Backward::Values,
                )
            }
            Op::Attention => {
                let qkv = qkv_layout(x)?;
                let [b, twice, n] = *qkv.shape().first_chunk::<3>().unwrap();
                let d = twice / 2;
                let q = qkv
                    .narrow(1, 0, d / 2)?
                    .scale(1. / ((d / 2) as f32).sqrt())?;
                let k = qkv.narrow(1, d / 2, d / 2)?;
                let a = attention_product(&q.transpose(1, 2)?, &k, amp)?.softmax(2)?;
                let v = &values[step.inputs[1]];
                (
                    attention_product(&v.reshape(&[b, d, n])?, &a.transpose(1, 2)?, amp)?
                        .reshape(v.shape())?,
                    Backward::Attention(a),
                )
            }
        };
        values.push(y);
        records.push(Record {
            inputs: step.inputs.clone(),
            op,
        });
    }
    Ok(Graph {
        values,
        records,
        params,
    })
}

impl Graph {
    fn outputs(&self, ids: &[usize]) -> Vec<DeviceTensor> {
        ids.iter().map(|&id| self.values[id].clone()).collect()
    }
    fn sync_stats(&self, gpu: &Gpu) -> Result<()> {
        let norms = self
            .records
            .iter()
            .filter_map(|r| {
                if let Backward::Conv(layer) = &r.op {
                    layer.norm.as_ref().map(|(bn, _)| bn)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        BatchNorm2dOp::sync(gpu, &norms)
    }

    // Accumulate all downstream paths before applying the VJP for a node.
    fn backward(
        &self,
        gpu: &Gpu,
        outputs: &[usize],
        seeds: &[DeviceTensor],
        input_grad: bool,
    ) -> Result<Vec<Option<DeviceTensor>>> {
        let mut deltas = vec![None; self.values.len()];
        let mut parameters = vec![None; self.params.len()];
        for (&id, seed) in outputs.iter().zip(seeds) {
            add_to(&mut deltas[id], seed.clone())?;
        }
        for (i, record) in self.records.iter().enumerate().rev() {
            let Some(dy) = deltas[i + 1].take() else {
                continue;
            };
            let ids = &record.inputs;
            let id = ids[0];
            let x = &self.values[id];
            let dx = match &record.op {
                Backward::Conv(layer) => {
                    let mut dz = if let Some(pre) = &layer.pre_activation {
                        pre.activation_vjp(Activation::Silu, &dy)?
                    } else {
                        dy
                    };
                    let pos = layer.first;
                    if let Some((bn, raw)) = &layer.norm {
                        let (dx, [dw, db]) = bn.backward(raw, &dz)?;
                        let j = pos + 1 + usize::from(layer.kernel.bias.is_some());
                        parameters[j] = Some(dw);
                        parameters[j + 1] = Some(db);
                        dz = dx;
                    }
                    let (dx, dw, db) = layer.kernel.backward_selected(
                        x,
                        &dz,
                        id != 0 || input_grad,
                        true,
                        true,
                    )?;
                    parameters[pos] = dw;
                    if db.is_some() {
                        parameters[pos + 1] = db;
                    }
                    let Some(dx) = dx else {
                        continue;
                    };
                    dx
                }
                Backward::Add => {
                    add_to(&mut deltas[ids[1]], dy.clone())?;
                    dy
                }
                Backward::Cat => {
                    let mut pos = 0;
                    for &id in ids {
                        let width = self.values[id].shape()[1];
                        add_to(&mut deltas[id], dy.narrow(1, pos, width)?)?;
                        pos += width;
                    }
                    continue;
                }
                Backward::Up => {
                    x.interpolate_vjp(&dy.shape()[2..], InterpolationMode::Nearest, false, &dy)?
                }
                Backward::Pool => gpu.max_pool2d_backward(x, [5; 2], [1; 2], [2; 2], &dy)?,
                Backward::Half(start) => {
                    let left = *start as isize;
                    let right = dy.shape()[1] as isize - left;
                    dy.pad(&[0, 0, 0, 0, left, right], PaddingMode::Constant(0.))?
                }
                Backward::Detach(true) => continue,
                Backward::Detach(false) => dy,
                Backward::Values => {
                    let qkv = qkv_layout(x)?;
                    let [batch, twice, n] = *qkv.shape().first_chunk::<3>().unwrap();
                    let d = twice / 2;
                    dy.reshape(&[batch, d, n])?
                        .pad(&[0, 0, d as isize, 0], PaddingMode::Constant(0.))?
                        .reshape(x.shape())?
                }
                Backward::Attention(a) => {
                    let qkv = qkv_layout(x)?;
                    let [b, twice, n] = *qkv.shape().first_chunk::<3>().unwrap();
                    let d = twice / 2;
                    let alpha = 1. / ((d / 2) as f32).sqrt();
                    let q = qkv.narrow(1, 0, d / 2)?.scale(alpha)?;
                    let k = qkv.narrow(1, d / 2, d / 2)?;
                    let v = &self.values[ids[1]];
                    let dy = dy.reshape(&[b, d, n])?;
                    add_to(&mut deltas[ids[1]], dy.bmm(a)?.reshape(v.shape())?)?;
                    let da = dy.transpose(1, 2)?.bmm(&v.reshape(&[b, d, n])?)?;
                    let logits = a.softmax_vjp(2, &da)?;
                    let dq = k.bmm(&logits.transpose(1, 2)?)?.scale(alpha)?;
                    let dk = q.bmm(&logits)?;
                    dq.concat(&dk, 1)?
                        .pad(&[0, 0, 0, d as isize], PaddingMode::Constant(0.))?
                        .reshape(x.shape())?
                }
            };
            add_to(&mut deltas[id], dx)?;
        }
        if input_grad {
            parameters.push(deltas[0].take());
        }
        Ok(parameters)
    }
}

fn add_to(place: &mut Option<DeviceTensor>, contribution: DeviceTensor) -> Result<()> {
    *place = Some(match place.take() {
        Some(prev) => prev.add(&contribution)?,
        None => contribution,
    });
    Ok(())
}

fn train_graph(
    gpu: &Gpu,
    input: &Tensor,
    steps: &[Step],
    outputs: &[usize],
    train: bool,
    amp: bool,
) -> Result<Vec<Tensor>> {
    let input_gpu = gpu.upload(input)?;
    let graph = gpu.segment_ops(|| forward(gpu, &input_gpu, steps, train, amp))?;
    if train {
        graph.sync_stats(gpu)?;
    }
    let outputs = outputs.to_vec();
    let maps = graph.outputs(&outputs);
    let cpu = gpu.download(&maps.iter().collect::<Vec<_>>())?;
    let input_grad = input.requires_grad();
    if !xiyiml::is_grad_enabled() || !(input_grad || graph.params.iter().any(Tensor::requires_grad))
    {
        return Ok(cpu);
    }
    let gpu = gpu.clone();
    let shapes = cpu.iter().map(Tensor::shape).collect::<Vec<_>>();
    let total = cpu.iter().map(Tensor::numel).sum();
    let mut data = Vec::with_capacity(total);
    for t in cpu {
        data.extend(t.data());
    }
    let mut parents = graph.params.clone();
    if input_grad {
        parents.push(input.clone());
    }
    let sizes = parents.iter().map(Tensor::numel).collect::<Vec<_>>();
    let flat = Tensor::operation_with_dtype(data, vec![total], DType::F32, parents, move |seed| {
        let mut pos = 0;
        let mut seeds = vec![];
        for map in &maps {
            let end = pos + map.numel();
            let values = seed[pos..end].iter().map(|v| *v as f32).collect();
            let cpu = Tensor::from_f32_values(values, map.shape().to_vec())?;
            seeds.push(gpu.upload(&cpu)?);
            pos = end;
        }
        let grads = gpu.segment_ops(|| graph.backward(&gpu, &outputs, &seeds, input_grad))?;
        let mut downloads = gpu
            .download(&grads.iter().flatten().collect::<Vec<_>>())?
            .into_iter();
        Ok(grads
            .iter()
            .zip(&sizes)
            .map(|(grad, &size)| {
                if grad.is_some() {
                    downloads.next().unwrap().data()
                } else {
                    vec![0.; size]
                }
            })
            .collect())
    })?;
    let mut offset = 0;
    shapes
        .iter()
        .map(|s| {
            let n = s.iter().product::<usize>();
            let y = flat.narrow(0, offset, n)?.reshape(s)?;
            offset += n;
            Ok(y)
        })
        .collect()
}
