//! Synchronous Vulkan data parallelism. XiyiML's generic DataParallel rejects
//! running statistics. Each replica here runs local BatchNorm, then shares its
//! updated buffers with the CPU model before the optimizer and EMA run.
use crate::{Task, Yolo26, data::Label, model::gpu, weights};
use anyhow::{Context, Result, ensure};
use std::{
    ops::Range,
    sync::{Arc, mpsc},
    thread::{self, JoinHandle},
};
use xiyiml::{DType, Tensor, nn::Module, safetensors::SafeTensors};

// Tensor and the Vulkan runtime are thread-local. Only plain data crosses
// threads, in Yolo26's deterministic registration order (including pose flow).
struct Snapshot {
    parameters: Vec<Vec<u32>>,
    buffers: Vec<Buffer>,
}

enum Buffer {
    Values(Vec<f64>),
    Counter(i64),
}

fn buffers(model: &Yolo26) -> Result<Vec<Buffer>> {
    model
        .named_buffers()
        .into_iter()
        .map(|(_, t)| {
            Ok(if t.dtype() == DType::I64 {
                Buffer::Counter(t.data_i64()?[0])
            } else {
                Buffer::Values(t.data())
            })
        })
        .collect()
}

fn set_buffers(model: &Yolo26, values: &[Buffer]) -> Result<()> {
    let dst = model.named_buffers();
    ensure!(dst.len() == values.len(), "replica buffer count mismatch");
    for ((_, t), data) in dst.into_iter().zip(values) {
        match data {
            Buffer::Values(v) => t.assign(v)?,
            Buffer::Counter(n) => t.assign_tensor(&Tensor::from_i64(vec![*n], [])?)?,
        }
    }
    Ok(())
}

struct Shard {
    state: Arc<Snapshot>,
    pixels: Vec<u32>,
    count: usize,
    size: usize,
    labels: Vec<Label>,
    ids: Vec<u8>,
    city: bool,
    epoch: usize,
    epochs: usize,
}

impl Shard {
    fn run(self, model: &Yolo26) -> Result<Update> {
        let params = model.named_parameters();
        ensure!(
            params.len() == self.state.parameters.len(),
            "replica parameter count mismatch"
        );
        for ((_, p), data) in params.iter().zip(&self.state.parameters) {
            p.assign_tensor(&Tensor::from_f32_bits(data.clone(), p.shape())?)?;
            p.zero_grad();
        }
        set_buffers(model, &self.state.buffers)?;
        drop(self.state);
        let x = Tensor::from_f32_bits(self.pixels, [self.count, 3, self.size, self.size])?;
        let value = super::host_backward(
            model,
            &x,
            &self.labels,
            &self.ids,
            self.city,
            self.epoch,
            self.epochs,
        )?;
        let mut grads = Vec::with_capacity(params.len());
        for (name, p) in params {
            grads.push(
                p.grad()
                    .with_context(|| format!("missing gradient for {name}"))?,
            );
            p.zero_grad();
        }
        Ok(Update {
            loss: value,
            count: self.count,
            grads,
            buffers: buffers(model)?,
        })
    }
}

struct Update {
    loss: f64,
    count: usize,
    grads: Vec<Vec<f64>>,
    buffers: Vec<Buffer>,
}

impl Update {
    fn merge(&mut self, other: Self) -> Result<()> {
        // Both criteria already scale the local loss by the local batch size.
        self.loss += other.loss;
        self.count += other.count;
        for (dst, src) in self.grads.iter_mut().zip(other.grads) {
            for (a, b) in dst.iter_mut().zip(src) {
                *a += b;
            }
        }
        // Running mean/variance are averaged by shard size. Each BN counter
        // advances once per global batch, even if some devices were idle.
        let weight = other.count as f64 / self.count as f64;
        for (dst, src) in self.buffers.iter_mut().zip(other.buffers) {
            match (dst, src) {
                (Buffer::Values(a), Buffer::Values(b)) => {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += (y - *x) * weight;
                    }
                }
                (Buffer::Counter(a), Buffer::Counter(b)) if *a == b => {}
                _ => anyhow::bail!("replica BatchNorm counters diverged"),
            }
        }
        Ok(())
    }

    fn apply(mut self, model: &Yolo26) -> Result<f64> {
        ensure!(self.loss.is_finite(), "non-finite combined loss");
        let params = model.parameters();
        // Include earlier batches in the current gradient accumulation window.
        for (p, grad) in params.iter().zip(&mut self.grads) {
            if let Some(previous) = p.grad() {
                for (a, b) in grad.iter_mut().zip(previous) {
                    *a += b;
                }
            }
            ensure!(
                grad.iter().all(|x| x.is_finite()),
                "non-finite combined gradient"
            );
        }
        set_buffers(model, &self.buffers)?;
        for (p, grad) in params.into_iter().zip(self.grads) {
            if p.requires_grad() {
                p.set_grad(grad)?;
            }
        }
        Ok(self.loss)
    }
}

type Job = (Shard, mpsc::Sender<Result<Update>>);

struct Worker {
    name: String,
    jobs: mpsc::Sender<Job>,
    thread: JoinHandle<()>,
}

pub(super) struct Parallel {
    workers: Vec<Worker>,
}

impl Drop for Parallel {
    fn drop(&mut self) {
        for worker in self.workers.drain(..) {
            drop(worker.jobs);
            let _ = worker.thread.join();
        }
    }
}

fn partition(batch: usize, workers: usize, rank: usize) -> Range<usize> {
    let (each, extra) = (batch / workers, batch % workers);
    let start = rank * each + rank.min(extra);
    start..start + each + usize::from(rank < extra)
}

// Resolve aliases before opening any devices. Duplicate names are legal for
// two identical cards, so deduplicate indices, not vendor/model strings.
fn resolve(adapters: &[String], devices: &[String]) -> Result<Vec<usize>> {
    ensure!(adapters.len() >= 2, "select at least two GPUs");
    let mut indices = Vec::with_capacity(adapters.len());
    for selector in adapters {
        let name = selector.trim().to_lowercase();
        ensure!(!name.is_empty(), "empty GPU selector");
        let index = if let Some(digits) = name.strip_prefix('#') {
            digits
                .parse::<usize>()
                .ok()
                .filter(|&i| i < devices.len() && digits.bytes().all(|c| c.is_ascii_digit()))
                .with_context(|| format!("invalid GPU index {name:?}"))?
        } else {
            let mut matches = devices
                .iter()
                .enumerate()
                .filter(|(_, d)| d.to_lowercase().contains(&name));
            let (i, _) = matches
                .next()
                .with_context(|| format!("no GPU matching {name:?}"))?;
            ensure!(
                matches.next().is_none(),
                "ambiguous GPU {name:?}, use an index like #0"
            );
            i
        };
        ensure!(
            !indices.contains(&index),
            "duplicate GPU #{index} ({})",
            devices[index]
        );
        indices.push(index);
    }
    Ok(indices)
}

impl Parallel {
    pub(super) fn new(model: &Yolo26, adapters: &[String], amp: bool) -> Result<Self> {
        ensure!(
            !model.is_deployed(),
            "cannot replicate a deployed model for training"
        );
        let state = SafeTensors::new(model.named_parameters(), Default::default())?;
        let width = Some(weights::classifier_width(&state)?);
        let (scale, nc, task, kpt) = (
            model.scale(),
            model.nc(),
            model.task(),
            model.keypoint_shape(),
        );
        let mut pool = Self { workers: vec![] };
        let devices = gpu::devices()?;
        for index in resolve(adapters, &devices)? {
            let name = devices[index].clone();
            pool.spawn(format!("#{index} {name}"), move || {
                let session = gpu::enable_with_precision(Some(&format!("#{index}")), amp)?;
                ensure!(
                    session.name() == name,
                    "Vulkan device list changed during startup"
                );
                let replica = Yolo26::build(scale, nc, 0, width, task, kpt)?;
                Ok((session, replica))
            })
            .with_context(|| format!("starting GPU #{index} ({})", devices[index]))?;
        }
        Ok(pool)
    }

    fn spawn<G>(
        &mut self,
        name: String,
        init: impl FnOnce() -> Result<(G, Yolo26)> + Send + 'static,
    ) -> Result<()> {
        let (jobs, rx) = mpsc::channel::<Job>();
        let (ready, startup) = mpsc::channel();
        let thread = thread::Builder::new()
            .name(format!("yolo26-{}", self.workers.len()))
            .spawn(move || {
                let (_session, mut replica) = match init() {
                    Ok(pair) => pair,
                    Err(err) => {
                        let _ = ready.send(Err(err));
                        return;
                    }
                };
                replica.train();
                if ready.send(Ok(())).is_ok() {
                    for (shard, reply) in rx {
                        let _ = reply.send(shard.run(&replica));
                    }
                }
            })?;
        self.workers.push(Worker { name, jobs, thread });
        startup.recv().context("GPU worker exited at startup")?
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn backward(
        &mut self,
        model: &Yolo26,
        input: &Tensor,
        labels: &[Label],
        ids: &[u8],
        city: bool,
        epoch: usize,
        epochs: usize,
    ) -> Result<f64> {
        let shape = input.shape();
        let &[batch, 3, size, width] = shape.as_slice() else {
            anyhow::bail!("expected a batch of RGB images");
        };
        ensure!(
            batch > 0 && size == width && size > 0,
            "expected nonempty square images"
        );
        let area = size * size;
        if model.task() == Task::Semantic {
            ensure!(
                labels.is_empty() && ids.len() == area * batch,
                "invalid semantic batch"
            );
        } else {
            ensure!(
                ids.is_empty() && labels.iter().all(|l| l.target.batch < batch),
                "invalid label batch"
            );
        }
        let state = Arc::new(Snapshot {
            parameters: model
                .parameters()
                .iter()
                .map(Tensor::data_f32_bits)
                .collect::<xiyiml::Result<_>>()?,
            buffers: buffers(model)?,
        });
        let active = self.workers.len().min(batch);
        let mut pending = Vec::with_capacity(active);
        for (rank, worker) in self.workers.iter().take(active).enumerate() {
            let range = partition(batch, active, rank);
            let mut local = Vec::new();
            for label in labels.iter().filter(|l| range.contains(&l.target.batch)) {
                let mut item = label.clone();
                item.target.batch -= range.start;
                local.push(item);
            }
            let shard = Shard {
                state: state.clone(),
                pixels: input.narrow(0, range.start, range.len())?.data_f32_bits()?,
                count: range.len(),
                size,
                labels: local,
                ids: if ids.is_empty() {
                    vec![]
                } else {
                    ids[range.start * area..range.end * area].to_vec()
                },
                city,
                epoch,
                epochs,
            };
            let (reply, rx) = mpsc::channel();
            ensure!(
                worker.jobs.send((shard, reply)).is_ok(),
                "GPU worker {} stopped",
                worker.name
            );
            pending.push((worker.name.as_str(), rx));
        }
        drop(state);
        // Reduce in fixed device order. A failed shard never mutates the master.
        let mut combined: Option<Update> = None;
        for (name, rx) in pending {
            let part = rx
                .recv()
                .with_context(|| format!("GPU worker {name} stopped"))?
                .with_context(|| format!("training on {name}"))?;
            if let Some(total) = &mut combined {
                total.merge(part)?;
            } else {
                combined = Some(part);
            }
        }
        combined.context("no GPU workers")?.apply(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Scale, loss::Target};

    fn images(batch: usize) -> Result<Tensor> {
        let pixels: Vec<_> = (0..3 * 64 * 64).map(|i| (i % 251) as f32 / 251.).collect();
        Ok(Tensor::from_f32_values(
            pixels.repeat(batch),
            vec![batch, 3, 64, 64],
        )?)
    }

    fn cpu_pair(task: Task) -> Result<(Yolo26, Parallel)> {
        let model = Yolo26::for_task(Scale::N, task, 2, [1, 3], 11)?;
        let mut pool = Parallel { workers: vec![] };
        for i in 0..2 {
            pool.spawn(format!("cpu{i}"), move || {
                Ok(((), Yolo26::for_task(Scale::N, task, 2, [1, 3], i)?))
            })?;
        }
        Ok((model, pool))
    }

    #[test]
    fn gpu_selectors_resolve_to_distinct_physical_indices() -> Result<()> {
        let devices = ["A GPU", "B GPU", "B GPU"].map(String::from);
        let select = |a: &str, b: &str| resolve(&[a.into(), b.into()], &devices);
        assert_eq!(select(" a ", "#02")?, [0, 2]);
        assert_eq!(select("#1", "#2")?, [1, 2]);
        for invalid in ["a", "B", "#00", "#+1", "#3", "missing", " "] {
            assert!(select("#0", invalid).is_err());
        }
        Ok(())
    }

    #[test]
    fn unequal_shards_sum_losses_and_weight_running_stats() -> Result<()> {
        assert_eq!(partition(5, 3, 0), 0..2);
        assert_eq!(partition(5, 3, 1), 2..4);
        assert_eq!(partition(5, 3, 2), 4..5);
        let part = |count, v| Update {
            loss: v,
            count,
            grads: vec![vec![v]],
            buffers: vec![Buffer::Values(vec![v]), Buffer::Counter(7)],
        };
        let mut total = part(2, 1.);
        total.merge(part(1, 4.))?;
        assert_eq!(total.loss, 5.);
        assert_eq!(total.grads, [vec![5.]]);
        assert!(matches!(&total.buffers[0], Buffer::Values(v) if v == &[2.]));
        assert!(matches!(total.buffers[1], Buffer::Counter(7)));
        Ok(())
    }

    #[test]
    fn pose_flow_accumulates_across_short_final_batch() -> Result<()> {
        let (model, mut pool) = cpu_pair(Task::Pose)?;
        let labels: Vec<_> = (0..2)
            .map(|batch| {
                let mut obj = Label::from(Target {
                    batch,
                    class: 1,
                    xyxy: [5., 6., 57., 56.],
                });
                obj.keypoints.push([30., 31., 2.]);
                obj
            })
            .collect();
        let full = pool.backward(&model, &images(2)?, &labels, &[], false, 0, 1)?;
        let flow_grad = || {
            model
                .flow()
                .unwrap()
                .parameters()
                .iter()
                .flat_map(|p| p.grad().unwrap())
                .collect::<Vec<_>>()
        };
        let first = flow_grad();
        assert!(first.iter().any(|x| *x != 0.));
        let last = pool.backward(&model, &images(1)?, &labels[..1], &[], false, 0, 1)?;
        assert!((full - 2. * last).abs() < 1e-5);
        for (a, b) in first.iter().zip(flow_grad()) {
            assert!((a * 1.5 - b).abs() < 1e-6 * (1. + b.abs()));
        }
        for (_, t) in model.named_buffers() {
            if t.dtype() == DType::I64 {
                assert_eq!(t.data_i64()?, [2]);
            }
        }
        Ok(())
    }

    #[test]
    fn failed_semantic_shard_leaves_master_unchanged() -> Result<()> {
        let (model, mut pool) = cpu_pair(Task::Semantic)?;
        let x = images(3)?;
        let mut ids = vec![0; 3 * 64 * 64];
        ids[2 * 64 * 64..].fill(9);
        assert!(pool.backward(&model, &x, &[], &ids, false, 0, 1).is_err());
        assert!(model.parameters().iter().all(|p| p.grad().is_none()));
        for (_, t) in model.named_buffers() {
            if t.dtype() == DType::I64 {
                assert_eq!(t.data_i64()?, [0]);
            }
        }
        ids[2 * 64 * 64..].fill(1);
        assert!(pool.backward(&model, &x, &[], &ids, false, 0, 1)? > 0.);
        Ok(())
    }

    #[test]
    #[cfg(feature = "gpu")]
    #[ignore = "requires two distinct Vulkan adapters"]
    fn two_vulkan_workers_train_all_heads_and_release_sessions() -> Result<()> {
        let mut label = Label::from(Target {
            batch: 1,
            class: 1,
            xyxy: [7., 8., 37., 42.],
        });
        label.polygon = vec![[7., 8.], [37., 8.], [37., 42.], [7., 42.]];
        label.keypoints.push([22., 25., 2.]);
        label.obb = Some([22., 25., 30., 34., 0.15]);
        let mut ids = vec![0; 2 * 64 * 64];
        ids[64 * 64..].fill(1);
        for task in Task::ALL {
            // An 80-class checkpoint may retain its original classifier width.
            let model = Yolo26::build(Scale::N, 2, 5, Some(80), task, [1, 3])?;
            let mut pool = Parallel::new(&model, &["#0".into(), "#1".into()], false)?;
            let value = if task == Task::Semantic {
                pool.backward(&model, &images(2)?, &[], &ids, false, 0, 1)?
            } else {
                pool.backward(
                    &model,
                    &images(2)?,
                    std::slice::from_ref(&label),
                    &[],
                    false,
                    0,
                    1,
                )?
            };
            eprintln!("{task:?} two-GPU loss {value}");
            assert!(value > 0.);
            assert!(model.parameters().iter().all(|p| p.grad().is_some()));
            if task == Task::Detect {
                assert!(pool.backward(&model, &images(1)?, &[], &[], false, 0, 1)? > 0.);
            }
            drop(pool);
            assert!(!gpu::enabled());
        }
        Ok(())
    }
}
