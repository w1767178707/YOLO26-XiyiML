//! Training and validation share the same preprocessing, decoder and checkpoint schema.
mod parallel;
use crate::{
    Scale, Task, Yolo26,
    data::Dataset,
    detect,
    loss::task_loss,
    metrics::{Metrics, Scores},
    model::gpu,
    optim::{Kind, Optimizer},
    semantic, weights,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
};
use xiyiml::{nn::Module, no_grad, random::Rng, safetensors::SafeTensors};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub task: Task,
    pub scale: Scale,
    pub data: PathBuf,
    pub epochs: usize,
    pub batch: usize,
    pub nbs: usize,
    pub imgsz: usize,
    pub seed: u64,
    pub optimizer: Option<Kind>,
    pub lr0: Option<f64>,
    pub lrf: f64,
    pub momentum: f64,
    pub weight_decay: f64,
    pub warmup_epochs: f64,
    pub close_mosaic: usize,
    pub augment: bool,
}
impl Config {
    pub fn defaults() -> Result<Self> {
        Ok(serde_yaml::from_str(include_str!("../cfg/default.yaml"))?)
    }
    pub fn resume(state: &SafeTensors) -> Result<Self> {
        Ok(serde_json::from_str(
            state
                .metadata
                .get("config")
                .context("resume requires last.safetensors")?,
        )?)
    }
    fn check(&self) -> Result<()> {
        ensure!(
            self.epochs > 0
                && self.batch > 0
                && self.nbs > 0
                && self.imgsz >= 64
                && self.imgsz.is_multiple_of(32),
            "training needs positive epochs/batch and imgsz >= 64 divisible by 32"
        );
        ensure!(
            self.lr0.is_none_or(|v| v > 0. && v.is_finite())
                && (0.0..=1.0).contains(&self.lrf)
                && self.momentum > 0.
                && self.momentum < 1.
                && self.weight_decay >= 0.
                && self.weight_decay.is_finite()
                && self.warmup_epochs >= 0.
                && self.warmup_epochs.is_finite(),
            "invalid optimization settings"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Report {
    Objects {
        task: Task,
        primary: Scores,
        boxes: Option<Scores>,
    },
    Semantic {
        pixel_accuracy: f64,
        miou: f64,
    },
}
impl Report {
    pub fn fitness(&self) -> f64 {
        match self {
            Self::Objects { primary, boxes, .. } => {
                primary.map50_95 + boxes.map_or(0., |b| b.map50_95)
            }
            Self::Semantic { miou, .. } => *miou,
        }
    }
    fn csv(&self) -> String {
        let scores = |s: &Scores| {
            format!(
                "{:.6},{:.6},{:.6},{:.6}",
                s.precision, s.recall, s.map50, s.map50_95
            )
        };
        match self {
            Self::Objects {
                primary,
                boxes: Some(b),
                ..
            } => format!("{},{}", scores(primary), scores(b)),
            Self::Objects { primary, .. } => scores(primary),
            Self::Semantic {
                pixel_accuracy,
                miou,
            } => format!("{pixel_accuracy:.6},{miou:.6}"),
        }
    }
}
impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let desc = |s: &Scores| {
            format!(
                "P={:.5} R={:.5} mAP50={:.5} mAP50-95={:.5}",
                s.precision, s.recall, s.map50, s.map50_95
            )
        };
        match self {
            Self::Objects {
                task,
                primary,
                boxes,
            } => {
                write!(f, "{} {}", task.name(), desc(primary))?;
                if let Some(b) = boxes {
                    write!(f, " | box {}", desc(b))?;
                }
                Ok(())
            }
            Self::Semantic {
                pixel_accuracy,
                miou,
            } => write!(f, "pixel accuracy={pixel_accuracy:.5} mIoU={miou:.5}"),
        }
    }
}

/// Detection-only compatibility entry point.
pub fn validate(
    model: &Yolo26,
    data: &Dataset,
    imgsz: usize,
    batch: usize,
    conf: f32,
    max_det: usize,
) -> Result<Scores> {
    ensure!(
        model.task() == Task::Detect,
        "use evaluate() for multi-task metrics"
    );
    match evaluate(model, data, imgsz, batch, conf, max_det)? {
        Report::Objects { primary, .. } => Ok(primary),
        _ => unreachable!(),
    }
}

pub fn evaluate(
    model: &Yolo26,
    data: &Dataset,
    imgsz: usize,
    batch: usize,
    conf: f32,
    max_det: usize,
) -> Result<Report> {
    let task = model.task();
    ensure!(
        batch > 0 && data.names.len() == model.nc() && data.task == task,
        "invalid batch, dataset task or class count"
    );
    ensure!(
        task != Task::Pose || data.keypoint_shape == model.keypoint_shape(),
        "keypoint shape mismatch"
    );
    let mut metrics = Metrics::default();
    let mut boxes = matches!(task, Task::Segment | Task::Pose).then(Metrics::default);
    let mut dense = semantic::Metrics::default();
    let indices: Vec<_> = (0..data.images.len()).collect();
    for chunk in indices.chunks(batch) {
        if task == Task::Semantic {
            let (x, labels) = data.semantic_batch(chunk, imgsz, None)?;
            let (main, _) = model.semantic(&x)?;
            dense.update(&semantic::decode(&main, imgsz)?, &labels, model.nc())?;
        } else {
            let (x, targets) = data.task_batch(chunk, imgsz, None, false)?;
            let predictions =
                detect::decode_at(model, &model.infer_task(&x)?, conf, max_det, false)?;
            for (b, items) in predictions.iter().enumerate() {
                metrics.update_task(task, items, &targets, b, imgsz);
                if let Some(bm) = &mut boxes {
                    bm.update_task(Task::Detect, items, &targets, b, imgsz);
                }
            }
        }
    }
    if task == Task::Semantic {
        let (pixel_accuracy, miou) = dense.compute();
        Ok(Report::Semantic {
            pixel_accuracy,
            miou,
        })
    } else {
        Ok(Report::Objects {
            task,
            primary: metrics.compute(),
            boxes: boxes.map(|m| m.compute()),
        })
    }
}

fn variables(model: &Yolo26) -> BTreeMap<String, xiyiml::Tensor> {
    model
        .named_parameters()
        .into_iter()
        .chain(model.named_buffers())
        .collect()
}

/// EMA runs in its own evaluation-mode model. The main checkpoint namespace
/// always holds prediction-ready weights, including in resumable checkpoints.
fn update_ema(ema: &Yolo26, model: &Yolo26, d: f64) -> Result<()> {
    let src = variables(model);
    no_grad(|| -> Result<()> {
        for (key, dest) in variables(ema) {
            let t = &src[&key];
            if dest.dtype().is_floating() {
                dest.assign_tensor(&dest.scale(d)?.add(&t.scale(1. - d)?)?)?;
            } else {
                dest.assign_tensor(t)?;
            }
        }
        Ok(())
    })
}

#[derive(Debug, Serialize, Deserialize, Default)]
struct Progress {
    epoch: usize,
    updates: usize,
    best: Option<f64>,
    warm_bias: f64,
}

/// Runtime options are independent of checkpoint configuration, so a run
/// can resume on another machine or move the same optimizer between CPU and GPU.
#[derive(Clone, Debug, Default)]
pub struct TrainOptions {
    /// None keeps the calling thread's backend. An empty list picks the
    /// default GPU. Two or more adapter selectors enable data parallelism.
    pub adapters: Option<Vec<String>>,
    /// Request F16 attention products when opening the selected GPU(s).
    pub amp: bool,
    /// Keep AdamW or SGD and the EMA on a single GPU.
    pub gpu_optimizer: bool,
}

impl TrainOptions {
    fn open(&self, batch: usize) -> Result<Option<gpu::Session>> {
        let Some(names) = &self.adapters else {
            ensure!(!self.amp, "AMP requires selecting a GPU");
            ensure!(
                !self.gpu_optimizer || gpu::enabled(),
                "--gpu-optimizer requires --device gpu"
            );
            return Ok(None);
        };
        ensure!(
            !gpu::enabled(),
            "a GPU session is already active on the training thread"
        );
        ensure!(
            names.iter().all(|s| !s.trim().is_empty()),
            "empty GPU selector"
        );
        if names.len() > 1 {
            ensure!(!self.gpu_optimizer, "--gpu-optimizer requires a single GPU");
            if batch < names.len() {
                eprintln!(
                    "Batch size {batch} can use only {batch} of {} selected GPUs",
                    names.len()
                );
            }
            return Ok(None);
        }
        let session = gpu::enable_with_precision(names.first().map(String::as_str), self.amp)?;
        eprintln!("XiyiML Vulkan · {session} · AMP={}", self.amp);
        Ok(Some(session))
    }
}

enum Training {
    Host {
        optimizer: Box<Optimizer>,
        parallel: Option<parallel::Parallel>,
    },
    #[cfg(feature = "gpu")]
    Device(Box<gpu::Resident>),
}

// Both single-device training and each data-parallel worker use exactly the
// same task criteria and CPU-side autograd boundary.
fn host_backward(
    model: &Yolo26,
    x: &xiyiml::Tensor,
    labels: &[crate::data::Label],
    ids: &[u8],
    city: bool,
    epoch: usize,
    epochs: usize,
) -> Result<f64> {
    let loss = if model.task() == Task::Semantic {
        let (main, aux) = model.semantic(x)?;
        semantic::loss(&main, aux.as_ref(), ids, x.shape()[2], city)?
    } else {
        task_loss(
            &model.forward_train(x)?,
            labels,
            model.flow(),
            epoch,
            epochs,
        )?
    };
    let value = loss.item()?;
    ensure!(value.is_finite(), "nonfinite loss");
    loss.backward()?;
    Ok(value)
}

impl Training {
    #[allow(clippy::too_many_arguments)]
    fn backward(
        &mut self,
        model: &Yolo26,
        x: &xiyiml::Tensor,
        labels: &[crate::data::Label],
        ids: &[u8],
        city: bool,
        epoch: usize,
        epochs: usize,
    ) -> Result<f64> {
        match self {
            #[cfg(feature = "gpu")]
            Self::Device(device) => device.backward(model, x, labels, ids, city, epoch, epochs),
            Self::Host {
                parallel: Some(pool),
                ..
            } => pool.backward(model, x, labels, ids, city, epoch, epochs),
            Self::Host { parallel: None, .. } => {
                host_backward(model, x, labels, ids, city, epoch, epochs)
            }
        }
    }
}

/// Train on the current thread's existing CPU or Vulkan backend.
pub fn train(cfg: Config, init: Option<SafeTensors>, resume: bool, out: &Path) -> Result<()> {
    train_with_options(cfg, init, resume, out, TrainOptions::default())
}

pub fn train_with_options(
    mut cfg: Config,
    init: Option<SafeTensors>,
    resume: bool,
    out: &Path,
    options: TrainOptions,
) -> Result<()> {
    cfg.check()?;
    let _session = options.open(cfg.batch)?;
    let data = Dataset::open_task(&cfg.data, "train", cfg.task)?;
    let val = Dataset::open_task(&cfg.data, "val", cfg.task)?;
    let nc = data.names.len();
    let nb = data.images.len().div_ceil(cfg.batch);
    let auto = cfg.optimizer.is_none();
    let long = cfg
        .epochs
        .saturating_mul(data.images.len().div_ceil(cfg.batch.max(cfg.nbs)))
        > 10_000;
    let kind = cfg
        .optimizer
        .unwrap_or(if long { Kind::MuSgd } else { Kind::AdamW });
    ensure!(
        !options.gpu_optimizer || kind != Kind::MuSgd,
        "--gpu-optimizer supports AdamW and SGD only, select --optimizer adamw or sgd"
    );
    let lr0 = cfg.lr0.unwrap_or(if auto && kind == Kind::AdamW {
        (1e4 / (4 + nc) as f64).round() / 1e6
    } else {
        0.01
    });
    let momentum = if auto { 0.9 } else { cfg.momentum };
    let width = init.as_ref().map(weights::classifier_width).transpose()?;
    let mut model = Yolo26::build(
        cfg.scale,
        nc,
        cfg.seed,
        width,
        cfg.task,
        data.keypoint_shape,
    )?;
    let ema = Yolo26::build(
        cfg.scale,
        nc,
        cfg.seed,
        width,
        cfg.task,
        data.keypoint_shape,
    )?;
    let mut progress = Progress {
        warm_bias: if auto { 0. } else { 0.1 },
        ..Default::default()
    };
    let acc = (cfg.nbs as f64 / cfg.batch as f64)
        .round_ties_even()
        .max(1.);
    let decay = cfg.weight_decay * cfg.batch as f64 * acc / cfg.nbs as f64;
    let acc = acc.min(nb.saturating_mul(cfg.epochs) as f64);
    if resume {
        let state = init.as_ref().context("missing resume state")?;
        progress = serde_json::from_str(state.metadata.get("progress").context("missing epoch")?)?;
        ensure!(
            cfg.epochs > progress.epoch,
            "already completed {} epochs, increase --epochs",
            progress.epoch
        );
        ensure!(
            weights::names(state, nc)? == data.names,
            "dataset class names changed"
        );
        weights::restore(&ema, state, None)?;
        let raw = SafeTensors::new(
            state.tensors.iter().filter_map(|(k, t)| {
                k.strip_prefix("optim.raw.")
                    .map(|s| (s.to_string(), t.clone()))
            }),
            BTreeMap::new(),
        )?;
        weights::restore(&model, &raw, None)?;
    } else {
        if let Some(state) = &init {
            weights::restore(&model, state, Some(&data.names))?;
            println!("Transferred YOLO26{} weights", cfg.scale);
        }
        weights::restore(&ema, &weights::snapshot(&model, &data.names)?, None)?;
    }
    model.train();
    let mut training = if options.gpu_optimizer {
        #[cfg(not(feature = "gpu"))]
        anyhow::bail!("--gpu-optimizer requires a build with --features gpu");
        #[cfg(feature = "gpu")]
        {
            eprintln!("XiyiML Vulkan · resident {kind:?} optimizer and EMA");
            Training::Device(Box::new(gpu::Resident::new(&model, &ema, kind, decay)?))
        }
    } else {
        let parallel = if let Some(names) = options.adapters.as_ref().filter(|v| v.len() > 1) {
            let pool = parallel::Parallel::new(&model, names, options.amp)?;
            eprintln!(
                "XiyiML Vulkan · adapters={} · AMP={} · CPU optimizer and EMA",
                names.join(","),
                options.amp
            );
            Some(pool)
        } else {
            None
        };
        Training::Host {
            optimizer: Box::new(Optimizer::new(model.named_parameters(), kind, decay)?),
            parallel,
        }
    };
    if resume {
        let state = &init.as_ref().context("missing resume state")?.tensors;
        match &mut training {
            Training::Host { optimizer, .. } => optimizer.restore(state)?,
            #[cfg(feature = "gpu")]
            Training::Device(device) => device.restore(state)?,
        }
    }
    drop(init);
    let dir = out.join("weights");
    fs::create_dir_all(&dir)?;
    let last = dir.join("last.safetensors");
    ensure!(
        resume || !last.exists(),
        "output directory already contains a checkpoint"
    );
    let mut log = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out.join("results.csv"))?;
    if log.metadata()?.len() == 0 {
        let header = match cfg.task {
            Task::Semantic => "pixel_accuracy,mIoU",
            Task::Segment => {
                "mask_P,mask_R,mask_mAP50,mask_mAP50-95,box_P,box_R,box_mAP50,box_mAP50-95"
            }
            Task::Pose => {
                "pose_P,pose_R,pose_mAP50,pose_mAP50-95,box_P,box_R,box_mAP50,box_mAP50-95"
            }
            _ => "precision,recall,mAP50,mAP50-95",
        };
        writeln!(log, "epoch,loss,lr,{header}")?;
    }
    // Persist the actual settings used by auto for exact continuation.
    fs::write(out.join("args.yaml"), serde_yaml::to_string(&cfg)?)?;
    cfg.optimizer = Some(kind);
    cfg.lr0 = Some(lr0);
    cfg.momentum = momentum;
    println!(
        "YOLO26{}{} | {} classes | {} train, {} val | {kind:?} lr0={lr0} | {}",
        cfg.scale,
        cfg.task.suffix(),
        nc,
        data.images.len(),
        val.images.len(),
        out.display()
    );
    let warmup = (cfg.warmup_epochs.min((cfg.epochs - 1) as f64) * nb as f64).round_ties_even();
    let city = nc == 19
        && matches!(
            cfg.data.file_stem().and_then(|s| s.to_str()),
            Some("cityscapes" | "cityscapes8")
        );
    let mut indices: Vec<usize> = (0..data.images.len()).collect();
    for epoch in progress.epoch..cfg.epochs {
        let mut rng = Rng::new(cfg.seed.wrapping_add(epoch as u64));
        indices.sort_unstable();
        rng.shuffle(&mut indices);
        let mosaic = epoch + cfg.close_mosaic.min(cfg.epochs) < cfg.epochs;
        let schedule = 1. - (1. - cfg.lrf) * epoch as f64 / cfg.epochs as f64;
        let mut running = 0.;
        let mut pending = 0;
        let mut lr = lr0;
        for (i, chunk) in indices.chunks(cfg.batch).enumerate() {
            let augment = cfg.augment.then_some(&mut rng);
            let (x, labels, ids) = if cfg.task == Task::Semantic {
                let (x, targets) = data.semantic_batch(chunk, cfg.imgsz, augment)?;
                (x, vec![], targets)
            } else {
                let (x, targets) =
                    data.task_batch(chunk, cfg.imgsz, augment, cfg.augment && mosaic)?;
                (x, targets, vec![])
            };
            let value = training
                .backward(&model, &x, &labels, &ids, city, epoch, cfg.epochs)
                .with_context(|| format!("training epoch {} batch {}", epoch + 1, i + 1))?;
            let ramp = if warmup > 0. {
                ((epoch * nb + i) as f64 / warmup).min(1.)
            } else {
                1.
            };
            lr = lr0 * schedule * ramp;
            let mom = if kind == Kind::AdamW {
                momentum
            } else {
                0.8 + (momentum - 0.8) * ramp
            };
            pending += 1;
            let accumulate = (1. + ramp * (acc - 1.)).round_ties_even() as usize;
            // Flush a partial group before validation so checkpoints never lose gradients.
            if pending >= accumulate || i + 1 == nb {
                let bias = progress.warm_bias * (1. - ramp);
                let d = 0.9999 * (1. - (-((progress.updates + 1) as f64) / 2000.).exp());
                match &mut training {
                    Training::Host { optimizer, .. } => {
                        optimizer.step_with_bias(lr, mom, bias)?;
                        update_ema(&ema, &model, d)?;
                    }
                    #[cfg(feature = "gpu")]
                    Training::Device(device) => device.step(lr, mom, bias, d)?,
                }
                pending = 0;
                progress.updates += 1;
            }
            running += value;
            println!(
                "epoch {}/{} batch {}/{} loss={value:.5} lr={lr:.7}",
                epoch + 1,
                cfg.epochs,
                i + 1,
                nb
            );
        }
        #[cfg(feature = "gpu")]
        if let Training::Device(device) = &training {
            device.sync()?;
        }
        let score = evaluate(&ema, &val, cfg.imgsz, cfg.batch, 0.001, 300)?;
        println!("{score}");
        progress.epoch = epoch + 1;
        let mut state = weights::snapshot(&ema, &data.names)?;
        if progress.best.is_none_or(|v| score.fitness() >= v) {
            weights::save(&dir.join("best.safetensors"), &state)?;
            progress.best = Some(score.fitness());
        }
        state
            .metadata
            .insert("config".into(), serde_json::to_string(&cfg)?);
        state
            .metadata
            .insert("progress".into(), serde_json::to_string(&progress)?);
        state.tensors.extend(match &training {
            Training::Host { optimizer, .. } => optimizer.state()?,
            #[cfg(feature = "gpu")]
            Training::Device(device) => device.state()?,
        });
        state.tensors.extend(
            variables(&model)
                .into_iter()
                .map(|(k, t)| (format!("optim.raw.{k}"), t)),
        );
        weights::save(&last, &state)?;
        writeln!(
            log,
            "{},{:.7},{lr:.8},{}",
            progress.epoch,
            running / nb as f64,
            score.csv()
        )?;
        log.flush()?;
    }
    Ok(())
}
