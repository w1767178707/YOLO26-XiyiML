use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use yolo26::{
    Scale, Task, Yolo26,
    data::{self, Dataset},
    detect,
    engine::{self, Config, TrainOptions},
    model::gpu,
    optim::Kind,
    semantic, weights,
};

#[derive(Clone, Copy, ValueEnum)]
enum Device {
    Cpu,
    #[value(alias = "vulkan")]
    Gpu,
}

#[derive(Parser)]
#[command(version, about = "YOLO26 · Rust / XiyiML CPU + Vulkan · SafeTensors")]
struct Cli {
    /// Inferred from the SafeTensors head if left unspecified
    #[arg(long, global = true)]
    task: Option<Task>,
    /// XiyiML execution backend
    #[arg(long, global = true, default_value = "cpu")]
    device: Device,
    /// Vulkan name substring or #index. For training, separate GPUs with commas.
    #[arg(long, global = true, value_delimiter = ',')]
    adapter: Vec<String>,
    /// Use native F16 attention products on supported Vulkan GPUs
    #[arg(long, global = true, action = clap::ArgAction::Set, num_args = 0..=1,
        require_equals = true, default_missing_value = "true", default_value_t = false)]
    amp: bool,
    /// XiyiML CPU worker threads
    #[arg(long, global = true)]
    threads: Option<usize>,
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List available XiyiML Vulkan adapters
    Devices,
    /// Compare scales or print one architecture
    Info {
        #[arg(long)]
        scale: Option<Scale>,
        #[arg(long)]
        nc: Option<usize>,
    },
    /// Prediction for a single image or a directory
    Predict {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        source: PathBuf,
        #[arg(long, default_value_t = 640)]
        imgsz: usize,
        #[arg(long, default_value_t = 0.25)]
        conf: f32,
        #[arg(long, default_value_t = 300)]
        max_det: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Evaluate a YOLO dataset YAML
    Val {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        data: Option<PathBuf>,
        #[arg(long, default_value = "val")]
        split: String,
        #[arg(long, default_value_t = 640)]
        imgsz: usize,
        #[arg(long, default_value_t = 1)]
        batch: usize,
        #[arg(long, default_value_t = 0.001)]
        conf: f32,
        #[arg(long, default_value_t = 300)]
        max_det: usize,
    },
    /// Train, fine-tune or resume a model
    Train(Train),
    /// Fold BatchNorm and remove training-only branches
    Export {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
}
#[derive(Args)]
struct Train {
    /// Override the bundled cfg/default.yaml
    #[arg(long, conflicts_with = "resume")]
    cfg: Option<PathBuf>,
    /// Initial trainable SafeTensors checkpoint. Omit to initialize from scratch.
    #[arg(long, conflicts_with = "resume")]
    model: Option<PathBuf>,
    /// Restore last.safetensors, including the optimizer
    #[arg(long)]
    resume: Option<PathBuf>,
    #[arg(long)]
    data: Option<PathBuf>,
    #[arg(long)]
    scale: Option<Scale>,
    #[arg(long)]
    epochs: Option<usize>,
    #[arg(long)]
    batch: Option<usize>,
    #[arg(long)]
    imgsz: Option<usize>,
    #[arg(long)]
    seed: Option<u64>,
    #[arg(long, value_enum, ignore_case = true)]
    optimizer: Option<Kind>,
    /// Run AdamW or SGD and EMA on a single Vulkan GPU
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1,
        require_equals = true, default_missing_value = "true", default_value_t = false)]
    gpu_optimizer: bool,
    #[arg(long)]
    lr0: Option<f64>,
    #[arg(long)]
    warmup_epochs: Option<f64>,
    #[arg(long)]
    close_mosaic: Option<usize>,
    #[arg(long)]
    no_augment: bool,
    #[arg(long)]
    out: Option<PathBuf>,
}

fn run_dir(task: Task, base: &str) -> Result<PathBuf> {
    let parent = Path::new("runs").join(task.name());
    fs::create_dir_all(&parent)?;
    for i in 1.. {
        let p = parent.join(if i == 1 {
            base.to_owned()
        } else {
            format!("{base}{i}")
        });
        match fs::create_dir(&p) {
            Ok(()) => return Ok(p),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    unreachable!()
}

fn open_model(path: Option<PathBuf>, task: Option<Task>) -> Result<(Yolo26, Vec<String>)> {
    let p = path.unwrap_or_else(|| {
        format!(
            "weights/yolo26n{}.safetensors",
            task.unwrap_or_default().suffix()
        )
        .into()
    });
    let (m, names) = weights::open(&p)?;
    ensure!(
        task.is_none_or(|t| t == m.task()),
        "{} contains a {} model",
        p.display(),
        m.task().name()
    );
    Ok((m, names))
}

fn train(args: Train, task: Option<Task>, options: TrainOptions) -> Result<()> {
    let explicit_cfg = args.cfg.is_some();
    let init = args
        .resume
        .as_ref()
        .or(args.model.as_ref())
        .map(|p| weights::read(p))
        .transpose()?;
    let mut cfg = if args.resume.is_some() {
        Config::resume(init.as_ref().unwrap())?
    } else if let Some(p) = args.cfg {
        serde_yaml::from_str(&fs::read_to_string(p)?)?
    } else {
        Config::defaults()?
    };
    if let Some(state) = &init {
        cfg.scale = weights::identify(state)?.0;
        let source_task = weights::task(state);
        ensure!(
            task.is_none_or(|t| t == source_task),
            "checkpoint contains a {} model",
            source_task.name()
        );
        ensure!(
            !weights::identify(state)?.2,
            "a deployment checkpoint cannot be used for training"
        );
        cfg.task = source_task;
    } else if let Some(t) = task {
        cfg.task = t;
    }
    if !explicit_cfg && args.resume.is_none() {
        cfg.data = cfg.task.default_data().into();
    }
    if let Some(s) = args.scale {
        cfg.scale = s;
    }
    if let Some(p) = args.data {
        cfg.data = p;
    }
    if let Some(v) = args.epochs {
        cfg.epochs = v;
    }
    if let Some(v) = args.batch {
        cfg.batch = v;
    }
    if let Some(v) = args.imgsz {
        cfg.imgsz = v;
    }
    if let Some(v) = args.seed {
        cfg.seed = v;
    }
    if let Some(v) = args.optimizer {
        cfg.optimizer = Some(v);
    }
    if let Some(v) = args.lr0 {
        cfg.lr0 = Some(v);
    }
    if let Some(v) = args.warmup_epochs {
        cfg.warmup_epochs = v;
    }
    if let Some(v) = args.close_mosaic {
        cfg.close_mosaic = v;
    }
    if args.no_augment {
        cfg.augment = false;
    }
    let out = match args.out {
        Some(p) => p,
        None if args.resume.is_some() => args
            .resume
            .as_deref()
            .and_then(Path::parent)
            .and_then(Path::parent)
            .context("specify --out for this checkpoint")?
            .to_owned(),
        None => run_dir(cfg.task, "train")?,
    };
    let last = out.join("weights/last.safetensors");
    let same_run = if let Some(source) = &args.resume {
        last.exists() && fs::canonicalize(source)? == fs::canonicalize(&last)?
    } else {
        false
    };
    ensure!(
        same_run
            || ![
                "weights/last.safetensors",
                "weights/best.safetensors",
                "args.yaml",
                "results.csv"
            ]
            .iter()
            .any(|p| out.join(p).exists()),
        "refusing to overwrite a different experiment in {}",
        out.display()
    );
    engine::train_with_options(cfg, init, args.resume.is_some(), &out, options)
}

fn predict(
    loaded: (Yolo26, Vec<String>),
    source: &Path,
    imgsz: usize,
    conf: f32,
    max_det: usize,
    out: Option<PathBuf>,
) -> Result<()> {
    let (model, names) = loaded;
    let model = model.into_deploy()?;
    let mut images = vec![];
    if source.is_dir() {
        for entry in fs::read_dir(source)? {
            let path = entry?.path();
            if path.is_file() && data::is_image(&path) {
                images.push(path);
            }
        }
        images.sort();
        ensure!(!images.is_empty(), "no supported images");
    } else {
        images.push(source.to_path_buf());
    }
    let out = match out {
        Some(p) => p,
        None => run_dir(model.task(), "predict")?,
    };
    fs::create_dir_all(&out)?;
    let mut results = vec![];
    for (i, path) in images.iter().enumerate() {
        let (input, mut image, transform) = data::prepare(path, imgsz)?;
        let start = Instant::now();
        let stem = format!(
            "{i:04}_{}",
            path.file_stem().unwrap_or_default().to_string_lossy()
        );
        let name = format!("{stem}.png");
        let mut entry = serde_json::json!({"source":path,"image":name,"width":image.width(),"height":image.height()});
        if model.task() == Task::Semantic {
            let (logits, _) = model.semantic(&input)?;
            let mask = semantic::decode(&logits, imgsz)?.remove(0);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let ids = transform.restore_semantic(&mask);
            let mut counts = vec![0usize; model.nc().max(2)];
            for (p, &id) in image.pixels_mut().zip(ids.as_raw()) {
                counts[id as usize] += 1;
                for (channel, c) in p.0.iter_mut().zip(color(id)) {
                    *channel = ((u16::from(*channel) * 2 + u16::from(c) * 3) / 5) as u8;
                }
            }
            let file = format!("{stem}_ids.png");
            ids.save(out.join(&file))?;
            entry["mask"] = file.into();
            entry["pixels"] = serde_json::to_value(&counts)?;
            println!(
                "{} · {} classes · {ms:.1} ms",
                path.display(),
                counts.iter().filter(|&&n| n > 0).count()
            );
        } else {
            let mut items =
                detect::decode_task(&model, &model.infer_task(&input)?, conf, max_det)?.remove(0);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            transform.restore_predictions(&mut items, imgsz);
            data::draw_predictions(&mut image, &items, &names);
            println!(
                "{} · {} {} · {ms:.1} ms",
                path.display(),
                items.len(),
                model.task().name()
            );
            let mut objects = Vec::with_capacity(items.len());
            for (j, p) in items.iter().enumerate() {
                let d = p.detection;
                println!("  {} {:.4} {:?}", names[d.class], d.score, d.xyxy);
                let mut value = serde_json::to_value(p)?;
                if let Some(mask) = &p.mask {
                    let file = format!("{stem}_mask_{j:03}.png");
                    mask.save(out.join(&file))?;
                    value["mask"] = file.into();
                }
                if let Some(obb) = p.obb {
                    value["corners"] = serde_json::to_value(data::obb_corners(obb))?;
                }
                objects.push(value);
            }
            entry["detections"] = objects.into();
        }
        image.save(out.join(&name))?;
        results.push(entry);
    }
    let mut json = serde_json::json!({"task":model.task(),"scale":model.scale(),"names":names,"images":results});
    if model.task() == Task::Semantic {
        json["palette"] = serde_json::to_value(
            (0..model.nc().max(2))
                .map(|i| color(i as u8))
                .collect::<Vec<_>>(),
        )?;
        if model.nc() == 1 {
            json["names"] = serde_json::json!(["background", names[0]]);
        }
    }
    fs::write(
        out.join("predictions.json"),
        serde_json::to_vec_pretty(&json)?,
    )?;
    println!("{}", out.display());
    Ok(())
}

// Cityscapes colors in train-ID order. Additional IDs use a stable palette.
fn color(id: u8) -> [u8; 3] {
    const COLORS: [[u8; 3]; 19] = [
        [128, 64, 128],
        [244, 35, 232],
        [70, 70, 70],
        [102, 102, 156],
        [190, 153, 153],
        [153, 153, 153],
        [250, 170, 30],
        [220, 220, 0],
        [107, 142, 35],
        [152, 251, 152],
        [70, 130, 180],
        [220, 20, 60],
        [255, 0, 0],
        [0, 0, 142],
        [0, 0, 70],
        [0, 60, 100],
        [0, 80, 100],
        [0, 0, 230],
        [119, 11, 32],
    ];
    COLORS
        .get(id as usize)
        .copied()
        .unwrap_or_else(|| [93, 167, 239].map(|v| id.wrapping_mul(v)))
}
fn normalize_args(argv: impl IntoIterator<Item = std::ffi::OsString>) -> Vec<std::ffi::OsString> {
    // Accept both Cargo-style flags and the common 'detect predict model=... source=...' form.
    let mut argv = argv.into_iter();
    let mut parsed = vec![argv.next().unwrap()];
    for (i, arg) in argv.enumerate() {
        if i == 0
            && let Some(t) = arg.to_str().and_then(|v| Task::from_str(v, true).ok())
        {
            parsed.push(format!("--task={}", t.name()).into());
            continue;
        }
        if let Some((k, v)) = arg.to_str().and_then(|s| s.split_once('='))
            && k.chars()
                .all(|c| c.is_ascii_alphabetic() || c == '_' || c == '-')
            && !k.starts_with('-')
        {
            parsed.push(format!("--{}={v}", k.replace('_', "-")).into());
        } else {
            parsed.push(arg);
        }
    }
    parsed
}

impl Cli {
    fn validate(&self) -> Result<()> {
        let training = matches!(self.cmd, Command::Train(_));
        let gpu = matches!(self.device, Device::Gpu);
        ensure!(
            gpu || self.adapter.is_empty(),
            "--adapter requires --device gpu"
        );
        ensure!(
            self.adapter.iter().all(|s| !s.trim().is_empty()),
            "empty GPU selector"
        );
        ensure!(
            training || self.adapter.len() <= 1,
            "multiple GPUs are supported only for training"
        );
        ensure!(gpu || !self.amp, "--amp requires --device gpu");
        ensure!(
            !self.amp
                || matches!(
                    self.cmd,
                    Command::Predict { .. } | Command::Val { .. } | Command::Train(_)
                ),
            "--amp is available for train, predict and val"
        );
        if let Command::Train(args) = &self.cmd
            && args.gpu_optimizer
        {
            ensure!(gpu, "--gpu-optimizer requires --device gpu");
            ensure!(
                self.adapter.len() <= 1,
                "--gpu-optimizer requires a single GPU"
            );
            ensure!(
                args.optimizer != Some(Kind::MuSgd),
                "--gpu-optimizer supports AdamW and SGD only"
            );
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse_from(normalize_args(std::env::args_os()));
    cli.validate()?;
    if let Some(n) = cli.threads {
        xiyiml::cpu::set_num_threads(n)?;
    }
    let task = cli.task;
    let _session = match (&cli.cmd, cli.device) {
        (Command::Train(_), _) | (_, Device::Cpu) => None,
        (_, Device::Gpu) => {
            let session =
                gpu::enable_with_precision(cli.adapter.first().map(String::as_str), cli.amp)?;
            eprintln!("XiyiML Vulkan · {session} · AMP={}", cli.amp);
            Some(session)
        }
    };
    match cli.cmd {
        Command::Devices => {
            for (i, name) in gpu::devices()?.iter().enumerate() {
                println!("#{i} {name}");
            }
            Ok(())
        }
        Command::Info { scale, nc } => {
            let task = task.unwrap_or_default();
            let nc = nc.unwrap_or_else(|| task.default_nc());
            for s in Scale::ALL {
                if scale.is_some_and(|v| v != s) {
                    continue;
                }
                let model = Yolo26::for_task(s, task, nc, [17, 3], 0)?;
                if scale.is_some() {
                    println!(" id   from           repeat  module         channels");
                    for (i, l) in model.layers().iter().enumerate() {
                        println!(
                            "{i:3}   {:14} {:5}   {:14} {}",
                            format!("{:?}", l.from),
                            l.repeats,
                            l.module,
                            l.channels
                        );
                    }
                }
                let full = model.num_parameters();
                let deploy = model.into_deploy()?.num_parameters();
                println!(
                    "YOLO26{s}{}   nc={nc}   train={full}   deploy={deploy}",
                    task.suffix()
                );
            }
            Ok(())
        }
        Command::Train(args) => {
            let options = TrainOptions {
                adapters: matches!(cli.device, Device::Gpu).then_some(cli.adapter),
                amp: cli.amp,
                gpu_optimizer: args.gpu_optimizer,
            };
            train(args, task, options)
        }
        Command::Predict {
            model,
            source,
            imgsz,
            conf,
            max_det,
            out,
        } => predict(open_model(model, task)?, &source, imgsz, conf, max_det, out),
        Command::Val {
            model,
            data,
            split,
            imgsz,
            batch,
            conf,
            max_det,
        } => {
            let (model, names) = open_model(model, task)?;
            let data = Dataset::open_task(
                data.unwrap_or_else(|| model.task().default_data().into()),
                &split,
                model.task(),
            )?;
            if names != data.names {
                eprintln!("Warning: class names differ. Matching by numeric class IDs.");
            }
            let scores =
                engine::evaluate(&model.into_deploy()?, &data, imgsz, batch, conf, max_det)?;
            println!("{} images   {scores}", data.images.len());
            Ok(())
        }
        Command::Export { model, out } => {
            ensure!(!out.exists(), "output already exists: {}", out.display());
            let (model, names) = open_model(model, task)?;
            let deploy = model.into_deploy()?;
            if let Some(parent) = out.parent() {
                fs::create_dir_all(parent)?;
            }
            weights::save(&out, &weights::snapshot(&deploy, &names)?)?;
            println!("{} parameters · {}", deploy.num_parameters(), out.display());
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &str) -> Result<Cli> {
        let parsed = normalize_args(args.split_whitespace().map(Into::into));
        let cli = Cli::try_parse_from(parsed)?;
        cli.validate()?;
        Ok(cli)
    }

    #[test]
    fn training_flags_accept_both_cli_styles() -> Result<()> {
        for cmd in [
            "yolo26 train --device gpu --adapter #0 --amp --gpu-optimizer",
            "yolo26 pose train device=gpu adapter=#0 amp=true gpu_optimizer=true",
        ] {
            let cli = parse(cmd)?;
            assert_eq!(cli.adapter, ["#0"]);
            assert!(cli.amp);
            assert!(matches!(cli.cmd, Command::Train(args) if args.gpu_optimizer));
        }
        let cpu = parse("yolo26 train amp=false gpu_optimizer=false")?;
        assert!(!cpu.amp);
        assert!(matches!(cpu.cmd, Command::Train(args) if !args.gpu_optimizer));
        let multi = parse("yolo26 train device=vulkan adapter=#0,#1 amp=true")?;
        assert_eq!(multi.adapter, ["#0", "#1"]);
        assert!(parse("yolo26 val device=gpu amp=true")?.amp);
        Ok(())
    }

    #[test]
    fn invalid_training_modes_fail_before_loading_a_model() {
        for cmd in [
            "yolo26 train --gpu-optimizer",
            "yolo26 train amp=true",
            "yolo26 train device=gpu gpu_optimizer=true optimizer=musgd",
            "yolo26 train device=gpu gpu_optimizer=true adapter=#0,#1",
            "yolo26 train device=gpu adapter=#0,",
            "yolo26 val device=gpu adapter=#0,#1",
            "yolo26 val device=gpu gpu_optimizer=true",
            "yolo26 train amp=maybe",
        ] {
            assert!(parse(cmd).is_err(), "{cmd}");
        }
    }
}
