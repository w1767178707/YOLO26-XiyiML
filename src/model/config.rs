use super::{
    Value, Yolo26,
    blocks::{Builder, Head, Inner},
};
use crate::{Task, loss::Flow};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_yaml::Value as Arg;
use std::{collections::BTreeMap, fmt};
use xiyiml::nn::Module;

#[derive(
    Debug, Copy, Clone, clap::ValueEnum, serde::Serialize, serde::Deserialize, PartialEq, Eq,
)]
#[serde(rename_all = "lowercase")]
pub enum Scale {
    N,
    S,
    M,
    L,
    X,
}
impl Scale {
    pub const ALL: [Self; 5] = [Self::N, Self::S, Self::M, Self::L, Self::X];
    pub fn name(self) -> &'static str {
        match self {
            Self::N => "n",
            Self::S => "s",
            Self::M => "m",
            Self::L => "l",
            Self::X => "x",
        }
    }
}
impl fmt::Display for Scale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Debug)]
pub struct LayerInfo {
    pub from: Vec<isize>,
    pub repeats: usize,
    pub module: String,
    pub channels: usize,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum From {
    One(isize),
    Many(Vec<isize>),
}
type Row = (From, usize, String, Vec<Arg>);
#[derive(Deserialize)]
struct Architecture {
    #[serde(default)]
    end2end: bool,
    #[serde(default)]
    reg_max: usize,
    scales: BTreeMap<String, (f64, f64, usize)>,
    backbone: Vec<Row>,
    head: Vec<Row>,
}

impl Yolo26 {
    /// Build a seeded, unfused detector in evaluation mode.
    pub fn new(scale: Scale, nc: usize, seed: u64) -> Result<Self> {
        Self::for_task(scale, Task::Detect, nc, [17, 3], seed)
    }
    pub fn for_task(
        scale: Scale,
        task: Task,
        nc: usize,
        kpt: [usize; 2],
        seed: u64,
    ) -> Result<Self> {
        Self::build(scale, nc, seed, None, task, kpt)
    }

    // A pretrained classification tower can retain its original hidden width
    // when only the number (or order) of classes changes.
    pub(crate) fn build(
        scale: Scale,
        nc: usize,
        seed: u64,
        cls_width: Option<usize>,
        task: Task,
        kpt: [usize; 2],
    ) -> Result<Self> {
        ensure!((1..=10000).contains(&nc), "invalid number of classes {nc}");
        ensure!(
            task != Task::Pose || ((1..=256).contains(&kpt[0]) && (2..=3).contains(&kpt[1])),
            "invalid keypoint shape"
        );
        ensure!(
            task != Task::Semantic || nc <= 255,
            "semantic IDs must fit in 0..254"
        );
        let spec: Architecture = serde_yaml::from_str(match task {
            Task::Detect => include_str!("../../cfg/models/26/yolo26.yaml"),
            Task::Segment => include_str!("../../cfg/models/26/yolo26-seg.yaml"),
            Task::Obb => include_str!("../../cfg/models/26/yolo26-obb.yaml"),
            Task::Pose => include_str!("../../cfg/models/26/yolo26-pose.yaml"),
            Task::Semantic => include_str!("../../cfg/models/26/yolo26-sem.yaml"),
        })?;
        ensure!(
            task == Task::Semantic || (spec.reg_max == 1 && spec.end2end),
            "expected end-to-end model"
        );
        let (depth, width, cap) = spec.scales[scale.name()];
        let mut b = Builder::new(seed);
        let mut info = vec![];
        let mut out: Vec<Value> = vec![];
        let mut prev = Value { id: 0, c: 3 };
        for (i, (sources, repeats, module, args)) in
            spec.backbone.into_iter().chain(spec.head).enumerate()
        {
            let from = match sources {
                From::One(v) => vec![v],
                From::Many(v) => v,
            };
            let xs = from
                .iter()
                .map(|&v| {
                    if v == -1 {
                        Ok(prev)
                    } else {
                        out.get(v as usize).copied().context("invalid layer index")
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            let x = xs[0];
            let n = ((repeats as f64 * depth).round_ties_even() as usize).max(1);
            let p = format!("model.{i}");
            let int = |k: usize| -> Result<usize> {
                Ok(args
                    .get(k)
                    .and_then(Arg::as_u64)
                    .context("invalid layer argument")? as usize)
            };
            let channels = || -> Result<usize> {
                Ok(((int(0)?.min(cap) as f64 * width / 8.).ceil() as usize) * 8)
            };
            let y = match module.as_str() {
                "Conv" => b.conv(&p, x, channels()?, int(1)?, int(2)?, true)?,
                "C3k2" => {
                    let kind = if args.get(3).and_then(Arg::as_bool) == Some(true) {
                        Inner::Attention
                    } else if matches!(scale, Scale::M | Scale::L | Scale::X)
                        || args[1].as_bool() == Some(true)
                    {
                        Inner::C3k
                    } else {
                        Inner::Bottleneck
                    };
                    b.c3k2(
                        &p,
                        x,
                        channels()?,
                        n,
                        args.get(2).and_then(Arg::as_f64).unwrap_or(0.5),
                        kind,
                    )?
                }
                "C2PSA" => {
                    ensure!(x.c == channels()?, "C2PSA channels");
                    b.c2psa(&p, x, n)?
                }
                "SPPF" => {
                    ensure!(
                        x.c == channels()?
                            && int(1)? == 5
                            && int(2)? == 3
                            && args[3].as_bool() == Some(true),
                        "SPPF config"
                    );
                    b.sppf(&p, x)?
                }
                "Concat" => {
                    ensure!(int(0)? == 1, "concat axis");
                    b.cat(&xs)
                }
                "nn.Upsample" => {
                    ensure!(
                        int(1)? == 2 && args[2].as_str() == Some("nearest"),
                        "upsample config"
                    );
                    b.up(x)
                }
                "SemanticSegment" => {
                    let main = b.classifier("model.17.classifier", xs[0], xs[0].c, nc, 1)?;
                    let infer_end = b.steps.len();
                    let aux = b.classifier("model.17.aux_head", xs[1], xs[0].c, nc, 1)?;
                    info.push(LayerInfo {
                        from,
                        repeats: n,
                        module,
                        channels: nc,
                    });
                    let mut model = Self {
                        scale,
                        nc,
                        task,
                        keypoint_shape: kpt,
                        training: false,
                        steps: b.steps,
                        info,
                        infer_outputs: vec![main.id],
                        train_outputs: vec![main.id, aux.id],
                        infer_end,
                        flow: None,
                    };
                    model.eval();
                    return Ok(model);
                }
                "Detect" | "Segment26" | "Pose26" | "OBB26" => {
                    let xs: [Value; 3] = xs
                        .try_into()
                        .map_err(|_| anyhow::anyhow!("expected P3–P5"))?;
                    info.push(LayerInfo {
                        from,
                        repeats: n,
                        module,
                        channels: nc + 4 + task.extras(kpt),
                    });
                    let width = cls_width.unwrap_or_else(|| xs[0].c.max(nc.min(100)));
                    ensure!(
                        (xs[0].c..=xs[0].c.max(100)).contains(&width),
                        "unexpected classification tower width {width}"
                    );
                    let head = Head {
                        nc,
                        c3: width,
                        task,
                        kpt,
                    };
                    let mut one = b.detect(xs, &head, true)?;
                    let mut infer_outputs = one.outputs.map(|v| v.id).to_vec();
                    let mut proto = None;
                    if task == Task::Segment {
                        let npr = (int(2)? as f64 * spec.scales[scale.name()].1) as usize;
                        let (mask, feat) = b.prototype(xs, npr)?;
                        infer_outputs.push(mask.id);
                        proto = Some((mask, feat, npr));
                    }
                    let infer_end = b.steps.len();
                    let mut many = b.detect(xs, &head, false)?;
                    let flow = if task == Task::Pose {
                        b.sigma(&mut one, kpt[0], true)?;
                        b.sigma(&mut many, kpt[0], false)?;
                        Some(Flow::new(seed)?)
                    } else {
                        None
                    };
                    let mut train_outputs = one.outputs.map(|v| v.id).to_vec();
                    train_outputs.extend(many.outputs.map(|v| v.id));
                    if let Some((mask, feat, npr)) = proto {
                        let aux = b.classifier("model.23.proto.semseg", feat, npr, nc, 2)?;
                        train_outputs.extend([mask.id, aux.id]);
                    }
                    let mut model = Self {
                        scale,
                        nc,
                        task,
                        keypoint_shape: kpt,
                        training: false,
                        steps: b.steps,
                        info,
                        flow,
                        infer_end,
                        train_outputs,
                        infer_outputs,
                    };
                    model.eval();
                    // Ultralytics initializes both heads with independent copies of identical weights.
                    let params: BTreeMap<_, _> = model.named_parameters().into_iter().collect();
                    for (name, dest) in &params {
                        if name.contains(".one2one_") {
                            dest.assign_tensor(&params[&name.replace(".one2one_", ".")])?;
                        }
                    }
                    return Ok(model);
                }
                _ => bail!("unsupported layer {module}"),
            };
            info.push(LayerInfo {
                from,
                repeats: n,
                module,
                channels: y.c,
            });
            out.push(y);
            prev = y;
        }
        bail!("missing Detect layer")
    }
}
