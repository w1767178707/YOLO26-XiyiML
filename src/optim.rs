//! YOLO26 parameter grouping and MuSGD on top of XiyiML's dense optimizers.
//! The Muon correction precedes Nesterov SGD, so coupled weight decay sees
//! the corrected parameters and does not enter the orthogonalization.

#[cfg(feature = "gpu")]
pub mod device;

use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, HashSet};
use xiyiml::{
    DType, Tensor, cpu, no_grad,
    optim::{
        Adam, AdamConfig, Optimizer as Engine, ParameterGroup, Sgd, SgdConfig, clip_grad_norm,
    },
};

#[derive(
    clap::ValueEnum, serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq,
)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    #[value(name = "musgd")]
    MuSgd,
    #[value(name = "sgd")]
    Sgd,
    #[value(name = "adamw")]
    AdamW,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Group {
    bias: bool,
    decay: bool,
    boosted: bool,
}

impl Group {
    fn for_parameter(name: &str, kind: Kind) -> Self {
        let bias = name.contains("bias");
        let bn = name.split('.').any(|part| part == "bn");
        let head = name.strip_prefix("model.23.");
        let boosted = kind == Kind::MuSgd
            && (head.is_some_and(|s| {
                s.starts_with("cv3.")
                    || s.starts_with("one2one_cv3.")
                    || s.starts_with("proto.semseg.")
            }) || name.starts_with("model.17."));
        Self {
            bias,
            decay: !bias && !bn && !name.contains("logit_scale"),
            boosted,
        }
    }

    fn rate(self, base: f64, bias_offset: f64) -> f64 {
        base * if self.boosted { 3. } else { 1. } + if self.bias { bias_offset } else { 0. }
    }
}

#[derive(Debug)]
pub struct Optimizer {
    kind: Kind,
    decay: f64,
    groups: Vec<Group>,
    names: Vec<String>,
    engine: Box<dyn Engine>,
    // Separate exponential moment for the Muon component of matrix/conv weights.
    muon: BTreeMap<usize, Vec<f64>>,
}

impl Optimizer {
    pub fn new(params: Vec<(String, Tensor)>, kind: Kind, decay: f64) -> Result<Self> {
        ensure!(decay.is_finite() && decay >= 0., "invalid weight decay");
        let mut seen = HashSet::new();
        let mut buckets = BTreeMap::<Group, BTreeMap<String, Tensor>>::new();
        for (name, p) in params {
            if !p.requires_grad() {
                continue;
            }
            ensure!(
                p.numel() > 0 && seen.insert(p.id()),
                "empty or repeated parameter {name}"
            );
            let group = Group::for_parameter(&name, kind);
            let bucket = buckets.entry(group).or_default();
            ensure!(bucket.insert(name, p).is_none(), "duplicate parameter name");
        }
        ensure!(!buckets.is_empty(), "no trainable parameters");
        let mut groups = Vec::new();
        let mut settings = Vec::new();
        let mut names = Vec::new();
        let mut muon = BTreeMap::new();
        for (group, params) in buckets {
            let mut variables = Vec::new();
            for (name, p) in params {
                if kind == Kind::MuSgd && matches!(p.ndim(), 2 | 4) {
                    muon.insert(names.len(), vec![0.; p.numel()]);
                }
                names.push(name);
                variables.push(p);
            }
            settings.push(ParameterGroup::new(
                variables,
                0.,
                if group.decay { decay } else { 0. },
            )?);
            groups.push(group);
        }
        let engine: Box<dyn Engine> = match kind {
            Kind::AdamW => Box::new(Adam::with_groups(
                settings,
                AdamConfig {
                    decoupled_weight_decay: true,
                    ..Default::default()
                },
            )?),
            Kind::Sgd | Kind::MuSgd => Box::new(Sgd::with_groups(
                settings,
                SgdConfig {
                    momentum: 0.9,
                    nesterov: true,
                    ..Default::default()
                },
            )?),
        };
        Ok(Self {
            kind,
            decay,
            groups,
            names,
            engine,
            muon,
        })
    }

    /// Clip the global L2 norm at 10, update trainable leaves and clear gradients.
    /// AdamW uses momentum as beta1, with beta2=0.999 and epsilon=1e-8.
    pub fn step(&mut self, lr: f64, momentum: f64) -> Result<()> {
        self.step_with_bias(lr, momentum, 0.)
    }

    /// During warmup, supply the common ramped learning rate and the remaining
    /// additive bias term, `warmup_bias_lr * (1 - progress)`.
    pub fn step_with_bias(&mut self, lr: f64, momentum: f64, bias_offset: f64) -> Result<()> {
        ensure!(
            lr.is_finite() && lr >= 0. && bias_offset.is_finite() && bias_offset >= 0.,
            "invalid learning rate or warmup bias"
        );
        let rates: Vec<_> = self
            .groups
            .iter()
            .map(|g| g.rate(lr, bias_offset))
            .collect();
        self.engine
            .apply_group_hyperparameters(&rates, Some(&vec![momentum; rates.len()]))?;
        clip_grad_norm(self.engine.parameters(), 10., 2., true)?;
        no_grad(|| -> Result<()> {
            for (&i, velocity) in &mut self.muon {
                let p = &self.engine.parameters()[i];
                let Some(mut g) = p.grad() else { continue };
                for (v, x) in velocity.iter_mut().zip(&mut g) {
                    *v = momentum * *v + (1. - momentum) * *x;
                    *x = momentum * *v + (1. - momentum) * *x;
                }
                let group = Group::for_parameter(&self.names[i], self.kind);
                let rate = 0.2 * group.rate(lr, bias_offset);
                if rate == 0. || g.iter().all(|&v| v == 0.) {
                    continue;
                }
                let shape = p.shape();
                // Scale by the *original* final axes. A 3x3 kernel has factor 1
                // even for a tall flattened depthwise matrix.
                let last = shape.len() - 1;
                let ratio = shape[last - 1] as f64 / shape[last] as f64;
                let delta = newton_schulz(g, shape[0])?;
                let alpha = rate * ratio.max(1.).sqrt();
                let mut value = p.data();
                for (x, d) in value.iter_mut().zip(delta.data()) {
                    *x -= alpha * d;
                }
                p.assign(&value)?;
            }
            self.engine.step()?;
            self.engine.zero_grad();
            Ok(())
        })
    }

    /// Portable SafeTensors entries. Counters follow the canonical parameter
    /// order (group then name). The training loop supplies lr and momentum.
    pub fn state(&self) -> Result<BTreeMap<String, Tensor>> {
        let mut map = BTreeMap::new();
        let mut s = self.engine.state_dict();
        let steps = std::iter::once(s.step)
            .chain(s.parameter_steps)
            .map(i64::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        map.insert(
            format!("optim.{:?}.steps", self.kind),
            Tensor::from_i64(steps, [self.names.len() + 1])?,
        );
        map.insert("optim.decay".into(), Tensor::scalar(self.decay));
        for (i, name) in self.names.iter().enumerate() {
            let p = &self.engine.parameters()[i];
            let mut first = std::mem::take(&mut s.first_moments[i]);
            if first.is_empty() {
                first.resize(p.numel(), 0.);
            }
            map.insert(
                format!("optim.first.{name}"),
                Tensor::new(first, p.shape())?,
            );
            if self.kind == Kind::AdamW {
                let second = std::mem::take(&mut s.second_moments[i]);
                map.insert(
                    format!("optim.second.{name}"),
                    Tensor::new(second, p.shape())?,
                );
            }
            if let Some(mu) = self.muon.get(&i) {
                map.insert(
                    format!("optim.muon.{name}"),
                    Tensor::new(mu.clone(), p.shape())?,
                );
            }
        }
        Ok(map)
    }

    /// Read optimizer entries from a possibly larger checkpoint. Validate all
    /// arrays and counters before changing live momentum buffers.
    pub fn restore(&mut self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        let get = |k: &str| {
            state
                .get(k)
                .with_context(|| format!("missing {k} in checkpoint"))
        };
        ensure!(
            get("optim.decay")?.item()? == self.decay,
            "optimizer weight decay mismatch"
        );
        let steps = get(&format!("optim.{:?}.steps", self.kind))?.data_i64()?;
        ensure!(
            steps.len() == self.names.len() + 1 && steps.iter().all(|&n| n >= 0 && n <= steps[0]),
            "invalid optimizer counters"
        );
        let mut s = self.engine.state_dict();
        s.step = steps[0] as u64;
        let mut muon = BTreeMap::new();
        for (i, name) in self.names.iter().enumerate() {
            let read = |key: &str| -> Result<_> {
                let t = get(&format!("optim.{key}.{name}"))?;
                ensure!(
                    t.dtype() == DType::F64 && t.shape() == self.engine.parameters()[i].shape(),
                    "invalid optimizer {key} tensor for {name}"
                );
                let data = t.data();
                ensure!(
                    data.iter().all(|v| v.is_finite()),
                    "non-finite optimizer {key} for {name}"
                );
                Ok(data)
            };
            s.parameter_steps[i] = steps[i + 1] as u64;
            s.first_moments[i] = read("first")?;
            // SafeTensors uses a full zero tensor for a missing velocity.
            // XiyiML distinguishes this from an initialized SGD buffer.
            if self.kind != Kind::AdamW && steps[i + 1] == 0 {
                ensure!(
                    s.first_moments[i].iter().all(|&v| v == 0.),
                    "nonzero initial SGD momentum for {name}"
                );
                s.first_moments[i].clear();
            }
            if self.kind == Kind::AdamW {
                s.second_moments[i] = read("second")?;
            }
            if self.muon.contains_key(&i) {
                muon.insert(i, read("muon")?);
            }
        }
        self.engine.load_state_dict(&s)?;
        self.muon = muon;
        Ok(())
    }
}

/// Five quintic Newton-Schulz iterations. Packed F32 matmul accumulates
/// products of BF16 inputs. Round each result as in MuSGD's BF16 baddbmm.
fn newton_schulz(update: Vec<f64>, rows: usize) -> Result<Tensor> {
    let cols = update.len() / rows;
    let rounded = |t: Tensor| t.to_dtype(DType::BF16)?.to_dtype(DType::F32);
    let mut x = Tensor::new_with_dtype(update, [rows, cols], DType::BF16)?.to_dtype(DType::F32)?;
    let norm = x
        .square()?
        .sum()?
        .sqrt()?
        .to_dtype(DType::BF16)?
        .add_scalar(1e-7)?;
    x = rounded(x.div(&norm.to_dtype(DType::F32)?)?)?;
    if rows > cols {
        x = x.transpose(0, 1)?;
    }
    cpu::with_matmul_precision(cpu::MatmulPrecision::Float32, || -> Result<()> {
        for _ in 0..5 {
            let a = rounded(x.matmul(&x.transpose(0, 1)?)?)?;
            let b = rounded(a.scale(-4.775)?.add(&a.matmul(&a)?.scale(2.0315)?)?)?;
            x = rounded(x.scale(3.4445)?.add(&b.matmul(&x)?)?)?;
        }
        Ok(())
    })?;
    if rows > cols {
        x = x.transpose(0, 1)?;
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_order_and_shape_scaling() -> Result<()> {
        // A unit rank-one direction gives 0.6875 after five BF16 iterations.
        for (shape, ratio) in [(vec![4, 1, 1, 1], 1.), (vec![4, 1], 2.)] {
            let p = Tensor::parameter(vec![2.; 4], shape)?;
            let mut opt = Optimizer::new(
                vec![("model.0.conv.weight".into(), p.clone())],
                Kind::MuSgd,
                0.1,
            )?;
            p.set_grad(vec![1., 0., 0., 0.])?;
            opt.step(0.1, 0.9)?;
            let intermediate = 2. - 0.2 * 0.1 * 0.6875 * ratio;
            let expected = intermediate - 0.1 * 1.9 * (1. + 0.1 * intermediate);
            assert!((p.data()[0] - expected).abs() < 1e-9);
            assert!((p.data()[1] - 1.962).abs() < 1e-9);
            assert!(p.grad().is_none());
        }
        Ok(())
    }

    #[test]
    fn head_boost_and_bias_warmup_exclude_backbone_cv3() -> Result<()> {
        let cases = [
            ("model.23.cv3.1.2.bias", 0.05),
            ("model.23.one2one_cv3.2.0.1.bn.weight", 0.03),
            ("model.23.cv2.0.2.bias", 0.03),
            ("model.13.m.0.cv3.bn.weight", 0.01),
        ];
        let mut params = Vec::new();
        for (name, _) in cases {
            let p = Tensor::parameter(vec![2.], [1])?;
            p.set_grad(vec![1.])?;
            params.push((name.to_owned(), p));
        }
        let mut opt = Optimizer::new(params.clone(), Kind::MuSgd, 0.4)?;
        opt.step_with_bias(0.01, 0.8, 0.02)?;
        for ((_, p), (_, rate)) in params.iter().zip(cases) {
            assert!((p.item()? - (2. - 1.8 * rate)).abs() < 1e-9);
        }
        Ok(())
    }

    #[test]
    fn clipping_is_global_and_adamw_decay_is_decoupled() -> Result<()> {
        let a = Tensor::parameter(vec![0.], [1])?;
        let b = Tensor::parameter(vec![0.], [1])?;
        let params = vec![("a.weight".into(), a.clone()), ("b.bias".into(), b.clone())];
        let mut opt = Optimizer::new(params.clone(), Kind::Sgd, 0.)?;
        a.set_grad(vec![30.])?;
        b.set_grad(vec![40.])?;
        opt.step(1., 0.5)?;
        assert!((a.item()? + 9.).abs() < 1e-6);
        assert!((b.item()? + 12.).abs() < 1e-6);
        let mut adam = Optimizer::new(params, Kind::AdamW, 0.5)?;
        let before = [a.item()?, b.item()?];
        a.set_grad(vec![0.])?;
        b.set_grad(vec![0.])?;
        adam.step(0.1, 0.9)?;
        assert!((a.item()? - before[0] * 0.95).abs() < 1e-9);
        assert_eq!(b.item()?, before[1]);
        Ok(())
    }

    #[test]
    fn sgd_checkpoint_before_first_gradient() -> Result<()> {
        for kind in [Kind::Sgd, Kind::MuSgd] {
            let p = Tensor::parameter(vec![1.], [1])?;
            let mut opt = Optimizer::new(vec![("m.weight".into(), p.clone())], kind, 0.)?;
            let state = opt.state()?;
            opt.restore(&state)?;
            let mut invalid = state;
            invalid.insert("optim.first.m.weight".into(), Tensor::new(vec![1.], [1])?);
            assert!(opt.restore(&invalid).is_err());
            p.set_grad(vec![1.])?;
            opt.step(0.1, 0.9)?;
            assert!((p.item()? - 0.81).abs() < 1e-9);
        }
        Ok(())
    }

    #[test]
    fn checkpoint_continuation_matches_uninterrupted_training() -> Result<()> {
        for kind in [Kind::MuSgd, Kind::Sgd, Kind::AdamW] {
            let build =
                |p: &Tensor| Optimizer::new(vec![("m.weight".into(), p.clone())], kind, 0.01);
            let p = Tensor::parameter(vec![1., -1., 0.5, 2.], [2, 2])?;
            let mut original = build(&p)?;
            p.set_grad(vec![1., -2., 3., 4.])?;
            original.step(0.1, 0.9)?;
            let state = original.state()?;
            let q = Tensor::parameter(p.data(), p.shape())?;
            let mut resumed = build(&q)?;
            let mut invalid = state.clone();
            invalid.remove("optim.first.m.weight");
            assert!(resumed.restore(&invalid).is_err());
            resumed.restore(&state)?;
            for v in [&p, &q] {
                v.set_grad(vec![0.5, 1., -0.5, -1.])?;
            }
            original.step(0.01, 0.9)?;
            resumed.step(0.01, 0.9)?;
            assert_eq!(p.data(), q.data());
        }
        Ok(())
    }
}
