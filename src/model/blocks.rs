//! Lower YOLO26 blocks to a feed-forward list of XiyiML operations.
use super::{Layer, Op, Step, Value};
use crate::Task;
use xiyiml::{
    DType, Result,
    nn::{BatchNorm2d, Conv2d, Conv2dConfig, Module},
    random::Rng,
};

pub(super) struct Builder {
    rng: Rng,
    pub steps: Vec<Step>,
}

impl Builder {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: Rng::new(seed),
            steps: Vec::new(),
        }
    }

    fn push(&mut self, inputs: &[Value], op: Op, c: usize) -> Value {
        self.steps.push(Step {
            inputs: inputs.iter().map(|v| v.id).collect(),
            op,
        });
        Value {
            id: self.steps.len(),
            c,
        }
    }
    pub fn cat(&mut self, xs: &[Value]) -> Value {
        self.push(xs, Op::Cat, xs.iter().map(|x| x.c).sum())
    }
    fn add(&mut self, x: Value, y: Value) -> Value {
        debug_assert_eq!(x.c, y.c);
        self.push(&[x, y], Op::Add, x.c)
    }
    pub fn up(&mut self, x: Value) -> Value {
        self.push(&[x], Op::Up, x.c)
    }
    fn halves(&mut self, x: Value) -> [Value; 2] {
        [0, x.c / 2].map(|start| self.push(&[x], Op::Half(start), x.c / 2))
    }
    fn layer(
        &mut self,
        path: &str,
        x: Value,
        config: Conv2dConfig,
        act: bool,
        bias: Option<f64>,
    ) -> Result<Value> {
        let c = config.out_channels;
        let conv = Conv2d::new(config, &mut self.rng)?;
        conv.to_dtype(DType::F32)?;
        let bn = if let Some(b) = bias {
            conv.bias.as_ref().unwrap().assign(&vec![b; c])?;
            None
        } else {
            let bn = BatchNorm2d::new(c, 1e-3, 0.03)?;
            bn.to_dtype(DType::F32)?;
            Some(bn)
        };
        let layer = Layer {
            path: path.to_owned(),
            conv,
            bn,
            act,
        };
        Ok(self.push(&[x], Op::Conv(Box::new(layer)), c))
    }
    pub fn conv(
        &mut self,
        path: &str,
        x: Value,
        c: usize,
        k: usize,
        stride: usize,
        act: bool,
    ) -> Result<Value> {
        self.layer(
            path,
            x,
            Conv2dConfig {
                in_channels: x.c,
                out_channels: c,
                kernel_size: [k; 2],
                padding: [k / 2; 2],
                stride: [stride; 2],
                bias: false,
                ..Default::default()
            },
            act,
            None,
        )
    }
    fn dw(&mut self, path: &str, x: Value, act: bool) -> Result<Value> {
        self.layer(
            path,
            x,
            Conv2dConfig {
                in_channels: x.c,
                out_channels: x.c,
                groups: x.c,
                padding: [1; 2],
                bias: false,
                ..Default::default()
            },
            act,
            None,
        )
    }
    fn output(&mut self, path: &str, x: Value, c: usize, bias: f64) -> Result<Value> {
        self.layer(
            path,
            x,
            Conv2dConfig {
                in_channels: x.c,
                out_channels: c,
                kernel_size: [1; 2],
                ..Default::default()
            },
            false,
            Some(bias),
        )
    }
    fn bottleneck(&mut self, p: &str, x: Value, h: usize) -> Result<Value> {
        let y = self.conv(&format!("{p}.cv1"), x, h, 3, 1, true)?;
        let y = self.conv(&format!("{p}.cv2"), y, x.c, 3, 1, true)?;
        Ok(self.add(x, y))
    }
    fn c3k(&mut self, p: &str, x: Value) -> Result<Value> {
        let h = x.c / 2;
        let mut a = self.conv(&format!("{p}.cv1"), x, h, 1, 1, true)?;
        let b = self.conv(&format!("{p}.cv2"), x, h, 1, 1, true)?;
        for i in 0..2 {
            a = self.bottleneck(&format!("{p}.m.{i}"), a, h)?;
        }
        let y = self.cat(&[a, b]);
        self.conv(&format!("{p}.cv3"), y, x.c, 1, 1, true)
    }
    pub fn c3k2(
        &mut self,
        p: &str,
        x: Value,
        c: usize,
        n: usize,
        expansion: f64,
        kind: Inner,
    ) -> Result<Value> {
        let h = (c as f64 * expansion) as usize;
        let v = self.conv(&format!("{p}.cv1"), x, h * 2, 1, 1, true)?;
        let mut parts = self.halves(v).to_vec();
        for i in 0..n {
            let m = format!("{p}.m.{i}");
            let z = *parts.last().unwrap();
            parts.push(match kind {
                Inner::Bottleneck => self.bottleneck(&m, z, h / 2)?,
                Inner::C3k => self.c3k(&m, z)?,
                Inner::Attention => {
                    let z = self.bottleneck(&format!("{m}.0"), z, h / 2)?;
                    self.psa(&format!("{m}.1"), z)?
                }
            });
        }
        let y = self.cat(&parts);
        self.conv(&format!("{p}.cv2"), y, c, 1, 1, true)
    }
    pub fn sppf(&mut self, p: &str, x: Value) -> Result<Value> {
        let mut y = self.conv(&format!("{p}.cv1"), x, x.c / 2, 1, 1, false)?;
        let mut parts = vec![y];
        for _ in 0..3 {
            y = self.push(&[y], Op::Pool, y.c);
            parts.push(y);
        }
        let y = self.cat(&parts);
        let y = self.conv(&format!("{p}.cv2"), y, x.c, 1, 1, true)?;
        Ok(self.add(x, y))
    }
    fn psa(&mut self, p: &str, x: Value) -> Result<Value> {
        // Q and K each occupy half a head. V also feeds the local position encoder.
        let c = x.c;
        let qkv = self.conv(&format!("{p}.attn.qkv"), x, c * 2, 1, 1, false)?;
        let v = self.push(&[qkv], Op::Values, c);
        let pos = self.dw(&format!("{p}.attn.pe"), v, false)?;
        let a = self.push(&[qkv, v], Op::Attention, c);
        let a = self.add(a, pos);
        let a = self.conv(&format!("{p}.attn.proj"), a, c, 1, 1, false)?;
        let a = self.add(x, a);
        let b = self.conv(&format!("{p}.ffn.0"), a, 2 * c, 1, 1, true)?;
        let b = self.conv(&format!("{p}.ffn.1"), b, c, 1, 1, false)?;
        Ok(self.add(a, b))
    }
    pub fn c2psa(&mut self, p: &str, x: Value, n: usize) -> Result<Value> {
        let y = self.conv(&format!("{p}.cv1"), x, x.c, 1, 1, true)?;
        let [a, mut b] = self.halves(y);
        for i in 0..n {
            b = self.psa(&format!("{p}.m.{i}"), b)?;
        }
        let y = self.cat(&[a, b]);
        self.conv(&format!("{p}.cv2"), y, x.c, 1, 1, true)
    }
    pub fn prototype(&mut self, features: [Value; 3], npr: usize) -> Result<(Value, Value)> {
        let p = "model.23.proto";
        let mut feat = features[0];
        for (i, x) in features.into_iter().skip(1).enumerate() {
            let mut side = self.conv(&format!("{p}.feat_refine.{i}"), x, feat.c, 1, 1, true)?;
            for _ in 0..=i {
                side = self.up(side);
            }
            feat = self.add(feat, side);
        }
        let x = self.conv(&format!("{p}.feat_fuse"), feat, npr, 3, 1, true)?;
        let x = self.conv(&format!("{p}.cv1"), x, npr, 3, 1, true)?;
        let mut cfg = xiyiml::nn::ConvNdConfig::new(npr, npr, [2, 2]);
        cfg.stride = vec![2, 2];
        let up = xiyiml::nn::ConvTranspose2d::new(cfg, &mut self.rng)?;
        up.to_dtype(DType::F32)?;
        let x = self.push(&[x], Op::Transpose(Box::new(up)), npr);
        let x = self.conv(&format!("{p}.cv2"), x, npr, 3, 1, true)?;
        Ok((self.conv(&format!("{p}.cv3"), x, 32, 1, 1, true)?, feat))
    }

    pub fn classifier(
        &mut self,
        p: &str,
        x: Value,
        c: usize,
        nc: usize,
        depth: usize,
    ) -> Result<Value> {
        let mut z = x;
        for j in 0..depth {
            z = self.conv(&format!("{p}.{j}"), z, c, 3, 1, true)?;
        }
        self.output(&format!("{p}.{depth}"), z, nc, 0.)
    }
    pub fn detect(&mut self, features: [Value; 3], head: &Head, one: bool) -> Result<Branch> {
        let p = "model.23";
        let Head {
            nc,
            c3,
            task,
            kpt: [k, d],
        } = *head;
        let mut hidden = features;
        let c4 = (features[0].c / 4).max(match task {
            Task::Segment => 32,
            Task::Pose => k * (d + 2),
            _ => 1,
        });
        let c2 = (features[0].c / 4).max(16);
        let prefix = if one { "one2one_" } else { "" };
        let mut outputs = features;
        for (i, x) in features.into_iter().enumerate() {
            let x = if one {
                self.push(&[x], Op::Detach, x.c)
            } else {
                x
            };
            let reg = format!("{p}.{prefix}cv2.{i}");
            let cls = format!("{p}.{prefix}cv3.{i}");
            let y = self.conv(&format!("{reg}.0"), x, c2, 3, 1, true)?;
            let y = self.conv(&format!("{reg}.1"), y, c2, 3, 1, true)?;
            let y = self.output(&format!("{reg}.2"), y, 4, 2.)?;
            let mut z = x;
            for j in 0..2 {
                z = self.dw(&format!("{cls}.{j}.0"), z, true)?;
                z = self.conv(&format!("{cls}.{j}.1"), z, c3, 1, 1, true)?;
            }
            let side = (640 / (8 << i)) as f64;
            let z = self.output(
                &format!("{cls}.2"),
                z,
                nc,
                (5. / nc as f64 / side.powi(2)).ln(),
            )?;
            outputs[i] = if task == Task::Detect {
                self.cat(&[y, z])
            } else {
                let path = format!("{p}.{prefix}cv4.{i}");
                let extra = if task == Task::Pose {
                    let a = self.conv(&format!("{path}.0"), x, c4, 3, 1, true)?;
                    hidden[i] = self.conv(&format!("{path}.1"), a, c4, 3, 1, true)?;
                    self.output(&format!("{p}.{prefix}cv4_kpts.{i}"), hidden[i], k * d, 0.)?
                } else {
                    self.classifier(&path, x, c4, task.extras([k, d]), 2)?
                };
                self.cat(&[y, z, extra])
            };
        }
        Ok(Branch { outputs, hidden })
    }

    pub fn sigma(&mut self, branch: &mut Branch, k: usize, one: bool) -> Result<()> {
        let prefix = if one { "one2one_" } else { "" };
        for i in 0..3 {
            let t = self.output(
                &format!("model.23.{prefix}cv4_sigma.{i}"),
                branch.hidden[i],
                k * 2,
                0.,
            )?;
            branch.outputs[i] = self.cat(&[branch.outputs[i], t]);
        }
        Ok(())
    }
}

pub(super) struct Branch {
    pub outputs: [Value; 3],
    hidden: [Value; 3],
}
pub(super) struct Head {
    pub nc: usize,
    pub c3: usize,
    pub task: Task,
    pub kpt: [usize; 2],
}

pub(super) enum Inner {
    Bottleneck,
    C3k,
    Attention,
}
