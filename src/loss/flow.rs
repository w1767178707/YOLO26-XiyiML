//! RealNVP density on 2D residuals used by Pose26 during training.
use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module},
    random::Rng,
};

const PREFIX: &str = "model.23.flow_model";
type Network = [Linear; 3];

/// Six alternating affine coupling transformations. One shared flow trains
/// against residuals from both heads. The model has no flow at deployment.
#[derive(Debug)]
pub struct Flow {
    layers: Vec<(Network, Network)>,
    mask: Tensor,
    // Compatibility buffers for checkpoints before the closed-form Gaussian.
    loc: Tensor,
    cov: Tensor,
}

fn network(rng: &mut Rng) -> Result<Network> {
    let mut layer = |input, output| -> Result<Linear> {
        let m = Linear::new(input, output, true, rng)?;
        m.to_dtype(DType::F32)?;
        let limit = 0.01 * (6. / (input + output) as f64).sqrt();
        let w: Vec<_> = (0..input * output)
            .map(|_| (2. * rng.uniform() - 1.) * limit)
            .collect();
        m.weight.assign(&w)?;
        Ok(m)
    };
    Ok([layer(2, 64)?, layer(64, 64)?, layer(64, 2)?])
}
fn mlp(layers: &Network, x: &Tensor) -> Result<Tensor> {
    let h = layers[0].forward(x)?.silu()?;
    layers[2].forward(&layers[1].forward(&h)?.silu()?)
}
impl Flow {
    pub fn new(seed: u64) -> anyhow::Result<Self> {
        let mut rng = Rng::new(seed);
        let layers = (0..6)
            .map(|_| Ok((network(&mut rng)?, network(&mut rng)?)))
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            mask: Tensor::from_f32_values([0., 1., 1., 0.].repeat(3), vec![6, 2])?,
            loc: Tensor::full(&[2], 0., DType::F32)?,
            cov: Tensor::from_f32_values(vec![1., 0., 0., 1.], vec![2, 2])?,
        })
    }

    pub fn log_prob(&self, error: &Tensor) -> Result<Tensor> {
        let shape = error.shape();
        if shape.len() != 2 || shape[1] != 2 || shape[0] == 0 {
            return Err(xiyiml::Error::InvalidShape(
                "expected nonempty [N,2] pose residuals".into(),
            ));
        }
        let mut log_det = Tensor::full(&[shape[0]], 0., DType::F32)?;
        let mut z = error.to_dtype(DType::F32)?;
        for (i, (s, t)) in self.layers.iter().enumerate().rev() {
            let mask = self.mask.select(0, i as isize)?;
            let complement = mask.neg()?.add_scalar(1.)?;
            let frozen = z.mul(&mask)?;
            let scale = mlp(s, &frozen)?.tanh()?.mul(&complement)?;
            let shift = mlp(t, &frozen)?.mul(&complement)?;
            z = z
                .sub(&shift)?
                .mul(&scale.neg()?.exp()?)?
                .mul(&complement)?
                .add(&frozen)?;
            log_det = log_det.sub(&scale.sum_axis(1, false)?)?;
        }
        z.square()?
            .sum_axis(1, false)?
            .scale(-0.5)?
            .add_scalar(-std::f64::consts::TAU.ln())?
            .add(&log_det)
    }
    pub(super) fn zero(&self) -> Result<Tensor> {
        let zeros = self
            .parameters()
            .into_iter()
            .map(|v| v.select(0, 0)?.sum())
            .collect::<Result<Vec<_>>>()?;
        Tensor::stack(&zeros, 0)?.sum()?.scale(0.)
    }
}

impl Module for Flow {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.log_prob(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, v)| v)
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut all = Vec::new();
        for (i, (s, t)) in self.layers.iter().enumerate() {
            for (label, net) in [("s", s), ("t", t)] {
                for (j, layer) in net.iter().enumerate() {
                    for (name, param) in layer.named_parameters() {
                        all.push((format!("{PREFIX}.{label}.{i}.{}.{name}", j * 2), param));
                    }
                }
            }
        }
        all
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        [("loc", &self.loc), ("cov", &self.cov), ("mask", &self.mask)]
            .into_iter()
            .map(|(k, v)| (format!("{PREFIX}.{k}"), v.clone()))
            .collect()
    }
}
