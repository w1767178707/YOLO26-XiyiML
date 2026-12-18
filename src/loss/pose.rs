//! OKS-based assignment, keypoint localization/visibility and residual likelihood.
use super::{Anchor, EPS, Flow, Positive, Target};
use crate::data::Label;
use anyhow::{Result, ensure};
use xiyiml::{Tensor, loss::binary_cross_entropy_with_logits};

const OKS: [f64; 17] = [
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107,
    0.087, 0.087, 0.089, 0.089,
];
const RLE_WEIGHT: [f64; 17] = [
    1., 1., 1., 1., 1., 1., 1., 1.2, 1.2, 1.5, 1.5, 1., 1., 1.2, 1.2, 1.5, 1.5,
];

pub(super) struct Pose<'a> {
    pub labels: &'a [Label],
    pub shape: [usize; 2],
    pub flow: &'a Flow,
}

fn area(t: &Target) -> f64 {
    let [x1, y1, x2, y2] = t.xyxy.map(f64::from);
    (x2 - x1) * (y2 - y1)
}
impl Pose<'_> {
    pub fn check(&self) -> Result<()> {
        let [k, d] = self.shape;
        ensure!(
            k > 0 && matches!(d, 2 | 3),
            "invalid keypoint shape [{k},{d}]"
        );
        for label in self.labels {
            ensure!(
                label.keypoints.len() == k
                    && label
                        .keypoints
                        .iter()
                        .all(|p| p.iter().all(|v| v.is_finite()) && p[2] >= 0.),
                "invalid pose keypoints, expected {k} finite pixel keypoints"
            );
        }
        Ok(())
    }
    fn sigma(&self, i: usize) -> f64 {
        if self.shape == [17, 3] {
            OKS[i]
        } else {
            1. / self.shape[0] as f64
        }
    }
    /// FCOS-style stride gate with ungated fallback for thin or small GTs.
    pub fn gate(&self, gt: usize, rows: &mut Vec<usize>, points: &[Anchor]) {
        let side = area(&self.labels[gt].target).sqrt();
        let fits = |&r: &usize| {
            let s = points[r % points.len()].stride;
            (side >= 2. * s || s == 8.) && (side <= 12. * s || s == 32.)
        };
        if rows.iter().any(fits) {
            rows.retain(fits);
        }
    }
    /// Visible GTs rank by keypoint quality, unannotated GTs fall back to box quality.
    pub fn overlap(&self, gt: usize, p: &[f64], anchor: Anchor) -> Option<f64> {
        let obj = &self.labels[gt];
        let area = area(&obj.target) * 0.53 + EPS;
        let mut sum = 0.;
        let mut visible = 0;
        for (i, &[x, y, v]) in obj.keypoints.iter().enumerate() {
            if v == 0. {
                continue;
            }
            let d = self.shape[1] * i;
            let dx = anchor.x + anchor.stride * p[d] - x as f64;
            let dy = anchor.y + anchor.stride * p[d + 1] - y as f64;
            sum += (-(dx * dx + dy * dy) / (8. * self.sigma(i).powi(2) * area)).exp();
            visible += 1;
        }
        (visible > 0).then(|| sum / visible as f64)
    }

    /// Positive rows have [K * D keypoint logits, K * 2 log-scales].
    pub fn loss(
        &self,
        extra: &Tensor,
        positives: &[Positive],
        points: &[Anchor],
    ) -> Result<Tensor> {
        let [k, d] = self.shape;
        let n = positives.len() * k;
        if n == 0 {
            return Ok(extra.sum()?.scale(0.)?.add(&self.flow.zero()?)?);
        }
        let positions = extra.narrow(1, 0, k * d)?.reshape(&[n, d])?;
        let raw_sigma = extra.narrow(1, k * d, k * 2)?.reshape(&[n, 2])?;
        let mut offsets = Vec::with_capacity(n * 2);
        let mut valid = Vec::with_capacity(n);
        let mut scales = Vec::with_capacity(n);
        let mut vis = Vec::with_capacity(n);
        let mut normalization = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        for positive in positives {
            let Anchor { x, y, stride } = points[positive.row % points.len()];
            let label = &self.labels[positive.target];
            let a = area(&label.target) / stride.powi(2) + EPS;
            let count = label.keypoints.iter().filter(|p| p[2] != 0.).count();
            for (j, &[u, v, w]) in label.keypoints.iter().enumerate() {
                offsets.extend([(x - u as f64) / stride, (y - v as f64) / stride]);
                scales.push(-1. / (8. * a * self.sigma(j).powi(2)));
                if w != 0. {
                    valid.push(vis.len());
                    vis.push(1.);
                    normalization.push(1. / (count as f64 + EPS));
                    weights.push(if self.shape == [17, 3] {
                        RLE_WEIGHT[j]
                    } else {
                        1.
                    });
                } else {
                    vis.push(0.);
                    normalization.push(0.);
                }
            }
        }
        let dtype = extra.dtype();
        let col = |data| Tensor::new_with_dtype(data, [n], dtype);
        let residual =
            positions
                .narrow(1, 0, 2)?
                .add(&Tensor::new_with_dtype(offsets, [n, 2], dtype)?)?;
        let oks = residual
            .square()?
            .sum_axis(1, false)?
            .mul(&col(scales)?)?
            .exp()?;
        let mut loss = oks
            .neg()?
            .add_scalar(1.)?
            .mul(&col(normalization)?)?
            .sum()?
            .scale(12. / positives.len() as f64)?;
        if d == 3 {
            let visibility =
                binary_cross_entropy_with_logits(&positions.select(1, 2)?, &col(vis)?)?;
            loss = loss.add(&visibility)?;
        }
        if valid.is_empty() {
            return Ok(loss
                .add(&raw_sigma.sum()?.scale(0.)?)?
                .add(&self.flow.zero()?)?);
        }
        let sigma = raw_sigma
            .gather_rows(&valid)?
            .sigmoid()?
            .clamp(f32::MIN_POSITIVE as f64, f64::INFINITY)?;
        let error = residual
            .gather_rows(&valid)?
            .div(&sigma.add_scalar(EPS)?)?
            .clamp(-100., 100.)?;
        let log_phi = self.flow.log_prob(&error)?.unsqueeze(1)?;
        // log(sigma) - log(phi) + log(2*sigma) + |error|, weighted per joint.
        let rle = sigma
            .log()?
            .scale(2.)?
            .add_scalar(std::f64::consts::LN_2)?
            .sub(&log_phi)?
            .add(&error.abs()?)?
            .mul(&Tensor::new_with_dtype(weights, [valid.len(), 1], dtype)?)?
            .sum()?
            .scale(1. / valid.len() as f64)?
            .clamp(0., f64::INFINITY)?;
        Ok(loss.add(&rle)?)
    }
}
