//! Rotated TAL and differentiable ProbIoU in the coordinate frame of each OBB.
use super::{Anchor, EPS, Positive};
use crate::data::Label;
use anyhow::Result;
use xiyiml::Tensor;

pub(super) fn contains(obb: [f32; 5], anchor: Anchor) -> bool {
    let [x, y, w, h, r] = obb.map(f64::from);
    let (s, c) = r.sin_cos();
    let (dx, dy) = (anchor.x - x, anchor.y - y);
    // Ignore <2-pixel boxes. For valid boxes STAL enlarges the candidate
    // window along the local axes, leaving all regression targets intact.
    w >= 2.
        && h >= 2.
        && (dx * c + dy * s).abs() <= w.max(16.) * 0.5
        && (dy * c - dx * s).abs() <= h.max(16.) * 0.5
}

pub(super) fn decode(p: &[f64], angle: f64, anchor: Anchor) -> [f64; 5] {
    let (sin, cos) = angle.sin_cos();
    let dx = (p[2] - p[0]) * 0.5;
    let dy = (p[3] - p[1]) * 0.5;
    [
        anchor.x + (dx * cos - dy * sin) * anchor.stride,
        anchor.y + (dx * sin + dy * cos) * anchor.stride,
        (p[0] + p[2]) * anchor.stride,
        (p[1] + p[3]) * anchor.stride,
        angle,
    ]
}

/// Covariance entries of the Gaussian induced by a rotated uniform rectangle.
fn covariance(t: &Tensor, floor: f64) -> Result<[Tensor; 3]> {
    let angle = t.select(1, 4)?;
    let (sin, cos) = (angle.sin()?, angle.cos()?);
    let a = t
        .select(1, 2)?
        .square()?
        .scale(1. / 12.)?
        .add_scalar(floor)?;
    let b = t
        .select(1, 3)?
        .square()?
        .scale(1. / 12.)?
        .add_scalar(floor)?;
    let s2 = sin.square()?;
    let c2 = cos.square()?;
    Ok([
        a.mul(&c2)?.add(&b.mul(&s2)?)?,
        a.mul(&s2)?.add(&b.mul(&c2)?)?,
        a.sub(&b)?.mul(&cos)?.mul(&sin)?,
    ])
}

/// [N, 5] in xywhr. An [1, 5] target broadcasts for detached assignment.
/// The regression path adds 0.01 to both variances to bound tiny-box gradients.
pub(super) fn probiou(pred: &Tensor, gt: &Tensor, floor: f64) -> Result<Tensor> {
    const E: f64 = 1e-7;
    let [a, b, c] = covariance(pred, floor)?;
    let [u, v, w] = covariance(gt, floor)?;
    let (aa, bb, cc) = (a.add(&u)?, b.add(&v)?, c.add(&w)?);
    let dx = pred.select(1, 0)?.sub(&gt.select(1, 0)?)?;
    let dy = pred.select(1, 1)?.sub(&gt.select(1, 1)?)?;
    let det = aa.mul(&bb)?.sub(&cc.square()?)?;
    let loc = aa
        .mul(&dy.square()?)?
        .add(&bb.mul(&dx.square()?)?)?
        .sub(&cc.mul(&dx)?.mul(&dy)?.scale(2.)?)?
        .scale(0.25)?
        .div(&det.add_scalar(E)?)?;
    let pdet = a.mul(&b)?.sub(&c.square()?)?.clamp(0., f64::INFINITY)?;
    let tdet = u.mul(&v)?.sub(&w.square()?)?.clamp(0., f64::INFINITY)?;
    let shape = det
        .div(&pdet.mul(&tdet)?.sqrt()?.scale(4.)?.add_scalar(E)?)?
        .add_scalar(E)?
        .log()?
        .scale(0.5)?;
    let bd = loc.add(&shape)?.clamp(E, 100.)?;
    Ok(bd
        .neg()?
        .exp()?
        .neg()?
        .add_scalar(1. + E)?
        .sqrt()?
        .neg()?
        .add_scalar(1.)?)
}

pub(super) fn regression(
    dist: &Tensor,
    angles: &Tensor,
    positives: &[Positive],
    points: &[Anchor],
    labels: &[Label],
    units: &Tensor,
) -> Result<Tensor> {
    let n = positives.len();
    let mut gt = Vec::with_capacity(5 * n);
    let mut target_distances = Vec::with_capacity(4 * n);
    let mut directions = Vec::with_capacity(n);
    let mut centers = Vec::with_capacity(2 * n);
    for p in positives {
        let anchor = points[p.row % points.len()];
        let s = anchor.stride;
        let [x, y, w, h, theta] = labels[p.target].obb.unwrap().map(f64::from);
        gt.extend([x / s, y / s, w / s, h / s, theta]);
        centers.extend([anchor.x / s, anchor.y / s]);
        let (sin, cos) = theta.sin_cos();
        let dx = (x - anchor.x) / s;
        let dy = (y - anchor.y) / s;
        let u = dx * cos + dy * sin;
        let v = dy * cos - dx * sin;
        target_distances.extend([
            w / (2. * s) - u,
            h / (2. * s) - v,
            w / (2. * s) + u,
            h / (2. * s) + v,
        ]);
        let log_aspect = ((w / s + EPS) / (h / s + EPS)).ln();
        directions.push((-log_aspect.powi(2) / 9.).exp());
    }
    let dtype = dist.dtype();
    let gt = Tensor::new_with_dtype(gt, [n, 5], dtype)?;
    let centers = Tensor::new_with_dtype(centers, [n, 2], dtype)?;
    let angle = angles.reshape(&[n])?;
    let (sin, cos) = (angle.sin()?, angle.cos()?);
    let lo = dist.narrow(1, 0, 2)?;
    let hi = dist.narrow(1, 2, 2)?;
    let delta = hi.sub(&lo)?.scale(0.5)?;
    let (dx, dy) = (delta.select(1, 0)?, delta.select(1, 1)?);
    let x = dx
        .mul(&cos)?
        .sub(&dy.mul(&sin)?)?
        .add(&centers.select(1, 0)?)?;
    let y = dx
        .mul(&sin)?
        .add(&dy.mul(&cos)?)?
        .add(&centers.select(1, 1)?)?;
    let wh = lo.add(&hi)?;
    let pred = Tensor::stack(
        &[x, y, wh.select(1, 0)?, wh.select(1, 1)?, angle.clone()],
        1,
    )?;
    let iou = probiou(&pred, &gt, 0.01)?
        .neg()?
        .add_scalar(1.)?
        .scale(7.5)?;
    let l1 = dist
        .sub(&Tensor::new_with_dtype(target_distances, [n, 4], dtype)?)?
        .mul(units)?
        .abs()?
        .mean_axis(1, false)?
        .scale(1.5)?;
    // sin²(2*delta) is invariant under wrapping delta modulo pi.
    let orientation = angle
        .sub(&gt.select(1, 4)?)?
        .scale(2.)?
        .sin()?
        .square()?
        .mul(&Tensor::new_with_dtype(directions, [n], dtype)?)?;
    Ok(iou.add(&l1)?.add(&orientation)?)
}
