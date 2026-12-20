//! End-to-end detection, instance segmentation, pose and OBB criteria for YOLO26 (Ultralytics 8.4.244).
//! Assignment and soft labels are detached. Positive rows are gathered again
//! from the original graph so XiyiML differentiates each task's objective.

#[cfg(test)]
mod checks;
#[cfg(feature = "gpu")]
mod device;
mod flow;
mod obb;
mod pose;
mod segment;

#[cfg(feature = "gpu")]
pub(crate) use device::task_loss_device;
pub use flow::Flow;
use pose::Pose;
use segment::Segment;

use crate::{Task, data::Label, model::TrainingOutput};
use anyhow::{Context, Result, ensure};
use xiyiml::{Tensor, loss::binary_cross_entropy_with_logits, no_grad};

/// A ground-truth box in input pixels after resizing and padding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Target {
    pub batch: usize,
    pub class: usize,
    pub xyxy: [f32; 4],
}

const STRIDES: [usize; 3] = [8, 16, 32];
const EPS: f64 = 1e-9;

#[derive(Clone, Copy)]
struct Anchor {
    x: f64,
    y: f64,
    stride: f64,
}

fn anchors(w: usize, h: usize) -> Vec<Anchor> {
    let mut points = Vec::new();
    for s in STRIDES {
        for y in 0..h / s {
            for x in 0..w / s {
                points.push(Anchor {
                    x: (x as f64 + 0.5) * s as f64,
                    y: (y as f64 + 0.5) * s as f64,
                    stride: s as f64,
                });
            }
        }
    }
    points
}

/// Complete IoU of corresponding xyxy rows, also accepting a single target row.
fn ciou(pred: &Tensor, gt: &Tensor) -> Result<Tensor> {
    const E: f64 = 1e-7;
    let unpack = |a: &Tensor| -> Result<_> {
        Ok([
            a.select(1, 0)?,
            a.select(1, 1)?,
            a.select(1, 2)?,
            a.select(1, 3)?,
        ])
    };
    let [x1, y1, x2, y2] = unpack(pred)?;
    let [u1, v1, u2, v2] = unpack(gt)?;
    let w = x2.sub(&x1)?;
    let h = y2.sub(&y1)?.add_scalar(E)?;
    let gw = u2.sub(&u1)?;
    let gh = v2.sub(&v1)?.add_scalar(E)?;
    let iw = x2
        .minimum(&u2)?
        .sub(&x1.maximum(&u1)?)?
        .clamp(0., f64::INFINITY)?;
    let ih = y2
        .minimum(&v2)?
        .sub(&y1.maximum(&v1)?)?
        .clamp(0., f64::INFINITY)?;
    let inter = iw.mul(&ih)?;
    let union = w.mul(&h)?.add(&gw.mul(&gh)?)?.sub(&inter)?.add_scalar(E)?;
    let iou = inter.div(&union)?;

    let cw = x2.maximum(&u2)?.sub(&x1.minimum(&u1)?)?;
    let ch = y2.maximum(&v2)?.sub(&y1.minimum(&v1)?)?;
    let diagonal = cw.square()?.add(&ch.square()?)?.add_scalar(E)?;
    let dx = u1.add(&u2)?.sub(&x1)?.sub(&x2)?;
    let dy = v1.add(&v2)?.sub(&y1)?.sub(&y2)?;
    let center = dx.square()?.add(&dy.square()?)?.scale(0.25)?;
    let aspect = gw
        .div(&gh)?
        .atan()?
        .sub(&w.div(&h)?.atan()?)?
        .square()?
        .scale(4. / std::f64::consts::PI.powi(2))?;
    let alpha = no_grad(|| aspect.div(&iou.neg()?.add_scalar(1.)?.add(&aspect)?.add_scalar(E)?))?;
    Ok(iou.sub(&center.div(&diagonal)?.add(&aspect.mul(&alpha)?)?)?)
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    row: usize,
    target: usize,
    overlap: f64,
    metric: f64,
}

#[derive(Default, Clone)]
struct Choice {
    best_overlap: Option<Candidate>,
    selected: Option<Candidate>,
    contested: bool,
}

#[derive(Clone, Copy, Debug)]
struct Positive {
    row: usize,
    target: usize,
    weight: f64,
}

// Assignment and geometry are shared. A device classifier consumes the
// sparse positives directly, without constructing a dense CPU class matrix.
struct Classes<'a> {
    flat: &'a Tensor,
    positives: &'a [Positive],
    targets: &'a [Target],
    nc: usize,
}

type Classifier<'a> = dyn FnMut(Classes<'_>, bool, f64) -> Result<Tensor> + 'a;

fn cpu_bce(data: Classes<'_>, _one_to_one: bool, _scale: f64) -> Result<Tensor> {
    let rows = data.flat.shape()[0];
    let mut scores = vec![0.; rows * data.nc];
    for p in data.positives {
        scores[p.row * data.nc + data.targets[p.target].class] = p.weight;
    }
    let labels = Tensor::new_with_dtype(scores, [rows, data.nc], data.flat.dtype())?;
    let logits = data.flat.narrow(1, 4, data.nc)?;
    Ok(binary_cross_entropy_with_logits(&logits, &labels)?.scale(0.5 * logits.numel() as f64)?)
}

enum Head<'a> {
    Detect,
    Segment(Segment<'a>),
    Pose(Pose<'a>),
    Obb(&'a [Label]),
}

struct Criterion<'a> {
    points: &'a [Anchor],
    targets: &'a [Target],
    nc: usize,
    head: Head<'a>,
}

impl Criterion<'_> {
    /// Sparse task-aligned assignment with detached per-task quality scores.
    fn assign(&self, flat: &Tensor, one_to_one: bool) -> Result<Vec<Positive>> {
        let (points, targets) = (self.points, self.targets);
        let values = flat.data();
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "non-finite predictions"
        );
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        let [rows, cols] = [flat.shape()[0], flat.shape()[1]];
        let mut choices = vec![Choice::default(); rows];
        let rank =
            |a: &Candidate, b: &Candidate| b.metric.total_cmp(&a.metric).then(a.row.cmp(&b.row));
        let topk = if one_to_one { 7 } else { 10 };
        for (target, gt) in targets.iter().enumerate() {
            let bbox = gt.xyxy.map(f64::from);
            let [x1, y1, x2, y2] = bbox;
            let (cx, cy) = ((x1 + x2) / 2., (y1 + y2) / 2.);
            let (rx, ry) = ((x2 - x1).max(16.) / 2., (y2 - y1).max(16.) / 2.);
            let rotated = match &self.head {
                Head::Obb(labels) => labels[target].obb,
                _ => None,
            };
            let mut indices = Vec::new();
            for (i, &a) in points.iter().enumerate() {
                let valid = match rotated {
                    Some(r) => obb::contains(r, a),
                    None => rx - (a.x - cx).abs() > EPS && ry - (a.y - cy).abs() > EPS,
                };
                if valid {
                    indices.push(gt.batch * points.len() + i);
                }
            }
            if indices.is_empty() {
                continue;
            }
            if let Head::Pose(pose) = &self.head {
                pose.gate(target, &mut indices, points);
            }
            let mut decoded =
                Vec::with_capacity(indices.len() * if rotated.is_some() { 5 } else { 4 });
            for &row in &indices {
                let p = &values[row * cols..];
                let a = points[row % points.len()];
                if rotated.is_some() {
                    decoded.extend(obb::decode(p, p[4 + self.nc], a));
                } else {
                    decoded.extend([
                        a.x - p[0] * a.stride,
                        a.y - p[1] * a.stride,
                        a.x + p[2] * a.stride,
                        a.y + p[3] * a.stride,
                    ]);
                }
            }
            let overlaps = if let Some(r) = rotated {
                obb::probiou(
                    &Tensor::new(decoded.clone(), [indices.len(), 5])?,
                    &Tensor::new(r.map(f64::from).to_vec(), [1, 5])?,
                    0.,
                )?
            } else {
                ciou(
                    &Tensor::new(decoded.clone(), [indices.len(), 4])?,
                    &Tensor::new(bbox.to_vec(), [1, 4])?,
                )?
            };
            let score = |row: usize, overlap: f64| {
                let logit = values[row * cols + 4 + gt.class];
                let prob = 1. / (1. + (-logit).exp());
                prob.sqrt() * overlap.powi(6)
            };
            let mut candidates = Vec::with_capacity(indices.len());
            for (row, overlap) in indices.into_iter().zip(overlaps.data()) {
                let overlap = if let Head::Pose(pose) = &self.head {
                    pose.overlap(
                        target,
                        &values[row * cols + 4 + self.nc..],
                        points[row % points.len()],
                    )
                    .unwrap_or(overlap)
                } else {
                    overlap
                }
                .max(0.);
                candidates.push(Candidate {
                    row,
                    target,
                    overlap,
                    metric: score(row, overlap),
                });
            }
            if let Head::Segment(seg) = &self.head {
                seg.refine(flat, gt, &mut candidates, &decoded, topk)?;
                for c in &mut candidates {
                    c.metric = score(c.row, c.overlap);
                }
            }
            candidates.retain(|c| c.metric > 0.);
            for &c in &candidates {
                let best = &mut choices[c.row].best_overlap;
                if best.is_none_or(|v| c.overlap > v.overlap) {
                    *best = Some(c);
                }
            }
            candidates.sort_unstable_by(rank);
            for c in candidates.into_iter().take(topk) {
                let choice = &mut choices[c.row];
                choice.contested |= choice.selected.replace(c).is_some();
            }
        }
        let mut groups = vec![Vec::new(); targets.len()];
        for choice in choices {
            // A collision is resolved by overlap across all GTs, before topk2.
            let winner = if choice.contested {
                choice.best_overlap
            } else {
                choice.selected
            };
            if let Some(c) = winner {
                groups[c.target].push(c);
            }
        }
        let mut positives = Vec::new();
        for mut group in groups {
            if one_to_one {
                group.sort_unstable_by(rank);
                group.truncate(1);
            }
            let peak = group.iter().map(|c| c.metric).fold(0., f64::max);
            let quality = group.iter().map(|c| c.overlap).fold(0., f64::max);
            positives.extend(group.into_iter().map(|c| Positive {
                row: c.row,
                target: c.target,
                weight: c.metric * quality / (peak + EPS),
            }));
        }
        Ok(positives)
    }

    fn branch_loss(
        &self,
        levels: &[Tensor; 3],
        one_to_one: bool,
        classify: &mut Classifier<'_>,
    ) -> Result<Tensor> {
        let (points, targets, classes) = (self.points, self.targets, self.nc);
        let shape = levels[0].shape();
        let (batch, channels) = (shape[0], shape[1]);
        let (width, height) = ((shape[3] * 8) as f64, (shape[2] * 8) as f64);
        let rows = batch * points.len();
        let pyramid = levels
            .iter()
            .map(|level| level.flatten_range(2, 3))
            .collect::<xiyiml::Result<Vec<_>>>()?;
        let flat = Tensor::concat(&pyramid, 2)?
            .permute(&[0, 2, 1])?
            .reshape(&[rows, channels])?;
        let positives = no_grad(|| self.assign(&flat, one_to_one))?;
        let mut indices = Vec::with_capacity(positives.len());
        let mut centers = Vec::new();
        let mut gt = Vec::new();
        let mut units = Vec::new();
        let mut weights = Vec::new();
        for &Positive {
            row,
            target,
            weight,
        } in &positives
        {
            let t = targets[target];
            indices.push(row);
            let Anchor { x, y, stride: s } = points[row % points.len()];
            centers.extend([x / s, y / s, x / s, y / s]);
            gt.extend(t.xyxy.map(|v| v as f64 / s));
            units.extend([s / width, s / height, s / width, s / height]);
            weights.push(weight);
        }
        let scale = batch as f64 / weights.iter().sum::<f64>().max(1.);
        let cls = classify(
            Classes {
                flat: &flat,
                positives: &positives,
                targets,
                nc: classes,
            },
            one_to_one,
            scale,
        )?;
        let n = indices.len();
        // Gather once before slicing geometry and auxiliary channels. Empty
        // batches still connect every head to the graph via zero terms.
        let selected = if n == 0 {
            flat.clone()
        } else {
            flat.gather_rows(&indices)?
        };
        let extra = || selected.narrow(1, 4 + classes, channels - classes - 4);
        let task = match &self.head {
            Head::Segment(seg) => Some(seg.loss(&extra()?, &positives, targets, one_to_one)?),
            Head::Pose(pose) => Some(pose.loss(&extra()?, &positives, points)?),
            _ => None,
        };
        let mut loss = cls.scale(scale)?;
        if let Some(v) = task {
            loss = loss.add(&v.scale(batch as f64)?)?;
        }
        if n == 0 {
            return Ok(loss);
        }
        let matrix = |data| Tensor::new_with_dtype(data, [n, 4], flat.dtype());
        let distances = selected.narrow(1, 0, 4)?;
        let regression = if let Head::Obb(labels) = &self.head {
            obb::regression(
                &distances,
                &extra()?,
                &positives,
                points,
                labels,
                &matrix(units)?,
            )?
        } else {
            let signs = Tensor::new_with_dtype(vec![-1., -1., 1., 1.], [1, 4], flat.dtype())?;
            let pred = distances.mul(&signs)?.add(&matrix(centers)?)?;
            let gt = matrix(gt)?;
            let box_loss = ciou(&pred, &gt)?.neg()?.add_scalar(1.)?.scale(7.5)?;
            let l1 = pred
                .sub(&gt)?
                .mul(&matrix(units)?)?
                .abs()?
                .mean_axis(1, false)?
                .scale(1.5)?;
            box_loss.add(&l1)?
        };
        let weights = Tensor::new_with_dtype(weights, [n], flat.dtype())?;
        Ok(loss.add(&regression.mul(&weights)?.sum()?.scale(scale)?)?)
    }

    fn total(
        &self,
        many: &[Tensor; 3],
        one: &[Tensor; 3],
        epoch: usize,
        epochs: usize,
        classify: &mut Classifier<'_>,
    ) -> Result<Tensor> {
        let gain = many_gain(epoch, epochs);
        let a = self.branch_loss(many, false, classify)?;
        let b = self.branch_loss(one, true, classify)?;
        Ok(a.scale(gain)?.add(&b.scale(1. - gain)?)?)
    }
}

/// ProgLoss one-to-many coefficient. Epoch numbers start at zero.
fn many_gain(epoch: usize, epochs: usize) -> f64 {
    let progress = epoch as f64 / epochs.saturating_sub(1).max(1) as f64;
    0.1 + 0.7 * (1. - progress).max(0.)
}

fn validate(
    many: &[Tensor; 3],
    one: &[Tensor; 3],
    targets: &[Target],
    nc: usize,
    extra: usize,
    epochs: usize,
) -> Result<[usize; 3]> {
    ensure!(epochs > 0, "epochs must be positive");
    let shape = many[0].shape();
    ensure!(
        shape.len() == 4
            && !shape.contains(&0)
            && nc > 0
            && nc.checked_add(4).and_then(|c| c.checked_add(extra)) == Some(shape[1]),
        "invalid P3 shape {shape:?}, classes={nc} extra={extra}"
    );
    let (batch, channels, h, w) = (shape[0], shape[1], shape[2] * 8, shape[3] * 8);
    ensure!(
        h.is_multiple_of(32) && w.is_multiple_of(32),
        "expected input dimensions divisible by 32"
    );
    for branch in [many, one] {
        for (level, stride) in branch.iter().zip(STRIDES) {
            ensure!(
                level.shape() == [batch, channels, h / stride, w / stride],
                "invalid stride-{stride} head shape {:?}",
                level.shape()
            );
            ensure!(
                level.dtype().is_floating() && level.dtype() == many[0].dtype(),
                "expected matching floating-point prediction types"
            );
        }
    }
    for t in targets {
        ensure!(
            t.batch < batch && t.class < nc,
            "invalid target index {t:?}"
        );
        let [x1, y1, x2, y2] = t.xyxy;
        ensure!(
            t.xyxy.iter().all(|v| v.is_finite()) && x1 < x2 && y1 < y2,
            "invalid target box {t:?}"
        );
    }
    Ok([batch, h, w])
}

/// YOLO26 task-specific branch losses plus progressive dual-head weighting.
/// Ground truth coordinates use letterboxed input pixels. Epochs are zero based.
pub fn task_loss(
    out: &TrainingOutput,
    labels: &[Label],
    flow: Option<&Flow>,
    epoch: usize,
    epochs: usize,
) -> Result<Tensor> {
    task_loss_with(out, labels, flow, epoch, epochs, &mut cpu_bce)
}

fn task_loss_with(
    out: &TrainingOutput,
    labels: &[Label],
    flow: Option<&Flow>,
    epoch: usize,
    epochs: usize,
    classify: &mut Classifier<'_>,
) -> Result<Tensor> {
    let nc = out.nc;
    let targets: Vec<_> = labels.iter().map(|l| l.target).collect();
    let extra = match out.task {
        Task::Detect => 0,
        Task::Segment => 32,
        Task::Pose => {
            let [k, d] = out.keypoint_shape;
            ensure!(matches!(d, 2 | 3) && k > 0, "invalid keypoint layout");
            k.checked_mul(d + 2).context("keypoint count overflow")?
        }
        Task::Obb => 1,
        Task::Semantic => anyhow::bail!("semantic segmentation uses its own criterion"),
    };
    let [batch, h, w] = validate(&out.one2many, &out.one2one, &targets, nc, extra, epochs)?;
    let head = match out.task {
        Task::Detect => Head::Detect,
        Task::Segment => Head::Segment(Segment::new(
            out.proto.as_ref().context("missing mask prototypes")?,
            out.semantic.as_ref().context("missing semantic logits")?,
            labels,
            batch,
            nc,
            [h, w],
        )?),
        Task::Pose => {
            let p = Pose {
                labels,
                shape: out.keypoint_shape,
                flow: flow.context("missing training flow")?,
            };
            p.check()?;
            Head::Pose(p)
        }
        Task::Obb => {
            for l in labels {
                ensure!(
                    l.obb
                        .is_some_and(|b| b.iter().all(|v| v.is_finite()) && b[2] > 0. && b[3] > 0.),
                    "invalid oriented label"
                );
            }
            Head::Obb(labels)
        }
        Task::Semantic => unreachable!(),
    };
    let points = anchors(w, h);
    Criterion {
        targets: &targets,
        points: &points,
        nc,
        head,
    }
    .total(&out.one2many, &out.one2one, epoch, epochs, classify)
}

/// Returns a scalar, batch-scaled training loss. Each branch is ordered P3,
/// P4, P5 with shape [B, 4 + classes, H, W]. Distances are raw LTRB in grid
/// units, followed by unactivated class logits. `epoch` is zero-based.
pub fn detection_loss(
    many: &[Tensor; 3],
    one: &[Tensor; 3],
    targets: &[Target],
    epoch: usize,
    epochs: usize,
) -> Result<Tensor> {
    let nc = many[0]
        .shape()
        .get(1)
        .copied()
        .unwrap_or(0)
        .saturating_sub(4);
    let [_, h, w] = validate(many, one, targets, nc, 0, epochs)?;
    let points = anchors(w, h);
    Criterion {
        targets,
        points: &points,
        nc,
        head: Head::Detect,
    }
    .total(many, one, epoch, epochs, &mut cpu_bce)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xiyiml::DType;

    fn assign(
        flat: &Tensor,
        points: &[Anchor],
        targets: &[Target],
        one_to_one: bool,
    ) -> Result<Vec<Positive>> {
        Criterion {
            points,
            targets,
            nc: flat.shape()[1] - 4,
            head: Head::Detect,
        }
        .assign(flat, one_to_one)
    }

    fn target(batch: usize, class: usize, xyxy: [f32; 4]) -> Target {
        Target { batch, class, xyxy }
    }

    // 2 images of size 32x64, two classes. Only the second image has a box.
    fn heads() -> [Tensor; 3] {
        STRIDES.map(|s| {
            let (h, w) = (32 / s, 64 / s);
            let mut values = vec![0.; 2 * 6 * h * w];
            if s == 8 {
                for c in 0..4 {
                    values[(6 + c) * h * w + w + 1] = 0.4;
                }
            }
            let t = Tensor::new_with_dtype(values, [2, 6, h, w], DType::F32).unwrap();
            t.set_requires_grad(true).unwrap();
            t
        })
    }

    #[test]
    fn empty_batch_bce_and_progressive_weights() -> Result<()> {
        for (epoch, epochs, gain) in [(0, 1, 0.8), (1, 3, 0.45), (2, 3, 0.1)] {
            let (many, one) = (heads(), heads());
            let loss = detection_loss(&many, &one, &[], epoch, epochs)?;
            assert!((loss.item()? - 168. * std::f64::consts::LN_2).abs() < 2e-5);
            loss.backward()?;
            for (levels, g) in [(&many, gain), (&one, 1. - gain)] {
                for level in levels {
                    let grad = level.grad().unwrap();
                    let n = level.numel() / 12;
                    assert!(grad[..4 * n].iter().all(|v| *v == 0.));
                    assert!((grad[4 * n] - g / 2.).abs() < 1e-6);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rectangular_batch_box_l1_and_detached_assignment() -> Result<()> {
        let (many, one) = (heads(), heads());
        let gt = target(1, 1, [8., 8., 16., 16.]);
        let loss = detection_loss(&many, &one, &[gt], 0, 3)?;
        // Pred is concentric, side 6.4 for target side 8. IoU and soft score
        // are both ~0.64. Horizontal/vertical offsets have different scales.
        let l1 = (0.8 / 64. + 0.8 / 32.) / 2.;
        let expected = 168. * std::f64::consts::LN_2 + 2. * 0.64 * (0.36 * 7.5 + l1 * 1.5);
        assert!((loss.item()? - expected).abs() < 5e-5);
        loss.backward()?;
        for (levels, gain) in [(&many, 0.8), (&one, 0.2)] {
            let g = levels[0].grad().unwrap();
            assert!(g.iter().all(|v| v.is_finite()));
            assert_eq!(g[9], 0.);
            let dx = 2. * gain * 0.64 * (-0.8 * 7.5 - 1.5 / (4. * 8.));
            assert!((g[6 * 32 + 9] - dx).abs() < 2e-5);
            assert!((g[11 * 32 + 9] + 0.14 * gain).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn small_target_window_does_not_change_regression_box() -> Result<()> {
        // The anchor lies outside the small GT. Left distance can be negative.
        let gt = target(0, 0, [3., 3., 5., 5.]);
        let a = Anchor {
            x: 2.,
            y: 4.,
            stride: 8.,
        };
        let flat = Tensor::new(vec![-0.125, 0.125, 0.375, 0.125, 1.], [1, 5])?;
        let out = assign(&flat, &[a], &[gt], true)?;
        assert_eq!(out.len(), 1);
        assert!((out[0].weight - 1.).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn topk_then_resolve_conflict_then_top_one() -> Result<()> {
        let points = [Anchor {
            x: 12.,
            y: 12.,
            stride: 8.,
        }; 12];
        let gt = [
            target(0, 0, [8., 8., 16., 16.]),
            target(0, 1, [7., 7., 17., 17.]),
        ];
        let mut values = Vec::new();
        for i in 0..12 {
            let edge = if i == 0 { 0.5 } else { 0.625 };
            let logit = if i == 0 { 10. } else { -10. - i as f64 };
            values.extend([edge, edge, edge, edge, logit, logit]);
        }
        let flat = Tensor::new(values, [12, 6])?;
        assert_eq!(assign(&flat, &points, &gt[..1], false)?.len(), 10);
        let positives = assign(&flat, &points, &gt, true)?;
        assert_eq!(positives.len(), 2);
        assert_eq!((positives[0].target, positives[0].row), (0, 0));
        assert_eq!((positives[1].target, positives[1].row), (1, 1));
        Ok(())
    }

    #[test]
    fn rejects_invalid_gt_and_head_shapes() {
        let h = heads();
        for t in [
            target(2, 0, [0., 0., 2., 2.]),
            target(1, 2, [0., 0., 2., 2.]),
            target(0, 0, [0., 1., 2., 1.]),
            target(0, 0, [0., 0., f32::NAN, 2.]),
        ] {
            assert!(detection_loss(&h, &h, &[t], 0, 1).is_err());
        }
        let mut wrong = heads();
        wrong.swap(1, 2);
        assert!(detection_loss(&h, &wrong, &[], 0, 1).is_err());
    }
}
