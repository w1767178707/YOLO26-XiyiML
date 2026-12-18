//! Class-aware AP for YOLO boxes, instance masks, poses and OBBs (no COCO crowd flags).
use crate::{
    Task,
    data::{Label, Prediction},
    detect::Detection,
    loss::Target,
};
use std::collections::BTreeMap;

const IOUS: [f32; 10] = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95];
const POINTS: usize = 1000;

#[derive(Debug, Clone, Copy, Default)]
pub struct Scores {
    pub precision: f64,
    pub recall: f64,
    pub map50: f64,
    pub map50_95: f64,
}

struct Record {
    confidence: f32,
    correct: [bool; IOUS.len()],
}

#[derive(Default)]
struct Class {
    count: usize,
    records: Vec<Record>,
}

#[derive(Default)]
pub struct Metrics {
    classes: BTreeMap<usize, Class>,
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let area = |r: [f32; 4]| (r[2] - r[0]).max(0.) * (r[3] - r[1]).max(0.);
    let intersection = area([
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]);
    intersection / (area(a) + area(b) - intersection + 1e-7)
}

impl Metrics {
    /// Call once per image. Supply its detections and all targets from its batch,
    /// both in the same pixel coordinate system. Higher confidence matches first.
    pub fn update(&mut self, detections: &[Detection], targets: &[Target], batch: usize) {
        let targets: Vec<_> = targets.iter().filter(|t| t.batch == batch).collect();
        self.match_image(detections, &targets, |p, g| {
            iou(detections[p].xyxy, targets[g].xyxy)
        });
    }

    /// Use Task::Detect on the same predictions to report box AP alongside masks or poses.
    pub fn update_task(
        &mut self,
        task: Task,
        predictions: &[Prediction],
        labels: &[Label],
        batch: usize,
        imgsz: usize,
    ) {
        let gt: Vec<_> = labels.iter().filter(|t| t.target.batch == batch).collect();
        let targets: Vec<_> = gt.iter().map(|g| &g.target).collect();
        let detections: Vec<_> = predictions.iter().map(|p| p.detection).collect();
        let mut masks = vec![];
        let mut gt_masks = vec![];
        if task == Task::Segment {
            for p in predictions {
                masks.push(p.mask.as_ref().map(|m| PixelMask::pack(m.as_raw())));
            }
            // Decode at prototype resolution when smaller masks are supplied.
            if let Some(m) = predictions.iter().find_map(|p| p.mask.as_ref()) {
                let w = m.width() as usize;
                let h = m.height() as usize;
                for g in &gt {
                    let bits = g.mask(w, h, w as f32 / imgsz as f32);
                    gt_masks.push(PixelMask::pack(&bits));
                }
            }
        }
        self.match_image(&detections, &targets, |i, j| {
            let p = &predictions[i];
            let g = gt[j];
            match task {
                Task::Detect => iou(p.detection.xyxy, g.target.xyxy),
                Task::Obb => p.obb.zip(g.obb).map_or(0., |(a, b)| prob_iou(a, b)),
                Task::Pose => oks(&p.keypoints, g),
                Task::Segment => masks[i].as_ref().map_or(0., |m| m.iou(&gt_masks[j])),
                Task::Semantic => 0., // semantic segmentation uses per-class pixel metrics
            }
        });
    }

    fn match_image(
        &mut self,
        detections: &[Detection],
        targets: &[&Target],
        overlap: impl Fn(usize, usize) -> f32,
    ) {
        for target in targets {
            self.classes.entry(target.class).or_default().count += 1;
        }
        let mut used = vec![[false; IOUS.len()]; targets.len()];
        let mut ranked: Vec<_> = detections.iter().enumerate().collect();
        ranked.sort_by(|(_, a), (_, b)| b.score.total_cmp(&a.score));
        for (row, det) in ranked {
            let mut candidates: Vec<_> = targets
                .iter()
                .enumerate()
                .filter(|(_, t)| t.class == det.class)
                .map(|(i, _)| (i, overlap(row, i)))
                .filter(|&(_, overlap)| overlap >= IOUS[0])
                .collect();
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
            let correct = std::array::from_fn(|k| {
                for &(i, overlap) in &candidates {
                    if overlap < IOUS[k] {
                        break;
                    }
                    if !used[i][k] {
                        used[i][k] = true;
                        return true;
                    }
                }
                false
            });
            self.classes
                .entry(det.class)
                .or_default()
                .records
                .push(Record {
                    confidence: det.score,
                    correct,
                });
        }
    }

    /// Macro-average over classes present in the labels. Precision and recall
    /// use the single confidence threshold maximizing smoothed mean F1 at IoU .50.
    pub fn compute(&self) -> Scores {
        let mut scores = Scores::default();
        let mut curves = [[0.0; 3]; POINTS];
        let mut count = 0.;
        for class in self.classes.values().filter(|c| c.count > 0) {
            count += 1.;
            if class.records.is_empty() {
                continue;
            }
            let mut ranked: Vec<_> = class.records.iter().collect();
            ranked.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
            for k in 0..IOUS.len() {
                let ap = average_precision(&ranked, class.count, k);
                if k == 0 {
                    scores.map50 += ap;
                }
                scores.map50_95 += ap;
            }
            add_curves(&mut curves, &ranked, class.count);
        }
        if count == 0. {
            return scores;
        }
        // Width 101 box filter with edge replication, retaining the first maximum.
        let mut peak = -1.;
        for i in 0..POINTS {
            let sum = (0..101)
                .map(|j| curves[(i + j).saturating_sub(50).min(POINTS - 1)][2])
                .sum::<f64>();
            if sum > peak {
                peak = sum;
                scores.precision = curves[i][0] / count;
                scores.recall = curves[i][1] / count;
            }
        }
        scores.map50 /= count;
        scores.map50_95 /= count * IOUS.len() as f64;
        scores
    }
}

fn average_precision(ranked: &[&Record], n: usize, k: usize) -> f64 {
    // Only true positives can increase recall or the precision envelope.
    let mut envelope = Vec::with_capacity(n);
    for (i, r) in ranked.iter().enumerate() {
        if r.correct[k] {
            envelope.push((envelope.len() + 1) as f64 / (i + 1) as f64);
        }
    }
    let mut peak = 0.0_f64;
    for p in envelope.iter_mut().rev() {
        peak = peak.max(*p);
        *p = peak;
    }
    // Smallest TP count reaching each of COCO's 101 recall thresholds.
    (0..=100)
        .map(|j| {
            let index = (j * n).div_ceil(100).saturating_sub(1);
            envelope.get(index).copied().unwrap_or_default()
        })
        .sum::<f64>()
        / 101.
}

fn add_curves(curves: &mut [[f64; 3]], records: &[&Record], n: usize) {
    let mut tp = 0;
    let pr: Vec<_> = records
        .iter()
        .enumerate()
        .map(|(i, r)| {
            tp += usize::from(r.correct[0]);
            (tp as f64 / (i + 1) as f64, tp as f64 / n as f64)
        })
        .collect();
    for (i, point) in curves.iter_mut().enumerate() {
        let threshold = i as f64 / (POINTS - 1) as f64;
        let j = records.partition_point(|r| r.confidence as f64 >= threshold);
        let (p, r) = if j == 0 {
            (1., 0.)
        } else if j == records.len() {
            pr[j - 1]
        } else {
            let (p0, r0) = pr[j - 1];
            let (p1, r1) = pr[j];
            let hi = records[j - 1].confidence as f64;
            let lo = records[j].confidence as f64;
            let t = (hi - threshold) / (hi - lo);
            (p0 + (p1 - p0) * t, r0 + (r1 - r0) * t)
        };
        point[0] += p;
        point[1] += r;
        point[2] += 2. * p * r / (p + r + 1e-16);
    }
}

// Pack each pixel mask once per image to avoid repeating per-pixel work at all IoUs.
struct PixelMask {
    words: Vec<u64>,
    count: usize,
}

impl PixelMask {
    fn pack(values: &[u8]) -> Self {
        let words: Vec<_> = values
            .chunks(64)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0u64, |word, (i, &v)| word | (u64::from(v > 0) << i))
            })
            .collect();
        let count = words.iter().map(|x| x.count_ones() as usize).sum();
        Self { words, count }
    }
    fn iou(&self, b: &Self) -> f32 {
        let intersection: usize = self
            .words
            .iter()
            .zip(&b.words)
            .map(|(l, r)| (l & r).count_ones() as usize)
            .sum();
        intersection as f32 / (self.count + b.count - intersection).max(1) as f32
    }
}

// COCO-style OKS for YOLO labels, which lack COCO instance areas.
fn oks(points: &[[f32; 3]], gt: &Label) -> f32 {
    const SIGMA: [f32; 17] = [
        0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107,
        0.087, 0.087, 0.089, 0.089,
    ];
    if points.len() != gt.keypoints.len() {
        return 0.;
    }
    let [x, y, r, b] = gt.target.xyxy;
    let area = (r - x) * (b - y) * 0.53 + 1e-7;
    let mut n = 0;
    let mut sum = 0.;
    for (i, (p, g)) in points.iter().zip(&gt.keypoints).enumerate() {
        if g[2] == 0. {
            continue;
        }
        let s = if points.len() == 17 {
            SIGMA[i]
        } else {
            1. / points.len() as f32
        };
        let d = (g[0] - p[0]).powi(2) + (g[1] - p[1]).powi(2);
        sum += (-d / (8. * s * s * area)).exp();
        n += 1;
    }
    sum / n.max(1) as f32
}

/// ProbIoU derived from the Bhattacharyya distance of two Gaussian boxes.
pub fn prob_iou(first: [f32; 5], second: [f32; 5]) -> f32 {
    let cov = |[x, y, w, h, r]: [f32; 5]| {
        let (s, c) = f64::from(r).sin_cos();
        let (u, v) = (f64::from(w).powi(2) / 12., f64::from(h).powi(2) / 12.);
        [
            f64::from(x),
            f64::from(y),
            u * c * c + v * s * s,
            u * s * s + v * c * c,
            (u - v) * c * s,
        ]
    };
    let [x, y, a, b, c] = cov(first);
    let [u, v, d, e, f] = cov(second);
    let det = (a + d) * (b + e) - (c + f).powi(2);
    let den = 4. * ((a * b - c * c).max(0.) * (d * e - f * f).max(0.)).sqrt();
    let t =
        ((a + d) * (y - v).powi(2) + (b + e) * (x - u).powi(2) + 2. * (c + f) * (u - x) * (y - v))
            / (4. * (det + 1e-7));
    let bd = (t + 0.5 * (det / (den + 1e-7) + 1e-7).ln()).clamp(1e-7, 80.);
    (1. - (1. - (-bd).exp() + 1e-7).sqrt()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(batch: usize, class: usize) -> Target {
        Target {
            batch,
            class,
            xyxy: [0., 0., 10., 10.],
        }
    }

    fn prediction(score: f32, width: f32) -> Detection {
        Detection {
            score,
            class: 0,
            xyxy: [0., 0., width, 10.],
        }
    }

    #[test]
    fn perfect_and_unseen_classes() {
        let mut metrics = Metrics::default();
        assert_eq!(metrics.compute().map50, 0.);
        let labels = [target(0, 0), target(1, 1)];
        metrics.update(&[prediction(0.9, 10.)], &labels, 0);
        let s = metrics.compute();
        assert_eq!((s.precision, s.recall, s.map50), (1., 1., 1.));
        assert!((s.map50_95 - 1.).abs() < 1e-8);
        metrics.update(&[], &labels, 1);
        assert_eq!(metrics.compute().map50, 0.5);
    }

    #[test]
    fn independent_matches_per_threshold_and_class() {
        let mut metrics = Metrics::default();
        // Higher confidence gets the match through .75, lower through .95.
        let predictions = [prediction(0.5, 10.), prediction(0.9, 7.5)];
        metrics.update(&predictions, &[target(0, 0)], 0);
        let s = metrics.compute();
        assert_eq!(s.map50, 1.);
        assert!((s.map50_95 - 0.8).abs() < 1e-8);
        let mut metrics = Metrics::default();
        metrics.update(&predictions, &[target(0, 1)], 0);
        assert_eq!(metrics.compute().map50, 0.);
    }

    #[test]
    fn duplicate_cannot_claim_same_target_twice() {
        let mut metrics = Metrics::default();
        let labels = [target(0, 0), target(1, 0)];
        metrics.update(&[prediction(0.9, 10.), prediction(0.8, 10.)], &labels, 0);
        metrics.update(&[], &labels, 1);
        assert!((metrics.compute().map50 - 51. / 101.).abs() < 1e-8);
    }

    #[test]
    fn background_false_positive_precedes_true_positive() {
        let mut metrics = Metrics::default();
        let labels = [target(0, 0)];
        metrics.update(&[prediction(0.5, 10.)], &labels, 0);
        metrics.update(&[prediction(0.9, 10.)], &labels, 1);
        let s = metrics.compute();
        assert_eq!((s.precision, s.recall, s.map50), (0.5, 1., 0.5));
        assert!((s.map50_95 - 0.5).abs() < 1e-8);
    }
}
