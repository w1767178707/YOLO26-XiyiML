//! NMS-free YOLO26 decoding: feature-grid LTRB to pixel XYXY, then global class top-k.
use anyhow::{Result, ensure};
use serde::Serialize;
use xiyiml::Tensor;

#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct Detection {
    pub class: usize,
    pub score: f32,
    pub xyxy: [f32; 4],
}

use crate::{Task, Yolo26, data::Prediction, model::Predictions};
use image::GrayImage;

/// Detection-only compatibility API. Multi-task heads also need their class count.
pub fn decode(maps: &[Tensor; 3], conf: f32, max_det: usize) -> Result<Vec<Vec<Detection>>> {
    let nc = maps[0]
        .shape()
        .get(1)
        .copied()
        .unwrap_or_default()
        .saturating_sub(4);
    let head = Head {
        task: Task::Detect,
        nc,
        shape: [0, 0],
    };
    Ok(head
        .decode(maps, None, conf, max_det, true)?
        .into_iter()
        .map(|rows| rows.into_iter().map(|p| p.detection).collect())
        .collect())
}

/// Predictions in letterboxed image coordinates. Mask logits are bilinearly
/// interpolated before thresholding, then cropped to the predicted region.
pub fn decode_task(
    model: &Yolo26,
    output: &Predictions,
    conf: f32,
    max_det: usize,
) -> Result<Vec<Vec<Prediction>>> {
    decode_at(model, output, conf, max_det, true)
}
pub(crate) fn decode_at(
    model: &Yolo26,
    output: &Predictions,
    conf: f32,
    max_det: usize,
    upsample: bool,
) -> Result<Vec<Vec<Prediction>>> {
    Head {
        task: model.task(),
        nc: model.nc(),
        shape: model.keypoint_shape(),
    }
    .decode(&output.maps, output.proto.as_ref(), conf, max_det, upsample)
}

struct Head {
    task: Task,
    nc: usize,
    shape: [usize; 2],
}
struct Candidate {
    score: f32,
    class: usize,
    level: usize,
    cell: usize,
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
impl Head {
    fn decode(
        &self,
        maps: &[Tensor; 3],
        proto: Option<&Tensor>,
        conf: f32,
        max_det: usize,
        upsample: bool,
    ) -> Result<Vec<Vec<Prediction>>> {
        ensure!(
            (0.0..=1.0).contains(&conf) && max_det > 0,
            "expected conf in [0,1] and max_det > 0"
        );
        let s = maps[0].shape();
        let nc = self.nc;
        let c = 4 + nc + self.task.extras(self.shape);
        ensure!(
            s.len() == 4 && !s.contains(&0) && nc > 0 && self.task != Task::Semantic,
            "invalid head"
        );
        let (batch, h, w) = (s[0], s[2], s[3]);
        let levels = maps.each_ref().map(Tensor::data);
        let mut anchors = 0;
        for (i, map) in maps.iter().enumerate() {
            let (height, width) = (h >> i, w >> i);
            ensure!(
                height > 0
                    && width > 0
                    && map.shape() == [batch, c, height, width]
                    && levels[i].iter().all(|v| v.is_finite()),
                "invalid P{} map",
                i + 3
            );
            anchors += height * width;
        }
        if self.task == Task::Segment {
            ensure!(
                proto.is_some_and(|p| p.shape() == [batch, 32, h * 2, w * 2]),
                "expected stride-4 prototypes"
            );
        }
        let mut out = Vec::with_capacity(batch);
        for b in 0..batch {
            // Only materialize masks and keypoints for the final global top-k.
            let mut ranked = Vec::new();
            for (level, raw) in levels.iter().enumerate() {
                let n = (h >> level) * (w >> level);
                for cell in 0..n {
                    for class in 0..nc {
                        let score = sigmoid(raw[(b * c + 4 + class) * n + cell] as f32);
                        if score > conf {
                            ranked.push(Candidate {
                                score,
                                class,
                                level,
                                cell,
                            });
                        }
                    }
                }
            }
            ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
            ranked.truncate(max_det.min(anchors));
            let mut rows = Vec::with_capacity(ranked.len());
            let mut coefficients = vec![];
            for Candidate {
                score,
                class,
                level,
                cell,
            } in ranked
            {
                let width = w >> level;
                let n = (h >> level) * width;
                let at = |ch: usize| levels[level][(b * c + ch) * n + cell] as f32;
                let (x, y) = ((cell % width) as f32 + 0.5, (cell / width) as f32 + 0.5);
                let stride = (8 << level) as f32;
                let [l, t, r, d] = [0, 1, 2, 3].map(at);
                let xyxy = [x - l, y - t, x + r, y + d].map(|v| v * stride);
                let mut p = Prediction::from(Detection { class, score, xyxy });
                let start = 4 + nc;
                match self.task {
                    Task::Pose => {
                        let [k, dims] = self.shape;
                        for j in 0..k {
                            let off = start + j * dims;
                            p.keypoints.push([
                                (x + at(off)) * stride,
                                (y + at(off + 1)) * stride,
                                if dims == 3 { sigmoid(at(off + 2)) } else { 1. },
                            ]);
                        }
                    }
                    Task::Obb => {
                        // OBB26 regresses radians directly. Rotate the center offset
                        // before normalizing the reported angle to [0, pi/2).
                        let angle = at(start);
                        let (sin, cos) = angle.sin_cos();
                        let (dx, dy) = ((r - l) * 0.5, (d - t) * 0.5);
                        let cx = (x + dx * cos - dy * sin) * stride;
                        let cy = (y + dx * sin + dy * cos) * stride;
                        let (mut bw, mut bh) = ((r + l) * stride, (t + d) * stride);
                        let ex = (cos.abs() * bw + sin.abs() * bh) * 0.5;
                        let ey = (sin.abs() * bw + cos.abs() * bh) * 0.5;
                        p.detection.xyxy = [cx - ex, cy - ey, cx + ex, cy + ey];
                        use std::f32::consts::{FRAC_PI_2, PI};
                        if angle.rem_euclid(PI) >= FRAC_PI_2 {
                            std::mem::swap(&mut bw, &mut bh);
                        }
                        p.obb = Some([cx, cy, bw, bh, angle.rem_euclid(FRAC_PI_2)]);
                    }
                    Task::Segment => coefficients.extend((start..c).map(at)),
                    _ => {}
                }
                rows.push(p);
            }
            if self.task == Task::Segment && !rows.is_empty() {
                let basis = proto.unwrap().narrow(0, b, 1)?.reshape(&[32, 4 * h * w])?;
                let coeff = Tensor::from_f32_values(coefficients, vec![rows.len(), 32])?;
                let logits = coeff.matmul(&basis)?.data();
                ensure!(logits.iter().all(|v| v.is_finite()), "invalid mask logits");
                for (p, values) in rows.iter_mut().zip(logits.chunks_exact(4 * h * w)) {
                    p.mask = Some(mask(values, w * 2, h * 2, p.detection.xyxy, upsample));
                }
                if upsample {
                    rows.retain(|p| p.mask.as_ref().unwrap().as_raw().iter().any(|&x| x > 0));
                }
            }
            out.push(rows);
        }
        Ok(out)
    }
}

fn mask(values: &[f64], w: usize, h: usize, xyxy: [f32; 4], upsample: bool) -> GrayImage {
    let scale = if upsample { 4 } else { 1 };
    let (width, height) = (w * scale, h * scale);
    let [x1, y1, x2, y2] = xyxy.map(|v| (v * scale as f32 / 4.).ceil() as usize);
    let mut out = GrayImage::new(width as u32, height as u32);
    let axis = |i: usize, len: usize| {
        let v = ((i as f32 + 0.5) / scale as f32 - 0.5).clamp(0., (len - 1) as f32);
        (v as usize, (v as usize + 1).min(len - 1), v.fract())
    };
    let blend = |a: f32, b: f32, t: f32| a * (1. - t) + b * t;
    for y in y1..y2.min(height) {
        let (top, bottom, v) = axis(y, h);
        for x in x1..x2.min(width) {
            let (left, right, u) = axis(x, w);
            let row =
                |j: usize| blend(values[j * w + left] as f32, values[j * w + right] as f32, u);
            if blend(row(top), row(bottom), v) > 0. {
                out[(x as u32, y as u32)][0] = 255;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use xiyiml::DType;
    #[test]
    fn two_classes_at_same_anchor_survive() -> Result<()> {
        let p3 = Tensor::full(&[1, 6, 4, 4], -50., DType::F32)?;
        let mut v = p3.data();
        for (i, score) in [1., 2., 3., 4., 8., 9.].into_iter().enumerate() {
            v[i * 16 + 6] = score;
        }
        p3.assign(&v)?;
        let maps = [
            p3,
            Tensor::full(&[1, 6, 2, 2], -20., DType::F32)?,
            Tensor::full(&[1, 6, 1, 1], -20., DType::F32)?,
        ];
        let out = decode(&maps, 0.25, 300)?;
        assert_eq!(out[0].len(), 2);
        assert_eq!(out[0][0].class, 1);
        assert_eq!(out[0][1].xyxy, [12., -4., 44., 44.]);
        assert_eq!(decode(&maps, 0.25, 1)?[0].len(), 1);
        Ok(())
    }

    fn example(extras: &[f64]) -> Result<[Tensor; 3]> {
        let c = 5 + extras.len();
        let p3 = Tensor::full(&[1, c, 4, 4], -50., DType::F32)?;
        let mut v = p3.data();
        // The selected cell has center (12, 12) and distances [1, 1, 3, 2].
        for (ch, &value) in [1., 1., 3., 2., 10.].iter().chain(extras).enumerate() {
            v[ch * 16 + 5] = value;
        }
        p3.assign(&v)?;
        Ok([
            p3,
            Tensor::full(&[1, c, 2, 2], -50., DType::F32)?,
            Tensor::full(&[1, c, 1, 1], -50., DType::F32)?,
        ])
    }
    #[test]
    fn pose26_uses_raw_offsets_and_sigmoid_visibility() -> Result<()> {
        let head = Head {
            task: Task::Pose,
            nc: 1,
            shape: [2, 3],
        };
        let maps = example(&[1., -0.25, 0., 2., 0.5, 2.])?;
        let rows = head.decode(&maps, None, 0.5, 300, true)?;
        assert_eq!(rows[0].len(), 1);
        let k = &rows[0][0].keypoints;
        assert_eq!(k[0], [20., 10., 0.5]);
        assert_eq!(k[1], [28., 16., sigmoid(2.)]);
        Ok(())
    }
    #[test]
    fn obb26_rotates_offsets_before_angle_normalization() -> Result<()> {
        let head = Head {
            task: Task::Obb,
            nc: 1,
            shape: [0, 0],
        };
        let maps = example(&[std::f64::consts::FRAC_PI_2])?;
        let rows = head.decode(&maps, None, 0.5, 300, true)?;
        let box5 = rows[0][0].obb.unwrap();
        for (v, e) in box5.into_iter().zip([8., 20., 24., 32., 0.]) {
            assert!((v - e).abs() < 1e-5);
        }
        Ok(())
    }
    #[test]
    fn prototype_mask_combines_coefficients_then_crops() -> Result<()> {
        let head = Head {
            task: Task::Segment,
            nc: 1,
            shape: [0, 0],
        };
        let mut coeff = [0.; 32];
        coeff[1] = 1.;
        let maps = example(&coeff)?;
        let mut values = vec![-1.; 32 * 8 * 8];
        values[64..128].fill(1.);
        let basis = Tensor::from_f32_values(values, vec![1, 32, 8, 8])?;
        let rows = head.decode(&maps, Some(&basis), 0.5, 300, true)?;
        let mask = rows[0][0].mask.as_ref().unwrap();
        assert_eq!(mask.dimensions(), (32, 32));
        assert_eq!(mask.as_raw().iter().filter(|&&v| v > 0).count(), 28 * 24);
        assert_eq!(mask[(4, 4)][0], 255);
        assert_eq!(mask[(4, 28)][0], 0);
        Ok(())
    }
}
