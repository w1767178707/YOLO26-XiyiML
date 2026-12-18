//! Structured predictions with image-space masks, skeletons and rotated regions.
use super::{Detection, Letterbox, draw_regions};
use image::{GrayImage, Luma, Rgb, RgbImage, imageops};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Prediction {
    #[serde(flatten)]
    pub detection: Detection,
    /// Binary instance mask in input pixels. Saved separately by the CLI.
    #[serde(skip)]
    pub mask: Option<GrayImage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub keypoints: Vec<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub obb: Option<[f32; 5]>,
}

impl From<Detection> for Prediction {
    fn from(detection: Detection) -> Self {
        Self {
            detection,
            mask: None,
            keypoints: Vec::new(),
            obb: None,
        }
    }
}

impl Letterbox {
    pub fn restore_predictions(&self, predictions: &mut [Prediction], imgsz: usize) {
        for p in predictions {
            self.restore(std::slice::from_mut(&mut p.detection));
            for [x, y, _] in &mut p.keypoints {
                *x = ((*x - self.left as f32) / self.gain).clamp(0., self.width as f32);
                *y = ((*y - self.top as f32) / self.gain).clamp(0., self.height as f32);
            }
            if let Some([cx, cy, w, h, _]) = &mut p.obb {
                *cx = (*cx - self.left as f32) / self.gain;
                *cy = (*cy - self.top as f32) / self.gain;
                *w /= self.gain;
                *h /= self.gain;
            }
            if let Some(mask) = p.mask.take() {
                let n = imgsz as u32;
                let input = if mask.dimensions() == (n, n) {
                    mask
                } else {
                    imageops::resize(&mask, n, n, imageops::FilterType::Nearest)
                };
                p.mask = Some(self.restore_semantic(&input));
            }
        }
    }

    /// Undo square letterboxing. Nearest-neighbor preserves integer class IDs.
    pub fn restore_semantic(&self, mask: &GrayImage) -> GrayImage {
        let [w, h] = self.resized;
        let crop = imageops::crop_imm(mask, self.left, self.top, w, h);
        imageops::resize(
            &*crop,
            self.width,
            self.height,
            imageops::FilterType::Nearest,
        )
    }
}

fn dot(image: &mut RgbImage, x: i64, y: i64, r: i64, color: Rgb<u8>) {
    if x < -r || y < -r || x >= i64::from(image.width()) + r || y >= i64::from(image.height()) + r {
        return;
    }
    for oy in -r..=r {
        for ox in -r..=r {
            if ox * ox + oy * oy > r * r {
                continue;
            }
            if (0..image.width() as i64).contains(&(x + ox))
                && (0..image.height() as i64).contains(&(y + oy))
            {
                image.put_pixel((x + ox) as u32, (y + oy) as u32, color);
            }
        }
    }
}

// Clip a segment to bound work even for predictions far beyond the viewport.
pub(super) fn line(image: &mut RgbImage, a: [f32; 2], b: [f32; 2], width: u32, color: Rgb<u8>) {
    let d = [b[0] - a[0], b[1] - a[1]];
    let (mut lo, mut hi) = (0f32, 1f32);
    for (i, dim) in [image.width(), image.height()].into_iter().enumerate() {
        if !a[i].is_finite() || !d[i].is_finite() {
            return;
        }
        if d[i] == 0. {
            if !(0.0..dim as f32).contains(&a[i]) {
                return;
            }
        } else {
            let l = -a[i] / d[i];
            let r = (dim as f32 - 1. - a[i]) / d[i];
            lo = lo.max(l.min(r));
            hi = hi.min(l.max(r));
        }
    }
    if hi < lo {
        return;
    }
    let steps = (d[0].abs().max(d[1].abs()) * (hi - lo)).ceil().max(1.) as usize;
    for i in 0..=steps.min((image.width().max(image.height()) as usize) + 1) {
        let t = lo + (hi - lo) * i as f32 / steps as f32;
        let round = |axis: usize| (a[axis] + t * d[axis]).round() as i64;
        dot(image, round(0), round(1), i64::from(width / 2), color);
    }
}

fn skeleton(image: &mut RgbImage, points: &[[f32; 3]]) {
    // COCO person topology. Other pose schemas use points only.
    const LINKS: [[usize; 2]; 19] = [
        [15, 13],
        [13, 11],
        [16, 14],
        [14, 12],
        [11, 12],
        [5, 11],
        [6, 12],
        [5, 6],
        [5, 7],
        [6, 8],
        [7, 9],
        [8, 10],
        [1, 2],
        [0, 1],
        [0, 2],
        [1, 3],
        [2, 4],
        [3, 5],
        [4, 6],
    ];
    let size = image.width().max(image.height()).div_ceil(320).clamp(2, 6);
    let color = |i: usize| {
        if i < 5 {
            Rgb([255, 213, 80])
        } else if i % 2 == 1 {
            Rgb([92, 255, 160])
        } else {
            Rgb([255, 112, 112])
        }
    };
    if points.len() == 17 {
        for [i, j] in LINKS {
            let [x, y, v] = points[i];
            let [a, b, w] = points[j];
            if v >= 0.5 && w >= 0.5 {
                line(image, [x, y], [a, b], size, color(i));
            }
        }
    }
    for (i, &[x, y, v]) in points.iter().enumerate() {
        if v >= 0.5 && x >= 0. && x < image.width() as f32 && y >= 0. && y < image.height() as f32 {
            dot(
                image,
                x.round() as i64,
                y.round() as i64,
                i64::from(size + 2),
                Rgb([11, 19, 34]),
            );
            dot(
                image,
                x.round() as i64,
                y.round() as i64,
                i64::from(size + 1),
                color(i),
            );
        }
    }
}

pub fn draw_predictions(image: &mut RgbImage, predictions: &[Prediction], names: &[String]) {
    for (i, p) in predictions.iter().enumerate().rev() {
        let Some(mask) = &p.mask else {
            continue;
        };
        let color = super::region_color(i).map(u16::from);
        for (x, y, &Luma([v])) in mask.enumerate_pixels() {
            if v == 0 || x >= image.width() || y >= image.height() {
                continue;
            }
            let dest = image.get_pixel_mut(x, y);
            for (ch, c) in dest.0.iter_mut().zip(color) {
                *ch = ((u16::from(*ch) * 3 + c * 2) / 5) as u8;
            }
        }
    }
    let detections: Vec<_> = predictions.iter().map(|p| p.detection).collect();
    let oriented: Vec<_> = predictions.iter().map(|p| p.obb).collect();
    draw_regions(
        image,
        &detections,
        names,
        &oriented,
        predictions.iter().any(|p| p.mask.is_some()),
    );
    for p in predictions.iter().rev() {
        skeleton(image, &p.keypoints);
    }
}
