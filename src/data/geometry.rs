//! Pixel-space labels, polygon clipping, rasterization and oriented-box fitting.
use super::{Dataset, Target, semantic::Masks};
use crate::Task;
use anyhow::{Result, ensure};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

#[derive(Debug, Clone, PartialEq)]
pub struct Label {
    pub target: Target,
    /// Original instance outline after image-space transforms.
    pub polygon: Vec<[f32; 2]>,
    /// [x, y, visibility] in input pixels. 0 = absent, 1 = occluded, 2 = visible.
    pub keypoints: Vec<[f32; 3]>,
    /// Center, dimensions, clockwise image-space rotation in radians.
    pub obb: Option<[f32; 5]>,
}

impl From<Target> for Label {
    fn from(target: Target) -> Self {
        Self {
            target,
            polygon: Vec::new(),
            keypoints: Vec::new(),
            obb: None,
        }
    }
}

/// Convert an xywhr rectangle to four corners in image coordinates.
pub fn obb_corners([cx, cy, w, h, r]: [f32; 5]) -> [[f32; 2]; 4] {
    let (s, c) = r.sin_cos();
    [[1., 1.], [1., -1.], [-1., -1.], [-1., 1.]].map(|[x, y]| {
        [
            cx + (c * x * w - s * y * h) * 0.5,
            cy + (s * x * w + c * y * h) * 0.5,
        ]
    })
}

fn bounds(points: &[[f32; 2]]) -> [f32; 4] {
    let mut b = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for &[x, y] in points {
        b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
    }
    b
}

fn area(points: &[[f32; 2]]) -> f32 {
    let mut sum = 0f64;
    for (a, b) in edges(points) {
        sum += f64::from(a[0]) * f64::from(b[1]) - f64::from(a[1]) * f64::from(b[0]);
    }
    (sum.abs() * 0.5) as f32
}

fn edges(points: &[[f32; 2]]) -> impl Iterator<Item = ([f32; 2], [f32; 2])> + '_ {
    points
        .iter()
        .copied()
        .zip(points.iter().copied().cycle().skip(1))
}

// Clip complete edges, including edges that cross the frame with both endpoints outside.
fn clip(polygon: &mut Vec<[f32; 2]>, size: [f32; 2]) {
    for (axis, bound, sign) in [
        (0, 0., 1.),
        (0, size[0], -1.),
        (1, 0., 1.),
        (1, size[1], -1.),
    ] {
        let inside = |p: [f32; 2]| (p[axis] - bound) * sign >= 0.;
        if polygon.iter().copied().all(inside) {
            continue;
        }
        let mut result = Vec::with_capacity(polygon.len() + 2);
        for (a, b) in edges(polygon) {
            if inside(a) {
                result.push(a);
            }
            if inside(a) != inside(b) {
                let t = (bound - a[axis]) / (b[axis] - a[axis]);
                let mut p = [bound; 2];
                let j = 1 - axis;
                p[j] = (b[j] - a[j]).mul_add(t, a[j]);
                result.push(p);
            }
        }
        *polygon = result;
    }
}

// Fit along a fixed orthogonal basis. Keep the long side first as in Ultralytics.
// Square boxes have equivalent orthogonal directions.
fn fit(points: &[[f32; 2]], mut theta: f32) -> [f32; 5] {
    let (s, c) = theta.sin_cos();
    let aligned: Vec<_> = points
        .iter()
        .map(|[x, y]| [x * c + y * s, y * c - x * s])
        .collect();
    let [u1, v1, u2, v2] = bounds(&aligned);
    let (u, v) = ((u1 + u2) / 2., (v1 + v2) / 2.);
    let (mut w, mut h) = (u2 - u1, v2 - v1);
    if w < h {
        std::mem::swap(&mut w, &mut h);
        theta += FRAC_PI_2;
    }
    theta = (theta + FRAC_PI_4).rem_euclid(PI) - FRAC_PI_4;
    [u * c - v * s, u * s + v * c, w, h, theta]
}

fn min_rect(points: &[[f32; 2]]) -> [f32; 5] {
    // An edge of the convex hull supports a minimum-area rectangle. Test every
    // pair on these small, possibly clipped quadrilaterals to include all hull edges.
    let mut best = [0.; 5];
    let mut min_area = f32::INFINITY;
    for (i, &a) in points.iter().enumerate() {
        for &b in &points[..i] {
            if a == b {
                continue;
            }
            let r = fit(points, (a[1] - b[1]).atan2(a[0] - b[0]));
            let a = r[2] * r[3];
            if a < min_area {
                min_area = a;
                best = r;
            }
        }
    }
    best
}

impl Label {
    /// Rasterize an instance at pixel centers to a row-major 0/1 mask.
    /// For stride-4 prototypes pass scale=0.25 and the prototype dimensions.
    pub fn mask(&self, width: usize, height: usize, scale: f32) -> Vec<u8> {
        let mut mask = vec![0; width * height];
        self.rasterize(width, height, scale, |run| mask[run].fill(1));
        mask
    }

    /// Report horizontal runs in a flattened mask without allocating a full image per object.
    pub(super) fn rasterize(
        &self,
        width: usize,
        height: usize,
        scale: f32,
        mut fill: impl FnMut(std::ops::Range<usize>),
    ) {
        if self.polygon.len() < 3 || scale <= 0. || !scale.is_finite() {
            return;
        }
        let [_, lo, _, hi] = bounds(&self.polygon);
        let mut intersections = Vec::new();
        for row in ((lo * scale).floor() as usize)..((hi * scale).ceil() as usize).min(height) {
            let y = (row as f32 + 0.5) / scale;
            intersections.clear();
            for ([x0, y0], [x1, y1]) in edges(&self.polygon) {
                if (y0 > y) != (y1 > y) {
                    intersections.push((x0 + (x1 - x0) * ((y - y0) / (y1 - y0))) * scale);
                }
            }
            intersections.sort_unstable_by(f32::total_cmp);
            for &[l, r] in intersections.as_chunks::<2>().0 {
                let first = ((l - 0.5).ceil() as usize).min(width);
                let last = ((r - 0.5).ceil() as usize).min(width);
                if first < last {
                    fill(row * width + first..row * width + last);
                }
            }
        }
    }

    /// Transform from the previous frame, then clip to the destination canvas.
    /// Retain the visible polygon for subsequent crops and fit OBBs in pixel space.
    pub(super) fn transform(&mut self, scale: [f32; 2], shift: [f32; 2], dst: [f32; 2]) -> bool {
        let [sx, sy] = scale;
        let [dx, dy] = shift;
        for p in &mut self.keypoints {
            if p[2] == 0. {
                continue;
            }
            let (x, y) = (p[0] * sx + dx, p[1] * sy + dy);
            if x < 0. || x > dst[0] || y < 0. || y > dst[1] {
                *p = [0.; 3];
            } else {
                p[0] = x;
                p[1] = y;
            }
        }
        if self.polygon.is_empty() {
            for [x, y] in self.target.xyxy.as_chunks_mut::<2>().0 {
                *x = (*x * sx + dx).clamp(0., dst[0]);
                *y = (*y * sy + dy).clamp(0., dst[1]);
            }
        } else {
            for [x, y] in &mut self.polygon {
                *x = *x * sx + dx;
                *y = *y * sy + dy;
            }
            clip(&mut self.polygon, dst);
            if self.polygon.len() < 3 || area(&self.polygon) < 1e-5 {
                return false;
            }
            self.target.xyxy = bounds(&self.polygon);
            if self.obb.is_some() {
                self.obb = Some(min_rect(&self.polygon));
            }
        }
        let [x, y, r, b] = self.target.xyxy;
        x < r && y < b
    }

    pub(super) fn flip(&mut self, width: f32, flip_idx: &[usize]) {
        let [x, y, r, b] = self.target.xyxy;
        self.target.xyxy = [width - r, y, width - x, b];
        for p in &mut self.polygon {
            p[0] = width - p[0];
        }
        if let Some(obb) = &mut self.obb {
            obb[0] = width - obb[0];
            obb[4] = (FRAC_PI_4 - obb[4]).rem_euclid(PI) - FRAC_PI_4;
        }
        if !self.keypoints.is_empty() {
            for p in &mut self.keypoints {
                if p[2] > 0. {
                    p[0] = width - p[0];
                }
            }
            self.keypoints = flip_idx.iter().map(|&i| self.keypoints[i]).collect();
        }
    }
}

impl Dataset {
    pub(super) fn parse(&self, batch: usize, values: &[f32]) -> Result<Label> {
        ensure!(
            values.len() >= 5 && values.iter().all(|x| x.is_finite()),
            "invalid or truncated annotation"
        );
        let class = values[0];
        let (task, nc) = match self.semantic {
            Some(Masks::Polygon(nc)) => (Task::Segment, nc),
            _ => (self.task, self.names.len()),
        };
        ensure!(
            class.fract() == 0. && class >= 0. && (class as usize) < nc,
            "invalid class {class}"
        );
        let mut label = Label::from(Target {
            batch,
            class: class as usize,
            xyxy: [0.; 4],
        });
        let normalized = |v: f32| (0.0..=1.).contains(&v);
        match task {
            Task::Semantic => anyhow::bail!("expected an image mask for semantic labels"),
            Task::Detect | Task::Pose => {
                let [n, d] = self.keypoint_shape;
                ensure!(
                    values.len() == 5 + n * d,
                    "expected {} columns, got {}",
                    5 + n * d,
                    values.len()
                );
                let (x, y, w, h) = (values[1], values[2], values[3], values[4]);
                ensure!(
                    [x, y, w, h].into_iter().all(normalized) && w > 0. && h > 0.,
                    "expected normalized box"
                );
                label.target.xyxy =
                    [x - w / 2., y - h / 2., x + w / 2., y + h / 2.].map(|v| v.clamp(0., 1.));
                if n != 0 {
                    for point in values[5..].chunks_exact(d) {
                        let (x, y) = (point[0], point[1]);
                        let visibility = if d == 3 {
                            point[2]
                        } else if x < 0. || y < 0. {
                            0.
                        } else {
                            1.
                        };
                        ensure!(
                            matches!(visibility, 0.0 | 1.0 | 2.0),
                            "expected visibility 0, 1 or 2"
                        );
                        if visibility == 0. {
                            label.keypoints.push([0.; 3]);
                        } else {
                            ensure!(
                                normalized(x) && normalized(y),
                                "expected normalized keypoint"
                            );
                            label.keypoints.push([x, y, visibility]);
                        }
                    }
                }
            }
            Task::Segment | Task::Obb => {
                let coords = &values[1..];
                ensure!(
                    coords.len() >= 6 && coords.len().is_multiple_of(2),
                    "expected at least three xy vertices"
                );
                if task == Task::Obb {
                    // DOTA tiles can contain corners beyond their boundaries.
                    ensure!(
                        coords.len() == 8 && coords.iter().all(|v| (-1.0..=2.).contains(v)),
                        "expected four normalized OBB corners"
                    );
                    label.obb = Some([0.; 5]); // fitted after scaling to the actual image aspect ratio
                } else {
                    ensure!(
                        coords.iter().copied().all(normalized),
                        "expected normalized polygon"
                    );
                }
                label.polygon = coords.as_chunks::<2>().0.to_vec();
                if task == Task::Obb {
                    // Prevent the protruding part of a DOTA tile from labeling a
                    // neighboring image in a mosaic, or the letterbox padding.
                    clip(&mut label.polygon, [1.; 2]);
                }
                ensure!(area(&label.polygon) > 0., "degenerate annotation polygon");
                label.target.xyxy = bounds(&label.polygon);
            }
        }
        Ok(label)
    }
}
