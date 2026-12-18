//! YOLO26 semantic segmentation. Logits stay at the head resolution. A fused
//! XiyiML autograd operation interpolates one pixel at a time, avoiding a
//! full-resolution one-hot target and per-class interpolation graphs.
use anyhow::{Result, ensure};
use image::GrayImage;
use xiyiml::Tensor;

const IGNORE: u8 = 255;
const CITYSCAPES: [f64; 19] = [
    0.8373, 0.918, 0.866, 1.0345, 1.0166, 0.9969, 0.9754, 1.0489, 0.8786, 1.0023, 0.9539, 0.9843,
    1.1116, 0.9037, 1.0865, 1.0955, 1.0865, 1.1529, 1.0507,
];

type Stencil = [(usize, f64); 4];

struct Raster {
    data: Vec<f64>,
    batch: usize,
    nc: usize,
    plane: usize,
    x: Vec<(usize, usize, f64)>,
    y: Vec<(usize, usize, f64)>,
}

impl Raster {
    fn new(input: &Tensor, size: usize) -> Result<Self> {
        let shape = input.shape();
        ensure!(
            shape.len() == 4
                && !shape.contains(&0)
                && shape[1] <= 255
                && input.dtype().is_floating(),
            "expected [B,C,H,W] floating logits with 1..=255 classes, got {shape:?}"
        );
        let (batch, nc, h, w) = (shape[0], shape[1], shape[2], shape[3]);
        ensure!(
            size > 0
                && u32::try_from(size).is_ok()
                && size
                    .checked_mul(size)
                    .and_then(|p| p.checked_mul(batch))
                    .is_some(),
            "invalid semantic mask size"
        );
        let data = input.data();
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "non-finite semantic logits"
        );
        // Half-pixel centers, border replication, align_corners=false.
        let axis = |length: usize, step: usize| {
            (0..size)
                .map(|i| {
                    let p = ((i as f64 + 0.5) * length as f64 / size as f64 - 0.5)
                        .clamp(0., (length - 1) as f64);
                    let a = p as usize;
                    (a * step, (a + 1).min(length - 1) * step, p - a as f64)
                })
                .collect()
        };
        Ok(Self {
            data,
            batch,
            nc,
            plane: h * w,
            x: axis(w, 1),
            y: axis(h, w),
        })
    }

    /// Read all channel logits, returning the four source positions for the adjoint.
    fn read(&self, pixel: usize, logits: &mut [f64]) -> Stencil {
        let size = self.x.len();
        let b = pixel / (size * size);
        let (x0, x1, fx) = self.x[pixel % size];
        let (y0, y1, fy) = self.y[pixel / size % size];
        let base = b * self.nc * self.plane;
        let stencil = [
            (base + y0 + x0, (1. - fx) * (1. - fy)),
            (base + y0 + x1, fx * (1. - fy)),
            (base + y1 + x0, (1. - fx) * fy),
            (base + y1 + x1, fx * fy),
        ];
        for (c, v) in logits.iter_mut().enumerate() {
            *v = stencil
                .iter()
                .map(|&(i, w)| w * self.data[i + c * self.plane])
                .sum();
        }
        stencil
    }

    fn scatter(&self, stencil: Stencil, dz: &[f64], dx: &mut [f64]) {
        for (c, &value) in dz.iter().enumerate() {
            for (j, w) in stencil {
                dx[j + c * self.plane] += w * value;
            }
        }
    }
}

/// Replace logits by probabilities and return stable per-pixel CE or BCE.
fn cross_entropy(p: &mut [f64], target: usize) -> f64 {
    if p.len() == 1 {
        let z = p[0];
        p[0] = 1. / (1. + (-z).exp());
        return z.max(0.) - z * target as f64 + (-z.abs()).exp().ln_1p();
    }
    let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let gap = max - p[target];
    let mut total = 0.;
    for v in &mut *p {
        *v = (*v - max).exp();
        total += *v;
    }
    for v in p {
        *v /= total;
    }
    gap + total.ln()
}

/// CE is normalized by the sum of valid class weights. Dice is averaged over
/// classes, pooling spatial dimensions and the entire batch before division.
fn branch(
    input: &Tensor,
    labels: &[u8],
    size: usize,
    cityscapes: bool,
    dice: bool,
) -> Result<Tensor> {
    let raster = Raster::new(input, size)?;
    let nc = raster.nc;
    ensure!(
        labels.len() == raster.batch * size * size,
        "semantic label count does not match logits and output size"
    );
    let weight = |id: usize| {
        if cityscapes && nc == CITYSCAPES.len() {
            CITYSCAPES[id]
        } else {
            1.
        }
    };
    let target = |c: usize, id: usize| f64::from(if nc == 1 { id == 1 } else { id == c });
    let pixels = || {
        labels
            .iter()
            .enumerate()
            .filter_map(|(i, &id)| (id != IGNORE).then_some((i, id as usize)))
    };
    let mut p = vec![0.; nc];
    let mut numerator = vec![1.; nc];
    let mut denominator = vec![1.; nc];
    let track = input.requires_grad() && xiyiml::is_grad_enabled();
    let mut dx = vec![0.; if track { input.numel() } else { 0 }];
    let (mut ce, mut mass) = (0., 0.);
    for (i, id) in pixels() {
        ensure!(
            id < nc.max(2),
            "invalid semantic class {id} for {nc} channels"
        );
        let stencil = raster.read(i, &mut p);
        let w = weight(id);
        ce += w * cross_entropy(&mut p, id);
        mass += w;
        if dice {
            for (den, prob) in denominator.iter_mut().zip(&p) {
                *den += prob;
            }
            if nc != 1 || id == 1 {
                let c = id.min(nc - 1);
                numerator[c] += 2. * p[c];
                denominator[c] += 1.;
            }
        } else if track {
            // CE-only auxiliary logits need just one pass. Normalize by
            // the total valid weight after visiting the last pixel.
            for (c, prob) in p.iter_mut().enumerate() {
                *prob = (*prob - target(c, id)) * w;
            }
            raster.scatter(stencil, &p, &mut dx);
        }
    }
    if mass == 0. {
        mass = 1.;
    }
    let mut value = ce / mass;
    if dice {
        value += (0..nc)
            .map(|c| 1. - numerator[c] / denominator[c])
            .sum::<f64>()
            / nc as f64;
    }

    // Keep just the low-resolution derivative, as in XiyiML's CE kernel.
    // A second streaming pass avoids retaining B*C*size*size probabilities.
    if track && dice {
        let mut dp = vec![0.; nc];
        for (i, id) in pixels() {
            let stencil = raster.read(i, &mut p);
            cross_entropy(&mut p, id);
            let mut dot = 0.;
            for c in 0..nc {
                let den = denominator[c];
                dp[c] = (numerator[c] / den - 2. * target(c, id)) / (den * nc as f64);
                dot += p[c] * dp[c];
            }
            let w = weight(id) / mass;
            for c in 0..nc {
                // The sigmoid and softmax Jacobians both yield p*(dp-dot)
                // here, since a binary head represents only the foreground.
                dp[c] = (p[c] - target(c, id)) * w + p[c] * (dp[c] - dot);
            }
            raster.scatter(stencil, &dp, &mut dx);
        }
    }
    Ok(Tensor::operation(
        vec![value],
        vec![],
        vec![input.clone()],
        move |grad| {
            let scale = if dice { grad[0] } else { grad[0] / mass };
            Ok(vec![dx.iter().map(|v| v * scale).collect()])
        },
    )?)
}

/// Batch-scaled CE + Dice, with 0.4 CE from the optional auxiliary head.
/// Labels contain one class ID per pixel, row-major, and 255 means ignore.
pub fn loss(
    main: &Tensor,
    aux: Option<&Tensor>,
    labels: &[u8],
    size: usize,
    cityscapes: bool,
) -> Result<Tensor> {
    let mut total = branch(main, labels, size, cityscapes, true)?;
    if let Some(aux) = aux {
        ensure!(
            aux.shape().get(..2) == main.shape().get(..2),
            "auxiliary semantic batch or channels mismatch"
        );
        total = total.add(&branch(aux, labels, size, cityscapes, false)?.scale(0.4)?)?;
    }
    Ok(total.scale(main.shape()[0] as f64)?)
}

/// Resize logits before classification. Single-channel logits use a strict
/// zero threshold. Ties in multi-class predictions choose the first class.
pub fn decode(main: &Tensor, size: usize) -> Result<Vec<GrayImage>> {
    let r = Raster::new(main, size)?;
    let mut logits = vec![0.; r.nc];
    let mut images = Vec::with_capacity(r.batch);
    for b in 0..r.batch {
        let mut image = GrayImage::new(size as u32, size as u32);
        for (i, v) in image.as_mut().iter_mut().enumerate() {
            r.read(b * size * size + i, &mut logits);
            if r.nc == 1 {
                *v = u8::from(logits[0] > 0.);
            } else {
                let mut best = 0;
                for c in 1..r.nc {
                    if logits[c] > logits[best] {
                        best = c;
                    }
                }
                *v = best as u8;
            }
        }
        images.push(image);
    }
    Ok(images)
}

#[derive(Clone, Debug, Default)]
struct Counts {
    gt: u64,
    predicted: u64,
    correct: u64,
}

/// Dataset-wide counts for pixel accuracy and mean IoU.
#[derive(Debug, Default)]
pub struct Metrics {
    nc: usize,
    counts: Vec<Counts>,
}

impl Metrics {
    pub fn update(&mut self, pred: &[GrayImage], labels: &[u8], nc: usize) -> Result<()> {
        ensure!(
            (1..=255).contains(&nc) && (self.nc == 0 || self.nc == nc),
            "invalid or inconsistent number of semantic classes"
        );
        ensure!(
            pred.iter().map(|image| image.as_raw().len()).sum::<usize>() == labels.len(),
            "semantic metrics pixel count mismatch"
        );
        self.nc = nc;
        self.counts.resize(nc.max(2), Counts::default());
        for (&p, &t) in pred.iter().flat_map(|image| image.as_raw()).zip(labels) {
            let (p, t) = (p as usize, t as usize);
            if p >= self.counts.len() || t >= self.counts.len() {
                continue;
            }
            self.counts[t].gt += 1;
            self.counts[p].predicted += 1;
            self.counts[t].correct += u64::from(p == t);
        }
        Ok(())
    }
    /// Overall pixel accuracy, then mean IoU over classes present in the ground
    /// truth. For a binary head, only foreground contributes to IoU.
    pub fn compute(&self) -> (f64, f64) {
        let (mut correct, mut pixels, mut sum, mut classes) = (0, 0, 0., 0);
        for (c, v) in self.counts.iter().enumerate() {
            correct += v.correct;
            pixels += v.gt;
            if v.gt != 0 && (self.nc != 1 || c == 1) {
                sum += v.correct as f64 / (v.gt + v.predicted - v.correct) as f64;
                classes += 1;
            }
        }
        (
            correct as f64 / pixels.max(1) as f64,
            sum / classes.max(1) as f64,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xiyiml::DType;

    fn close(v: f64, expected: f64) {
        assert!((v - expected).abs() < 3e-6, "{v} vs {expected}");
    }

    // Ultralytics 8.4.244 SemanticSegmentationLoss, CPU FP32. Two images,
    // asymmetric spatial shapes on the main head, one ignored column.
    fn check(
        nc: usize,
        city: bool,
        value: f64,
        grads: [[f64; 3]; 2],
        checksum: usize,
    ) -> Result<()> {
        let matrix = |h: usize, w: usize, offset: usize| -> Result<Tensor> {
            let data = (0..2 * nc * h * w)
                .map(|i| (((i * 17 + offset) % 101) as f32 / 27. - 1.) as f64)
                .collect();
            let t = Tensor::new_with_dtype(data, [2, nc, h, w], DType::F32)?;
            t.set_requires_grad(true)?;
            Ok(t)
        };
        let (a, b) = (matrix(3, 4, 9)?, matrix(2, 2, 21)?);
        let gt: Vec<u8> = (0..98)
            .map(|i| {
                if i % 7 == 0 {
                    IGNORE
                } else {
                    ((i * 5 + 3) % nc.max(2)) as u8
                }
            })
            .collect();
        let out = loss(&a, Some(&b), &gt, 7, city)?;
        close(out.item()?, value);
        out.backward()?;
        for (t, [norm, first, last]) in [&a, &b].into_iter().zip(grads) {
            let g = t.grad().unwrap();
            close(g.iter().map(|x| x.abs()).sum(), norm);
            close(g[0], first);
            close(*g.last().unwrap(), last);
        }
        let pred = decode(&a, 7)?;
        assert_eq!(pred.len(), 2);
        let sum = pred
            .iter()
            .flat_map(|m| m.as_raw())
            .enumerate()
            .map(|(j, &x)| (j + 1) * x as usize)
            .sum::<usize>();
        assert_eq!(sum, checksum);
        Ok(())
    }

    #[test]
    fn binary_reference() -> Result<()> {
        check(
            1,
            false,
            3.19475937,
            [
                [0.31419164, 0.00190010, 0.03532247],
                [0.10498251, 0.00389880, 0.00788088],
            ],
            4309,
        )
    }

    #[test]
    fn multiclass_reference() -> Result<()> {
        check(
            4,
            false,
            5.65530968,
            [
                [0.79793394, -0.00969679, 0.01086543],
                [0.36367083, -0.01390945, -0.00946391],
            ],
            14184,
        )
    }

    #[test]
    fn cityscapes_reference() -> Result<()> {
        check(
            19,
            true,
            10.58255386,
            [
                [2.42850804, 0.00142455, 0.00637068],
                [0.58290243, 0.00157526, 0.00276708],
            ],
            53639,
        )
    }

    #[test]
    fn all_ignored_stays_in_graph_and_ties_choose_zero() -> Result<()> {
        for nc in [1, 3] {
            let logits = Tensor::full(&[1, nc, 1, 2], 0., DType::F32)?;
            logits.set_requires_grad(true)?;
            let v = loss(&logits, None, &[IGNORE; 9], 3, false)?;
            assert_eq!(v.item()?, 0.);
            v.backward()?;
            assert!(logits.grad().unwrap().iter().all(|&v| v == 0.));
            assert_eq!(decode(&logits, 3)?[0].as_raw(), &[0; 9]);
            assert!(loss(&logits, None, &[4; 9], 3, false).is_err());
            assert!(loss(&logits, None, &[0; 8], 3, false).is_err());
        }
        Ok(())
    }

    #[test]
    fn metrics_accumulate_over_images_and_ignore_absent_classes() -> Result<()> {
        let a = GrayImage::from_raw(2, 2, vec![0, 2, 1, 2]).unwrap();
        let b = GrayImage::from_raw(2, 2, vec![0, 1, 1, 1]).unwrap();
        let mut m = Metrics::default();
        assert_eq!(m.compute(), (0., 0.));
        m.update(&[a], &[0, 1, 1, IGNORE], 3)?;
        m.update(std::slice::from_ref(&b), &[0, 0, 1, 1], 3)?;
        let (acc, miou) = m.compute();
        close(acc, 5. / 7.);
        close(miou, (2. / 3. + 3. / 5.) / 2.);
        assert!(m.update(&[], &[], 2).is_err());
        let mut binary = Metrics::default();
        binary.update(&[b], &[0, 0, 1, 1], 1)?;
        let (acc, iou) = binary.compute();
        close(acc, 0.75);
        close(iou, 2. / 3.);
        Ok(())
    }
}
