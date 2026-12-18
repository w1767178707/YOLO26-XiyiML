//! Instance-mask-aware assignment, crop-normalized mask BCE and semantic BCE+Dice.
use super::{Candidate, Positive, Target};
use crate::data::Label;
use anyhow::{Result, ensure};
use xiyiml::{
    Tensor,
    loss::{
        BinaryCrossEntropyOptions, Reduction, binary_cross_entropy_with_logits,
        binary_cross_entropy_with_logits_options,
    },
};

pub(super) struct Segment<'a> {
    pub proto: &'a Tensor,
    semantic: &'a Tensor,
    // Flat global GT indices for overlapping masks, MAX means background.
    owner: Vec<usize>,
    areas: Vec<usize>,
    width: usize,
    height: usize,
}
fn crop(rect: [f64; 4], i: usize, width: usize) -> bool {
    let (x, y) = ((i % width) as f64, (i / width) as f64);
    x >= rect[0] && x < rect[2] && y >= rect[1] && y < rect[3]
}
impl<'a> Segment<'a> {
    pub fn new(
        proto: &'a Tensor,
        semantic: &'a Tensor,
        labels: &[Label],
        batch: usize,
        nc: usize,
        shape: [usize; 2],
    ) -> Result<Self> {
        let [height, width] = shape.map(|v| v / 4);
        ensure!(
            proto.shape() == [batch, 32, height, width]
                && semantic.shape() == [batch, nc, height / 2, width / 2],
            "expected stride-4 prototypes and stride-8 semantic logits"
        );
        let size = height * width;
        let mut owner = vec![usize::MAX; batch * size];
        let mut areas = vec![0; labels.len()];
        let mut masks = Vec::with_capacity(labels.len());
        for (i, l) in labels.iter().enumerate() {
            ensure!(
                l.polygon.len() >= 3 && l.polygon.iter().flatten().all(|v| v.is_finite()),
                "invalid mask polygon"
            );
            let mask = l.mask(width, height, 0.25);
            let pixels = mask.iter().filter(|&&v| v != 0).count();
            masks.push((pixels, i, mask));
        }
        // Ultralytics overlap_mask: a smaller instance wins a contested pixel.
        masks.sort_by_key(|(pixels, _, _)| std::cmp::Reverse(*pixels));
        for (_, i, mask) in masks {
            let start = labels[i].target.batch * size;
            for (dst, v) in owner[start..start + size].iter_mut().zip(mask) {
                if v != 0 {
                    *dst = i;
                }
            }
        }
        for &i in &owner {
            if i != usize::MAX {
                areas[i] += 1;
            }
        }
        Ok(Self {
            proto,
            semantic,
            owner,
            areas,
            width,
            height,
        })
    }
    fn product(&self, coeff: &Tensor, batch: usize, detach: bool) -> Result<Tensor> {
        let proto = if detach {
            self.proto.detach()
        } else {
            self.proto.clone()
        };
        Ok(coeff.matmul(
            &proto
                .select(0, batch as isize)?
                .reshape(&[32, self.width * self.height])?,
        )?)
    }

    /// Compute mask IoU for the top 3k box candidates, then rerank all eligible
    /// candidates by (box CIoU + mask IoU) / 2.
    pub fn refine(
        &self,
        flat: &Tensor,
        gt: &Target,
        candidates: &mut [Candidate],
        decoded: &[f64],
        topk: usize,
    ) -> Result<()> {
        let mut order: Vec<_> = (0..candidates.len()).collect();
        order.sort_by(|&i, &j| candidates[j].metric.total_cmp(&candidates[i].metric));
        order.truncate(topk * 3);
        let rows: Vec<_> = order.iter().map(|&i| candidates[i].row).collect();
        let masks = self
            .product(
                &flat
                    .gather_rows(&rows)?
                    .narrow(1, flat.shape()[1] - 32, 32)?,
                gt.batch,
                true,
            )?
            .data();
        let size = self.height * self.width;
        let owner = &self.owner[gt.batch * size..(gt.batch + 1) * size];
        for c in candidates.iter_mut() {
            c.overlap *= 0.5;
        }
        for (i, mask) in order.into_iter().zip(masks.chunks_exact(size)) {
            let rect = std::array::from_fn(|k| decoded[4 * i + k] * 0.25);
            let target = candidates[i].target;
            let (mut intersection, mut predicted) = (0, 0);
            for (j, &pixel) in mask.iter().enumerate() {
                if pixel > 0. && crop(rect, j, self.width) {
                    predicted += 1;
                    intersection += usize::from(owner[j] == target);
                }
            }
            let union = (self.areas[target] + predicted - intersection).max(1);
            candidates[i].overlap += 0.5 * intersection as f64 / union as f64;
        }
        Ok(())
    }

    fn semantic_loss(&self, targets: &[Target], detach: bool) -> Result<Tensor> {
        let logits = if detach {
            self.semantic.detach()
        } else {
            self.semantic.clone()
        };
        let shape = logits.shape();
        let n = shape[2] * shape[3];
        let mut labels = vec![0.; logits.numel()];
        for b in 0..shape[0] {
            for p in 0..n {
                // Nearest-neighbor downsampling of the stride-4 GT mask.
                let i = (b * self.height + (p / shape[3]) * 2) * self.width + (p % shape[3]) * 2;
                let target = self.owner[i];
                if target != usize::MAX {
                    labels[(b * shape[1] + targets[target].class) * n + p] = 1.;
                }
            }
        }
        let gt = Tensor::new_with_dtype(labels, [shape[0] * shape[1], n], logits.dtype())?;
        let logits = logits.reshape(&gt.shape())?;
        let bce = binary_cross_entropy_with_logits(&logits, &gt)?;
        let prob = logits.sigmoid()?;
        let intersections = prob.mul(&gt)?.sum_axis(1, false)?;
        let union = prob.sum_axis(1, false)?.add(&gt.sum_axis(1, false)?)?;
        let dice = intersections
            .scale(2.)?
            .add_scalar(1.)?
            .div(&union.add_scalar(1.)?)?
            .mean()?
            .neg()?
            .add_scalar(1.)?;
        Ok(bce.add(&dice)?.scale(0.5)?)
    }

    /// The one-to-one branch differentiates coefficients only. The prototype
    /// and semantic towers receive gradients through one-to-many supervision.
    pub fn loss(
        &self,
        coef: &Tensor,
        positives: &[Positive],
        targets: &[Target],
        one: bool,
    ) -> Result<Tensor> {
        if positives.is_empty() {
            let zero = coef.sum()?.scale(0.)?;
            if one {
                return Ok(zero);
            }
            return Ok(zero
                .add(&self.proto.sum()?.scale(0.)?)?
                .add(&self.semantic.sum()?.scale(0.)?)?);
        }
        let size = self.width * self.height;
        let mut instance = Vec::new();
        let mut per_image = vec![Vec::new(); self.proto.shape()[0]];
        for (i, p) in positives.iter().enumerate() {
            per_image[targets[p.target].batch].push(i);
        }
        for (batch, ids) in per_image.into_iter().enumerate() {
            let owner = &self.owner[batch * size..(batch + 1) * size];
            for ids in ids.chunks((1_048_576 / size).max(1)) {
                let masks = self.product(&coef.gather_rows(ids)?, batch, one)?;
                let mut gt = Vec::with_capacity(masks.numel());
                let mut scales = Vec::with_capacity(masks.numel());
                for &i in ids {
                    let target = positives[i].target;
                    let rect = targets[target].xyxy.map(|v| v as f64 * 0.25);
                    let area = (rect[2] - rect[0]) * (rect[3] - rect[1]);
                    for (j, &t) in owner.iter().enumerate() {
                        gt.push(f64::from(t == target));
                        scales.push(if crop(rect, j, self.width) {
                            1. / area
                        } else {
                            0.
                        });
                    }
                }
                let tensor = |v| Tensor::new_with_dtype(v, masks.shape(), masks.dtype());
                let options = BinaryCrossEntropyOptions {
                    weight: Some(tensor(scales)?),
                    pos_weight: None,
                    reduction: Reduction::Sum,
                };
                instance.push(binary_cross_entropy_with_logits_options(
                    &masks,
                    &tensor(gt)?,
                    &options,
                )?);
            }
        }
        let bce = Tensor::stack(&instance, 0)?
            .sum()?
            .scale(1. / positives.len() as f64)?;
        Ok(bce.add(&self.semantic_loss(targets, one)?)?.scale(7.5)?)
    }
}
