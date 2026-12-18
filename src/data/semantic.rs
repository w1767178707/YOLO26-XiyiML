//! Semantic class-ID maps. Pixel values are integers even after resizing and augmentation.
use super::{Dataset, Letterbox, PAD, append_chw, check_size, load_rgb, random_hsv};
use anyhow::{Context, Result, ensure};
use image::{GrayImage, Luma, RgbImage, imageops};
use serde_yaml::Value;
use std::path::{Path, PathBuf};
use xiyiml::{Tensor, random::Rng};

#[derive(Debug)]
pub(super) enum Masks {
    /// Number of foreground classes before the background ID is added.
    Polygon(usize),
    Gray {
        root: PathBuf,
        remap: Box<[u8; 256]>,
    },
}

fn integer(value: &Value) -> Result<i64> {
    if let Some(text) = value.as_str() {
        return Ok(text.trim().parse()?);
    }
    value.as_i64().context("expected integer class ID")
}

impl Masks {
    pub(super) fn new(config: &Value, root: &Path, names: &mut Vec<String>) -> Result<Self> {
        let nc = names.len();
        ensure!(nc <= 255, "semantic masks reserve 255 for ignore");
        let path = if config["masks_dir"].is_null() {
            if !root.join("masks").is_dir() {
                if nc > 1 {
                    ensure!(nc < 255, "polygon masks need a background ID below 255");
                    names.push("background".to_owned());
                }
                return Ok(Self::Polygon(nc));
            }
            "masks"
        } else {
            config["masks_dir"]
                .as_str()
                .context("masks_dir must be a directory name")?
        };
        let mut remap = std::array::from_fn(|i| i as u8);
        if !config["label_mapping"].is_null() {
            let mapping = config["label_mapping"]
                .as_mapping()
                .context("label_mapping must map mask values to classes")?;
            for (k, v) in mapping {
                let src = integer(k)?;
                if !(0..=255).contains(&src) {
                    continue;
                }
                let dst = if v.is_null() || v.as_str().map(str::trim) == Some("ignore_label") {
                    255
                } else {
                    u8::try_from(integer(v)?)?
                };
                ensure!(
                    dst == 255 || (dst as usize) < nc.max(2),
                    "invalid label_mapping value {dst} for {nc} output channels"
                );
                remap[src as usize] = dst;
            }
        }
        Ok(Self::Gray {
            root: root.join(path),
            remap: Box::new(remap),
        })
    }

    fn read(&self, dataset: &Dataset, image: &Path, (w, h): (u32, u32)) -> Result<GrayImage> {
        let (root, remap) = match self {
            Self::Gray { root, remap } => (root, remap),
            Self::Polygon(nc) => {
                // Paint largest first, so smaller instances win in overlapping regions.
                // A binary head uses 0 for background and 1 for its sole foreground class.
                let bg = if *nc == 1 { 0 } else { *nc as u8 };
                let mut mask = GrayImage::from_pixel(w, h, Luma([bg]));
                let mut regions = vec![];
                for mut label in dataset.labels_for(image, 0)? {
                    let frame = [w as f32, h as f32];
                    if !label.transform(frame, [0.; 2], frame) {
                        continue;
                    }
                    let id = if *nc == 1 {
                        1
                    } else {
                        label.target.class as u8
                    };
                    let mut runs = Vec::new();
                    let mut area = 0;
                    label.rasterize(w as usize, h as usize, 1., |run| {
                        area += run.len();
                        runs.push(run);
                    });
                    regions.push((std::cmp::Reverse(area), id, runs));
                }
                regions.sort_by_key(|r| r.0);
                for (_, id, runs) in regions {
                    for run in runs {
                        mask.as_mut()[run].fill(id);
                    }
                }
                return Ok(mask);
            }
        };
        let relative = image
            .ancestors()
            .find(|d| d.file_name().is_some_and(|v| v == "images"))
            .map(|d| image.strip_prefix(d).unwrap())
            .unwrap_or_else(|| Path::new(image.file_name().unwrap()));
        let path = root.join(relative).with_extension("png");
        let decoded = image::open(&path)
            .with_context(|| format!("decoding semantic mask {}", path.display()))?;
        ensure!(
            decoded.color() == image::ColorType::L8,
            "expected an 8-bit grayscale PNG containing class IDs in {}",
            path.display()
        );
        let mut mask = decoded.into_luma8();
        for id in mask.as_mut() {
            *id = remap[*id as usize];
            ensure!(
                *id == 255 || (*id as usize) < dataset.names.len().max(2),
                "invalid class {} in {}",
                *id,
                path.display()
            );
        }
        Ok(mask)
    }
}

impl Dataset {
    /// RGB images, and row-major BHW class IDs. 255 denotes excluded pixels and padding.
    pub fn semantic_batch(
        &self,
        indices: &[usize],
        size: usize,
        mut rng: Option<&mut Rng>,
    ) -> Result<(Tensor, Vec<u8>)> {
        let masks = self
            .semantic
            .as_ref()
            .context("expected semantic dataset")?;
        ensure!(!indices.is_empty(), "empty batch");
        let side = check_size(size)?;
        let total = (size * size * 3)
            .checked_mul(indices.len())
            .context("batch too large")?;
        let mut values = Vec::new();
        values.try_reserve_exact(total)?;
        let mut labels = Vec::with_capacity(total / 3);
        for &i in indices {
            let path = self.images.get(i).context("dataset index out of bounds")?;
            let original = load_rgb(path)?;
            let mask = masks.read(self, path, original.dimensions())?;
            ensure!(
                mask.dimensions() == original.dimensions(),
                "image and mask dimensions differ for {}",
                path.display()
            );
            let fit = Letterbox::new(original.width(), original.height(), side);
            let [w, h] = fit.resized;
            let mut pixels = RgbImage::from_pixel(side, side, PAD);
            let mut ids = GrayImage::from_pixel(side, side, Luma([255]));
            imageops::replace(
                &mut pixels,
                &fit.resize(&original),
                fit.left.into(),
                fit.top.into(),
            );
            imageops::replace(
                &mut ids,
                &imageops::resize(&mask, w, h, imageops::FilterType::Nearest),
                fit.left.into(),
                fit.top.into(),
            );
            if let Some(random) = rng.as_deref_mut() {
                // Sample one inverse warp for RGB and IDs. Never interpolate class IDs.
                let n = side as f32;
                let scale = (0.5 + random.uniform()) as f32;
                let mut offset = || (0.4 + 0.2 * random.uniform() as f32) * n - scale * n * 0.5;
                let (dx, dy) = (offset(), offset());
                let mut aug = RgbImage::from_pixel(side, side, PAD);
                let mut aux = GrayImage::from_pixel(side, side, Luma([255]));
                for (x, y, pixel) in aug.enumerate_pixels_mut() {
                    let (a, b) = ((x as f32 - dx) / scale, (y as f32 - dy) / scale);
                    if let Some(v) = imageops::interpolate_bilinear(&pixels, a, b) {
                        *pixel = v;
                        aux.put_pixel(
                            x,
                            y,
                            *ids.get_pixel(
                                (a.round() as u32).min(side - 1),
                                (b.round() as u32).min(side - 1),
                            ),
                        );
                    }
                }
                pixels = aug;
                ids = aux;
                random_hsv(&mut pixels, random);
                if random.uniform() < 0.5 {
                    imageops::flip_horizontal_in_place(&mut pixels);
                    imageops::flip_horizontal_in_place(&mut ids);
                }
            }
            append_chw(&pixels, &mut values);
            labels.extend_from_slice(ids.as_raw());
        }
        Ok((
            Tensor::from_f32_values(values, vec![indices.len(), 3, size, size])?,
            labels,
        ))
    }
}
