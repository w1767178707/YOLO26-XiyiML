//! YOLO detection, segmentation, pose and oriented-box datasets, RGB letterboxing and seeded training augmentation.
mod geometry;
mod render;
mod semantic;
#[cfg(test)]
mod task_tests;
use crate::{Task, detect::Detection, loss::Target};
use anyhow::{Context, Result, bail, ensure};
use font8x8::{BASIC_FONTS, UnicodeFonts};
pub use geometry::{Label, obb_corners};
use image::{DynamicImage, ImageDecoder, ImageReader, Rgb, RgbImage, imageops};
pub use render::{Prediction, draw_predictions};
use serde_yaml::Value;
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
};
use xiyiml::{Tensor, random::Rng};

const PAD: Rgb<u8> = Rgb([114; 3]);

fn load_rgb(path: &Path) -> Result<RgbImage> {
    let decode = || -> Result<_> {
        let mut decoder = ImageReader::open(path)?
            .with_guessed_format()?
            .into_decoder()?;
        let orientation = decoder.orientation()?;
        let mut image = DynamicImage::from_decoder(decoder)?;
        image.apply_orientation(orientation);
        ensure!(image.width() > 0 && image.height() > 0, "empty image");
        Ok(image.into_rgb8())
    };
    decode().with_context(|| format!("decoding {}", path.display()))
}

fn check_size(size: usize) -> Result<u32> {
    ensure!(
        size > 0 && size.is_multiple_of(32),
        "image size must be a positive multiple of 32"
    );
    ensure!(
        size.checked_mul(size)
            .and_then(|n| n.checked_mul(12))
            .is_some_and(|bytes| bytes <= isize::MAX as usize),
        "image dimensions overflow"
    );
    Ok(u32::try_from(size)?)
}

/// Geometry for a centered square letterbox.
#[derive(Debug, Clone, Copy)]
pub struct Letterbox {
    width: u32,
    height: u32,
    resized: [u32; 2],
    gain: f32,
    left: u32,
    top: u32,
}

impl Letterbox {
    fn new(width: u32, height: u32, size: u32) -> Self {
        let gain = size as f64 / width.max(height) as f64;
        let [w, h] = [width, height].map(|d| ((d as f64 * gain).round_ties_even() as u32).max(1));
        Self {
            width,
            height,
            resized: [w, h],
            gain: gain as f32,
            left: (size - w) / 2,
            top: (size - h) / 2,
        }
    }

    fn resize(&self, original: &RgbImage) -> RgbImage {
        let [w, h] = self.resized;
        if (w, h) == original.dimensions() {
            return original.clone();
        }
        // Pixel-center bilinear sampling, including when downscaling.
        RgbImage::from_fn(w, h, |x, y| {
            imageops::sample_bilinear(
                original,
                (x as f32 + 0.5) / w as f32,
                (y as f32 + 0.5) / h as f32,
            )
            .unwrap_or(PAD)
        })
    }

    /// Undo padding, then scale and clip xyxy coordinates to the original image.
    pub fn restore(&self, detections: &mut [Detection]) {
        for detection in detections {
            for [x, y] in detection.xyxy.as_chunks_mut::<2>().0 {
                *x = ((*x - self.left as f32) / self.gain).clamp(0., self.width as f32);
                *y = ((*y - self.top as f32) / self.gain).clamp(0., self.height as f32);
            }
        }
    }
}

fn append_chw(image: &RgbImage, output: &mut Vec<f32>) {
    for channel in 0..3 {
        output.extend(image.pixels().map(|p| p[channel] as f32 / 255.));
    }
}

/// Returns an RGB NCHW F32 tensor, the oriented original image and its mapping.
pub fn prepare(path: impl AsRef<Path>, size: usize) -> Result<(Tensor, RgbImage, Letterbox)> {
    let side = check_size(size)?;
    let original = load_rgb(path.as_ref())?;
    let transform = Letterbox::new(original.width(), original.height(), side);
    let mut canvas = RgbImage::from_pixel(side, side, PAD);
    imageops::replace(
        &mut canvas,
        &transform.resize(&original),
        transform.left.into(),
        transform.top.into(),
    );
    let mut data = Vec::with_capacity(size * size * 3);
    append_chw(&canvas, &mut data);
    Ok((
        Tensor::from_f32_values(data, vec![1, 3, size, size])?,
        original,
        transform,
    ))
}

pub fn is_image(path: &Path) -> bool {
    path.extension().and_then(|s| s.to_str()).is_some_and(|s| {
        matches!(
            s.to_ascii_lowercase().as_str(),
            "jpg" | "jpeg" | "png" | "bmp" | "webp"
        )
    })
}

fn scan_directory(dir: &Path, paths: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            scan_directory(&entry.path(), paths)?;
        } else if is_image(&entry.path()) && entry.path().is_file() {
            paths.push(entry.path());
        }
    }
    Ok(())
}

fn collect_images(path: &Path, paths: &mut Vec<PathBuf>) -> Result<()> {
    if path.is_dir() {
        return scan_directory(path, paths);
    }
    ensure!(path.is_file(), "dataset path not found: {}", path.display());
    if is_image(path) {
        paths.push(path.to_owned());
        return Ok(());
    }
    let list = fs::read_to_string(path)?;
    for row in list.trim_start_matches('\u{feff}').lines().map(str::trim) {
        if row.is_empty() || row.starts_with('#') {
            continue;
        }
        let image = path.parent().unwrap_or(Path::new("")).join(row);
        ensure!(
            is_image(&image) && image.is_file(),
            "invalid image path: {}",
            image.display()
        );
        paths.push(image);
    }
    Ok(())
}

fn label_path(image: &Path) -> PathBuf {
    // Replace only the last directory component named "images".
    for dir in image.ancestors().skip(1) {
        if dir.file_name().is_some_and(|s| s == "images") {
            return dir
                .with_file_name("labels")
                .join(image.strip_prefix(dir).unwrap())
                .with_extension("txt");
        }
    }
    image.with_extension("txt")
}

fn read_labels(file: &Path) -> Result<String> {
    match fs::read_to_string(file) {
        Ok(text) => Ok(text),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(error) => Err(error).with_context(|| format!("reading {}", file.display())),
    }
}

fn class_names(config: &Value) -> Result<Vec<String>> {
    let count = config
        .get("nc")
        .map(|n| serde_yaml::from_value::<usize>(n.clone()))
        .transpose()?;
    let names: Vec<String> = match &config["names"] {
        Value::Null => {
            let n = count.context("dataset YAML needs names or nc")?;
            let mut names = Vec::new();
            names.try_reserve_exact(n)?;
            names.extend((0..n).map(|i| format!("class_{i}")));
            names
        }
        Value::Sequence(values) => values
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .context("expected a class name")
            })
            .collect::<Result<_>>()?,
        Value::Mapping(values) => {
            let mut map = BTreeMap::new();
            for (id, name) in values {
                let id: usize = match id.as_str() {
                    Some(s) => s.parse()?,
                    None => serde_yaml::from_value(id.clone())?,
                };
                let name = name.as_str().context("expected a class name")?;
                ensure!(
                    map.insert(id, name.to_owned()).is_none(),
                    "duplicate class ID {id}"
                );
            }
            ensure!(
                map.keys().copied().eq(0..map.len()),
                "class IDs must start at zero and be contiguous"
            );
            map.into_values().collect()
        }
        _ => bail!("expected a list of names or an ID to name mapping"),
    };
    ensure!(
        !names.is_empty() && names.iter().all(|s| !s.trim().is_empty()),
        "class names must not be empty"
    );
    ensure!(
        count.is_none_or(|n| n == names.len()),
        "nc disagrees with names"
    );
    Ok(names)
}

/// A single split of a local dataset. Images and labels are loaded on demand.
#[derive(Debug)]
pub struct Dataset {
    pub names: Vec<String>,
    pub images: Vec<PathBuf>,
    pub task: Task,
    pub keypoint_shape: [usize; 2],
    pub flip_idx: Vec<usize>,
    semantic: Option<semantic::Masks>,
}

impl Dataset {
    /// Relative roots are resolved against the YAML file. An image list's
    /// relative entries are resolved against the list itself.
    pub fn open(yaml: impl AsRef<Path>, split: &str) -> Result<Self> {
        Self::open_task(yaml, split, Task::Detect)
    }

    /// Load a task-specific split. Pose datasets declare kpt_shape = [count, 2 or 3].
    /// Semantic data uses grayscale PNGs in masks_dir (default masks/) when present.
    /// Otherwise rasterize YOLO polygons and add a background ID for multiple classes.
    pub fn open_task(yaml: impl AsRef<Path>, split: &str, task: Task) -> Result<Self> {
        let path = yaml.as_ref();
        let text =
            fs::read_to_string(path).with_context(|| format!("opening {}", path.display()))?;
        let config: Value = serde_yaml::from_str(&text)?;
        let mut names = class_names(&config)?;
        let mut keypoint_shape: [usize; 2] = [0, 0];
        let mut flip_idx: Vec<usize> = vec![];
        if task == Task::Pose {
            keypoint_shape = serde_yaml::from_value(config["kpt_shape"].clone())
                .context("pose datasets require kpt_shape: [count, 2 or 3]")?;
            let [n, d] = keypoint_shape;
            ensure!(
                n > 0
                    && n.checked_mul(d).and_then(|k| k.checked_add(5)).is_some()
                    && matches!(d, 2 | 3),
                "invalid kpt_shape"
            );
            if !config["flip_idx"].is_null() {
                flip_idx = serde_yaml::from_value(config["flip_idx"].clone())?;
            }
            if flip_idx.is_empty() {
                eprintln!("Warning: pose training disables horizontal flips without flip_idx");
            } else {
                ensure!(
                    flip_idx.len() == n
                        && flip_idx
                            .iter()
                            .enumerate()
                            .all(|(i, &j)| flip_idx.get(j) == Some(&i)),
                    "flip_idx must be a self-inverse permutation of the keypoint indices"
                );
            }
        }
        let mut root = path.parent().unwrap_or(Path::new("")).to_owned();
        if !config["path"].is_null() {
            root.push(
                config["path"]
                    .as_str()
                    .context("path must be a directory string")?,
            );
        }
        let source = if split == "val" && config["val"].is_null() {
            &config["validation"]
        } else {
            &config[split]
        };
        let sources = source
            .as_sequence()
            .map_or_else(|| std::slice::from_ref(source), Vec::as_slice);
        let mut images = Vec::new();
        for entry in sources {
            let name = entry
                .as_str()
                .filter(|s| !s.is_empty())
                .with_context(|| format!("missing or invalid {split} path"))?;
            let dir = root.join(name);
            collect_images(&dir, &mut images)
                .with_context(|| format!("reading {}", dir.display()))?;
        }
        images.sort();
        ensure!(!images.is_empty(), "no supported images in {split}");
        let semantic = if task == Task::Semantic {
            Some(semantic::Masks::new(&config, &root, &mut names)?)
        } else {
            None
        };
        if !matches!(semantic, Some(semantic::Masks::Gray { .. })) {
            // Missing labels for individual images are valid background examples.
            // Stop checking as soon as a labeled image proves the split has targets.
            let mut labeled = false;
            for image in &images {
                let text = read_labels(&label_path(image))?;
                if !text.trim_start_matches('\u{feff}').trim().is_empty() {
                    labeled = true;
                    break;
                }
            }
            if !labeled {
                eprintln!(
                    "Warning: all {} images in '{split}' have missing or empty labels. Check the dataset paths (expected e.g. {}).",
                    images.len(),
                    label_path(&images[0]).display()
                );
            }
        }
        Ok(Self {
            names,
            images,
            task,
            keypoint_shape,
            flip_idx,
            semantic,
        })
    }

    /// Validation and unaugmented training.
    pub fn batch(&self, indices: &[usize], size: usize) -> Result<(Tensor, Vec<Target>)> {
        self.load_batch(indices, size, None, false)
    }

    pub fn train_batch(
        &self,
        indices: &[usize],
        size: usize,
        rng: &mut Rng,
    ) -> Result<(Tensor, Vec<Target>)> {
        self.augment_batch(indices, size, rng, true)
    }

    /// Set mosaic=false to keep color, flip and affine augmentation in the final epochs.
    pub fn augment_batch(
        &self,
        indices: &[usize],
        size: usize,
        rng: &mut Rng,
        mosaic: bool,
    ) -> Result<(Tensor, Vec<Target>)> {
        self.load_batch(indices, size, Some(rng), mosaic)
    }

    fn load_batch(
        &self,
        indices: &[usize],
        size: usize,
        rng: Option<&mut Rng>,
        mosaic: bool,
    ) -> Result<(Tensor, Vec<Target>)> {
        let (input, labels) = self.task_batch(indices, size, rng, mosaic)?;
        Ok((input, labels.into_iter().map(|l| l.target).collect()))
    }

    /// All geometry is in letterboxed input pixels. Passing an RNG enables augmentation.
    pub fn task_batch(
        &self,
        indices: &[usize],
        size: usize,
        mut rng: Option<&mut Rng>,
        mosaic: bool,
    ) -> Result<(Tensor, Vec<Label>)> {
        ensure!(
            self.task != Task::Semantic,
            "use semantic_batch() for semantic masks"
        );
        ensure!(
            rng.is_some() || !mosaic,
            "Mosaic requires an augmentation RNG"
        );
        ensure!(!indices.is_empty(), "empty batch");
        let side = check_size(size)?;
        let mut data = Vec::new();
        data.try_reserve_exact(
            (size * size * 3)
                .checked_mul(indices.len())
                .context("batch size overflow")?,
        )?;
        let mut targets = Vec::new();
        for (batch, &index) in indices.iter().enumerate() {
            let mut labels = Vec::new();
            let area = if mosaic { side * 2 } else { side };
            let mut canvas = RgbImage::from_pixel(area, area, PAD);
            if let Some(random) = rng.as_deref_mut() {
                if mosaic {
                    let cx = size / 2 + random.index(size)?;
                    let cy = size / 2 + random.index(size)?;
                    for corner in 0..4 {
                        let image = if corner == 0 {
                            index
                        } else {
                            random.index(self.images.len())?
                        };
                        self.place(
                            image,
                            batch,
                            side,
                            Some((corner, cx, cy)),
                            &mut canvas,
                            &mut labels,
                        )?;
                    }
                } else {
                    self.place(index, batch, side, None, &mut canvas, &mut labels)?;
                }
                canvas = affine(&canvas, side, &mut labels, random);
                random_hsv(&mut canvas, random);
                if (self.task != Task::Pose || !self.flip_idx.is_empty()) && random.uniform() < 0.5
                {
                    imageops::flip_horizontal_in_place(&mut canvas);
                    for t in &mut labels {
                        t.flip(side as f32, &self.flip_idx);
                    }
                }
            } else {
                self.place(index, batch, side, None, &mut canvas, &mut labels)?;
            }
            targets.append(&mut labels);
            append_chw(&canvas, &mut data);
        }
        Ok((
            Tensor::from_f32_values(data, vec![indices.len(), 3, size, size])?,
            targets,
        ))
    }

    fn place(
        &self,
        index: usize,
        batch: usize,
        side: u32,
        tile: Option<(usize, usize, usize)>,
        canvas: &mut RgbImage,
        labels: &mut Vec<Label>,
    ) -> Result<()> {
        let path = self
            .images
            .get(index)
            .context("dataset index out of bounds")?;
        let original = load_rgb(path)?;
        let transform = Letterbox::new(original.width(), original.height(), side);
        let [w, h] = transform.resized;
        let (dx, dy) = if let Some((corner, cx, cy)) = tile {
            let dx = cx as i64 - if corner % 2 == 0 { w as i64 } else { 0 };
            let dy = cy as i64 - if corner < 2 { h as i64 } else { 0 };
            (dx, dy)
        } else {
            (transform.left as i64, transform.top as i64)
        };
        imageops::replace(canvas, &transform.resize(&original), dx, dy);
        for mut label in self.labels_for(path, batch)? {
            if label.transform(
                [w as f32, h as f32],
                [dx as f32, dy as f32],
                [canvas.width() as f32, canvas.height() as f32],
            ) {
                labels.push(label);
            }
        }
        Ok(())
    }

    fn labels_for(&self, path: &Path, batch: usize) -> Result<Vec<Label>> {
        let file = label_path(path);
        let contents = read_labels(&file)?;
        let mut seen = HashSet::new();
        let mut labels = Vec::new();
        for (line, row) in contents.trim_start_matches('\u{feff}').lines().enumerate() {
            if row.trim().is_empty() {
                continue;
            }
            let parse = || -> Result<_> {
                let values = row
                    .split_whitespace()
                    .map(str::parse::<f32>)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let label = self.parse(batch, &values)?;
                Ok((
                    label,
                    values.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                ))
            };
            let (label, signature) =
                parse().with_context(|| format!("{} line {}", file.display(), line + 1))?;
            if seen.insert(signature) {
                labels.push(label);
            }
        }
        Ok(labels)
    }
}

// The default detector has zero rotation, shear and perspective. Compose the
// remaining translation, isotropic zoom and center crop in one resampling pass.
fn affine(source: &RgbImage, side: u32, labels: &mut Vec<Label>, rng: &mut Rng) -> RgbImage {
    let scale = (0.5 + rng.uniform()) as f32;
    let n = side as f32;
    let mut offset = || (0.4 + 0.2 * rng.uniform() as f32) * n - scale * source.width() as f32 / 2.;
    let (dx, dy) = (offset(), offset());
    labels.retain_mut(|t| {
        let [x1, y1, x2, y2] = t.target.xyxy;
        let area = (x2 - x1) * (y2 - y1) * scale * scale;
        if !t.transform([scale; 2], [dx, dy], [n; 2]) {
            return false;
        }
        let [x1, y1, x2, y2] = t.target.xyxy;
        let (w, h) = (x2 - x1, y2 - y1);
        let retained = if t.polygon.is_empty() { 0.1 } else { 0.01 };
        w > 2. && h > 2. && w * h > retained * area && w.max(h) < 100. * w.min(h)
    });
    RgbImage::from_fn(side, side, |x, y| {
        imageops::interpolate_bilinear(source, (x as f32 - dx) / scale, (y as f32 - dy) / scale)
            .unwrap_or(PAD)
    })
}

fn random_hsv(image: &mut RgbImage, rng: &mut Rng) {
    // Hue in sixths of a turn, saturation in [0,1] and value in [0,255].
    let mut gain = |max: f32| (2. * rng.uniform() as f32 - 1.) * max;
    let (dh, ds, dv) = (gain(0.015) * 6., 1. + gain(0.7), 1. + gain(0.4));
    for pixel in image.pixels_mut() {
        let [r, g, b] = pixel.0.map(f32::from);
        let max = r.max(g).max(b);
        let delta = max - r.min(g).min(b);
        let v = (max * dv).min(255.);
        if delta == 0. {
            *pixel = Rgb([v.round() as u8; 3]);
            continue;
        }
        let hue = if max == r {
            (g - b) / delta
        } else if max == g {
            2. + (b - r) / delta
        } else {
            4. + (r - g) / delta
        };
        let h = (hue + dh).rem_euclid(6.);
        let c = v * (delta / max * ds).min(1.);
        let x = c * (1. - (h % 2. - 1.).abs());
        let rgb = match h as u8 {
            0 => [c, x, 0.],
            1 => [x, c, 0.],
            2 => [0., c, x],
            3 => [0., x, c],
            4 => [x, 0., c],
            _ => [c, 0., x],
        };
        *pixel = Rgb(rgb.map(|channel| (channel + v - c).round() as u8));
    }
}

/// Draw class-colored rectangles and numeric class ID / confidence tags without system fonts.
pub fn draw(image: &mut RgbImage, detections: &[Detection]) {
    draw_named(image, detections, &[]);
}

/// Draw readable, class-colored tags using the built-in Latin bitmap font.
/// Unknown or non-ASCII class names fall back to the numeric ID.
pub fn draw_named(image: &mut RgbImage, detections: &[Detection], names: &[String]) {
    draw_regions(image, detections, names, &[], false);
}

fn region_color(index: usize) -> [u8; 3] {
    const COLORS: [[u8; 3]; 13] = [
        [25, 195, 255],
        [255, 92, 75],
        [103, 239, 102],
        [244, 161, 255],
        [255, 204, 0],
        [0, 220, 185],
        [255, 138, 66],
        [180, 172, 255],
        [255, 114, 165],
        [177, 231, 29],
        [116, 169, 255],
        [251, 175, 125],
        [63, 240, 222],
    ];
    COLORS[index % COLORS.len()]
}

fn draw_regions(
    image: &mut RgbImage,
    detections: &[Detection],
    names: &[String],
    oriented: &[Option<[f32; 5]>],
    instance_colors: bool,
) {
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 {
        return;
    }
    let thickness = w.max(h).div_ceil(400).clamp(2, 7);
    let scale = (w.max(h) / 480).clamp(2, 6);
    let mut tags = Vec::new();
    for (i, det) in detections.iter().enumerate() {
        let color = Rgb(region_color(if instance_colors { i } else { det.class }));
        let [x1, y1, x2, y2] = det.xyxy.map(|x| x.round() as u32);
        if x1 >= w || y1 >= h || x2 <= x1 || y2 <= y1 {
            continue;
        }
        let (x2, y2) = (x2.min(w - 1), y2.min(h - 1));
        if let Some(Some(r)) = oriented.get(i) {
            let corners = obb_corners(*r);
            for i in 0..4 {
                render::line(image, corners[i], corners[(i + 1) % 4], thickness, color);
            }
        } else {
            for d in 0..thickness.min(x2 - x1 + 1).min(y2 - y1 + 1) {
                for x in x1..=x2 {
                    image.put_pixel(x, y1 + d, color);
                    image.put_pixel(x, y2 - d, color);
                }
                for y in y1..=y2 {
                    image.put_pixel(x1 + d, y, color);
                    image.put_pixel(x2 - d, y, color);
                }
            }
        }
        let name = names
            .get(det.class)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b == b' ' || b.is_ascii_graphic()));
        let id = det.class.to_string();
        let mut text = format!("{} {:.2}", name.unwrap_or(&id), det.score);
        let capacity = (w / scale).saturating_sub(4) as usize / 8;
        if text.len() > capacity {
            text = format!("{id} {:.2}", det.score);
        }
        if text.len() > capacity {
            text = id;
        }
        let tag_h = scale * 11;
        if text.len() > capacity || tag_h > h {
            continue;
        }
        let tag_w = scale * (8 * text.len() as u32 + 4);
        // The decoder ranks high confidence first. Reserve their labels before
        // less likely detections, preferring positions outside the target.
        let mut best = (u64::MAX, [0; 4]);
        for y in [y1.saturating_sub(tag_h), y2, y1, y2.saturating_sub(tag_h)] {
            let top = y.min(h - tag_h);
            for x in [x1, x2.saturating_sub(tag_w)] {
                let left = x.min(w - tag_w);
                let rect = [left, top, left + tag_w, top + tag_h];
                let overlap = tags
                    .iter()
                    .map(|(prev, _, _)| intersection(rect, *prev))
                    .sum();
                if overlap < best.0 {
                    best = (overlap, rect);
                }
            }
        }
        tags.push((best.1, text, color));
    }
    for (rect, text, color) in tags.into_iter().rev() {
        draw_tag(image, rect, &text, scale, color);
    }
}

fn intersection(a: [u32; 4], b: [u32; 4]) -> u64 {
    let w = a[2].min(b[2]).saturating_sub(a[0].max(b[0]));
    let h = a[3].min(b[3]).saturating_sub(a[1].max(b[1]));
    u64::from(w) * u64::from(h)
}

fn draw_tag(image: &mut RgbImage, rect: [u32; 4], text: &str, scale: u32, color: Rgb<u8>) {
    const INK: Rgb<u8> = Rgb([7, 15, 28]);
    let [left, top, right, bottom] = rect;
    for y in top..bottom {
        for x in left..right {
            image.put_pixel(x, y, color);
        }
    }
    for (index, ch) in text.chars().enumerate() {
        let Some(glyph) = BASIC_FONTS.get(ch) else {
            continue;
        };
        let x0 = left + scale * (2 + index as u32 * 8);
        for (row, bits) in glyph.into_iter().enumerate() {
            let y0 = top + scale * (row as u32 + 2);
            for bit in 0..8 {
                if bits & (1 << bit) != 0 {
                    for y in y0..y0 + scale {
                        for dx in 0..scale {
                            image.put_pixel(x0 + bit * scale + dx, y, INK);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_classes_and_normalized_boxes() -> Result<()> {
        assert_eq!(
            class_names(&serde_yaml::from_str("names: [apple, pear]")?)?,
            ["apple", "pear"]
        );
        assert_eq!(
            class_names(&serde_yaml::from_str("nc: 2")?)?,
            ["class_0", "class_1"]
        );
        for config in ["names: {1: cat}", "names: [cat]\nnc: 2", "nc: 0", "{}"] {
            assert!(class_names(&serde_yaml::from_str(config)?).is_err());
        }
        for invalid in [
            "-1 .5 .5 .1 .1",
            "3 0 0 1 1",
            "1.1 .5 .5 .5 .5",
            "1 NaN 0 1 1",
            "1 0 0 0 1",
            "1 1.4 .1 .1 .1",
            "0 1 1 1 1 2",
        ] {
            let dataset = Dataset {
                names: vec![String::new(); 3],
                images: vec![],
                task: Task::Detect,
                keypoint_shape: [0, 0],
                flip_idx: vec![],
                semantic: None,
            };
            let values: Vec<f32> = invalid
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            assert!(dataset.parse(0, &values).is_err(), "{invalid}");
        }
        assert_eq!(
            label_path(Path::new("images/img/images/train/42.jpg")),
            Path::new("images/img/labels/train/42.txt")
        );
        assert_eq!(label_path(Path::new("sample.png")), Path::new("sample.txt"));
        Ok(())
    }

    #[test]
    fn english_labels_and_numeric_fallback() {
        let detections = [Detection {
            class: 0,
            score: 0.91,
            xyxy: [4., 32., 200., 120.],
        }];
        let render = |name: &str| {
            let mut image = RgbImage::new(256, 128);
            draw_named(&mut image, &detections, &[name.to_owned()]);
            image
        };
        let named = render("person");
        let numeric = render("人");
        let mut legacy = RgbImage::new(256, 128);
        draw(&mut legacy, &detections);
        assert!(numeric == legacy);
        assert!(named != numeric);
        assert_ne!(named.get_pixel(5, 64).0, [0; 3]); // second border pixel
        assert!(named.pixels().any(|p| p.0 == [7, 15, 28]));
    }

    #[test]
    fn odd_padding_and_narrow_images() {
        let transform = Letterbox::new(64, 31, 32);
        assert_eq!(transform.resized, [32, 16]);
        let transform = Letterbox::new(1, 3200, 32);
        assert_eq!(transform.resized, [1, 32]);
        assert_eq!(transform.left, 15);
        let mut detections = [Detection {
            class: 0,
            score: 1.,
            xyxy: [-1., 0., 32., 40.],
        }];
        transform.restore(&mut detections);
        assert_eq!(detections[0].xyxy, [0., 0., 1., 3200.]);
        let mut image = RgbImage::new(64, 64);
        draw(&mut image, &detections);
        assert_ne!(image.get_pixel(0, 63).0, [0; 3]);
    }

    #[test]
    fn reads_batched_rgb_and_augments_consistently() -> Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "yolo26-data-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&dir)?;
        fs::create_dir_all(dir.join("tiny/images/train"))?;
        fs::create_dir_all(dir.join("tiny/labels/train"))?;
        let yaml = dir.join("data.yaml");
        fs::write(
            &yaml,
            "path: tiny\ntrain: [images/train]\nval: val.txt\nnames: {1: dog, 0: cat}\n",
        )?;
        let path = dir.join("tiny/images/train/a.png");
        // Only the labeled left half is colored. Its center must stay colored
        // after any geometric changes to the image and the target coordinates.
        RgbImage::from_fn(16, 8, |x, _| if x < 8 { Rgb([255, 0, 128]) } else { PAD })
            .save(&path)?;
        RgbImage::from_pixel(8, 16, Rgb([0, 255, 0])).save(dir.join("tiny/images/train/b.png"))?;
        fs::write(
            dir.join("tiny/labels/train/a.txt"),
            "1 .25 .5 .5 1\n1 .25 .5 .5 1\n",
        )?;
        fs::write(dir.join("tiny/val.txt"), "./images/train/a.png\n")?;
        let train = Dataset::open(&yaml, "train")?;
        assert_eq!(train.names, ["cat", "dog"]);
        assert_eq!(train.images.len(), 2);
        let (batch, labels) = train.batch(&[1, 0], 32)?;
        assert_eq!(batch.shape(), [2, 3, 32, 32]);
        assert_eq!(batch.dtype(), xiyiml::DType::F32);
        assert_eq!(labels.len(), 1);
        assert_eq!(
            (labels[0].class, labels[0].batch, labels[0].xyxy),
            (1, 1, [0., 8., 16., 24.])
        );
        let (input, original, transform) = prepare(&path, 32)?;
        assert_eq!(original.dimensions(), (16, 8));
        let pixels = input.data();
        assert_eq!(pixels, batch.data()[3072..]);
        assert!((pixels[0] - 114. / 255.).abs() < 1e-6);
        assert_eq!((pixels[256], pixels[1024 + 256]), (1., 0.));
        assert!((pixels[2048 + 256] - 128. / 255.).abs() < 1e-6);
        let mut detections = [Detection {
            class: 1,
            score: 0.9,
            xyxy: labels[0].xyxy,
        }];
        transform.restore(&mut detections);
        assert_eq!(detections[0].xyxy, [0., 0., 8., 8.]);
        let val = Dataset::open(&yaml, "val")?;
        assert_eq!(val.images.len(), 1);
        assert_eq!(val.batch(&[0], 32)?.1.len(), 1);
        assert!(train.batch(&[], 32).is_err());
        assert!(train.batch(&[0], 33).is_err());
        assert!(train.batch(&[2], 32).is_err());
        for mosaic in [true, false] {
            let run = || val.augment_batch(&[0, 0, 0, 0], 64, &mut Rng::new(123), mosaic);
            let (a, labels) = run()?;
            let (b, repeated) = run()?;
            let pixels = a.data();
            assert_eq!(pixels, b.data());
            assert_eq!(labels, repeated);
            assert!(!labels.is_empty());
            for target in labels {
                let [x1, y1, x2, y2] = target.xyxy;
                assert!(x1 < x2 && y1 < y2 && target.xyxy.iter().all(|v| (0.0..=64.).contains(v)));
                assert!(target.batch < 4 && target.class == 1);
                let x = ((x1 + x2) * 0.5) as usize;
                let y = ((y1 + y2) * 0.5) as usize;
                let red = target.batch * 3 * 64 * 64 + y * 64 + x;
                assert!(pixels[red] > pixels[red + 64 * 64] + 0.05);
            }
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
