//! Strict tensor matching for XiyiML SafeTensors.
use crate::{Scale, Task, Yolo26};
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, path::Path};
use xiyiml::{
    nn::Module,
    safetensors::{self, SafeTensorLimits, SafeTensors},
};

fn limits() -> SafeTensorLimits {
    SafeTensorLimits {
        max_file_bytes: 2_000_000_000,
        max_elements: 300_000_000,
        ..Default::default()
    }
}

pub fn read(path: &Path) -> Result<SafeTensors> {
    ensure!(
        path.extension().is_some_and(|e| e == "safetensors"),
        "expected a .safetensors file"
    );
    Ok(safetensors::load_with_limits(path, limits())?)
}

pub fn save(path: &Path, weights: &SafeTensors) -> Result<()> {
    ensure!(
        path.extension().is_some_and(|e| e == "safetensors"),
        "use .safetensors as file extension"
    );
    safetensors::save_with_limits(path, weights, limits())?;
    Ok(())
}

pub fn snapshot(model: &Yolo26, names: &[String]) -> Result<SafeTensors> {
    ensure!(names.len() == model.nc(), "wrong number of class names");
    let meta = BTreeMap::from([
        (
            "architecture".into(),
            format!("yolo26-{}", model.task().name()),
        ),
        (
            "keypoint_shape".into(),
            serde_json::to_string(&model.keypoint_shape())?,
        ),
        ("scale".into(), model.scale().to_string()),
        ("nc".into(), model.nc().to_string()),
        ("names".into(), serde_json::to_string(names)?),
        ("deploy".into(), model.is_deployed().to_string()),
    ]);
    Ok(SafeTensors::new(
        model
            .named_parameters()
            .into_iter()
            .chain(model.named_buffers()),
        meta,
    )?)
}

pub fn coco_names() -> Result<Vec<String>> {
    #[derive(serde::Deserialize)]
    struct Names {
        names: BTreeMap<usize, String>,
    }
    Ok(
        serde_yaml::from_str::<Names>(include_str!("../cfg/datasets/coco8.yaml"))?
            .names
            .into_values()
            .collect(),
    )
}

/// Identify unfused and deployment heads without relying on filenames.
pub fn task(weights: &SafeTensors) -> Task {
    let m = &weights.tensors;
    if m.contains_key("model.17.classifier.1.bias") {
        Task::Semantic
    } else if m.contains_key("model.23.proto.upsample.weight") {
        Task::Segment
    } else if m.contains_key("model.23.one2one_cv4_kpts.0.bias") {
        Task::Pose
    } else if m.contains_key("model.23.one2one_cv4.0.2.bias") {
        Task::Obb
    } else {
        Task::Detect
    }
}
fn class_bias(weights: &SafeTensors) -> &'static str {
    if task(weights) == Task::Semantic {
        "model.17.classifier.1.bias"
    } else {
        "model.23.one2one_cv3.0.2.bias"
    }
}
pub fn keypoint_shape(weights: &SafeTensors) -> Result<[usize; 2]> {
    if task(weights) != Task::Pose {
        return Ok([17, 3]);
    }
    if let Some(shape) = weights.metadata.get("keypoint_shape") {
        return Ok(serde_json::from_str(shape)?);
    }
    let channels = weights.tensors["model.23.one2one_cv4_kpts.0.bias"].numel();
    if let Some(sigma) = weights.tensors.get("model.23.one2one_cv4_sigma.0.bias") {
        let k = sigma.numel() / 2;
        ensure!(k > 0 && channels.is_multiple_of(k), "invalid pose channels");
        return Ok([k, channels / k]);
    }
    ensure!(
        channels == 51,
        "custom fused pose models need keypoint_shape metadata"
    );
    Ok([17, 3])
}
/// Derive the source architecture from the stem and classification head.
pub fn identify(weights: &SafeTensors) -> Result<(Scale, usize, bool)> {
    let map = &weights.tensors;
    let fused = map.contains_key("model.0.weight");
    let key = if fused {
        "model.0.weight"
    } else {
        "model.0.conv.weight"
    };
    let first = map.get(key).context("missing stem")?.shape();
    let scale = match first.first() {
        Some(16) => Scale::N,
        Some(32) => Scale::S,
        Some(96) => Scale::X,
        Some(64) if map.keys().any(|k| k.starts_with("model.2.m.1.")) => Scale::L,
        Some(64) => Scale::M,
        _ => anyhow::bail!("unknown YOLO26 stem"),
    };
    let bias = map
        .get(class_bias(weights))
        .context("missing one-to-one classification head")?;
    ensure!(bias.ndim() == 1, "invalid classification bias");
    Ok((scale, bias.numel(), fused))
}

pub fn names(weights: &SafeTensors, nc: usize) -> Result<Vec<String>> {
    if let Some(names) = weights.metadata.get("names") {
        let v: Vec<String> = serde_json::from_str(names)?;
        ensure!(v.len() == nc, "invalid class names");
        return Ok(v);
    }
    let t = task(weights);
    if nc == t.default_nc() {
        match t {
            Task::Pose => return Ok(vec!["person".into()]),
            Task::Obb | Task::Semantic => {
                #[derive(serde::Deserialize)]
                struct Labels {
                    names: BTreeMap<usize, String>,
                }
                let yaml = if t == Task::Obb {
                    include_str!("../cfg/datasets/dota8.yaml")
                } else {
                    include_str!("../cfg/datasets/cityscapes8.yaml")
                };
                return Ok(serde_yaml::from_str::<Labels>(yaml)?
                    .names
                    .into_values()
                    .collect());
            }
            _ => {}
        }
    }
    if nc == 80 {
        coco_names()
    } else {
        Ok((0..nc).map(|i| i.to_string()).collect())
    }
}

pub fn classifier_width(weights: &SafeTensors) -> Result<usize> {
    let shape = weights
        .tensors
        .get(&class_bias(weights).replace(".bias", ".weight"))
        .context("missing classifier")?
        .shape();
    ensure!(shape.len() == 4, "invalid classifier dimensions");
    Ok(shape[1])
}

/// Read only inference weights, skipping optimizer and raw training tensors in a last checkpoint.
pub fn open(path: &Path) -> Result<(Yolo26, Vec<String>)> {
    ensure!(
        path.extension().is_some_and(|e| e == "safetensors"),
        "expected a .safetensors file"
    );
    let mut file = safetensors::SafeTensorFile::open_with_limits(path, limits())
        .with_context(|| format!("loading {}", path.display()))?;
    let weights = if file.tensors().keys().any(|k| k.starts_with("optim.")) {
        let keys: Vec<_> = file
            .tensors()
            .keys()
            .filter(|s| !s.starts_with("optim."))
            .cloned()
            .collect();
        let mut tensors = BTreeMap::new();
        for k in keys {
            tensors.insert(k.clone(), file.read_tensor(&k)?);
        }
        SafeTensors {
            tensors,
            metadata: file.metadata().clone(),
        }
    } else {
        file.read_all()?
    };
    let (scale, nc, fused) = identify(&weights)?;
    let mut model = Yolo26::build(
        scale,
        nc,
        0,
        Some(classifier_width(&weights)?),
        task(&weights),
        keypoint_shape(&weights)?,
    )?;
    if fused {
        model = model.into_deploy()?;
    }
    restore(&model, &weights, None)?;
    Ok((model, names(&weights, nc)?))
}

/// Restore through XiyiML's native state validation. A destination label list enables
/// fine-tuning across taxonomies. Only class-output rows are remapped.
pub fn restore(
    model: &Yolo26,
    weights: &SafeTensors,
    transfer_names: Option<&[String]>,
) -> Result<()> {
    let (scale, nc, fused) = identify(weights)?;
    ensure!(
        scale == model.scale() && fused == model.is_deployed() && task(weights) == model.task(),
        "checkpoint task, scale or deployment mode mismatch"
    );
    let mut state = weights.clone();
    state.tensors.retain(|key, _| !key.starts_with("optim."));
    if let Some(target) = transfer_names {
        ensure!(
            target.len() == model.nc() && !fused,
            "transfer requires an unfused detector with matching class labels"
        );
        if model.task() == Task::Pose && model.keypoint_shape() != keypoint_shape(weights)? {
            // A different skeleton changes both the projection and the hidden tower width.
            for (k, t) in model
                .named_parameters()
                .into_iter()
                .chain(model.named_buffers())
            {
                if k.starts_with("model.23.cv4") || k.starts_with("model.23.one2one_cv4") {
                    state.tensors.insert(k, t);
                }
            }
        }
        let source = names(weights, nc)?;
        let numeric = |v: &[String]| v.iter().enumerate().all(|(i, n)| *n == i.to_string());
        let norm = |s: &String| s.trim().to_lowercase();
        let lookup: BTreeMap<_, _> = source
            .iter()
            .enumerate()
            .map(|(i, n)| (norm(n), i))
            .collect();
        let meaningful = !numeric(&source) && !numeric(target);
        let mapping: Vec<_> = target
            .iter()
            .enumerate()
            .map(|(i, n)| {
                if meaningful {
                    lookup.get(&norm(n)).copied()
                } else if nc == target.len() {
                    Some(i)
                } else {
                    None
                }
            })
            .collect();
        if target.len() != nc || mapping.iter().enumerate().any(|(i, v)| *v != Some(i)) {
            let params: BTreeMap<_, _> = model.named_parameters().into_iter().collect();
            let mut paths = Vec::new();
            if model.task() == Task::Semantic {
                paths.push("model.17.classifier.1".to_string());
                paths.push("model.17.aux_head.1".to_string());
            } else {
                for branch in ["cv3", "one2one_cv3"] {
                    for i in 0..3 {
                        paths.push(format!("model.23.{branch}.{i}.2"));
                    }
                }
                if model.task() == Task::Segment {
                    paths.push("model.23.proto.semseg.2".into());
                }
            }
            for path in paths {
                for suffix in ["weight", "bias"] {
                    let k = format!("{path}.{suffix}");
                    let src = state.tensors.get(&k).context("missing class output")?;
                    let dest = &params[&k];
                    let mut size = dest.shape();
                    size[0] = nc;
                    ensure!(
                        src.shape() == size && src.dtype() == dest.dtype(),
                        "invalid class output {k}"
                    );
                    let row = src.numel() / nc;
                    let src = src.data();
                    let mut values = dest.data();
                    for (to, from) in mapping.iter().enumerate() {
                        if let Some(from) = *from {
                            values[to * row..(to + 1) * row]
                                .copy_from_slice(&src[from * row..(from + 1) * row]);
                        }
                    }
                    state.tensors.insert(
                        k,
                        xiyiml::Tensor::new_with_dtype(values, dest.shape(), dest.dtype())?,
                    );
                }
            }
            println!(
                "Matched {}/{} classes by name",
                mapping.iter().flatten().count(),
                mapping.len()
            );
        }
    } else {
        ensure!(
            nc == model.nc(),
            "expected {} classes, checkpoint has {nc}",
            model.nc()
        );
    }
    for (key, t) in &state.tensors {
        if key.ends_with("running_var") {
            ensure!(
                t.data().iter().all(|&v| v >= 0.),
                "negative variance in {key}"
            );
        }
    }
    state.restore_model(model)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_preserves_hidden_channels_and_maps_rows() -> Result<()> {
        let m = Yolo26::new(Scale::N, 80, 12)?;
        let state = snapshot(&m, &coco_names()?)?;
        let dest = Yolo26::build(
            Scale::N,
            2,
            43,
            Some(classifier_width(&state)?),
            Task::Detect,
            [17, 3],
        )?;
        let labels = [" DOG ".to_owned(), "my_object".to_owned()];
        let key = "model.23.one2one_cv3.0.2.weight";
        let before = snapshot(&dest, &labels)?.tensors[key].data();
        restore(&dest, &state, Some(&labels))?;
        let next = snapshot(&dest, &labels)?;
        let data = next.tensors[key].data();
        assert_eq!(data.len(), 160);
        assert_eq!(&data[..80], &state.tensors[key].data()[16 * 80..17 * 80]);
        assert_eq!(&data[80..], &before[80..]);
        let mut broken = state.clone();
        broken.tensors.remove("model.23.one2one_cv3.2.2.bias");
        let before = snapshot(&dest, &labels)?.tensors["model.0.conv.weight"].data();
        assert!(restore(&dest, &broken, Some(&labels)).is_err());
        assert_eq!(
            before,
            snapshot(&dest, &labels)?.tensors["model.0.conv.weight"].data()
        );
        Ok(())
    }
}
