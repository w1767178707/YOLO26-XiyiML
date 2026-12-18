//! Raw feature parity before confidence filtering, cropping or resizing.
use anyhow::Result;
use std::path::Path;
use xiyiml::Tensor;
use yolo26::{Scale, Task, Yolo26, weights};

const COUNTS: [[usize; 4]; 5] = [
    [3126280, 3679464, 2652984, 1632902],
    [11505800, 11809352, 10531832, 6503142],
    [27112072, 24222664, 23493688, 14317670],
    [31515528, 28626120, 27897144, 17867110],
    [70693800, 62731860, 62661528, 40157702],
];

fn compare(model: &Yolo26, x: &Tensor, reference: &[u8]) -> Result<()> {
    let mut actual = vec![];
    if model.task() == Task::Semantic {
        actual = model.semantic(x)?.0.data();
    } else {
        let output = model.infer_task(x)?;
        let levels = output
            .maps
            .iter()
            .map(|m| {
                let s = m.shape();
                m.reshape(&[s[0], s[1], s[2] * s[3]])
            })
            .collect::<xiyiml::Result<Vec<_>>>()?;
        actual.extend(Tensor::concat(&levels, 2)?.data());
        if let Some(proto) = output.proto {
            actual.extend(proto.data());
        }
    }
    assert_eq!(actual.len() * 4, reference.len());
    let errors = actual
        .iter()
        .zip(reference.as_chunks::<4>().0)
        .map(|(v, b)| (v - f32::from_le_bytes(*b) as f64).abs());
    let max = errors.clone().fold(0., f64::max);
    let mean = errors.sum::<f64>() / actual.len() as f64;
    eprintln!(
        "{}{} deployed={} max={max:.7} mean={mean:.7}",
        model.scale(),
        model.task().suffix(),
        model.is_deployed()
    );
    assert!(max < 0.001 && mean < 0.00005);
    Ok(())
}

#[test]
#[ignore = "requires the 20 task-specific SafeTensors weights"]
fn task_parity() -> Result<()> {
    let x = Tensor::from_f32_values(
        (0..3 * 64 * 96)
            .map(|i| ((i * 37 + 11) % 256) as f32 / 255.)
            .collect(),
        vec![1, 3, 64, 96],
    )?;
    for (s, counts) in Scale::ALL.into_iter().zip(COUNTS) {
        for (task, count) in Task::ALL.into_iter().skip(1).zip(counts) {
            let stem = format!("{s}{}", task.suffix());
            let (m, names) =
                weights::open(Path::new(&format!("weights/yolo26{stem}.safetensors")))?;
            assert_eq!(
                (m.scale(), m.task(), m.nc(), names.len()),
                (s, task, task.default_nc(), task.default_nc())
            );
            assert_eq!(m.num_parameters(), count, "{stem}");
            let bytes = std::fs::read(format!("tests/fixtures/{stem}.f32"))?;
            compare(&m, &x, &bytes)?;
            compare(&m.into_deploy()?, &x, &bytes)?;
        }
    }
    Ok(())
}
#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires all 25 weights, five sample datasets and a hardware Vulkan adapter"]
fn train_all_heads_and_scales_on_gpu() -> Result<()> {
    use xiyiml::nn::Module;
    use yolo26::{data::Dataset, loss, model::gpu, semantic};
    let session = gpu::enable(None)?;
    eprintln!("{session}");
    for s in Scale::ALL {
        for task in Task::ALL {
            let stem = format!("yolo26{s}{}", task.suffix());
            let (mut model, _) = weights::open(Path::new(&format!("weights/{stem}.safetensors")))?;
            let data = Dataset::open_task(task.default_data(), "train", task)?;
            model.train();
            let loss = if task == Task::Semantic {
                let (x, ids) = data.semantic_batch(&[0, 1], 96, None)?;
                let (main, aux) = model.semantic(&x)?;
                semantic::loss(&main, aux.as_ref(), &ids, 96, true)?
            } else {
                let (x, labels) = data.task_batch(&[0, 1], 96, None, false)?;
                let out = model.forward_train(&x)?;
                loss::task_loss(&out, &labels, model.flow(), 0, 2)?
            };
            let value = loss.item()?;
            assert!(value.is_finite() && value > 0., "{stem} loss");
            loss.backward()?;
            let mut norm = 0.;
            for (name, p) in model.named_parameters() {
                let grad = p
                    .grad()
                    .unwrap_or_else(|| panic!("{stem} missing gradient {name}"));
                assert!(grad.iter().all(|v| v.is_finite()), "{stem} {name}");
                norm += grad.into_iter().map(f64::abs).sum::<f64>();
            }
            assert!(norm > 0. && norm.is_finite());
            eprintln!("{stem} loss={value:.6} gradient L1={norm:.3}");
        }
    }
    Ok(())
}
#[test]
fn transfer_new_taxonomies_and_keypoints() -> Result<()> {
    for task in Task::ALL.into_iter().skip(1) {
        let src = Yolo26::for_task(Scale::N, task, 3, [17, 3], 9)?;
        let state = weights::snapshot(&src, &["car".into(), "bike".into(), "dog".into()])?;
        let dest = Yolo26::for_task(Scale::N, task, 2, [5, 2], 19)?;
        let names = ["bike".into(), "cat".into()];
        weights::restore(&dest, &state, Some(&names))?;
        let remapped = weights::snapshot(&dest, &names)?;
        let paths: &[&str] = match task {
            Task::Semantic => &["model.17.classifier.1", "model.17.aux_head.1"],
            Task::Segment => &[
                "model.23.cv3.2.2",
                "model.23.one2one_cv3.0.2",
                "model.23.proto.semseg.2",
            ],
            _ => &["model.23.cv3.0.2", "model.23.one2one_cv3.2.2"],
        };
        for p in paths {
            let k = format!("{p}.weight");
            let n = remapped.tensors[&k].numel() / 2;
            assert_eq!(
                &remapped.tensors[&k].data()[..n],
                &state.tensors[&k].data()[n..2 * n],
                "{k}"
            );
        }
        let deployed = weights::snapshot(&dest.into_deploy()?, &names)?;
        assert_eq!(weights::task(&deployed), task);
        if task == Task::Pose {
            assert_eq!(weights::keypoint_shape(&deployed)?, [5, 2]);
        }
    }
    Ok(())
}
