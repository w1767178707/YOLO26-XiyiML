use anyhow::Result;
use std::path::Path;
use xiyiml::{DType, Tensor, nn::Module, no_grad};
use yolo26::{
    Scale, Yolo26,
    loss::{Target, detection_loss},
    weights,
};

const COUNTS: [usize; 5] = [2_572_280, 10_009_784, 21_896_248, 26_299_704, 58_993_368];

#[test]
fn all_scales() -> Result<()> {
    for (s, count) in Scale::ALL.into_iter().zip(COUNTS) {
        let model = Yolo26::new(s, 80, 42)?;
        assert_eq!(model.layers().len(), 24);
        assert_eq!(model.num_parameters(), count, "{s}");
        let x = Tensor::full(&[1, 3, 32, 32], 0.5, DType::F32)?;
        let y = model.infer(&x)?;
        assert_eq!(
            y.map(|t| t.shape()),
            [vec![1, 84, 4, 4], vec![1, 84, 2, 2], vec![1, 84, 1, 1]]
        );
    }
    Ok(())
}

#[test]
fn train_backprop() -> Result<()> {
    check_gradients(Scale::N)
}

#[test]
#[ignore = "memory-intensive backward pass for each larger model"]
fn larger_models_backprop() -> Result<()> {
    for s in [Scale::S, Scale::M, Scale::L, Scale::X] {
        check_gradients(s)?;
        eprintln!("YOLO26{s} backward ok");
    }
    Ok(())
}

fn check_gradients(scale: Scale) -> Result<()> {
    let mut model = Yolo26::new(scale, 3, 5)?;
    model.train();
    let x = Tensor::from_f32_values(
        (0..2 * 3 * 64 * 64)
            .map(|i| (i * 13 % 251) as f32 / 251.)
            .collect(),
        vec![2, 3, 64, 64],
    )?;
    assert!(model.forward(&x).is_err());
    let out = model.forward_train(&x)?;
    let loss = detection_loss(
        &out.one2many,
        &out.one2one,
        &[Target {
            batch: 1,
            class: 2,
            xyxy: [7., 9., 31., 41.],
        }],
        0,
        2,
    )?;
    assert!(loss.item()?.is_finite());
    loss.backward()?;
    let params = model.named_parameters();
    for (name, t) in params {
        let g = t.grad().unwrap_or_else(|| panic!("missing grad {name}"));
        assert!(g.iter().all(|v| v.is_finite()), "{name}");
        if name == "model.0.conv.weight" || name.ends_with("cv3.0.2.bias") {
            assert!(g.iter().any(|v| *v != 0.), "{name}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires five COCO SafeTensors files in weights/"]
fn parity() -> Result<()> {
    let x = Tensor::from_f32_values(
        (0..3 * 64 * 96)
            .map(|i| ((i * 37 + 11) % 256) as f32 / 255.)
            .collect(),
        vec![1, 3, 64, 96],
    )?;
    for (s, count) in Scale::ALL.into_iter().zip(COUNTS) {
        let (model, names) = weights::open(Path::new(&format!("weights/yolo26{s}.safetensors")))?;
        assert_eq!(model.scale(), s);
        assert_eq!(names.len(), 80);
        assert_eq!(model.num_parameters(), count);
        let bytes = std::fs::read(format!("tests/fixtures/{s}.f32"))?;
        let reference: Vec<f64> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c) as f64)
            .collect();
        let compare = |m: &Yolo26| -> Result<()> {
            let y = no_grad(|| m.forward(&x))?;
            assert_eq!(y.shape(), [1, 84, 126]);
            assert_eq!(y.numel(), reference.len());
            assert!(y.data().iter().all(|v| v.is_finite()));
            let errors: Vec<_> = y
                .data()
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .collect();
            let max = errors.iter().copied().fold(0., f64::max);
            let mean = errors.iter().sum::<f64>() / errors.len() as f64;
            eprintln!(
                "YOLO26{s} deploy={} params={} max={max:.7} mean={mean:.7}",
                m.is_deployed(),
                m.num_parameters()
            );
            assert!(max < 0.0005 && mean < 0.00002, "{s} parity");
            Ok(())
        };
        compare(&model)?;
        compare(&model.into_deploy()?)?;
    }
    Ok(())
}

// Independent reference from Ultralytics 8.4.244 E2ELoss, default gains, after
// two of five epochs. Includes overlapping objects and a small target.
#[test]
fn loss_and_gradient_parity() -> Result<()> {
    let branch = |offset: usize| {
        [8, 16, 32].map(|s| {
            let (h, w) = (64 / s, 96 / s);
            let values = (0..2 * 7 * h * w)
                .map(|i| {
                    let v = ((i * 17 + offset) % 101) as f32;
                    if i / (h * w) % 7 < 4 {
                        v / 64. + 0.5
                    } else {
                        v / 32. - 6.
                    }
                })
                .collect();
            let t = Tensor::from_f32_values(values, vec![2, 7, h, w]).unwrap();
            t.set_requires_grad(true).unwrap();
            t
        })
    };
    let (many, one) = (branch(7), branch(29));
    let targets = [
        Target {
            batch: 0,
            class: 0,
            xyxy: [5., 7., 36., 38.],
        },
        Target {
            batch: 0,
            class: 2,
            xyxy: [18., 12., 48., 45.],
        },
        Target {
            batch: 0,
            class: 1,
            xyxy: [51., 20., 59., 27.],
        },
        Target {
            batch: 1,
            class: 2,
            xyxy: [25., 6., 74., 52.],
        },
    ];
    let loss = detection_loss(&many, &one, &targets, 2, 5)?;
    let value = loss.item()?;
    loss.backward()?;
    let actual: Vec<_> = many
        .iter()
        .chain(one.iter())
        .flat_map(|t| t.grad().unwrap())
        .collect();
    let reference = include_bytes!("fixtures/e2e_grad.f32").as_chunks::<4>().0;
    assert_eq!(reference.len(), actual.len());
    assert!(actual.iter().all(|v| v.is_finite()));
    let max = actual
        .iter()
        .zip(reference)
        .map(|(x, b)| (x - f32::from_le_bytes(*b) as f64).abs())
        .fold(0., f64::max);
    eprintln!("E2ELoss {value}, max gradient error {max}");
    assert!((value - 19.413494110107422).abs() < 0.0001 && max < 0.00001);
    Ok(())
}
