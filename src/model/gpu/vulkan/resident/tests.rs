use super::*;
use crate::{
    Scale,
    loss::{Target, task_loss},
    model::gpu,
    optim::Optimizer,
};

#[test]
#[ignore = "requires a Vulkan adapter"]
fn resident_accumulation_and_transfer_budget() -> Result<()> {
    let _session = gpu::enable(None)?;
    let x = Tensor::from_f32_values(
        (0..2 * 3 * 64 * 64)
            .map(|i| (i * 13 % 251) as f32 / 251.)
            .collect(),
        vec![2, 3, 64, 64],
    )?;
    let mut label = Label::from(Target {
        batch: 1,
        class: 1,
        xyxy: [7., 8., 37., 42.],
    });
    label.polygon = vec![[7., 8.], [37., 8.], [37., 42.], [7., 42.]];
    label.keypoints.push([22., 25., 2.]);
    label.obb = Some([22., 25., 30., 34., 0.15]);
    let mut ids = vec![0; 2 * 64 * 64];
    ids[64 * 64..].fill(1);
    for task in Task::ALL {
        let build = || Yolo26::for_task(Scale::N, task, 2, [1, 3], 5);
        let mut reference = build()?;
        reference.train();
        let mut model = build()?;
        model.train();
        let ema = build()?;
        let labels = std::slice::from_ref(&label);
        let expected = if task == Task::Semantic {
            let (main, aux) = reference.semantic(&x)?;
            semantic::loss(&main, aux.as_ref(), &ids, 64, false)?
        } else {
            task_loss(
                &reference.forward_train(&x)?,
                labels,
                reference.flow(),
                0,
                2,
            )?
        };
        expected.backward()?;
        let mut resident = Resident::new(&model, &ema, Kind::Sgd, 0.0005)?;
        let before = resident.gpu.transfer_stats();
        for _ in 0..2 {
            let value = resident.backward(&model, &x, labels, &ids, false, 0, 2)?;
            assert!(
                (value - expected.item()?).abs() < 2e-5 * (1. + value.abs()),
                "{task:?} {value} vs {}",
                expected.item()?
            );
        }
        assert!(resident.sync().is_err());
        let stats = resident.gpu.transfer_stats().since(before);
        // Even the two combined batches should transfer less than one model.
        let bytes = (4 * model.num_parameters()) as u64;
        eprintln!("{task:?} model={bytes} B, two resident batches {stats:?}");
        assert!(stats.uploaded_bytes < bytes && stats.downloaded_bytes < bytes);
        let grads = resident
            .gpu
            .download(&resident.grads.values().collect::<Vec<_>>())?;
        let params: BTreeMap<_, _> = reference.named_parameters().into_iter().collect();
        assert_eq!(grads.len(), params.len());
        let mut delta = 0.;
        let mut norm = 0.;
        for (name, g) in resident.grads.keys().zip(grads) {
            for (v, target) in g.data().iter().zip(params[name].grad().unwrap()) {
                delta += (v - 2. * target).powi(2);
                norm += (2. * target).powi(2);
            }
        }
        assert!(
            norm > 0. && delta.sqrt() < 0.002 * norm.sqrt(),
            "{task:?} relative grad L2 {}",
            (delta / norm).sqrt()
        );
        resident.step(0.01, 0.9, 0., 0.25)?;
        resident.sync()?;
        assert!(resident.grads.is_empty());
        for ((key, p), (_, average)) in model.named_parameters().iter().zip(ema.named_parameters())
        {
            for ((v, old), e) in p.data().iter().zip(params[key].data()).zip(average.data()) {
                assert!(
                    (e - (0.25 * old + 0.75 * v)).abs() < 1e-5 * (1. + e.abs()),
                    "{key}"
                );
            }
        }
        for (_, count) in ema
            .named_buffers()
            .into_iter()
            .filter(|(_, t)| t.dtype() == DType::I64)
        {
            assert_eq!(count.data_i64()?, [2]);
        }
        let mut host = Optimizer::new(model.named_parameters(), Kind::Sgd, 0.0005)?;
        host.restore(&resident.state()?)?;
        resident.restore(&host.state()?)?;
    }
    Ok(())
}
