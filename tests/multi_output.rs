//! The public XiyiML module ports are also used by functional differentiation.
use anyhow::Result;
use xiyiml::{DType, Tensor, autograd::module_vjp, nn::Module, no_grad};
use yolo26::{Scale, Task, Yolo26};

#[test]
fn raw_ports_preserve_head_order_and_gradients() -> Result<()> {
    let x = Tensor::from_f32_values(
        (0..2 * 3 * 32 * 64)
            .map(|i| (i % 31) as f32 / 31.)
            .collect(),
        vec![2, 3, 32, 64],
    )?;
    for task in Task::ALL {
        let mut model = Yolo26::for_task(Scale::N, task, 3, [4, 3], 17)?;
        assert!(model.forward_multi(&[]).is_err());
        assert!(model.forward_multi(&[&x, &x]).is_err());
        let (eval, train) = match task {
            Task::Semantic => (1, 2),
            Task::Segment => (4, 8),
            _ => (3, 6),
        };
        let maps = no_grad(|| model.forward_multi(&[&x]))?;
        assert_eq!(maps.len(), eval);
        assert_eq!(&maps[0].shape()[2..], &[4, 8]);
        if task != Task::Semantic {
            assert_eq!(&maps[1].shape()[2..], &[2, 4]);
            assert_eq!(&maps[2].shape()[2..], &[1, 2]);
        }
        let seeds = maps
            .iter()
            .map(|v| Tensor::full(&v.shape(), 1., DType::F32))
            .collect::<xiyiml::Result<Vec<_>>>()?;
        let vjp = module_vjp(&model, &[&x], &seeds.iter().collect::<Vec<_>>())?;
        assert_eq!(vjp.outputs.len(), eval);
        for (actual, expected) in vjp.outputs.iter().zip(&maps) {
            assert_eq!(actual.data(), expected.data());
        }
        let dx = vjp.inputs[0].as_ref().unwrap();
        assert_eq!(dx.shape(), x.shape());
        assert!(dx.data().iter().all(|v| v.is_finite()));
        assert!(dx.data().iter().any(|v| *v != 0.));
        assert!(model.parameters().iter().all(|v| v.grad().is_none()));
        model.train();
        let outputs = no_grad(|| model.forward_multi(&[&x]))?;
        assert_eq!(outputs.len(), train);
        if task == Task::Semantic {
            assert_eq!(&outputs[1].shape()[2..], &[2, 4]);
        } else {
            for i in 0..3 {
                assert_eq!(outputs[i].shape(), outputs[i + 3].shape());
            }
            if task == Task::Segment {
                assert_eq!(outputs[6].shape(), maps[3].shape());
                assert_eq!(outputs[7].shape()[1], 3);
            }
        }
    }
    Ok(())
}
