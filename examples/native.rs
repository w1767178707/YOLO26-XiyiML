//! Minimal native XiyiML SafeTensors round-trip through the 25 checkpoints.
//! Usage: cargo run --release --example native
use anyhow::Result;
use xiyiml::{
    DType, Tensor,
    safetensors::{self, SafeTensorLimits},
};
use yolo26::{Scale, Task, Yolo26};

fn main() -> Result<()> {
    // The largest instance segmenter exceeds both default allocation limits.
    let limits = SafeTensorLimits {
        max_file_bytes: 320 * 1024 * 1024,
        max_elements: 80 * 1024 * 1024,
        ..Default::default()
    };
    for task in Task::ALL {
        for scale in Scale::ALL {
            let model = Yolo26::for_task(scale, task, task.default_nc(), [17, 3], 0)?;
            let path = format!("weights/yolo26{scale}{}.safetensors", task.suffix());
            let state = safetensors::load_with_limits(&path, limits)?;
            state.restore_model(&model)?;
            let x = Tensor::full(&[1, 3, 64, 96], 0.5, DType::F32)?;
            let shapes = if task == Task::Semantic {
                vec![model.semantic(&x)?.0.shape()]
            } else {
                let output = model.infer_task(&x)?;
                output
                    .maps
                    .iter()
                    .chain(&output.proto)
                    .map(Tensor::shape)
                    .collect()
            };
            println!(
                "{path}: {} tensors, {} parameters, {shapes:?}",
                state.tensors.len(),
                model.num_parameters()
            );
        }
    }
    Ok(())
}
