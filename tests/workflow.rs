//! Exercise the on-disk CLI contract using only Rust, SafeTensors and COCO8.
use anyhow::{Result, ensure};
use std::{fs, path::Path, process::Command};
use yolo26::weights;

fn run(args: &[&str], out: Option<&Path>) -> Result<()> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_yolo26"));
    cmd.args(args);
    if let Some(path) = out {
        cmd.arg("--out").arg(path);
    }
    let output = cmd.output()?;
    ensure!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(())
}

#[test]
#[ignore = "requires the COCO8 data and n-scale SafeTensors"]
fn train_resume_export_predict() -> Result<()> {
    let dir =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("workflow-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let last = dir.join("weights/last.safetensors");
    run(
        &[
            "detect",
            "train",
            "model=weights/yolo26n.safetensors",
            "imgsz=96",
            "epochs=1",
            "batch=2",
        ],
        Some(&dir),
    )?;
    run(
        &["train", "--resume", last.to_str().unwrap(), "--epochs", "2"],
        None,
    )?;
    let csv = fs::read_to_string(dir.join("results.csv"))?;
    assert_eq!(csv.lines().count(), 3);
    let deploy = dir.join("deploy.safetensors");
    run(
        &["export", "--model", last.to_str().unwrap()],
        Some(&deploy),
    )?;
    assert!(weights::open(&deploy)?.0.is_deployed());
    let image = "datasets/coco8/images/val/000000000036.jpg";
    run(
        &[
            "predict",
            "--source",
            image,
            "--model",
            deploy.to_str().unwrap(),
            "--imgsz",
            "96",
        ],
        Some(&dir),
    )?;
    let results: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("predictions.json"))?)?;
    assert_eq!(results["names"][0], "person");
    assert!(
        dir.join(results["images"][0]["image"].as_str().unwrap())
            .is_file()
    );
    fs::remove_dir_all(dir)?;
    Ok(())
}
#[test]
#[ignore = "requires four datasets and n-scale SafeTensors"]
fn task_checkpoints_and_exports() -> Result<()> {
    for (task, alias, path) in [
        ("segment", "seg", "coco8-seg/images/val/000000000036.jpg"),
        ("pose", "pose", "coco8-pose/images/val/000000000113.jpg"),
        (
            "obb",
            "obb",
            "dota8/images/val/P1470__1024__3296___1648.jpg",
        ),
        (
            "semantic",
            "sem",
            "cityscapes8/images/val/aachen_000004_000019.png",
        ),
    ] {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("workflow-{task}-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let last = dir.join("weights/last.safetensors");
        let weights = format!("weights/yolo26n-{alias}.safetensors");
        let image = format!("datasets/{path}");
        run(
            &[
                alias, "train", "--model", &weights, "imgsz=96", "epochs=1", "batch=2",
            ],
            Some(&dir),
        )?;
        run(
            &["train", "--resume", last.to_str().unwrap(), "epochs=2"],
            None,
        )?;
        let record = fs::read_to_string(dir.join("results.csv"))?;
        assert_eq!(record.lines().count(), 3);
        assert!(!record.contains("NaN"));
        let deploy = dir.join("deploy.safetensors");
        run(
            &["export", "--model", last.to_str().unwrap()],
            Some(&deploy),
        )?;
        let (model, _) = weights::open(&deploy)?;
        assert!(model.is_deployed());
        assert_eq!(model.task().name(), task);
        run(
            &["val", "--model", deploy.to_str().unwrap(), "imgsz=96"],
            None,
        )?;
        run(
            &["predict", "--model", &weights, "--source", &image],
            Some(&dir),
        )?;
        let report: serde_json::Value =
            serde_json::from_slice(&fs::read(dir.join("predictions.json"))?)?;
        assert_eq!(report["task"], task);
        let first = &report["images"][0];
        let d = &first["detections"][0];
        match task {
            "pose" => assert_eq!(d["keypoints"].as_array().unwrap().len(), 17),
            "obb" => {
                assert_eq!(d["corners"].as_array().unwrap().len(), 4);
                assert_eq!(d["obb"].as_array().unwrap().len(), 5);
            }
            _ => {
                let mask = if task == "semantic" {
                    &first["mask"]
                } else {
                    &d["mask"]
                };
                let mask = image::open(dir.join(mask.as_str().unwrap()))?.to_luma8();
                assert_eq!(mask.dimensions(), image::image_dimensions(&image)?);
                assert!(mask.as_raw().iter().any(|&v| v > 0));
            }
        }
        fs::remove_dir_all(dir)?;
    }
    Ok(())
}

#[test]
fn rejects_non_native_weights() {
    let err = weights::read(Path::new("unused.bin")).unwrap_err();
    assert!(err.to_string().contains(".safetensors"));
}
