use super::*;
use crate::metrics::{Metrics, prob_iou};
use image::{GrayImage, Luma};

fn sample(task: Task) -> Dataset {
    Dataset {
        names: vec!["person".into()],
        images: vec![],
        task,
        keypoint_shape: [2, 3],
        flip_idx: vec![1, 0],
        semantic: None,
    }
}

#[test]
fn clips_and_rasterizes_a_concave_instance() -> Result<()> {
    let d = sample(Task::Segment);
    assert!(d.parse(0, &[0., 0., 0., 1., 1., 0.5, 0.5]).is_err()); // collinear
    assert!(d.parse(0, &[0., 0., 0., 1., 1., 1., 0., 0.]).is_err());
    let mut label = d.parse(1, &[0., 0., 0., 1., 0., 1., 0.5, 0.5, 0.5, 0.5, 1., 0., 1.])?;
    assert!(label.transform([8.; 2], [-2., 0.], [8.; 2]));
    assert_eq!(label.target.xyxy, [0., 0., 6., 8.]);
    assert_eq!(
        label.mask(4, 4, 0.5),
        [1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    );
    label.flip(8., &[]);
    assert_eq!(
        label.mask(4, 4, 0.5),
        [0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1]
    );
    assert!(!label.transform([1.; 2], [8., 0.], [8.; 2]));
    Ok(())
}

#[test]
fn pose_visibility_follows_crop_and_joint_permutation() -> Result<()> {
    let mut d = sample(Task::Pose);
    let mut row = [0., 0.5, 0.5, 1., 1., 0.25, 0.5, 1., 0.75, 0.25, 2.];
    let mut p = d.parse(0, &row)?;
    assert!(p.transform([32.; 2], [-10., 0.], [32.; 2]));
    p.flip(32., &d.flip_idx);
    assert_eq!(p.keypoints, [[18., 8., 2.], [0.; 3]]);
    row[7] = 3.;
    assert!(d.parse(0, &row).is_err());
    d.keypoint_shape = [2, 2];
    let p = d.parse(0, &[0., 0.5, 0.5, 1., 1., 0.25, 0.5, -1., -1.])?;
    assert_eq!(p.keypoints, [[0.25, 0.5, 1.], [0.; 3]]);
    Ok(())
}

#[test]
fn oriented_fit_uses_pixel_aspect_and_flip_preserves_shape() -> Result<()> {
    let d = sample(Task::Obb);
    let r = [48., 32., 25., 10., 0.55];
    let mut row = vec![0.];
    for [x, y] in obb_corners(r) {
        row.extend([x / 128., y / 64.]);
    }
    let mut p = d.parse(0, &row)?;
    assert!(p.transform([128., 64.], [0.; 2], [128., 64.]));
    assert!(prob_iou(r, p.obb.unwrap()) > 0.999);
    p.flip(128., &[]);
    assert!(prob_iou([80., 32., 25., 10., -0.55], p.obb.unwrap()) > 0.999);
    assert!(d.parse(0, &row[..7]).is_err());
    let mut tile = d.parse(0, &[0., -0.25, 0., 0.5, 0., 0.5, 1., -0.25, 1.])?;
    assert!(tile.transform([32., 16.], [32., 0.], [64.; 2]));
    assert_eq!(tile.target.xyxy, [32., 0., 48., 16.]);
    Ok(())
}

#[test]
fn restore_and_draw_all_geometry() {
    let lb = Letterbox::new(64, 32, 32);
    let mut p = Prediction::from(Detection {
        class: 0,
        score: 0.9,
        xyxy: [0., 8., 32., 24.],
    });
    p.obb = Some([16., 16., 22., 8., 0.2]);
    p.keypoints = vec![[16., 16., 0.9]; 17];
    p.mask = Some(GrayImage::from_fn(32, 32, |x, y| {
        Luma([if x < 16 && (8..24).contains(&y) {
            255
        } else {
            0
        }])
    }));
    lb.restore_predictions(std::slice::from_mut(&mut p), 32);
    assert_eq!(p.detection.xyxy, [0., 0., 64., 32.]);
    assert_eq!(p.keypoints[0], [32., 16., 0.9]);
    assert_eq!(p.obb.unwrap(), [32., 16., 44., 16., 0.2]);
    let mask = p.mask.as_ref().unwrap();
    assert_eq!(mask.dimensions(), (64, 32));
    assert_eq!(mask[(31, 0)], Luma([255]));
    assert_eq!(mask[(32, 31)], Luma([0]));
    let mut rgb = RgbImage::new(64, 32);
    draw_predictions(&mut rgb, &[p], &[]);
    assert_ne!(rgb[(32, 16)], Rgb([0; 3]));
}

#[test]
fn metrics_use_geometry_and_ignore_unannotated_joints() {
    let mut p = Prediction::from(Detection {
        class: 0,
        score: 1.,
        xyxy: [0., 0., 32., 32.],
    });
    let mut gt = Label::from(Target {
        batch: 0,
        class: 0,
        xyxy: p.detection.xyxy,
    });
    gt.keypoints = vec![[1., 1., 2.]; 17];
    gt.keypoints[1] = [0.; 3];
    gt.polygon = vec![[0., 0.], [32., 0.], [32., 16.], [0., 16.]];
    gt.obb = Some([16., 16., 28., 3., 0.]);
    let ap = |task, p: &Prediction| {
        let mut m = Metrics::default();
        m.update_task(
            task,
            std::slice::from_ref(p),
            std::slice::from_ref(&gt),
            0,
            32,
        );
        m.compute().map50_95
    };
    p.keypoints = vec![[1., 1., 1.]; 17];
    p.keypoints[1] = [30., 30., 1.];
    p.mask = Some(GrayImage::from_fn(8, 8, |_, y| {
        Luma([if y < 4 { 255 } else { 0 }])
    }));
    p.obb = Some([16., 16., 3., 28., std::f32::consts::FRAC_PI_2]);
    for task in [Task::Detect, Task::Pose, Task::Segment, Task::Obb] {
        assert!(ap(task, &p) > 0.999);
    }
    p.keypoints.fill([30., 30., 1.]);
    p.mask = Some(GrayImage::from_fn(8, 8, |_, y| {
        Luma([if y >= 4 { 255 } else { 0 }])
    }));
    p.obb = Some([16., 16., 3., 28., 0.]);
    for task in [Task::Pose, Task::Segment, Task::Obb] {
        assert_eq!(ap(task, &p), 0.);
    }
}

#[test]
fn semantic_polygons_binary_masks_and_auto_discovery() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "yolo26-semantic-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir(&root)?;
    fs::create_dir_all(root.join("images/val"))?;
    fs::create_dir_all(root.join("labels/val"))?;
    let yaml = root.join("data.yaml");
    let txt = root.join("labels/val/one.txt");
    let cfg = "val: images/val\nnames: [object]\n";
    let open = || Dataset::open_task(&yaml, "val", Task::Semantic);
    RgbImage::new(32, 16).save(root.join("images/val/one.png"))?;
    fs::write(&yaml, cfg)?;
    fs::write(&txt, "0 0 0 0.5 0 0.5 1 0 1\n")?;
    let binary = open()?;
    assert_eq!(binary.names, ["object"]);
    let (_, m) = binary.semantic_batch(&[0], 32, None)?;
    assert_eq!((m[0], m[32 * 10], m[32 * 10 + 21]), (255, 1, 0));

    fs::write(&yaml, "val: images/val\nnames: [large, small]\n")?;
    fs::write(&txt, "1 0 0 0.25 0 0.25 1 0 1\n0 0 0 0.5 0 0.5 1 0 1\n")?;
    let poly = open()?;
    assert_eq!(poly.names, ["large", "small", "background"]);
    let (_, m) = poly.semantic_batch(&[0], 32, None)?;
    assert_eq!((m[32 * 10], m[32 * 10 + 12], m[32 * 10 + 21]), (1, 0, 2));
    fs::write(&txt, "2 0 0 0.5 0 0.5 1 0 1\n")?;
    assert!(poly.semantic_batch(&[0], 32, None).is_err());

    // The default masks directory takes precedence over polygon labels.
    fs::create_dir_all(root.join("masks/val"))?;
    let mask = root.join("masks/val/one.png");
    GrayImage::from_fn(32, 16, |x, _| Luma([if x < 8 { 7 } else { 33 }])).save(&mask)?;
    fs::write(
        &yaml,
        format!("{cfg}label_mapping: {{7: ignore_label, 33: 1}}\n"),
    )?;
    let gray = open()?;
    let (_, m) = gray.semantic_batch(&[0], 32, None)?;
    assert_eq!((m[32 * 10], m[32 * 10 + 12]), (255, 1));
    RgbImage::new(32, 16).save(&mask)?;
    assert!(gray.semantic_batch(&[0], 32, None).is_err());
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
#[ignore = "requires local COCO8-seg, COCO8-pose, DOTA8 and Cityscapes8 datasets"]
fn official_task_datasets() -> Result<()> {
    let mut rng = Rng::new(26);
    for (name, task) in [
        ("coco8-seg", Task::Segment),
        ("coco8-pose", Task::Pose),
        ("dota8", Task::Obb),
        ("cityscapes8", Task::Semantic),
    ] {
        for split in ["train", "val"] {
            let d = Dataset::open_task(format!("cfg/datasets/{name}.yaml"), split, task)?;
            assert_eq!(d.images.len(), 4);
            let ids = [0, 1, 2, 3];
            if task == Task::Semantic {
                for r in [None, Some(&mut rng)] {
                    let (x, m) = d.semantic_batch(&ids, 128, r)?;
                    assert_eq!(x.shape(), [4, 3, 128, 128]);
                    assert_eq!(m.len(), 4 * 128 * 128);
                    assert!(m.iter().all(|&v| v == 255 || v < 19));
                    assert!(m.contains(&255) && m.contains(&0) && m.contains(&2));
                }
                continue;
            }
            let (x, labels) = d.task_batch(&ids, 640, None, false)?;
            assert_eq!(x.shape(), [4, 3, 640, 640]);
            assert!(!labels.is_empty());
            let mut metrics = Metrics::default();
            for i in ids {
                let predictions: Vec<_> = labels
                    .iter()
                    .filter(|l| l.target.batch == i)
                    .map(|l| Prediction {
                        detection: Detection {
                            class: l.target.class,
                            score: 1.,
                            xyxy: l.target.xyxy,
                        },
                        keypoints: l.keypoints.clone(),
                        obb: l.obb,
                        mask: if task == Task::Segment {
                            GrayImage::from_raw(640, 640, l.mask(640, 640, 1.))
                        } else {
                            None
                        },
                    })
                    .collect();
                metrics.update_task(task, &predictions, &labels, i, 640);
            }
            let map = metrics.compute().map50_95;
            eprintln!("{name} {split} labels {} AP {map}", labels.len());
            assert_eq!(map, 1.);
            if task == Task::Segment {
                let semantic =
                    Dataset::open_task(format!("cfg/datasets/{name}.yaml"), split, Task::Semantic)?;
                assert_eq!(semantic.names.len(), 81);
                let (_, ids) = semantic.semantic_batch(&ids, 128, None)?;
                assert!(ids.contains(&80) && ids.iter().any(|&id| id < 80));
            }
            let (_, aug) = d.task_batch(&ids, 128, Some(&mut rng), true)?;
            for l in aug {
                assert!(l.target.xyxy.iter().all(|v| (0.0..=128.).contains(v)));
                match task {
                    Task::Pose => assert_eq!(l.keypoints.len(), 17),
                    Task::Segment => assert!(l.polygon.len() >= 3),
                    Task::Obb => assert!(l.obb.is_some()),
                    _ => unreachable!(),
                }
            }
        }
    }
    Ok(())
}
