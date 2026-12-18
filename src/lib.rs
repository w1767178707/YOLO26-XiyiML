//! YOLO26 in Rust with XiyiML CPU and optional Vulkan execution.
pub mod data;
pub mod detect;
pub mod engine;
pub mod loss;
pub mod metrics;
pub mod model;
pub mod optim;
pub mod semantic;
pub mod weights;
pub use model::{Scale, Yolo26};

#[derive(
    Debug,
    Default,
    Clone,
    Copy,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    clap::ValueEnum,
)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    #[default]
    Detect,
    #[value(alias = "seg")]
    #[serde(alias = "seg")]
    Segment,
    Pose,
    Obb,
    #[value(alias = "sem")]
    #[serde(alias = "sem")]
    Semantic,
}
impl Task {
    pub const ALL: [Task; 5] = [
        Self::Detect,
        Self::Segment,
        Self::Pose,
        Self::Obb,
        Self::Semantic,
    ];
    pub fn suffix(self) -> &'static str {
        match self {
            Self::Detect => "",
            Self::Segment => "-seg",
            Self::Pose => "-pose",
            Self::Obb => "-obb",
            Self::Semantic => "-sem",
        }
    }
    pub fn default_nc(self) -> usize {
        match self {
            Self::Detect | Self::Segment => 80,
            Self::Pose => 1,
            Self::Obb => 15,
            Self::Semantic => 19,
        }
    }
    pub fn default_data(self) -> &'static str {
        match self {
            Self::Detect => "cfg/datasets/coco8.yaml",
            Self::Segment => "cfg/datasets/coco8-seg.yaml",
            Self::Pose => "cfg/datasets/coco8-pose.yaml",
            Self::Obb => "cfg/datasets/dota8.yaml",
            Self::Semantic => "cfg/datasets/cityscapes8.yaml",
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Detect => "detect",
            Self::Segment => "segment",
            Self::Pose => "pose",
            Self::Obb => "obb",
            Self::Semantic => "semantic",
        }
    }
    pub fn extras(self, [k, d]: [usize; 2]) -> usize {
        match self {
            Self::Detect | Self::Semantic => 0,
            Self::Segment => 32,
            Self::Pose => k * d,
            Self::Obb => 1,
        }
    }
}
