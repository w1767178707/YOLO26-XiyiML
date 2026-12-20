//! Thread-local XiyiML Vulkan selection. The current device is used by all
//! YOLO26 models on the calling thread. There is no implicit CPU fallback.
use super::Step;
use std::{fmt, rc::Rc};
use xiyiml::{Error, Result, Tensor};

/// Holds this thread's Vulkan device until dropped. Keep the session alive
/// across the whole training/inference loop to reuse the compiled graph.
#[must_use = "keep the GPU session alive while running the model"]
#[derive(Debug)]
pub struct Session {
    name: String,
    // A non-Send token also lets us distinguish a later device selection.
    _token: Rc<()>,
}

impl Session {
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl fmt::Display for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        #[cfg(feature = "gpu")]
        vulkan::close(&self._token);
    }
}

#[cfg(feature = "gpu")]
mod vulkan;

#[cfg(feature = "gpu")]
mod precision;
#[cfg(feature = "gpu")]
pub(crate) use vulkan::resident::Resident;
#[cfg(all(test, feature = "gpu"))]
pub(crate) use vulkan::{active_device, mixed_precision};
#[cfg(feature = "gpu")]
pub use vulkan::{devices, disable, enable, enable_with_precision, enabled, transfer_stats};

#[cfg(feature = "gpu")]
pub(super) fn run(
    input: &Tensor,
    steps: &[Step],
    outputs: &[usize],
    train: bool,
) -> Result<Vec<Tensor>> {
    if outputs.is_empty() || outputs.iter().any(|&i| i == 0 || i > steps.len()) {
        return Err(Error::InvalidShape("invalid YOLO26 output node".into()));
    }
    vulkan::run(input, steps, outputs, train)
}

#[cfg(not(feature = "gpu"))]
mod unavailable {
    use super::*;
    fn error() -> Error {
        Error::InvalidArgument(
            "GPU support was disabled at build time. Rebuild with --features gpu.".into(),
        )
    }
    pub fn enable(_adapter: Option<&str>) -> Result<Session> {
        Err(error())
    }
    pub fn enable_with_precision(_adapter: Option<&str>, _amp: bool) -> Result<Session> {
        Err(error())
    }
    pub fn devices() -> Result<Vec<String>> {
        Err(error())
    }
    pub fn disable() {}
    pub fn enabled() -> bool {
        false
    }
    pub(in crate::model) fn run(
        _input: &Tensor,
        _steps: &[Step],
        _outputs: &[usize],
        _train: bool,
    ) -> Result<Vec<Tensor>> {
        Err(error())
    }
}
#[cfg(not(feature = "gpu"))]
pub(super) use unavailable::run;
#[cfg(not(feature = "gpu"))]
pub use unavailable::{devices, disable, enable, enable_with_precision, enabled};
#[cfg(all(test, feature = "gpu"))]
mod tests;
