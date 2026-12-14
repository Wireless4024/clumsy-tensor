//! Non-tensor compute on the clumsy device runtime. The library owns the
//! pipelines; the `clumsy-misc` binary is the reference command line over them.
//!
//! Device code lives in `clumsy-misc-kernels` and reaches a GPU as one module,
//! [`MISC`], outside the tensor catalogue: `Device::launch` loads it on first
//! use through the same validated path as the tensor families, on the device's
//! own stream, so these launches order with any tensor work on the same owner.
use anyhow::Context as _;
pub use clumsy_kernels::Module;
pub use clumsy_misc_kernels as kernels;
pub use clumsy_tensor::{
    Device,
    DeviceRef,
    DeviceSelector,
    Result,
};

#[cfg(feature = "bpe")]
pub mod bpe;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub mod buffer;
pub mod clock;
pub mod lz;
pub mod scan;
pub mod sort;
#[cfg_attr(not(feature = "bpe"), allow(dead_code))]
mod words;
#[cfg(feature = "zstd")]
pub mod zstd;

/// This extension's direct descriptor, with checked images and entry tables per backend.
pub static MISC: std::sync::LazyLock<Module> = std::sync::LazyLock::new(|| clumsy_kernels::include_module!("misc"));

/// Open an ordinary execution owner; modules load on first use.
pub fn open(selector: DeviceSelector) -> Result<Device> {
    match selector {
        DeviceSelector::Cpu => Ok(Device::Cpu),
        #[cfg(feature = "cuda")]
        DeviceSelector::Cuda(ordinal) => Device::cuda(ordinal),
        #[cfg(feature = "hip")]
        DeviceSelector::Hip(ordinal) => Device::hip(ordinal),
        #[cfg(not(all(feature = "cuda", feature = "hip")))]
        other => anyhow::bail!("{other} is not an enabled backend of clumsy-misc"),
    }
}

/// `CLUMSY_DEVICE` parsed as a selector; CPU when it is unset.
pub fn selector_from_env() -> Result<DeviceSelector> {
    match std::env::var("CLUMSY_DEVICE") {
        Ok(value) => value.parse().context("select CLUMSY_DEVICE"),
        Err(std::env::VarError::NotPresent) => Ok(DeviceSelector::Cpu),
        Err(error) => Err(anyhow::Error::new(error).context("read CLUMSY_DEVICE")),
    }
}
