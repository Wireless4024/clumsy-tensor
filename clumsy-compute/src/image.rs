//! Compile facts and family capability records emitted by [`crate::device_runtime`].
pub use clumsy_rustflags::image::*;

#[cfg(any(clumsy_cuda, clumsy_hip))]
include!(concat!(env!("OUT_DIR"), "/image_manifest.rs"));

#[cfg(any(clumsy_cuda, clumsy_hip))]
#[doc(hidden)]
pub const fn compiled(
    capabilities: Capabilities,
    package_features: Option<&'static str>,
) -> ImageManifest<&'static str> {
    assert!(
        COMPILED_WAVE as usize == crate::subgroup::DEFAULT_LANES,
        "compiler wave and cooperative extent disagree"
    );
    ImageManifest {
        backend: if cfg!(clumsy_cuda) {
            ImageBackend::Cuda
        } else {
            ImageBackend::Hip
        },
        cpu: COMPILED_CPU,
        ptx: COMPILED_PTX,
        wave: COMPILED_WAVE,
        target_features: COMPILED_TARGET_FEATURES,
        compute_features: COMPILED_COMPUTE_FEATURES,
        package_features,
        capabilities,
    }
}
