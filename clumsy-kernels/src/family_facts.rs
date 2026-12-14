//! Eager family validation required by the HIP image contract.
use crate::{
    ImageFact,
    ImageReader,
    image_fact::ImageFacts,
};
use anyhow::Result;

pub(crate) fn hip_preflight(image: &ImageReader<'_>) -> Result<ImageFacts> {
    let mut facts = ImageFacts::default();
    facts.get_or_try_insert::<crate::gemm::DenseMma>(|| crate::gemm::DenseMma::read(image))?;
    // Image validity does not depend on whether the host enables GGML recipes.
    facts.get_or_try_insert::<crate::packed_ggml::NativeI8Mmq>(|| crate::packed_ggml::NativeI8Mmq::read(image))?;
    Ok(facts)
}
