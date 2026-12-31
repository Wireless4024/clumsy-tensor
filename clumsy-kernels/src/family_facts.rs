//! Family-specific facts decoded once per loaded image.
#[cfg(feature = "hip")]
use crate::image_fact::ImageFacts;
use crate::{
    ImageFact,
    ImageReader,
    nn::gemm::{
        F32Image,
        Fp8Image,
        HalfImage,
        ScaledFp8,
        ScaledFp8Image,
        clumsy_gemm_bf16_128x256,
        clumsy_gemm_bf16_f32_128x256,
        clumsy_gemm_f16_128x256,
        clumsy_gemm_f16_f32_128x256,
        clumsy_gemm_tf32_32x32,
        packed,
        reduced,
        split::{
            clumsy_gemm_bf16_f32_bt_word_parts,
            clumsy_gemm_bf16_f32_edge_parts,
            clumsy_gemm_bf16_f32_packed_parts,
            clumsy_gemm_bf16_f32_parts,
            clumsy_gemm_bf16_f32_wave_parts,
            clumsy_gemm_sum_bf16,
            clumsy_gemm_sum_f32,
        },
    },
};
use anyhow::Result;

fn exported(image: &ImageReader<'_>, name: &str) -> Result<bool> {
    image.has_export(&std::ffi::CString::new(name)?)
}

impl ImageFact for F32Image {
    type Value = Self;

    fn read(image: &ImageReader<'_>) -> Result<Self> {
        Ok(Self {
            gpu: *image.gpu(),
            tf32: exported(image, clumsy_gemm_tf32_32x32::TYPED.name())?,
            packed_tf32: reduced::has_tf32(|name| exported(image, name))?,
        })
    }
}

impl ImageFact for Fp8Image {
    type Value = Self;

    fn read(image: &ImageReader<'_>) -> Result<Self> {
        Self::from_exports(*image.gpu(), |name| exported(image, name))
    }
}

impl<A: ScaledFp8 + 'static> ImageFact for ScaledFp8Image<A> {
    type Value = Self;

    fn read(image: &ImageReader<'_>) -> Result<Self> {
        Self::from_exports(image.gpu(), |name| exported(image, name))
    }
}

impl ImageFact for HalfImage {
    type Value = Self;

    fn read(image: &ImageReader<'_>) -> Result<Self> {
        let parts = exported(image, clumsy_gemm_bf16_f32_parts::TYPED.name())?;
        Ok(Self {
            gpu: *image.gpu(),
            wide_bf16_f32: exported(image, clumsy_gemm_bf16_f32_128x256::TYPED.name())?,
            wide_f16_f32: exported(image, clumsy_gemm_f16_f32_128x256::TYPED.name())?,
            wide_bf16: exported(image, clumsy_gemm_bf16_128x256::TYPED.name())?,
            wide_f16: exported(image, clumsy_gemm_f16_128x256::TYPED.name())?,
            packed_acc16: reduced::has_f16_acc16(|name| exported(image, name))?,
            packed_bf16: packed::has_bf16(|name| exported(image, name))?,
            packed_bf16_f32: packed::has_bf16_f32(|name| exported(image, name))?,
            packed_f16: packed::has_f16(|name| exported(image, name))?,
            split_bf16: parts && exported(image, clumsy_gemm_sum_bf16::TYPED.name())?,
            split_bf16_f32: parts && exported(image, clumsy_gemm_sum_f32::TYPED.name())?,
            split_packed_bf16_f32: exported(image, clumsy_gemm_bf16_f32_packed_parts::TYPED.name())?,
            split_bt_words: exported(image, clumsy_gemm_bf16_f32_bt_word_parts::TYPED.name())?,
            split_edges: exported(image, clumsy_gemm_bf16_f32_edge_parts::TYPED.name())?,
            split_wave: exported(image, clumsy_gemm_bf16_f32_wave_parts::TYPED.name())?,
        })
    }
}

#[cfg(feature = "hip")]
pub(crate) fn hip_preflight(image: &ImageReader<'_>) -> Result<ImageFacts> {
    let mut facts = ImageFacts::default();
    // Image validity does not depend on whether the host enables GGML recipes.
    facts.get_or_try_insert::<crate::packed_ggml::NativeI8Mmq>(|| crate::packed_ggml::NativeI8Mmq::read(image))?;
    Ok(facts)
}
