// Adapted from the Gemma, Qwen3.5, Qwen3-VL, Qwen3-TTS and Qwen-Image
// implementations identified in THIRD_PARTY_NOTICES.md. Apache-2.0.
// Copyright 2026 the HuggingFace Team. All rights reserved.
// Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.
// Copyright 2024 The HuggingFace Team. All rights reserved.
// Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
// Copyright 2024 The GLM & ZhipuAI team and HuggingFace Inc. team. All rights reserved.
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
// Copyright 2025 HuggingFace Inc. team. All rights reserved.
// Copyright 2026 Qwen-Image Team, The HuggingFace Team. All rights reserved.
// Changes: shared Rust tensor construction, layout-specific application and replay bindings.
//! Device RoPE tables. Models supply positions and frequencies; the representation
//! determines both coefficient rounding and how a pair of channels is rotated.
use super::{
    Frequencies,
    mrope_axis,
};
use anyhow::{
    Context,
    Result,
};
use clumsy_nn::{
    DType,
    Device,
    Tensor,
};
use clumsy_tensor::operation::shape;

pub(crate) struct Rotary {
    pub(crate) cos: Tensor,
    pub(crate) sin: Tensor,
    layout: Layout,
}

#[derive(Clone, Copy)]
enum Layout {
    SplitHalf { cached_decode: bool },
    // Full-width BF16 coefficients [cos, cos] and [-sin, sin].
    Paired,
    // F32 complex pairs on consecutive channels.
    Adjacent,
    // F32 split halves, [batch, heads, frames, channels].
    HeadMajor,
}

impl Rotary {
    pub(crate) fn split(cos: Tensor, sin: Tensor, cached_decode: bool) -> Self {
        Self {
            cos,
            sin,
            layout: Layout::SplitHalf { cached_decode },
        }
    }

    pub(crate) fn cached_decode(&self) -> bool {
        matches!(self.layout, Layout::SplitHalf { cached_decode: true })
    }

    // As in HF, evaluate trig on the model device and apply attention scaling
    // in F32. Rounding the angles on the host can change a query by one BF16 bit.
    async fn from_angles(angles: Tensor, attention: f32, layout: Layout) -> Result<Self> {
        let (mut cos, mut sin) = (angles.cos().await?, angles.sin().await?);
        if attention != 1. {
            cos = cos.mul_scalar(attention).await?;
            sin = sin.mul_scalar(attention).await?;
        }
        if matches!(layout, Layout::SplitHalf { .. }) {
            cos = cos.to_dtype(DType::BF16).await?;
            sin = sin.to_dtype(DType::BF16).await?;
        }
        Ok(Self { cos, sin, layout })
    }

    async fn angles(inverse: &[f32], positions: impl ExactSizeIterator<Item = f32>, device: &Device) -> Result<Tensor> {
        let count = positions.len();
        let mut angles = Vec::new();
        angles.try_reserve_exact(count.checked_mul(inverse.len()).context("rotary extent overflow")?)?;
        angles.extend(positions.flat_map(|p| inverse.iter().map(move |&f| p * f)));
        Tensor::from_slice_on(&angles, &[count, 1, inverse.len()], device).await
    }

    pub(crate) async fn text(
        inverse: &[f32],
        attention: f32,
        positions: impl ExactSizeIterator<Item = f32>,
        device: &Device,
    ) -> Result<Self> {
        let angles = Self::angles(inverse, positions, device).await?;
        Self::from_angles(angles, attention, Layout::SplitHalf { cached_decode: false }).await
    }

    pub(crate) async fn mrope(
        frequencies: &Frequencies,
        sections: [usize; 3],
        positions: impl ExactSizeIterator<Item = [u32; 3]>,
        device: &Device,
        cached_decode: bool,
    ) -> Result<Self> {
        let dims = [positions.len(), 1, frequencies.inverse.len()];
        // Interleave H/W into the temporal frequency row. Text coordinates
        // coincide on all three axes, including older text bundles.
        let angles = positions
            .flat_map(|p| {
                frequencies
                    .inverse
                    .iter()
                    .enumerate()
                    .map(move |(i, &f)| p[mrope_axis(sections, i)] as f32 * f)
            })
            .collect::<Vec<_>>();
        Self::from_angles(
            Tensor::from_slice_on(&angles, &dims, device).await?,
            frequencies.attention,
            Layout::SplitHalf { cached_decode },
        )
        .await
    }

    pub(crate) async fn head_major(inverse: &[f32], start: usize, frames: usize, device: &Device) -> Result<Self> {
        let angles = Self::angles(inverse, (start..start + frames).map(|p| p as f32), device)
            .await?
            .reshape(&[1, frames, inverse.len()])?;
        Self::from_angles(shape::cat(&[&angles, &angles], 2).await?, 1., Layout::HeadMajor).await
    }

    pub(crate) fn adjacent(angles: Tensor) -> impl Future<Output = Result<Self>> {
        Self::from_angles(angles, 1., Layout::Adjacent)
    }

    pub(crate) fn from_adjacent(cos: Tensor, sin: Tensor) -> Self {
        Self {
            cos,
            sin,
            layout: Layout::Adjacent,
        }
    }

    pub(crate) async fn paired(inverse: &[f32], start: usize, count: usize, device: &Device) -> Result<Self> {
        let Self { cos, sin, .. } = Self::text(inverse, 1., (start..start + count).map(|p| p as f32), device).await?;
        Ok(Self::from_paired(
            shape::cat(&[&cos, &cos], 2).await?,
            shape::cat(&[&sin.neg().await?, &sin], 2).await?,
        ))
    }

    pub(crate) fn from_paired(cos: Tensor, sin: Tensor) -> Self {
        Self {
            cos,
            sin,
            layout: Layout::Paired,
        }
    }

    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) fn tables(&self) -> [&Tensor; 2] {
        [&self.cos, &self.sin]
    }

    pub(crate) async fn apply(&self, input: &Tensor) -> Result<Tensor> {
        match self.layout {
            Layout::SplitHalf { cached_decode } => {
                clumsy_nn::rotary_split_half(input, &self.cos, &self.sin, cached_decode).await
            }
            Layout::Paired => {
                let half = self.cos.layout().dim(2) / 2;
                let swapped = shape::cat(&[&input.narrow(2, half, half)?, &input.narrow(2, 0, half)?], 2).await?;
                input.mul(&self.cos).await?.add(&swapped.mul(&self.sin).await?).await
            }
            Layout::Adjacent => {
                let shape = input.shape();
                let pairs = input
                    .to_dtype(DType::F32)
                    .await?
                    .reshape(&[shape[0], shape[1], shape[2] / 2, 2])?;
                let real = pairs.narrow(3, 0, 1)?.squeeze(3)?;
                let imaginary = pairs.narrow(3, 1, 1)?.squeeze(3)?;
                let re = real.mul(&self.cos).await?.sub(&imaginary.mul(&self.sin).await?).await?;
                let im = real.mul(&self.sin).await?.add(&imaginary.mul(&self.cos).await?).await?;
                shape::stack(&[&re, &im], 3)
                    .await?
                    .reshape(&shape)?
                    .to_dtype(DType::BF16)
                    .await
            }
            Layout::HeadMajor => {
                let half = input.layout().dim(3) / 2;
                let rotated = shape::cat(
                    &[&input.narrow(3, half, half)?.neg().await?, &input.narrow(3, 0, half)?],
                    3,
                )
                .await?;
                input
                    .mul(&self.cos.unsqueeze(1)?)
                    .await?
                    .add(&rotated.mul(&self.sin.unsqueeze(1)?).await?)
                    .await
            }
        }
    }
}
