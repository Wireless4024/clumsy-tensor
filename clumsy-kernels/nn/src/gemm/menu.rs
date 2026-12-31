//! Native alternatives for a fixed arithmetic mode. Reuse the entry plans'
//! layout predicates without their ranking thresholds. The loader must still
//! resolve and plan each choice on the actual device before enqueue.
//! List the compact masked tile first so a shortlist has a direct fallback
//! even when a preferred larger tile exceeds the device's launch limits.
use super::*;
use clumsy_compute::{
    TypedKernel,
    nn::Gemm,
};

fn half<T: MemoryValue, D, A>(
    a: &GemmArgs<T, T, D>,
    image: &HalfImage,
    wide: bool,
    entry: fn(HalfTile) -> TypedKernel<A>,
    packets: impl Iterator<Item = TypedKernel<A>>,
) -> impl Iterator<Item = TypedKernel<A>> {
    let panel = |m, n| Panels::native(m, n, Some(&image.gpu));
    // After the compact fallback, spend the shortlist on a different
    // copy strategy before trying a second masked general tile.
    let compact = panel_offsets_fit(a, panel(SMALL, SMALL)).then(|| entry(HalfTile::Small));
    let general = [
        (HalfTile::Tall, full_panels(a, panel(TALL, LARGE))),
        (HalfTile::Large, panel_offsets_fit(a, panel(LARGE, LARGE))),
        (HalfTile::Wide, wide && full_panels(a, panel(TALL, WIDE))),
        (HalfTile::Vector, vector::candidate(a).is_some()),
    ]
    .into_iter()
    .filter(|&(_, eligible)| eligible)
    .map(move |(tile, _)| entry(tile));
    compact.into_iter().chain(packets).chain(general)
}

pub fn bf16(args: &Bf16Args, image: &HalfImage) -> impl Iterator<Item = TypedKernel<Bf16Args>> {
    let a = &args.gemm;
    half(a, image, image.wide_bf16, HalfTile::bf16, packed::bf16_tiles(a, image))
}

pub fn bf16_f32(
    a: &GemmArgs<BF16, BF16, f32>,
    image: &HalfImage,
) -> impl Iterator<Item = TypedKernel<GemmArgs<BF16, BF16, f32>>> {
    half(
        a,
        image,
        image.wide_bf16_f32,
        HalfTile::bf16_f32,
        packed::bf16_f32_tiles(a, image),
    )
}

pub fn f16_f32(
    a: &GemmArgs<F16, F16, f32>,
    image: &HalfImage,
) -> impl Iterator<Item = TypedKernel<GemmArgs<F16, F16, f32>>> {
    half(a, image, image.wide_f16_f32, HalfTile::f16_f32, core::iter::empty())
}

pub fn f16(a: &GemmArgs<F16>, op: Gemm, image: &HalfImage) -> impl Iterator<Item = TypedKernel<GemmArgs<F16>>> {
    let reduced = op.reduced_accumulator_precision;
    let acc16 = reduced.then(|| reduced::f16_acc16_tiles(a, image.packed_acc16));
    let acc32 = (!reduced).then(|| half(a, image, image.wide_f16, HalfTile::f16, packed::f16_tiles(a, image)));
    acc16.into_iter().flatten().chain(acc32.into_iter().flatten())
}

/// Only for callers that permit input rounding. Full F32 is not a TF32 recipe.
pub fn tf32(a: &GemmArgs<f32>, image: &F32Image) -> impl Iterator<Item = TypedKernel<GemmArgs<f32>>> {
    image
        .tf32
        .then(|| reduced::tf32_tiles(a, image.packed_tf32))
        .into_iter()
        .flatten()
}
