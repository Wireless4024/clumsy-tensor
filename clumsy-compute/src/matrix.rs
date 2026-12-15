//! Distributed matrix tiles, independent of an instruction's register ABI.
//!
//! An engine owns the execution domain, operand loads, accumulator storage,
//! row collectives and accumulator-to-input conversion. Callers keep the tile
//! in that representation throughout a chain of products and elementwise work.
//! CUDA instruction atoms remain in [`crate::mma`]; they are not the portable
//! tile interface. The first engines use explicit BF16 inputs/F32 accumulation.
use crate::{
    layout::Mapping,
    memory::{
        Memory,
        MemoryValue,
        Writable,
    },
    subgroup::{
        SubgroupValue,
        SubgroupWidth,
        Width,
    },
};
mod cuda;
pub(crate) mod i8;
mod row;
pub use cuda::{
    CudaBf16,
    Fp8E4M3Engine,
    Fp8E5M2Engine,
};
pub use row::{
    AluBf16,
    CdnaBf16,
    Rdna3Bf16,
    Rdna4Bf16,
};
#[cfg(any(clumsy_host, clumsy_hip))]
pub(crate) use row::{
    HalfOperand,
    Rdna4Half,
};

#[inline(always)]
fn for_each_index<const UNROLL: bool>(len: usize, mut f: impl FnMut(usize)) {
    if UNROLL {
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
        for i in 0..len {
            f(i);
        }
    } else {
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(never))]
        for i in 0..len {
            f(i);
        }
    }
}

/// Per-row values distributed like an engine's accumulator rows. Operations are
/// local; only MatrixEngine::reduce_rows communicates between lanes.
pub trait RowTile: Copy {
    fn splat_row(value: f32) -> Self;
    fn map_rows(self, f: impl Fn(f32) -> f32) -> Self;
    fn zip_rows(self, other: Self, f: impl Fn(f32, f32) -> f32) -> Self;
    fn zip_rows_mut(&mut self, other: Self, f: impl Fn(&mut f32, f32));
}
impl<const R: usize, const L: usize> RowTile for SubgroupValue<[f32; R], L>
where
    Width<L>: SubgroupWidth,
{
    #[inline(always)]
    fn splat_row(value: f32) -> Self {
        Self::splat([value; R])
    }
    #[inline(always)]
    fn map_rows(self, f: impl Fn(f32) -> f32) -> Self {
        self.map(
            #[inline(always)]
            |x| x.map(&f),
        )
    }
    #[inline(always)]
    fn zip_rows(self, other: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        self.zip(
            other,
            #[inline(always)]
            |x, y| {
                core::array::from_fn(
                    #[inline(always)]
                    |r| f(x[r], y[r]),
                )
            },
        )
    }
    #[inline(always)]
    fn zip_rows_mut(&mut self, other: Self, f: impl Fn(&mut f32, f32)) {
        self.zip_mut(
            other,
            #[inline(always)]
            |_, x, y| {
                for r in 0..R {
                    f(&mut x[r], y[r]);
                }
            },
        );
    }
}

/// A cooperative M-by-(N*TILES) tile engine with K-deep products.
///
/// Associated tiles are opaque: neither their lane distribution nor register
/// count is a caller contract. All operations execute with the engine's full
/// LANES domain. Local row folds count each matrix element once; reduction
/// broadcasts those partials to every lane owning that row. Narrowing happens
/// after row folds, so replicated input operands cannot double-count a row.
///
/// # Safety
/// Implementations must honor these ownership/coordinate rules and the memory
/// and convergent-execution requirements of the operations below.
pub unsafe trait MatrixEngine {
    const M: usize;
    const N: usize;
    const K: usize;
    const LANES: usize;
    type Input: MemoryValue;
    type A: Copy;
    type B<const TILES: usize>: Copy;
    type Acc<const TILES: usize>;
    type Rows: RowTile;
    fn zero<const TILES: usize>() -> Self::Acc<TILES>;
    /// # Safety
    /// Full, visible shared-memory tiles; mapped 16-byte row segments are
    /// contiguous/aligned. All participating lanes call convergently.
    unsafe fn load_a(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> Self::A;
    /// Load a 16-bit A fragment whose M axis, rather than K, is contiguous.
    /// # Safety
    /// The full shared-memory fragment is visible and all lanes converge. Input
    /// elements are two bytes; each mapped eight-element M segment is
    /// contiguous and 16-byte aligned, as required by native shared matrix loads.
    unsafe fn load_a_transposed(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> Self::A;
    /// Load A with packet-sized memory transfers where supported.
    /// # Safety
    /// The requirements are those of [`Self::load_a`].
    #[inline(always)]
    unsafe fn load_a_packet(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> Self::A {
        unsafe { Self::load_a(source, layout, origin) }
    }
    /// # Safety
    /// As load_a. CONTIGUOUS_K selects column-major B (contiguous K segments),
    /// otherwise B has contiguous eight-element rows. The mapping is in bytes.
    unsafe fn load_b<const TILES: usize, const CONTIGUOUS_K: bool>(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> Self::B<TILES>;
    /// Load column-major B with packet-sized K transfers where supported.
    /// # Safety
    /// The requirements are those of [`Self::load_b`] with contiguous K.
    #[inline(always)]
    unsafe fn load_b_k_packet<const TILES: usize>(
        source: &impl Memory<u8>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    ) -> Self::B<TILES> {
        unsafe { Self::load_b::<TILES, true>(source, layout, origin) }
    }
    /// # Safety
    /// A/B and C belong to this engine and the same convergent full domain.
    unsafe fn accumulate<const TILES: usize>(c: &mut Self::Acc<TILES>, a: Self::A, b: Self::B<TILES>);
    /// Convert the K-column slice starting at `column` to the next product's A.
    /// # Safety
    /// The slice is complete/aligned to K, M is unchanged, and lanes converge.
    unsafe fn narrow<const TILES: usize>(c: &Self::Acc<TILES>, column: usize) -> Self::A;
    /// Narrow the full accumulator tile to this engine's input encoding and
    /// publish it through a byte mapping, packing locally adjacent columns.
    /// Conversion follows the same rule as [`Self::narrow`].
    /// # Safety
    /// Mapped cells are writable and disjoint. The column origin is even;
    /// each even-column pair is contiguous and aligned to twice the input size.
    /// All participating lanes call convergently with the same origin/map.
    unsafe fn store_narrowed<const TILES: usize, const UNROLL: bool>(
        c: &Self::Acc<TILES>,
        destination: &impl Memory<u8, Access: Writable>,
        layout: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 2],
    );
    /// Visit each accumulator element. On native CUDA/HIP targets, UNROLL selects
    /// full versus disabled loop unrolling independently of inline policy.
    /// Other targets leave tile/value traversal unrolling to the compiler.
    fn for_each<const TILES: usize, const UNROLL: bool>(c: &Self::Acc<TILES>, f: impl FnMut([usize; 2], f32));
    /// Mutable for_each with the same loop-unrolling policy and in-place updates.
    fn for_each_mut<const TILES: usize, const UNROLL: bool>(c: &mut Self::Acc<TILES>, f: impl Fn([usize; 2], &mut f32));
    /// Pair elements with the same logical coordinates without leaving registers.
    fn for_each_pair_mut<const TILES: usize, const UNROLL: bool>(
        c: &mut Self::Acc<TILES>,
        other: &Self::Acc<TILES>,
        f: impl Fn([usize; 2], &mut f32, f32),
    );
    /// Return the owning lane and its serial fragment slot for a C coordinate.
    /// Slots traverse each N fragment's native values before the next fragment.
    fn accumulator_slot(coordinate: [usize; 2]) -> [usize; 2];
    /// Construct replicated row values in this engine's accumulator layout.
    fn load_rows(f: impl Fn(usize) -> f32) -> Self::Rows;
    fn fold_rows<const TILES: usize>(rows: &mut Self::Rows, c: &Self::Acc<TILES>, f: impl Fn(f32, f32) -> f32);
    /// Rescale each lane-local row sum and add its first value with one FMA,
    /// then add the remaining values in the same order as `fold_rows`.
    /// The accumulator contains at least one tile.
    fn sum_rows_scaled<const TILES: usize>(rows: &mut Self::Rows, c: &Self::Acc<TILES>, scale: Self::Rows);
    /// # Safety
    /// All engine lanes participate with the same reduction operation.
    unsafe fn reduce_rows(rows: &mut Self::Rows, f: impl Fn(f32, f32) -> f32);
    fn broadcast_rows<const TILES: usize>(c: &mut Self::Acc<TILES>, rows: Self::Rows, f: impl Fn(&mut f32, f32));
    /// Decode a product's row scales before adding it to an existing sum.
    fn add_scaled<const TILES: usize>(c: &mut Self::Acc<TILES>, other: &Self::Acc<TILES>, scale: Self::Rows);
    /// Visit each logical row exactly once, after its partials are reduced.
    fn for_each_row(rows: Self::Rows, f: impl FnMut(usize, f32));
}

cfg_if::cfg_if! {
    if #[cfg(clumsy_cuda)] {pub type Bf16Engine=CudaBf16;}
    else if #[cfg(clumsy_hip)] {
        pub type Bf16Engine=<row::Select<{clumsy_gpu_intrinsics::amdgpu::BF16_MATRIX_KIND}> as row::Selection>::Engine;
    } else {pub type Bf16Engine=AluBf16;}
}

#[cfg(test)]
mod tests;
