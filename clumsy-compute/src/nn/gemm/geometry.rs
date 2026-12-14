//! Dtype-owned full-tile GEMM geometry, independent of NN launch ABI.
//! These specifications calculate workgroup tiles, K panels and packed operand sizes
//! from subgroup/fragment topology. They do not silently select MMA precision.
use crate::{
    FloatConstants,
    FusedMulAdd,
    memory::MemoryValue,
    mma::MmaAtom,
};
use core::{
    marker::PhantomData,
    mem::size_of,
};

/// FMA-compatible storage/accumulation type. A concrete worker may require a
/// vector width or native instruction beyond this portable arithmetic contract.
pub trait AluElement: FloatConstants + FusedMulAdd + MemoryValue {}
impl<T: FloatConstants + FusedMulAdd + MemoryValue> AluElement for T {}

/// One SIMT ALU GEMM configuration. Each subgroup owns `SUBGROUP_M × SUBGROUP_N`
/// output elements. `SUBGROUPS_N` counts subgroups along N in the workgroup tile.
/// Dtype determines physical operand byte widths; geometry is independent of
/// whether the backend emits F32, F16 or another type-owned FMA leaf.
#[derive(Clone, Copy)]
pub struct AluGemm<
    T,
    const SUBGROUPS: usize,
    const SUBGROUPS_N: usize,
    const SUBGROUP_M: usize,
    const SUBGROUP_N: usize,
    const BK: usize,
    const STAGES: usize,
>(PhantomData<T>);
impl<
    T: AluElement,
    const W: usize,
    const WN: usize,
    const WM: usize,
    const WC: usize,
    const BK: usize,
    const STAGES: usize,
> AluGemm<T, W, WN, WM, WC, BK, STAGES>
{
    pub const VALID: () = {
        assert!(W > 0 && WN > 0 && W.is_multiple_of(WN) && WM > 0 && WC > 0 && BK > 0 && STAGES > 0);
    };
    pub const M: usize = {
        let () = Self::VALID;
        W / WN * WM
    };
    pub const N: usize = {
        let () = Self::VALID;
        WN * WC
    };
    pub const K: usize = BK;
    pub const SUBGROUPS: usize = W;
    pub const WORKGROUP_SIZE: usize = W * 32;
    pub const STAGES: usize = STAGES;
}

/// An MMA tile specialized by a concrete hardware atom rather than by an
/// implicit dtype cast. The atom fixes M/N/K instruction shape and precision;
/// the generic GEMM geometry derives the workgroup tile and shared operand size.
/// Creating a native F16 MMA path requires a distinct F16 `MmaAtom` and its
/// typed load/store implementation, not a cast from the TF32 instruction.
#[derive(Clone, Copy)]
pub struct MmaGemm<
    I: MmaAtom,
    const SUBGROUPS: usize,
    const SUBGROUPS_N: usize,
    const MR: usize,
    const NR: usize,
    const BK: usize,
    const STAGES: usize,
>(PhantomData<I>);
impl<
    I: MmaAtom,
    const W: usize,
    const WN: usize,
    const MR: usize,
    const NR: usize,
    const BK: usize,
    const STAGES: usize,
> MmaGemm<I, W, WN, MR, NR, BK, STAGES>
{
    pub const VALID: () = {
        assert!(
            W > 0
                && WN > 0
                && W.is_multiple_of(WN)
                && MR > 0
                && NR > 0
                && BK > 0
                && STAGES > 0
                && BK.is_multiple_of(I::K)
        );
    };
    pub const M: usize = {
        let () = Self::VALID;
        W / WN * MR * I::M
    };
    pub const N: usize = {
        let () = Self::VALID;
        WN * NR * I::N
    };
    pub const K: usize = BK;
    pub const SUBGROUPS: usize = W;
    pub const WORKGROUP_SIZE: usize = W * crate::subgroup::DEFAULT_LANES;
    pub const STAGES: usize = STAGES;
    /// Operands retain their storage width through global and shared memory.
    pub const STAGE_BYTES: usize = (Self::M + Self::N) * BK * size_of::<I::Input>();
    pub const SHARED_BYTES: usize = Self::STAGE_BYTES * STAGES;
}
