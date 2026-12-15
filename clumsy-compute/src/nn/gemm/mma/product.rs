//! The register product owns the shared layout and traversal policy for its tile.
use crate::{
    CastImpl,
    layout::Mapping,
    memory::{
        Memory,
        Writable,
    },
    mma::{
        MmaAtom,
        TiledMma,
    },
    subgroup::SubgroupValue,
};

pub(crate) trait Product<T> {
    type Acc;
    /// With transposed B, consume A from its immutable global panel instead of LDS.
    const DIRECT_A_WHEN_TRANSPOSED: bool = false;
    /// Stage pairs of 16-bit B values along K for this register layout.
    const PACK_B_PAIRS: bool = false;
    /// Use the wide TF32 swizzle for a row-major B panel.
    const SWIZZLE_WIDE_B: bool = false;
    /// Spread eight 256-byte B rows across distinct LDSM bank groups.
    const SWIZZLE_HALF_WIDE_B: bool = false;
    /// Keep lane-local source pitch products outside the panel loop.
    const PREOFFSET_B: bool = false;
    /// Visit complete strips of M tiles together when B is transposed.
    const GROUP_TRANSPOSED_M: bool = false;
    /// Visit complete strips of M tiles together when B is row-major.
    const GROUP_ROW_MAJOR_M: bool = false;
    fn zero(&self) -> Self::Acc;
    /// Consume a complete visible pair of input tiles with convergent lanes.
    unsafe fn step<const BT: bool>(
        &self,
        c: &mut Self::Acc,
        a: &impl Memory<u8>,
        b: &impl Memory<u8>,
        al: impl Mapping<Input = [usize; 2], Output = usize> + Copy,
        bl: impl Mapping<Input = [usize; 2], Output = usize>,
        origin: [usize; 3],
    );
    /// Write the subgroup's disjoint output tile, optionally limiting the logical rows.
    unsafe fn store<const BT: bool, const MASK_M: bool>(
        &self,
        c: &Self::Acc,
        output: &impl Memory<T, Access: Writable>,
        pitch: usize,
        origin: [usize; 2],
        rows: usize,
    );
}

#[derive(Clone, Copy, core::marker::ConstParamTy, PartialEq, Eq)]
pub(crate) enum AtomStaging {
    Standard,
    WideB,
    HalfWideBPreoffset,
    HalfWideBGrouped,
    GroupM,
}

/// Atom arithmetic with its worker's staging policy. Wide and Deep TF32
/// have the same register geometry but different K panels.
pub(crate) struct AtomProduct<I, const MR: usize, const NR: usize, const S: AtomStaging = { AtomStaging::Standard }>(
    pub TiledMma<I, MR, NR>,
);

impl<I: MmaAtom, const MR: usize, const NR: usize, const S: AtomStaging> Product<I::Input> for AtomProduct<I, MR, NR, S>
where
    I::Output: CastImpl<I::Input>,
{
    type Acc = [[SubgroupValue<I::C>; NR]; MR];
    // The host exercises the CUDA shared-bank mapping; AMD uses its ordinary B layout.
    const SWIZZLE_WIDE_B: bool = matches!(S, AtomStaging::WideB)
        && cfg!(any(
            not(any(clumsy_hip, clumsy_cuda)),
            all(clumsy_cuda, target_feature = "sm_80")
        ));
    const SWIZZLE_HALF_WIDE_B: bool = matches!(S, AtomStaging::HalfWideBPreoffset | AtomStaging::HalfWideBGrouped)
        && cfg!(any(
            not(any(clumsy_hip, clumsy_cuda)),
            all(clumsy_cuda, target_feature = "sm_80")
        ));
    const PREOFFSET_B: bool = Self::SWIZZLE_HALF_WIDE_B && matches!(S, AtomStaging::HalfWideBPreoffset);
    // Shared-bank layout, source factoring and tile order are separate worker choices.
    const GROUP_TRANSPOSED_M: bool = matches!(S, AtomStaging::GroupM) || Self::GROUP_ROW_MAJOR_M;
    const GROUP_ROW_MAJOR_M: bool =
        matches!(S, AtomStaging::GroupM) || (Self::SWIZZLE_HALF_WIDE_B && matches!(S, AtomStaging::HalfWideBGrouped));
    #[inline(always)]
    fn zero(&self) -> Self::Acc {
        self.0.zero()
    }
    #[inline(always)]
    unsafe fn step<const BT: bool>(
        &self,
        c: &mut Self::Acc,
        a: &impl Memory<u8>,
        b: &impl Memory<u8>,
        al: impl Mapping<Input = [usize; 2], Output = usize> + Copy,
        bl: impl Mapping<Input = [usize; 2], Output = usize>,
        [row, col, k]: [usize; 3],
    ) {
        unsafe {
            self.0.accumulate(
                c,
                self.0.load_a_mapped(a, al, [row, k]),
                self.0.load_b_mapped::<BT>(b, bl, [k, col]),
            )
        }
    }
    #[inline(always)]
    unsafe fn store<const BT: bool, const MASK_M: bool>(
        &self,
        c: &Self::Acc,
        output: &impl Memory<I::Input, Access: Writable>,
        pitch: usize,
        origin: [usize; 2],
        rows: usize,
    ) {
        unsafe { self.0.store_rows::<MASK_M, _>(c, output, pitch, origin, rows) }
    }
}

#[cfg(any(clumsy_host, clumsy_hip))]
mod half {
    use super::*;
    use crate::{
        Cast,
        matrix::{
            HalfOperand,
            MatrixEngine,
            Rdna4Half as E,
        },
    };

    /// Each subgroup owns MR×NT whole 16×16 tiles rather than duplicating the
    /// upper eight columns of each WMMA. The engine owns the register mapping.
    pub(crate) struct HalfProduct<const MR: usize, const NT: usize, const INTERLEAVE: bool>;
    impl<T: HalfOperand, const MR: usize, const NT: usize, const INTERLEAVE: bool> Product<T>
        for HalfProduct<MR, NT, INTERLEAVE>
    where
        f32: CastImpl<T>,
    {
        type Acc = [<E<T> as MatrixEngine>::Acc<NT>; MR];
        const DIRECT_A_WHEN_TRANSPOSED: bool = INTERLEAVE;
        // Four row fragments reuse each packed B operand enough to pay for its transpose.
        const PACK_B_PAIRS: bool = MR >= 4;
        #[inline(always)]
        fn zero(&self) -> Self::Acc {
            core::array::from_fn(|_| E::<T>::zero())
        }
        #[inline(always)]
        unsafe fn step<const BT: bool>(
            &self,
            c: &mut Self::Acc,
            a: &impl Memory<u8>,
            b: &impl Memory<u8>,
            al: impl Mapping<Input = [usize; 2], Output = usize> + Copy,
            bl: impl Mapping<Input = [usize; 2], Output = usize>,
            [row, col, k]: [usize; 3],
        ) {
            let bf = if INTERLEAVE && !BT {
                const { assert!(!INTERLEAVE || (NT == 4 && MR < 4)) };
                // The row-major B copy swizzles only bits 4 and above: an
                // aligned group of four halfwords remains a single LDS packet.
                let tiles = unsafe { E::<T>::load_b_interleaved4(b, bl, [k, col]) };
                core::array::from_fn(|n| tiles[n])
            } else if INTERLEAVE && BT {
                // In the transposed wide panel each physical column begins a
                // 64-byte K row, and the B swizzle preserves its 16-byte packets.
                core::array::from_fn(|n| unsafe { E::<T>::load_k_packet::<true>(b, &bl, [col + n * E::<T>::N, k]) })
            } else {
                unsafe { E::<T>::load_b::<NT, BT>(b, bl, [k, col]) }
            };
            for (m, acc) in c.iter_mut().enumerate() {
                let origin = [row + m * E::<T>::M, k];
                let af = if INTERLEAVE {
                    // Full K panels and their backing rows begin on 16-byte boundaries.
                    unsafe { E::<T>::load_k_packet::<false>(a, al, origin) }
                } else {
                    unsafe { E::<T>::load_a(a, al, origin) }
                };
                unsafe { E::<T>::accumulate(acc, af, bf) };
            }
        }
        #[inline(always)]
        unsafe fn store<const BT: bool, const MASK_M: bool>(
            &self,
            c: &Self::Acc,
            output: &impl Memory<T, Access: Writable>,
            pitch: usize,
            [row, col]: [usize; 2],
            rows: usize,
        ) {
            for (m, acc) in c.iter().enumerate() {
                E::<T>::for_each::<NT, true>(
                    acc,
                    #[inline(always)]
                    |[r, x], value| unsafe {
                        let x = if INTERLEAVE && !BT { (x % 16) * 4 + x / 16 } else { x };
                        let r = row + m * E::<T>::M + r;
                        if !MASK_M || r < rows {
                            output.set(r * pitch + col + x, value.conv::<T>());
                        }
                    },
                );
            }
        }
    }
}
#[cfg(any(clumsy_host, clumsy_hip))]
pub(crate) use half::HalfProduct;

#[cfg(any(clumsy_host, clumsy_hip))]
mod fp8;
#[cfg(any(clumsy_host, clumsy_hip))]
pub(crate) use fp8::Fp8Product;
