//! Portable collectives over a logical subgroup of lanes.
//!
//! [`SubgroupValue`] operates on lane arrays on CPU and on each work-item's
//! local value on a device. The logical subgroup maps to a CUDA warp or an
//! AMD wave. A shader uses 32 lanes of a hardware subgroup or 32 consecutive
//! invocations exchanging through workgroup memory. In either shader record,
//! every invocation in the workgroup must reach every collective.
//! [`SubgroupValue::sync`] has no shader form.
//!
//! The scalar collective functions below are raw CUDA escape hatches, not the portable
//! interface. Their host calls intentionally fail rather than invent peers;
//! AMD does not expose them. Use SubgroupValue with its target default or an
//! explicit Width<32> or Width<64> instead.
//!
//! A mask names physical lanes, not a compacted list. Every calling lane must
//! belong to it; named non-exited lanes execute the same collective with the
//! same mask and compatible qualifiers. Shuffle source lanes must participate.
//! WIDTH partitions the physical warp into aligned power-of-two subwarps; it
//! neither changes membership nor makes arbitrary sparse reductions correct.
//!
//! Shuffles/votes rendezvous but do not order memory. Use [`SubgroupValue::sync`] for memory
//! communication between the named lanes. No primitive establishes a workgroup-wide
//! rendezvous or proves Rust reference exclusivity. Raw scalar collectives panic
//! on the host; SubgroupValue operations provide array semantics.
//! [`lane_id`] retains the existing host query convention (zero).
//!
//! PTX contracts and operand encodings:
//! <https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-shfl-sync>
//! <https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-vote-sync>
//! <https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-bar-warp-sync>
//!
//! ```no_run
//! use clumsy_compute::subgroup;
//! // Device code, called by a complete warp before any divergent branch.
//! unsafe {
//!     let members = subgroup::ballot(subgroup::FULL_MASK, subgroup::lane_id() < 16);
//!     if subgroup::lane_id() < 16 {
//!         let value = subgroup::shuffle_xor::<16, _>(members, subgroup::lane_id(), 1);
//!         assert_eq!(value, subgroup::lane_id() ^ 1);
//!     }
//! }
//! ```
//!
//! Invalid widths fail during monomorphization, on either target:
//! ```compile_fail
//! use clumsy_compute::subgroup;
//! unsafe { subgroup::shuffle::<0, _>(1, 7u32, 0); }
//! ```
//! ```compile_fail
//! use clumsy_compute::subgroup;
//! unsafe { subgroup::shuffle_down::<3, _>(1, 7u32, 1); }
//! ```
//! Collectives require an explicit unsafe call:
//! ```compile_fail
//! use clumsy_compute::subgroup;
//! subgroup::sync(subgroup::FULL_MASK);
//! ```
mod slot;
mod value;
pub use value::{
    ShuffleMode,
    SubgroupValue,
};
mod width;
pub(crate) use width::check_native;
pub use width::{
    LaneMask,
    SubgroupWidth,
    Width,
};
#[cfg(clumsy_hip)]
mod amdgpu;
#[cfg(clumsy_hip)]
use amdgpu as native;
#[cfg(clumsy_spirv)]
mod spirv;
#[cfg(clumsy_spirv)]
use spirv as native;

/// Physical lane query. CPU returns zero; use SubgroupValue::lanes for the oracle.
/// The shader target returns the lane within the caller's logical subgroup.
#[inline(always)]
pub fn lane_id() -> u32 {
    cfg_if::cfg_if! {
        if #[cfg(clumsy_cuda)] {
            unsafe { clumsy_gpu_intrinsics::nvvm::read_ptx_sreg_laneid() }
        } else if #[cfg(clumsy_hip)] {
            unsafe { clumsy_gpu_intrinsics::amdgpu::mbcnt_hi(u32::MAX,clumsy_gpu_intrinsics::amdgpu::mbcnt_lo(u32::MAX,0)) }
        } else if #[cfg(clumsy_spirv)] {
            native::lane()
        } else { 0 }
    }
}

/// Compiled subgroup width, or zero on CPU. Shaders report the logical
/// width of 32, independent of the device's hardware subgroup size.
#[inline(always)]
pub fn native_width() -> u32 {
    cfg_if::cfg_if! {
        if #[cfg(clumsy_cuda)] { 32 }
        else if #[cfg(clumsy_hip)] { unsafe { clumsy_gpu_intrinsics::amdgpu::wavefrontsize() } }
        else if #[cfg(clumsy_spirv)] { native::width() }
        else { 0 }
    }
}

#[cfg(all(clumsy_hip, clumsy_amdgpu_wave = "32", clumsy_amdgpu_wave = "64"))]
compile_error!("select one AMD native wave width");
/// Default cooperative extent: the AMD builder's wave selection, 32 elsewhere.
/// Without the builder cfg, the AMD Rust extent is 64; wave32 requires matching compiler flags and
/// `--cfg 'clumsy_amdgpu_wave="32"'`. Explicit widths are unchanged.
pub const DEFAULT_LANES: usize = if cfg!(all(clumsy_hip, not(clumsy_amdgpu_wave = "32"))) {
    64
} else {
    32
};

/// Fixed width of the raw CUDA escape hatches, independent of DEFAULT_LANES.
pub const WIDTH: u32 = 32;
pub const FULL_MASK: u32 = u32::MAX;
mod sealed {
    pub trait Sealed {}
}

/// Audited, padding-free values transferred bitwise, never numerically converted.
/// Values up to 32 bits use one shuffle; 64-bit values use two with identical
/// lane selection. The implementation is sealed: arbitrary Copy structs, Rust
/// references and pointers do not gain cross-thread access rights from this API.
///
/// ```compile_fail
/// use clumsy_compute::subgroup;
/// let value = 1u32;
/// unsafe { subgroup::shuffle::<32, _>(subgroup::FULL_MASK, &value, 0); }
/// ```
#[allow(private_bounds)]
pub trait ShuffleValue: sealed::Sealed + Copy {
    #[doc(hidden)]
    fn shuffle_bits(self) -> u64;
    #[doc(hidden)]
    fn from_shuffle_bits(bits: u64) -> Self;
}
macro_rules! integers {
    ($($t:ty),+) => {$(
        impl sealed::Sealed for $t {}
        impl ShuffleValue for $t {
            #[inline(always)] fn shuffle_bits(self) -> u64 { self as u64 }
            #[inline(always)] fn from_shuffle_bits(bits: u64) -> Self { bits as Self }
        }
    )+};
}
integers!(u8, i8, u16, i16, u32, i32, u64, i64);
macro_rules! bit_values {
    ($($t:ty),+) => {$(
        impl sealed::Sealed for $t {}
        impl ShuffleValue for $t {
            #[inline(always)] fn shuffle_bits(self) -> u64 { self.to_bits() as u64 }
            #[inline(always)] fn from_shuffle_bits(bits: u64) -> Self { Self::from_bits(bits as _) }
        }
    )+};
}
bit_values!(
    f32,
    f64,
    crate::F16,
    crate::BF16,
    crate::F8E4M3FN,
    crate::F8E5M2,
    crate::F16x2,
    crate::BF16x2,
    crate::F8E4M3FNx2,
    crate::F8E5M2x2,
    crate::F8E4M3FNx4,
    crate::F8E5M2x4,
    crate::F8E8M0FNU,
    crate::F4E2M1FNx2,
    crate::F4E2M1FNx4
);

/// What a collective carries between lanes: a shuffle value or a predicate.
trait Collected: Copy {
    /// The value in two words, low half first.
    #[cfg(clumsy_spirv)]
    fn words(self) -> [u32; 2];
}
impl<T: ShuffleValue> Collected for T {
    #[cfg(clumsy_spirv)]
    #[inline(always)]
    fn words(self) -> [u32; 2] {
        let bits = self.shuffle_bits();
        [bits as u32, (bits >> 32) as u32]
    }
}
impl Collected for bool {
    #[cfg(clumsy_spirv)]
    #[inline(always)]
    fn words(self) -> [u32; 2] {
        [u32::from(self), 0]
    }
}

cfg_if::cfg_if! {
    if #[cfg(not(clumsy_hip))] {
const fn control<const W: u32>(up: bool) -> u32 {
    assert!(W > 0 && W <= WIDTH && W.is_power_of_two(), "warp width must be 1, 2, 4, 8, 16 or 32");
    ((WIDTH - W) << 8) | if up { 0 } else { 31 }
}

// NVVM owns the convergent/inaccessible-memory effects of these collectives.
// Shuffles/votes are not memory fences; their wrappers must not claim purity.
// Signatures/effects are reviewed from the pinned IntrinsicsNVVM.td records.
macro_rules! shuffle {
    ($name:ident, $word:ident, $intrinsic:ident, $up:literal, $doc:literal) => {
        #[doc = $doc]
        ///
        /// # Safety
        /// All named non-exited lanes must execute this same typed operation
        /// with identical mask and WIDTH; the caller must be named. Every source
        /// lane actually read must be active in that operation and named too.
        /// Source/offset must be below 32. These raw collectives do not validate
        /// convergence or infer which lanes participate. On targets below
        /// SM70 the named lanes must also execute in convergence.
        ///
        /// # Panics
        /// On the host: there is no CPU warp emulation. Invalid const WIDTH is a
        /// compile-time error on either target, not a runtime launch decision.
        #[inline(always)]
        pub unsafe fn $name<const W: u32, T: ShuffleValue>(mask: u32, value: T, source: u32) -> T {
            const { let _ = control::<W>($up); }
            cfg_if::cfg_if! {
                if #[cfg(clumsy_cuda)] {
                    {
                let bits = value.shuffle_bits();
                let low = unsafe { $word::<W>(mask, bits as u32, source) } as u64;
                let high = if core::mem::size_of::<T>() > 4 {
                    (unsafe { $word::<W>(mask, (bits >> 32) as u32, source) } as u64) << 32
                } else { 0 };
                T::from_shuffle_bits(low | high)
            }
                }
            }
            cfg_if::cfg_if! {
                if #[cfg(not(clumsy_cuda))] {
                    {
                        #[cfg(clumsy_spirv)]
                        crate::spirv::unsupported_cooperative();
                        let _ = (mask, value, source);
                        panic!("warp collectives require CUDA execution");
                    }
                }
            }
        }
        cfg_if::cfg_if! {
            if #[cfg(clumsy_cuda)] {
                #[inline(always)]
        unsafe fn $word<const W: u32>(mask: u32, value: u32, source: u32) -> u32 {
            unsafe { clumsy_gpu_intrinsics::nvvm::$intrinsic(mask, value, source, control::<W>($up)) }
        }
            }
        }
    };
}
shuffle!(shuffle, index_word, shfl_sync_idx_i32, false,
    "Reads source modulo WIDTH from the caller's aligned subwarp.");
shuffle!(shuffle_up, up_word, shfl_sync_up_i32, true,
    "Reads lane - delta, or the caller's value when that crosses the subwarp's lower boundary.");
shuffle!(shuffle_down, down_word, shfl_sync_down_i32, false,
    "Reads lane + delta, or the caller's value when that crosses the subwarp's upper boundary.");
shuffle!(shuffle_xor, xor_word, shfl_sync_bfly_i32, false,
    "Reads lane XOR lane_mask if it does not exceed the subwarp's upper boundary; otherwise reads self.\nAs in PTX, a lane_mask >= WIDTH may reach an earlier subwarp, not a compacted sparse group.");

/// Collect predicate bits in physical lane positions; unnamed lanes contribute zero.
/// # Safety
/// Every caller is named and all named non-exited lanes execute this ballot with
/// the same mask. Below SM70 they must execute in convergence. No memory ordering
/// is provided. Panics on the host, which does not emulate cooperating threads.
#[inline(always)]
pub unsafe fn ballot(mask: u32, predicate: bool) -> u32 {
    cfg_if::cfg_if! {
        if #[cfg(clumsy_cuda)] {
            {
        unsafe { clumsy_gpu_intrinsics::nvvm::vote_ballot_sync(mask, u32::from(predicate)) }
    }
        }
    }
    cfg_if::cfg_if! {
        if #[cfg(not(clumsy_cuda))] {
            {
                #[cfg(clumsy_spirv)]
                crate::spirv::unsupported_cooperative();
                let _ = (mask, predicate);
                panic!("warp collectives require CUDA execution");
            }
        }
    }
}
/// Warp execution barrier and memory ordering among the named participating lanes.
/// # Safety
/// The caller is named; every named lane must execute the same barrier with the
/// same mask. Below SM70 they must execute in convergence. This is not block-wide
/// synchronization and grants no Rust aliasing permissions. Panics on the host.
#[inline(always)]
pub unsafe fn sync(mask: u32) {
    cfg_if::cfg_if! {
        if #[cfg(clumsy_cuda)] {
            unsafe { clumsy_gpu_intrinsics::nvvm::bar_warp_sync(mask); }
        }
    }
    cfg_if::cfg_if! {
        if #[cfg(not(clumsy_cuda))] {
            {
                #[cfg(clumsy_spirv)]
                crate::spirv::unsupported_cooperative();
                let _ = mask;
                panic!("warp collectives require CUDA execution");
            }
        }
    }
}

    }
}

cfg_if::cfg_if! {
    if #[cfg(test)] {
        mod tests {
    use super::*;
    #[test]
    fn width_controls_match_ptx_segment_and_clamp_fields() {
        assert_eq!(control::<32>(false), 0x1f); assert_eq!(control::<32>(true), 0);
        assert_eq!(control::<16>(false), 0x101f); assert_eq!(control::<16>(true), 0x1000);
        assert_eq!(control::<1>(false), 0x1f1f); assert_eq!(control::<1>(true), 0x1f00);
    }
}
    }
}
