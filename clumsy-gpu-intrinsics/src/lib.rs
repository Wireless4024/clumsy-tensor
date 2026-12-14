//! Generated GPU intrinsics, grouped by backend.
//!
//! The NVPTX-only `nvvm` module provides division, conversions, half FMA, warp collectives
//! and copy completion. Signature/effect contracts come from the pinned TableGen.
//! AMDGPU has a separately generated, target-gated `amdgpu` module for a
//! reviewed subset of LLVM 23's IntrinsicsAMDGPU records.
//!
//! This crate has no allocator, CUDA driver, or host intrinsic implementation.
//! Its device APIs exist only on NVPTX or AMDGPU; a CPU-only consumer
//! must use its own portable conversion implementation, not a fake intrinsic.
//!
//! build.rs invokes tblgen directly on the build host and derives signatures
//! from the vendored LLVM TableGen records. Public values are primitive bits;
//! required vector ABI types and bitcasts are generated privately, with no
//! core::simd or public numerical types. LLVM development files are build-host
//! requirements only. LLVM intrinsic
//! linking uses `extern "llvm-intrinsic"`, an unstable compiler interface, not an external-library ABI:
//! <https://doc.rust-lang.org/unstable-book/language-features/link-llvm-intrinsics.html>.
//!
//! Target gates encode this project's reviewed minimums, not information inferred
//! from the TableGen signatures. Collectives retain convergence and memory effects;
//! immediate parameters are const generics, not arbitrary runtime operands.

#![no_std]
#![cfg_attr(
    any(target_arch = "nvptx64", target_arch = "amdgpu"),
    feature(link_llvm_intrinsics, repr_simd, simd_ffi, f16)
)]
#![cfg_attr(any(target_arch = "nvptx64", target_arch = "amdgpu"), allow(internal_features))]

cfg_if::cfg_if! {
    if #[cfg(target_arch = "nvptx64")] {
        /// LLVM NVVM bindings with primitive inputs and integer, floating or unit results.
        pub mod nvvm {
            include!(concat!(env!("OUT_DIR"), "/generated-nvvm.rs"));
        }
    } else if #[cfg(target_arch = "amdgpu")] {
        /// Pointer-free LLVM AMDGPU intrinsic wrappers generated from the
        /// pinned IntrinsicsAMDGPU-23.td records. No CPU fallback.
        pub mod amdgpu {
            include!(concat!(env!("OUT_DIR"), "/amdgpu-capabilities.rs"));
            include!(concat!(env!("OUT_DIR"), "/generated-amdgpu.rs"));
            // A generic LLVM record (Intrinsics.td, outside the vendored AMDGPU
            // records), so it is bound here rather than generated.
            unsafe extern "llvm-intrinsic" {
                #[link_name = "llvm.readsteadycounter"]
                fn readsteadycounter() -> u64;
            }
            /// The 64-bit counter at the device's one constant rate, the one
            /// `hipDeviceAttributeWallClockRate` reports: `s_memrealtime` where
            /// that instruction exists, otherwise the real-time message return
            /// (as on gfx1201), selected by the backend for the target CPU.
            /// Reading it has no precondition.
            #[inline(always)]
            pub fn read_steady_counter() -> u64 {
                unsafe { readsteadycounter() }
            }
        }
    }
}
