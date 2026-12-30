//! Low-level CPU and GPU compute primitives: datatypes, layouts, SIMD, and memory.
//!
//! [`DType`] and [`Scalar`] describe values without owning storage or choosing
//! arithmetic. Decimal scalars, arithmetic and special functions are available
//! without a feature gate. Tensor dtype registration and native kernel exports
//! are separate capabilities; decimal Tensor execution is CPU-only.
//! Narrow scalar encodings and conversions work on host and device;
//! their availability does not imply an exported Tensor operation on every target.
//!
//! [`Layout`] and [`Strided`] use element strides. [`layout`] contains the
//! separate byte-offset maps used by matrix loads and shared-memory swizzles.
//! Fixed/borrowed metadata needs neither std nor allocation. The `alloc`
//! feature adds `DynLayout`, whose borrowed form implements the SAME element
//! layout trait consumed by the kernels. CPU scratch belongs to caller-owned
//! stack arrays. On CUDA/HIP, `alloc` supplies a native device-heap allocator
//! for Rust collections; the default build remains allocation-free.
//!
//! AMDGPU exposes portable values, layouts, global-pointer IO, kernel
//! metadata, workitem/workgroup IDs through core::arch::amdgpu, and
//! dispatch-packet-derived block/grid dimensions. X-only linear index/stride
//! helpers and pointwise RawTensor mapping are supported. SubgroupValue/WorkgroupValue
//! support native wave32/64 collectives. LaunchShared supplies native LDS-backed
//! SharedMemory; tiled copies and staged schedules use synchronous copy completion.
//! Static shared_memory! declarations use the AMD LLVM pass (`--plugin require`). A device
//! application supplies its panic handler; `std` does not link a host runtime.
//!
//! The linked LLVM shader builder uses `cfg(clumsy_spirv)` with a WASM32 donor.
//! `spirv::buffer`/`buffer_mut` establish logical storage origins while ordinary
//! `Global` handles and argument structs retain their Rust layout for inlining.
//! The builder removes those aggregates before retargeting and validates live
//! shader capabilities. Pointwise traversal uses native shader coordinates.
//! Static `shared_memory!` declarations become workgroup variables and
//! `workgroup::barrier()` a workgroup barrier. Four-byte atomics act on storage
//! and workgroup words. Logical subgroups exchange through hardware subgroup
//! operations or workgroup memory. Each invocation keeps its own share of state.
//! Compare-exchange and device allocation are not yet supplied. Supported F32
//! transcendental leaves use the shader environment's numerical policy,
//! independently of Clumsy's Full/Approx selection.
//!
//! # Algebraic expression scopes
//!
//! [`algebraic`](macro@algebraic) rewrites arithmetic operators in a function:
//! F32/F64 use Rust's `algebraic_*` methods, permitting reassociation, contraction
//! and reciprocal transforms without changing the working dtype. Results may
//! differ from ordinary arithmetic, including rounding and signed zeros.
//! Primitive integers retain ordinary arithmetic and overflow behavior. [`F16x2`]
//! retains its existing lane-wise binary `+`, `-`, `*` and `/` operators.
//! Built-in F32/F64 Add/Sub/Mul and their compositions use this arithmetic too;
//! see [`ops`]' algebraic contract. RNG conversion/Box-Muller and Native activation
//! formulas also opt in. Other functions opt in with the attribute.
//! **Strict math is opt-in; Clumsy is non-strict by default.** Enable the
//! `strict-math` Cargo feature to restore ordinary evaluation in participating
//! host/device code. On AMDGPU it also preserves the F32 arithmetic boundary
//! before [`F16::from_f32`]; ordinary builds permit combining the producer and
//! conversion, which can change finite rounding and a zero result's sign.
//! This feature is independent of Full/Approx and does not replace an operation's
//! documented accuracy bounds. Rebuild both host code and device images with the
//! intended feature; enabling it on a host does not change a prebuilt image.
//! `clumsy.math.algebraic_on_accurate` additionally permits algebraic Full/Accurate
//! math formulas, accuracy-sensitive bounded helpers, activation VJPs and
//! `Division::div_full`; it defaults to Off and `strict-math` overrides On.
//! Full FMA and libm internals are not rewritten.
//!
//! ```
//! #[clumsy_compute::algebraic]
//! fn dot(a: &[f32], b: &[f32]) -> f32 {
//!     let mut sum = 0.0;
//!     for i in 0..a.len().min(b.len()) {
//!         sum += a[i] * b[i];
//!     }
//!     sum
//! }
//! assert_eq!(dot(&[1.0, 2.0], &[3.0, 4.0]), 11.0);
//! ```
//!
//! Closures within the function are included. Nested items need their own
//! attribute; const expressions and macro arguments remain untouched. This
//! does not rewrite methods such as `.sum()` or `.powi()`, or opt in downstream
//! numeric types. Annotated `const fn` is rejected.
//! Binary operands may be values or shared references. Compound assignments
//! require primitive-value RHS: use `x += *y` when `y` is a reference.

#![no_std]
#![feature(stmt_expr_attributes)]
#![feature(f16)]
#![cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), feature(stdarch_const_x86))]
#![feature(
    adt_const_params,
    array_try_from_fn,
    core_intrinsics,
    const_trait_impl,
    repr_simd,
    core_float_math,
    variant_count,
    ptr_metadata,
    specialization,
    associated_type_defaults,
    loop_hints,
    int_roundings
)]
#![allow(incomplete_features)]
#![allow(internal_features)]
#![cfg_attr(clumsy_cuda, feature(asm_experimental_arch, stdarch_nvptx, gpu_intrinsics))]
#![cfg_attr(clumsy_hip, feature(stdarch_amdgpu, gpu_intrinsics, link_llvm_intrinsics))]
#![cfg_attr(all(clumsy_hip, feature = "strict-math"), feature(asm_experimental_arch))]
// The CPU launch share is a thread-local read by a crate that has no std.
#![cfg_attr(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)), feature(thread_local))]
#![cfg_attr(any(clumsy_cuda, clumsy_hip, clumsy_spirv), feature(link_arg_attribute))]

// The derive macros name this crate absolutely, as every kernel crate does.
extern crate self as clumsy_compute;

/// Emit compile facts and supply device termination once in a kernel artifact
/// crate. A family can pass `capabilities = RECORD` to describe its implemented
/// instructions; entry availability is still read from the linked executable.
/// Compute remains a library and does not own the application's panic handler.
/// The exporting package can call `clumsy_kernels_artifact::emit_package_features`
/// in its build script to record its resolved Cargo features. Otherwise those
/// package features remain explicitly unrecorded.
#[macro_export]
macro_rules! device_runtime {
    () => {
        $crate::device_runtime!(capabilities = $crate::image::Capabilities::NONE);
    };
    (capabilities = $capabilities:expr) => {
        #[cfg(any(target_arch = "nvptx64", target_arch = "amdgpu"))]
        const __CLUMSY_IMAGE_FACTS: $crate::image::ImageManifest<&str> =
            $crate::image::compiled($capabilities, option_env!("CLUMSY_IMAGE_PACKAGE_FEATURES"));
        #[cfg(any(target_arch = "nvptx64", target_arch = "amdgpu"))]
        #[used]
        #[unsafe(no_mangle)]
        #[cfg_attr(target_arch = "amdgpu", unsafe(link_section = ".clumsy.image"))]
        static CLUMSY_IMAGE_MANIFEST: [u8; __CLUMSY_IMAGE_FACTS.encoded_len()] = __CLUMSY_IMAGE_FACTS.encode();
        #[cfg(target_arch = "amdgpu")]
        #[panic_handler]
        fn __clumsy_device_panic(info: &core::panic::PanicInfo<'_>) -> ! {
            $crate::__device_panic(info)
        }
    };
}
#[cfg(clumsy_hip)]
#[doc(hidden)]
pub fn __device_panic(info: &core::panic::PanicInfo<'_>) -> ! {
    #[cfg(feature = "panic-messages")]
    runtime::amdgpu::report(info);
    #[cfg(not(feature = "panic-messages"))]
    let _ = info;
    __device_abort()
}
#[cfg(clumsy_hip)]
#[doc(hidden)]
pub fn __device_abort() -> ! {
    core::intrinsics::abort_immediate()
}

mod device_assert;
pub mod image;
pub mod layout;
pub mod memory;
pub mod work;

#[cfg(all(feature = "alloc", not(any(clumsy_cuda, clumsy_hip))))]
pub mod prepared_axes;

cfg_if::cfg_if! {
    if #[cfg(feature = "alloc")] {
        extern crate alloc;
        mod dynamic;
        pub use dynamic::{DynLayout, LayoutError};
    }
}

// The exported assertion macro must resolve cfg-if through this crate, not
// require every downstream macro caller to declare cfg-if as a dependency.
#[doc(hidden)]
pub use cfg_if::cfg_if as __cfg_if;
#[doc(hidden)]
pub use device_assert::__device_assume_scope;

pub mod big_integer;
pub mod dtype;
pub mod interval;
pub use interval::Interval;
mod conversion;
mod conversion_native;
mod float;
mod fp4;
mod fused;
mod narrow;
pub mod ops;
mod packed;
mod passes;
pub use passes::Passes;
pub mod simd;
mod u24;
pub use fused::FusedMulAdd;
mod division;
pub use division::Division;
#[cfg(feature = "serde")]
pub use dtype::{
    Literal,
    LiteralError,
    LiteralValue,
    LiteralVisitor,
};
#[doc(hidden)]
pub mod __algebraic;
#[cfg(feature = "alloc")]
pub mod accuracy;
pub mod data;
pub mod math;
pub mod nn;
pub mod raw_tensor;
pub mod rng;
pub use raw_tensor::{
    RawTensor,
    RawTensorCollection,
};
pub mod encoding;
pub mod launch;
pub mod matrix;
pub mod mma;
pub mod swar;
pub use encoding::{
    Block,
    DenseBlock,
    FormatDescriptor,
    QuantizedBlock,
    QuantizedFormat,
};
pub mod execution;
mod kernel;
mod kernel_status;
pub use kernel_status::KernelStatus;
pub mod shader_arg;
#[cfg(clumsy_spirv)]
pub mod spirv;
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
pub use kernel::{
    Admission,
    KernelAbi,
    KernelSignature,
    ParamAbi,
};
pub use kernel::{
    Entry,
    Kernel,
    TypedKernel,
    kernel_params,
};
mod runtime;
pub use clumsy_compute_macros::{
    ClumsyDtype,
    KernelArg,
    ShaderArg,
    algebraic,
    clumsy_config,
    clumsy_config_cfg,
    clumsy_config_cfg_attr,
    clumsy_config_literal,
    clumsy_config_select,
    kernel,
};
pub use runtime::kernel_panic;
pub mod row;
pub mod spectral;
pub mod subgroup;
pub mod workgroup;
// Tile algorithms over shared memory; the kernel crates that link them export the entries.
pub mod scan;
pub mod sort;

pub mod element;

pub use conversion::{
    Cast,
    CastImpl,
    ExpansionCastError,
    TryCastImpl,
};
pub use conversion_native::{
    FP8_NATIVE_CONVERSION,
    FP16_NATIVE,
};
pub use dtype::{
    ArithmeticIdentity,
    BigInteger,
    Complex,
    DType,
    ExpansionBase,
    FloatExpansion,
    FloatExpansion32,
    FloatExpansion64,
    ParseDecimalError,
    ParseFloatExpansionError,
    Scalar,
    UBigInteger,
};
pub use dtype::{
    BernoulliCoefficients,
    BigDecimal,
    DecimalCastError,
    DecimalCoefficientScratch,
    DecimalElementary,
    DecimalError,
    DecimalScale,
    DecimalScratch,
    DecimalSpecialFunctions,
    MathContext,
    RegisteredDecimal,
    RoundingMode,
};
pub use element::{
    Axes,
    Contiguous,
    Layout,
    Strided,
};
pub use float::{
    FiniteFloat,
    Float,
    FloatBits,
    FloatConstants,
    IeeeFloat,
    ScalarBits,
};
pub use fp4::F4E2M1FN;
pub use narrow::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
    InvalidScale,
};
pub use packed::{
    BF16x2,
    F4E2M1FNx2,
    F4E2M1FNx4,
    F8E4M3FNx2,
    F8E4M3FNx4,
    F8E5M2x2,
    F8E5M2x4,
    F16x2,
    Packed,
};
pub use simd::{
    ACTIVE_SIMD_BYTES,
    ActiveSimd,
    PacketElement,
    SimdView,
    VectorBits,
    VectorElement,
};
pub use u24::U24;

macro_rules! export_packet {
    ($packet:ident, $raw:ident, $bytes:literal, $words:literal) => {
        pub use simd::$packet;
    };
}
simd::for_packet_widths!(export_packet);

cfg_if::cfg_if! {
    if #[cfg(target_os = "cuda")] {
        #[doc(hidden)]
        pub use device_assert::__device_trap;
        cfg_if::cfg_if! {
            if #[cfg(debug_assertions)] {
                #[doc(hidden)]
                pub use device_assert::__device_assert_fail;
            }
        }
    }
}
