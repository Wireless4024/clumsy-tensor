//! Scalar-first operations with destination-writing and packet overrides.
//!
//! Vector methods preserve the number of stored input values, not the input byte
//! width. GPU code has vector128 only. CPU zero-scratch operations retain the
//! effective narrower-packet cascade. Scratch-backed defaults pass one workspace
//! through the narrower scratch-aware methods. An override must
//! preserve scalar value semantics, but need not call scalar or preserve its
//! invocation count. Operations must not depend on invocation order or side effects.
//! Value operations do not own operand storage, layout preparation or launch geometry.
//! Scratch-aware methods borrow backend Memory; scalar/packet conveniences use
//! local backing. A packet reuses one workspace across its scalar evaluations.
//! COMPLEX operations retain packet IO but evaluate default packet lanes in a
//! non-unrolled scalar loop. Ordinary operations permit lane unrolling.
//! Binary operations use RawTensor's shared Memory/Layout traversal.
//! <https://doc.rust-lang.org/reference/items/traits.html>
//!
//! CUDA packet overrides require the hardware path used by the packed type:
//! F16 Add/Sub/Mul use SM70+ pair arithmetic; FP8 uses SM89+ pair conversions.
//! BF16 and F16 division keep scalar-backed packets. Output/OP stay inherited.
//! Div's scalar/packet path selects a Division leaf by its policy. Explicit
//! division leaves belong to Division; activations own their configuration.
//! CPU retains its scalar-first packet defaults and wider SIMD cascade: the GPU
//! pair policy is not automatically a faster CPU implementation.
//! Custom operations and closures retain scalar packet defaults unless overridden.
//! <https://doc.rust-lang.org/unstable-book/language-features/specialization.html>
//!
//! # Algebraic arithmetic
//!
//! F32/F64 Add/Sub/Mul use [`crate::algebraic`], including scalar, scratch and
//! packet entry points. Bound arithmetic and Sqr/Cube/Powi reuse these leaves.
//! Reassociation, contraction and signed-zero changes are permitted; `strict-math`
//! restores ordinary evaluation. Native activation formulas also opt in.
//! Full/Accurate math formulas, activation VJPs and full division are protected
//! by default; `clumsy.math.algebraic_on_accurate = "On"` relaxes them unless
//! `strict-math` is enabled. Integer/custom operators, narrow working formats,
//! explicit FMA and libm internals are unchanged.
//! Strict math is opt-in. AMDGPU F32-to-F16 producer/conversion combination is
//! a separate permission; see [`crate::F16::from_f32`].
//!
//! # Expansion scalar prototype
//!
//! [`FloatExpansion`](crate::FloatExpansion) adapters use its finite-input,
//! exponent-range and numerical-domain contract, not primitive-scalar ULP or
//! IEEE-special-value guarantees. Full/Approx Sqrt and Recip and Native/Accurate
//! Tanh share one expansion evaluator. No Tensor/GPU registration or graph
//! derivative support is implied. Other input types retain their documented rules.
//!
//! Working precision and narrow conversions remain operation-specific. F16/BF16
//! arithmetic performed in F32 inherits its native limits. This does not relax
//! integer arithmetic, [Identity]'s stored-bit contract, or integer bit handling
//! in narrow Neg/Abs/Sign. Storage, indexing and dispatch must remain exact.
//! This contract does not add operations to a backend's exported catalogue.
//!
//! ```
//! use clumsy_compute::{F16, Simd128, ops::{Add, BinaryOp}};
//! let a = Simd128::splat(F16::from_f32(2.0));
//! let b = Simd128::splat(F16::from_f32(3.0));
//! assert!(Add.vector128(a, b).iter().all(|v| v.to_f32() == 5.0));
//! ```
//!
//! `Add` also accepts a complex scalar on the right of an `f32`. Select the
//! homogeneous `BinaryOp<f32>` explicitly for real packets.
//!
//! ```
//! use clumsy_compute::{Simd128, ops::{Add, BinaryOp, Fma, TernaryOp}};
//! let a = Simd128::splat(2.0f32);
//! let b = Simd128::splat(3.0f32);
//! assert_eq!(BinaryOp::<f32>::vector128(&Add, a, b), [5.0; 4]);
//! assert_eq!(Fma::default().vector128(a, b, a), [8.0; 4]);
//! ```
//! ```
//! use clumsy_compute::{Simd128, ops::{Mul, BinaryOp}, swar::I2x16};
//! let x = Simd128::splat(I2x16::splat(-2));
//! let widened = Mul.vector128(x, x); // Four I4x16 outputs, not two.
//! assert_eq!(widened.len(), 4);
//! assert!(widened.iter().all(|x| x.lanes() == [4; 16]));
//! ```
//! ```compile_fail
//! use clumsy_compute::ops::{Not, UnaryOp};
//! let _ = Not.scalar(1.0f32); // No implicit float bitwise interpretation.
//! ```
use crate::{
    FusedMulAdd,
    Simd128,
    VectorElement,
    memory::{
        Memory,
        MemoryValue,
        ReadWrite,
        Writable,
    },
};
use core::mem::MaybeUninit;
// Memory can require 16-byte alignment even for naturally narrower scalar structs.
// A larger natural alignment is retained by this wrapper.
#[repr(C, align(16))]
struct LocalValue<T>(T);
mod configuration;
pub use configuration::{
    BindRhs,
    Operation,
};
#[cfg(feature = "serde")]
pub use configuration::{
    EmptyConfig,
    OperationConfig,
    OperationConfigVisitor,
    PowiConfig,
    ScalarConfig,
    ScalarConfigFamily,
};
mod division;
#[cfg(feature = "serde")]
pub use division::DivConfig;
pub use division::Rounding;
mod compare;
pub use compare::{
    Equal,
    Greater,
    GreaterEqual,
    Less,
    LessEqual,
    Maximum,
    Minimum,
    NotEqual,
};
mod elementwise;
#[cfg(feature = "serde")]
pub use elementwise::AffineConfig;
pub use elementwise::{
    Affine,
    Elu,
    Erf,
    NormCdf,
};
mod clamp;
#[cfg(feature = "serde")]
pub use clamp::ClampConfig;
pub use clamp::{
    Clamp,
    ClampError,
};
mod power;
pub use power::{
    Cube,
    Powf,
    Powi,
    Sqr,
};
mod decimal;
mod elementary;
mod special;
pub use decimal::TanhSlope;
pub use elementary::{
    Acos,
    Acosh,
    Asin,
    Asinh,
    Atan,
    Atan2,
    Atanh,
    Cbrt,
    Cosh,
    Exp2,
    Expm1,
    Hypot,
    Ldexp,
    Log1p,
    Log2,
    Log10,
    Nroot,
    Pown,
    Sinh,
    Tan,
    Trunc,
};
pub use special::{
    Gamma,
    LogGammaCoefficient,
    Polygamma,
    ZetaCoefficient,
};
mod sqrt;
pub use sqrt::Sqrt;
mod rsqrt;
pub use rsqrt::Rsqrt;
mod complex;
pub use complex::{
    AbsSquared,
    Conj,
};
mod unary;
pub use unary::{
    Abs,
    Ceil,
    Cos,
    Exp,
    Floor,
    Identity,
    Log,
    Neg,
    Relu,
    Sign,
    Sin,
};
mod rounding;
#[cfg(feature = "serde")]
pub use rounding::RoundConfig;
pub use rounding::{
    Round,
    RoundMode,
};
mod reciprocal;
pub use reciprocal::Recip;
mod activation;
pub use activation::{
    Gelu,
    GeluVariant,
    Sigmoid,
    SigmoidVariant,
    Silu,
    SiluVariant,
    Tanh,
    TanhVariant,
};
mod bound;
pub use bound::{
    UAdd,
    UDiv,
    UMul,
    UPowf,
    UPowi,
    USub,
};
pub mod backward;
pub use backward::{
    BinaryBackward,
    TernaryBackward,
    UnaryBackward,
};
cfg_if::cfg_if! {
    if #[cfg(clumsy_wide_packets)] {
        use crate::{Simd256, Simd512};
    }
}
#[cfg(any(clumsy_hip, clumsy_cuda_cap = "half_arithmetic"))]
mod packed;

// A packet queue starts with input tuples and replaces one consumed tuple with
// its output per iteration. Reusing the lanes avoids separate live input/output
// queues, including when their types or sizes differ.
#[derive(Clone, Copy)]
union PacketLane<I: Copy, O: Copy> {
    input: I,
    output: O,
}

// Custom operations share ordinary packet defaults. Built-in binary impls below
// expose vector128 for concrete-type specialization. Div also specializes F32's
// scalar adapter; generic output types and built-in identities remain fixed.
macro_rules! value_operation {
    (@unswitch) => {
        /// Invoke a traversal once, optionally exposing fixed configuration in
        /// separate branches before its loop. The callback receives the same
        /// operation type and configuration; scalar and packet semantics stay
        /// unchanged. The default simply calls it with self.
        ///
        /// Overrides must call the callback exactly once and return its result,
        /// without evaluating inputs, allocating, or changing configuration.
        /// This is source-level specialization, not a compiler assumption or a
        /// guarantee that LLVM preserves the resulting branch structure.
        /// This does not require Copy, allocate a dispatcher, or select a kernel.
        /// A heavy traversal callback needs its OWN inline annotation; inlining
        /// this method alone does not force inlining of the callback body.
        ///
        /// ```
        /// #![feature(stmt_expr_attributes)]
        /// use clumsy_compute::ops::{Gelu, GeluVariant, UnaryOp};
        /// let op = Gelu::new(GeluVariant::Tanh);
        /// let input = [-1.0f32, 0.0, 1.0];
        /// let output = <Gelu as UnaryOp<f32>>::unswitch(&op,
        ///     #[inline(always)] |selected| input.map(|x| selected.scalar(x)));
        /// assert_eq!(output[1], 0.0);
        /// ```
        /// <https://doc.rust-lang.org/core/ops/trait.FnOnce.html>
        /// <https://doc.rust-lang.org/reference/attributes/codegen.html#the-inline-attribute>
        #[inline(always)]
        fn unswitch<Out>(&self, run: impl FnOnce(&Self) -> Out) -> Out
        where Self: Sized { run(self) }
    };
    (@scalar value) => {
        /// Validate uniform configuration before a runtime allocates or launches.
        /// Scalar-only callers retain the operation's documented failure policy.
        fn validate_config(&self)->Result<(),&'static str> {Ok(())}
        fn scalar(&self,value:T)->Self::Output;
        value_operation!(@scratch value:T);
    };
    (@scalar $rhs:ident; lhs, rhs) => {
        fn scalar(&self, lhs: T, rhs: $rhs) -> Self::Output;
        value_operation!(@scratch lhs:T, rhs:$rhs);
    };
    (@scalar $($arg:ident),+) => {
        fn scalar(&self, $($arg: T),+) -> Self::Output;
        value_operation!(@scratch $($arg:T),+);
    };
    (@scratch $($arg:ident:$ty:ty),+) => {
        /// Evaluate with caller-provided temporary storage. The default retains
        /// the existing scalar implementation and its own local temporaries.
        ///
        /// # Safety
        /// Scratch covers size_of::<Self::Scratch>() writable bytes at its
        /// alignment, remains live and exclusive to this evaluation, and does
        /// not alias operand backing. It may be uninitialized or reused: an
        /// override must initialize each location before reading it. Scratch
        /// is temporary storage, not arithmetic state. The Memory handle is consumed;
        /// clone the handle when reusing the backing. No barriers are inserted.
        #[inline(always)]
        unsafe fn scalar_with_scratch<M:Memory<Self::Scratch,Access=ReadWrite>>(
            &self, $($arg:$ty,)+ _scratch:M) -> Self::Output {
            self.scalar($($arg),+)
        }
        value_operation!(@into ; $($arg:$ty),+);
        /// Explicit value adapter for an implementation that overrides scalar_into.
        /// Inputs, result and scratch have local backing. Existing scalar-owned
        /// implementations need no changes. Do not use this adapter from scalar
        /// unless scalar_into is overridden, or the default path would recurse.
        #[inline(always)]
        fn scalar_from_into(&self,$($arg:$ty),+)->Self::Output
        where $($ty:MemoryValue,)+ Self::Output:MemoryValue {
            let mut scratch=MaybeUninit::<Self::Scratch>::uninit();
            unsafe {self.scalar_from_into_with_scratch($($arg,)+scratch.as_mut_ptr())}
        }
        /// Value adapter with caller-owned workspace and local inputs/result.
        /// A memory-owned implementation can use this from scalar_with_scratch.
        /// # Safety
        /// scalar_with_scratch's workspace contract applies. The implementation
        /// must override scalar_into before forwarding either scalar method here.
        #[inline(always)]
        unsafe fn scalar_from_into_with_scratch<M:Memory<Self::Scratch,Access=ReadWrite>>(
            &self,$($arg:$ty,)+scratch:M)->Self::Output
        where $($ty:MemoryValue,)+ Self::Output:MemoryValue {
            $(let $arg=LocalValue($arg);)+
            let mut output=LocalValue(MaybeUninit::<Self::Output>::uninit());
            unsafe {
                self.scalar_into($(core::ptr::from_ref(&$arg.0),)+output.0.as_mut_ptr(),scratch);
                output.0.assume_init()
            }
        }
    };
    (@into $($default:ident)? ; $($arg:ident:$ty:ty),+) => {
        /// Evaluate one logical scalar directly into its destination. The default
        /// loads values and stores the result. Zero-workspace operations call
        /// scalar, preserving scalar-only specializations of built-in markers;
        /// nonempty workspace uses scalar_with_scratch. Overrides
        /// can access individual fields/limbs without materializing whole values.
        /// # Safety
        /// Inputs cover initialized readable values, may overlap one another, and
        /// are only read. Output covers writable Self::Output storage; old contents
        /// need not be initialized. Output, inputs and scratch are mutually disjoint
        /// except for input/input overlap. All IO satisfies Memory's lifetime,
        /// address-space and transfer-alignment rules. Scratch has its complete
        /// Self::Scratch layout and scalar_with_scratch's initialization/exclusivity
        /// contract. Successful return initializes the entire output value. No
        /// allocation, work distribution or peer synchronization is implied.
        #[inline(always)]
        $($default)? unsafe fn scalar_into<A:Writable>(&self,$($arg:impl Memory<$ty>,)+
            output:impl Memory<Self::Output,Access=A>,
            scratch:impl Memory<Self::Scratch,Access=ReadWrite>)
        where $($ty:MemoryValue,)+ Self::Output:MemoryValue {
            unsafe {
                let value=if size_of::<Self::Scratch>()==0 {self.scalar($($arg.load::<$ty>()),+)}
                    else {self.scalar_with_scratch($($arg.load::<$ty>(),)+scratch)};
                output.store(value);
            }
        }
    };
    ($(#[$meta:meta])* $name:ident $(, $kind:ident, $rhs:ident)?; $($arg:ident),+) => {
        $(#[$meta])*
        pub trait $name<T: Copy $(, $rhs: Copy = T)?> {
            type Output: Copy;
            /// Keep packet IO, but evaluate default packet lanes in a non-unrolled
            /// scalar loop. Set this hint for substantially wider/larger live
            /// working state: e.g. F32 computed in F64 then rounded back,
            /// compensated/multiword arithmetic, or substantial scratch.
            /// A transcendental name or a conversion alone is not sufficient.
            /// This is not an automatic register count or allocation guarantee.
            /// Adapters retaining the arithmetic must propagate the flag;
            /// explicit packet overrides remain responsible for their evaluation.
            const COMPLEX: bool = false;
            /// Complete fixed workspace layout, not a memory handle or transfer
            /// width. No Copy/Default bound is needed. () requests no external
            /// workspace; it does not describe the scalar leaf's stack usage.
            type Scratch = ();
            value_operation!(@unswitch);
            $(
            /// Optional built-in semantics for graph runtimes. Opaque/custom
            /// operations default to None. Some(kind) promises the same forward
            /// and derivative semantics as that built-in for this input/output
            /// tuple; it must not hide configuration that changes those rules.
            /// Identity alone does not imply differentiability or a CUDA export.
            /// <https://doc.rust-lang.org/reference/items/associated-items.html#associated-constants>
            const OP: Option<$kind> = None;
            )?
            value_operation!(@scalar $($rhs;)? $($arg),+);
            /// Process one 128-bit INPUT packet; return one output per stored T.
            /// Packet methods use the homogeneous implementation. Mixed scalar
            /// operands remain bound by their existing unary adapters.
            #[inline(always)]
            fn vector128(&self, $($arg: Simd128<T>),+) -> <T as VectorElement<16>>::Mapped<<Self as $name<T>>::Output>
            where T: VectorElement<16>, Self: $name<T> {
                let mut backing=MaybeUninit::<<Self as $name<T>>::Scratch>::uninit();
                unsafe { <Self as $name<T>>::vector128_with_scratch(self,$($arg,)+backing.as_mut_ptr()) }
            }
            /// Scalar fallback using one workspace for every input value.
            /// COMPLEX keeps the math loop rolled; only fixed lane moves unroll.
            /// # Safety
            /// scalar_with_scratch's contract for the homogeneous operation.
            /// Each evaluation may leave scratch dirty for the next one.
            #[inline(always)]
            unsafe fn vector128_with_scratch<M:Memory<<Self as $name<T>>::Scratch,Access=ReadWrite>>(
                &self, $($arg:Simd128<T>,)+ scratch:M) -> <T as VectorElement<16>>::Mapped<<Self as $name<T>>::Output>
            where T:VectorElement<16>, Self:$name<T> {
                $(let $arg=$arg.into_buffer();)+
                if <Self as $name<T>>::COMPLEX {
                    let mut lanes=<T as VectorElement<16>>::mapped(|i|PacketLane {input:($($arg.as_ref()[i],)+)});
                    let lanes=lanes.as_mut();
                    let last=<T as VectorElement<16>>::VALUES-1;
                    // A 128-bit packet has at most 16 stored values; avoid a
                    // 64-bit iterator counter in the scalar math loop.
                    #[rustc_unroll(never)]
                    for _ in 0..<T as VectorElement<16>>::VALUES as i32 {
                        // Unconsumed input tuples precede completed outputs.
                        // Exactly VALUES iterations read each input once.
                        let ($($arg,)+)=unsafe {lanes[0].input};
                        let value=unsafe {<Self as $name<T>>::scalar_with_scratch(self,$($arg,)+scratch)};
                        #[rustc_unroll(full)]
                        for i in 0..last {lanes[i]=lanes[i+1];}
                        lanes[last]=PacketLane {output:value};
                    }
                    // Every lane now contains an output, in original lane order.
                    return <T as VectorElement<16>>::mapped(|i|unsafe {lanes[i].output});
                }
                <T as VectorElement<16>>::mapped(|i| unsafe {
                    <Self as $name<T>>::scalar_with_scratch(self,$($arg.as_ref()[i],)+scratch)
                })
            }
            cfg_if::cfg_if! {
                if #[cfg(clumsy_wide_packets)] {
                    /// Reuse one workspace; zero-scratch operations retain their
                    /// effective vector128 overrides, low half first.
                    #[inline(always)]
                    fn vector256(&self, $($arg:Simd256<T>),+) -> <T as VectorElement<32>>::Mapped<<Self as $name<T>>::Output>
                    where T:VectorElement<32>+VectorElement<16>, Self:$name<T> {
                        let mut backing=MaybeUninit::<<Self as $name<T>>::Scratch>::uninit();
                        unsafe { <Self as $name<T>>::vector256_with_scratch(self,$($arg,)+backing.as_mut_ptr()) }
                    }
                    /// # Safety
                    /// scalar_with_scratch's contract for the homogeneous operation.
                    #[inline(always)]
                    unsafe fn vector256_with_scratch<M:Memory<<Self as $name<T>>::Scratch,Access=ReadWrite>>(
                        &self, $($arg:Simd256<T>,)+ scratch:M) -> <T as VectorElement<32>>::Mapped<<Self as $name<T>>::Output>
                    where T:VectorElement<32>+VectorElement<16>, Self:$name<T> {
                        $(let $arg=$arg.into_buffer();)+
                        let half=<T as VectorElement<16>>::VALUES;
                        let low=if size_of::<<Self as $name<T>>::Scratch>()==0 {
                            <Self as $name<T>>::vector128(self,$(Simd128::from_buffer(<T as VectorElement<16>>::gather(|i|$arg.as_ref()[i]))),+)
                        } else { unsafe {
                            <Self as $name<T>>::vector128_with_scratch(self,$(Simd128::from_buffer(<T as VectorElement<16>>::gather(|i|$arg.as_ref()[i])),)+scratch)
                        }};
                        let high=if size_of::<<Self as $name<T>>::Scratch>()==0 {
                            <Self as $name<T>>::vector128(self,$(Simd128::from_buffer(<T as VectorElement<16>>::gather(|i|$arg.as_ref()[i+half]))),+)
                        } else { unsafe {
                            <Self as $name<T>>::vector128_with_scratch(self,$(Simd128::from_buffer(<T as VectorElement<16>>::gather(|i|$arg.as_ref()[i+half])),)+scratch)
                        }};
                        <T as VectorElement<32>>::mapped(|i|if i<half {low.as_ref()[i]} else {high.as_ref()[i-half]})
                    }
                    /// Reuse one workspace; zero-scratch operations retain their
                    /// effective vector256 overrides, low half first.
                    #[inline(always)]
                    fn vector512(&self, $($arg:Simd512<T>),+) -> <T as VectorElement<64>>::Mapped<<Self as $name<T>>::Output>
                    where T:VectorElement<64>+VectorElement<32>+VectorElement<16>, Self:$name<T> {
                        let mut backing=MaybeUninit::<<Self as $name<T>>::Scratch>::uninit();
                        unsafe { <Self as $name<T>>::vector512_with_scratch(self,$($arg,)+backing.as_mut_ptr()) }
                    }
                    /// # Safety
                    /// scalar_with_scratch's contract for the homogeneous operation.
                    #[inline(always)]
                    unsafe fn vector512_with_scratch<M:Memory<<Self as $name<T>>::Scratch,Access=ReadWrite>>(
                        &self, $($arg:Simd512<T>,)+ scratch:M) -> <T as VectorElement<64>>::Mapped<<Self as $name<T>>::Output>
                    where T:VectorElement<64>+VectorElement<32>+VectorElement<16>, Self:$name<T> {
                        $(let $arg=$arg.into_buffer();)+
                        let half=<T as VectorElement<32>>::VALUES;
                        let low=if size_of::<<Self as $name<T>>::Scratch>()==0 {
                            <Self as $name<T>>::vector256(self,$(Simd256::from_buffer(<T as VectorElement<32>>::gather(|i|$arg.as_ref()[i]))),+)
                        } else { unsafe {
                            <Self as $name<T>>::vector256_with_scratch(self,$(Simd256::from_buffer(<T as VectorElement<32>>::gather(|i|$arg.as_ref()[i])),)+scratch)
                        }};
                        let high=if size_of::<<Self as $name<T>>::Scratch>()==0 {
                            <Self as $name<T>>::vector256(self,$(Simd256::from_buffer(<T as VectorElement<32>>::gather(|i|$arg.as_ref()[i+half]))),+)
                        } else { unsafe {
                            <Self as $name<T>>::vector256_with_scratch(self,$(Simd256::from_buffer(<T as VectorElement<32>>::gather(|i|$arg.as_ref()[i+half])),)+scratch)
                        }};
                        <T as VectorElement<64>>::mapped(|i|if i<half {low.as_ref()[i]} else {high.as_ref()[i-half]})
                    }
                }
            }
        }
    };
}
value_operation!(/// One-input scalar operation; Not forwards the element trait,
    /// while numerical operations declare their own stored-value contract.
    UnaryOp; value);
value_operation!(/// Two-input scalar operation; RHS defaults to T, with no implicit promotion.
    BinaryOp, Binary, R; lhs, rhs);
value_operation!(/// Three-input scalar operation; Fma uses the separate fused value contract.
    TernaryOp; lhs, multiplier, addend);

// Scalar closures use the ordinary packet defaults. Named operations retain
// their overrides; an opaque closure does not claim a built-in graph identity.
impl<T: Copy, U: Copy, F: Fn(T) -> U> UnaryOp<T> for F {
    type Output = U;
    #[inline(always)]
    fn scalar(&self, value: T) -> U {
        self(value)
    }
}
impl<T: Copy, R: Copy, U: Copy, F: Fn(T, R) -> U> BinaryOp<T, R> for F {
    type Output = U;
    #[inline(always)]
    fn scalar(&self, lhs: T, rhs: R) -> U {
        self(lhs, rhs)
    }
}
impl<T: Copy, U: Copy, F: Fn(T, T, T) -> U> TernaryOp<T> for F {
    type Output = U;
    #[inline(always)]
    fn scalar(&self, lhs: T, rhs: T, third: T) -> U {
        self(lhs, rhs, third)
    }
}

macro_rules! binary_scalar {
    ($name:ident, $method:ident) => {
        #[inline(always)]
        default fn scalar(&self, lhs: T, rhs: T) -> Self::Output {
            let mut backing=MaybeUninit::<Self::Scratch>::uninit();
            unsafe { self.scalar_with_scratch(lhs,rhs,backing.as_mut_ptr()) }
        }
        #[inline(always)]
        default unsafe fn scalar_with_scratch<M:Memory<Self::Scratch,Access=ReadWrite>>(
            &self,lhs:T,rhs:T,_scratch:M)->Self::Output { core::ops::$name::$method(lhs,rhs) }
        value_operation!(@into default; lhs:T,rhs:T);
    };
}
macro_rules! binary {
    ($($name:ident::$method:ident),+; $($extra:ident::$label:ident),+ $(,)?) => {
        /// Built-in binary identity, generated with the corresponding operation
        /// types. Runtimes can match this without a second enum or TypeId table.
        #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
        pub enum Binary { $($name),+, $($extra),+ }
        impl Binary {
            pub const fn name(self) -> &'static str {
                match self { $(Self::$name => stringify!($method),)+ $(Self::$extra => stringify!($label)),+ }
            }
        }
        $(
        #[doc = concat!("Scalar forwarding to core::ops::", stringify!($name), ", with algebraic F32/F64 Add/Sub/Mul; vector defaults inherit it.")]
        // A unit operation rides by value in kernel argument packets: zero bytes,
        // declared with the C layout so the packet stays FFI-safe.
        #[repr(C)]
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name;
        configuration::unit_op!($name, concat!("clumsy.math.", stringify!($method)), ["lhs", "rhs"]);
        impl<T: Copy + core::ops::$name> BinaryOp<T> for $name where T::Output: Copy {
            type Output = T::Output;
            default type Scratch = ();
            const OP: Option<Binary> = Some(Binary::$name);
            binary_scalar!($name, $method);
            // A trait-provided method alone is final in this blanket impl.
            // Packet arithmetic can be specialized; generic output types remain
            // normalizable, including operations whose output differs from T.
            // <https://doc.rust-lang.org/error_codes/E0520.html>
            #[inline(always)]
            default fn vector128(&self, lhs: Simd128<T>, rhs: Simd128<T>)
                -> <T as VectorElement<16>>::Mapped<Self::Output>
            where T: VectorElement<16> {
                let mut backing=MaybeUninit::<Self::Scratch>::uninit();
                unsafe { self.vector128_with_scratch(lhs,rhs,backing.as_mut_ptr()) }
            }
            #[inline(always)]
            default unsafe fn vector128_with_scratch<M:Memory<Self::Scratch,Access=ReadWrite>>(
                &self,lhs:Simd128<T>,rhs:Simd128<T>,scratch:M)-><T as VectorElement<16>>::Mapped<Self::Output>
            where T:VectorElement<16> {
                let lhs=lhs.into_buffer();let rhs=rhs.into_buffer();
                <T as VectorElement<16>>::mapped(|i|unsafe {self.scalar_with_scratch(lhs.as_ref()[i],rhs.as_ref()[i],scratch)})
            }
        }
    )+};
}
binary!(Add::add, Sub::sub, Mul::mul, BitAnd::bitand, BitOr::bitor, BitXor::bitxor, Shl::shl, Shr::shr;
    Div::div, Powf::powf, Powi::powi, Maximum::maximum, Minimum::minimum,
    Equal::eq, NotEqual::ne, Less::lt, LessEqual::le, Greater::gt, GreaterEqual::ge);

// Specialize the actual arithmetic, not a forwarding method: the expression
// attribute cannot rewrite core::ops calls or arbitrary downstream numeric types.
macro_rules! binary_algebraic {
    ($name:ident,$operator:tt) => {
        binary_algebraic!(@scalar $name,$operator,f32);
        binary_algebraic!(@scalar $name,$operator,f64);
        binary_algebraic!(@packet $name,Simd128,f32);
        binary_algebraic!(@packet $name,Simd128,f64);
        #[cfg(clumsy_wide_packets)]
        const _: () = {
            binary_algebraic!(@packet $name,Simd256,f32);
            binary_algebraic!(@packet $name,Simd256,f64);
            binary_algebraic!(@packet $name,Simd512,f32);
            binary_algebraic!(@packet $name,Simd512,f64);
        };
    };
    (@scalar $name:ident,$operator:tt,$ty:ty) => {
        impl BinaryOp<$ty> for $name {
            #[crate::algebraic]
            #[inline(always)]
            unsafe fn scalar_with_scratch<M:Memory<Self::Scratch,Access=ReadWrite>>(
                &self,lhs:$ty,rhs:$ty,_scratch:M)->$ty {lhs $operator rhs}
        }
    };
    (@packet $name:ident,$packet:ident,$ty:ty) => {
        impl BinaryOp<$packet<$ty>> for $name {
            #[inline(always)]
            unsafe fn scalar_with_scratch<M:Memory<Self::Scratch,Access=ReadWrite>>(
                &self,lhs:$packet<$ty>,rhs:$packet<$ty>,_scratch:M)->$packet<$ty> {
                lhs.map2(rhs,#[inline(always)] |a,b|self.scalar(a,b))
            }
        }
    };
}
binary_algebraic!(Add,+);
/// Widen the base before adding: rounding the F32 operand first can change the stored sum.
impl BinaryOp<crate::BF16, f32> for Add {
    type Output = crate::BF16;
    const OP: Option<Binary> = Some(Binary::Add);
    #[inline(always)]
    fn scalar(&self, lhs: crate::BF16, rhs: f32) -> Self::Output {
        crate::BF16::from_f32(<Add as BinaryOp<f32>>::scalar(self, lhs.to_f32(), rhs))
    }
}
binary_algebraic!(Sub,-);
binary_algebraic!(Mul,*);

// Mixed bigint counts leave homogeneous packet forwarding and its inference unchanged.
macro_rules! bigint_shift {
    ($big:ident, $name:ident::$method:ident; $($rhs:ty),+ $(,)?) => {
        $(
            impl<const N: usize> BinaryOp<crate::$big<N>, $rhs> for $name {
                type Output = crate::$big<N>;
                const OP: Option<Binary> = Some(Binary::$name);
                #[inline(always)]
                fn scalar(&self, lhs: crate::$big<N>, rhs: $rhs) -> Self::Output {
                    core::ops::$name::$method(lhs, rhs)
                }
            }
        )+
    };
}
bigint_shift!(UBigInteger, Shl::shl; u32, u64);
bigint_shift!(UBigInteger, Shr::shr; u32, u64);
bigint_shift!(BigInteger, Shl::shl; u32, u64);
bigint_shift!(BigInteger, Shr::shr; u32, u64);

/// Shared build-time algorithm preference. `clumsy.numerical.policy` selects the
/// default consumed by participating operation implementations, not a runtime
/// Tensor option. Kernels built with `Fast` also run under a host built with
/// another policy: a kernel takes a path that needs host preparation only when
/// its launch or arguments show the host prepared it. A host built with `Fast`
/// needs kernels built with `Fast`.
/// This does not change dtype or the independent Full/Approx arithmetic policy.
#[clumsy_compute_macros::clumsy_config("clumsy.numerical.policy")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NumericalPolicy {
    /// Prefer the pinned PyTorch CUDA operation sequence where implemented.
    #[default]
    Pytorch,
    /// Prefer the operation's documented accuracy-oriented algorithm.
    Accuracy,
    /// Prefer a dedicated fast algorithm where available, otherwise fall back to Pytorch.
    Fast,
}
impl NumericalPolicy {
    /// Prefer the PyTorch-compatible path, including Fast's fallback when no fast path exists.
    #[inline(always)]
    pub const fn prefer_torch(self) -> bool {
        matches!(self, Self::Pytorch | Self::Fast)
    }
}

/// Arithmetic policy of a configured operation. Full is the source default; Approx
/// permits the target's approximate leaf where one exists and is Full elsewhere.
/// `clumsy.math.policy` selects the common default inherited by operations and
/// absent serialized policy fields. Explicit policies remain unchanged.
#[clumsy_compute_macros::clumsy_config("clumsy.math.policy")]
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum Policy {
    /// The type's full-precision leaf.
    #[default]
    Full = 0,
    /// The target's approximate leaf, under that leaf's documented contract.
    Approx = 1,
}
crate::shader_arg::variant_shader_arg!(Policy: Full, Approx);
/// Serialized form of a policy-configured operation; an absent policy uses
/// [Policy::default], including its common build setting, not operation overrides.
#[cfg(feature = "serde")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PolicyConfig {
    #[serde(default)]
    pub policy: Policy,
}
macro_rules! policy_config {
    ($op:ident, $key:literal, [$($input:literal),+] $(,$version:expr)?) => {
        impl Operation for $op {
            const KEY: &'static str = $key;
            $(const VERSION: u32 = $version;)?
            const INPUTS: &'static [&'static str] = &[$($input),+];
        }
        #[cfg(feature = "serde")]
        impl OperationConfig for $op {
            type Config = PolicyConfig;
            type Error = core::convert::Infallible;
            fn config(&self) -> PolicyConfig { PolicyConfig { policy: self.0 } }
            fn from_config(config: PolicyConfig) -> Result<Self, Self::Error> { Ok(Self(config.policy)) }
        }
    };
}

pub(super) use policy_config;

/// Division with independent accuracy [Policy] and integer [Rounding].
/// Rounding is only effective for integer dtypes, including big integers.
/// Floats select a [Division](crate::Division) leaf by policy; custom types keep
/// core::ops::Div. Both ignore rounding. Gradients always use full division.
/// `clumsy.math.div.policy` selects the default; missing/null inherits [Policy::default].
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, crate::ShaderArg)]
pub struct Div(pub Policy, pub Rounding);
impl Default for Div {
    #[inline(always)]
    fn default() -> Self {
        Self(
            clumsy_compute_macros::clumsy_config_select! {
                /// Default division policy; missing/null inherits Policy::default().
                "clumsy.math.div.policy";
                Full => { Policy::Full },
                Approx => { Policy::Approx },
                #[default]
                Default => { Default::default() },
            },
            Rounding::Default,
        )
    }
}
impl Operation for Div {
    const KEY: &'static str = "clumsy.math.div";
    const INPUTS: &'static [&'static str] = &["lhs", "rhs"];
}
impl<T: Copy + core::ops::Div> BinaryOp<T> for Div
where
    T::Output: Copy,
{
    type Output = T::Output;
    default type Scratch = ();
    const OP: Option<Binary> = Some(Binary::Div);
    /// Select policy and rounding once; each traversal sees constant selectors.
    #[inline(always)]
    default fn unswitch<Out>(&self, run: impl FnOnce(&Self) -> Out) -> Out {
        match (self.0, self.1) {
            (Policy::Full, Rounding::Default) => run(&Self(Policy::Full, Rounding::Default)),
            (Policy::Full, Rounding::Ceil) => run(&Self(Policy::Full, Rounding::Ceil)),
            (Policy::Full, Rounding::Floor) => run(&Self(Policy::Full, Rounding::Floor)),
            (Policy::Approx, Rounding::Default) => run(&Self(Policy::Approx, Rounding::Default)),
            (Policy::Approx, Rounding::Ceil) => run(&Self(Policy::Approx, Rounding::Ceil)),
            (Policy::Approx, Rounding::Floor) => run(&Self(Policy::Approx, Rounding::Floor)),
        }
    }
    // Non-floating/custom Div keeps its original output contract. Concrete
    // floating implementations select the bare division leaves by policy.
    #[inline(always)]
    default fn scalar(&self, lhs: T, rhs: T) -> Self::Output {
        core::ops::Div::div(lhs, rhs)
    }
    #[inline(always)]
    default unsafe fn scalar_with_scratch<M: Memory<Self::Scratch, Access = ReadWrite>>(
        &self,
        lhs: T,
        rhs: T,
        _scratch: M,
    ) -> Self::Output {
        self.scalar(lhs, rhs)
    }
    value_operation!(@into default; lhs:T,rhs:T);
    #[inline(always)]
    default fn vector128(&self, lhs: Simd128<T>, rhs: Simd128<T>) -> <T as VectorElement<16>>::Mapped<Self::Output>
    where
        T: VectorElement<16>,
    {
        let mut backing = MaybeUninit::<Self::Scratch>::uninit();
        unsafe { self.vector128_with_scratch(lhs, rhs, backing.as_mut_ptr()) }
    }
    #[inline(always)]
    default unsafe fn vector128_with_scratch<M: Memory<Self::Scratch, Access = ReadWrite>>(
        &self,
        lhs: Simd128<T>,
        rhs: Simd128<T>,
        scratch: M,
    ) -> <T as VectorElement<16>>::Mapped<Self::Output>
    where
        T: VectorElement<16>,
    {
        let lhs = lhs.into_buffer();
        let rhs = rhs.into_buffer();
        <T as VectorElement<16>>::mapped(|i| unsafe {
            self.scalar_with_scratch(lhs.as_ref()[i], rhs.as_ref()[i], scratch)
        })
    }
}
macro_rules! unary {
    ($($name:ident::$method:ident),+ $(,)?) => {$(
        #[doc = concat!("Scalar forwarding to core::ops::", stringify!($name), ".")]
        #[derive(Clone, Copy, Debug, Default)]
        pub struct $name;
        configuration::unit_op!($name, concat!("clumsy.math.", stringify!($method)), ["input"]);
        impl<T: Copy + core::ops::$name> UnaryOp<T> for $name where T::Output: Copy {
            type Output = T::Output;
            default type Scratch = ();
            #[inline(always)] default fn scalar(&self, value: T) -> Self::Output { core::ops::$name::$method(value) }
            #[inline(always)]
            default unsafe fn scalar_with_scratch<M:Memory<Self::Scratch,Access=ReadWrite>>(
                &self,value:T,_scratch:M)->Self::Output {self.scalar(value)}
            value_operation!(@into default; value:T);
        }
    )+};
}
unary!(Not::not);

/// Type-owned FMA selecting a [FusedMulAdd] leaf by [Policy], under the
/// trait's working-format contract.
/// Build setting `clumsy.math.fma.policy` selects the default; missing/null
/// inherits [Policy::default]. Explicit policies and leaves remain unchanged.
/// FP16/FP8 overrides of
/// ordinary `FusedMulAdd::mul_add` do not affect this operation's stored policy.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, crate::ShaderArg)]
pub struct Fma(pub Policy);
impl Default for Fma {
    #[inline(always)]
    fn default() -> Self {
        Self(clumsy_compute_macros::clumsy_config_select! {
            /// Default policy for Fma operation objects, independent of FP16/FP8 overrides.
            /// Missing/null inherits Policy::default().
            "clumsy.math.fma.policy";
            Full => { Policy::Full },
            Approx => { Policy::Approx },
            #[default]
            Default => { Default::default() },
        })
    }
}
policy_config!(Fma, "clumsy.math.fma", ["input", "multiplier", "addend"]);
impl<T: FusedMulAdd> TernaryOp<T> for Fma {
    type Output = T;
    default type Scratch = ();
    /// Select the policy once; each branch runs the traversal with a constant.
    #[inline(always)]
    fn unswitch<Out>(&self, run: impl FnOnce(&Self) -> Out) -> Out {
        match self.0 {
            Policy::Full => run(&Self(Policy::Full)),
            Policy::Approx => run(&Self(Policy::Approx)),
        }
    }
    #[inline(always)]
    default fn scalar(&self, lhs: T, multiplier: T, addend: T) -> T {
        let mut backing = MaybeUninit::<Self::Scratch>::uninit();
        unsafe { self.scalar_with_scratch(lhs, multiplier, addend, backing.as_mut_ptr()) }
    }
    #[inline(always)]
    default unsafe fn scalar_with_scratch<M: Memory<Self::Scratch, Access = ReadWrite>>(
        &self,
        lhs: T,
        multiplier: T,
        addend: T,
        _scratch: M,
    ) -> T {
        match self.0 {
            Policy::Full => lhs.mul_add_full(multiplier, addend),
            Policy::Approx => lhs.mul_add_approx(multiplier, addend),
        }
    }
    value_operation!(@into default; lhs:T,multiplier:T,addend:T);
}
