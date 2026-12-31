//! Unary export coverage: each row names its operation, storage, parameter,
//! scalar specialization, grouped role and exact backward entries.
//!
//! Native coverage is deliberately asymmetric: Log1p has F32 forward/backward,
//! Log10 has F32 forward only, and F16 and raw FP8 take F32 gradients. Host decimal
//! rows have separate contracts. Selectors filter these declarations.
use crate::backward::BackwardArgs;
use crate::backward_exports::backward_entries;
use crate::unary;
use crate::unary::{
    Kernel,
    UnaryArgs,
    UnaryKernel,
    arguments::sealed,
};
use clumsy_compute::ops::backward::recipe::{
    DerivativeExp,
    DerivativeSign,
};
use clumsy_compute::ops::{
    Abs,
    Affine,
    Ceil,
    Clamp,
    Cos,
    Cube,
    Elu,
    Erf,
    Exp,
    Floor,
    Gelu,
    Identity,
    Log,
    Log1p,
    Log10,
    Neg,
    NormCdf,
    Recip,
    Relu,
    Round,
    Rsqrt,
    Sigmoid,
    Sign,
    Silu,
    Sin,
    Sqr,
    Sqrt,
    Tanh,
    UAdd,
    UDiv,
    UMul,
    UPowf,
    UPowi,
    USub,
};
#[cfg(feature = "bigdecimal")]
use clumsy_compute::ops::{
    Cbrt,
    Exp2,
    Expm1,
    Gamma,
    Log2,
    LogGammaCoefficient,
    Polygamma,
    TanhSlope,
    ZetaCoefficient,
};
use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
};
#[cfg(not(clumsy_spirv))]
use clumsy_compute::{
    Complex,
    ops::{
        AbsSquared,
        Conj,
    },
};

// One emitter for unit, configured, exponent and bound-value parameters. Roles
// are table data; no operation or dtype token is classified by the emitters.
macro_rules! unary_table {
    ($($name:ident: ($op:ty, $ty:ty $(=> $out:ty)?, $parameter:ty),
        $value:pat => $construct:expr, $this:ident => $capture:expr;
        $scalar:ident, $grouped:ident, $backward:ident $([$($entries:tt)*])?;
    )*) => {$(unary_table!(@entry $name, $op, $ty $(=> $out)?, $parameter,
        $value => $construct, $this => $capture, $scalar, $grouped,
        $backward $([$($entries)*])?);)*};
    (@entry $name:ident, $op:ty, $ty:ty $(=> $out:ty)?, $parameter:ty,
        $value:pat => $construct:expr, $this:ident => $capture:expr,
        $scalar:ident, $grouped:ident, $backward:ident $([$($entries:tt)*])?
    ) => {paste::paste! {
        backward_entries!($backward $([$($entries)*])?, $op, $ty, $parameter, $name, $value => $construct);
        unary::grouped_entry!($grouped, $ty, $parameter, $name, $value => $construct);
        #[clumsy_compute::kernel(launch=unary::plan_contiguous,admit=unary::admit_contiguous,work=clumsy_compute::raw_tensor::MapWork,selection=$name)]
        /// # Safety
        /// unary::map_contiguous's dense storage and execution contract.
        pub unsafe fn [<$name _contiguous>](args: UnaryArgs<$ty, $parameter $(, $out)?>) {
            let $value = args.parameter;
            unary::scalar_entry!($scalar, $op, $ty, map_contiguous, &$construct, &args);
        }
        #[clumsy_compute::kernel(launch=unary::plan_strided,admit=unary::admit_strided,work=clumsy_compute::raw_tensor::MapWork,selection=$name)]
        /// # Safety
        /// unary::map_strided's metadata, storage and execution contract.
        pub unsafe fn [<$name _strided>](args: UnaryArgs<$ty, $parameter $(, $out)?>) {
            let $value = args.parameter;
            unary::scalar_entry!($scalar, $op, $ty, map_strided, &$construct, &args);
        }
        impl sealed::Export<$ty $(, $out)?> for $op {}
        impl UnaryKernel<$ty $(, $out)?> for $op {
            type Parameter = $parameter;
            fn parameter(&$this) -> Self::Parameter {$capture}
            const CONTIGUOUS: Kernel<$ty, $parameter $(, $out)?> = [<$name _contiguous>]::TYPED;
            const STRIDED: Kernel<$ty, $parameter $(, $out)?> = [<$name _strided>]::TYPED;
            unary::grouped_descriptor!($grouped, $ty, $name);
        }
    }};
}

// Columns: selection stem: (operation, input [=> output], parameter), construct, capture;
// scalar role, grouped role, backward [symbol suffix => gradient storage => mapper].
// An empty backward suffix is the ordinary same-storage gradient entry.
#[cfg(not(clumsy_spirv))]
unary_table! {
    clumsy_conj_c64: (Conj, Complex<f32>, ()), () => Conj, self => (); unswitch, none, forward_only;
    clumsy_conj_c128: (Conj, Complex<f64>, ()), () => Conj, self => (); unswitch, none, forward_only;
    clumsy_neg_c64: (Neg, Complex<f32>, ()), () => Neg, self => (); unswitch, none, forward_only;
    clumsy_neg_c128: (Neg, Complex<f64>, ()), () => Neg, self => (); unswitch, none, forward_only;
    clumsy_abs_c64: (Abs, Complex<f32> => f32, ()), () => Abs, self => (); unswitch, none, forward_only;
    clumsy_abs_c128: (Abs, Complex<f64> => f64, ()), () => Abs, self => (); unswitch, none, forward_only;
    clumsy_abs_squared_c64: (AbsSquared, Complex<f32> => f32, ()), () => AbsSquared, self => (); unswitch, none, forward_only;
    clumsy_abs_squared_c128: (AbsSquared, Complex<f64> => f64, ()), () => AbsSquared, self => (); unswitch, none, forward_only;
}

unary_table! {
    clumsy_sqr_u8: (Sqr, u8, ()), () => Sqr, self => (); unswitch, none, forward_only;
    clumsy_sqr_i8: (Sqr, i8, ()), () => Sqr, self => (); unswitch, none, forward_only;
    clumsy_sqr_u16: (Sqr, u16, ()), () => Sqr, self => (); unswitch, none, forward_only;
    clumsy_sqr_i16: (Sqr, i16, ()), () => Sqr, self => (); unswitch, none, forward_only;
    clumsy_sqr_u32: (Sqr, u32, ()), () => Sqr, self => (); unswitch, none, forward_only;
    clumsy_sqr_i32: (Sqr, i32, ()), () => Sqr, self => (); unswitch, none, forward_only;
    clumsy_sqr_u64: (Sqr, u64, ()), () => Sqr, self => (); unswitch, none, forward_only;
    clumsy_sqr_i64: (Sqr, i64, ()), () => Sqr, self => (); unswitch, none, forward_only;
    clumsy_sqr_f32: (Sqr, f32, ()), () => Sqr, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_sqr_f64: (Sqr, f64, ()), () => Sqr, self => (); unswitch, none, backward ["" => f64 => map];
    clumsy_sqr_f16: (Sqr, F16, ()), () => Sqr, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_sqr_bf16: (Sqr, BF16, ()), () => Sqr, self => (); unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];
    clumsy_sqr_f8e4m3fn: (Sqr, F8E4M3FN, ()), () => Sqr, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_sqr_f8e5m2: (Sqr, F8E5M2, ()), () => Sqr, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];

    clumsy_cube_u8: (Cube, u8, ()), () => Cube, self => (); unswitch, none, forward_only;
    clumsy_cube_i8: (Cube, i8, ()), () => Cube, self => (); unswitch, none, forward_only;
    clumsy_cube_u16: (Cube, u16, ()), () => Cube, self => (); unswitch, none, forward_only;
    clumsy_cube_i16: (Cube, i16, ()), () => Cube, self => (); unswitch, none, forward_only;
    clumsy_cube_u32: (Cube, u32, ()), () => Cube, self => (); unswitch, none, forward_only;
    clumsy_cube_i32: (Cube, i32, ()), () => Cube, self => (); unswitch, none, forward_only;
    clumsy_cube_u64: (Cube, u64, ()), () => Cube, self => (); unswitch, none, forward_only;
    clumsy_cube_i64: (Cube, i64, ()), () => Cube, self => (); unswitch, none, forward_only;
    clumsy_cube_f32: (Cube, f32, ()), () => Cube, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_cube_f64: (Cube, f64, ()), () => Cube, self => (); unswitch, none, backward ["" => f64 => map];
    clumsy_cube_f16: (Cube, F16, ()), () => Cube, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_cube_bf16: (Cube, BF16, ()), () => Cube, self => (); unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];
    clumsy_cube_f8e4m3fn: (Cube, F8E4M3FN, ()), () => Cube, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_cube_f8e5m2: (Cube, F8E5M2, ()), () => Cube, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];

    clumsy_identity_u8: (Identity, u8, ()), () => Identity, self => (); unswitch, none, forward_only;
    clumsy_identity_i8: (Identity, i8, ()), () => Identity, self => (); unswitch, none, forward_only;
    clumsy_identity_u16: (Identity, u16, ()), () => Identity, self => (); unswitch, none, forward_only;
    clumsy_identity_i16: (Identity, i16, ()), () => Identity, self => (); unswitch, none, forward_only;
    clumsy_identity_u32: (Identity, u32, ()), () => Identity, self => (); unswitch, none, forward_only;
    clumsy_identity_i32: (Identity, i32, ()), () => Identity, self => (); unswitch, none, forward_only;
    clumsy_identity_u64: (Identity, u64, ()), () => Identity, self => (); unswitch, none, forward_only;
    clumsy_identity_i64: (Identity, i64, ()), () => Identity, self => (); unswitch, none, forward_only;
    clumsy_identity_f32: (Identity, f32, ()), () => Identity, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_identity_f64: (Identity, f64, ()), () => Identity, self => (); unswitch, none, backward ["" => f64 => map];
    clumsy_identity_f16: (Identity, F16, ()), () => Identity, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_identity_bf16: (Identity, BF16, ()), () => Identity, self => (); unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_neg_u8: (Neg, u8, ()), () => Neg, self => (); unswitch, none, forward_only;
    clumsy_neg_i8: (Neg, i8, ()), () => Neg, self => (); unswitch, none, forward_only;
    clumsy_neg_u16: (Neg, u16, ()), () => Neg, self => (); unswitch, none, forward_only;
    clumsy_neg_i16: (Neg, i16, ()), () => Neg, self => (); unswitch, none, forward_only;
    clumsy_neg_u32: (Neg, u32, ()), () => Neg, self => (); unswitch, none, forward_only;
    clumsy_neg_i32: (Neg, i32, ()), () => Neg, self => (); unswitch, none, forward_only;
    clumsy_neg_u64: (Neg, u64, ()), () => Neg, self => (); unswitch, none, forward_only;
    clumsy_neg_i64: (Neg, i64, ()), () => Neg, self => (); unswitch, none, forward_only;
    clumsy_neg_f32: (Neg, f32, ()), () => Neg, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_neg_f64: (Neg, f64, ()), () => Neg, self => (); unswitch, none, backward ["" => f64 => map];
    clumsy_neg_f16: (Neg, F16, ()), () => Neg, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_neg_bf16: (Neg, BF16, ()), () => Neg, self => (); unswitch, none, backward ["_bf16" => BF16 => map_bf16, "_f32" => f32 => map_bf16];

    clumsy_abs_u8: (Abs, u8, ()), () => Abs, self => (); unswitch, none, forward_only;
    clumsy_abs_i8: (Abs, i8, ()), () => Abs, self => (); unswitch, none, forward_only;
    clumsy_abs_u16: (Abs, u16, ()), () => Abs, self => (); unswitch, none, forward_only;
    clumsy_abs_i16: (Abs, i16, ()), () => Abs, self => (); unswitch, none, forward_only;
    clumsy_abs_u32: (Abs, u32, ()), () => Abs, self => (); unswitch, none, forward_only;
    clumsy_abs_i32: (Abs, i32, ()), () => Abs, self => (); unswitch, none, forward_only;
    clumsy_abs_u64: (Abs, u64, ()), () => Abs, self => (); unswitch, none, forward_only;
    clumsy_abs_i64: (Abs, i64, ()), () => Abs, self => (); unswitch, none, forward_only;
    clumsy_abs_f32: (Abs, f32, ()), () => Abs, self => (); unswitch, contiguous_grouped, backward ["" => f32 => map];
    clumsy_abs_f64: (Abs, f64, ()), () => Abs, self => (); unswitch, none, backward ["" => f64 => map];
    clumsy_abs_f16: (Abs, F16, ()), () => Abs, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_abs_bf16: (Abs, BF16, ()), () => Abs, self => (); unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_relu_u8: (Relu, u8, ()), () => Relu, self => (); unswitch, none, forward_only;
    clumsy_relu_i8: (Relu, i8, ()), () => Relu, self => (); unswitch, none, forward_only;
    clumsy_relu_u16: (Relu, u16, ()), () => Relu, self => (); unswitch, none, forward_only;
    clumsy_relu_i16: (Relu, i16, ()), () => Relu, self => (); unswitch, none, forward_only;
    clumsy_relu_u32: (Relu, u32, ()), () => Relu, self => (); unswitch, none, forward_only;
    clumsy_relu_i32: (Relu, i32, ()), () => Relu, self => (); unswitch, none, forward_only;
    clumsy_relu_u64: (Relu, u64, ()), () => Relu, self => (); unswitch, none, forward_only;
    clumsy_relu_i64: (Relu, i64, ()), () => Relu, self => (); unswitch, none, forward_only;
    clumsy_relu_f32: (Relu, f32, ()), () => Relu, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_relu_f64: (Relu, f64, ()), () => Relu, self => (); unswitch, none, backward ["" => f64 => map];
    clumsy_relu_f16: (Relu, F16, ()), () => Relu, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_relu_bf16: (Relu, BF16, ()), () => Relu, self => (); unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_sign_u8: (Sign, u8, ()), () => Sign, self => (); unswitch, none, forward_only;
    clumsy_sign_i8: (Sign, i8, ()), () => Sign, self => (); unswitch, none, forward_only;
    clumsy_sign_u16: (Sign, u16, ()), () => Sign, self => (); unswitch, none, forward_only;
    clumsy_sign_i16: (Sign, i16, ()), () => Sign, self => (); unswitch, none, forward_only;
    clumsy_sign_u32: (Sign, u32, ()), () => Sign, self => (); unswitch, none, forward_only;
    clumsy_sign_i32: (Sign, i32, ()), () => Sign, self => (); unswitch, none, forward_only;
    clumsy_sign_u64: (Sign, u64, ()), () => Sign, self => (); unswitch, none, forward_only;
    clumsy_sign_i64: (Sign, i64, ()), () => Sign, self => (); unswitch, none, forward_only;
    clumsy_sign_f32: (Sign, f32, ()), () => Sign, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_sign_f64: (Sign, f64, ()), () => Sign, self => (); unswitch, none, backward ["" => f64 => map];
    clumsy_sign_f16: (Sign, F16, ()), () => Sign, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_sign_bf16: (Sign, BF16, ()), () => Sign, self => (); unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_ceil_u8: (Ceil, u8, ()), () => Ceil, self => (); unswitch, none, forward_only;
    clumsy_ceil_i8: (Ceil, i8, ()), () => Ceil, self => (); unswitch, none, forward_only;
    clumsy_ceil_u16: (Ceil, u16, ()), () => Ceil, self => (); unswitch, none, forward_only;
    clumsy_ceil_i16: (Ceil, i16, ()), () => Ceil, self => (); unswitch, none, forward_only;
    clumsy_ceil_u32: (Ceil, u32, ()), () => Ceil, self => (); unswitch, none, forward_only;
    clumsy_ceil_i32: (Ceil, i32, ()), () => Ceil, self => (); unswitch, none, forward_only;
    clumsy_ceil_u64: (Ceil, u64, ()), () => Ceil, self => (); unswitch, none, forward_only;
    clumsy_ceil_i64: (Ceil, i64, ()), () => Ceil, self => (); unswitch, none, forward_only;
    clumsy_ceil_f32: (Ceil, f32, ()), () => Ceil, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_ceil_f64: (Ceil, f64, ()), () => Ceil, self => (); unswitch, none, backward ["" => f64 => map];
    clumsy_ceil_f16: (Ceil, F16, ()), () => Ceil, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_ceil_bf16: (Ceil, BF16, ()), () => Ceil, self => (); unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_floor_u8: (Floor, u8, ()), () => Floor, self => (); unswitch, none, forward_only;
    clumsy_floor_i8: (Floor, i8, ()), () => Floor, self => (); unswitch, none, forward_only;
    clumsy_floor_u16: (Floor, u16, ()), () => Floor, self => (); unswitch, none, forward_only;
    clumsy_floor_i16: (Floor, i16, ()), () => Floor, self => (); unswitch, none, forward_only;
    clumsy_floor_u32: (Floor, u32, ()), () => Floor, self => (); unswitch, none, forward_only;
    clumsy_floor_i32: (Floor, i32, ()), () => Floor, self => (); unswitch, none, forward_only;
    clumsy_floor_u64: (Floor, u64, ()), () => Floor, self => (); unswitch, none, forward_only;
    clumsy_floor_i64: (Floor, i64, ()), () => Floor, self => (); unswitch, none, forward_only;
    clumsy_floor_f32: (Floor, f32, ()), () => Floor, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_floor_f64: (Floor, f64, ()), () => Floor, self => (); unswitch, none, backward ["" => f64 => map];
    clumsy_floor_f16: (Floor, F16, ()), () => Floor, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_floor_bf16: (Floor, BF16, ()), () => Floor, self => (); unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_exp_f32: (Exp, f32, ()), () => Exp, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_exp_f64: (Exp, f64, ()), () => Exp, self => (); unswitch, none, backward ["" => f64 => map];
    clumsy_exp_f16: (Exp, F16, ()), () => Exp, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_exp_bf16: (Exp, BF16, ()), () => Exp, self => (); unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_log_f32: (Log, f32, ()), () => Log, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_log_f64: (Log, f64, ()), () => Log, self => (); unswitch, none, backward ["" => f64 => map];
    clumsy_log_f16: (Log, F16, ()), () => Log, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_log_bf16: (Log, BF16, ()), () => Log, self => (); unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_sin_f32: (Sin, f32, ()), () => Sin, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_sin_f64: (Sin, f64, ()), () => Sin, self => (); unswitch, none, backward ["" => f64 => map];

    clumsy_cos_f32: (Cos, f32, ()), () => Cos, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_cos_f64: (Cos, f64, ()), () => Cos, self => (); unswitch, none, backward ["" => f64 => map];

    clumsy_log1p_f32: (Log1p, f32, ()), () => Log1p, self => (); unswitch, grouped, backward ["" => f32 => map];

    clumsy_log10_f32: (Log10, f32, ()), () => Log10, self => (); unswitch, grouped, forward_only;

    clumsy_round_u8: (Round, u8, Round), value => value, self => *self; unswitch, none, forward_only;
    clumsy_round_i8: (Round, i8, Round), value => value, self => *self; unswitch, none, forward_only;
    clumsy_round_u16: (Round, u16, Round), value => value, self => *self; unswitch, none, forward_only;
    clumsy_round_i16: (Round, i16, Round), value => value, self => *self; unswitch, none, forward_only;
    clumsy_round_u32: (Round, u32, Round), value => value, self => *self; unswitch, none, forward_only;
    clumsy_round_i32: (Round, i32, Round), value => value, self => *self; unswitch, none, forward_only;
    clumsy_round_u64: (Round, u64, Round), value => value, self => *self; unswitch, none, forward_only;
    clumsy_round_i64: (Round, i64, Round), value => value, self => *self; unswitch, none, forward_only;
    clumsy_round_f32: (Round, f32, Round), value => value, self => *self; unswitch, grouped, backward ["" => f32 => map];
    clumsy_round_f64: (Round, f64, Round), value => value, self => *self; unswitch, none, backward ["" => f64 => map];
    clumsy_round_f16: (Round, F16, Round), value => value, self => *self; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_round_bf16: (Round, BF16, Round), value => value, self => *self; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_sqrt_f32: (Sqrt, f32, Sqrt), value => value, self => *self; unswitch, grouped, backward ["" => f32 => map];
    clumsy_sqrt_f64: (Sqrt, f64, Sqrt), value => value, self => *self; unswitch, none, backward ["" => f64 => map];
    clumsy_sqrt_f16: (Sqrt, F16, Sqrt), value => value, self => *self; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_sqrt_bf16: (Sqrt, BF16, Sqrt), value => value, self => *self; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_rsqrt_f32: (Rsqrt, f32, Rsqrt), value => value, self => *self; unswitch, grouped, backward ["" => f32 => map];
    clumsy_rsqrt_f64: (Rsqrt, f64, Rsqrt), value => value, self => *self; unswitch, none, backward ["" => f64 => map];
    clumsy_rsqrt_f16: (Rsqrt, F16, Rsqrt), value => value, self => *self; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_rsqrt_bf16: (Rsqrt, BF16, Rsqrt), value => value, self => *self; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_recip_f32: (Recip, f32, Recip), value => value, self => *self; unswitch, grouped, backward ["" => f32 => map];
    clumsy_recip_f64: (Recip, f64, Recip), value => value, self => *self; unswitch, none, backward ["" => f64 => map];
    clumsy_recip_f16: (Recip, F16, Recip), value => value, self => *self; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_recip_bf16: (Recip, BF16, Recip), value => value, self => *self; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_gelu_f32: (Gelu, f32, Gelu), value => value, self => *self; unswitch, grouped, backward ["" => f32 => map];
    clumsy_gelu_f64: (Gelu, f64, Gelu), value => value, self => *self; unswitch, none, backward ["" => f64 => map];
    clumsy_gelu_f16: (Gelu, F16, Gelu), value => value, self => *self; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_gelu_bf16: (Gelu, BF16, Gelu), value => value, self => *self; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_sigmoid_f32: (Sigmoid, f32, Sigmoid), value => value, self => *self; unswitch, grouped, backward ["" => f32 => map];
    clumsy_sigmoid_f64: (Sigmoid, f64, Sigmoid), value => value, self => *self; unswitch, none, backward ["" => f64 => map];
    clumsy_sigmoid_f16: (Sigmoid, F16, Sigmoid), value => value, self => *self; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_sigmoid_bf16: (Sigmoid, BF16, Sigmoid), value => value, self => *self; unswitch, none, backward ["_bf16" => BF16 => map_bf16, "_f32" => f32 => map_bf16];

    clumsy_silu_f32: (Silu, f32, Silu), value => value, self => *self; unswitch, grouped, backward ["" => f32 => map];
    clumsy_silu_f64: (Silu, f64, Silu), value => value, self => *self; unswitch, none, backward ["" => f64 => map];
    clumsy_silu_f16: (Silu, F16, Silu), value => value, self => *self; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_silu_bf16: (Silu, BF16, Silu), value => value, self => *self; unswitch, none, backward ["_bf16" => BF16 => map_bf16, "_f32" => f32 => map_bf16];

    clumsy_tanh_f32: (Tanh, f32, Tanh), value => value, self => *self; unswitch, hip_contiguous_grouped, backward ["" => f32 => map];
    clumsy_tanh_f64: (Tanh, f64, Tanh), value => value, self => *self; unswitch, none, backward ["" => f64 => map];
    clumsy_tanh_f16: (Tanh, F16, Tanh), value => value, self => *self; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_tanh_bf16: (Tanh, BF16, Tanh), value => value, self => *self; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_derivative_exp_f32: (DerivativeExp, f32, DerivativeExp), value => value, self => *self; unswitch, none, backward ["" => f32 => map];
    clumsy_derivative_exp_f64: (DerivativeExp, f64, DerivativeExp), value => value, self => *self; unswitch, none, backward ["" => f64 => map];

    clumsy_derivative_sign_f32: (DerivativeSign, f32, ()), () => DerivativeSign, self => (); direct, none, forward_only;
    clumsy_derivative_sign_f64: (DerivativeSign, f64, ()), () => DerivativeSign, self => (); direct, none, forward_only;

    clumsy_powf_f32: (UPowf<f32>, f32, f32), value => UPowf(value), self => self.0; unswitch, grouped, backward ["" => f32 => map];
    clumsy_powf_f64: (UPowf<f64>, f64, f64), value => UPowf(value), self => self.0; unswitch, none, backward ["" => f64 => map];
    clumsy_powf_f16: (UPowf<f32>, F16, f32), value => UPowf(value), self => self.0; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_powf_bf16: (UPowf<f32>, BF16, f32), value => UPowf(value), self => self.0; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];
    clumsy_powf_f8e4m3fn: (UPowf<f32>, F8E4M3FN, f32), value => UPowf(value), self => self.0; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_powf_f8e5m2: (UPowf<f32>, F8E5M2, f32), value => UPowf(value), self => self.0; unswitch, none, backward ["_f32" => f32 => map_narrow];

    clumsy_powi_f32: (UPowi, f32, u32), value => UPowi(value), self => self.0; unswitch, grouped, backward ["" => f32 => map];
    clumsy_powi_f64: (UPowi, f64, u32), value => UPowi(value), self => self.0; unswitch, none, backward ["" => f64 => map];
    clumsy_powi_f16: (UPowi, F16, u32), value => UPowi(value), self => self.0; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_powi_bf16: (UPowi, BF16, u32), value => UPowi(value), self => self.0; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];
    clumsy_powi_f8e4m3fn: (UPowi, F8E4M3FN, u32), value => UPowi(value), self => self.0; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_powi_f8e5m2: (UPowi, F8E5M2, u32), value => UPowi(value), self => self.0; unswitch, none, backward ["_f32" => f32 => map_narrow];

    clumsy_erf_f32: (Erf, f32, ()), () => Erf, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_erf_f64: (Erf, f64, ()), () => Erf, self => (); unswitch, none, backward ["" => f64 => map];
    clumsy_erf_f16: (Erf, F16, ()), () => Erf, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_erf_bf16: (Erf, BF16, ()), () => Erf, self => (); unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_normcdf_f32: (NormCdf, f32, ()), () => NormCdf, self => (); unswitch, grouped, backward ["" => f32 => map];
    clumsy_normcdf_f64: (NormCdf, f64, ()), () => NormCdf, self => (); unswitch, none, backward ["" => f64 => map];
    clumsy_normcdf_f16: (NormCdf, F16, ()), () => NormCdf, self => (); unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_normcdf_bf16: (NormCdf, BF16, ()), () => NormCdf, self => (); unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_elu_f32: (Elu<f32>, f32, f32), value => Elu(value), self => self.0; unswitch, grouped, backward ["" => f32 => map];
    clumsy_elu_f64: (Elu<f64>, f64, f64), value => Elu(value), self => self.0; unswitch, none, backward ["" => f64 => map];
    clumsy_elu_f16: (Elu<f32>, F16, f32), value => Elu(value), self => self.0; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_elu_bf16: (Elu<f32>, BF16, f32), value => Elu(value), self => self.0; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_affine_f32: (Affine<f32>, f32, Affine<f32>), value => value, self => *self; unswitch, grouped, backward ["" => f32 => map];
    clumsy_affine_f64: (Affine<f64>, f64, Affine<f64>), value => value, self => *self; unswitch, none, backward ["" => f64 => map];
    clumsy_affine_f16: (Affine<F16>, F16, Affine<F16>), value => value, self => *self; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_affine_bf16: (Affine<BF16>, BF16, Affine<BF16>), value => value, self => *self; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];
    clumsy_affine_u8: (Affine<u8>, u8, Affine<u8>), value => value, self => *self; unswitch, none, forward_only;
    clumsy_affine_u16: (Affine<u16>, u16, Affine<u16>), value => value, self => *self; unswitch, none, forward_only;
    clumsy_affine_u32: (Affine<u32>, u32, Affine<u32>), value => value, self => *self; unswitch, none, forward_only;
    clumsy_affine_i64: (Affine<i64>, i64, Affine<i64>), value => value, self => *self; unswitch, none, forward_only;

    clumsy_clamp_f32: (Clamp<f32>, f32, Clamp<f32>), value => value, self => *self; unswitch, grouped, backward ["" => f32 => map];
    clumsy_clamp_f64: (Clamp<f64>, f64, Clamp<f64>), value => value, self => *self; unswitch, none, backward ["" => f64 => map];
    clumsy_clamp_f16: (Clamp<F16>, F16, Clamp<F16>), value => value, self => *self; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_clamp_bf16: (Clamp<BF16>, BF16, Clamp<BF16>), value => value, self => *self; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_uadd_f32: (UAdd<f32>, f32, f32), value => UAdd(value), self => self.0; unswitch, grouped, backward ["" => f32 => map];
    clumsy_uadd_f64: (UAdd<f64>, f64, f64), value => UAdd(value), self => self.0; unswitch, none, backward ["" => f64 => map];
    clumsy_uadd_f16: (UAdd<F16>, F16, F16), value => UAdd(value), self => self.0; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_uadd_bf16: (UAdd<BF16>, BF16, BF16), value => UAdd(value), self => self.0; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_usub_f32: (USub<f32>, f32, f32), value => USub(value), self => self.0; unswitch, grouped, backward ["" => f32 => map];
    clumsy_usub_f64: (USub<f64>, f64, f64), value => USub(value), self => self.0; unswitch, none, backward ["" => f64 => map];
    clumsy_usub_f16: (USub<F16>, F16, F16), value => USub(value), self => self.0; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_usub_bf16: (USub<BF16>, BF16, BF16), value => USub(value), self => self.0; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_umul_f32: (UMul<f32>, f32, f32), value => UMul(value), self => self.0; unswitch, grouped, backward ["" => f32 => map];
    clumsy_umul_f64: (UMul<f64>, f64, f64), value => UMul(value), self => self.0; unswitch, none, backward ["" => f64 => map];
    clumsy_umul_f16: (UMul<F16>, F16, F16), value => UMul(value), self => self.0; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_umul_bf16: (UMul<BF16>, BF16, BF16), value => UMul(value), self => self.0; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];

    clumsy_udiv_f32: (UDiv<f32>, f32, f32), value => UDiv(value), self => self.0; unswitch, grouped, backward ["" => f32 => map];
    clumsy_udiv_f64: (UDiv<f64>, f64, f64), value => UDiv(value), self => self.0; unswitch, none, backward ["" => f64 => map];
    clumsy_udiv_f16: (UDiv<F16>, F16, F16), value => UDiv(value), self => self.0; unswitch, none, backward ["_f32" => f32 => map_narrow];
    clumsy_udiv_bf16: (UDiv<BF16>, BF16, BF16), value => UDiv(value), self => self.0; unswitch, none, backward ["_bf16" => BF16 => map_narrow, "_f32" => f32 => map_narrow];
}

#[clumsy_compute::kernel(launch=unary::plan_contiguous_grouped,work=clumsy_compute::raw_tensor::MapWork,selection=clumsy_abs_f32)]
/// # Safety
/// unary::map_contiguous_grouped's dense storage, packet proof and execution contract.
pub unsafe fn clumsy_abs_f32_contiguous_grouped(args: UnaryArgs<f32>) {
    unary::map_contiguous_grouped(&Abs, &args);
}

// HIP specialization with a host descriptor; other device paths use scalar/grouped entries.
#[cfg(not(any(clumsy_spirv, clumsy_cuda)))]
#[clumsy_compute::kernel(launch=unary::plan_contiguous_grouped,work=clumsy_compute::raw_tensor::MapWork,selection=clumsy_tanh_f32)]
/// # Safety
/// unary::map_contiguous_grouped's dense storage, packet proof and execution contract.
pub unsafe fn clumsy_tanh_f32_contiguous_grouped(args: UnaryArgs<f32, Tanh>) {
    unary::map_contiguous_grouped(&args.parameter, &args);
}

// Decimal declarations retain their existing feature predicate. The kernel
// attribute keeps these host-only even when ordinary device selectors are on.
#[cfg(feature = "bigdecimal")]
macro_rules! decimal_basic {
    ($n:literal, $_guard:literal, $_root:literal, $_special:literal, $tag:ident) => {
        paste::paste! {
            unary_table! {
                [<clumsy_affine_ $tag>]: (Affine<clumsy_compute::BigDecimal<$n>>, clumsy_compute::BigDecimal<$n>, Affine<clumsy_compute::BigDecimal<$n>>), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_sign_ $tag>]: (Sign, clumsy_compute::BigDecimal<$n>, ()), () => Sign, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_floor_ $tag>]: (Floor, clumsy_compute::BigDecimal<$n>, ()), () => Floor, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_ceil_ $tag>]: (Ceil, clumsy_compute::BigDecimal<$n>, ()), () => Ceil, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_round_ $tag>]: (Round, clumsy_compute::BigDecimal<$n>, Round), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_relu_ $tag>]: (Relu, clumsy_compute::BigDecimal<$n>, ()), () => Relu, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_sigmoid_ $tag>]: (Sigmoid, clumsy_compute::BigDecimal<$n>, Sigmoid), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_silu_ $tag>]: (Silu, clumsy_compute::BigDecimal<$n>, Silu), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_gelu_ $tag>]: (Gelu, clumsy_compute::BigDecimal<$n>, Gelu), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_elu_ $tag>]: (Elu<clumsy_compute::BigDecimal<$n>>, clumsy_compute::BigDecimal<$n>, clumsy_compute::BigDecimal<$n>), value => Elu(value), self => self.0; unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_erf_ $tag>]: (Erf, clumsy_compute::BigDecimal<$n>, ()), () => Erf, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_normcdf_ $tag>]: (NormCdf, clumsy_compute::BigDecimal<$n>, ()), () => NormCdf, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_clamp_ $tag>]: (Clamp<clumsy_compute::BigDecimal<$n>>, clumsy_compute::BigDecimal<$n>, Clamp<clumsy_compute::BigDecimal<$n>>), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_asin_ $tag>]: (clumsy_compute::ops::Asin, clumsy_compute::BigDecimal<$n>, ()), () => clumsy_compute::ops::Asin, self => (); unswitch, none, forward_only;
                [<clumsy_powf_ $tag>]: (UPowf<clumsy_compute::BigDecimal<$n>>, clumsy_compute::BigDecimal<$n>, clumsy_compute::BigDecimal<$n>), value => UPowf(value), self => self.0; unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
                [<clumsy_powi_ $tag>]: (UPowi, clumsy_compute::BigDecimal<$n>, u32), value => UPowi(value), self => self.0; unswitch, none, backward ["" => clumsy_compute::BigDecimal<$n> => map];
            }
        }
    };
}
#[cfg(feature = "bigdecimal")]
clumsy_compute::registered_decimal_widths!(decimal_basic);

#[cfg(feature = "bigdecimal")]
unary_table! {
    clumsy_identity_decimal128: (Identity, clumsy_compute::BigDecimal<3>, ()), () => Identity, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_identity_decimal512: (Identity, clumsy_compute::BigDecimal<15>, ()), () => Identity, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_neg_decimal128: (Neg, clumsy_compute::BigDecimal<3>, ()), () => Neg, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_neg_decimal512: (Neg, clumsy_compute::BigDecimal<15>, ()), () => Neg, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_abs_decimal128: (Abs, clumsy_compute::BigDecimal<3>, ()), () => Abs, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_abs_decimal512: (Abs, clumsy_compute::BigDecimal<15>, ()), () => Abs, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_sqr_decimal128: (Sqr, clumsy_compute::BigDecimal<3>, ()), () => Sqr, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_sqr_decimal512: (Sqr, clumsy_compute::BigDecimal<15>, ()), () => Sqr, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_cube_decimal128: (Cube, clumsy_compute::BigDecimal<3>, ()), () => Cube, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_cube_decimal512: (Cube, clumsy_compute::BigDecimal<15>, ()), () => Cube, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_gamma_decimal128: (Gamma, clumsy_compute::BigDecimal<3>, ()), () => Gamma, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_gamma_decimal512: (Gamma, clumsy_compute::BigDecimal<15>, ()), () => Gamma, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_log_gamma_coefficient_decimal128: (LogGammaCoefficient, clumsy_compute::BigDecimal<3>, LogGammaCoefficient), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_log_gamma_coefficient_decimal512: (LogGammaCoefficient, clumsy_compute::BigDecimal<15>, LogGammaCoefficient), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_polygamma_decimal128: (Polygamma, clumsy_compute::BigDecimal<3>, Polygamma), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_polygamma_decimal512: (Polygamma, clumsy_compute::BigDecimal<15>, Polygamma), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_zeta_coefficient_decimal128: (ZetaCoefficient, clumsy_compute::BigDecimal<3>, ZetaCoefficient), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_zeta_coefficient_decimal512: (ZetaCoefficient, clumsy_compute::BigDecimal<15>, ZetaCoefficient), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_recip_decimal128: (Recip, clumsy_compute::BigDecimal<3>, Recip), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_recip_decimal512: (Recip, clumsy_compute::BigDecimal<15>, Recip), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_rsqrt_decimal128: (Rsqrt, clumsy_compute::BigDecimal<3>, Rsqrt), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_rsqrt_decimal512: (Rsqrt, clumsy_compute::BigDecimal<15>, Rsqrt), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_log1p_decimal128: (Log1p, clumsy_compute::BigDecimal<3>, ()), () => Log1p, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_log1p_decimal512: (Log1p, clumsy_compute::BigDecimal<15>, ()), () => Log1p, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_log2_decimal128: (Log2, clumsy_compute::BigDecimal<3>, ()), () => Log2, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_log2_decimal512: (Log2, clumsy_compute::BigDecimal<15>, ()), () => Log2, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_log10_decimal128: (Log10, clumsy_compute::BigDecimal<3>, ()), () => Log10, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_log10_decimal512: (Log10, clumsy_compute::BigDecimal<15>, ()), () => Log10, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_sin_decimal128: (Sin, clumsy_compute::BigDecimal<3>, ()), () => Sin, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_sin_decimal512: (Sin, clumsy_compute::BigDecimal<15>, ()), () => Sin, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_cos_decimal128: (Cos, clumsy_compute::BigDecimal<3>, ()), () => Cos, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_cos_decimal512: (Cos, clumsy_compute::BigDecimal<15>, ()), () => Cos, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_sqrt_decimal128: (Sqrt, clumsy_compute::BigDecimal<3>, Sqrt), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_sqrt_decimal512: (Sqrt, clumsy_compute::BigDecimal<15>, Sqrt), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_log_decimal128: (Log, clumsy_compute::BigDecimal<3>, ()), () => Log, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_log_decimal512: (Log, clumsy_compute::BigDecimal<15>, ()), () => Log, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_exp_decimal128: (Exp, clumsy_compute::BigDecimal<3>, ()), () => Exp, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_exp_decimal512: (Exp, clumsy_compute::BigDecimal<15>, ()), () => Exp, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_exp2_decimal128: (Exp2, clumsy_compute::BigDecimal<3>, ()), () => Exp2, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_exp2_decimal512: (Exp2, clumsy_compute::BigDecimal<15>, ()), () => Exp2, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_cbrt_decimal128: (Cbrt, clumsy_compute::BigDecimal<3>, ()), () => Cbrt, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_cbrt_decimal512: (Cbrt, clumsy_compute::BigDecimal<15>, ()), () => Cbrt, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_expm1_decimal128: (Expm1, clumsy_compute::BigDecimal<3>, ()), () => Expm1, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_expm1_decimal512: (Expm1, clumsy_compute::BigDecimal<15>, ()), () => Expm1, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_tanh_slope_decimal128: (TanhSlope, clumsy_compute::BigDecimal<3>, ()), () => TanhSlope, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_tanh_slope_decimal512: (TanhSlope, clumsy_compute::BigDecimal<15>, ()), () => TanhSlope, self => (); unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_tanh_decimal128: (Tanh, clumsy_compute::BigDecimal<3>, Tanh), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_tanh_decimal512: (Tanh, clumsy_compute::BigDecimal<15>, Tanh), value => value, self => *self; unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_uadd_decimal128: (UAdd<clumsy_compute::BigDecimal<3>>, clumsy_compute::BigDecimal<3>, clumsy_compute::BigDecimal<3>), value => UAdd(value), self => self.0; unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_uadd_decimal512: (UAdd<clumsy_compute::BigDecimal<15>>, clumsy_compute::BigDecimal<15>, clumsy_compute::BigDecimal<15>), value => UAdd(value), self => self.0; unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_usub_decimal128: (USub<clumsy_compute::BigDecimal<3>>, clumsy_compute::BigDecimal<3>, clumsy_compute::BigDecimal<3>), value => USub(value), self => self.0; unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_usub_decimal512: (USub<clumsy_compute::BigDecimal<15>>, clumsy_compute::BigDecimal<15>, clumsy_compute::BigDecimal<15>), value => USub(value), self => self.0; unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_umul_decimal128: (UMul<clumsy_compute::BigDecimal<3>>, clumsy_compute::BigDecimal<3>, clumsy_compute::BigDecimal<3>), value => UMul(value), self => self.0; unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_umul_decimal512: (UMul<clumsy_compute::BigDecimal<15>>, clumsy_compute::BigDecimal<15>, clumsy_compute::BigDecimal<15>), value => UMul(value), self => self.0; unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];

    clumsy_udiv_decimal128: (UDiv<clumsy_compute::BigDecimal<3>>, clumsy_compute::BigDecimal<3>, clumsy_compute::BigDecimal<3>), value => UDiv(value), self => self.0; unswitch, none, backward ["" => clumsy_compute::BigDecimal<3> => map];
    clumsy_udiv_decimal512: (UDiv<clumsy_compute::BigDecimal<15>>, clumsy_compute::BigDecimal<15>, clumsy_compute::BigDecimal<15>), value => UDiv(value), self => self.0; unswitch, none, backward ["" => clumsy_compute::BigDecimal<15> => map];
}
