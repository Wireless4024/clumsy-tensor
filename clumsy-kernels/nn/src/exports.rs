//! Concrete reference entries; unsupported dtypes have no implicit conversion.
use crate::arguments::{
    Kernel,
    MatmulKernel,
    WideMatmulArgs,
    sealed,
};
use crate::matmul;
pub use crate::matmul::bias::clumsy_matmul_bias_bf16;

macro_rules! entries {
    ($($ty:ident),+ $(,)?) => { paste::paste! { $(
        #[clumsy_compute::kernel(launch = matmul::plan)]
        /// # Safety
        /// Arguments satisfy the reference GEMM's full extent, layout and alias contract.
        pub unsafe fn [<clumsy_matmul_ $ty>](args:WideMatmulArgs<$ty>) {matmul::map(&args);}
        impl sealed::Matmul for $ty {}
        impl MatmulKernel for $ty {
            const KERNEL:Kernel<WideMatmulArgs<Self>>=[<clumsy_matmul_ $ty>]::TYPED;
        }
    )+ } };
}
entries!(f32, f64);

#[cfg(feature = "bigdecimal")]
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub use crate::matmul::decimal::clumsy_matmul_decimal128;
#[cfg(feature = "bigdecimal")]
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub use crate::matmul::decimal::clumsy_matmul_decimal512;

pub use crate::matmul::alu::{
    clumsy_matmul_bf16_f32,
    clumsy_matmul_f8e4m3fn_f16,
    clumsy_matmul_f8e4m3fn_f32,
    clumsy_matmul_f8e5m2_f16,
    clumsy_matmul_f8e5m2_f32,
    clumsy_matmul_f16_f16,
    clumsy_matmul_f16_f32,
    clumsy_matmul_f32_f32,
    clumsy_matmul_f64_f64,
};
