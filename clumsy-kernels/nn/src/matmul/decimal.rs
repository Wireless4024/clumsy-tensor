//! Host decimal GEMM exports backed by the shared decimal worker.
use crate::arguments::{
    Kernel,
    MatmulKernel,
    WideMatmulArgs,
    sealed,
};
use clumsy_compute::BigDecimal;
#[cfg(clumsy_host)]
use clumsy_compute::launch::LaunchContext;

#[clumsy_compute::kernel(plan)]
pub fn plan<const N: usize>(
    args: &WideMatmulArgs<BigDecimal<N>>,
    _: &(),
    context: &LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(args.len, 128, 1, context)
}
macro_rules! entries {
    ($symbol:ident,$limbs:literal,$work:literal) => {
        paste::paste! {
            #[clumsy_compute::kernel(launch=plan,shader_exclude="BigDecimal is host-only")]
            /// # Safety
            /// Arguments satisfy the shared dense GEMM extent, layout and alias contract.
            pub unsafe fn [<clumsy_matmul_ $symbol>](args:WideMatmulArgs<BigDecimal<$limbs>>) {
                clumsy_compute::nn::gemm::decimal::map::<$limbs,$work>(&args);
            }
            impl sealed::Matmul for BigDecimal<$limbs> {}
            impl MatmulKernel for BigDecimal<$limbs> {
                const KERNEL:Kernel<WideMatmulArgs<Self>>=[<clumsy_matmul_ $symbol>]::TYPED;
            }
        }
    };
}
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
entries!(decimal128, 3, 9);
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
entries!(decimal512, 15, 33);
