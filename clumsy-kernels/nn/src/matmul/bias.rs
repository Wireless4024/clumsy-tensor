//! BF16 product with a column bias applied before the output conversion.
use crate::arguments::WideMatmulArgs;
#[cfg(clumsy_host)]
use clumsy_compute::launch::LaunchContext;
use clumsy_compute::{
    BF16,
    memory::Global,
};

#[repr(C)]
#[derive(clumsy_compute::ShaderArg)]
pub struct MatmulBiasArgs {
    pub product: WideMatmulArgs<BF16>,
    pub bias: Global<BF16>,
    pub bias_stride: u64,
}

#[clumsy_compute::kernel(plan)]
pub fn plan(args: &MatmulBiasArgs, _: &(), context: &LaunchContext<'_>) -> clumsy_compute::launch::PlanResult {
    super::plan(&args.product, &(), context)
}

#[clumsy_compute::kernel(launch = plan)]
/// # Safety
/// Matrix and bias buffers satisfy compute::nn::gemm::bias::map's complete
/// readable strides, extents, metadata and exclusive output contract.
pub unsafe fn clumsy_matmul_bias_bf16(args: MatmulBiasArgs) {
    unsafe {
        clumsy_compute::nn::gemm::bias::map(&args.product, args.bias, args.bias_stride as usize);
    }
}
