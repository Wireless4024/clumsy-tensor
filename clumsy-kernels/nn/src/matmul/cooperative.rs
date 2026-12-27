//! Whole-tile subgroup GEMM for shader providers. Other products retain the
//! ordinary inline entry, including devices without the exact matrix tuple.
use crate::arguments::InlineMatmulArgs;
use clumsy_compute::{
    BF16,
    nn::gemm::cooperative::{
        self,
        WORKGROUP,
    },
};

#[clumsy_compute::kernel(plan)]
pub fn admit(args: &InlineMatmulArgs<BF16>) -> Result<u64, clumsy_compute::launch::LaunchError> {
    use clumsy_compute::memory::MemoryInfo;
    super::alu::admit_inline(args)?;
    if args.batches != 1
        || args.k == 0
        || ![args.m, args.n, args.k]
            .into_iter()
            .all(|d| d.is_multiple_of(cooperative::SIDE))
        || args.lhs_strides.row != args.k
        || args.lhs_strides.column != 1
        || args.rhs_strides.row != 1
        || args.rhs_strides.column != args.k
        || !args.lhs.is_aligned_by(16)
        || !args.rhs.is_aligned_by(16)
        || !args.output.is_aligned_by(4)
    {
        return Err(clumsy_compute::launch::LaunchError::InvalidWork(
            "cooperative BF16 GEMM requires aligned dense rows and transposed weights in whole 16×16×16 tiles",
        ));
    }
    Ok(u64::from(cooperative::groups(args.m, args.n)) * u64::from(WORKGROUP))
}

#[clumsy_compute::kernel(admit = admit, shader_workgroup = [WORKGROUP, 1, 1])]
/// # Safety
/// The packet passes [`admit`], both inputs are readable, and the fresh
/// output is writable and disjoint. Launch full `WORKGROUP`-wide groups.
pub unsafe fn clumsy_matmul_bf16_f32_coop_inline(args: InlineMatmulArgs<BF16>) {
    clumsy_compute::with_workgroup_scratch!(|scratch: [f32; cooperative::SCRATCH]| {
        unsafe { cooperative::run(&args, scratch) };
    });
}
