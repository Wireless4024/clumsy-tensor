//! Finalize an F32 cotangent from stored BF16 probabilities and an unchanged sum.
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Contiguous,
    RawTensor,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
};

/// Dense F32 values and terms span `[rows, cols]`; dot spans `[rows]`.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Args {
    pub values: Global<f32>,
    pub terms: Global<f32>,
    pub dot: Global<f32>,
    pub output: Global<f32, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
}

#[clumsy_compute::kernel(plan)]
fn admit(a: &Args) -> Result<u64, LaunchError> {
    let len = a.rows.checked_mul(a.cols).ok_or(LaunchError::ArithmeticOverflow)?;
    if len > (isize::MAX as usize / size_of::<f32>()) as u64 || (a.rows != 0 && a.cols == 0) {
        return Err(LaunchError::InvalidWork("invalid softmax gradient extent"));
    }
    Ok(len)
}
#[clumsy_compute::kernel(plan)]
pub fn plan(a: &Args, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(admit(a)?, 256, 4, context)
}

/// # Safety
/// Inputs cover the dense extents in Args, output covers rows*cols exclusive
/// elements and is disjoint from inputs. All owners remain live through execution.
#[inline(always)]
pub unsafe fn map(a: &Args) {
    let cols = a.cols as usize;
    if cols == 0 {
        return;
    }
    RawTensor::new(a.output, Contiguous::new((a.rows * a.cols) as usize)).generate(
        #[inline(always)]
        |at| {
            // The composed product was stored in F32 before subtraction. Plain
            // arithmetic retains that round; algebraic hooks could contract it.
            let product = a.values.get(at) * a.dot.get(at / cols);
            a.terms.get(at) - product
        },
    );
}

#[clumsy_compute::kernel(launch=plan, admit=admit)]
/// # Safety
/// See map's dense, disjoint finalization contract.
pub unsafe fn clumsy_softmax_backward_bf16_f32_output(a: Args) {
    map(&a);
}
