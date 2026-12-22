//! Numeric equality masks for first-order F32 row extrema gradients.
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

/// Original strided source and saved row values; output is dense [rows, cols].
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Args {
    pub source: Global<f32>,
    pub values: Global<f32>,
    pub output: Global<f32, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
    pub source_row_stride: u64,
    pub source_col_stride: u64,
    pub value_row_stride: u64,
}
#[clumsy_compute::kernel(plan)]
fn admit(a: &Args) -> Result<u64, LaunchError> {
    let len = a.rows.checked_mul(a.cols).ok_or(LaunchError::ArithmeticOverflow)?;
    if len > (isize::MAX as usize / size_of::<f32>()) as u64 {
        return Err(LaunchError::InvalidWork("invalid extrema mask extent"));
    }
    Ok(len)
}
#[clumsy_compute::kernel(plan)]
pub fn plan(a: &Args, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(admit(a)?, 256, 4, context)
}
/// # Safety
/// The source and saved values cover the strided logical extents. Output owns
/// rows*cols disjoint writable elements. All offsets fit usize and their
/// allocations; all owners remain live. Empty work performs no reads.
#[inline(always)]
pub unsafe fn map(a: &Args) {
    let cols = a.cols as usize;
    if cols == 0 {
        return;
    }
    RawTensor::new(a.output, Contiguous::new((a.rows * a.cols) as usize)).generate(
        #[inline(always)]
        |at| {
            let row = at / cols;
            let col = at % cols;
            let x = a
                .source
                .get(row * a.source_row_stride as usize + col * a.source_col_stride as usize);
            let y = a.values.get(row * a.value_row_stride as usize);
            // Numeric equality includes both zero signs; NaNs never select.
            if x == y { 1f32 } else { 0f32 }
        },
    );
}
#[clumsy_compute::kernel(launch = plan, admit = admit)]
/// # Safety
/// See map's strided-input and dense-output contract.
pub unsafe fn clumsy_extreme_mask_rows_f32(a: Args) {
    map(&a);
}
