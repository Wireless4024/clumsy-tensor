//! BF16 softmax backward using the materialized F32 row reduction's exact tree.
use crate::column_sum::{
    SubgroupInput,
    subgroup_input_with,
};
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
    subgroup::SubgroupValue,
};

/// Stored BF16 probabilities, dense BF16 seeds and BF16 output.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct SoftmaxArgs {
    pub values: Global<BF16>,
    pub grad: Global<BF16>,
    pub output: Global<BF16, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
}

const ROW_HEIGHT: usize = 4;

#[cfg(clumsy_host)]
fn row_plan(rows: u64, cols: u64, context: &LaunchContext<'_>) -> PlanResult {
    if rows == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if cols < 128 {
        return Err(LaunchError::InvalidWork("BF16 fused rows require at least 128 columns"));
    }
    context.gpu.lanes()?;
    // Four logical32 rows spread the producer scans across more workgroups than the
    // materialized reducer's sixteen rows. Each row keeps the exact same tree.
    let workgroup_size = 32 * ROW_HEIGHT as u32;
    // A shape admitted with sixteen rows per workgroup can exceed the grid limit
    // with four. The worker's grid stride covers the remaining rows.
    let workgroups = rows
        .div_ceil(ROW_HEIGHT as u64)
        .min(u64::from(context.gpu.max_grid(0, workgroup_size))) as u32;
    let work = rows.checked_mul(cols).ok_or(LaunchError::ArithmeticOverflow)?;
    LaunchPlan::fixed_workgroup(work, workgroups, workgroup_size, 0, context)
}

#[clumsy_compute::kernel(plan)]
pub fn softmax_plan(a: &SoftmaxArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    row_plan(a.rows, a.cols, context)
}
#[inline(always)]
unsafe fn reduce(
    rows: usize,
    cols: usize,
    term: impl Fn(usize, usize) -> f32,
    finish: impl Fn(usize, SubgroupValue<f32>),
) {
    subgroup_input_with(
        SubgroupInput {
            rows: cols,
            columns: rows,
            row_stride: 1,
            height: ROW_HEIGHT,
        },
        // Fresh F32 term storage is aligned; operand pointer alignment does not
        // choose its accumulation order. Packet readers only use scalar loads.
        #[inline(always)]
        |row| (row * cols % 4) as u32,
        &term,
        #[inline(always)]
        |row, col| {
            [
                term(row, col),
                term(row, col + 1),
                term(row, col + 2),
                term(row, col + 3),
            ]
        },
        finish,
    );
}

/// # Safety
/// Values, seeds and disjoint exclusive output cover rows*cols dense elements.
/// Nonempty rows have at least 128 columns. All extents and products fit usize
/// and their allocations. GPU launches use softmax_plan's complete subgroups.
#[inline(always)]
unsafe fn softmax(a: &SoftmaxArgs) {
    let (rows, cols) = (a.rows as usize, a.cols as usize);
    let term = #[inline(always)]
    |row, col| {
        let at = row * cols + col;
        BF16::from_f32(a.values.get(at).to_f32() * a.grad.get(at).to_f32()).to_f32()
    };
    reduce(
        rows,
        cols,
        term,
        #[inline(always)]
        |first, dot| {
            let dot = dot.shuffle::<32>(SubgroupValue::full_mask(), SubgroupValue::splat(0));
            dot.for_each(
                #[inline(always)]
                |lane, dot| {
                    let row = first + (lane / 32) as usize;
                    if row < rows {
                        let mut col = (lane % 32) as usize;
                        while col < cols {
                            let at = row * cols + col;
                            // Preserve the rounded product and ordered subtraction.
                            a.output
                                .set(at, BF16::from_f32(term(row, col) - a.values.get(at).to_f32() * dot));
                            col += 32;
                        }
                    }
                },
            );
        },
    );
}

#[clumsy_compute::kernel(launch=softmax_plan, shader_workgroup=[32 * ROW_HEIGHT as u32,1,1])]
/// # Safety
/// See softmax's dense stored-probability contract.
pub unsafe fn clumsy_softmax_backward_bf16(a: SoftmaxArgs) {
    softmax(&a);
}
