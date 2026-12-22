//! Unit-lower F32 triangular systems with workgroup-local RHS state.
#[cfg(not(clumsy_spirv))]
use clumsy_compute::memory::LaunchShared;
use clumsy_compute::{
    FusedMulAdd,
    execution,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
    workgroup::{
        self,
        Workgroup,
    },
};

const FINE_WORKGROUP_SIZE: usize = 256;
const FINE_COLUMNS: usize = 8;
const WIDE_WORKGROUP_SIZE: usize = 128;
const WIDE_COLUMNS: usize = 32;
const TILE: usize = 8;
// Bound the streamed coefficient panel to 8 KiB and the widest RHS band to 32 KiB.
const MATRIX_BYTES: usize = 8 * 1024;
const MAX_LOCAL_ROWS: usize = MATRIX_BYTES / (TILE * core::mem::size_of::<f32>());

/// Dense row-major A `[batches,rows,rows]`, B/output `[batches,rows,cols]`.
/// Only the strictly lower triangle of A is read; its diagonal is implicitly one.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct SolveLowerUnitArgs {
    pub a: Global<f32>,
    pub b: Global<f32>,
    pub output: Global<f32, ReadWrite>,
    pub batches: u64,
    pub rows: u64,
    pub cols: u64,
}
#[clumsy_compute::kernel(plan)]
fn plan(
    args: &SolveLowerUnitArgs,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::{
        LaunchDecision,
        LaunchError,
        LaunchPlan,
    };
    if args.batches == 0 || args.rows == 0 || args.cols == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if args.rows > MAX_LOCAL_ROWS as u64 {
        let work = args
            .batches
            .checked_mul(args.cols)
            .ok_or(LaunchError::ArithmeticOverflow)?;
        return LaunchPlan::linear(work, 256, 4, context);
    }
    let fine_jobs = args
        .batches
        .checked_mul(args.cols.div_ceil(FINE_COLUMNS as u64))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    // Fine bands fill their first trailing phase and fit the distribution grid.
    // Bulk work retains more resident independent solves and less A replication.
    let fine = args.rows >= (TILE + FINE_WORKGROUP_SIZE / FINE_COLUMNS) as u64
        && fine_jobs <= u64::from(context.gpu.compute_unit_count)
        && context.gpu.max_work_items_per_workgroup >= FINE_WORKGROUP_SIZE as u32
        && context.gpu.max_workgroup_size[0] >= FINE_WORKGROUP_SIZE as u32
        && context.function.max_work_items_per_workgroup >= FINE_WORKGROUP_SIZE as u32;
    let (workgroup_size, columns) = if fine {
        (FINE_WORKGROUP_SIZE, FINE_COLUMNS)
    } else {
        (WIDE_WORKGROUP_SIZE, WIDE_COLUMNS)
    };
    let jobs = args
        .batches
        .checked_mul(args.cols.div_ceil(columns as u64))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let work = jobs
        .checked_mul(workgroup_size as u64)
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let workgroups = jobs.min(u64::from(context.gpu.max_grid(0, workgroup_size as u32))) as u32;
    let shared = LaunchShared::<f32>::first(args.rows as usize * (columns + TILE)).end();
    LaunchPlan::fixed_workgroup(work, workgroups, workgroup_size as u32, shared, context)
}
#[clumsy_compute::kernel(plan)]
fn admit(args: &SolveLowerUnitArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
    if args.batches == 0 || args.rows == 0 || args.cols == 0 {
        return Ok(0);
    }
    let values = args
        .batches
        .checked_mul(args.rows)
        .and_then(|n| n.checked_mul(args.rows.max(args.cols)));
    if values.is_none_or(|n| n > i32::MAX as u64) {
        return Err(clumsy_compute::launch::LaunchError::InvalidWork(
            "shader solve requires fewer than 2^31 values per matrix buffer",
        ));
    }
    // The shader uses only the fine band or independent columns, never the wide band.
    if args.rows > MAX_LOCAL_ROWS as u64 {
        Ok(args.batches * args.cols)
    } else {
        Ok(args.batches * args.cols.div_ceil(FINE_COLUMNS as u64) * FINE_WORKGROUP_SIZE as u64)
    }
}
/// Eight-row blocked forward substitution, shared by CPU/CUDA/HIP.
/// Diagonal tiles use FMA substitution; each trailing update subtracts one
/// FMA-accumulated tile product, matching the reference's rounding boundaries.
/// # Safety
/// A and B cover their initialized extents; output is exclusive and disjoint.
/// All extent products fit usize. Each workgroup owns disjoint RHS columns.
/// For at most 256 rows, native launches use unit Y/Z axes with either
/// 256 work items/eight columns or 128 work items/32 columns per workgroup. Shared memory
/// covers `rows * (columns + 8)` F32 values. Larger systems use
/// independent per-lane columns and do not require shared memory.
/// Shaders use the fine workgroup and reserve its maximum 16 KiB statically.
#[clumsy_compute::kernel(launch=plan, admit=admit, shader_workgroup=[FINE_WORKGROUP_SIZE as u32,1,1])]
pub unsafe fn clumsy_solve_lower_unit_f32(args: SolveLowerUnitArgs) {
    if args.batches == 0 || args.rows == 0 || args.cols as usize == 0 {
        return;
    }
    if args.rows > MAX_LOCAL_ROWS as u64 {
        solve_columns(args);
        return;
    }
    if execution::workgroup_size_x() == FINE_WORKGROUP_SIZE as u32 || cfg!(not(any(clumsy_cuda, clumsy_hip))) {
        solve_band::<FINE_WORKGROUP_SIZE, FINE_COLUMNS>(args);
    } else {
        solve_band::<WIDE_WORKGROUP_SIZE, WIDE_COLUMNS>(args);
    }
}

#[inline(always)]
unsafe fn solve_band<const WORKGROUP_SIZE: usize, const COLUMNS: usize>(args: SolveLowerUnitArgs) {
    let rows = args.rows as usize;
    let cols = args.cols as usize;
    let column_tiles = cols.div_ceil(COLUMNS);
    let jobs = args.batches as usize * column_tiles;
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let rhs = LaunchShared::<f32>::first(rows * (COLUMNS + TILE)).view();
    #[cfg(clumsy_spirv)]
    clumsy_compute::shared_memory!(rhs: [f32; MAX_LOCAL_ROWS * (FINE_COLUMNS + TILE)]);
    #[cfg(clumsy_host)]
    let mut storage = clumsy_compute::memory::CpuScratch::<f32, { MAX_LOCAL_ROWS * (WIDE_COLUMNS + TILE) }>::uninit();
    #[cfg(clumsy_host)]
    let rhs = storage.view_mut();
    let matrix_tile = rhs.offset_elements(rows * COLUMNS);
    let mut workers = Workgroup::<(), WORKGROUP_SIZE>::new(());
    let mut job = execution::workgroup_id_x() as usize;
    let stride = execution::num_workgroups_x() as usize;
    while job < jobs {
        let batch = job / column_tiles;
        let first_col = job % column_tiles * COLUMNS;
        let a = args.a.offset_elements(batch * rows * rows);
        let b = args.b.offset_elements(batch * rows * cols);
        let output = args.output.offset_elements(batch * rows * cols);
        workers.phase::<WORKGROUP_SIZE>(
            #[inline(always)]
            |work_item, _| {
                let index = work_item.index as usize;
                let lane = index % COLUMNS;
                let col = first_col + lane;
                if col < cols {
                    let mut row = index / COLUMNS;
                    while row < rows {
                        rhs.set(row * COLUMNS + lane, b.get(row * cols + col));
                        row += WORKGROUP_SIZE / COLUMNS;
                    }
                }
            },
        );
        let mut start = 0;
        while start < rows {
            let end = (start + TILE).min(rows);
            workers.phase::<WORKGROUP_SIZE>(
                #[inline(always)]
                |work_item, _| {
                    let mut at = work_item.index as usize;
                    while at < (rows - start) * TILE {
                        let row = start + at / TILE;
                        let inner = at % TILE;
                        if start + inner < row {
                            matrix_tile.set(row * TILE + inner, a.get(row * rows + start + inner));
                        }
                        at += WORKGROUP_SIZE;
                    }
                },
            );
            workgroup::shared_barrier();
            workers.phase::<WORKGROUP_SIZE>(
                #[inline(always)]
                |work_item, _| {
                    let index = work_item.index as usize;
                    let col = first_col + index;
                    if index < COLUMNS && col < cols {
                        let mut solved = [0.0; TILE];
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                        for local_row in 0..TILE {
                            let row = start + local_row;
                            if row < end {
                                let mut value = rhs.get(row * COLUMNS + index);
                                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                                for inner in 0..TILE {
                                    if inner < local_row {
                                        value = FusedMulAdd::mul_add(
                                            -matrix_tile.get(row * TILE + inner),
                                            solved[inner],
                                            value,
                                        );
                                    }
                                }
                                solved[local_row] = value;
                                rhs.set(row * COLUMNS + index, value);
                            }
                        }
                    }
                },
            );
            workgroup::shared_barrier();
            if end < rows {
                workers.phase::<WORKGROUP_SIZE>(
                    #[inline(always)]
                    |work_item, _| {
                        let index = work_item.index as usize;
                        let lane = index % COLUMNS;
                        let col = first_col + lane;
                        let mut row = end + index / COLUMNS;
                        if col < cols && row < rows {
                            let solved: [f32; TILE] =
                                core::array::from_fn(|inner| rhs.get((start + inner) * COLUMNS + lane));
                            while row < rows {
                                let mut product = 0.0;
                                for (inner, &value) in solved.iter().enumerate() {
                                    product = FusedMulAdd::mul_add(matrix_tile.get(row * TILE + inner), value, product);
                                }
                                let at = row * COLUMNS + lane;
                                rhs.set(at, rhs.get(at) - product);
                                row += WORKGROUP_SIZE / COLUMNS;
                            }
                        }
                    },
                );
                workgroup::shared_barrier();
            }
            start = end;
        }
        workers.phase::<WORKGROUP_SIZE>(
            #[inline(always)]
            |work_item, _| {
                let index = work_item.index as usize;
                let lane = index % COLUMNS;
                let col = first_col + lane;
                if col < cols {
                    let mut row = index / COLUMNS;
                    while row < rows {
                        output.set(row * cols + col, rhs.get(row * COLUMNS + lane));
                        row += WORKGROUP_SIZE / COLUMNS;
                    }
                }
            },
        );
        // Publication and the next initialization have identical cell owners.
        // The next A-panel barrier protects subsequent cross-worker reads.
        job += stride;
    }
}

#[inline(always)]
unsafe fn solve_columns(args: SolveLowerUnitArgs) {
    let rows = args.rows as usize;
    let cols = args.cols as usize;
    let mut job = execution::global_id_x();
    while job < (args.batches as usize) * cols {
        let batch = job / cols;
        let col = job % cols;
        let a = args.a.offset_elements(batch * rows * rows);
        let b = args.b.offset_elements(batch * rows * cols);
        let output = args.output.offset_elements(batch * rows * cols);
        for row in 0..rows {
            output.set(row * cols + col, b.get(row * cols + col));
        }
        let mut start = 0;
        while start < rows {
            let end = (start + 8).min(rows);
            // Fixed tile indices let each solved value stay in a scalar register.
            let mut solved = [0.0; 8];
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
            for local_row in 0..8 {
                let row = start + local_row;
                if row < end {
                    let mut value = output.get(row * cols + col);
                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                    for inner in 0..8 {
                        if inner < local_row {
                            value = FusedMulAdd::mul_add(-a.get(row * rows + start + inner), solved[inner], value);
                        }
                    }
                    solved[local_row] = value;
                    output.set(row * cols + col, value);
                }
            }
            if end < rows {
                // A tile with trailing rows is full. Its solved values stay
                // unchanged while every later row consumes them.
                for row in end..rows {
                    let mut product = 0.;
                    for (inner, &value) in solved.iter().enumerate() {
                        product = FusedMulAdd::mul_add(a.get(row * rows + start + inner), value, product);
                    }
                    let at = row * cols + col;
                    output.set(at, output.get(at) - product);
                }
            }
            start = end;
        }
        job += execution::global_size_x();
    }
}
