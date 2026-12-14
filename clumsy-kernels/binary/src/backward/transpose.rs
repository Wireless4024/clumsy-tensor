//! Coalesced multiplication contributions from two column-major source views.
use super::MulBackwardKernel;
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    TypedKernel,
    memory::{
        Global,
        LaunchShared,
        Memory,
        MemoryValue,
        ReadWrite,
        RelativeOffset::Elements32,
    },
    workgroup,
};

const TILE: usize = 32;
const WORKGROUP_SIZE: u32 = 256;
const SHARED: usize = TILE * (TILE + 1);
#[cfg(clumsy_host)]
const WORKGROUPS_PER_UNIT: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Args<S, G, D> {
    pub seed: Global<G>,
    pub saved: Global<S>,
    pub output: Global<D, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
    pub seed_pitch: u64,
    pub saved_pitch: u64,
    pub mode: u32,
}

pub trait TransposeMulKernel<S: MemoryValue, G: MemoryValue>: MulBackwardKernel<S, G> {
    const TRANSPOSE: TypedKernel<Args<S, G, Self>>;
}

/// Both source views have logical strides [1, pitch]. Independent padding
/// between source columns is allowed. Native dispatch also checks parallel work.
#[cfg(clumsy_host)]
pub fn admitted(rows: usize, cols: usize, seed_pitch: usize, saved_pitch: usize) -> bool {
    rows >= TILE && cols >= TILE && seed_pitch >= rows && saved_pitch >= rows
}

/// Enough complete tiles to fill the planner's normal grid. Underfilled work
/// keeps the scalar path, avoiding the shared exchange and its two barriers.
/// Partial tiles do not count toward this throughput admission.
#[cfg(clumsy_host)]
pub fn parallel_work(rows: usize, cols: usize, compute_units: usize) -> bool {
    compute_units != 0
        && compute_units
            .checked_mul(WORKGROUPS_PER_UNIT as usize)
            .zip((rows / TILE).checked_mul(cols / TILE))
            .is_some_and(|(budget, tiles)| tiles >= budget)
}

#[clumsy_compute::kernel(plan)]
pub fn plan<S, G, D>(args: &Args<S, G, D>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.mode > 1 {
        return Err(LaunchError::InvalidWork(
            "multiplication backward write mode must be 0 or 1",
        ));
    }
    let len = args
        .rows
        .checked_mul(args.cols)
        .ok_or(LaunchError::ArithmeticOverflow)?;
    if len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let seed_span = (args.cols - 1)
        .checked_mul(args.seed_pitch)
        .and_then(|v| v.checked_add(args.rows))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let saved_span = (args.cols - 1)
        .checked_mul(args.saved_pitch)
        .and_then(|v| v.checked_add(args.rows))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    if args.seed_pitch < args.rows
        || args.saved_pitch < args.rows
        || seed_span > (isize::MAX as usize / size_of::<G>()) as u64
        || saved_span > (isize::MAX as usize / size_of::<S>()) as u64
        || len > (isize::MAX as usize / size_of::<D>()) as u64
    {
        return Err(LaunchError::InvalidWork("invalid transposed multiplication extents"));
    }
    let jobs = args
        .rows
        .div_ceil(TILE as u64)
        .checked_mul(args.cols.div_ceil(TILE as u64))
        .and_then(|v| v.checked_mul(WORKGROUP_SIZE as u64))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let mut decision = LaunchPlan::linear(jobs, WORKGROUP_SIZE, WORKGROUPS_PER_UNIT, context)?;
    if let LaunchDecision::Run(plan) = &mut decision {
        if plan.config.workgroup_size != [WORKGROUP_SIZE, 1, 1] {
            return Err(LaunchError::InvalidGeometry(
                "transposed multiplication requires 256 work items",
            ));
        }
        plan.config.dynamic_shared_bytes = SHARED * size_of::<D>();
        context.validate(&plan.config)?;
    }
    Ok(decision)
}

/// # Safety
/// Both sources have logical shape [rows, cols], strides [1, their pitch], and
/// readable spans fitting isize in their own element widths. Source views may
/// overlap each other. Output is disjoint dense, exclusively writable D storage;
/// Add requires initialized output. Mode is 0 (Overwrite) or 1 (Add). Native
/// execution uses plan's 256 work items and shared storage. One CPU caller emulates
/// the complete cooperative domain. Every consumed shared cell has one producer;
/// all workers participate in both barriers, including partial edge tiles.
#[inline(always)]
pub unsafe fn map<S: MemoryValue, G: MemoryValue, D: MulBackwardKernel<S, G>>(args: &Args<S, G, D>) {
    clumsy_compute::device_assert!(args.mode <= 1, "mul_transpose_mode");
    if args.rows == 0 || args.cols == 0 {
        return;
    }
    if args.mode == 0 {
        unsafe { map_mode::<S, G, D, false>(args) };
    } else {
        unsafe { map_mode::<S, G, D, true>(args) };
    }
}

#[inline(always)]
unsafe fn map_mode<S: MemoryValue, G: MemoryValue, D: MulBackwardKernel<S, G>, const ADD: bool>(args: &Args<S, G, D>) {
    let rows = args.rows as usize;
    let cols = args.cols as usize;
    let tiles = cols.div_ceil(TILE);
    let jobs = rows.div_ceil(TILE) * tiles;
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let (mut job, step) = (
        clumsy_compute::execution::workgroup_id_x() as usize,
        clumsy_compute::execution::num_workgroups_x() as usize,
    );
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let (mut job, step) = (0usize, 1usize);
    LaunchShared::<D>::first(SHARED).with_scratch::<SHARED>(|tile| {
        while job < jobs {
            let row_start = job / tiles * TILE;
            let col_start = job % tiles * TILE;
            workgroup::WorkItemDomain::Full(WORKGROUP_SIZE).for_each_item(
                #[inline(always)]
                |local_id| {
                    let x = local_id % TILE as u32;
                    let y = local_id / TILE as u32;
                    for k in 0..4 {
                        let column = y + k * 8;
                        let row = row_start + x as usize;
                        let col = col_start + column as usize;
                        if row < rows && col < cols {
                            let contribution = D::product(
                                args.seed.get(row + col * args.seed_pitch as usize),
                                args.saved.get(row + col * args.saved_pitch as usize),
                            );
                            // Store the already rounded destination contribution,
                            // so the exchange cannot delay its dtype boundary.
                            tile.set(Elements32(column * (TILE as u32 + 1) + x), contribution);
                        }
                    }
                },
            );
            workgroup::shared_barrier();
            workgroup::WorkItemDomain::Full(WORKGROUP_SIZE).for_each_item(
                #[inline(always)]
                |local_id| {
                    let x = local_id % TILE as u32;
                    let y = local_id / TILE as u32;
                    for k in 0..4 {
                        let local_row = y + k * 8;
                        let row = row_start + local_row as usize;
                        let col = col_start + x as usize;
                        if row < rows && col < cols {
                            let at = row * cols + col;
                            let contribution = tile.get(Elements32(x * (TILE as u32 + 1) + local_row));
                            let value = if ADD {
                                D::add(args.output.get(at), contribution)
                            } else {
                                contribution
                            };
                            args.output.set(at, value);
                        }
                    }
                },
            );
            workgroup::shared_barrier();
            job += step;
        }
    });
}

macro_rules! entries {
    ($saved:ty, $grad:ty, $destination:ty, $name:ident, $selection:ident) => {
        #[clumsy_compute::kernel(launch=plan,selection=$selection)]
        /// # Safety
        /// map's source views, output, write mode and cooperative launch contract.
        pub unsafe fn $name(args: Args<$saved, $grad, $destination>) {
            unsafe {
                map(&args);
            }
        }
        impl TransposeMulKernel<$saved, $grad> for $destination {
            const TRANSPOSE: TypedKernel<Args<$saved, $grad, Self>> = $name::TYPED;
        }
    };
}
entries!(f32, f32, f32, clumsy_mul_backward_f32_transpose, clumsy_mul_f32);
entries!(f64, f64, f64, clumsy_mul_backward_f64_transpose, clumsy_mul_f64);
entries!(
    clumsy_compute::BF16,
    clumsy_compute::BF16,
    clumsy_compute::BF16,
    clumsy_mul_backward_bf16_transpose,
    clumsy_mul_bf16
);
entries!(
    clumsy_compute::BF16,
    f32,
    f32,
    clumsy_mul_backward_bf16_f32_transpose,
    clumsy_mul_bf16
);
entries!(
    clumsy_compute::BF16,
    f32,
    clumsy_compute::BF16,
    clumsy_mul_backward_bf16_f32_bf16_transpose,
    clumsy_mul_bf16
);
