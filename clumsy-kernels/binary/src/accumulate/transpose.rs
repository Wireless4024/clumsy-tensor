//! Coalesced source reads and destination updates for column-major source views.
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
    ops::{
        Add,
        BinaryOp,
    },
    workgroup,
};

const TILE: usize = 32;
const WORKGROUP_SIZE: u32 = 256;
const SHARED: usize = TILE * (TILE + 1);

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Args<T> {
    pub source: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
    pub source_pitch: u64,
}

pub trait TransposeKernel: MemoryValue {
    const TRANSPOSE: TypedKernel<Args<Self>>;
}

/// Two complete tile axes amortize the shared-memory exchange. Shorter axes use
/// the ordinary strided worker; padding between source columns is permitted.
#[cfg(clumsy_host)]
pub fn admitted(rows: usize, cols: usize, source_pitch: usize) -> bool {
    rows >= TILE && cols >= TILE && source_pitch >= rows
}

#[clumsy_compute::kernel(plan)]
pub fn plan<T>(args: &Args<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let len = args
        .rows
        .checked_mul(args.cols)
        .ok_or(LaunchError::ArithmeticOverflow)?;
    if len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let source_span = (args.cols - 1)
        .checked_mul(args.source_pitch)
        .and_then(|v| v.checked_add(args.rows))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    if args.source_pitch < args.rows || len.max(source_span) > (isize::MAX as usize / size_of::<T>()) as u64 {
        return Err(LaunchError::InvalidWork("invalid transposed accumulation extents"));
    }
    let jobs = args
        .rows
        .div_ceil(TILE as u64)
        .checked_mul(args.cols.div_ceil(TILE as u64))
        .and_then(|v| v.checked_mul(WORKGROUP_SIZE as u64))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let mut decision = LaunchPlan::linear(jobs, WORKGROUP_SIZE, 4, context)?;
    if let LaunchDecision::Run(plan) = &mut decision {
        if plan.config.workgroup_size != [WORKGROUP_SIZE, 1, 1] {
            return Err(LaunchError::InvalidGeometry(
                "transpose accumulation requires 256 work items",
            ));
        }
        plan.config.dynamic_shared_bytes = SHARED * size_of::<T>();
        context.validate(&plan.config)?;
    }
    Ok(decision)
}

/// # Safety
/// Source and output are disjoint initialized allocations of matching T. The
/// source's logical strides are [1, source_pitch], with source_pitch >= rows;
/// output is dense [rows, cols]. All extents and byte arithmetic fit isize.
/// Native execution uses plan's 256 work items and shared storage. One CPU caller
/// emulates the complete cooperative domain. Every phase includes all workers;
/// only valid cells are loaded, and every consumed shared cell was initialized.
#[inline(always)]
pub unsafe fn map<T: MemoryValue>(args: &Args<T>)
where
    Add: BinaryOp<T, Output = T>,
{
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
    LaunchShared::<T>::first(SHARED).with_scratch::<SHARED>(|tile| {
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
                            tile.set(
                                Elements32(column * (TILE as u32 + 1) + x),
                                args.source.get(row + col * args.source_pitch as usize),
                            );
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
                            let value = Add.scalar(
                                args.output.get(at),
                                tile.get(Elements32(x * (TILE as u32 + 1) + local_row)),
                            );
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
    ($ty:ty,$name:ident,$selection:ident) => {
        #[clumsy_compute::kernel(launch=plan,selection=$selection)]
        /// # Safety
        /// map's disjoint transposed-source, initialized destination and cooperative launch contract.
        pub unsafe fn $name(args: Args<$ty>) {
            unsafe {
                map(&args);
            }
        }
        impl TransposeKernel for $ty {
            const TRANSPOSE: TypedKernel<Args<Self>> = $name::TYPED;
        }
    };
}
entries!(clumsy_compute::BF16, clumsy_add_assign_bf16_transpose, clumsy_add_bf16);
entries!(f32, clumsy_add_assign_f32_transpose, clumsy_add_f32);
entries!(f64, clumsy_add_assign_f64_transpose, clumsy_add_f64);
