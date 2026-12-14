//! Coalesced clamp contributions from four column-major source views.
use super::ClampBackwardKernel;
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
    pub input: Global<S>,
    pub min: Global<S>,
    pub max: Global<S>,
    pub output: Global<D, ReadWrite>,
    pub rows: u64,
    pub cols: u64,
    /// Seed, input, lower and upper column strides, independently specified.
    pub pitches: [u64; 4],
    pub mode: u32,
    pub parent: u32,
}

pub trait TransposeClampKernel<S: MemoryValue, G: MemoryValue>: ClampBackwardKernel<S, G> {
    const TRANSPOSE: TypedKernel<Args<S, G, Self>>;
}

/// Every source has logical strides [1, its own pitch].
#[cfg(clumsy_host)]
pub fn admitted(rows: usize, cols: usize, pitches: [usize; 4]) -> bool {
    rows >= TILE && cols >= TILE && pitches.into_iter().all(|pitch| pitch >= rows)
}

/// Fill the normal four-workgroup-per-unit grid with complete tiles and keep at
/// least three quarters of padded tile cells live. Sparse edge tiles still pay
/// for both cooperative phases, so their excess work stays on the scalar path.
#[cfg(clumsy_host)]
pub fn parallel_work(rows: usize, cols: usize, compute_units: usize) -> bool {
    compute_units != 0
        && rows
            .checked_mul(cols)
            .and_then(|live| live.checked_mul(4))
            .zip(
                rows.div_ceil(TILE)
                    .checked_mul(cols.div_ceil(TILE))
                    .and_then(|tiles| tiles.checked_mul(TILE * TILE * 3)),
            )
            .is_some_and(|(live, padded)| live >= padded)
        && compute_units
            .checked_mul(WORKGROUPS_PER_UNIT as usize)
            .zip((rows / TILE).checked_mul(cols / TILE))
            .is_some_and(|(budget, tiles)| tiles >= budget)
}

#[clumsy_compute::kernel(plan)]
pub fn plan<S, G, D>(args: &Args<S, G, D>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.mode > 1 || args.parent > 2 {
        return Err(LaunchError::InvalidWork("invalid transposed clamp mode or parent"));
    }
    let len = args
        .rows
        .checked_mul(args.cols)
        .ok_or(LaunchError::ArithmeticOverflow)?;
    if len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    for (pitch, width) in args
        .pitches
        .into_iter()
        .zip([size_of::<G>(), size_of::<S>(), size_of::<S>(), size_of::<S>()])
    {
        let span = (args.cols - 1)
            .checked_mul(pitch)
            .and_then(|v| v.checked_add(args.rows))
            .ok_or(LaunchError::ArithmeticOverflow)?;
        if pitch < args.rows || span > (isize::MAX as usize / width) as u64 {
            return Err(LaunchError::InvalidWork("invalid transposed clamp source span"));
        }
    }
    if len > (isize::MAX as usize / size_of::<D>()) as u64 {
        return Err(LaunchError::InvalidWork("invalid transposed clamp destination span"));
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
            return Err(LaunchError::InvalidGeometry("transposed clamp requires 256 work items"));
        }
        plan.config.dynamic_shared_bytes = SHARED * size_of::<D>();
        context.validate(&plan.config)?;
    }
    Ok(decision)
}

/// # Safety
/// Four readable sources have the same [rows, cols] shape and strides
/// [1, their pitch], with independent origins already applied. All spans fit
/// isize in their own element widths. Sources may alias each other. Output
/// is disjoint dense exclusive D storage; Add requires initialized values.
/// Mode is 0 or 1 and parent is 0, 1 or 2. Native execution uses the plan's
/// 256 work items and shared storage; a CPU caller owns the full cooperative domain.
/// Every consumed shared cell has one producer, and all workers participate in
/// both barriers, including partial tiles and reuse across grid-stride jobs.
#[inline(always)]
pub unsafe fn map<S: MemoryValue, G: MemoryValue, D: ClampBackwardKernel<S, G>>(args: &Args<S, G, D>) {
    clumsy_compute::device_assert!(args.mode <= 1, "clamp_transpose_mode");
    clumsy_compute::device_assert!(args.parent <= 2, "clamp_transpose_parent");
    if args.rows == 0 || args.cols == 0 {
        return;
    }
    match args.parent {
        0 => unsafe { mode::<S, G, D, 0>(args) },
        1 => unsafe { mode::<S, G, D, 1>(args) },
        _ => unsafe { mode::<S, G, D, 2>(args) },
    }
}

#[inline(always)]
unsafe fn mode<S: MemoryValue, G: MemoryValue, D: ClampBackwardKernel<S, G>, const PARENT: u8>(args: &Args<S, G, D>) {
    if args.mode == 0 {
        unsafe { traverse::<S, G, D, PARENT, false>(args) };
    } else {
        unsafe { traverse::<S, G, D, PARENT, true>(args) };
    }
}

#[inline(always)]
unsafe fn traverse<S: MemoryValue, G: MemoryValue, D: ClampBackwardKernel<S, G>, const PARENT: u8, const ADD: bool>(
    args: &Args<S, G, D>,
) {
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
                        let row = row_start + x as usize;
                        let column = y + k * 8;
                        let col = col_start + column as usize;
                        if row < rows && col < cols {
                            let [seed, input, min, max] = args.pitches.map(|pitch| row + col * pitch as usize);
                            let contribution =
                                if D::selected::<PARENT>(args.input.get(input), args.min.get(min), args.max.get(max)) {
                                    D::contribution(args.seed.get(seed))
                                } else {
                                    D::ZERO
                                };
                            // Exchange a destination-typed contribution so its
                            // conversion remains before the old-output addition.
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
        /// map's source views, output, mode, parent and launch contract.
        pub unsafe fn $name(args: Args<$saved, $grad, $destination>) {
            unsafe {
                map(&args);
            }
        }
        impl TransposeClampKernel<$saved, $grad> for $destination {
            const TRANSPOSE: TypedKernel<Args<$saved, $grad, Self>> = $name::TYPED;
        }
    };
}
entries!(
    f32,
    f32,
    f32,
    clumsy_clamp_tensor_backward_f32_transpose,
    clumsy_clamp_tensor_f32
);
entries!(
    f64,
    f64,
    f64,
    clumsy_clamp_tensor_backward_f64_transpose,
    clumsy_clamp_tensor_f64
);
entries!(
    clumsy_compute::BF16,
    clumsy_compute::BF16,
    clumsy_compute::BF16,
    clumsy_clamp_tensor_backward_bf16_transpose,
    clumsy_clamp_tensor_bf16
);
entries!(
    clumsy_compute::BF16,
    f32,
    f32,
    clumsy_clamp_tensor_backward_bf16_f32_transpose,
    clumsy_clamp_tensor_bf16
);
entries!(
    clumsy_compute::BF16,
    f32,
    clumsy_compute::BF16,
    clumsy_clamp_tensor_backward_bf16_f32_bf16_transpose,
    clumsy_clamp_tensor_bf16
);
