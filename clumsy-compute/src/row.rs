//! Subgroup-cooperative indexed rows. CPU calls evaluate the same lane partition
//! and tree through SubgroupValue; no allocation, workspace or extra launch is used.
//! A row need not be contiguous: the caller owns its indexed load expression.
use crate::launch::{
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use crate::{
    execution,
    subgroup::{
        DEFAULT_LANES,
        ShuffleValue,
        SubgroupValue,
    },
};

pub use crate::subgroup::SubgroupValue as Value;

/// A complete workgroup at either supported native width. The hardware subgroup size
/// is only a grid-sizing hint: the body uses the compiled width and grid stride.
pub fn plan(rows: u64, context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    if rows == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let lanes = gpu.lanes()?;
    if gpu.compute_unit_count == 0 {
        return Err(LaunchError::InvalidGeometry(
            "row reduction requires nonzero compute unit count",
        ));
    }
    let grid = rows
        .div_ceil(128 / u64::from(lanes.get()))
        .min(u64::from(gpu.compute_unit_count) * 4)
        .min(u64::from(gpu.max_grid(0, 128)));
    let config = LaunchConfig {
        workgroup_count: [grid as u32, 1, 1],
        workgroup_size: [128, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: rows,
    }))
}

/// One indexed extent owned by a complete subgroup. Constructed only by each_row.
#[derive(Clone, Copy)]
pub struct Row {
    cols: usize,
}

// A zero stride in storage can make the logical extent as large as usize::MAX.
// Check the remaining distance before stepping past the last striped element.
#[inline(always)]
fn stripe(mut at: usize, end: usize, step: usize, mut visit: impl FnMut(usize)) {
    while at < end {
        visit(at);
        if end - at <= step {
            break;
        }
        at += step;
    }
}

#[test]
fn stripe_stops_before_the_next_lane_step_wraps() {
    let mut visits = 0;
    stripe(usize::MAX - DEFAULT_LANES - 1, usize::MAX, DEFAULT_LANES, |at| {
        assert!(at >= usize::MAX - DEFAULT_LANES - 1);
        visits += 1;
    });
    assert_eq!(visits, 2);
}

/// Visit disjoint rows, one subgroup per row; on CPU visit every row once.
/// Prepare the row callback once per GPU work item with an assigned row, or once
/// per nonempty CPU invocation. Invariant loads belong in prepare; workers with
/// no assigned row invoke neither prepare nor the returned callback.
/// # Safety
/// GPU launches are one-dimensional with complete DEFAULT_LANES subgroups.
/// AMD artifacts must use the matching native wave mode (the default is 64).
/// Shader entries require a 32x1x1 workgroup: one logical subgroup owns each row,
/// so every invocation reaches that row's collectives in the same order.
/// All lanes of each row execute prepare, body and their collectives convergently.
/// Their lane-local callbacks must not contain collectives or cross-lane dependencies.
#[inline(always)]
pub unsafe fn each_row<B: FnMut(usize, Row)>(rows: usize, cols: usize, prepare: impl FnOnce() -> B) {
    #[cfg(clumsy_spirv)]
    let (index, stride) = shader_rows();
    #[cfg(not(clumsy_spirv))]
    let (index, stride) = if cfg!(any(clumsy_cuda, clumsy_hip)) {
        (
            execution::global_id_x() / DEFAULT_LANES,
            execution::global_size_x() / DEFAULT_LANES,
        )
    } else {
        (0, 1)
    };
    if index >= rows {
        return;
    }
    let mut body = prepare();
    stripe(index, rows, stride, |index| body(index, Row { cols }));
}

#[cfg(clumsy_spirv)]
#[inline(always)]
fn shader_rows() -> (usize, usize) {
    // Portable subgroup collectives rendezvous the whole workgroup. One subgroup per
    // workgroup makes row tails and loop exits uniform at every such barrier.
    // The shader builder folds these fixed extents or rejects the marker.
    if execution::workgroup_size_x() != 32 || execution::workgroup_size_y() != 1 || execution::workgroup_size_z() != 1 {
        crate::spirv::unsupported_workgroup();
    }
    (
        execution::workgroup_id_x() as usize,
        execution::num_workgroups_x() as usize,
    )
}

impl Row {
    /// Restrict traversal to a prefix, preserving lane ownership and the
    /// collective tree. Requests beyond the current extent keep the whole row.
    #[must_use]
    #[inline(always)]
    pub fn prefix(self, cols: usize) -> Self {
        Self {
            cols: self.cols.min(cols),
        }
    }

    /// Fold striped columns locally, then combine using a fixed butterfly tree.
    /// Identity must be neutral; combine must be associative/commutative in the
    /// intended arithmetic. Floating sums have tree rounding, not serial rounding.
    /// Empty extents return identity without invoking element.
    /// # Safety
    /// Every lane of this row participates with full-domain context values.
    /// Element/combine are lane-local and must not rely on another lane's stores.
    #[inline(always)]
    pub unsafe fn reduce<C: Copy, T: ShuffleValue>(
        &self,
        context: Value<C>,
        identity: T,
        element: impl Fn(usize, C) -> T,
        combine: impl Fn(T, T) -> T,
    ) -> Value<T> {
        let partial = self.fold(
            context,
            identity,
            #[inline(always)]
            |sum, col, context| combine(sum, element(col, context)),
        );
        unsafe { self.combine(partial, combine) }
    }

    /// Lane-local accumulation, permitting multiple statistics in one input
    /// pass. Combine each resulting scalar through combine before cross-lane use.
    #[inline(always)]
    pub fn fold<C: Copy, T: Copy>(
        &self,
        context: Value<C>,
        identity: T,
        accumulate: impl Fn(T, usize, C) -> T,
    ) -> Value<T> {
        let lanes = SubgroupValue::<u32>::lanes();
        context.zip(
            lanes,
            #[inline(always)]
            |context, lane| {
                let mut result = identity;
                stripe(lane as usize, self.cols, DEFAULT_LANES, |col| {
                    result = accumulate(result, col, context);
                });
                result
            },
        )
    }

    /// Sum lane-local folds with the row's fixed butterfly tree.
    /// This preserves the callback's accumulation order within each lane before
    /// cross-lane addition. Empty extents return zero.
    /// # Safety
    /// Every lane of this row participates with full-domain context values.
    /// The callback must be lane-local and must not rely on another lane's stores.
    #[inline(always)]
    pub unsafe fn fold_sum<C: Copy>(&self, context: Value<C>, accumulate: impl Fn(f32, usize, C) -> f32) -> Value<f32> {
        let partial = self.fold(context, 0.0, accumulate);
        unsafe {
            self.combine(
                partial,
                #[inline(always)]
                |a, b| a + b,
            )
        }
    }

    /// Broadcast a fixed-tree combination of the lane-local partials.
    /// # Safety
    /// Same participation and combine requirements as reduce.
    #[inline(always)]
    pub unsafe fn combine<T: ShuffleValue>(&self, partial: Value<T>, combine: impl Fn(T, T) -> T) -> Value<T> {
        let members = Value::full_mask();
        unsafe {
            partial.fold_shuffle_xor::<{ DEFAULT_LANES as u32 }>(
                members,
                1,
                #[inline(always)]
                |offset| {
                    if offset < DEFAULT_LANES as u32 / 2 {
                        offset * 2
                    } else {
                        0
                    }
                },
                combine,
            )
        }
    }

    /// Combine with the same tree as combine, retaining only lane zero.
    /// Other lanes are inactive in the result and must not be read or broadcast.
    /// # Safety
    /// Same full-subgroup participation and combine requirements as reduce.
    #[inline(always)]
    pub unsafe fn combine_first<T: ShuffleValue>(&self, partial: Value<T>, combine: impl Fn(T, T) -> T) -> Value<T> {
        #[cfg(clumsy_hip)]
        {
            unsafe { partial.fold_first(combine) }
        }
        #[cfg(not(clumsy_hip))]
        {
            unsafe { self.combine(partial, combine) }.restrict(Value::from_fn(|lane| lane == 0))
        }
    }

    /// Visit every column once, with that lane's context. Each lane subsequently
    /// revisits its own columns, so a same-row read of its own writes needs no barrier.
    #[inline(always)]
    pub fn for_each<C: Copy>(&self, context: Value<C>, mut element: impl FnMut(usize, C)) {
        context.for_each(
            #[inline(always)]
            |lane, context| {
                stripe(lane as usize, self.cols, DEFAULT_LANES, |col| element(col, context));
            },
        );
    }
}
