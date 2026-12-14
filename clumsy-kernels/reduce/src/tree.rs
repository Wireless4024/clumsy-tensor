//! Shared-memory stages of a workgroup reduction. The caller owns partial layout,
//! operand order, the shuffle tail and any final broadcast.
use clumsy_compute::{
    subgroup::DEFAULT_LANES,
    workgroup::{
        self,
        Workgroup,
    },
};

pub(crate) enum Barrier {
    Before,
    After,
}

impl Barrier {
    /// Halve the peer distance after each stage, stopping below `last`.
    /// A tree with no stages does not synchronize.
    /// # Safety
    /// All work items must agree on the distances and reach every barrier.
    /// The stage exchanges only shared-memory state across workers.
    #[inline(always)]
    pub(crate) unsafe fn descending(self, mut distance: u32, last: u32, mut stage: impl FnMut(u32)) {
        while distance != 0 && distance >= last {
            if matches!(self, Self::Before) {
                workgroup::shared_barrier();
            }
            stage(distance);
            if matches!(self, Self::After) {
                workgroup::shared_barrier();
            }
            distance /= 2;
        }
    }
}

pub(crate) enum ReceivingSubgroups {
    First,
    Every,
}

impl ReceivingSubgroups {
    /// Store one partial per active subgroup, synchronize, then load the partials
    /// into the first or every active subgroup. Unused lanes receive the caller's identity.
    /// # Safety
    /// The `active` prefix must cover complete logical subgroups and their partials
    /// must fit in one subgroup. The entire workgroup must reach the barrier, even
    /// when the shader launches more invocations. `store` and `load` share scratch.
    #[inline(always)]
    pub(crate) unsafe fn exchange<S: Copy, const WIDTH: usize>(
        self,
        workers: &mut Workgroup<S, WIDTH>,
        active: usize,
        store: impl Fn(usize, &S),
        mut load: impl FnMut(&mut S, Option<usize>),
    ) {
        workers.phase::<WIDTH>(
            #[inline(always)]
            |work_item, state| {
                if work_item.index.is_multiple_of(DEFAULT_LANES as u32) {
                    store((work_item.index / DEFAULT_LANES as u32) as usize, state);
                }
            },
        );
        workgroup::shared_barrier();
        workers.phase::<WIDTH>(
            #[inline(always)]
            |work_item, state| {
                let slot = match self {
                    Self::First => work_item.index,
                    Self::Every => work_item.index % DEFAULT_LANES as u32,
                } as usize;
                load(state, (slot < active / DEFAULT_LANES).then_some(slot));
            },
        );
    }
}
