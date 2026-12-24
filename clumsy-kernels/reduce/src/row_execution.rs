//! Row traversal and phased workgroup reductions over subgroups and their partials.
#[cfg(clumsy_host)]
use clumsy_compute::launch::LaunchError;
#[cfg(clumsy_host)]
pub(crate) use clumsy_compute::row::plan;
pub(crate) use clumsy_compute::row::{
    Row,
    Value,
    each_row,
};

/// `each_row` uses one logical subgroup per shader workgroup. Capped grids
/// stride over the remaining rows; column adjoints exchange the two axes.
#[clumsy_compute::kernel(plan)]
pub(crate) fn admit(rows: u64, cols: u64) -> Result<u64, LaunchError> {
    if rows.checked_mul(cols).is_none_or(|n| n > i32::MAX as u64) || (rows != 0 && cols == 0) {
        return Err(LaunchError::InvalidWork("invalid shader row extent"));
    }
    Ok(rows * 32)
}

pub(crate) mod phased {
    #[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))]
    use clumsy_compute::execution;
    use clumsy_compute::subgroup::{
        ShuffleValue,
        SubgroupValue,
    };
    pub(crate) use clumsy_compute::workgroup::Workgroup;
    /// Reduce each active logical subgroup, then reduce the leaders' partials.
    /// # Safety
    /// `active` must match the workers' prefix of complete subgroups in this
    /// one-dimensional workgroup. On shaders every invocation must reach the
    /// collectives and barriers, including those outside the active prefix.
    #[inline(always)]
    pub(crate) unsafe fn reduce<S: Copy, const WIDTH: usize, T: clumsy_compute::memory::MemoryValue + ShuffleValue>(
        workers: &mut Workgroup<S, WIDTH>,
        active: usize,
        identity: T,
        read: impl Fn(&S) -> T,
        combine: impl Fn(T, T) -> T,
        mut write: impl FnMut(&mut S, T),
    ) {
        use clumsy_compute::{
            memory::Memory,
            subgroup::DEFAULT_LANES,
            workgroup,
        };
        const {
            assert!(WIDTH <= 1024);
        }
        debug_assert!(active >= DEFAULT_LANES && active <= WIDTH && active.is_multiple_of(DEFAULT_LANES));
        let members = SubgroupValue::full_mask();
        let fold = #[inline(always)]
        |values: SubgroupValue<T>| {
            values
                .fold_shuffle_down::<{ DEFAULT_LANES as u32 }>(
                    members,
                    DEFAULT_LANES as u32 / 2,
                    |offset| offset / 2,
                    &combine,
                )
                .shuffle::<{ DEFAULT_LANES as u32 }>(members, SubgroupValue::splat(0))
        };
        workers.subgroup(&read, &fold, &mut write);
        with_scratch::<T, 32>(
            #[inline(always)]
            |partials| {
                crate::tree::ReceivingSubgroups::Every.exchange(
                    workers,
                    active,
                    #[inline(always)]
                    |slot, state| partials.set(slot, read(state)),
                    #[inline(always)]
                    |state, slot| write(state, slot.map_or(identity, |i| partials.get(i))),
                );
                workers.subgroup(&read, &fold, &mut write);
                workgroup::shared_barrier();
            },
        );
    }
    /// # Safety
    /// Every invocation of the workgroup calls with the same row count and follows
    /// the callback's collective phases. Shader workgroups reuse scratch between rows.
    #[inline(always)]
    pub(crate) unsafe fn each_workgroup(rows: usize, mut body: impl FnMut(usize)) {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        {
            let _ = rows;
            body(execution::workgroup_id_x() as usize);
        }
        #[cfg(clumsy_spirv)]
        each_shader_workgroup(rows, &mut body);
        #[cfg(clumsy_host)]
        for row in 0..rows {
            body(row);
        }
    }
    /// One row group per workgroup in an X-major grid, excluding its rounded-up tail.
    /// # Safety
    /// The complete workgroup participates with one row count, as in [`each_workgroup`].
    #[inline(always)]
    pub(crate) unsafe fn each_grid_workgroup(rows: usize, mut body: impl FnMut(usize)) {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        {
            let mut workgroup_id = execution::workgroup_id_x() as usize;
            let (y, z) = (
                execution::workgroup_id_y() as usize,
                execution::workgroup_id_z() as usize,
            );
            // Ordinary 1-D launches need no dispatch-packet grid-size divisions.
            if y != 0 || z != 0 {
                workgroup_id +=
                    execution::num_workgroups_x() as usize * (y + execution::num_workgroups_y() as usize * z);
            }
            if workgroup_id < rows {
                body(workgroup_id);
            }
        }
        #[cfg(clumsy_spirv)]
        each_shader_workgroup(rows, &mut body);
        #[cfg(clumsy_host)]
        for workgroup_id in 0..rows {
            body(workgroup_id);
        }
    }
    /// Flatten a nonempty grid of output groups and partitions on a shader.
    /// The partial allocation bounds the product. All invocations finish a
    /// partition before reusing its workgroup storage.
    #[cfg(clumsy_spirv)]
    #[inline(always)]
    pub(crate) unsafe fn each_partition(groups: usize, parts: usize, mut body: impl FnMut(usize, usize)) {
        if groups != 0 {
            each_shader_workgroup(
                groups * parts,
                #[inline(always)]
                |index| body(index % groups, index / groups),
            );
        }
    }
    /// A capped shader grid owns disjoint residue classes of rows. Exact-row
    /// native callbacks may still be reading shared state at return, so all
    /// workgroup invocations finish that row before its scratch is reused.
    #[cfg(clumsy_spirv)]
    #[inline(always)]
    unsafe fn each_shader_workgroup(rows: usize, mut body: impl FnMut(usize)) {
        each_strided_workgroup(
            rows,
            #[inline(always)]
            |row| {
                body(row);
                clumsy_compute::workgroup::shared_barrier();
            },
        );
    }
    #[inline(always)]
    pub(crate) fn each_strided_workgroup(rows: usize, mut body: impl FnMut(usize)) {
        #[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))]
        {
            let mut row = execution::workgroup_id_x() as usize;
            while row < rows {
                body(row);
                row += execution::num_workgroups_x() as usize;
            }
        }
        #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
        for row in 0..rows {
            body(row);
        }
    }
    // Keep one declaration site shared by the row phases; its uses never overlap.
    #[inline(always)]
    pub(crate) unsafe fn with_scratch<T, const COUNT: usize>(
        body: impl FnOnce(clumsy_compute::memory::WorkgroupScratch<T>),
    ) {
        clumsy_compute::with_workgroup_scratch!(|scratch: [T; COUNT]| { body(scratch) });
    }
}
