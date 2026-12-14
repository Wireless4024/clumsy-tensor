//! In-place work-item state across workgroup-wide phases for CPU, CUDA, HIP and shaders.
#[cfg(not(clumsy_host))]
use crate::execution;
use crate::subgroup::{
    DEFAULT_LANES,
    ShuffleValue,
    SubgroupValue,
};

// The CPU keeps WIDTH worker states. With an allocator they live on the heap, so
// a large state times a 1024-item workgroup is never a stack value that an
// unoptimized frame copies for each by-value move of the construction; without
// one the inline array is the only option.
#[cfg(all(clumsy_host, feature = "alloc"))]
type ItemStates<S, const WIDTH: usize> = alloc::boxed::Box<[S; WIDTH]>;
#[cfg(all(clumsy_host, not(feature = "alloc")))]
type ItemStates<S, const WIDTH: usize> = [S; WIDTH];

#[cfg(clumsy_host)]
#[inline(always)]
fn item_states<S: Copy, const WIDTH: usize>(state: S) -> ItemStates<S, WIDTH> {
    cfg_if::cfg_if! {
        if #[cfg(feature = "alloc")] {
            // Fill the heap buffer directly; a `[state; WIDTH]` temporary would
            // place the whole workgroup on the stack before the move.
            match alloc::vec![state; WIDTH].into_boxed_slice().try_into() {
                Ok(states) => states,
                Err(_) => unreachable!("a workgroup holds exactly WIDTH states"),
            }
        } else {
            [state; WIDTH]
        }
    }
}

/// Local coordinates of one work-item in a [`Workgroup`] phase.
pub struct WorkItem {
    /// Row-major index within the workgroup, not a global work-item index.
    pub index: u32,
    pub x: u32,
    pub y: u32,
}
/// Persistent per-item state. A phase mutates each active work-item's `S` in place.
/// A device keeps only the caller's state; CPU retains the complete workgroup, on the
/// heap when the `alloc` feature is enabled and inline otherwise.
/// Workgroup barriers belong between phases. This is not a launch-argument type.
/// Native callers must launch at most WIDTH work-items. X describes the logical
/// row width on CPU and shaders; CUDA/HIP coordinates follow their launch.
///
/// # Shader entries
/// A workgroup holds the invocations its shader was built with, whatever the
/// active count, so the workers are the first `active` invocations in
/// row-major order and the workgroup must hold at least that many. The others
/// run no phase and hold no value in a collective, yet walk every collective
/// and barrier with their workgroup, as the
/// [workgroup rule](crate::subgroup::SubgroupValue#shader-entries) requires.
/// A phase receives coordinates [stated to be below](crate::memory::bounded)
/// `WIDTH`, so an index into workgroup memory computed from them needs no
/// bound of its own.
pub struct Workgroup<S: Copy, const WIDTH: usize> {
    #[cfg(not(clumsy_host))]
    state: S,
    #[cfg(clumsy_host)]
    states: ItemStates<S, WIDTH>,
    active: usize,
    /// Whether the calling invocation is one of the workers.
    #[cfg(clumsy_spirv)]
    member: bool,
}
impl<S: Copy, const WIDTH: usize> Workgroup<S, WIDTH> {
    #[inline(always)]
    pub fn new(state: S) -> Self {
        // A shader's workgroup is fixed when it is built, and a worker's
        // index counts its X by Y extent. In one that holds fewer than the
        // workers some would never run, so the build refuses it.
        #[cfg(clumsy_spirv)]
        if WIDTH as u64 > u64::from(execution::workgroup_size_x()) * u64::from(execution::workgroup_size_y()) {
            crate::spirv::unsupported_workers();
        }
        Self::with_active(state, WIDTH)
    }
    /// Use the same active work-item count as the native launch, including partial subgroups.
    /// The largest active workgroup-local index must fit in `u32`.
    #[inline(always)]
    pub fn with_active(state: S, active: usize) -> Self {
        debug_assert!(active > 0 && active <= WIDTH);
        #[cfg(clumsy_host)]
        assert!(
            active.saturating_sub(1) <= u32::MAX as usize,
            "work-item index exceeds u32"
        );
        Self {
            #[cfg(not(clumsy_host))]
            state,
            #[cfg(clumsy_host)]
            states: item_states(state),
            active,
            #[cfg(clumsy_spirv)]
            member: (linear_index() as usize) < active,
        }
    }
    #[inline(always)]
    pub fn phase<const X: usize>(&mut self, body: impl FnMut(WorkItem, &mut S)) {
        self.phase_2d(X, body);
    }
    /// Visit workers by their linear index in a one- or two-dimensional workgroup.
    /// CPU phases visit the active prefix in order, independent of row width.
    #[inline(always)]
    pub fn phase_linear(&mut self, mut body: impl FnMut(u32, &mut S)) {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        body(
            execution::local_id_x() + execution::local_id_y() * execution::workgroup_size_x(),
            &mut self.state,
        );
        #[cfg(clumsy_spirv)]
        if self.member {
            body(worker_coordinate::<WIDTH>(linear_index()), &mut self.state);
        }
        #[cfg(clumsy_host)]
        for (index, state) in self.states[..self.active].iter_mut().enumerate() {
            body(index as u32, state);
        }
    }
    /// A runtime logical row width for CPU and shader phases. This lets a
    /// one-dimensional shader workgroup execute the same two-dimensional tile.
    /// Width must be nonzero and match the CUDA/HIP workgroup's X dimension.
    #[inline(always)]
    pub fn phase_2d(&mut self, width: usize, mut body: impl FnMut(WorkItem, &mut S)) {
        debug_assert!(width > 0);
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        {
            let x = execution::local_id_x();
            let (index, y) = if width == WIDTH {
                (x, 0)
            } else {
                let y = execution::local_id_y();
                (x + y * execution::workgroup_size_x(), y)
            };
            body(WorkItem { index, x, y }, &mut self.state);
        }
        #[cfg(clumsy_spirv)]
        if self.member {
            let index = worker_coordinate::<WIDTH>(linear_index());
            body(
                WorkItem {
                    index,
                    x: worker_coordinate::<WIDTH>(index % width as u32),
                    y: worker_coordinate::<WIDTH>(index / width as u32),
                },
                &mut self.state,
            );
        }
        #[cfg(clumsy_host)]
        self.phase_linear(|index, state| {
            body(
                WorkItem {
                    index,
                    x: (index as usize % width) as u32,
                    y: (index as usize / width) as u32,
                },
                state,
            );
        });
    }
    /// Limit work through `self` to the first subgroup for the whole callback.
    /// Requires a one-dimensional workgroup with at least one complete subgroup.
    /// On CUDA/HIP only that subgroup runs `body`. In a shader every invocation
    /// runs it so the entire workgroup still reaches each collective and barrier.
    #[inline(always)]
    pub fn first_subgroup(&mut self, mut body: impl FnMut(&mut Self)) {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        if execution::local_id_x() < DEFAULT_LANES as u32 {
            body(self);
        }
        #[cfg(clumsy_spirv)]
        {
            let member = self.member;
            self.member = member && execution::local_id_x() < DEFAULT_LANES as u32;
            body(self);
            self.member = member;
        }
        #[cfg(clumsy_host)]
        {
            let active = self.active;
            self.active = DEFAULT_LANES;
            body(self);
            self.active = active;
        }
    }
    /// Peer reads are snapshotted before any CPU worker is updated.
    /// # Safety
    /// All active native subgroups must be complete and execute convergently.
    #[inline(always)]
    pub unsafe fn down<T: ShuffleValue>(
        &mut self,
        distance: u32,
        read: impl Fn(&S) -> T,
        mut write: impl FnMut(&mut S, T),
    ) {
        let members = SubgroupValue::full_mask();
        let offset = SubgroupValue::<u32>::splat(distance);
        #[cfg(clumsy_spirv)]
        let (members, offset) = (members.restrict(self.workers()), offset.restrict(self.workers()));
        self.subgroup(
            read,
            #[inline(always)]
            |values| values.shuffle_down::<{ DEFAULT_LANES as u32 }>(members, offset),
            |state, value| write(state, value),
        );
    }
    /// Shuffle down a power-of-two workgroup, including a workgroup smaller than one subgroup.
    /// Out-of-range segment peers retain their own value, just as native shfl.down.
    /// # Safety
    /// The active count is a power of two and all active work-items execute convergently.
    #[inline(always)]
    pub unsafe fn down_pow2<T: ShuffleValue>(
        &mut self,
        distance: u32,
        read: impl Fn(&S) -> T,
        write: impl FnMut(&mut S, T),
    ) {
        if self.active >= DEFAULT_LANES {
            self.down(distance, read, write);
            return;
        }
        match self.active {
            1 => self.down_segment::<T, 1>(distance, read, write),
            2 => self.down_segment::<T, 2>(distance, read, write),
            4 => self.down_segment::<T, 4>(distance, read, write),
            8 => self.down_segment::<T, 8>(distance, read, write),
            // A shader has no trap to give the counts the contract excludes,
            // and its subgroup holds no more than 32 lanes.
            #[cfg(clumsy_spirv)]
            _ => self.down_segment::<T, 16>(distance, read, write),
            #[cfg(not(clumsy_spirv))]
            16 => self.down_segment::<T, 16>(distance, read, write),
            #[cfg(not(clumsy_spirv))]
            32 => self.down_segment::<T, 32>(distance, read, write),
            #[cfg(not(clumsy_spirv))]
            _ => unreachable!("power-of-two workgroup required"),
        }
    }
    #[inline(always)]
    unsafe fn down_segment<T: ShuffleValue, const W: u32>(
        &mut self,
        distance: u32,
        read: impl Fn(&S) -> T,
        mut write: impl FnMut(&mut S, T),
    ) {
        let mask = SubgroupValue::<T>::FULL_MASK >> (DEFAULT_LANES as u32 - W);
        #[cfg(not(clumsy_host))]
        let values = SubgroupValue::<T>::from_mask(mask, |_| read(&self.state));
        #[cfg(clumsy_host)]
        let values = SubgroupValue::<T>::from_mask(mask, |lane| read(&self.states[lane as usize]));
        let (members, offset) = (
            SubgroupValue::from_mask(mask, |_| mask),
            SubgroupValue::from_mask(mask, |_| distance),
        );
        // The same lanes of a later subgroup are no workers of this workgroup.
        #[cfg(clumsy_spirv)]
        let (values, members, offset) = (
            values.restrict(self.workers()),
            members.restrict(self.workers()),
            offset.restrict(self.workers()),
        );
        let peers = values.shuffle_down::<W>(members, offset);
        #[cfg(not(clumsy_host))]
        peers.for_each(|_, value| write(&mut self.state, value));
        #[cfg(clumsy_host)]
        peers.for_each(|lane, value| write(&mut self.states[lane as usize], value));
    }
    /// # Safety
    /// All active native subgroups must be complete and execute convergently.
    /// The callback must obey the collective primitives' participation contracts.
    #[inline(always)]
    pub unsafe fn subgroup<T: ShuffleValue>(
        &mut self,
        read: impl Fn(&S) -> T,
        mut body: impl FnMut(SubgroupValue<T>) -> SubgroupValue<T>,
        mut write: impl FnMut(&mut S, T),
    ) {
        #[cfg(any(clumsy_cuda, clumsy_hip))]
        {
            body(SubgroupValue::<T>::splat(read(&self.state))).for_each(
                #[inline(always)]
                |_, value| write(&mut self.state, value),
            );
        }
        #[cfg(clumsy_spirv)]
        {
            body(SubgroupValue::<T>::splat(read(&self.state)).restrict(self.workers())).for_each(
                #[inline(always)]
                |_, value| write(&mut self.state, value),
            );
        }
        #[cfg(clumsy_host)]
        for base in (0..self.active).step_by(DEFAULT_LANES) {
            let values = SubgroupValue::from_fn(|lane| read(&self.states[base + lane as usize]));
            body(values).for_each(
                #[inline(always)]
                |lane, value| write(&mut self.states[base + lane as usize], value),
            );
        }
    }
}

/// The calling invocation's row-major index in its workgroup.
#[cfg(clumsy_spirv)]
#[inline(always)]
fn linear_index() -> u32 {
    execution::local_id_x() + execution::local_id_y() * execution::workgroup_size_x()
}

/// A worker's coordinate with its bound stated. A worker's row-major index is
/// below the active count, which is at most `WIDTH`, and neither of its axis
/// coordinates exceeds that index. Carry this optional bound through the
/// membership test and later optimization; valid workgroup accesses do not
/// require the hint.
#[cfg(clumsy_spirv)]
#[inline(always)]
fn worker_coordinate<const WIDTH: usize>(coordinate: u32) -> u32 {
    crate::memory::bounded(coordinate as usize, WIDTH) as u32
}

#[cfg(clumsy_spirv)]
impl<S: Copy, const WIDTH: usize> Workgroup<S, WIDTH> {
    /// The workers as a collective's executing lanes.
    #[inline(always)]
    fn workers(&self) -> SubgroupValue<bool> {
        SubgroupValue::splat(self.member)
    }
}

#[cfg(all(test, clumsy_host))]
mod tests {
    use super::Workgroup;

    #[test]
    fn phases_use_workgroup_local_u32_indices() {
        let mut workers = Workgroup::<_, 8>::with_active(0u32, 6);
        workers.phase_linear(|index, state| *state = index);
        let mut visited = 0u32;
        workers.phase_2d(4, |item, state| {
            assert_eq!((item.index, item.x, item.y), (visited, visited % 4, visited / 4));
            assert_eq!(*state, visited);
            visited += 1;
        });
        assert_eq!(visited, 6);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    #[should_panic(expected = "work-item index exceeds u32")]
    fn rejects_unrepresentable_work_item_index() {
        let _ = Workgroup::<(), { u32::MAX as usize + 2 }>::new(());
    }
}
