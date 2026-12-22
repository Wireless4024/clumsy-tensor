//! ATen extrema and Candle affine-scan adaptations; see ../../THIRD_PARTY_NOTICES.md.
//! Four in-place work-item accumulators, input/output vectors, descending workgroup
//! trees, and the ordered fold of partials use the same CPU/CUDA/HIP body.
use crate::arguments::ExtremeArgs;
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    IeeeFloat,
    Simd128,
    VectorElement,
    execution,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    subgroup::{
        DEFAULT_LANES,
        ShuffleValue,
    },
    workgroup::{
        self,
        Workgroup,
    },
};

const WIDTH: usize = 512;
const SIMPLE_WIDTH: usize = 1024;

#[clumsy_compute::kernel(plan)]
pub fn value_plan<T, const V: usize>(args: &ExtremeArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan::<T, V>(args, context, size_of::<T>())
}
#[clumsy_compute::kernel(plan)]
pub fn index_plan<T, const V: usize>(args: &ExtremeArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan::<T, V>(args, context, size_of::<Indexed<T>>())
}
#[clumsy_compute::kernel(plan)]
pub fn simple_index_plan<T>(args: &ExtremeArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.output_vec != 1
        || args.reduced_rank != 1
        || args.parts != 1
        || args.final_pass != 0
        || args.len == 0
        || args.reduced_len == 0
        || u64::from(args.groups) != args.len
        || args.workgroup_size_y != 1
        || !args.workgroup_size_x.is_power_of_two()
        || args.workgroup_size_x as usize > SIMPLE_WIDTH
    {
        return Err(LaunchError::InvalidWork(
            "simple arg extrema require one affine axis and one workgroup per output",
        ));
    }
    let config = LaunchConfig {
        workgroup_count: [args.groups, 1, 1],
        workgroup_size: [args.workgroup_size_x, 1, 1],
        dynamic_shared_bytes: args.workgroup_size_x as usize * size_of::<Indexed<T>>(),
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: args.len,
    }))
}
#[clumsy_compute::kernel(plan)]
fn check_tile<T, const V: usize>(args: &ExtremeArgs<T>) -> Result<(), LaunchError> {
    if !args.workgroup_size_x.is_power_of_two()
        || !args.workgroup_size_y.is_power_of_two()
        || !matches!(V, 1 | 2 | 4)
        || args.output_vec != V as u32
        || u64::from(args.workgroup_size_x) * u64::from(args.workgroup_size_y) > (WIDTH / V) as u64
        || args.parts == 0
        || args.groups == 0
        || args.reduce_x > 1
        || args.reduce_y > 1
        || args.input_vec > 1
        || args.final_pass > 1
        || (args.final_pass != 0 && args.parts == 1)
        || (args.parts > 1 && args.reduce_y == 0)
    {
        return Err(LaunchError::InvalidWork(
            "extrema require power-of-two workgroups, bounded vector storage and nonempty partitions",
        ));
    }
    Ok(())
}

/// One logical tile per group. Shaders run the active X/Y prefix of a
/// fixed-width workgroup and stride over tiles when the grid is capped.
#[clumsy_compute::kernel(plan)]
pub(crate) fn admit<T, const V: usize>(args: &ExtremeArgs<T>) -> Result<u64, LaunchError> {
    check_tile::<T, V>(args)?;
    if args.len == 0
        || args.reduced_len == 0
        || args
            .len
            .checked_mul(args.reduced_len)
            .is_none_or(|n| n > i32::MAX as u64)
        || args.reduced_rank > args.rank
        || args.parts != 1
    {
        return Err(LaunchError::InvalidWork(
            "shader extrema require one pass over fewer than 2^31 nonempty values",
        ));
    }
    Ok(u64::from(args.groups) * (WIDTH / V) as u64)
}

#[clumsy_compute::kernel(plan)]
fn plan<T, const V: usize>(args: &ExtremeArgs<T>, context: &LaunchContext<'_>, accumulator_bytes: usize) -> PlanResult {
    let gpu = context.gpu;
    if args.len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if args.reduced_len == 0 {
        return LaunchPlan::linear(args.len, 256, 4, context);
    }
    check_tile::<T, V>(args)?;
    let shared = shared_len(args, gpu.lanes()?.get() as usize) * accumulator_bytes;
    let config = LaunchConfig {
        workgroup_count: [args.groups, if args.final_pass != 0 { 1 } else { args.parts }, 1],
        workgroup_size: [args.workgroup_size_x, args.workgroup_size_y, 1],
        dynamic_shared_bytes: shared,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: args.len,
    }))
}

#[cfg(not(clumsy_spirv))]
#[inline(always)]
fn shared_len<T>(args: &ExtremeArgs<T>, subgroup_size: usize) -> usize {
    if args.reduce_y == 0 && (args.reduce_x == 0 || args.workgroup_size_x as usize <= subgroup_size) {
        0
    } else {
        args.workgroup_size_x as usize * args.workgroup_size_y as usize * args.output_vec as usize
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Indexed<T, const STRICT: bool = true> {
    value: T,
    index: u64,
}
// The register pair also defines each scratch slot's stride and alignment.
// Scratch IO transfers its fields separately; padding is never transported.
#[derive(Clone, Copy)]
struct State<T: Copy, A: Copy, const V: usize> {
    values: [[A; V]; 4],
    peer: T,
}

trait Accumulator<T: IeeeFloat + MemoryValue + PartialOrd + ShuffleValue>: Copy {
    fn identity(maximum: bool) -> Self;
    fn reduce(&mut self, value: T, index: u64, maximum: bool);
    fn combine(&mut self, other: Self, maximum: bool);
    unsafe fn store(self, output: Global<u8, ReadWrite>, index: usize);
    unsafe fn load_scratch(scratch: &impl Memory<Self>, index: usize) -> Self;
    unsafe fn store_scratch(self, scratch: &impl Memory<Self, Access = ReadWrite>, index: usize);
    unsafe fn down<const V: usize>(
        workgroup: &mut Workgroup<State<T, Self, V>, WIDTH>,
        item: usize,
        distance: u32,
        maximum: bool,
    );
}
impl<T: IeeeFloat + MemoryValue + PartialOrd + ShuffleValue> Accumulator<T> for T {
    #[inline(always)]
    fn identity(maximum: bool) -> Self {
        if maximum { T::NEG_INFINITY } else { T::INFINITY }
    }
    #[inline(always)]
    fn reduce(&mut self, value: T, _: u64, maximum: bool) {
        self.combine(value, maximum);
    }
    #[inline(always)]
    fn combine(&mut self, other: Self, maximum: bool) {
        // ATen's value-only functor carries no index, including for ties/NaNs.
        if !(self.is_nan() || if maximum { *self > other } else { *self < other }) {
            *self = other;
        }
    }
    #[inline(always)]
    unsafe fn store(self, output: Global<u8, ReadWrite>, index: usize) {
        output.cast::<T>().set(index, self);
    }
    #[inline(always)]
    unsafe fn load_scratch(scratch: &impl Memory<Self>, index: usize) -> Self {
        scratch.get(index)
    }
    #[inline(always)]
    unsafe fn store_scratch(self, scratch: &impl Memory<Self, Access = ReadWrite>, index: usize) {
        scratch.set(index, self);
    }
    #[inline(always)]
    unsafe fn down<const V: usize>(
        workgroup: &mut Workgroup<State<T, Self, V>, WIDTH>,
        item: usize,
        distance: u32,
        maximum: bool,
    ) {
        workgroup.down_pow2(
            distance,
            |s| s.values[0][item],
            |s, other| s.values[0][item].combine(other, maximum),
        );
    }
}
impl<T: IeeeFloat + MemoryValue + PartialOrd + ShuffleValue, const STRICT: bool> Accumulator<T> for Indexed<T, STRICT> {
    #[inline(always)]
    fn identity(maximum: bool) -> Self {
        Self {
            value: T::identity(maximum),
            index: 0,
        }
    }
    #[inline(always)]
    fn reduce(&mut self, value: T, index: u64, maximum: bool) {
        self.combine(Self { value, index }, maximum);
    }
    #[inline(always)]
    fn combine(&mut self, other: Self, maximum: bool) {
        if !STRICT {
            if if maximum {
                other.value > self.value
            } else {
                other.value < self.value
            } {
                *self = other;
            }
            return;
        }
        let keep = if self.value.is_nan() {
            !other.value.is_nan() || self.index < other.index
        } else if self.value == other.value {
            self.index < other.index
        } else if maximum {
            self.value > other.value
        } else {
            self.value < other.value
        };
        if !keep {
            *self = other;
        }
    }
    #[inline(always)]
    unsafe fn store(self, output: Global<u8, ReadWrite>, index: usize) {
        output.cast::<u32>().set(index, self.index as u32);
    }
    #[inline(always)]
    unsafe fn load_scratch(scratch: &impl Memory<Self>, index: usize) -> Self {
        let slot = scratch.offset_elements(index);
        Self {
            value: slot.cast::<T>().get(0),
            index: slot
                .cast::<u8>()
                .offset_elements(core::mem::offset_of!(Self, index))
                .cast::<u64>()
                .get(0),
        }
    }
    #[inline(always)]
    unsafe fn store_scratch(self, scratch: &impl Memory<Self, Access = ReadWrite>, index: usize) {
        let slot = scratch.offset_elements(index);
        slot.cast::<T>().set(0, self.value);
        slot.cast::<u8>()
            .offset_elements(core::mem::offset_of!(Self, index))
            .cast::<u64>()
            .set(0, self.index);
    }
    #[inline(always)]
    unsafe fn down<const V: usize>(
        workgroup: &mut Workgroup<State<T, Self, V>, WIDTH>,
        item: usize,
        distance: u32,
        maximum: bool,
    ) {
        workgroup.down_pow2(distance, |s| s.values[0][item].value, |s, other| s.peer = other);
        workgroup.down_pow2(
            distance,
            |s| s.values[0][item].index,
            |s, index| s.values[0][item].combine(Self { value: s.peer, index }, maximum),
        );
    }
}

/// Physical input offset and logical position within one reduced/retained group.
#[inline(always)]
unsafe fn offset<T>(args: &ExtremeArgs<T>, mut index: usize, start: u32, end: u32) -> (usize, usize) {
    let rank = args.rank as usize;
    let mut physical = 0;
    let mut logical = 0;
    for axis in start..end {
        let at = axis as usize;
        let coordinate = if axis + 1 == end {
            index
        } else {
            let dim = core::num::NonZeroUsize::new_unchecked(args.axes.get(at) as usize).get();
            let coordinate = index % dim;
            index /= dim;
            coordinate
        };
        physical += coordinate * args.axes.get(rank + at) as usize;
        logical += coordinate * args.axes.get(2 * rank + at) as usize;
    }
    (physical, logical)
}
#[inline(always)]
fn output_index<T>(args: &ExtremeArgs<T>, group: usize, x: usize, y: usize) -> usize {
    let width = if args.reduce_x == 0 {
        args.workgroup_size_x as usize
    } else {
        1
    };
    let height = if args.reduce_y == 0 {
        args.workgroup_size_y as usize
    } else {
        1
    };
    (group * width * height + if args.reduce_x == 0 { x } else { 0 } + if args.reduce_y == 0 { y * width } else { 0 })
        * args.output_vec as usize
}
#[inline(always)]
fn input_index<T>(args: &ExtremeArgs<T>, part: usize, x: usize, y: usize) -> (usize, usize) {
    let width = if args.reduce_x != 0 {
        args.workgroup_size_x as usize
    } else {
        1
    };
    let height = if args.reduce_y != 0 {
        args.workgroup_size_y as usize
    } else {
        1
    };
    (
        if args.reduce_x != 0 { x } else { 0 } + if args.reduce_y != 0 { y * width } else { 0 } + part * width * height,
        width * height * args.parts as usize,
    )
}
#[inline(always)]
unsafe fn load_vector<T: IeeeFloat + MemoryValue + VectorElement<16>, const V: usize>(source: Global<T>) -> [T; V] {
    let mut values = [T::ZERO; V];
    if V >= Simd128::<T>::VALUES {
        #[rustc_unroll(full)]
        for packet in 0..V / Simd128::<T>::VALUES {
            let loaded = source
                .offset_elements(packet * Simd128::<T>::VALUES)
                .load_aligned::<Simd128<T>>()
                .into_buffer();
            #[rustc_unroll(full)]
            for item in 0..Simd128::<T>::VALUES {
                values[packet * Simd128::<T>::VALUES + item] = loaded.as_ref()[item];
            }
        }
    } else {
        values = source.load_aligned::<[T; V]>();
    }
    values
}

#[inline(always)]
fn narrow_input_index(len: u64, step: usize) -> bool {
    // Reserve the final four-stream increment, not just valid element indices.
    // The validated launch bounds step by WIDTH * u32::MAX.
    len.checked_add(4 * step as u64)
        .is_some_and(|end| end <= u32::MAX as u64)
}

#[inline(always)]
unsafe fn work_item_reduce<T, A, const V: usize, const MAX: bool>(
    args: &ExtremeArgs<T>,
    group: usize,
    part: usize,
    x: usize,
    y: usize,
    state: &mut State<T, A, V>,
) where
    T: IeeeFloat + MemoryValue + VectorElement<16> + PartialOrd + ShuffleValue,
    A: Accumulator<T>,
{
    let output = output_index(args, group, x, y);
    if output >= args.len as usize {
        return;
    }
    let (index, step) = input_index(args, part, x, y);
    let (base, _) = offset(args, output, args.reduced_rank, args.rank);
    let source = args.source.offset_elements(base);
    let len = args.reduced_len as usize;
    // One loop body, with wide physical offsets and logical arg indices in both cases.
    macro_rules! input_loop {
        ($index:ty) => {{
            let mut index = index as $index;
            let step = step as $index;
            // Only a scalar output can have a vectorized reduction axis.
            if V == 1 && args.input_vec != 0 {
                let shift = source.packet_offset(4 * size_of::<T>()).unwrap() / size_of::<T>();
                let head = if shift == 0 { 0 } else { 4 - shift };
                let tail_owner = (args.reduce_y == 0 || y == 0) && part == 0;
                if shift != 0 && tail_owner && x >= shift && x < 4 {
                    state.values[0][0].reduce(source.get(x - shift), (x - shift) as u64, MAX);
                }
                let aligned = source.offset_elements(head);
                let end = len - head;
                while index < (end / 4) as $index {
                    let values = load_vector::<T, 4>(aligned.offset_elements(index as usize * 4));
                    #[rustc_unroll(full)]
                    for slot in 0..4 {
                        state.values[slot][0].reduce(values[slot], (head + index as usize * 4 + slot) as u64, MAX);
                    }
                    index += step;
                }
                let tail = end / 4 * 4 + x;
                if tail_owner && tail < end {
                    state.values[0][0].reduce(aligned.get(tail), (head + tail) as u64, MAX);
                }
            } else {
                // ATen keeps complete four-stream iterations separate from the masked tail.
                let end = (len as $index).saturating_sub(3 * step);
                while index < end {
                    let mut values = [[T::ZERO; V]; 4];
                    let mut logical = [0; 4];
                    #[rustc_unroll(full)]
                    for slot in 0..4 {
                        let at = index + slot as $index * step;
                        let (physical, position) = offset(args, at as usize, 0, args.reduced_rank);
                        values[slot] = load_vector::<T, V>(source.offset_elements(physical));
                        logical[slot] = position;
                    }
                    #[rustc_unroll(full)]
                    for slot in 0..4 {
                        #[rustc_unroll(full)]
                        for item in 0..V {
                            state.values[slot][item].reduce(values[slot][item], logical[slot] as u64, MAX);
                        }
                    }
                    // A broadcast axis can reach u32::MAX on a small buffer.
                    // Clamp the increment, keeping one loop exit: LLVM's shader
                    // structurizer can drop the backedge with an early break.
                    let advance = 4 * step;
                    index += if cfg!(target_pointer_width = "32") {
                        advance.min(len as $index - index)
                    } else {
                        advance
                    };
                }
                if index < len as $index {
                    // Load the four independent streams before updating the accumulators.
                    let mut values = [[T::ZERO; V]; 4];
                    let mut logical = [0; 4];
                    #[rustc_unroll(full)]
                    for slot in 0..4 {
                        if slot as $index * step < len as $index - index {
                            let at = index + slot as $index * step;
                            let (physical, position) = offset(args, at as usize, 0, args.reduced_rank);
                            values[slot] = load_vector::<T, V>(source.offset_elements(physical));
                            logical[slot] = position;
                        }
                    }
                    #[rustc_unroll(full)]
                    for slot in 0..4 {
                        if slot as $index * step < len as $index - index {
                            #[rustc_unroll(full)]
                            for item in 0..V {
                                state.values[slot][item].reduce(values[slot][item], logical[slot] as u64, MAX);
                            }
                        }
                    }
                }
            }
        }};
    }
    if cfg!(target_pointer_width = "32") || narrow_input_index(args.reduced_len, step) {
        input_loop!(u32);
    } else {
        input_loop!(usize);
    }
    // Constant slot access keeps per-work-item accumulators out of addressable local memory.
    #[rustc_unroll(full)]
    for slot in 1..4 {
        #[rustc_unroll(full)]
        for item in 0..V {
            state.values[0][item].combine(state.values[slot][item], MAX);
        }
    }
}

#[inline(always)]
unsafe fn reduce_x<T, A, const V: usize, const MAX: bool>(
    args: &ExtremeArgs<T>,
    workgroup: &mut Workgroup<State<T, A, V>, WIDTH>,
    scratch: &impl Memory<A, Access = ReadWrite>,
) where
    T: IeeeFloat + MemoryValue + PartialOrd + ShuffleValue,
    A: Accumulator<T>,
{
    let width = args.workgroup_size_x as usize;
    if width > DEFAULT_LANES {
        workgroup.phase_linear(|index, state| {
            #[rustc_unroll(full)]
            for item in 0..V {
                state.values[0][item].store_scratch(scratch, index as usize * V + item);
            }
        });
        let mut distance = args.workgroup_size_x / 2;
        while distance >= DEFAULT_LANES as u32 {
            workgroup::shared_barrier();
            workgroup.phase_2d(width, |work_item, state| {
                if work_item.x < distance {
                    #[rustc_unroll(full)]
                    for item in 0..V {
                        let other = A::load_scratch(scratch, (work_item.index + distance) as usize * V + item);
                        state.values[0][item].combine(other, MAX);
                        state.values[0][item].store_scratch(scratch, work_item.index as usize * V + item);
                    }
                }
            });
            distance /= 2;
        }
    }
    workgroup::shared_barrier();
    let mut distance = args.workgroup_size_x.min(DEFAULT_LANES as u32) / 2;
    while distance != 0 {
        #[rustc_unroll(full)]
        for item in 0..V {
            A::down(workgroup, item, distance, MAX);
        }
        distance /= 2;
    }
}
#[inline(always)]
unsafe fn reduce_y<T, A, const V: usize, const MAX: bool>(
    args: &ExtremeArgs<T>,
    workgroup: &mut Workgroup<State<T, A, V>, WIDTH>,
    scratch: &impl Memory<A, Access = ReadWrite>,
) where
    T: IeeeFloat + MemoryValue + PartialOrd + ShuffleValue,
    A: Accumulator<T>,
{
    let width = args.workgroup_size_x as usize;
    workgroup.phase_linear(|index, state| {
        #[rustc_unroll(full)]
        for item in 0..V {
            state.values[0][item].store_scratch(scratch, index as usize * V + item);
        }
    });
    let mut distance = args.workgroup_size_y / 2;
    while distance != 0 {
        workgroup::shared_barrier();
        workgroup.phase_2d(width, |work_item, state| {
            if work_item.y < distance {
                #[rustc_unroll(full)]
                for item in 0..V {
                    let other = A::load_scratch(
                        scratch,
                        (work_item.index + distance * args.workgroup_size_x) as usize * V + item,
                    );
                    state.values[0][item].combine(other, MAX);
                    state.values[0][item].store_scratch(scratch, work_item.index as usize * V + item);
                }
            }
        });
        distance /= 2;
    }
}
#[inline(always)]
fn staging<T>(args: &ExtremeArgs<T>, group: usize, part: usize, x: usize) -> usize {
    let at = part + group * args.parts as usize;
    if args.reduce_x == 0 {
        x + at * args.workgroup_size_x as usize
    } else {
        at
    }
}

#[cfg_attr(any(not(feature = "fast-cpu-compile"), clumsy_cuda, clumsy_hip), inline(always))]
#[cfg_attr(all(feature = "fast-cpu-compile", not(any(clumsy_cuda, clumsy_hip))), optimize(none))]
unsafe fn run<T, A, const V: usize, const MAX: bool>(args: &ExtremeArgs<T>)
where
    T: IeeeFloat + MemoryValue + VectorElement<16> + PartialOrd + ShuffleValue,
    A: Accumulator<T>,
{
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let scratch = clumsy_compute::memory::LaunchShared::<A>::first(shared_len(args, DEFAULT_LANES)).view();
    #[cfg(clumsy_spirv)]
    clumsy_compute::shared_memory!(scratch: [A; WIDTH]);
    #[cfg(clumsy_host)]
    let mut storage = [A::identity(MAX); WIDTH];
    #[cfg(clumsy_host)]
    let scratch = Global::new_mut(storage.as_mut_ptr());
    if args.workgroup_size_x == 0 {
        return;
    }
    // Vector outputs spend X on independent columns, never on a shuffle tree.
    let fold_x = V == 1 && args.reduce_x != 0;
    let execute = #[inline(always)]
    |group: usize, part: usize| {
        let width = args.workgroup_size_x as usize;
        let height = args.workgroup_size_y as usize;
        let mut workgroup = Workgroup::<_, WIDTH>::with_active(
            State {
                values: [[A::identity(MAX); V]; 4],
                peer: T::ZERO,
            },
            width * height,
        );
        if args.final_pass == 0 {
            workgroup.phase_2d(width, |work_item, state| {
                work_item_reduce::<T, A, V, MAX>(args, group, part, work_item.x as usize, work_item.y as usize, state);
            });
            if fold_x {
                reduce_x::<T, A, V, MAX>(args, &mut workgroup, &scratch);
            }
            if args.reduce_y != 0 {
                reduce_y::<T, A, V, MAX>(args, &mut workgroup, &scratch);
            }
            if args.parts > 1 {
                workgroup.phase_2d(width, |work_item, state| {
                    let x = work_item.x as usize;
                    let y = work_item.y as usize;
                    if output_index(args, group, x, y) < args.len as usize && (args.reduce_x == 0 || x == 0) && y == 0 {
                        #[rustc_unroll(full)]
                        for item in 0..V {
                            state.values[0][item]
                                .store_scratch(&args.partials.cast::<A>(), staging(args, group, part, x) * V + item);
                        }
                    }
                });
                return;
            }
        } else {
            // Stream order publishes the partials. Preserve the per-work-item
            // partition sequence and the final Y-then-X fold.
            workgroup.phase_2d(width, |work_item, state| {
                let x = work_item.x as usize;
                let y = work_item.y as usize;
                if output_index(args, group, x, y) < args.len as usize {
                    let mut at = if args.reduce_x != 0 {
                        work_item.index as usize
                    } else {
                        y
                    };
                    let step = if args.reduce_x != 0 { width * height } else { height };
                    while at < args.parts as usize {
                        #[rustc_unroll(full)]
                        for item in 0..V {
                            let other =
                                A::load_scratch(&args.partials.cast::<A>(), staging(args, group, at, x) * V + item);
                            state.values[0][item].combine(other, MAX);
                        }
                        at += step;
                    }
                }
            });
            reduce_y::<T, A, V, MAX>(args, &mut workgroup, &scratch);
            if fold_x {
                // The final Y step may still be reading another row when X
                // starts repopulating the same scratch with every worker.
                if width > DEFAULT_LANES && height > 1 {
                    workgroup::shared_barrier();
                }
                reduce_x::<T, A, V, MAX>(args, &mut workgroup, &scratch);
            }
        }
        workgroup.phase_2d(width, |work_item, state| {
            let x = work_item.x as usize;
            let y = work_item.y as usize;
            let output = output_index(args, group, x, y);
            if output < args.len as usize && (args.reduce_x == 0 || x == 0) && (args.reduce_y == 0 || y == 0) {
                #[rustc_unroll(full)]
                for item in 0..V {
                    // Retained axes enumerate dense output in logical order, even for strided input.
                    state.values[0][item].store(args.output, output + item);
                }
            }
        });
    };
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    execute(
        execution::workgroup_id_x() as usize,
        execution::workgroup_id_y() as usize,
    );
    #[cfg(clumsy_spirv)]
    crate::row_execution::phased::each_partition(
        args.groups as usize,
        if args.final_pass != 0 { 1 } else { args.parts as usize },
        execute,
    );
    #[cfg(clumsy_host)]
    for group in 0..args.groups as usize {
        for part in 0..if args.final_pass != 0 { 1 } else { args.parts as usize } {
            execute(group, part);
        }
    }
}

#[inline(always)]
unsafe fn map<T, A, const V: usize, const MAX: bool>(args: &ExtremeArgs<T>)
where
    T: IeeeFloat + MemoryValue + VectorElement<16> + PartialOrd + ShuffleValue,
    A: Accumulator<T>,
{
    if args.len == 0 {
        return;
    }
    if args.reduced_len == 0 {
        // Independent output jobs, including the public empty-axis arg identity.
        let mut index = execution::global_id_x();
        let step = execution::global_size_x();
        while index < args.len as usize {
            A::identity(MAX).store(args.output, index);
            index += step;
        }
        return;
    }
    run::<T, A, V, MAX>(args);
}
/// # Safety
/// Arguments come from ExtremePlan. Source/metadata are readable, output and
/// scratch are disjoint with the planned extents/alignment, and each invocation
/// combines partials only after their producer on the same ordered stream.
/// V matches output_vec and is 1, 2 or 4. CUDA/HIP launch the planned tile;
/// shaders use its active prefix in a 512/V-worker group. The entire group
/// participates in collectives, including invocations outside that prefix.
#[inline(always)]
pub unsafe fn values<
    T: IeeeFloat + MemoryValue + VectorElement<16> + PartialOrd + ShuffleValue,
    const V: usize,
    const MAX: bool,
>(
    args: &ExtremeArgs<T>,
) {
    map::<T, T, V, MAX>(args);
}
/// # Safety
/// The values contract, with U32 output and reduced_len <= u32::MAX.
#[inline(always)]
pub unsafe fn indices<
    T: IeeeFloat + MemoryValue + VectorElement<16> + PartialOrd + ShuffleValue,
    const V: usize,
    const MAX: bool,
    const STRICT: bool,
>(
    args: &ExtremeArgs<T>,
) {
    map::<T, Indexed<T, STRICT>, V, MAX>(args);
}
/// # Safety
/// Prepared simple-index geometry, one nonempty affine reduced axis and one
/// owning workgroup per output. Shader groups stride over outputs.
/// Source/metadata are readable and disjoint U32 outputs cover len; reduced_len <= u32::MAX.
/// One affine axis: decode the output base once, then scan base + index * stride.
/// Strictness is selected by the export, with no runtime mode branch.
#[inline(always)]
pub unsafe fn simple_indices<
    T: IeeeFloat + MemoryValue + PartialOrd + ShuffleValue,
    const MAX: bool,
    const STRICT: bool,
>(
    args: &ExtremeArgs<T>,
) {
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let scratch =
        clumsy_compute::memory::LaunchShared::<Indexed<T, STRICT>>::first(args.workgroup_size_x as usize).view();
    #[cfg(clumsy_spirv)]
    clumsy_compute::shared_memory!(scratch: [Indexed<T, STRICT>; SIMPLE_WIDTH]);
    #[cfg(clumsy_host)]
    let mut storage = [Indexed::<T, STRICT>::identity(MAX); SIMPLE_WIDTH];
    #[cfg(clumsy_host)]
    let scratch = Global::new_mut(storage.as_mut_ptr());
    let execute = |group: usize| {
        let width = args.workgroup_size_x as usize;
        let (base, _) = offset(args, group, args.reduced_rank, args.rank);
        let source = args.source.offset_elements(base);
        let stride = args.axes.get(args.rank as usize) as usize;
        let mut workgroup = Workgroup::<_, SIMPLE_WIDTH>::with_active(Indexed::<T, STRICT>::identity(MAX), width);
        workgroup.phase_linear(|work_item, best| {
            let mut index = work_item as usize;
            while index < args.reduced_len as usize {
                best.reduce(source.get(index * stride), index as u64, MAX);
                if args.reduced_len as usize - index <= width {
                    break;
                }
                index += width;
            }
            best.store_scratch(&scratch, work_item as usize);
        });
        crate::tree::Barrier::Before.descending(args.workgroup_size_x / 2, 1, |distance| {
            workgroup.phase_linear(|work_item, best| {
                if work_item < distance {
                    best.combine(
                        Indexed::load_scratch(&scratch, work_item as usize + distance as usize),
                        MAX,
                    );
                    best.store_scratch(&scratch, work_item as usize);
                }
            });
        });
        workgroup.phase_linear(|index, best| {
            if index == 0 {
                best.store(args.output, group);
            }
        });
    };
    crate::row_execution::phased::each_workgroup(args.groups as usize, execute);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_fields<T: IeeeFloat + MemoryValue + PartialOrd + ShuffleValue, const STRICT: bool>(
        value: T,
        prefix: usize,
    ) {
        let mut words = [0xa5a5_a5a5_a5a5_a5a5u64; 10];
        let stride = size_of::<Indexed<T, STRICT>>();
        let index_offset = core::mem::offset_of!(Indexed<T, STRICT>, index);
        let scratch = Global::new_mut(words.as_mut_ptr())
            .cast::<u8>()
            .offset_elements(prefix)
            .cast::<Indexed<T, STRICT>>();
        // Each slot is aligned and surrounded by initialized bytes. Only the
        // two fields may change, including when a slot is overwritten.
        unsafe {
            for slot in [0, 2, 1, 2] {
                let index = 0x1234_5678_9abc_0000 + slot as u64;
                Indexed::<T, STRICT> { value, index }.store_scratch(&scratch, slot);
                let loaded = Indexed::<T, STRICT>::load_scratch(&scratch, slot);
                assert!(loaded.value == value);
                assert_eq!(loaded.index, index);
            }
            let bytes = core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), size_of_val(&words));
            for (byte, &actual) in bytes.iter().enumerate() {
                let field = (0..3).any(|slot| {
                    let start = prefix + slot * stride;
                    (start..start + size_of::<T>()).contains(&byte)
                        || (start + index_offset..start + index_offset + size_of::<u64>()).contains(&byte)
                });
                if !field {
                    assert_eq!(actual, 0xa5, "scratch padding or guard byte {byte}");
                }
            }
        }
    }

    #[test]
    fn indexed_scratch_preserves_padding_and_guards() {
        for prefix in [8, 16] {
            scratch_fields::<_, true>(clumsy_compute::BF16::from_f32(-3.5), prefix);
            scratch_fields::<_, false>(clumsy_compute::BF16::from_f32(2.25), prefix);
            scratch_fields::<_, true>(-3.5f32, prefix);
            scratch_fields::<_, false>(2.25f32, prefix);
            scratch_fields::<_, true>(-3.5f64, prefix);
            scratch_fields::<_, false>(2.25f64, prefix);
        }
    }

    #[test]
    fn input_index_width_reserves_loop_overshoot() {
        let limit = u32::MAX as u64;
        assert!(super::narrow_input_index(limit - 4, 1));
        assert!(!super::narrow_input_index(limit - 3, 1));
        assert!(super::narrow_input_index(limit - 4 * 512, 512));
        assert!(!super::narrow_input_index(limit, 512));
        assert!(!super::narrow_input_index(u64::MAX, 1));
        assert!(!super::narrow_input_index(1, u32::MAX as usize));
    }
}
