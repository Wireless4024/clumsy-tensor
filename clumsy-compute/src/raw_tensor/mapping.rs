//! Shared pointwise scheduling. No dtype, operation, runtime Tensor or CUDA driver.
//! Adapted from pointer_map.rs::traverse and Clumsy's existing packet-run mapper.
use crate::Layout;
use crate::memory::MemoryInfo;
use crate::{
    ACTIVE_SIMD_BYTES,
    DenseBlock,
    PacketElement,
    Simd128,
    VectorElement,
    element::offsets_unchecked,
    execution::global_id_x,
    memory::{
        Memory,
        MemoryValue,
        RelativeOffset,
        Writable,
    },
};
use crate::{
    launch::{
        LaunchContext,
        LaunchDecision,
        LaunchError,
        LaunchPlan,
        PlanResult,
    },
    work::LazyFnWork,
};

/// Layout-only packet/tail work, resolved against effective addresses by a GPU
/// policy. Contains numeric proofs, not pointers into host or device metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MapWork {
    elements: u64,
    packets: u64,
    tail: u64,
    proof: PacketProof,
}
impl MapWork {
    pub const fn scalar(elements: u64) -> Self {
        Self {
            elements,
            packets: 0,
            tail: elements,
            proof: PacketProof::SCALAR,
        }
    }
    pub const fn elements(self) -> u64 {
        self.elements
    }
    pub const fn packet_jobs(self) -> u64 {
        self.packets
    }
    pub const fn tail_jobs(self) -> u64 {
        self.tail
    }
    /// Packet jobs followed by scalar tail jobs in one rotated worker sequence.
    /// Counts cannot overflow: each job accounts for at least one stored element.
    pub const fn jobs(self) -> u64 {
        self.packets + self.tail
    }

    /// Resolve the same GPU packet proof used by execution from typed memory
    /// handles; only the object-safe `MemoryInfo` alignment contract is
    /// queried, no tensor or metadata is read. Inputs can have distinct
    /// handle/element types. Unsupported packet layouts, misalignment,
    /// changing element widths and descriptor-only memory use individual
    /// scalar jobs rather than scalar lanes inside a packet worker.
    #[inline(always)]
    pub fn for_memories<T, U>(
        self,
        inputs: &[&dyn MemoryInfo],
        output: &dyn MemoryInfo,
    ) -> Result<Self, crate::launch::LaunchError> {
        if self.packets == 0 {
            return Ok(self);
        }
        if inputs.len() != self.proof.arity || self.proof.width.checked_mul(size_of::<T>()) != Some(16) {
            return Err(crate::launch::LaunchError::InvalidWork(
                "mapping work arity or packet width differs from arguments",
            ));
        }
        Ok(if self.proof.accepts(inputs, output, size_of::<T>(), size_of::<U>()) {
            self
        } else {
            Self::scalar(self.elements)
        })
    }
}

pub(crate) fn work<const N: usize>(
    domain: &impl Layout,
    strides: impl Fn(usize) -> [usize; N],
    packet_values: usize,
) -> Result<MapWork, crate::launch::LaunchError> {
    use crate::launch::LaunchError;
    if packet_values == 0 || !domain.metadata_valid() {
        return Err(LaunchError::InvalidWork("invalid mapping metadata or packet width"));
    }
    let empty = (0..domain.rank()).any(|axis| domain.dim(axis) == 0);
    let mut len = usize::from(!empty);
    if !empty {
        for axis in 0..domain.rank() {
            len = len
                .checked_mul(domain.dim(axis))
                .ok_or(LaunchError::ArithmeticOverflow)?;
        }
    }
    if domain.numel() != len {
        return Err(LaunchError::InvalidWork("mapping count differs from shape"));
    }
    if len == 0 {
        return Ok(MapWork::scalar(0));
    }
    let run = unsafe { select_run(domain, &strides, packet_values) };
    let groups = len / run.len;
    let proof = packet_proof(domain.numel(), run, packet_values);
    Ok(MapWork {
        elements: len as u64,
        packets: (groups * (run.len / packet_values)) as u64,
        tail: (groups * (run.len % packet_values)) as u64,
        proof,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PacketProof {
    possible: bool,
    alignment: u64,
    arity: usize,
    width: usize,
}
impl PacketProof {
    const SCALAR: Self = Self {
        possible: false,
        alignment: 0,
        arity: 0,
        width: 0,
    };
    #[inline(always)]
    fn accepts_with(
        self,
        input_count: usize,
        output_aligned: bool,
        input_aligned: impl Fn(usize) -> bool,
        input_bytes: usize,
        output_bytes: usize,
    ) -> bool {
        if !self.possible || input_count != self.arity || input_bytes != output_bytes || !output_aligned {
            return false;
        }
        for input in 0..input_count {
            // A broadcast input uses one scalar load and splat; its address
            // does not require 16-byte packet alignment.
            if self.alignment & (1u64 << input) != 0 && !input_aligned(input) {
                return false;
            }
        }
        true
    }

    /// Type-erased metadata only. Value transfers remain statically dispatched
    /// through the generic `Memory<T>` API outside this classification step.
    #[inline(always)]
    fn accepts(
        self,
        inputs: &[&dyn MemoryInfo],
        output: &dyn MemoryInfo,
        input_bytes: usize,
        output_bytes: usize,
    ) -> bool {
        self.accepts_with(
            inputs.len(),
            output.is_aligned_by(16),
            |i| inputs[i].is_aligned_by(16),
            input_bytes,
            output_bytes,
        )
    }

    /// The same proof over address numbers, for the soundness test's oracles.
    #[cfg(test)]
    fn accepts_addresses(self, inputs: &[usize], output: usize, input_bytes: usize, output_bytes: usize) -> bool {
        self.accepts_with(
            inputs.len(),
            output & 15 == 0,
            |i| inputs[i] & 15 == 0,
            input_bytes,
            output_bytes,
        )
    }

    /// Monomorphized execution proof: alignment
    /// methods are statically dispatched at call sites before constructing a
    /// tiny boolean array; no GPU trait-object/vtable needs to be materialized.
    #[inline(always)]
    fn accepts_aligned(self, inputs: &[bool], output_aligned: bool, input_bytes: usize, output_bytes: usize) -> bool {
        self.accepts_with(inputs.len(), output_aligned, |i| inputs[i], input_bytes, output_bytes)
    }
}

// A whole-run proof avoids per-packet fallbacks whose scalar memory instructions
// retain a packet-wide stride between neighboring CUDA threads. Broadcast values
// are scalar loads plus splats, and need only the scalar alignment contract.
#[inline(always)]
fn packet_proof<const N: usize>(len: usize, run: Run<N>, width: usize) -> PacketProof {
    const {
        assert!(N <= 64, "mapping operand mask capacity");
    }
    let mut proof = PacketProof {
        possible: run.output_stride == 1 && run.outer_aligned && (run.len == len || run.len.is_multiple_of(width)),
        alignment: 0,
        arity: N,
        width,
    };
    for (input, &stride) in run.inputs.iter().enumerate() {
        if stride != 0 {
            proof.alignment |= 1u64 << input;
        }
    }
    proof
}

/// # Safety
/// The two layouts have the same shape.
#[inline(always)]
pub(super) unsafe fn check_shapes(_lhs: &impl Layout, _rhs: &impl Layout) {
    crate::device_assume!(_lhs.is_same_shape(_rhs), "RawTensor::map_shape");
}

// Explicit worker coordinates also allow CPU tests to exercise the production
// scheduler with many small/capped grids. A local counter needs no atomic.
#[inline(always)]
fn linear_at(len: usize, mut index: usize, stride: usize, mut visit: impl FnMut(usize)) -> usize {
    #[rustc_unroll(never)]
    while index < len {
        visit(index);
        index += stride;
    }
    index
}
/// Visit this worker's jobs of `0..len` and return where it stopped.
///
/// A GPU work item strides over jobs, and the returned end
/// less `len` names the worker that owns the first job after them. A CPU
/// thread maps its [share](crate::execution::Share) as one consecutive block
/// with a literal unit stride, which keeps the element loop vectorized and
/// neighbouring outputs on one core; it returns `len`, as the lone worker does.
#[inline(always)]
pub(crate) fn linear(len: usize, visit: impl FnMut(usize)) -> usize {
    cfg_if::cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))] {
            linear_at(len, global_id_x(), crate::execution::global_size_x(), visit)
        } else {
            let (share, _taken) = crate::execution::take_share();
            let share = share.range(len);
            linear_at(share.end, share.start, 1, visit);
            len
        }
    }
}
/// Visit the scalar jobs that follow packet jobs in one worker sequence.
/// A GPU work item continues from `worker`, the rotated owner [`linear`]'s end
/// names; a CPU thread maps its share of the tail.
#[inline(always)]
fn linear_after(len: usize, worker: usize, visit: impl FnMut(usize)) {
    cfg_if::cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))] {
            linear_at(len, worker, crate::execution::global_size_x(), visit);
        } else {
            let _ = worker;
            linear(len, visit);
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn scalar<const N: usize>(
    domain: &impl Layout,
    strides: impl Fn(usize) -> [usize; N],
    action: impl Fn(usize, [usize; N]),
) {
    let visit = |at| action(at, offsets_unchecked(at, domain, &strides));
    linear(domain.numel(), visit);
}

// The loop's final advance must fit too. With both bounds at INT32_MAX,
// index < len implies index + stride <= UINT32_MAX - 2. Only the logical
// recurrence narrows; the callback receives usize before projection or memory IO.
#[cfg(any(clumsy_cuda, clumsy_hip, test))]
#[inline(always)]
fn linear_bounded_at(len: usize, index: usize, stride: usize, mut visit: impl FnMut(usize)) -> usize {
    if len <= i32::MAX as usize && stride <= i32::MAX as usize {
        if index >= len {
            return index;
        }
        let (len, mut index, stride) = (len as u32, index as u32, stride as u32);
        #[rustc_unroll(never)]
        while index < len {
            visit(index as usize);
            index += stride;
        }
        index as usize
    } else {
        linear_at(len, index, stride, visit)
    }
}

#[inline(always)]
pub(crate) unsafe fn scalar_bounded<const N: usize>(
    domain: &impl Layout,
    strides: impl Fn(usize) -> [usize; N],
    action: impl Fn(usize, [usize; N]),
) {
    cfg_if::cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip))] {
            linear_bounded_at(
                domain.numel(),
                global_id_x(),
                crate::execution::global_size_x(),
                |at| action(at, offsets_unchecked(at, domain, &strides)),
            );
        } else {
            scalar(domain, strides, action);
        }
    }
}

/// Plan RawTensor::map2_strided from its count/rank without borrowing axes.
/// Native dispatch uses this projection when external metadata lives on the GPU.
pub fn plan_strided(numel: u64, rank: usize, context: &LaunchContext<'_>) -> PlanResult {
    crate::work::MapPolicy::Strided { rank }.plan(numel, context)
}

/// [`linear`] over dense operands, with byte cursors instead of indices.
#[inline(always)]
pub(super) fn linear_bytes<const N: usize>(
    len: usize,
    input_bytes: usize,
    output_bytes: usize,
    action: impl Fn(RelativeOffset, [RelativeOffset; N]),
) {
    cfg_if::cfg_if! {
        if #[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))] {
            let (index, stride) = (global_id_x(), crate::execution::global_size_x());
            linear_bytes_at(len, index, stride, input_bytes, output_bytes, action);
        } else {
            let (share, _taken) = crate::execution::take_share();
            let share = share.range(len);
            linear_bytes_at(share.end, share.start, 1, input_bytes, output_bytes, action);
        }
    }
}
// Dense operands share one byte cursor when widths match. Different output
// widths need a second cursor, but neither path scales offsets inside the loop.
// Complete byte extents fit isize. A step beyond the maximum element count
// cannot visit a second element; clamp it there so the final increment fits usize.
#[inline(always)]
fn linear_bytes_at<const N: usize>(
    len: usize,
    index: usize,
    stride: usize,
    input_bytes: usize,
    output_bytes: usize,
    action: impl Fn(RelativeOffset, [RelativeOffset; N]),
) {
    if index >= len {
        return;
    }
    let stride = stride.min(isize::MAX as usize / input_bytes.max(output_bytes));
    let end = len * output_bytes;
    let mut at = index * output_bytes;
    let step = stride * output_bytes;
    // The worker-range check already proves the first byte position is valid.
    if input_bytes == output_bytes {
        #[rustc_unroll(never)]
        loop {
            action(RelativeOffset::Bytes(at), [RelativeOffset::Bytes(at); N]);
            at += step;
            if at >= end {
                break;
            }
        }
    } else {
        let mut input = index * input_bytes;
        let input_step = stride * input_bytes;
        #[rustc_unroll(never)]
        loop {
            action(RelativeOffset::Bytes(at), [RelativeOffset::Bytes(input); N]);
            at += step;
            input += input_step;
            if at >= end {
                break;
            }
        }
    }
}
/// Scalar scheduling with RelativeOffset::Bytes for the dense output and every input.
/// Layout/stride metadata remains element-based; all inputs use input_bytes.
/// Jointly contiguous inputs use explicit byte increments, with no per-element
/// layout projection. Other layouts retain independent input offsets.
/// # Safety
/// Domain and strides satisfy offsets_unchecked for each selected index.
/// Element sizes are nonzero and complete addressed byte extents fit isize.
/// The action establishes its memory access contract.
#[inline(always)]
pub(crate) unsafe fn scalar_bytes<const N: usize>(
    domain: &impl Layout,
    strides: impl Fn(usize) -> [usize; N],
    input_bytes: usize,
    output_bytes: usize,
    action: impl Fn(RelativeOffset, [RelativeOffset; N]),
) {
    let len = domain.numel();
    if len == 0 {
        return;
    }
    let mut flat = true;
    let mut expected = 1;
    domain.reverse_dimensions_unchecked(
        #[inline(always)]
        |axis, dim| {
            if dim > 1 {
                flat &= crate::memory::bitwise_eq(&strides(axis), &[expected; N]);
                expected *= dim;
            }
        },
    );
    if flat {
        linear_bytes(len, input_bytes, output_bytes, action);
        return;
    }
    scalar(
        domain,
        strides,
        #[inline(always)]
        |at, offsets| {
            byte_offsets(at, offsets, input_bytes, output_bytes, &action);
        },
    );
}
#[inline(always)]
fn byte_offsets<const N: usize>(
    at: usize,
    mut offsets: [usize; N],
    input_bytes: usize,
    output_bytes: usize,
    action: &impl Fn(RelativeOffset, [RelativeOffset; N]),
) {
    // Scale selected offsets, not unused strides on singleton axes.
    #[rustc_unroll(never)]
    for input in 0..N {
        offsets[input] *= input_bytes;
    }
    action(
        RelativeOffset::Bytes(at * output_bytes),
        offsets.map(RelativeOffset::Bytes),
    );
}
const INLINE_WORKGROUP_SIZE: u32 = 128;
const INLINE_TILE: u32 = INLINE_WORKGROUP_SIZE * 2;

/// Prepared traversal geometry, passed as a constant at each inlined call site.
/// This is not a device-packet field or an operation/closure classifier.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InlineSchedule {
    /// CUDA/HIP use fixed 128-work-item/two-value tiles on an uncapped grid.
    /// Shader dispatches can cap X and therefore stride over two-value tiles.
    Tiles2,
    /// One value per work item per iteration; a capped grid is permitted.
    GridStride1,
    /// Two values per work item per iteration; a capped grid is permitted.
    GridStride2,
}

/// Plan prepared traversal without accessing tensor metadata. `cap` is
/// the caller's native grid-stride cap; fixed tiles ignore it.
#[inline(always)]
pub fn plan_inline_strided(
    numel: u64,
    schedule: InlineSchedule,
    cap: impl Into<crate::launch::GridCap>,
    context: &LaunchContext<'_>,
) -> PlanResult {
    use crate::launch::LaunchConfig;
    if numel == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if numel > i32::MAX as u64 {
        return Err(LaunchError::InvalidWork("inline-strided count exceeds i32"));
    }
    if schedule != InlineSchedule::Tiles2 {
        let jobs = if schedule == InlineSchedule::GridStride1 {
            numel
        } else {
            numel.div_ceil(2)
        };
        let mut decision = context.linear(jobs, INLINE_WORKGROUP_SIZE, cap)?;
        if let LaunchDecision::Run(plan) = &mut decision {
            // The final out-of-domain counter advance must also fit u32.
            let tile =
                u64::from(plan.config.workgroup_size[0]) * if schedule == InlineSchedule::GridStride1 { 1 } else { 2 };
            let max_grid = ((u64::from(u32::MAX) - numel + 1) / tile) as u32;
            if max_grid == 0 {
                return Err(LaunchError::ArithmeticOverflow);
            }
            plan.config.workgroup_count[0] = plan.config.workgroup_count[0].min(max_grid);
            plan.work_items = numel;
        }
        return Ok(decision);
    }
    let config = LaunchConfig {
        workgroup_count: [(numel as u32).div_ceil(INLINE_TILE), 1, 1],
        workgroup_size: [INLINE_WORKGROUP_SIZE, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: numel,
    }))
}
/// Run a prepared schedule's lanes of `0..len` on the calling GPU work item: the
/// lanes selected by its workgroup and local IDs.
#[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))]
#[inline(always)]
fn inline_run(len: usize, schedule: InlineSchedule, element: impl Fn(u32)) {
    use crate::execution::{
        local_id_x,
        num_workgroups_x,
        workgroup_id_x,
        workgroup_size_x,
    };
    let len = len as u32;
    if schedule == InlineSchedule::GridStride1 {
        let workgroup_size = workgroup_size_x();
        let mut at = workgroup_id_x() * workgroup_size + local_id_x();
        let step = num_workgroups_x() * workgroup_size;
        #[rustc_unroll(never)]
        while at < len {
            element(at);
            at += step;
        }
    } else if schedule == InlineSchedule::GridStride2 || cfg!(clumsy_spirv) {
        // A shader's grid can be capped independently of the native plan.
        // Each workgroup owns both halves of its tile, even on a short grid.
        let workgroup_size = workgroup_size_x();
        let mut at = workgroup_id_x() * workgroup_size * 2 + local_id_x();
        let step = num_workgroups_x() * workgroup_size * 2;
        #[rustc_unroll(never)]
        while at < len {
            element(at);
            if at + workgroup_size < len {
                element(at + workgroup_size);
            }
            at += step;
        }
    } else {
        // Fixed tiles retain the prepared calculator's 32-bit logical bounds.
        // Input offsets remain independently typed by the projection callback.
        let value = #[inline(always)]
        |at: u32| {
            if at < len {
                element(at);
            }
        };
        let lane = #[inline(always)]
        |at: u32| {
            value(at);
            value(at + INLINE_WORKGROUP_SIZE);
        };
        lane(workgroup_id_x() * INLINE_TILE + local_id_x());
    }
}
/// Map this CPU thread's [share](crate::execution::Share) of `0..len`, one
/// consecutive block in index order as [`linear`] gives it, row by row.
///
/// A GPU work item is handed single indices and projects each of them. A CPU
/// thread walks a range, where only the innermost coordinate changes inside a
/// row of `inner` elements: `project` runs once per row and every later
/// element adds `step`, the innermost strides, to the offsets before it.
/// No offset is formed that `project` would not return for an index in range.
#[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
#[inline(always)]
fn inline_rows<const N: usize, O: Copy + core::ops::AddAssign>(
    len: usize,
    inner: usize,
    step: [O; N],
    project: impl Fn(u32) -> [O; N],
    action: impl Fn(usize, [O; N]),
) {
    let (share, _taken) = crate::execution::take_share();
    let share = share.range(len);
    let mut at = share.start;
    // Only the first row of a share can begin inside a row.
    let mut row_end = at - at % inner + inner;
    #[rustc_unroll(never)]
    while at < share.end {
        let end = if row_end < share.end { row_end } else { share.end };
        // The prepared count fits the calculator's 32-bit logical bounds.
        let mut offsets = project(at as u32);
        action(at, offsets);
        at += 1;
        #[rustc_unroll(never)]
        while at < end {
            for input in 0..N {
                offsets[input] += step[input];
            }
            action(at, offsets);
            at += 1;
        }
        row_end += inner;
    }
}
/// Prepared coordinate projection with independently typed input offsets.
/// The lazy work owns the schedule and its CPU/GPU execution adapter: a
/// schedule is native launch geometry, and CPU execution walks rows whatever
/// the schedule.
/// Execution requires rank <= 6, count/dimensions <= INT32_MAX, matching prepared
/// divisors, and offsets fitting O. See RawTensor::generate_inline_strided.
#[inline(always)]
pub(super) fn inline_strided<const N: usize, const RANK: usize, O>(
    domain: impl Layout,
    strides: impl Fn(usize) -> [O; N],
    divisors: [&[u32; 6]; 2],
    schedule: InlineSchedule,
    action: impl Fn(usize, [O; N]),
) -> impl crate::work::LazyWork<Output = ()>
where
    O: Copy + Default + TryFrom<u32> + core::ops::AddAssign + core::ops::Mul<Output = O>,
{
    let numel = domain.numel();
    LazyFnWork::new(
        #[inline(always)]
        move || {
            if numel == 0 {
                return;
            }
            let rank = domain.rank();
            cfg_if::cfg_if! {
                if #[cfg(any(clumsy_cuda, clumsy_hip, clumsy_spirv))] {
                    let element = #[inline(always)]
                    |at: u32| {
                        let offsets = crate::element::prepared_offsets::<N, RANK, O>(
                            at,
                            rank,
                            #[inline(always)]
                            |axis| domain.dim(axis) as u32,
                            divisors,
                            &strides,
                        );
                        action(at as usize, offsets);
                    };
                    // Callers pass a literal mode through the inline chain. Keep its dispatch
                    // outside traversal even when inspecting an unoptimized instantiation.
                    inline_run(numel, schedule, element);
                } else {
                    // The projection's own rule: a specialized rank replaces the runtime one,
                    // and the highest active axis is the innermost.
                    let active = if RANK == 0 { rank } else { RANK };
                    let (inner, step) = if active == 0 {
                        (numel, [O::default(); N])
                    } else {
                        (domain.dim(active - 1), strides(active - 1))
                    };
                    inline_rows(
                        numel,
                        inner,
                        step,
                        #[inline(always)]
                        |at| {
                            crate::element::prepared_offsets::<N, RANK, O>(
                                at,
                                rank,
                                #[inline(always)]
                                |axis| domain.dim(axis) as u32,
                                divisors,
                                &strides,
                            )
                        },
                        &action,
                    );
                }
            }
        },
        #[inline(always)]
        move |context: &LaunchContext<'_>| plan_inline_strided(numel as u64, schedule, 4, context),
    )
}
#[inline(always)]
pub(crate) unsafe fn generate<T: MemoryValue>(
    output: &impl Memory<T, Access: Writable>,
    len: usize,
    op: impl Fn(usize) -> T,
) {
    generate_into(
        output,
        len,
        #[inline(always)]
        |at, destination| destination.store(op(at)),
    );
}
#[inline(always)]
pub(crate) unsafe fn generate_into<T: MemoryValue, M: Memory<T, Access: Writable>>(
    output: &M,
    len: usize,
    op: impl Fn(usize, M),
) {
    linear(len, |at| op(at, output.offset_elements(at)));
}
#[inline(always)]
pub(crate) unsafe fn copy<T: MemoryValue>(
    input: &impl Memory<T>,
    output: &impl Memory<T, Access: Writable>,
    domain: &impl Layout,
) {
    scalar_bytes(
        domain,
        |axis| [domain.stride_unchecked(axis)],
        size_of::<T>(),
        size_of::<T>(),
        |at, [source]| {
            let source = input.offset_by(source);
            let destination = output.offset_by(at);
            #[cfg(any(clumsy_cuda, clumsy_hip))]
            {
                // The copy contract guarantees natural GPU alignment; retain that
                // knowledge when transferring through byte views.
                let alignment = core::mem::align_of::<T>();
                if source
                    .capabilities()
                    .contains(crate::memory::MemoryCapabilities::RAW_POINTER)
                {
                    core::hint::assert_unchecked(source.is_aligned_by(alignment));
                }
                if destination
                    .capabilities()
                    .contains(crate::memory::MemoryCapabilities::RAW_POINTER)
                {
                    core::hint::assert_unchecked(destination.is_aligned_by(alignment));
                }
            }
            source.copy_to(&destination, 1);
        },
    );
}

#[derive(Clone, Copy)]
struct Run<const N: usize> {
    len: usize,
    output_stride: usize,
    inputs: [usize; N],
    outer_aligned: bool,
}

// Prefer a jointly consecutive suffix, including broadcasts. Preserve CPU's
// ability to packetize another jointly unit-stride axis and scatter its outputs.
#[inline(always)]
unsafe fn select_run<const N: usize>(
    domain: &impl Layout,
    strides: &impl Fn(usize) -> [usize; N],
    packet_values: usize,
) -> Run<N> {
    let mut result = Run {
        len: 1,
        output_stride: 1,
        inputs: [1; N],
        outer_aligned: true,
    };
    let mut stopped = false;
    domain.reverse_dimensions_unchecked(|axis, d| {
        if cfg!(any(clumsy_cuda, clumsy_hip, clumsy_spirv)) && stopped && result.len < packet_values {
            return;
        }
        if d == 1 {
            return;
        }
        let inputs = strides(axis);
        if !stopped {
            if result.len == 1 {
                #[rustc_unroll(never)]
                for &stride in &inputs {
                    if stride > 1 {
                        stopped = true;
                    }
                }
                if !stopped {
                    result.inputs = inputs;
                }
            } else {
                #[rustc_unroll(never)]
                for input in 0..N {
                    if inputs[input] != result.len * result.inputs[input] {
                        stopped = true;
                    }
                }
            }
        }
        if stopped {
            // Hoist the proof into the run scan already needed by execution.
            // A second complete metadata scan measurably hurt aligned workloads.
            #[rustc_unroll(never)]
            for input in 0..N {
                if result.inputs[input] != 0 && !inputs[input].is_multiple_of(packet_values) {
                    result.outer_aligned = false;
                }
            }
        } else {
            result.len *= d;
        }
    });
    // GPU contiguous output rejects non-last-axis packets anyway. CPU keeps
    // its wider gather/scatter path; GPUs need not classify that unused path.
    if result.len >= packet_values || cfg!(any(clumsy_cuda, clumsy_hip, clumsy_spirv)) {
        return result;
    }
    let mut output_stride = 1;
    domain.reverse_dimensions_unchecked(|axis, d| {
        let inputs = strides(axis);
        let mut consecutive = true;
        #[rustc_unroll(never)]
        for &stride in &inputs {
            if stride > 1 {
                consecutive = false;
            }
        }
        if d > result.len && consecutive {
            result = Run {
                len: d,
                output_stride,
                inputs,
                outer_aligned: false,
            };
        }
        output_stride *= d;
    });
    result
}
#[inline(always)]
fn position<const N: usize>(job: usize, per_run: usize, width: usize, prefix: usize, run: Run<N>, len: usize) -> usize {
    // Complete consecutive output runs concatenate into the original flat
    // packet index; quotient/remainder would only reconstruct that same index.
    if run.len == len || (prefix == 0 && run.output_stride == 1 && run.len.is_multiple_of(width)) {
        return prefix + job * width;
    }
    let row = job / per_run;
    let column = prefix + (job % per_run) * width;
    (row / run.output_stride * run.len + column) * run.output_stride + row % run.output_stride
}

// One packet schedule for every pointwise arity. Fixed-size operand arrays let
// projection decode a coordinate once, without rank-sized per-work-item temporaries.
#[inline(always)]
unsafe fn packets<const N: usize>(
    domain: &impl Layout,
    strides: &impl Fn(usize) -> [usize; N],
    run: Run<N>,
    prefix: usize,
    width: usize,
    packet: impl Fn(usize, [usize; N]),
) -> (usize, usize) {
    let per_run = (run.len - prefix) / width;
    if per_run == 0 {
        return (prefix, global_id_x());
    }
    let jobs = (domain.numel() / run.len) * per_run;
    let end = linear(
        jobs,
        #[inline(always)]
        |job| {
            let at = position(job, per_run, width, prefix, run, domain.numel());
            let offsets = offsets_unchecked(at, domain, strides);
            packet(at, offsets);
        },
    );
    // End indices cover [jobs,jobs+stride) exactly once. Rotate tail ownership
    // to those next workers instead of restarting at the first packet worker.
    (prefix + per_run * width, end - jobs)
}
#[inline(always)]
unsafe fn tail<const N: usize>(
    domain: &impl Layout,
    strides: &impl Fn(usize) -> [usize; N],
    run: Run<N>,
    prefix: usize,
    worker: usize,
    action: &impl Fn(usize, [usize; N]),
) {
    let per_run = run.len - prefix;
    if per_run == 0 {
        return;
    }
    linear_after((domain.numel() / run.len) * per_run, worker, |job| {
        let at = position(job, per_run, 1, prefix, run, domain.numel());
        action(at, offsets_unchecked(at, domain, strides));
    });
}

#[inline(always)]
unsafe fn load_packet<P: DenseBlock<Element = T> + MemoryValue, T: MemoryValue>(
    input: &impl Memory<T>,
    offset: usize,
    stride: usize,
) -> P {
    let input = input.offset_elements(offset);
    if stride == 0 {
        P::splat(input.load::<T>())
    } else {
        input.load::<P>()
    }
}

// Mapped values retain the input lane count, not the input byte width.
// ALIGNED requires the effective output address to be 16-byte aligned.
#[inline(always)]
unsafe fn store_values<const ALIGNED: bool, U>(output: &impl Memory<U, Access: Writable>, values: &[U], stride: usize)
where
    U: PacketElement,
{
    if stride != 1 || (!ALIGNED && cfg!(any(clumsy_cuda, clumsy_hip, clumsy_spirv)) && !output.is_aligned_by(16)) {
        #[rustc_unroll(never)]
        for i in 0..values.len() {
            output.set(i * stride, values[i]);
        }
        return;
    }
    let mut i = 0;
    {
        macro_rules! packet {
            ($packet:ident, $bytes:literal) => {
                if ACTIVE_SIMD_BYTES >= $bytes {
                    let width = <U as VectorElement<$bytes>>::VALUES;
                    #[rustc_unroll(never)]
                    while values.len() - i >= width {
                        let at = output.offset_elements(i);
                        at.store($packet::<U>::from_buffer(<U as VectorElement<$bytes>>::gather(
                            |j| values[i + j],
                        )));
                        i += width;
                    }
                }
            };
        }
        cfg_if::cfg_if! {
            if #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))] {
                use crate::{Simd256, Simd512};
                packet!(Simd512, 64); packet!(Simd256, 32);
            }
        }
        packet!(Simd128, 16);
    }
    while i < values.len() {
        output.set(i * stride, values[i]);
        i += 1;
    }
}

// The macro changes only the value-operation arity. There is one scheduler,
// projection, alignment rule and output writer.
macro_rules! mapping {
    ($name:ident, $dispatch:ident, $trait:ident, $count:literal; $($input:ident:$slot:tt),+) => {
trait $dispatch<T: MemoryValue, U: MemoryValue> {
    unsafe fn map<const PRESELECTED: bool, L: Layout, Op: crate::ops::$trait<T, Output = U>>(op: &Op,
        $($input: &impl Memory<T>,)+ output: &impl Memory<U, Access: Writable>,
        domain: &L, strides: impl Fn(usize) -> [usize; $count]);
}
impl<T: MemoryValue, U: MemoryValue> $dispatch<T,U> for () {
    #[inline(always)]
    default unsafe fn map<const PRESELECTED: bool, L: Layout, Op: crate::ops::$trait<T, Output = U>>(op: &Op,
        $($input: &impl Memory<T>,)+ output: &impl Memory<U, Access: Writable>,
        domain: &L, strides: impl Fn(usize) -> [usize; $count]) {
        assert!(!PRESELECTED, "packet traversal requires packet-capable input and output");
        let mut scratch=core::mem::MaybeUninit::uninit();let scratch=scratch.as_mut_ptr();
        self::scalar_bytes(domain, &strides, size_of::<T>(), size_of::<U>(), #[inline(always)] |at, offsets| {
            op.scalar_into($($input.offset_by(offsets[$slot]),)+output.offset_by(at),scratch);
        });
    }
}
impl<T, U> $dispatch<T,U> for ()
where T: PacketElement, U: PacketElement {
#[inline(always)]
unsafe fn map<const PRESELECTED: bool, L: Layout, Op: crate::ops::$trait<T, Output = U>>(op: &Op,
    $($input: &impl Memory<T>,)+ output: &impl Memory<U, Access: Writable>,
    domain: &L, strides: impl Fn(usize) -> [usize; $count]) {
    if domain.numel() == 0 { return; }
    let mut scratch=core::mem::MaybeUninit::uninit();let scratch=scratch.as_mut_ptr();
    let scalar = |at, offsets: [RelativeOffset; $count]| {
        op.scalar_into($($input.offset_by(offsets[$slot]),)+output.offset_by(at),scratch);
    };
    // Only adaptive traversal and the CPU packet proof consume the run.
    // Preselected native calls already carry the host's packet proof.
    let run = if PRESELECTED && cfg!(any(clumsy_cuda, clumsy_hip, clumsy_spirv)) {
        None
    } else {
        Some(select_run(domain, &strides, <T as VectorElement<16>>::VALUES))
    };
    cfg_if::cfg_if! {
        if #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))] {
            // CPU packet calls also accept layouts and widths without a GPU
            // proof. Check before using fixed groups; retain the adaptive run.
            let preselected = PRESELECTED && packet_proof(domain.numel(), run.unwrap(), <T as VectorElement<16>>::VALUES)
                .accepts_aligned(&[$($input.is_aligned_by(16)),+], output.is_aligned_by(16), size_of::<T>(), size_of::<U>());
        } else {
            // Resolve GPU IO before selecting a scheduler. Both ordinary and
            // preselected calls can then use the same proved flat traversal.
            if !PRESELECTED {
                let input_aligned = [$($input.is_aligned_by(16)),+];
                if !packet_proof(domain.numel(), run.unwrap(), <T as VectorElement<16>>::VALUES)
                    .accepts_aligned(&input_aligned, output.is_aligned_by(16), size_of::<T>(), size_of::<U>()) {
                    self::scalar_bytes(domain, &strides, size_of::<T>(), size_of::<U>(), scalar);
                    return;
                }
            }
            let preselected = PRESELECTED;
        }
    }
    let flat = domain.rank() == 1 && crate::memory::bitwise_eq(&strides(0), &[1; $count]);
    // Do not add another scheduler to the runtime-rank fallback: its live layout
    // state raises register usage for the whole kernel, including dense calls.
    let fixed = preselected || (L::RANK == 1 && cfg!(any(clumsy_cuda, clumsy_hip, clumsy_spirv)));
    if fixed && flat {
        // MapWork counts one complete packet per job. Use that same work unit
        // directly, without projecting flat coordinates or checking stores.
        let width = <T as VectorElement<16>>::VALUES;
        let groups = domain.numel() / width;
        let end = linear(groups, |job| {
            let at = job * width;
            let values = op.vector128($(load_packet::<Simd128<T>, T>($input, at, 1)),+);
            store_values::<true, _>(&output.offset_elements(at), values.as_ref(), 1);
        });
        linear_after(domain.numel() % width, end - groups, |lane| {
            let at = groups * width + lane;
            byte_offsets(at, [at; $count], size_of::<T>(), size_of::<U>(), &scalar);
        });
        return;
    }
    if preselected && !flat {
        // The host proof already establishes consecutive complete groups in
        // row-major output order. Only the innermost non-singleton input steps
        // (unit or broadcast) remain relevant; do not rediscover all run extents.
        let mut steps = [0usize; $count]; let mut found = false;
        domain.reverse_dimensions_unchecked(|axis, dim| {
            if !found && dim > 1 { steps = strides(axis); found = true; }
        });
        let width = <T as VectorElement<16>>::VALUES;
        let groups = domain.numel() / width;
        let end = linear(groups, |job| {
            let at = job * width;
            let offsets = offsets_unchecked(at, domain, &strides);
            let values = op.vector128($(load_packet::<Simd128<T>, T>($input, offsets[$slot], steps[$slot])),+);
            // Equal input/output widths make each job a 16-byte advance from the proved aligned output base.
            store_values::<true, _>(&output.offset_elements(at), values.as_ref(), 1);
        });
        linear_after(domain.numel() % width, end - groups, |lane| {
            let at = groups * width + lane;
            byte_offsets(at, offsets_unchecked(at, domain, &strides), size_of::<T>(), size_of::<U>(), &scalar);
        });
        return;
    }
    // Preselected native traversals returned above; the adaptive run exists here.
    let run = run.unwrap();
    let mut prefix = 0;
    // Defining this inner macro in a generated function keeps arity expansion
    // separate from target packet selection, without new operation trait methods.
    macro_rules! phase {
        ($packet:ident, $bytes:literal, $method:ident) => {{
            let (next,worker) = packets(domain, &strides, run, prefix, <T as VectorElement<$bytes>>::VALUES, #[inline(always)] |at, offsets| {
                let values = op.$method($(load_packet::<$packet<T>, T>($input, offsets[$slot], run.inputs[$slot])),+);
                store_values::<false, _>(&output.offset_elements(at), values.as_ref(), run.output_stride);
            });
            prefix = next;
            worker
        }};
    }
    cfg_if::cfg_if! {
        if #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))] {
            use crate::{Simd256, Simd512};
            if ACTIVE_SIMD_BYTES >= 64 { phase!(Simd512, 64, vector512); }
            if ACTIVE_SIMD_BYTES >= 32 { phase!(Simd256, 32, vector256); }
        }
    }
    let tail_worker = phase!(Simd128, 16, vector128);
    tail(domain, &strides, run, prefix, tail_worker,
        &|at, offsets| byte_offsets(at, offsets, size_of::<T>(), size_of::<U>(), &scalar));
}
}
#[inline(always)]
pub(crate) unsafe fn $name<T: MemoryValue, U: MemoryValue, const PRESELECTED: bool>(op: &impl crate::ops::$trait<T, Output = U>,
    $($input: &impl Memory<T>,)+ output: &impl Memory<U, Access: Writable>,
    domain: &impl Layout, strides: impl Fn(usize) -> [usize; $count]) {
    <() as $dispatch<T,U>>::map::<PRESELECTED,_,_>(op, $($input,)+ output, domain, strides);
}
    };
}

// Work planning uses the same input/output capability as execution. Scalar
// values still pass through the checked metadata/count validation in work().
trait Work<T: MemoryValue, U: MemoryValue> {
    fn describe<const N: usize>(
        domain: &impl Layout,
        strides: impl Fn(usize) -> [usize; N],
    ) -> Result<MapWork, crate::launch::LaunchError>;
}
impl<T: MemoryValue, U: MemoryValue> Work<T, U> for () {
    default fn describe<const N: usize>(
        domain: &impl Layout,
        strides: impl Fn(usize) -> [usize; N],
    ) -> Result<MapWork, crate::launch::LaunchError> {
        work(domain, strides, 1).map(|checked| MapWork::scalar(checked.elements()))
    }
}
pub(crate) fn typed_work<T: MemoryValue, U: MemoryValue, const N: usize>(
    domain: &impl Layout,
    strides: impl Fn(usize) -> [usize; N],
) -> Result<MapWork, crate::launch::LaunchError> {
    <() as Work<T, U>>::describe(domain, strides)
}
mapping!(map1, UnaryMapping, UnaryOp, 1; a:0);
mapping!(map2, BinaryMapping, BinaryOp, 2; a:0, b:1);
mapping!(map3, TernaryMapping, TernaryOp, 3; a:0, b:1, c:2);

impl<T, U> Work<T, U> for ()
where
    T: PacketElement,
    U: PacketElement,
{
    fn describe<const N: usize>(
        domain: &impl Layout,
        strides: impl Fn(usize) -> [usize; N],
    ) -> Result<MapWork, crate::launch::LaunchError> {
        work(domain, strides, <T as VectorElement<16>>::VALUES)
    }
}

#[inline(always)]
pub(crate) unsafe fn select<I: MemoryValue, T>(
    condition: &impl Memory<I>,
    on_true: &impl Memory<T>,
    on_false: &impl Memory<T>,
    output: &impl Memory<T, Access: Writable>,
    domain: &impl Layout,
    strides: impl Fn(usize) -> [usize; 3],
    selected: impl Fn(I) -> bool,
) where
    T: PacketElement,
{
    if domain.numel() == 0 {
        return;
    }
    // Load only the selected branch, including within an output packet.
    // Mask and value widths are independent; no input is vector-loaded.
    let value = #[inline(always)]
    |[mask, a, b]: [usize; 3]| {
        if selected(condition.get(mask)) {
            on_true.get(a)
        } else {
            on_false.get(b)
        }
    };
    let scalar = |at, offsets| output.set(at, value(offsets));
    let width = <T as VectorElement<16>>::VALUES;
    let run = select_run(domain, &strides, width);
    if cfg!(any(clumsy_cuda, clumsy_hip, clumsy_spirv))
        && (!packet_proof(domain.numel(), run, width).possible || !output.is_aligned_by(16))
    {
        self::scalar(domain, &strides, scalar);
        return;
    }
    let (prefix, worker) = packets(
        domain,
        &strides,
        run,
        0,
        width,
        #[inline(always)]
        |at, offsets| {
            let values = <T as VectorElement<16>>::gather(
                #[inline(always)]
                |lane| value(core::array::from_fn(|i| offsets[i] + lane * run.inputs[i])),
            );
            store_values::<false, _>(&output.offset_elements(at), values.as_ref(), run.output_stride);
        },
    );
    tail(domain, &strides, run, prefix, worker, &scalar);
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    #[test]
    fn bounded_scalar_workers_cover_tails_and_preserve_wide_offsets() {
        for len in [0, 1, 2, 31, 32, 33, 69, 70, 71, 255, 256, 257, 1001] {
            for stride in [1, 3, 17, 32, 70, 256, 512] {
                let mut visits = std::vec![0u8; len];
                for worker in 0..stride {
                    linear_bounded_at(len, worker, stride, |at| visits[at] += 1);
                }
                assert!(visits.iter().all(|&n| n == 1), "len={len}, stride={stride}");
            }
        }
        #[cfg(target_pointer_width = "64")]
        {
            let high = 1usize << 34;
            let layout = crate::Strided::new([2, 3], [high, 7]);
            let mut actual = [0; 6];
            for worker in 0..3 {
                linear_bounded_at(6, worker, 3, |at| {
                    actual[at] = unsafe { offsets_unchecked(at, &layout, |axis| [layout.stride(axis)])[0] };
                });
            }
            assert_eq!(actual, [0, 7, 14, high, high + 7, high + 14]);
        }
    }

    #[test]
    fn bounded_scalar_workers_keep_last_advance_and_wide_fallback() {
        let limit = i32::MAX as usize;
        for (len, start, stride, expected, end) in [
            (limit, limit - 1, limit, std::vec![limit - 1], 2 * limit - 1),
            (limit, limit - 2, 1, std::vec![limit - 2, limit - 1], limit),
            (limit + 1, limit, 3, std::vec![limit], limit + 3),
            (3, 1, limit + 1, std::vec![1], limit + 2),
            (3, usize::MAX, 1, std::vec![], usize::MAX),
        ] {
            let mut visited = std::vec![];
            let stopped = linear_bounded_at(len, start, stride, |at| visited.push(at));
            assert_eq!(visited, expected);
            assert_eq!(stopped, end);
        }
    }

    #[test]
    fn flat_ternary_packets_preserve_fma_tails_and_guards() {
        use crate::{
            Contiguous,
            memory::Global,
            ops::Fma,
        };
        #[repr(align(64))]
        struct Aligned([f32; 288]);
        let a = Aligned(core::array::from_fn(|i| i as f32 / 4.));
        let b = Aligned(core::array::from_fn(|i| (i + 1) as f32 / 8.));
        let c = Aligned(core::array::from_fn(|i| -(i as f32) / 16.));
        for len in [0, 1, 4, 7, 8, 9, 15, 16, 19, 267] {
            for origin in [0, 1] {
                let mut output = Aligned([-999.; 288]);
                let input = Global::new(a.0.as_ptr().wrapping_add(origin));
                let multiplier = Global::new(b.0.as_ptr());
                let addend = Global::new(c.0.as_ptr());
                let out = Global::new_mut(output.0.as_mut_ptr().wrapping_add(4));
                // CPU preselection exercises the shared fixed body and checks
                // the same proof before falling back for the misaligned input.
                unsafe {
                    map3::<f32, f32, true>(
                        &Fma::default(),
                        &input,
                        &multiplier,
                        &addend,
                        &out,
                        &Contiguous::new(len),
                        |_| [1; 3],
                    );
                }
                for at in 0..len {
                    assert_eq!(output.0[4 + at], a.0[origin + at] * b.0[at] + c.0[at]);
                }
                assert!(output.0[..4].iter().chain(&output.0[4 + len..]).all(|&v| v == -999.));
            }
        }
    }

    #[test]
    fn contiguous_byte_workers_cover_equal_and_different_widths() {
        use RelativeOffset::Bytes;
        for len in [0, 1, 17, 67, 287] {
            for stride in [1, 3, 70, 512, usize::MAX] {
                for (input_bytes, output_bytes) in [(4, 4), (8, 8), (4, 1), (1, 8)] {
                    let visits = core::cell::RefCell::new(std::vec![0u8;len]);
                    for worker in 0..stride.min(len + 1) {
                        linear_bytes_at::<3>(len, worker, stride, input_bytes, output_bytes, |at, inputs| {
                            let Bytes(at) = at else {
                                panic!("expected byte offset");
                            };
                            let index = at / output_bytes;
                            assert!(index >= worker && (index - worker) % stride == 0);
                            assert_eq!(inputs, [Bytes(index * input_bytes); 3]);
                            visits.borrow_mut()[index] += 1;
                        });
                    }
                    assert!(visits.borrow().iter().all(|&count| count == 1));
                }
            }
        }
        // Wide valid extents and inactive workers must not wrap a byte cursor.
        for (input_bytes, output_bytes) in [(8, 8), (8, 1), (1, 8)] {
            let len = isize::MAX as usize / 8;
            let visits = core::cell::Cell::new(0);
            linear_bytes_at::<2>(len, len - 1, usize::MAX, input_bytes, output_bytes, |at, inputs| {
                assert_eq!(at, Bytes((len - 1) * output_bytes));
                assert_eq!(inputs, [Bytes((len - 1) * input_bytes); 2]);
                visits.set(visits.get() + 1);
            });
            assert_eq!(visits.get(), 1);
            linear_bytes_at::<2>(len, usize::MAX, usize::MAX, input_bytes, output_bytes, |_, _| {
                panic!("inactive worker")
            });
        }
    }

    #[test]
    fn scalar_bytes_scales_selected_input_and_output_offsets() {
        use RelativeOffset::Bytes;
        let domain = crate::Strided::new([1, 2, 3], [usize::MAX, 5, 1]);
        let visited = core::cell::RefCell::new(std::vec::Vec::new());
        unsafe {
            scalar_bytes(
                &domain,
                |axis| [domain.stride(axis), [usize::MAX, 0, 1][axis]],
                4,
                8,
                |at, inputs| visited.borrow_mut().push((at, inputs)),
            );
        }
        assert_eq!(
            *visited.borrow(),
            [
                (Bytes(0), [Bytes(0), Bytes(0)]),
                (Bytes(8), [Bytes(4), Bytes(4)]),
                (Bytes(16), [Bytes(8), Bytes(8)]),
                (Bytes(24), [Bytes(20), Bytes(0)]),
                (Bytes(32), [Bytes(24), Bytes(4)]),
                (Bytes(40), [Bytes(28), Bytes(8)])
            ]
        );
    }

    #[test]
    fn type_erased_memory_info_proves_only_required_packet_alignments() {
        use crate::memory::MemoryCapabilities;
        use core::cell::Cell;

        struct Info {
            aligned: bool,
            queries: Cell<u32>,
        }
        impl MemoryInfo for Info {
            fn capabilities(&self) -> MemoryCapabilities {
                MemoryCapabilities::NONE
            }
            fn dtype(&self) -> Option<crate::DType> {
                None
            }
            fn element_layout(&self) -> core::alloc::Layout {
                core::alloc::Layout::new::<u32>()
            }
            fn is_aligned_by(&self, bytes: usize) -> bool {
                assert_eq!(bytes, 16);
                self.queries.set(self.queries.get() + 1);
                self.aligned
            }
        }

        let broadcast = Info {
            aligned: false,
            queries: Cell::new(0),
        };
        let aligned = Info {
            aligned: true,
            queries: Cell::new(0),
        };
        let unaligned = Info {
            aligned: false,
            queries: Cell::new(0),
        };
        let output = Info {
            aligned: true,
            queries: Cell::new(0),
        };
        let proof = PacketProof {
            possible: true,
            alignment: 0b10,
            arity: 2,
            width: 4,
        };

        // An unaligned broadcast has no vector load and must be ignored.
        assert!(proof.accepts(&[&broadcast, &aligned], &output, 4, 4));
        assert_eq!(broadcast.queries.get(), 0);
        assert_eq!(aligned.queries.get(), 1);
        assert_eq!(output.queries.get(), 1);

        let work = MapWork {
            elements: 32,
            packets: 8,
            tail: 0,
            proof,
        };
        assert_eq!(
            work.for_memories::<u32, u32>(&[&broadcast, &aligned], &output)
                .unwrap()
                .packet_jobs(),
            8
        );
        assert_eq!(
            work.for_memories::<u32, u32>(&[&broadcast, &unaligned], &output)
                .unwrap()
                .packet_jobs(),
            0
        );
        assert_eq!(
            work.for_memories::<u32, u64>(&[&broadcast, &aligned], &output)
                .unwrap()
                .packet_jobs(),
            0
        );
        assert!(work.for_memories::<u32, u32>(&[&aligned], &output).is_err());
    }

    #[test]
    fn scalar_packet_and_cpu_cascade_schedules_visit_each_point_once() {
        for rows in 1..=4 {
            for columns in 1..=67 {
                for transposed in [false, true] {
                    let (dims, steps) = if transposed {
                        ([columns, rows], [1, columns + 8])
                    } else {
                        ([rows, columns], [columns + 8, 1])
                    };
                    let layout = crate::Strided::new(dims, steps);
                    let n = rows * columns;
                    let run = unsafe { select_run(&layout, &|axis| [steps[axis]; 2], 4) };
                    for widths in [&[4][..], &[16, 8, 4][..], &[8][..], &[32, 16, 8][..]] {
                        for stride in [1, 2, 3, 7, 32, 128, 512] {
                            let mut visits = std::vec![0u8;n];
                            let mut prefix = 0;
                            let mut tail_workers: std::vec::Vec<_> = (0..stride).collect();
                            for &width in widths {
                                let per_run = (run.len - prefix) / width;
                                // An empty packet phase starts tails at the ordinary
                                // worker index, exactly as packets() does.
                                for (worker, lane) in tail_workers.iter_mut().enumerate() {
                                    *lane = worker;
                                }
                                if per_run == 0 {
                                    continue;
                                }
                                let jobs = n / run.len * per_run;
                                for (worker, lane) in tail_workers.iter_mut().enumerate() {
                                    let end = linear_at(jobs, worker, stride, |job| {
                                        let at = position(job, per_run, width, prefix, run, n);
                                        for lane in 0..width {
                                            visits[at + lane * run.output_stride] += 1;
                                        }
                                    });
                                    *lane = end - jobs;
                                }
                                let mut sorted = tail_workers.clone();
                                sorted.sort_unstable();
                                assert_eq!(sorted, (0..stride).collect::<std::vec::Vec<_>>());
                                prefix += per_run * width;
                            }
                            let per_run = run.len - prefix;
                            if per_run != 0 {
                                for &worker in &tail_workers {
                                    linear_at(n / run.len * per_run, worker, stride, |job| {
                                        visits[position(job, per_run, 1, prefix, run, n)] += 1
                                    });
                                }
                            }
                            assert!(
                                visits.iter().all(|&v| v == 1),
                                "rows={rows} columns={columns} stride={stride} widths={widths:?}"
                            );
                            visits.fill(0);
                            for worker in 0..stride {
                                linear_at(n, worker, stride, |at| visits[at] += 1);
                            }
                            assert!(visits.iter().all(|&v| v == 1));
                        }
                    }
                }
            }
        }
        linear_at(0, 0, 1, |_| panic!("empty work must not call the operation"));
    }

    #[test]
    fn partial_workgroup_workers_cover_scalar_packets_and_tails() {
        // A 70-item HSA grid with nominal groups of 64 has 70 workers, not 128.
        // 287 values exercise 71 packet jobs, a second iteration and three tails.
        let stride = 70;
        for (len, width) in [(140, 1), (287, 4)] {
            let layout = crate::Contiguous::new(len);
            let run = unsafe { select_run(&layout, &|_| [1], width) };
            let jobs = len / width;
            let mut visits = std::vec![0u8;len];
            for worker in 0..stride {
                let end = linear_at(jobs, worker, stride, |job| {
                    let at = position(job, jobs, width, 0, run, len);
                    for lane in 0..width {
                        visits[at + lane] += 1;
                    }
                });
                linear_at(len % width, end - jobs, stride, |tail| visits[jobs * width + tail] += 1);
            }
            assert!(visits.iter().all(|&v| v == 1), "len={len} width={width}");
        }
    }

    #[test]
    fn gpu_packet_proof_is_sound_against_independent_coordinate_and_address_oracles() {
        for width in [2, 4, 8, 16] {
            for rows in 1..=4 {
                for columns in 1usize..=33 {
                    let n = rows * columns;
                    let bytes = 16 / width;
                    let cases = [
                        [columns, 1],
                        [columns + 1, 1],
                        [columns.div_ceil(width) * width + width, 1],
                        [0, 1],
                        [1, 0],
                        [2 * columns + 5, 2],
                        [0, 0],
                        [1, rows + 3],
                    ];
                    for sa in cases {
                        for sb in cases {
                            let layout = crate::Strided::new([rows, columns], sa);
                            let run = unsafe { select_run(&layout, &|axis| [sa[axis], sb[axis]], width) };
                            let proof = packet_proof(n, run, width);
                            for a_offset in [0, 1] {
                                for b_offset in [0, 1] {
                                    for out_offset in [0, 1] {
                                        let addresses = [0x1000 + a_offset * bytes, 0x2000 + b_offset * bytes];
                                        let destination = 0x3000 + out_offset * bytes;
                                        if !proof.accepts_addresses(&addresses, destination, bytes, bytes) {
                                            continue;
                                        }
                                        assert_eq!(run.output_stride, 1);
                                        let per = run.len / width;
                                        if per == 0 {
                                            continue;
                                        }
                                        for job in 0..n / run.len * per {
                                            let at = position(job, per, width, 0, run, n);
                                            assert_eq!((destination + at * bytes) % 16, 0);
                                            for (input, steps) in [sa, sb].into_iter().enumerate() {
                                                let offset = |q: usize| q / columns * steps[0] + q % columns * steps[1];
                                                if run.inputs[input] != 0 {
                                                    assert_eq!((addresses[input] + offset(at) * bytes) % 16, 0);
                                                }
                                                for lane in 0..width {
                                                    assert_eq!(
                                                        offset(at + lane),
                                                        offset(at) + lane * run.inputs[input]
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
