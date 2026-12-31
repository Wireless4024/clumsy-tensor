//! Binary argument views supply tensors; RawTensor owns indexing/IO and operations own arithmetic.
#[cfg(clumsy_host)]
use crate::arguments::BinaryArgs;
use crate::mapping::BinaryTensorConsumer;
use clumsy_compute::{
    Contiguous,
    Layout,
    PacketElement,
    RawTensor,
    memory::{
        Memory,
        MemoryValue,
        ReadWrite,
        Writable,
    },
    ops::BinaryOp,
    work::LazyWork,
};
#[cfg(clumsy_host)]
use clumsy_compute::{
    launch::{
        LaunchContext,
        LaunchDecision,
        LaunchError,
        PlanResult,
    },
    raw_tensor::MapWork,
};

#[clumsy_compute::kernel(plan)]
pub(crate) fn count<T, U, P, R>(args: &BinaryArgs<T, U, P, R>, work: &MapWork) -> Result<(), LaunchError> {
    if args.len != work.elements() {
        return Err(LaunchError::InvalidWork("binary work count differs from arguments"));
    }
    Ok(())
}
/// The contiguous entries' metadata predicate: one job per output element.
#[clumsy_compute::kernel(plan)]
pub fn admit_contiguous<T, U, P, R>(args: &BinaryArgs<T, U, P, R>) -> Result<u64, LaunchError> {
    if args.len != 0 && !args.is_contiguous() {
        return Err(LaunchError::InvalidWork("contiguous entry requires contiguous inputs"));
    }
    Ok(args.len)
}
/// The prepared-index entries' metadata predicate: the packet's element count,
/// on axes it carries inline with their dividers.
#[clumsy_compute::kernel(plan)]
pub fn admit_inline_strided<T, U, P, R>(args: &BinaryArgs<T, U, P, R>) -> Result<u64, LaunchError> {
    if args.len != 0 && !args.is_inline_strided() {
        return Err(LaunchError::InvalidWork(
            "inline-strided entry requires prepared bounded axes",
        ));
    }
    Ok(args.len)
}
/// Flat scalar loop, even for aligned/even narrow inputs. No auto-pack decision.
#[clumsy_compute::kernel(plan)]
pub fn plan_contiguous<T: MemoryValue, U: MemoryValue, R: MemoryValue, P: BinaryOp<T, R, Output = U>>(
    args: &BinaryArgs<T, U, P, R>,
    work: &MapWork,
    context: &LaunchContext<'_>,
) -> PlanResult {
    count(args, work)?;
    if admit_contiguous(args)? == 0 {
        return Ok(LaunchDecision::Skip);
    }
    map_contiguous(&args.parameter, args).launch_plan(context)
}
/// Scalar logical jobs with independently strided inputs; no packet search.
#[clumsy_compute::kernel(plan)]
pub fn plan_strided<T, U, P, R>(
    args: &BinaryArgs<T, U, P, R>,
    work: &MapWork,
    context: &LaunchContext<'_>,
) -> PlanResult {
    count(args, work)?;
    clumsy_compute::raw_tensor::plan_strided(args.len, args.rank(), context)
}
/// The mapper owns the fixed 128-work-item/two-element geometry.
#[clumsy_compute::kernel(plan)]
pub fn plan_inline_strided<T: MemoryValue, U: MemoryValue, R: MemoryValue, P: BinaryOp<T, R, Output = U>>(
    args: &BinaryArgs<T, U, P, R>,
    work: &MapWork,
    context: &LaunchContext<'_>,
) -> PlanResult {
    plan_inline_schedule(args, work, context, clumsy_compute::raw_tensor::InlineSchedule::Tiles2)
}

/// Prepared scalar indexing with one value per grid-stride iteration.
#[clumsy_compute::kernel(plan)]
pub fn plan_inline_grid_stride1<T: MemoryValue, U: MemoryValue, R: MemoryValue, P: BinaryOp<T, R, Output = U>>(
    args: &BinaryArgs<T, U, P, R>,
    work: &MapWork,
    context: &LaunchContext<'_>,
) -> PlanResult {
    plan_inline_schedule(
        args,
        work,
        context,
        clumsy_compute::raw_tensor::InlineSchedule::GridStride1,
    )
}

/// Prepared scalar indexing with two values per grid-stride iteration.
#[clumsy_compute::kernel(plan)]
pub fn plan_inline_grid_stride2<T: MemoryValue, U: MemoryValue, R: MemoryValue, P: BinaryOp<T, R, Output = U>>(
    args: &BinaryArgs<T, U, P, R>,
    work: &MapWork,
    context: &LaunchContext<'_>,
) -> PlanResult {
    plan_inline_schedule(
        args,
        work,
        context,
        clumsy_compute::raw_tensor::InlineSchedule::GridStride2,
    )
}

#[clumsy_compute::kernel(plan)]
fn plan_inline_schedule<T: MemoryValue, U: MemoryValue, R: MemoryValue, P: BinaryOp<T, R, Output = U>>(
    args: &BinaryArgs<T, U, P, R>,
    work: &MapWork,
    context: &LaunchContext<'_>,
    schedule: clumsy_compute::raw_tensor::InlineSchedule,
) -> PlanResult {
    count(args, work)?;
    if admit_inline_strided(args)? == 0 {
        return Ok(LaunchDecision::Skip);
    }
    map_inline_schedule(&args.parameter, args, schedule).launch_plan(context)
}

/// Validate packet IO at the effective addresses before planning packet/tail jobs.
/// The supplied work was described from these exact layouts on the host.
#[clumsy_compute::kernel(plan)]
pub fn plan_packet128<T: MemoryValue, U: MemoryValue, R: MemoryValue, P: BinaryOp<T, R, Output = U>>(
    args: &BinaryArgs<T, U, P, R>,
    work: &MapWork,
    context: &LaunchContext<'_>,
) -> PlanResult {
    count(args, work)?;
    if args.len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let work = work.for_memories::<T, U>(&[&args.lhs, &args.rhs], &args.output)?;
    if work.packet_jobs() == 0 {
        return Err(LaunchError::InvalidWork(
            "packet entry requires proved aligned packet IO",
        ));
    }
    context.linear(work.jobs(), 256, 4)
}

/// Operator-owned binary arithmetic domain. Left storage `T`, right storage `R`
/// and `O::Output` are independent; the family introduces no working cast or
/// rounding boundary. The configured operation owns evaluation and narrowing.
///
/// | Signature / operation | Working domain and stored result |
/// | --- | --- |
/// | F32/F64 Add, Sub, Mul | The same-width Compute algebraic operator; its configured arithmetic policy applies. |
/// | F16 Add, Sub, Mul | CUDA uses F16's configured FMA identities (native half, or Full F64 / Approx F32 fallback); other targets use native F16 when eligible, otherwise F32 then F16. |
/// | BF16 Add, Sub, Mul | F32-working FMA identities followed by BF16 rounding, including the signed-zero addend; no native single-round BF16 FMA contract. |
/// | BF16 + F32 -> BF16 | Widen the left value to F32, add the unchanged right value, then round once to BF16. |
/// | F16/BF16 Div | Decode both inputs to F32, apply the configured Full/Approx division leaf, then narrow the result. |
/// | F32/F64 Div | Apply the configured same-width division leaf; F64 Approx uses Full. Integer rounding configuration has no effect on these floats. |
/// | C64/C128 arithmetic | Compute's `Complex` operators own overflow recovery and division precision. A matching real operand in either position preserves the complex result type. |
/// | Floating Maximum/Minimum | Return a stored NaN operand before arithmetic; narrow non-NaNs compare in exact F32 and convert the selected result back. |
/// | Integer Maximum/Minimum | Compare and select in the input integer type. |
/// | Comparisons -> U8 | The input type's PartialEq/PartialOrd result becomes 0 or 1. |
/// | U8 BitAnd/BitOr | U8 bitwise arithmetic and output. |
/// | Decimal / custom operations | The operation's storage and scratch contract; the family adds no floating intermediate. Decimal exports are host-only. |
///
/// Contiguous, strided, inline and explicit packet recipes use this adapter.
/// Packet IO changes transfer width while retaining `scalar_into` for each lane.
/// The adaptive `map` API forwards the operation directly to preserve its custom
/// vector hooks; those hooks own their working domain as part of BinaryOp.
/// Gradient storage is a separate choice: Compute's narrow backward rules return
/// F32 gradients. This forward adapter selects neither a gradient type nor a VJP.
// Constructed only by the unsafe mapping entries, which establish the IO contract.
struct OperatorDomain<'a, O>(&'a O);
impl<T: MemoryValue, R: MemoryValue, O: BinaryOp<T, R>> BinaryOp<T, R> for OperatorDomain<'_, O>
where
    O::Output: MemoryValue,
{
    type Output = O::Output;
    type Scratch = O::Scratch;
    const COMPLEX: bool = O::COMPLEX;
    #[inline(always)]
    fn scalar(&self, a: T, b: R) -> Self::Output {
        self.0.scalar(a, b)
    }
    #[inline(always)]
    unsafe fn scalar_with_scratch<M: Memory<Self::Scratch, Access = ReadWrite>>(
        &self,
        a: T,
        b: R,
        scratch: M,
    ) -> Self::Output {
        // SAFETY: this adapter overrides scalar_into below. The caller supplies
        // its exclusive scratch; the value adapter supplies local operand/result storage.
        unsafe { self.scalar_from_into_with_scratch(a, b, scratch) }
    }
    #[inline(always)]
    unsafe fn scalar_into<A: Writable>(
        &self,
        a: impl Memory<T>,
        b: impl Memory<R>,
        output: impl Memory<Self::Output, Access = A>,
        scratch: impl Memory<Self::Scratch, Access = ReadWrite>,
    ) where
        T: MemoryValue,
        Self::Output: MemoryValue,
    {
        unsafe {
            self.0.scalar_into(a, b, output, scratch);
        }
    }
}
struct Map<'a, Op>(&'a Op);
impl<T: MemoryValue, U: MemoryValue, Op: BinaryOp<T, Output = U>> BinaryTensorConsumer<T, U> for Map<'_, Op> {
    type Output = ();
    #[inline(always)]
    unsafe fn call<L: Layout, A: Memory<T>, B: Memory<T>, O: Memory<U, Access: Writable>>(
        self,
        lhs: RawTensor<T, L, A>,
        rhs: RawTensor<T, L, B>,
        output: RawTensor<U, Contiguous, O>,
    ) {
        lhs.map2(&rhs, &output, self.0);
    }
}
struct Strided<'a, Op>(&'a Op);
impl<T: MemoryValue, U: MemoryValue, R: MemoryValue, Op: BinaryOp<T, R, Output = U>> BinaryTensorConsumer<T, U, R>
    for Strided<'_, Op>
{
    type Output = ();
    #[inline(always)]
    unsafe fn call<L: Layout, A: Memory<T>, B: Memory<R>, O: Memory<U, Access: Writable>>(
        self,
        lhs: RawTensor<T, L, A>,
        rhs: RawTensor<R, L, B>,
        output: RawTensor<U, Contiguous, O>,
    ) {
        lhs.map2_strided(rhs, output, OperatorDomain(self.0)).execute();
    }
}
/// Adaptive source-level mapping, retaining custom operation vector overrides.
/// # Safety
/// Valid matching dimensions/count and readable inputs; output is dense,
/// writable and disjoint. Noncontiguous layouts satisfy BinaryMapping::with_tensors.
/// All accesses, arithmetic, lifetimes and alignment satisfy RawTensor::map2.
/// No conflicting accesses; one-dimensional CUDA launch, one CPU caller per
/// share of its launch.
#[inline(always)]
pub unsafe fn map<T: MemoryValue, U: MemoryValue>(
    op: &impl BinaryOp<T, Output = U>,
    args: &impl crate::mapping::BinaryMapping<T, U>,
) {
    if args.is_empty() {
        return;
    }
    args.with_tensors(Map(op));
}
/// Shared explicit-role selection for CPU Tensor execution.
/// # Safety
/// map's metadata and IO contract; inline work executes all logical lanes once.
/// A CPU launch may call it once per share: the traversal of every packet
/// form divides the work.
#[inline(always)]
pub unsafe fn map_selected<T: MemoryValue, U: MemoryValue, R: MemoryValue>(
    op: &impl BinaryOp<T, R, Output = U>,
    args: &impl crate::mapping::BinaryMapping<T, U, R>,
) {
    if args.is_empty() {
        return;
    }
    if args.is_contiguous() {
        map_contiguous(op, args).execute();
    } else if args.is_inline_strided() {
        map_inline_strided(op, args).execute();
    } else {
        map_strided(op, args);
    }
}
/// Flat elementwise scalar execution; no alignment/count-based packing branch.
/// # Execution safety
/// Contiguous readable inputs and disjoint writable output span len elements;
/// RawTensor::map2_scalar's lifetime, arithmetic, alignment and execution rules.
#[inline(always)]
pub fn map_contiguous<'a, T: MemoryValue, U: MemoryValue, R: MemoryValue>(
    op: &'a impl BinaryOp<T, R, Output = U>,
    args: &'a impl crate::mapping::BinaryMapping<T, U, R>,
) -> impl LazyWork<Output = ()> + 'a {
    clumsy_compute::device_assert!(args.len() == 0 || args.is_contiguous(), "binary_contiguous_layout");
    let (a, b, out) = args.contiguous_tensors();
    a.map2_contiguous(b, out, OperatorDomain(op))
}
/// Defer the native RawTensor algorithm using host-prepared inline metadata.
/// # Execution safety
/// map's IO contract and the target's `InlineSchedule::Tiles2` geometry apply.
#[inline(always)]
pub fn map_inline_strided<'a, T: MemoryValue, U: MemoryValue, R: MemoryValue>(
    op: &'a impl BinaryOp<T, R, Output = U>,
    args: &'a impl crate::mapping::BinaryMapping<T, U, R>,
) -> impl LazyWork<Output = ()> + 'a {
    map_inline_schedule(op, args, clumsy_compute::raw_tensor::InlineSchedule::Tiles2)
}

/// Prepared scalar indexing with a constant schedule selected by the entry.
/// # Execution safety
/// map_inline_strided's metadata and IO contract applies, with the selected
/// schedule's returned launch geometry and final-counter bounds.
#[inline(always)]
pub fn map_inline_schedule<'a, T: MemoryValue, U: MemoryValue, R: MemoryValue>(
    op: &'a impl BinaryOp<T, R, Output = U>,
    args: &'a impl crate::mapping::BinaryMapping<T, U, R>,
    schedule: clumsy_compute::raw_tensor::InlineSchedule,
) -> impl LazyWork<Output = ()> + 'a {
    clumsy_compute::device_assert!(args.is_inline_strided(), "binary_inline_strided_layout");
    let (rank, axes) = args.prepared_axes();
    let numel = args.len() as usize;
    let lhs = RawTensor::new(args.lhs(), (numel, (rank, &axes[0]), (rank, &axes[1])));
    let rhs = RawTensor::new(args.rhs(), (numel, (rank, &axes[0]), (rank, &axes[2])));
    let output = RawTensor::new(args.output(), Contiguous::new(numel));
    lhs.map2_inline_strided(rhs, output, [&axes[3], &axes[4]], schedule, OperatorDomain(op))
}
/// Execute [`map_inline_schedule`]'s work from a device entry.
/// # Safety
/// `args` hold host-prepared inline-strided metadata, and the work's
/// `LazyWork::execute` contract holds for the selected schedule.
#[inline(always)]
pub unsafe fn execute_inline_schedule<T: MemoryValue, U: MemoryValue, R: MemoryValue>(
    op: &impl BinaryOp<T, R, Output = U>,
    args: &impl crate::mapping::BinaryMapping<T, U, R>,
    schedule: clumsy_compute::raw_tensor::InlineSchedule,
) {
    clumsy_compute::device_assume!(args.is_inline_strided(), "binary_inline_strided_layout");
    map_inline_schedule(op, args, schedule).execute();
}
/// Scalar logical indexing followed by scalar arithmetic, with no packet classification.
/// # Safety
/// map's same metadata, extent, alignment, alias and execution contract applies.
#[inline(always)]
pub unsafe fn map_strided<T: MemoryValue, U: MemoryValue, R: MemoryValue>(
    op: &impl BinaryOp<T, R, Output = U>,
    args: &impl crate::mapping::BinaryMapping<T, U, R>,
) {
    if args.is_empty() {
        return;
    }
    args.with_tensors(Strided(op));
}

struct MapPackets<'a, Op>(&'a Op);
impl<T, U, Op> BinaryTensorConsumer<T, U> for MapPackets<'_, Op>
where
    T: PacketElement,
    U: PacketElement,
    Op: BinaryOp<T, Output = U>,
{
    type Output = ();
    #[inline(always)]
    unsafe fn call<L: Layout, A: Memory<T>, B: Memory<T>, O: Memory<U, Access: Writable>>(
        self,
        lhs: RawTensor<T, L, A>,
        rhs: RawTensor<T, L, B>,
        output: RawTensor<U, Contiguous, O>,
    ) {
        // SAFETY: the entry's caller established the packet proof for
        // these exact views. OperatorDomain retains scalar_into for every lane.
        unsafe {
            lhs.map2_packets(&rhs, &output, &OperatorDomain(self.0));
        }
    }
}

/// Packet IO through the shared mapper with scalar arithmetic per lane.
/// Custom vector hooks are deliberately not part of this execution role.
/// # Safety
/// map's memory, metadata and lifetime contract applies. Native execution
/// additionally requires the exact effective views' map2_work proof to
/// admit packets: equal element widths, aligned dense output, aligned
/// consecutive inputs or scalar broadcasts, and in-bounds scalar tails.
#[inline(always)]
pub unsafe fn map_packet128<T, U>(op: &impl BinaryOp<T, Output = U>, args: &impl crate::mapping::BinaryMapping<T, U>)
where
    T: PacketElement,
    U: PacketElement,
{
    if args.is_empty() {
        return;
    }
    // SAFETY: the caller establishes the mapping and packet-IO contract.
    unsafe {
        args.with_tensors(MapPackets(op));
    }
}
