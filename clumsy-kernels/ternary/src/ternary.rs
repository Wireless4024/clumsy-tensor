//! Three-input traversal and conditional selection. Inline prepared axes or external U64 metadata
//! preserve three independent input strides, origins and broadcasting.
use clumsy_compute::launch::LaunchContext;
use clumsy_compute::work::{
    LazyFnWork,
    LazyWork,
};
use clumsy_compute::{
    Contiguous,
    PacketElement,
    RawTensor,
    element::{
        Axes as AxisValues,
        MemoryAxes,
        offsets_unchecked,
        packet::Axes,
    },
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
        Writable,
    },
    raw_tensor::InlineSchedule,
};
#[cfg(clumsy_host)]
use clumsy_compute::{
    VectorElement,
    launch::{
        LaunchError,
        LaunchPlan,
        PlanResult,
    },
    memory::MemoryInfo,
};

/// Nonzero integer masks select true, zero selects false. Masks are never cast
/// through floating point; negative I64 values also select true.
pub trait WhereMask: MemoryValue {
    fn selected(self) -> bool;
}
macro_rules! masks {($($ty:ty),+) => {$(impl WhereMask for $ty {#[inline(always)] fn selected(self)->bool {self!=0}})+};}
masks!(u8, u16, u32, i64);

/// A flat packet means all inputs are contiguous with the same count. Prepared
/// inline axes travel by value; otherwise axes holds rank dimensions, mask
/// strides, true strides, then false strides, all in elements. Start offsets
/// are applied to the three pointers by the caller. Non-flat inline geometry
/// must carry both prepared count and input-span proofs.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct WhereArgs<I, T> {
    pub condition: Global<I>,
    pub on_true: Global<T>,
    pub on_false: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub axes: Axes<6>,
}
impl<I, T> Copy for WhereArgs<I, T> {}
impl<I, T> Clone for WhereArgs<I, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<I, T> WhereArgs<I, T> {
    pub fn new(condition: *const I, on_true: *const T, on_false: *const T, output: *mut T, len: usize) -> Self {
        Self {
            condition: Global::new(condition),
            on_true: Global::new(on_true),
            on_false: Global::new(on_false),
            output: Global::new_mut(output),
            len: len as u64,
            axes: Axes::flat(),
        }
    }
    pub fn with_strides(mut self, axes: *const u64, rank: usize) -> Self {
        self.axes = if rank == 0 {
            Axes::flat()
        } else {
            Axes::external(Global::new(axes), rank)
        };
        self
    }
    pub fn with_inline(mut self, axes: Axes<6>) -> Self {
        assert!(axes.is_contiguous() || axes.has_narrow_dividers());
        self.axes = axes;
        self
    }
}
pub trait WhereKernel<T: MemoryValue>: WhereMask {
    /// Any packet: flat, prepared inline or external. A large dense output is
    /// stored in packets.
    const KERNEL: clumsy_compute::TypedKernel<WhereArgs<Self, T>>;
    /// Flat packets only: one scalar job per output element.
    const CONTIGUOUS: clumsy_compute::TypedKernel<WhereArgs<Self, T>>;
    /// Prepared inline axes on a grid-stride loop, which a capped grid can run.
    const INLINE_GRID_STRIDE1: clumsy_compute::TypedKernel<WhereArgs<Self, T>>;
}

/// FMA and conditional selection share the same prepared traversal, on the
/// schedule their entry names.
#[inline(always)]
pub(crate) fn prepared_work(
    len: u64,
    schedule: InlineSchedule,
    execute: impl FnOnce(InlineSchedule),
) -> impl LazyWork<Output = ()> {
    LazyFnWork::new(
        #[inline(always)]
        move || execute(schedule),
        #[inline(always)]
        move |context: &LaunchContext<'_>| clumsy_compute::raw_tensor::plan_inline_strided(len, schedule, 4, context),
    )
}

#[clumsy_compute::kernel(plan)]
pub fn plan<I, T>(args: &WhereArgs<I, T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.axes.has_narrow_dividers() {
        prepared_work(args.len, InlineSchedule::Tiles2, |_| {}).launch_plan(context)
    } else {
        LaunchPlan::linear(args.len, 256, 4, context)
    }
}
/// The contiguous entries' metadata predicate: one job per output element.
#[clumsy_compute::kernel(plan)]
pub fn admit_contiguous<I, T>(args: &WhereArgs<I, T>) -> Result<u64, LaunchError> {
    if args.len != 0 && !args.axes.is_contiguous() {
        return Err(LaunchError::InvalidWork("contiguous entry requires contiguous inputs"));
    }
    Ok(args.len)
}
/// The prepared-index entries' metadata predicate: the packet's element count,
/// on axes it carries inline with their dividers.
#[clumsy_compute::kernel(plan)]
pub fn admit_inline<I, T>(args: &WhereArgs<I, T>) -> Result<u64, LaunchError> {
    if args.len != 0 && !args.axes.has_narrow_dividers() {
        return Err(LaunchError::InvalidWork(
            "inline-strided entry requires prepared bounded axes",
        ));
    }
    Ok(args.len)
}
/// Flat scalar selection over the admitted jobs.
#[clumsy_compute::kernel(plan)]
pub fn plan_contiguous<I, T>(args: &WhereArgs<I, T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(admit_contiguous(args)?, 256, 4, context)
}
/// Prepared scalar indexing with one value per grid-stride iteration.
#[clumsy_compute::kernel(plan)]
pub fn plan_inline_grid_stride1<I, T>(args: &WhereArgs<I, T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    prepared_work(admit_inline(args)?, InlineSchedule::GridStride1, |_| {}).launch_plan(context)
}
const PACKET_CUTOFF: u64 = 4096;
#[inline(always)]
fn scalar_output<I, T>(cuda: bool) -> bool {
    // Byte masks selecting words benefit from coalesced scalar reads on CUDA.
    // Share the policy with the host planner so both count the same workers.
    cuda && size_of::<I>() == 1 && size_of::<T>() == 4
}
/// Dense selection packetizes only output stores, except CUDA byte masks with
/// four-byte values, which use scalar workers. Input alignment is irrelevant;
/// RawTensor::select falls back to scalar jobs when the output is not aligned.
/// Packet schedules count packet and rotated scalar-tail workers, rather than elements.
#[clumsy_compute::kernel(plan)]
pub fn plan_packets<I, T: MemoryValue + VectorElement<16>>(
    args: &WhereArgs<I, T>,
    work: &(),
    context: &LaunchContext<'_>,
) -> PlanResult {
    if scalar_output::<I, T>(context.gpu.backend == clumsy_compute::launch::Backend::Cuda)
        || args.axes.has_narrow_dividers()
        || args.axes.rank() != 0
        || args.len <= PACKET_CUTOFF
        || !args.output.is_aligned_by(16)
    {
        return plan(args, work, context);
    }
    let width = <T as VectorElement<16>>::VALUES as u64;
    LaunchPlan::linear(args.len / width + args.len % width, 256, 4, context)
}
/// Shared dense output scheduling and joint three-input projection.
/// # Safety
/// The packet is flat or external and describes len logical elements and valid
/// input offsets. Prepared inline execution has already been selected by the
/// caller. All metadata, output storage and execution satisfy map's contract.
#[inline(always)]
pub(crate) unsafe fn generate<T: MemoryValue, const ROWS: usize, const CAPACITY: usize>(
    output: impl Memory<T, Access: Writable>,
    axes: Axes<ROWS, CAPACITY>,
    len: usize,
    value: impl Fn([usize; 3]) -> T,
) {
    generate_into(
        output,
        axes,
        len,
        #[inline(always)]
        |indices, destination| destination.store(value(indices)),
    );
}
/// Destination-writing projection retaining the same logical domain.
/// # Safety
/// generate's contract applies; the callback initializes each selected output.
#[inline(always)]
pub(crate) unsafe fn generate_into<
    T: MemoryValue,
    M: Memory<T, Access: Writable>,
    const ROWS: usize,
    const CAPACITY: usize,
>(
    output: M,
    axes: Axes<ROWS, CAPACITY>,
    len: usize,
    value: impl Fn([usize; 3], M),
) {
    if len == 0 {
        return;
    }
    let rank = axes.rank();
    let output = RawTensor::new(output, Contiguous::new(len));
    if rank == 0 {
        output.generate_into(
            #[inline(always)]
            |at, destination| value([at; 3], destination),
        );
    } else {
        let axes = axes.external_handle();
        let a = axes.offset_elements(rank);
        let b = axes.offset_elements(2 * rank);
        let c = axes.offset_elements(3 * rank);
        let dims = MemoryAxes::new(&axes, rank);
        let a = MemoryAxes::new(&a, rank);
        let b = MemoryAxes::new(&b, rank);
        let c = MemoryAxes::new(&c, rank);
        let domain = (len, dims, a);
        output.generate_into(
            #[inline(always)]
            |at, destination| {
                value(
                    offsets_unchecked(
                        at,
                        &domain,
                        #[inline(always)]
                        |axis| [a.get_unchecked(axis), b.get_unchecked(axis), c.get_unchecked(axis)],
                    ),
                    destination,
                )
            },
        );
    }
}
/// # Safety
/// Input extents and every metadata address/offset must be valid for the logical
/// count, which fits usize. Nonempty shapes have nonzero dimensions. Output is
/// dense, disjoint from inputs and metadata, and covers len valid T values.
/// Non-flat inline packets carry prepared count and input-span proofs; otherwise
/// non-flat metadata is external. Native GPU execution uses the entry's typed plan; CPU invokes once.
#[inline(always)]
pub unsafe fn map<I: WhereMask, T: MemoryValue>(args: &impl WhereArgsView<I, T>) {
    if args.axes().has_narrow_dividers() {
        map_inline(args, InlineSchedule::Tiles2);
        return;
    }
    generate(
        args.output(),
        args.axes(),
        args.len() as usize,
        #[inline(always)]
        |indices| {
            if args.condition().get(indices[0]).selected() {
                args.on_true().get(indices[1])
            } else {
                args.on_false().get(indices[2])
            }
        },
    );
}

/// Flat scalar selection. Only the selected value is read, and the axes are
/// not read at all.
/// # Safety
/// map's contract for a flat packet.
#[inline(always)]
pub unsafe fn map_contiguous<I: WhereMask, T: MemoryValue>(args: &impl WhereArgsView<I, T>) {
    let len = args.len() as usize;
    if len == 0 {
        return;
    }
    RawTensor::new(args.output(), Contiguous::new(len)).generate(
        #[inline(always)]
        |at| {
            if args.condition().get(at).selected() {
                args.on_true().get(at)
            } else {
                args.on_false().get(at)
            }
        },
    );
}
/// Prepared scalar indexing on the schedule the entry names.
/// # Safety
/// map's contract for a packet with prepared inline axes, and the schedule's
/// launch geometry.
#[inline(always)]
pub unsafe fn map_inline_schedule<I: WhereMask, T: MemoryValue>(
    args: &impl WhereArgsView<I, T>,
    schedule: InlineSchedule,
) {
    clumsy_compute::device_assume!(args.axes().has_narrow_dividers(), "where_inline_layout");
    map_inline(args, schedule);
}

// RawTensor owns the prepared traversal. The typed callback preserves
// selected-only value reads, bit copies and nonzero integer-mask truth.
#[inline(always)]
unsafe fn map_inline<I: WhereMask, T: MemoryValue>(args: &impl WhereArgsView<I, T>, schedule: InlineSchedule) {
    prepared_work(
        args.len(),
        schedule,
        #[inline(always)]
        |schedule| {
            let packet = args.axes();
            let rank = packet.rank();
            let axes = packet.inline_planes();
            let len = args.len() as usize;
            let output = RawTensor::new(args.output(), Contiguous::new(len));
            output
                .generate_inline_strided::<3, 0, u32>(
                    (len, (rank, &axes[0]), (rank, &axes[1])),
                    #[inline(always)]
                    |axis| [axes[1][axis], axes[2][axis], axes[3][axis]],
                    [&axes[4], &axes[5]],
                    schedule,
                    #[inline(always)]
                    |offsets| {
                        if args.condition().get(offsets[0] as usize).selected() {
                            args.on_true().get(offsets[1] as usize)
                        } else {
                            args.on_false().get(offsets[2] as usize)
                        }
                    },
                )
                .execute();
        },
    )
    .execute();
}
#[inline(always)]
unsafe fn map_packets<I: WhereMask, T: PacketElement>(args: &impl WhereArgsView<I, T>) {
    let len = args.len() as usize;
    let rank = args.axes().rank();
    if len == 0 {
        return;
    }
    // Prepared strided work uses the shared scalar schedule. External wide
    // layouts retain the full-width decoder without device packet discovery.
    if scalar_output::<I, T>(cfg!(clumsy_cuda)) || rank != 0 || len <= PACKET_CUTOFF as usize {
        map(args);
        return;
    }
    let output = RawTensor::new(args.output(), Contiguous::new(len));
    let condition = RawTensor::new(args.condition(), Contiguous::new(len));
    let on_true = RawTensor::new(args.on_true(), Contiguous::new(len));
    let on_false = RawTensor::new(args.on_false(), Contiguous::new(len));
    condition.select(
        &on_true,
        &on_false,
        &output,
        #[inline(always)]
        |mask| mask.selected(),
    );
}

macro_rules! entries {
    ($map:ident,$plan:ident;$mask:ident:$I:ty;$($tag:ident:$T:ty),+) => {$(paste::paste! {
        #[clumsy_compute::kernel(launch=crate::ternary::$plan,selection=[<clumsy_where_ $mask _ $tag>],
            shader_exclude="prepared Tiles2 packets require an exact uncapped grid")]
        /// # Safety
        /// ternary::map's source, metadata, output and execution contract.
        pub unsafe fn [<clumsy_where_ $mask _ $tag>](args:WhereArgs<$I,$T>) {$map(&args);}
        #[clumsy_compute::kernel(launch=crate::ternary::plan_contiguous,admit=crate::ternary::admit_contiguous,selection=[<clumsy_where_ $mask _ $tag>])]
        /// # Safety
        /// ternary::map_contiguous's flat source, output and execution contract.
        pub unsafe fn [<clumsy_where_ $mask _ $tag _contiguous>](args:WhereArgs<$I,$T>) {map_contiguous(&args);}
        #[clumsy_compute::kernel(launch=crate::ternary::plan_inline_grid_stride1,admit=crate::ternary::admit_inline,selection=[<clumsy_where_ $mask _ $tag>])]
        /// # Safety
        /// ternary::map_inline_schedule's metadata, IO and grid-stride contract.
        pub unsafe fn [<clumsy_where_ $mask _ $tag _inline_grid_stride1>](args:WhereArgs<$I,$T>) {
            if args.len==0 {return;}
            map_inline_schedule(&args,InlineSchedule::GridStride1);
        }
        impl WhereKernel<$T> for $I {
            const KERNEL:clumsy_compute::TypedKernel<WhereArgs<Self,$T>>=[<clumsy_where_ $mask _ $tag>]::TYPED;
            const CONTIGUOUS:clumsy_compute::TypedKernel<WhereArgs<Self,$T>>=[<clumsy_where_ $mask _ $tag _contiguous>]::TYPED;
            const INLINE_GRID_STRIDE1:clumsy_compute::TypedKernel<WhereArgs<Self,$T>>=[<clumsy_where_ $mask _ $tag _inline_grid_stride1>]::TYPED;
        }
    })+};
}
// The operation suffix names mask storage: kernel-where-u8 uses U8 masks.
// dtype-* selects value storage. Coverage is exactly these declared pairs;
// neither selector implies additional mask/value combinations.
macro_rules! values {
    ($($mask:ident:$I:ty),+) => {$(entries!(map_packets,plan_packets;$mask:$I;f32:f32,f64:f64,f16:clumsy_compute::F16,bf16:clumsy_compute::BF16,u8:u8,u16:u16,u32:u32,i64:i64);)+};
}
values!(u8:u8,u16:u16,u32:u32,i64:i64);

#[cfg(feature = "bigdecimal")]
macro_rules! decimals {
    ($($mask:ident:$I:ty),+) => {$(entries!(map,plan;$mask:$I;decimal128:clumsy_compute::BigDecimal<3>,decimal512:clumsy_compute::BigDecimal<15>);)+};
}
#[cfg(feature = "bigdecimal")]
decimals!(u8:u8,u16:u16,u32:u32,i64:i64);
