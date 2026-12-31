//! FMA reference entries. Compute owns working precision, conversion and policy.
//! Native and descriptor-backed entries share the same memory-view/body contract.
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::work::LazyWork;
use clumsy_compute::{
    Contiguous,
    FusedMulAdd,
    RawTensor,
    element::{
        MemoryAxes,
        packet::Axes,
    },
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    ops::{
        Fma,
        TernaryOp,
    },
    raw_tensor::InlineSchedule,
};

/// Rank zero means identical contiguous shapes. Prepared inline axes travel by
/// value; otherwise axes contains rank dimensions followed by three rank-element
/// broadcast stride arrays. Input
/// pointers already include their logical origins; output is dense and disjoint.
/// Non-flat inline geometry must carry both prepared count and input-span proofs.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct FmaArgs<T> {
    pub input: Global<T>,
    pub multiplier: Global<T>,
    pub addend: Global<T>,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub axes: Axes<6>,
    pub parameter: Fma,
}
impl<T> Copy for FmaArgs<T> {}
impl<T> Clone for FmaArgs<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> FmaArgs<T> {
    pub fn new(
        input: *const T,
        multiplier: *const T,
        addend: *const T,
        output: *mut T,
        len: usize,
        parameter: Fma,
    ) -> Self {
        Self {
            input: Global::new(input),
            multiplier: Global::new(multiplier),
            addend: Global::new(addend),
            output: Global::new_mut(output),
            len: len as u64,
            axes: Axes::flat(),
            parameter,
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
pub trait FmaKernel: MemoryValue + FusedMulAdd {
    /// Any packet: flat, prepared inline or external. Dense work uses packets where supported.
    const KERNEL: clumsy_compute::TypedKernel<FmaArgs<Self>>;
    /// Flat packets only: one scalar job per output element.
    const CONTIGUOUS: clumsy_compute::TypedKernel<FmaArgs<Self>>;
    /// Prepared inline axes on a grid-stride loop, which a capped grid can run.
    const INLINE_GRID_STRIDE1: clumsy_compute::TypedKernel<FmaArgs<Self>>;
}
/// Dense work uses map3's common input/output alignment proof and packet/tail
/// count. Prepared strided work uses the shared two-element tiles. External
/// device axes are not host-readable, so keep their scalar bound.
#[clumsy_compute::kernel(plan)]
pub fn plan<T: MemoryValue>(args: &FmaArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.axes.has_narrow_dividers() {
        return crate::ternary::prepared_work(args.len, InlineSchedule::Tiles2, |_| {}).launch_plan(context);
    }
    let jobs = if args.axes.rank() == 0 {
        let len = usize::try_from(args.len).map_err(|_| clumsy_compute::launch::LaunchError::ArithmeticOverflow)?;
        let layout = Contiguous::new(len);
        RawTensor::new(args.input, layout)
            .map3_work(
                &RawTensor::new(args.multiplier, layout),
                &RawTensor::new(args.addend, layout),
                &RawTensor::new(args.output, layout),
            )?
            .jobs()
    } else {
        args.len
    };
    LaunchPlan::linear(jobs, 256, 4, context)
}
/// The contiguous entries' metadata predicate: one job per output element.
#[clumsy_compute::kernel(plan)]
pub fn admit_contiguous<T>(args: &FmaArgs<T>) -> Result<u64, LaunchError> {
    if args.len != 0 && !args.axes.is_contiguous() {
        return Err(LaunchError::InvalidWork("contiguous entry requires contiguous inputs"));
    }
    Ok(args.len)
}
/// The prepared-index entries' metadata predicate: the packet's element count,
/// on axes it carries inline with their dividers.
#[clumsy_compute::kernel(plan)]
pub fn admit_inline<T>(args: &FmaArgs<T>) -> Result<u64, LaunchError> {
    if args.len != 0 && !args.axes.has_narrow_dividers() {
        return Err(LaunchError::InvalidWork(
            "inline-strided entry requires prepared bounded axes",
        ));
    }
    Ok(args.len)
}
/// Flat scalar work over the admitted jobs.
#[clumsy_compute::kernel(plan)]
pub fn plan_contiguous<T>(args: &FmaArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(admit_contiguous(args)?, 256, 4, context)
}
/// Prepared scalar indexing with one value per grid-stride iteration.
#[clumsy_compute::kernel(plan)]
pub fn plan_inline_grid_stride1<T>(args: &FmaArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    crate::ternary::prepared_work(admit_inline(args)?, InlineSchedule::GridStride1, |_| {}).launch_plan(context)
}
/// # Safety
/// Every input and metadata offset is in initialized storage valid through this
/// invocation. Output covers len T values and aliases neither input nor metadata.
/// Len/offset arithmetic fits usize; dimensions are nonzero when len is nonzero.
/// Non-flat inline packets carry prepared count and input-span proofs; otherwise
/// non-flat metadata is external. Execution has unit grid/workgroup Y/Z. Empty
/// outputs read no pointers or metadata.
#[inline(always)]
pub unsafe fn map<T: MemoryValue>(op: &impl TernaryOp<T, Output = T>, args: &impl FmaArgsView<T>) {
    if args.axes().has_narrow_dividers() {
        map_inline(op, args, InlineSchedule::Tiles2);
        return;
    }
    let mut scratch = core::mem::MaybeUninit::uninit();
    let scratch = scratch.as_mut_ptr();
    crate::ternary::generate_into(
        args.output(),
        args.axes(),
        args.len() as usize,
        #[inline(always)]
        |offsets, destination| {
            op.scalar_into(
                args.input().offset_elements(offsets[0]),
                args.multiplier().offset_elements(offsets[1]),
                args.addend().offset_elements(offsets[2]),
                destination,
                scratch,
            );
        },
    );
}
/// Flat scalar work, one element per job; the axes are not read.
/// # Safety
/// map's contract for a flat packet.
#[inline(always)]
pub unsafe fn map_contiguous<T: MemoryValue>(op: &impl TernaryOp<T, Output = T>, args: &impl FmaArgsView<T>) {
    let len = args.len() as usize;
    if len == 0 {
        return;
    }
    let mut scratch = core::mem::MaybeUninit::uninit();
    let scratch = scratch.as_mut_ptr();
    RawTensor::new(args.output(), Contiguous::new(len)).generate_into(
        #[inline(always)]
        |at, destination| {
            op.scalar_into(
                args.input().offset_elements(at),
                args.multiplier().offset_elements(at),
                args.addend().offset_elements(at),
                destination,
                scratch,
            );
        },
    );
}
/// Prepared scalar indexing on the schedule the entry names.
/// # Safety
/// map's contract for a packet with prepared inline axes, and the schedule's
/// launch geometry.
#[inline(always)]
pub unsafe fn map_inline_schedule<T: MemoryValue>(
    op: &impl TernaryOp<T, Output = T>,
    args: &impl FmaArgsView<T>,
    schedule: InlineSchedule,
) {
    clumsy_compute::device_assume!(args.axes().has_narrow_dividers(), "fma_inline_layout");
    map_inline(op, args, schedule);
}
#[inline(always)]
unsafe fn map_inline<T: MemoryValue>(
    op: &impl TernaryOp<T, Output = T>,
    args: &impl FmaArgsView<T>,
    schedule: InlineSchedule,
) {
    crate::ternary::prepared_work(
        args.len(),
        schedule,
        #[inline(always)]
        |schedule| {
            let packet = args.axes();
            let rank = packet.rank();
            let axes = packet.inline_planes();
            let len = args.len() as usize;
            let output = RawTensor::new(args.output(), Contiguous::new(len));
            let mut scratch = core::mem::MaybeUninit::uninit();
            let scratch = scratch.as_mut_ptr();
            output
                .generate_inline_strided_into::<3, 0, u32>(
                    (len, (rank, &axes[0]), (rank, &axes[1])),
                    #[inline(always)]
                    |axis| [axes[1][axis], axes[2][axis], axes[3][axis]],
                    [&axes[4], &axes[5]],
                    schedule,
                    #[inline(always)]
                    |offsets, destination| {
                        op.scalar_into(
                            args.input().offset_elements(offsets[0] as usize),
                            args.multiplier().offset_elements(offsets[1] as usize),
                            args.addend().offset_elements(offsets[2] as usize),
                            destination,
                            scratch,
                        );
                    },
                )
                .execute();
        },
    )
    .execute();
}
// map3 and map3_work select the same scalar or packet traversal by dtype.
#[inline(always)]
unsafe fn map_typed<T: MemoryValue + FusedMulAdd>(op: &Fma, args: &impl FmaArgsView<T>) {
    let len = args.len() as usize;
    let rank = args.axes().rank();
    if len == 0 {
        return;
    }
    let output = RawTensor::new(args.output(), Contiguous::new(len));
    if rank == 0 {
        let input = RawTensor::new(args.input(), Contiguous::new(len));
        let multiplier = RawTensor::new(args.multiplier(), Contiguous::new(len));
        let addend = RawTensor::new(args.addend(), Contiguous::new(len));
        input.map3(&multiplier, &addend, &output, op);
    } else {
        if args.axes().has_narrow_dividers() {
            map_inline(op, args, InlineSchedule::Tiles2);
            return;
        }
        // Non-flat inline packets were admitted only with prepared span proofs.
        let axes = args.axes().external_handle();
        let a = axes.offset_elements(rank);
        let b = axes.offset_elements(2 * rank);
        let c = axes.offset_elements(3 * rank);
        let dims = MemoryAxes::new(&axes, rank);
        let input = RawTensor::new(args.input(), (len, dims, MemoryAxes::new(&a, rank)));
        let multiplier = RawTensor::new(args.multiplier(), (len, dims, MemoryAxes::new(&b, rank)));
        let addend = RawTensor::new(args.addend(), (len, dims, MemoryAxes::new(&c, rank)));
        input.map3(&multiplier, &addend, &output, op);
    }
}

macro_rules! entries {($($tag:ident=>$ty:ty),+) => {$(paste::paste! {
    #[clumsy_compute::kernel(launch=plan,selection=[<clumsy_fma_ $tag>])]
    /// # Safety
    /// The packet satisfies fma::map's layout, initialization and lifetime contract.
    pub unsafe fn [<clumsy_fma_ $tag>](args:FmaArgs<$ty>) {
        map_typed(&args.parameter,&args);
    }
    #[clumsy_compute::kernel(launch=plan_contiguous,admit=admit_contiguous,selection=[<clumsy_fma_ $tag>])]
    /// # Safety
    /// fma::map_contiguous's flat source, output and execution contract.
    pub unsafe fn [<clumsy_fma_ $tag _contiguous>](args:FmaArgs<$ty>) {
        <Fma as TernaryOp<$ty>>::unswitch(&args.parameter,#[inline(always)] |op| unsafe {map_contiguous(op,&args)});
    }
    #[clumsy_compute::kernel(launch=plan_inline_grid_stride1,admit=admit_inline,selection=[<clumsy_fma_ $tag>])]
    /// # Safety
    /// fma::map_inline_schedule's metadata, IO and grid-stride contract.
    pub unsafe fn [<clumsy_fma_ $tag _inline_grid_stride1>](args:FmaArgs<$ty>) {
        if args.len==0 {return;}
        <Fma as TernaryOp<$ty>>::unswitch(&args.parameter,#[inline(always)] |op| unsafe {
            map_inline_schedule(op,&args,InlineSchedule::GridStride1);
        });
    }
    impl FmaKernel for $ty {
        const KERNEL:clumsy_compute::TypedKernel<FmaArgs<Self>>=[<clumsy_fma_ $tag>]::TYPED;
        const CONTIGUOUS:clumsy_compute::TypedKernel<FmaArgs<Self>>=[<clumsy_fma_ $tag _contiguous>]::TYPED;
        const INLINE_GRID_STRIDE1:clumsy_compute::TypedKernel<FmaArgs<Self>>=[<clumsy_fma_ $tag _inline_grid_stride1>]::TYPED;
    }
})+};}
entries!(f32=>f32,f64=>f64);
#[cfg(feature = "bigdecimal")]
entries!(decimal128=>clumsy_compute::BigDecimal<3>,decimal512=>clumsy_compute::BigDecimal<15>);
// FP8 FMA has CPU and SPIR-V entries; CUDA and HIP have no FP8 exports here.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
entries!(f8e4m3fn=>clumsy_compute::F8E4M3FN,f8e5m2=>clumsy_compute::F8E5M2);
