//! Dense or packed activation rows times registered compressed weights.
//! The host selects one algorithm-specific entry before planning or dispatch.
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
use clumsy_compute::memory::Global;
pub use clumsy_compute::nn::quantized::QuantizedMatmulArgs;
use clumsy_compute::nn::quantized::QuantizedMatmulArgsView;
use clumsy_compute::{
    CastImpl,
    DType,
    encoding::{
        IndexedDecode,
        QuantizedFormat,
    },
    memory::MemoryValue,
    nn::quantized as compute,
};

#[clumsy_compute::kernel(plan)]
fn plan_mmvq<T>(args: &QuantizedMatmulArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let lanes = args.len.checked_mul(32).ok_or(LaunchError::ArithmeticOverflow)?;
    plan_subgroups(lanes, 4, context)
}

#[clumsy_compute::kernel(plan)]
fn plan_mmq<T>(args: &QuantizedMatmulArgs<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if args.len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let matrix = args.m.checked_mul(args.n).ok_or(LaunchError::ArithmeticOverflow)?;
    if matrix == 0 {
        return Err(LaunchError::InvalidWork(
            "nonempty quantized output needs nonzero matrix dimensions",
        ));
    }
    if !args.len.is_multiple_of(matrix) {
        return Err(LaunchError::InvalidWork("incomplete quantized output batch"));
    }
    let work = args
        .m
        .div_ceil(compute::BM as u64)
        .checked_mul(args.n.div_ceil(compute::BN as u64))
        .and_then(|x| x.checked_mul(args.len / matrix))
        .and_then(|x| x.checked_mul(compute::WORKGROUP_SIZE as u64))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let mut decision = plan_subgroups(work, 4, context)?;
    if let LaunchDecision::Run(plan) = &mut decision {
        if plan.config.workgroup_size != [compute::WORKGROUP_SIZE as u32, 1, 1] {
            return Err(LaunchError::InvalidGeometry("quantized MMQ requires 128 work items"));
        }
        plan.config.dynamic_shared_bytes = compute::SHARED.end();
        context.validate(&plan.config)?;
    }
    Ok(decision)
}

#[clumsy_compute::kernel(plan)]
fn plan_subgroups(work: u64, workgroups_per_compute_unit: u32, context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    let decision = LaunchPlan::linear(
        work,
        compute::WORKGROUP_SIZE as u32,
        workgroups_per_compute_unit,
        context,
    )?;
    if let LaunchDecision::Run(plan) = &decision
        && !plan.config.workgroup_size[0].is_multiple_of(gpu.lanes()?.get())
    {
        return Err(LaunchError::InvalidGeometry(
            "quantized products require complete native 32- or 64-lane subgroups",
        ));
    }
    Ok(decision)
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Implementation {
    Mmvq,
    Mmq,
}
/// The cooperative worker for a layout when there is no applicable
/// format-specific entry, or `None` for a contraction that is short or strided
/// in either operand. No entry takes that one: its caller decodes the weight
/// and multiplies the dense values.
#[inline(always)]
pub fn implementation(m: u64, k: u64, lhs_strides: [u64; 2], rhs_strides: [u64; 2]) -> Option<Implementation> {
    if k < 64 || lhs_strides[1] != 1 || rhs_strides[0] != 1 {
        None
    } else if m >= 16 {
        Some(Implementation::Mmq)
    } else {
        Some(Implementation::Mmvq)
    }
}

/// BF16 MX32 products use matrix tiles where [`implementation`] selects MMQ:
/// at least sixteen rows over a contraction of at least 64 values that is
/// contiguous in both operands. Fewer rows take MMVQ, and any other layout
/// has no entry.
#[inline(always)]
pub fn mxfp8_uses_matrix(m: u64, k: u64, lhs_strides: [u64; 2], rhs_strides: [u64; 2]) -> bool {
    implementation(m, k, lhs_strides, rhs_strides) == Some(Implementation::Mmq)
}

#[clumsy_compute::kernel(plan)]
pub fn plan_mxfp8(args: &QuantizedMatmulArgs<clumsy_compute::BF16>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    use compute::matrix::{
        BM,
        BN,
        SHARED,
        SUBGROUPS,
    };
    if args.len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if !mxfp8_uses_matrix(args.m, args.k, args.lhs_strides, args.rhs_strides) {
        return Err(LaunchError::InvalidWork("ineligible BF16 quantized matrix layout"));
    }
    let matrix = args.m.checked_mul(args.n).ok_or(LaunchError::ArithmeticOverflow)?;
    if matrix == 0 {
        return Err(LaunchError::InvalidWork(
            "nonempty BF16 quantized output needs nonzero matrix dimensions",
        ));
    }
    if !args.len.is_multiple_of(matrix) {
        return Err(LaunchError::InvalidWork("incomplete BF16 quantized output batch"));
    }
    args.len
        .checked_mul(2)
        .filter(|&bytes| bytes <= isize::MAX as u64)
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let tiles = args
        .m
        .div_ceil(BM as u64)
        .checked_mul(args.n.div_ceil(BN as u64))
        .and_then(|x| x.checked_mul(args.len / matrix))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    gpu.lanes()?;
    if gpu.compute_unit_count == 0 {
        return Err(LaunchError::InvalidGeometry(
            "BF16 quantized matrix products require nonzero SM count",
        ));
    }
    LaunchPlan::subgroups(
        tiles,
        SUBGROUPS as u32,
        tiles.min(u64::from(gpu.compute_unit_count) * 8),
        SHARED.end(),
        context,
    )
}

#[inline(always)]
fn work<A, V: QuantizedMatmulArgsView<A>>(
    args: &V,
) -> compute::Matmul<V::LhsMemory, V::RhsMemory, V::OutputMemory, V::AxesMemory> {
    compute::Matmul {
        lhs: args.lhs(),
        rhs: args.rhs(),
        output: args.output(),
        axes: args.axes(),
        len: args.len() as usize,
        m: args.m() as usize,
        n: args.n() as usize,
        k: args.k() as usize,
        lhs_strides: args.lhs_strides().map(|x| x as usize),
        rhs_strides: args.rhs_strides().map(|x| x as usize),
        batch_rank: args.batch_rank() as usize,
        rhs_offset: args.rhs_offset() as usize,
    }
}

#[clumsy_compute::kernel(launch=plan_mxfp8, shader_exclude="MXFP8 requires the BF16 matrix engine and launch-owned scratch")]
/// # Safety
/// Valid MX32 weights, BF16 activations and output, and `mxfp8::run`'s matrix geometry.
pub unsafe fn clumsy_matmul_bf16_mxfp8_bf16_matrix(args: QuantizedMatmulArgs<clumsy_compute::BF16>) {
    use clumsy_compute::{
        matrix::{
            Bf16Engine,
            MatrixEngine,
        },
        nn::quantized::mxfp8,
    };
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let scratch = unsafe { mxfp8::SHARED.view() };
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let mut storage = core::mem::MaybeUninit::<[u128; mxfp8::SHARED.bytes() / 16]>::uninit();
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let scratch = Global::new_mut(storage.as_mut_ptr().cast::<clumsy_compute::BF16>());
    unsafe { mxfp8::run::<Bf16Engine, { 32 / <Bf16Engine as MatrixEngine>::N }>(&work(&args), scratch) };
}

#[inline(always)]
unsafe fn map_mmq<A, B, D>(args: &impl QuantizedMatmulArgsView<A>)
where
    A: MemoryValue + CastImpl<f32>,
    D: MemoryValue + CastImpl<f32>,
    f32: CastImpl<A>,
    B: MemoryValue + compute::Fp8Weight + IndexedDecode<D>,
{
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let scratch = unsafe { compute::SHARED.view() };
    #[cfg(clumsy_spirv)]
    clumsy_compute::shared_memory!(scratch: [f32; compute::SHARED.len()]);
    #[cfg(clumsy_host)]
    let mut storage = core::mem::MaybeUninit::<[f32; compute::SHARED.len()]>::uninit();
    #[cfg(clumsy_host)]
    let scratch = Global::new_mut(storage.as_mut_ptr().cast::<f32>());
    unsafe { compute::mmq::<A, B, D>(&work(args), scratch) };
}

type Entry<A> = clumsy_compute::TypedKernel<QuantizedMatmulArgs<A>>;
/// Single-launch entries that multiply FP8 weights as stored. GGML block
/// products use `ggml`'s pack and multiply pair and have no entry here.
pub struct QuantizedMatmulEntries<A> {
    floating: [Entry<A>; 2],
    matrix: Option<Entry<A>>,
}
impl<A> QuantizedMatmulEntries<A> {
    /// The entry that takes this layout, or `None` when the caller decodes the
    /// weight and multiplies the dense values.
    pub fn optimized(&self, args: &QuantizedMatmulArgs<A>) -> Option<Entry<A>> {
        if let Some(kernel) = self.matrix
            && mxfp8_uses_matrix(args.m, args.k, args.lhs_strides, args.rhs_strides)
        {
            return Some(kernel);
        }
        let [mv, mm] = self.floating;
        Some(
            match implementation(args.m, args.k, args.lhs_strides, args.rhs_strides)? {
                Implementation::Mmvq => mv,
                Implementation::Mmq => mm,
            },
        )
    }
}
pub trait QuantizedMatmulKernel: MemoryValue {
    fn kernels(format: QuantizedFormat, dequant_dtype: DType) -> Option<QuantizedMatmulEntries<Self>>;
}
trait BlockKernel<B>: MemoryValue {
    fn block_kernels(dtype: DType) -> Option<QuantizedMatmulEntries<Self>>;
}
macro_rules! family {
    ($base:ident, $a:ty, $b:ty, $d:ty) => {paste::paste! {
        #[clumsy_compute::kernel(launch=plan_mmvq, shader_workgroup=[32,1,1])]
        /// # Safety
        /// Initialized FP8 operands, disjoint output and complete subgroups as required by `compute::mmvq`.
        pub unsafe fn [<$base _mmvq>](args: QuantizedMatmulArgs<$a>) {unsafe {compute::mmvq::<$a,$b,$d>(&work(&args))};}
        #[clumsy_compute::kernel(launch=plan_mmq, shader_workgroup=[compute::WORKGROUP_SIZE as u32,1,1])]
        /// # Safety
        /// Initialized FP8 operands, disjoint output, complete workgroups and scratch as required by `compute::mmq`.
        pub unsafe fn [<$base _mmq>](args: QuantizedMatmulArgs<$a>) {unsafe {map_mmq::<$a,$b,$d>(&args)};}
        fn [<$base _entries>]() -> QuantizedMatmulEntries<$a> {
            QuantizedMatmulEntries {floating:[[<$base _mmvq>]::TYPED,[<$base _mmq>]::TYPED],matrix:None}
        }
    }};
}
macro_rules! entries {
    ($format:ident=>$block:ident,$name:ident=>$a:ty) => {
        paste::paste! {
            family!([<clumsy_matmul_ $name _ $format _f32>],$a,clumsy_compute::encoding::$block,f32);
            family!([<clumsy_matmul_ $name _ $format _f16>],$a,clumsy_compute::encoding::$block,clumsy_compute::F16);
            family!([<clumsy_matmul_ $name _ $format _bf16>],$a,clumsy_compute::encoding::$block,clumsy_compute::BF16);
            impl BlockKernel<clumsy_compute::encoding::$block> for $a {
                fn block_kernels(dtype:DType)->Option<QuantizedMatmulEntries<Self>> {Some(match dtype {
                    DType::F32=>[<clumsy_matmul_ $name _ $format _f32_entries>](),
                    DType::F16=>[<clumsy_matmul_ $name _ $format _f16_entries>](),
                    DType::BF16=>[<clumsy_matmul_ $name _ $format _bf16_entries>](),
                    _=>return None,
                })}
            }
        }
    };
}
macro_rules! select {($a:ty,$mx:expr;$($variant:ident),+)=>{
    impl QuantizedMatmulKernel for $a {
        fn kernels(format:QuantizedFormat,dtype:DType)->Option<QuantizedMatmulEntries<Self>> {
            match format {$(QuantizedFormat::$variant=><Self as BlockKernel<clumsy_compute::encoding::$variant>>::block_kernels(dtype),)+
                QuantizedFormat::BlockScaledF8E4M3FN(layout)=>{
                    let mut entries=<Self as BlockKernel<clumsy_compute::encoding::BlockScaledF8E4M3FN>>::block_kernels(dtype)?;
                    if dtype==DType::BF16 && layout.grid==clumsy_compute::encoding::Fp8Grid::Row32 {entries.matrix=$mx;}
                    Some(entries)
                },
                _=>None}
        }
    }
};}
macro_rules! catalog {($($variant:ident=>$name:ident),+)=>{
    $(entries!($name=>$variant,f32=>f32);
      entries!($name=>$variant,f16=>clumsy_compute::F16);
      entries!($name=>$variant,bf16=>clumsy_compute::BF16);)+
    select!(f32,None;$($variant),+);
    select!(clumsy_compute::F16,None;$($variant),+);
    select!(clumsy_compute::BF16,Some(clumsy_matmul_bf16_mxfp8_bf16_matrix::TYPED);$($variant),+);
};}
entries!(block_scaled_f8e4m3fn=>BlockScaledF8E4M3FN,f32=>f32);
entries!(block_scaled_f8e4m3fn=>BlockScaledF8E4M3FN,f16=>clumsy_compute::F16);
entries!(block_scaled_f8e4m3fn=>BlockScaledF8E4M3FN,bf16=>clumsy_compute::BF16);
catalog!(ScaledF8E4M3FN=>scaled_f8e4m3fn, ScaledF8E5M2=>scaled_f8e5m2);
