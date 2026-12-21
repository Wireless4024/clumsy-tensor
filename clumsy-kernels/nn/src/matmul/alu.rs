//! Concrete storage/accumulator exports of the shared ALU GEMM implementation.
use super::GemmLaunch;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
use crate::arguments::InlineMatmulArgs;
use crate::arguments::{
    Kernel,
    WideMatmulArgs,
};
use clumsy_compute::nn::gemm::alu;
use clumsy_compute::nn::{
    Gemm,
    GemmMode,
    gemm::{
        Alu,
        GemmConfig,
        GemmDispatch,
        Shape,
        arithmetic::{
            Half,
            Widen,
        },
    },
};
use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
};

/// One layout for the device view and the host's per-workgroup launch allocation.
pub const fn scratch<T>() -> clumsy_compute::memory::LaunchShared<T> {
    GemmConfig::<Alu, T, { Shape::Wide }>::SHARED
}

/// Workspace of the separate smaller-output BT entry.
pub const fn small_scratch<T>() -> clumsy_compute::memory::LaunchShared<T> {
    clumsy_compute::memory::LaunchShared::first(alu::small::shared_elements::<T>())
}

/// Whether packed staging has enough useful work for the small BT tile.
/// Short workgroups normally need four useful output tiles per compute unit.
/// BF16 can use two when neighboring column tiles can reuse the same A panel
/// and no partial K panel needs masked staging. Count useful elements, not
/// rounded-up blocks: mostly empty tiles don't pay for the staging work.
pub fn small_parallel_work<T: clumsy_compute::Scalar>(args: &WideMatmulArgs<T>, compute_units: u32) -> bool {
    use clumsy_compute::memory::MemoryInfo;
    let alignment = (4 * size_of::<T>()).min(16);
    let tiles_per_unit = if T::DTYPE == clumsy_compute::DType::BF16
        && args.n >= (2 * alu::small::BN) as u64
        && args.k.is_multiple_of(alu::small::BK as u64)
    {
        2
    } else {
        4
    };
    compute_units != 0
        && alu::small::tiled(args)
        && args.m >= alu::small::BM as u64
        && args.n >= alu::small::BN as u64
        && args.k >= (4 * alu::small::BK) as u64
        && args.k.is_multiple_of(4)
        && args.lhs.is_aligned_by(alignment)
        && args.rhs.is_aligned_by(alignment)
        && u128::from(args.m) * u128::from(args.n)
            >= u128::from(compute_units) * (tiles_per_unit * alu::small::BM * alu::small::BN) as u128
}

/// Whether packed wide staging has enough independent work for F16 accumulation.
/// One useful output tile per compute unit avoids concentrating the reduction
/// in a few workgroups. Four K panels amortize setup; packed copies bound the cost
/// of staging each panel. This is an automatic-selection policy, not a limit
/// on the worker's legal layouts or explicit launch plans.
pub fn wide_parallel_work<T>(args: &WideMatmulArgs<T>, compute_units: u32) -> bool {
    use clumsy_compute::memory::MemoryInfo;
    let alignment = (4 * size_of::<T>()).min(16);
    compute_units != 0
        && alu::tiled::<true, _>(args)
        && args.k >= (4 * alu::BK) as u64
        && args.k.is_multiple_of(4)
        && args.lhs.is_aligned_by(alignment)
        && args.rhs.is_aligned_by(alignment)
        && u128::from(args.m) * u128::from(args.n) >= u128::from(compute_units) * (alu::BM * alu::BN) as u128
}

#[clumsy_compute::kernel(plan)]
fn plan_small<T>(
    args: &WideMatmulArgs<T>,
    tuning: &GemmLaunch,
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::{
        LaunchDecision,
        LaunchError,
        LaunchPlan,
    };
    if !alu::small::tiled(args) {
        return Err(LaunchError::InvalidWork(
            "small BT GEMM requires its dense unbatched layout",
        ));
    }
    let work = args
        .m
        .div_ceil(alu::small::BM as u64)
        .checked_mul(args.n.div_ceil(alu::small::BN as u64))
        .and_then(|tiles| tiles.checked_mul(alu::small::WORKGROUP_SIZE as u64))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let mut decision = LaunchPlan::linear(work, alu::small::WORKGROUP_SIZE as u32, 4, context)?;
    if let LaunchDecision::Run(plan) = &mut decision {
        if plan.config.workgroup_size != [alu::small::WORKGROUP_SIZE as u32, 1, 1] {
            return Err(LaunchError::InvalidGeometry(
                "small BT GEMM requires its complete cooperative workgroup",
            ));
        }
        plan.config.dynamic_shared_bytes = small_scratch::<T>().end();
        plan.config.workgroup_count = [
            if tuning.workgroup_count != 0 {
                tuning.workgroup_count
            } else {
                (work / alu::small::WORKGROUP_SIZE as u64)
                    .min(u64::from(context.gpu.max_grid(0, alu::small::WORKGROUP_SIZE as u32))) as u32
            },
            1,
            1,
        ];
        context.validate(&plan.config)?;
    }
    Ok(decision)
}

#[clumsy_compute::kernel(plan)]
fn plan_with_launch<T, const ALLOW_BT: bool>(
    args: &WideMatmulArgs<T>,
    tuning: &GemmLaunch,
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::{
        LaunchError,
        LaunchPlan,
    };
    let tiled = alu::tiled::<false, _>(args) || (ALLOW_BT && alu::tiled::<true, _>(args));
    let requirements = GemmConfig::<Alu, T, { Shape::Wide }>::REQUIREMENTS;
    let mut decision = if tiled {
        let tiles = args
            .m
            .div_ceil(requirements.tile[0] as u64)
            .checked_mul(args.n.div_ceil(requirements.tile[1] as u64))
            .and_then(|x| x.checked_mul(requirements.workgroup_size[0] as u64))
            .ok_or(LaunchError::ArithmeticOverflow)?;
        LaunchPlan::linear(tiles, requirements.workgroup_size[0], 4, context)?
    } else {
        super::plan(args, &(), context)?
    };
    if let clumsy_compute::launch::LaunchDecision::Run(plan) = &mut decision {
        if tiled {
            if plan.config.workgroup_size != requirements.workgroup_size {
                return Err(LaunchError::InvalidGeometry("ALU GEMM requires 256 work items"));
            }
            plan.config.dynamic_shared_bytes = requirements.shared_bytes;
        }
        if tuning.workgroup_count != 0 {
            plan.config.workgroup_count = [tuning.workgroup_count, 1, 1];
        }
        context.validate(&plan.config)?;
    }
    Ok(decision)
}

// Below one small tile of rows, distribute K instead. A full packet per
// worker amortizes the cross-subgroup reduction. Check the bound origins.
fn gemv_layout<T>(args: &impl clumsy_compute::nn::gemm::Dense<T, Dim = u64>) -> bool {
    use clumsy_compute::memory::MemoryInfo;
    let (m, n, k) = (args.m(), args.n(), args.k());
    args.batch_rank() == 0
        && (1..alu::small::BM as u64).contains(&m)
        && n > 0
        && m.checked_mul(n) == Some(args.len())
        && args.lhs_strides()[1] == 1
        && (m == 1 || args.lhs_strides()[0] == k)
        && args.rhs_strides() == [1, k]
        && k >= (4 * alu::WORKGROUP_SIZE) as u64
        && k.is_multiple_of(4)
        && args.lhs().is_aligned_by(8)
        && args.rhs().is_aligned_by(8)
}

#[clumsy_compute::kernel(plan)]
fn plan_gemv(
    args: &WideMatmulArgs<BF16>,
    tuning: &GemmLaunch,
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    use clumsy_compute::launch::{
        LaunchDecision,
        LaunchError,
    };
    if !gemv_layout(args) {
        return Err(LaunchError::InvalidWork(
            "BF16 GEMV requires a short stack of aligned dense rows and transposed weights",
        ));
    }
    let work = args
        .len
        .checked_mul(alu::WORKGROUP_SIZE as u64)
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let mut decision = super::plan_simt(work, context)?;
    if let LaunchDecision::Run(plan) = &mut decision
        && tuning.workgroup_count != 0
    {
        plan.config.workgroup_count[0] = tuning.workgroup_count;
        context.validate(&plan.config)?;
    }
    Ok(decision)
}

#[clumsy_compute::kernel(launch=plan_gemv,work=GemmLaunch,shader_workgroup=[alu::WORKGROUP_SIZE as u32,1,1])]
/// # Safety
/// The plan admits the packet, both inputs stay readable and the fresh
/// output is disjoint from them. Every workgroup participates in full.
pub unsafe fn clumsy_gemv_rows_bf16_f32_bt(args: WideMatmulArgs<BF16>) {
    clumsy_compute::with_workgroup_scratch!(|scratch: [f32; alu::gemv::PARTIALS]| {
        unsafe { alu::gemv::run(&args.noalias_inputs(), scratch) };
    });
}

/// Storage-specific ALU exports. Reduced F32 permission may retain full F32.
pub trait AluMatmulKernel: clumsy_compute::Scalar {
    const FULL: Kernel<WideMatmulArgs<Self>, GemmLaunch>;
    const HALF: Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>>;
    /// Dedicated transposed entries, independent of the ordinary entry's native code.
    const FULL_BT: Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>> = None;
    const HALF_BT: Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>> = None;
    const FULL_BT_SMALL: Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>> = None;
    const HALF_BT_SMALL: Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>> = None;
    const GEMV_BT: Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>> = None;
    fn alu_kernel(operation: Gemm) -> Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>> {
        match operation.mode(Self::DTYPE)? {
            GemmMode::F16F16 | GemmMode::FP8F16 => Self::HALF,
            _ => Some(Self::FULL),
        }
    }
    /// An optional cooperative candidate. A loader must verify the selected image's export.
    fn alu_transposed_kernel(
        args: &WideMatmulArgs<Self>,
        operation: Gemm,
    ) -> Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>> {
        use clumsy_compute::ops::NumericalPolicy;
        if let Some(kernel) = Self::GEMV_BT
            && matches!(NumericalPolicy::default(), NumericalPolicy::Fast)
            && gemv_layout(args)
        {
            return Some(kernel);
        }
        let (full, half) = if alu::tiled::<true, _>(args) {
            (Self::FULL_BT, Self::HALF_BT)
        } else if alu::small::tiled(args) {
            (Self::FULL_BT_SMALL, Self::HALF_BT_SMALL)
        } else {
            return None;
        };
        match operation.mode(Self::DTYPE)? {
            GemmMode::F16F16 | GemmMode::FP8F16 => half,
            _ => full,
        }
    }
}

macro_rules! entry {
    ($name:ident,$storage:ty,$math:ty, transposed) => {
        entry!(@emit $name, $storage, true, GemmDispatch::<Alu>::wide_transposed::<$math, _>);
    };
    ($name:ident,$storage:ty,$math:ty) => {
        entry!(@emit $name, $storage, false, GemmDispatch::<Alu>::wide::<$math, _>);
    };
    (@emit $name:ident,$storage:ty,$bt:literal,$dispatch:expr) => {
        #[clumsy_compute::kernel(launch=plan_with_launch::<$storage,$bt>,work=GemmLaunch,shader_workgroup=[alu::WORKGROUP_SIZE as u32,1,1])]
        /// # Safety
        /// Validated WideMatmulArgs domains, strides, metadata, nonaliasing and plan.
        pub unsafe fn $name(args: WideMatmulArgs<$storage>) {
            let args = unsafe { args.noalias_inputs() };
            #[cfg(clumsy_spirv)]
            clumsy_compute::shared_memory!(storage: [$storage; alu::shared_elements::<$storage>()]);
            #[cfg(clumsy_host)]
            let mut storage =
                clumsy_compute::memory::CpuScratch::<$storage, { alu::shared_elements::<$storage>() }>::uninit();
            unsafe {
                $dispatch(&args, || {
                    #[cfg(any(clumsy_cuda, clumsy_hip))]
                    {
                        scratch::<$storage>().view()
                    }
                    #[cfg(clumsy_spirv)]
                    {
                        storage
                    }
                    #[cfg(clumsy_host)]
                    {
                        storage.view_mut()
                    }
                });
            }
        }
    };
}
/// The metadata predicate of the entries that take [`InlineMatmulArgs`], for
/// a launcher whose device cannot run [`plan_with_launch`]. It returns the
/// invocations the launch asks for: the workgroup of every staged tile, or one for
/// each output element of the reference worker, across every matrix of a
/// batch. Either worker strides over its work, so a smaller grid still writes
/// every element.
///
/// A shader's indices are 32 bits wide and it addresses less than 2^31 bytes
/// of a view, so the output and the extent each operand's strides reach,
/// batch axes included, stay below that many bytes. An empty contraction
/// reads neither operand. The batch axes are flat or inline, with positive
/// dimensions whose product is the packet's batch count.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
#[clumsy_compute::kernel(plan)]
pub fn admit_inline<T>(args: &InlineMatmulArgs<T>) -> Result<u64, clumsy_compute::launch::LaunchError> {
    const REFUSED: clumsy_compute::launch::LaunchError = clumsy_compute::launch::LaunchError::InvalidWork(
        "matrix product with an inline packet requires a nonempty output, inline batch axes that hold its batch \
         count and output and operand extents below 2^31 bytes",
    );
    let limit = i32::MAX as u64 / size_of::<T>() as u64;
    let shape = crate::arguments::inline_extents(
        [args.m, args.n, args.k],
        [args.lhs_strides, args.rhs_strides],
        args.batches,
        &args.batch_axes,
    );
    let Some((elements, [lhs, rhs])) = shape else {
        return Err(REFUSED);
    };
    if elements > limit || lhs > limit || rhs > limit {
        return Err(REFUSED);
    }
    let (m, n) = (u64::from(args.m), u64::from(args.n));
    Ok(if args.tiled() {
        m.div_ceil(alu::BM as u64) * n.div_ceil(alu::BN as u64) * alu::WORKGROUP_SIZE as u64
    } else {
        elements
    })
}

/// The single-row shader shares the native worker but not its wide packet.
/// Count a whole workgroup per output, after checking the bound byte origins.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
#[clumsy_compute::kernel(plan)]
pub fn admit_gemv_inline(args: &InlineMatmulArgs<BF16>) -> Result<u64, clumsy_compute::launch::LaunchError> {
    admit_inline(args)?;
    if args.batches != 1 || args.m != 1 || !gemv_layout(args) {
        return Err(clumsy_compute::launch::LaunchError::InvalidWork(
            "inline BF16 GEMV requires one aligned dense row and transposed weights",
        ));
    }
    Ok(u64::from(args.n) * alu::WORKGROUP_SIZE as u64)
}

#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
#[clumsy_compute::kernel(admit = admit_gemv_inline, shader_workgroup = [alu::WORKGROUP_SIZE as u32, 1, 1])]
/// # Safety
/// The packet passes [`admit_gemv_inline`], both inputs are readable, the
/// output is disjoint and writable, and every workgroup participates in full.
pub unsafe fn clumsy_gemv_bf16_f32_inline(args: InlineMatmulArgs<BF16>) {
    clumsy_compute::with_workgroup_scratch!(|scratch: [f32; alu::gemv::PARTIALS]| {
        // SAFETY: admission checks the dense rows, packed loads and reduction domain.
        unsafe { alu::gemv::run(&args, scratch) };
    });
}

/// Storage whose product has an entry that takes [`InlineMatmulArgs`].
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
pub trait InlineMatmulKernel: clumsy_compute::Scalar {
    /// Full F32 accumulation, as [`AluMatmulKernel::FULL`] computes.
    const INLINE: Kernel<InlineMatmulArgs<Self>>;
}

// Native GPU images use the wide packet, which carries a separate batch table.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
macro_rules! inline_entry {
    ($name:ident, $storage:ty) => {
        impl InlineMatmulKernel for $storage {
            const INLINE: Kernel<InlineMatmulArgs<Self>> = $name::TYPED;
        }

        #[clumsy_compute::kernel(admit = admit_inline, shader_workgroup = [alu::WORKGROUP_SIZE as u32, 1, 1])]
        /// # Safety
        /// The packet passes [`admit_inline`]; its operands are initialized and
        /// readable over the extents their strides reach, and its output is
        /// `batches * m * n` writable elements disjoint from them. A shader runs it
        /// in a one-dimensional workgroup of [`alu::WORKGROUP_SIZE`] invocations.
        pub unsafe fn $name(args: InlineMatmulArgs<$storage>) {
            if args.tiled() {
                #[cfg(clumsy_host)]
                let mut storage =
                    clumsy_compute::memory::CpuScratch::<$storage, { alu::shared_elements::<$storage>() }>::uninit();
                #[cfg(clumsy_host)]
                let scratch = storage.view_mut();
                #[cfg(clumsy_spirv)]
                clumsy_compute::shared_memory!(scratch: [$storage; alu::shared_elements::<$storage>()]);
                if args.transposed() {
                    unsafe { alu::run::<Widen<$storage, f32>, _, true>(&args, scratch) };
                } else {
                    unsafe { alu::run::<Widen<$storage, f32>, _, false>(&args, scratch) };
                }
            } else {
                unsafe { clumsy_compute::nn::gemm::reference::map_alu::<Widen<$storage, f32>>(&args) };
            }
        }
    };
}
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
inline_entry!(clumsy_matmul_bf16_f32_inline, BF16);
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
inline_entry!(clumsy_matmul_f32_f32_inline, f32);
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
inline_entry!(clumsy_matmul_f16_f32_inline, F16);
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
inline_entry!(clumsy_matmul_f8e4m3fn_f32_inline, F8E4M3FN);
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
inline_entry!(clumsy_matmul_f8e5m2_f32_inline, F8E5M2);
entry!(clumsy_matmul_f64_f64,f64,Widen<f64,f64>, transposed);
entry!(clumsy_matmul_f32_f32,f32,Widen<f32,f32>);
entry!(clumsy_matmul_bf16_f32,BF16,Widen<BF16,f32>);
entry!(clumsy_matmul_f16_f32,F16,Widen<F16,f32>, transposed);
entry!(clumsy_matmul_f16_f16, F16, Half<F16>);
entry!(clumsy_matmul_f8e4m3fn_f32,F8E4M3FN,Widen<F8E4M3FN,f32>);
entry!(clumsy_matmul_f8e4m3fn_f16, F8E4M3FN, Half<F8E4M3FN>);
entry!(clumsy_matmul_f8e5m2_f32,F8E5M2,Widen<F8E5M2,f32>);
entry!(clumsy_matmul_f8e5m2_f16, F8E5M2, Half<F8E5M2>);
entry!(clumsy_matmul_bf16_f32_bt,BF16,Widen<BF16,f32>, transposed);
entry!(clumsy_matmul_f16_f16_bt, F16, Half<F16>, transposed);
entry!(clumsy_matmul_f8e4m3fn_f32_bt,F8E4M3FN,Widen<F8E4M3FN,f32>, transposed);
entry!(clumsy_matmul_f8e4m3fn_f16_bt, F8E4M3FN, Half<F8E4M3FN>, transposed);
entry!(clumsy_matmul_f8e5m2_f32_bt,F8E5M2,Widen<F8E5M2,f32>, transposed);
entry!(clumsy_matmul_f8e5m2_f16_bt, F8E5M2, Half<F8E5M2>, transposed);

macro_rules! small_entry {
    ($name:ident, $storage:ty, $math:ty) => {
        #[clumsy_compute::kernel(launch=plan_small::<$storage>,work=GemmLaunch,shader_workgroup=[alu::small::WORKGROUP_SIZE as u32,1,1])]
        /// # Safety
        /// Dense BT arguments admitted by the plan, disjoint live allocations,
        /// and the complete cooperative launch and shared-memory requirements.
        pub unsafe fn $name(args: WideMatmulArgs<$storage>) {
            let args = unsafe { args.noalias_inputs() };
            #[cfg(clumsy_spirv)]
            clumsy_compute::shared_memory!(scratch: [$storage; alu::small::shared_elements::<$storage>()]);
            #[cfg(clumsy_host)]
            let mut storage =
                clumsy_compute::memory::CpuScratch::<$storage, { alu::small::shared_elements::<$storage>() }>::uninit();
            #[cfg(any(clumsy_cuda, clumsy_hip))]
            let scratch = small_scratch::<$storage>().view();
            #[cfg(clumsy_host)]
            let scratch = storage.view_mut();
            unsafe { alu::small::run::<$math, _>(&args, scratch) };
        }
    };
}
small_entry!(clumsy_matmul_bf16_f32_bt_small, BF16, Widen<BF16, f32>);
small_entry!(clumsy_matmul_f16_f32_bt_small, F16, Widen<F16, f32>);
small_entry!(clumsy_matmul_f16_f16_bt_small, F16, Half<F16>);
small_entry!(clumsy_matmul_f8e4m3fn_f32_bt_small, F8E4M3FN, Widen<F8E4M3FN, f32>);
small_entry!(clumsy_matmul_f8e4m3fn_f16_bt_small, F8E4M3FN, Half<F8E4M3FN>);
small_entry!(clumsy_matmul_f8e5m2_f32_bt_small, F8E5M2, Widen<F8E5M2, f32>);
small_entry!(clumsy_matmul_f8e5m2_f16_bt_small, F8E5M2, Half<F8E5M2>);

macro_rules! storage {
    ($ty:ty,$full:ident,$half:expr) => {
        storage!($ty, $full, $half, None, None, None, None);
    };
    ($ty:ty,$full:ident,$half:expr,$full_bt:expr,$half_bt:expr,$full_small:expr,$half_small:expr $(,$gemv:expr)?) => {
        impl AluMatmulKernel for $ty {
            const FULL: Kernel<WideMatmulArgs<Self>, GemmLaunch> = $full::TYPED;
            const HALF: Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>> = $half;
            const FULL_BT: Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>> = $full_bt;
            const HALF_BT: Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>> = $half_bt;
            const FULL_BT_SMALL: Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>> = $full_small;
            const HALF_BT_SMALL: Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>> = $half_small;
            $(const GEMV_BT: Option<Kernel<WideMatmulArgs<Self>, GemmLaunch>> = Some($gemv);)?
        }
    };
}
storage!(f64, clumsy_matmul_f64_f64, None);
storage!(f32, clumsy_matmul_f32_f32, None);
storage!(
    BF16,
    clumsy_matmul_bf16_f32,
    None,
    Some(clumsy_matmul_bf16_f32_bt::TYPED),
    None,
    Some(clumsy_matmul_bf16_f32_bt_small::TYPED),
    None,
    clumsy_gemv_rows_bf16_f32_bt::TYPED
);
storage!(
    F16,
    clumsy_matmul_f16_f32,
    Some(clumsy_matmul_f16_f16::TYPED),
    None,
    Some(clumsy_matmul_f16_f16_bt::TYPED),
    Some(clumsy_matmul_f16_f32_bt_small::TYPED),
    Some(clumsy_matmul_f16_f16_bt_small::TYPED)
);
storage!(
    F8E4M3FN,
    clumsy_matmul_f8e4m3fn_f32,
    Some(clumsy_matmul_f8e4m3fn_f16::TYPED),
    Some(clumsy_matmul_f8e4m3fn_f32_bt::TYPED),
    Some(clumsy_matmul_f8e4m3fn_f16_bt::TYPED),
    Some(clumsy_matmul_f8e4m3fn_f32_bt_small::TYPED),
    Some(clumsy_matmul_f8e4m3fn_f16_bt_small::TYPED)
);
storage!(
    F8E5M2,
    clumsy_matmul_f8e5m2_f32,
    Some(clumsy_matmul_f8e5m2_f16::TYPED),
    Some(clumsy_matmul_f8e5m2_f32_bt::TYPED),
    Some(clumsy_matmul_f8e5m2_f16_bt::TYPED),
    Some(clumsy_matmul_f8e5m2_f32_bt_small::TYPED),
    Some(clumsy_matmul_f8e5m2_f16_bt_small::TYPED)
);
