//! Scalar/grid-scaled FP8 operands, shared matrix execution and dense output.
use crate::arguments::WideMatmulArgs;
#[cfg(not(clumsy_spirv))]
use clumsy_compute::{
    CastImpl,
    matrix::{
        Fp8E4M3Engine,
        Fp8E5M2Engine,
        MatrixEngine,
    },
};
use clumsy_compute::{
    encoding::QuantizedFormat,
    memory::{
        Global,
        MemoryValue,
        ReadWrite,
    },
    nn::fp8::Fp8ScaleLayout,
};

/// Sources address the original physical FP8 payload bases; scale pointers
/// address scalar metadata or original grids. Both code formats match the entry.
/// Offsets and strides are absolute logical FP8 elements relative to those
/// payload bases; output is dense T with independent storage precision.
#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
pub struct Fp8MatmulArgs<T> {
    pub lhs: Global<u8>,
    pub rhs: Global<u8>,
    pub lhs_scales: Global<f32>,
    pub rhs_scales: Global<f32>,
    pub lhs_scale_layout: Fp8ScaleLayout,
    pub rhs_scale_layout: Fp8ScaleLayout,
    pub output: Global<T, ReadWrite>,
    pub len: u64,
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub lhs_strides: [u64; 2],
    pub rhs_strides: [u64; 2],
    pub axes: Global<u64>,
    pub batch_rank: u64,
    pub lhs_offset: u64,
    pub rhs_offset: u64,
}
impl<T> Fp8MatmulArgs<T> {
    /// Reuse validated dense geometry; the dense source pointers are ignored.
    pub fn new(args: WideMatmulArgs<T>, lhs: *const u8, rhs: *const u8, lhs_offset: usize, rhs_offset: usize) -> Self {
        Self {
            lhs: Global::new(lhs.wrapping_add(16)),
            rhs: Global::new(rhs.wrapping_add(16)),
            lhs_scales: Global::new(lhs.cast()),
            rhs_scales: Global::new(rhs.cast()),
            lhs_scale_layout: Fp8ScaleLayout::default(),
            rhs_scale_layout: Fp8ScaleLayout::default(),
            output: args.output,
            len: args.len,
            m: args.m,
            n: args.n,
            k: args.k,
            lhs_strides: args.lhs_strides,
            rhs_strides: args.rhs_strides,
            axes: args.axes,
            batch_rank: args.batch_rank,
            lhs_offset: lhs_offset as u64,
            rhs_offset: rhs_offset as u64,
        }
    }
    pub fn with_metadata(mut self, axes: *const u64) -> Self {
        self.axes = Global::new(axes);
        self
    }
    /// Bind each physical encoding once. Kernels and vendor adapters receive
    /// payload pointers, never cursors that still point at a scale header.
    pub fn new_encoded(
        args: WideMatmulArgs<T>,
        lhs: *const u8,
        rhs: *const u8,
        lhs_offset: usize,
        rhs_offset: usize,
        lhs_format: QuantizedFormat,
        rhs_format: QuantizedFormat,
    ) -> Result<Self, clumsy_compute::encoding::BlockError> {
        let mut packet = Self::new(args, lhs, rhs, lhs_offset, rhs_offset);
        let bind = |base: *const u8, format| match format {
            QuantizedFormat::ScaledF8E4M3FN | QuantizedFormat::ScaledF8E5M2 => Ok((
                Global::new(base.wrapping_add(16)),
                Global::new(base.cast::<f32>()),
                Fp8ScaleLayout::default(),
            )),
            QuantizedFormat::BlockScaledF8E4M3FN(layout) if layout.grid != clumsy_compute::encoding::Fp8Grid::Row32 => {
                let (row_group, column_group) = layout.grid.groups();
                Ok((
                    Global::new(base.wrapping_add(32)),
                    Global::new(base.wrapping_add(layout.scale_offset()?).cast::<f32>()),
                    Fp8ScaleLayout {
                        columns: layout.columns as u64,
                        row_group: row_group.into(),
                        column_group: column_group.into(),
                    },
                ))
            }
            _ => Err(clumsy_compute::encoding::BlockError::UnsupportedLayout),
        };
        (packet.lhs, packet.lhs_scales, packet.lhs_scale_layout) = bind(lhs, lhs_format)?;
        (packet.rhs, packet.rhs_scales, packet.rhs_scale_layout) = bind(rhs, rhs_format)?;
        Ok(packet)
    }
}

/// Devices that can launch scaled FP8 GEMM. Where the image has no FP8 matrix
/// instruction for the processor, the same entries run software atoms.
#[clumsy_compute::kernel(plan)]
pub fn supports_gpu(gpu: &clumsy_compute::launch::Gpu) -> bool {
    use clumsy_compute::launch::{
        Backend,
        Lanes,
    };
    gpu.lanes()
        .is_ok_and(|lanes| gpu.backend != Backend::Cuda || lanes == Lanes::L32)
}

/// Devices where a caller that has another path should take scaled FP8 GEMM.
/// A CUDA processor below SM89 has no FP8 matrix instruction, so such a caller
/// keeps its other path there. `plan` does not consult this: a caller without
/// another path launches on those processors and runs software atoms.
#[clumsy_compute::kernel(plan)]
pub fn selects_gpu(gpu: &clumsy_compute::launch::Gpu) -> bool {
    use clumsy_compute::launch::Backend;
    supports_gpu(gpu) && (gpu.backend != Backend::Cuda || gpu.compute_capability >= (8, 9))
}

#[clumsy_compute::kernel(plan)]
pub fn plan<T>(
    args: &Fp8MatmulArgs<T>,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    let gpu = context.gpu;
    use clumsy_compute::{
        launch::{
            LaunchDecision,
            LaunchError,
            LaunchPlan,
        },
        nn::fp8::{
            BM,
            BN,
            SHARED,
            SUBGROUPS,
        },
    };
    for layout in [args.lhs_scale_layout, args.rhs_scale_layout] {
        if !layout.scalar() && !matches!((layout.row_group, layout.column_group), (1 | 128, 128) | (1, 0)) {
            return Err(LaunchError::InvalidWork(
                "scaled FP8 GEMM requires scalar, K128, or complete-row scales",
            ));
        }
    }
    if args.len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    let matrix = args.m.checked_mul(args.n).ok_or(LaunchError::ArithmeticOverflow)?;
    if matrix == 0 {
        return Err(LaunchError::InvalidWork(
            "nonempty scaled FP8 output needs nonzero matrix dimensions",
        ));
    }
    if !args.len.is_multiple_of(matrix) {
        return Err(LaunchError::InvalidWork("incomplete scaled FP8 output batch"));
    }
    args.len
        .checked_mul(size_of::<T>() as u64)
        .filter(|&bytes| bytes <= isize::MAX as u64)
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let tiles = args
        .m
        .div_ceil(BM as u64)
        .checked_mul(args.n.div_ceil(BN as u64))
        .and_then(|x| x.checked_mul(args.len / matrix))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    if !supports_gpu(gpu) {
        return Err(LaunchError::InvalidGeometry(
            "scaled FP8 GEMM requires a 32-lane CUDA device or HIP wave32/64",
        ));
    }
    LaunchPlan::subgroups(
        tiles,
        SUBGROUPS as u32,
        tiles.min(u64::from(gpu.compute_unit_count) * 4),
        SHARED.end(),
        context,
    )
}

/// # Safety
/// The packet and scratch satisfy clumsy_compute::nn::fp8::run's extent,
/// initialization, encoded-format and convergent-launch requirements.
#[cfg(not(clumsy_spirv))]
#[inline(always)]
unsafe fn map<E: MatrixEngine, T: MemoryValue>(args: &impl Fp8MatmulArgsView<T>)
where
    f32: CastImpl<T>,
{
    use clumsy_compute::nn::fp8;
    let work = fp8::Matmul {
        lhs: args.lhs(),
        rhs: args.rhs(),
        lhs_scales: args.lhs_scales(),
        rhs_scales: args.rhs_scales(),
        lhs_scale_layout: args.lhs_scale_layout(),
        rhs_scale_layout: args.rhs_scale_layout(),
        output: args.output(),
        axes: args.axes(),
        len: args.len() as usize,
        m: args.m() as usize,
        n: args.n() as usize,
        k: args.k() as usize,
        lhs_strides: args.lhs_strides().map(|x| x as usize),
        rhs_strides: args.rhs_strides().map(|x| x as usize),
        batch_rank: args.batch_rank() as usize,
        lhs_offset: args.lhs_offset() as usize,
        rhs_offset: args.rhs_offset() as usize,
    };
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let scratch = unsafe { fp8::SHARED.view() };
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let mut storage = core::mem::MaybeUninit::<[u128; fp8::SHARED.bytes() / 16]>::uninit();
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let scratch = Global::new_mut(storage.as_mut_ptr().cast::<u8>());
    unsafe { fp8::run::<E, T>(&work, scratch) };
}

/// Output storage precision and encoded format select a concrete entrypoint.
pub trait Fp8MatmulKernel: MemoryValue {
    fn kernel(format: QuantizedFormat) -> Option<clumsy_compute::TypedKernel<Fp8MatmulArgs<Self>>>;
}
macro_rules! entries {
    ($name:ident,$ty:ty) => {paste::paste! {
        #[clumsy_compute::kernel(launch=plan, shader_exclude="scaled FP8 GEMM requires the FP8 matrix engine")]
        /// # Safety
        /// The packet satisfies map's complete encoded FP8 GEMM contract.
        pub unsafe fn [<clumsy_matmul_scaled_fp8_ $name _e4m3fn>](args: Fp8MatmulArgs<$ty>) {
            unsafe { map::<Fp8E4M3Engine, $ty>(&args) };
        }
        #[clumsy_compute::kernel(launch=plan, shader_exclude="scaled FP8 GEMM requires the FP8 matrix engine")]
        /// # Safety
        /// The packet satisfies map's complete encoded FP8 GEMM contract.
        pub unsafe fn [<clumsy_matmul_scaled_fp8_ $name _e5m2>](args: Fp8MatmulArgs<$ty>) {
            unsafe { map::<Fp8E5M2Engine, $ty>(&args) };
        }
        impl Fp8MatmulKernel for $ty {
            fn kernel(format: QuantizedFormat) -> Option<clumsy_compute::TypedKernel<Fp8MatmulArgs<Self>>> {
                match format {
                    QuantizedFormat::ScaledF8E4M3FN | QuantizedFormat::BlockScaledF8E4M3FN(_) => Some([<clumsy_matmul_scaled_fp8_ $name _e4m3fn>]::TYPED),
                    QuantizedFormat::ScaledF8E5M2 => Some([<clumsy_matmul_scaled_fp8_ $name _e5m2>]::TYPED),
                    _ => None,
                }
            }
        }
    }};
}
entries!(f32, f32);
entries!(f16, clumsy_compute::F16);
entries!(bf16, clumsy_compute::BF16);
