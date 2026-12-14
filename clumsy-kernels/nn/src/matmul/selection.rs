//! Host custom-kernel selection; precision and compiled shape stay independent.
use super::{
    GemmLaunch,
    mma::{
        MmaMatmulKernel,
        MmaTile,
    },
};
use crate::arguments::{
    Kernel,
    MatmulArgs,
    WideMatmulArgs,
};
use clumsy_compute::{
    launch::{
        Backend,
        Gpu,
        Lanes,
    },
    nn::{
        Gemm,
        GemmKernelMode,
        GemmMode,
        gemm::mma,
    },
};

/// Native atoms usable by the dense worker. HIP entries can contain either
/// hardware or software atoms under the same symbol name.
#[derive(Clone, Copy)]
pub enum NativeMma {
    None,
    Cuda {
        sm: u32,
        compute_unit_count: u32,
        shared_limit: usize,
    },
    Hip {
        f16: bool,
        bf16: bool,
        e4m3: bool,
        e5m2: bool,
    },
}
impl From<&Gpu> for NativeMma {
    fn from(gpu: &Gpu) -> Self {
        if gpu.backend == Backend::Cuda && gpu.lanes() == Ok(Lanes::L32) {
            Self::Cuda {
                sm: gpu.compute_capability.0 * 10 + gpu.compute_capability.1,
                compute_unit_count: gpu.compute_unit_count,
                shared_limit: gpu.shared_bytes_per_workgroup_optin,
            }
        } else {
            Self::None
        }
    }
}
impl NativeMma {
    fn supports<T: MmaMatmulKernel>(self, op: Gemm) -> bool {
        use clumsy_compute::DType;
        match self {
            Self::None => false,
            Self::Cuda { sm, .. } => sm >= T::MINIMUM_SM,
            Self::Hip { f16, bf16, e4m3, e5m2 } => match (T::DTYPE, op.mode(T::DTYPE)) {
                (DType::F16, Some(GemmMode::F16F32)) => f16,
                (DType::BF16, Some(GemmMode::BF16F32)) => bf16,
                (DType::F8E4M3FN, Some(GemmMode::FP8F32)) => e4m3,
                (DType::F8E5M2, Some(GemmMode::FP8F32)) => e5m2,
                _ => false,
            },
        }
    }
}

pub enum MatmulChoice<T> {
    Alu(Kernel<WideMatmulArgs<T>, GemmLaunch>),
    NarrowMma {
        kernel: Kernel<MatmulArgs<T>, GemmLaunch>,
        args: MatmulArgs<T>,
    },
    Mma {
        kernel: Kernel<WideMatmulArgs<T>, GemmLaunch>,
        tile: MmaTile,
    },
}
impl<T> MatmulChoice<T> {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Alu(kernel) | Self::Mma { kernel, .. } => kernel.name(),
            Self::NarrowMma { kernel, .. } => kernel.name(),
        }
    }
}
/// Existing build configuration supplies the default custom implementation.
pub fn select<T: MmaMatmulKernel>(
    args: &WideMatmulArgs<T>,
    operation: Gemm,
    target: impl Into<NativeMma>,
    preferred: Option<MmaTile>,
) -> Option<MatmulChoice<T>> {
    select_with_mode(args, operation, target, preferred, clumsy_compute::nn::GEMM_MODE)
}
/// Mma prefers eligible native entries; unsupported work remains ALU. Explicit
/// typed MMA dispatch may use software atoms but is never an automatic fallback.
pub fn select_with_mode<T: MmaMatmulKernel>(
    args: &WideMatmulArgs<T>,
    operation: Gemm,
    target: impl Into<NativeMma>,
    preferred: Option<MmaTile>,
    mode: GemmKernelMode,
) -> Option<MatmulChoice<T>> {
    let Ok(choice) = select_available(args, operation, target.into(), preferred, mode, |_| {
        Ok::<_, core::convert::Infallible>(true)
    });
    choice
}
/// Visit eligible MMA entries, then optional staged ALU entries, before the
/// ordinary ALU fallback. The host checks optional exports and their launch plans.
pub fn select_available<T: MmaMatmulKernel, E>(
    args: &WideMatmulArgs<T>,
    operation: Gemm,
    target: NativeMma,
    preferred: Option<MmaTile>,
    mode: GemmKernelMode,
    mut available: impl FnMut(&MatmulChoice<T>) -> Result<bool, E>,
) -> Result<Option<MatmulChoice<T>>, E> {
    if mode == GemmKernelMode::Mma && target.supports::<T>(operation) {
        // More reuse per K panel helps long projections, but not at the cost
        // of leaving SMs idle. Keep the smaller tiles for short/underfilled work.
        let cuda_large = matches!(target, NativeMma::Cuda { compute_unit_count, shared_limit, .. }
            if u64::from(compute_unit_count) <= args.len / (128 * 128)
                && shared_limit >= MmaTile::Large.shared_bytes::<T>())
            && args.k >= 4096
            && match operation.mode(T::DTYPE) {
                Some(GemmMode::F16F32 | GemmMode::BF16F32 | GemmMode::Tf32) => true,
                Some(GemmMode::FP8F32) => {
                    T::DTYPE == clumsy_compute::DType::F8E4M3FN && args.rhs_strides == [1, args.k]
                }
                _ => false,
            };
        let tiles: &[MmaTile] = match &preferred {
            Some(tile) => core::slice::from_ref(tile),
            None if cuda_large => &[MmaTile::Large, MmaTile::Wide, MmaTile::Compact],
            // Split the N tile when that supplies a second workgroup per SM for
            // the row-major half-input path. Keep Wide's reuse on fuller grids.
            None if matches!(target, NativeMma::Cuda { compute_unit_count, .. }
                if args.len / (64 * 128) < 2 * u64::from(compute_unit_count)
                    && args.len / (64 * 64) >= 2 * u64::from(compute_unit_count))
                && args.rhs_strides == [args.n, 1]
                && matches!(operation.mode(T::DTYPE), Some(GemmMode::F16F32 | GemmMode::BF16F32)) =>
            {
                &[MmaTile::Compact, MmaTile::Wide]
            }
            None => &[MmaTile::Wide, MmaTile::Compact],
        };
        // Preserve an existing complete-tile route before trying padded shapes.
        // An explicit preferred tile still has only that one candidate.
        for m_tail in [false, true] {
            for &tile in tiles {
                let shape = tile.shape::<T>();
                let has_m_tail = !args.m.is_multiple_of(shape[0] as u64);
                if mma::tiled_m_tail(args, shape) && has_m_tail == m_tail {
                    // The separate symbol proves that a supplied image implements
                    // guarded M edges. Older full-tile entries keep their contract.
                    let single = if m_tail {
                        T::HIP_WIDE_SINGLE_M_TAIL
                    } else {
                        T::HIP_WIDE_SINGLE
                    };
                    let narrow = if m_tail { T::U32_WIDE_M_TAIL } else { T::U32_WIDE };
                    let hip_f16 = matches!(target, NativeMma::Hip { .. }) && T::DTYPE == clumsy_compute::DType::F16;
                    if (preferred.is_none() || hip_f16)
                        && tile == MmaTile::Wide
                        && matches!(target, NativeMma::Hip { .. })
                        && let Some(kernel) = single
                    {
                        let choice = MatmulChoice::Mma { kernel, tile };
                        if available(&choice)? {
                            return Ok(Some(choice));
                        }
                    }
                    // Other FP16 entries on HIP implement software atoms. If the
                    // native tile doesn't fit or isn't loadable, keep the ALU plan.
                    if hip_f16 {
                        continue;
                    }
                    if args.rhs_strides == [1, args.k]
                        && tile == MmaTile::Wide
                        && let Some(kernel) = narrow
                        && args
                            .m
                            .div_ceil(shape[0] as u64)
                            .checked_mul(args.n / shape[1] as u64)
                            .is_some_and(|tiles| tiles <= u64::from(u32::MAX))
                        && let Some(args) = args.try_narrow()
                    {
                        let choice = MatmulChoice::NarrowMma { kernel, args };
                        if available(&choice)? {
                            return Ok(Some(choice));
                        }
                    }
                    let kernel = if m_tail {
                        T::mma_kernel_m_tail(operation, tile)
                    } else {
                        T::mma_kernel(operation, tile)
                    };
                    if let Some(kernel) = kernel {
                        let choice = MatmulChoice::Mma { kernel, tile };
                        if available(&choice)? {
                            return Ok(Some(choice));
                        }
                    }
                }
            }
        }
    }
    if let Some(kernel) = T::alu_transposed_kernel(args, operation) {
        let choice = MatmulChoice::Alu(kernel);
        if available(&choice)? {
            return Ok(Some(choice));
        }
    }
    Ok(T::alu_kernel(operation).map(MatmulChoice::Alu))
}
