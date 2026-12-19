//! MMA exports and checked host selection. Explicit entries may use software
//! atoms; automatic selection uses only qualified native MMA, otherwise ALU.
//! A CUDA image whose processor lacks an atom's instruction exports that atom's
//! Compact tile only.
use super::alu::AluMatmulKernel;
use crate::arguments::{
    Kernel,
    MatmulArgs,
    WideMatmulArgs,
};
#[cfg(clumsy_host)]
use clumsy_compute::nn::gemm::mma;
use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
    Scalar,
    nn::{
        Gemm,
        GemmMode,
        gemm::{
            GemmConfig,
            GemmDispatch,
            GemmWork,
            Mma,
            Shape,
        },
    },
};
#[cfg(clumsy_host)]
use clumsy_compute::{
    launch::{
        LaunchContext,
        LaunchDecision,
        LaunchError,
        LaunchPlan,
        PlanResult,
    },
    nn::gemm::GemmRequirements,
};

pub use super::GemmLaunch as MmaLaunch;
/// Per-mode implementations compiled into this family. The selected executable
/// must still contain the typed entry before it can be used.
pub const IMAGE_CAPABILITIES: clumsy_compute::image::Capabilities = clumsy_compute::image::Capabilities {
    dense: clumsy_compute::image::DenseMma {
        f16_f32: {
            // The HIP single-stage worker uses whole subgroup tiles while the
            // generic F16 atom remains software. Selection admits only that worker.
            #[cfg(clumsy_hip)]
            {
                if FloatMma::<F16, f32>::NATIVE {
                    clumsy_compute::image::MmaImplementation::Native
                } else {
                    clumsy_compute::image::MmaImplementation::Software
                }
            }
            #[cfg(not(clumsy_hip))]
            {
                FloatMma::<F16, f32>::IMPLEMENTATION
            }
        },
        f16_f16: FloatMma::<F16, F16>::IMPLEMENTATION,
        bf16_f32: FloatMma::<BF16, f32>::IMPLEMENTATION,
        tf32: DenseTf32::IMPLEMENTATION,
        e4m3_f32: FloatMma::<F8E4M3FN, f32>::IMPLEMENTATION,
        e4m3_f16: FloatMma::<F8E4M3FN, F16>::IMPLEMENTATION,
        e5m2_f32: FloatMma::<F8E5M2, f32>::IMPLEMENTATION,
        e5m2_f16: FloatMma::<F8E5M2, F16>::IMPLEMENTATION,
    },
    mmq: clumsy_compute::image::I8Mmq::None,
};
pub use clumsy_compute::nn::gemm::Shape as MmaTile;

#[clumsy_compute::kernel(plan)]
fn plan<T, D: Copy + Into<u64> + TryFrom<u64>>(
    args: &MatmulArgs<T, D>,
    tuning: &MmaLaunch,
    context: &LaunchContext<'_>,
    requirements: GemmRequirements,
) -> PlanResult {
    let gpu = context.gpu;
    let (m, n, k) = (args.m.into(), args.n.into(), args.k.into());
    let tiles = if m == 0 || n == 0 {
        None
    } else {
        let shape = requirements.tile;
        let tiled = if requirements.m_tail {
            mma::tiled_m_tail(args, shape)
        } else {
            mma::tiled(args, shape)
        };
        if !tiled {
            return Err(LaunchError::InvalidWork(
                "MMA requires aligned dense layouts, complete N/K panels and entry-compatible M tiles",
            ));
        }
        for elements in [m.checked_mul(k), n.checked_mul(k), m.checked_mul(n)] {
            elements
                .and_then(|n| n.checked_mul(size_of::<T>() as u64))
                .filter(|&bytes| bytes <= isize::MAX as u64)
                .ok_or(LaunchError::ArithmeticOverflow)?;
        }
        let tiles = m
            .div_ceil(shape[0] as u64)
            .checked_mul(n / shape[1] as u64)
            .filter(|&tiles| D::try_from(tiles).is_ok())
            .ok_or(LaunchError::ArithmeticOverflow)?;
        Some(tiles)
    };
    let lanes = gpu.lanes()?;
    let Some(tiles) = tiles else {
        return Ok(LaunchDecision::Skip);
    };
    if tuning.workgroup_count != 0 {
        LaunchPlan::fixed_workgroup(
            tiles,
            tuning.workgroup_count,
            4 * lanes.get(),
            requirements.shared_bytes,
            context,
        )
    } else {
        LaunchPlan::subgroups(
            tiles,
            4,
            tiles.min(u64::from(gpu.compute_unit_count) * 4),
            requirements.shared_bytes,
            context,
        )
    }
}

/// Concrete entries. Native availability controls automatic selection. A caller
/// can still execute the software atom explicitly, through the Compact tile: it
/// is the only one a CUDA image exports for a processor without the instruction.
pub trait MmaMatmulKernel: AluMatmulKernel {
    const MINIMUM_SM: u32;
    /// Optional 64×128 entry with u32 traversal and pointer-width addresses.
    const U32_WIDE: Option<Kernel<MatmulArgs<Self>, MmaLaunch>> = None;
    /// Optional u32 entry that also handles an incomplete M tile.
    const U32_WIDE_M_TAIL: Option<Kernel<MatmulArgs<Self>, MmaLaunch>> = None;
    /// Single-panel Wide tile for native HIP matrix products with blocking copies.
    const HIP_WIDE_SINGLE: Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> = None;
    /// Single-panel entry with zero-filled M-edge input and masked output.
    const HIP_WIDE_SINGLE_M_TAIL: Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> = None;
    fn mma_kernel(operation: Gemm, tile: MmaTile) -> Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>>;
    fn mma_kernel_m_tail(_: Gemm, _: MmaTile) -> Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> {
        None
    }
}
macro_rules! entry {
    ($name:ident,$planner:ident,$s:ty,$atom:ty,$tile:ident) => {
        entry!($name, $planner, $s, $atom, $tile, WideMatmulArgs);
    };
    ($name:ident,$planner:ident,$s:ty,$atom:ty,$tile:ident,$packet:ident) => {
        entry!($name, $planner, $s, $atom, $tile, $packet, Mma);
    };
    ($name:ident,$planner:ident,$s:ty,$atom:ty,$tile:ident,$packet:ident,$engine:ty) => {
        entry!($name, $planner, $s, $atom, $tile, $packet, $engine;);
    };
    ($name:ident,$planner:ident,$s:ty,$atom:ty,$tile:ident,$packet:ident,$engine:ty;$($option:tt)*) => {
        #[clumsy_compute::kernel(plan)]
        pub fn $planner(args: &$packet<$s>, work: &MmaLaunch, context: &LaunchContext<'_>) -> PlanResult {
            plan(
                args,
                work,
                context,
                GemmConfig::<$engine, $s, { Shape::$tile }>::REQUIREMENTS,
            )
        }
        #[clumsy_compute::kernel(launch=$planner,work=MmaLaunch,shader_workgroup=[128,1,1] $($option)*)]
        /// # Safety
        /// The selected entry's plan, atom, buffers and convergent workgroup
        /// satisfy clumsy_compute::nn::gemm::mma::run.
        pub unsafe fn $name(args: $packet<$s>) {
            let args = unsafe { args.noalias_inputs() };
            type Config = GemmConfig<$engine, $s, { Shape::$tile }>;
            unsafe {
                Config::SHARED.with_scratch::<{ Config::SHARED.len() }>(
                    #[inline(always)]
                    |scratch| {
                        let work = GemmWork::<$atom, _, _>::new(&args, scratch);
                        GemmDispatch::<$engine>::dispatch::<{ Shape::$tile }>(work);
                    },
                );
            }
        }
    };
}
// A CUDA image for a processor without `$native` computes the atom in software,
// at many times the code of the instruction. Such an image exports the Compact
// tile alone, which keeps the software atom callable without the larger tiles.
macro_rules! variants {
    ($mode:ident,$s:ty,$atom:ty,$($native:tt)+) => {
        paste::paste! {
            entry!([<clumsy_matmul_mma_ $mode _compact>],[<plan_ $mode _compact>],$s,$atom,Compact);
            entry!([<clumsy_matmul_mma_ $mode _wide>],[<plan_ $mode _wide>],$s,$atom,Wide,WideMatmulArgs,Mma;,cuda_requires=cfg($($native)+));
            entry!([<clumsy_matmul_mma_ $mode _large>],[<plan_ $mode _large>],$s,$atom,Large,WideMatmulArgs,Mma;,cuda_requires=cfg($($native)+));
            entry!([<clumsy_matmul_mma_ $mode _deep>],[<plan_ $mode _deep>],$s,$atom,Deep,WideMatmulArgs,Mma;,cuda_requires=cfg($($native)+));
            entry!([<clumsy_matmul_mma_ $mode _compact_m_tail>],[<plan_ $mode _compact_m_tail>],$s,$atom,Compact,WideMatmulArgs,Mma<3,true>);
            entry!([<clumsy_matmul_mma_ $mode _wide_m_tail>],[<plan_ $mode _wide_m_tail>],$s,$atom,Wide,WideMatmulArgs,Mma<3,true>;,cuda_requires=cfg($($native)+));
            entry!([<clumsy_matmul_mma_ $mode _large_m_tail>],[<plan_ $mode _large_m_tail>],$s,$atom,Large,WideMatmulArgs,Mma<3,true>;,cuda_requires=cfg($($native)+));
            entry!([<clumsy_matmul_mma_ $mode _deep_m_tail>],[<plan_ $mode _deep_m_tail>],$s,$atom,Deep,WideMatmulArgs,Mma<3,true>;,cuda_requires=cfg($($native)+));
        }
    };
}
use clumsy_compute::{
    mma::{
        FloatMma,
        MmaAtom,
    },
    nn::gemm::mma::DenseTf32,
};
variants!(tf32_f32, f32, DenseTf32, target_feature = "sm_80");
variants!(f16_f32,F16,FloatMma<F16,f32>,target_feature="sm_80");
#[cfg(not(clumsy_cuda))]
entry!(clumsy_matmul_mma_f16_f32_wide_s1,plan_f16_f32_wide_s1,F16,FloatMma<F16,f32>,Wide,WideMatmulArgs,Mma<1>);
#[cfg(not(clumsy_cuda))]
entry!(clumsy_matmul_mma_f16_f32_wide_s1_m_tail,plan_f16_f32_wide_s1_m_tail,F16,FloatMma<F16,f32>,Wide,WideMatmulArgs,Mma<1,true>);
variants!(f16_f16,F16,FloatMma<F16,F16>,target_feature="sm_80");
variants!(bf16_f32,BF16,FloatMma<BF16,f32>,target_feature="sm_80");
#[cfg(not(clumsy_cuda))]
entry!(clumsy_matmul_mma_bf16_f32_wide_s1,plan_bf16_f32_wide_s1,BF16,FloatMma<BF16,f32>,Wide,WideMatmulArgs,Mma<1>);
#[cfg(not(clumsy_cuda))]
entry!(clumsy_matmul_mma_bf16_f32_wide_s1_m_tail,plan_bf16_f32_wide_s1_m_tail,BF16,FloatMma<BF16,f32>,Wide,WideMatmulArgs,Mma<1,true>);
entry!(clumsy_matmul_mma_bf16_f32_wide_u32,plan_bf16_f32_wide_u32,BF16,FloatMma<BF16,f32>,Wide,MatmulArgs,Mma;,cuda_requires=cfg(target_feature="sm_80"));
entry!(clumsy_matmul_mma_bf16_f32_wide_u32_m_tail,plan_bf16_f32_wide_u32_m_tail,BF16,FloatMma<BF16,f32>,Wide,MatmulArgs,Mma<3,true>;,cuda_requires=cfg(target_feature="sm_80"));
variants!(f8e4m3fn_f32,F8E4M3FN,FloatMma<F8E4M3FN,f32>,target_feature="sm_89");
variants!(f8e4m3fn_f16,F8E4M3FN,FloatMma<F8E4M3FN,F16>,target_feature="sm_89");
variants!(f8e5m2_f32,F8E5M2,FloatMma<F8E5M2,f32>,target_feature="sm_89");
variants!(f8e5m2_f16,F8E5M2,FloatMma<F8E5M2,F16>,target_feature="sm_89");

macro_rules! kernels {
    ($mode:ident,$tile:expr)=>{kernels!($mode,$tile,)};
    ($mode:ident,$tile:expr,$($suffix:ident)?)=>{paste::paste! {
        [[<clumsy_matmul_mma_ $mode _compact $($suffix)?>]::TYPED,
         [<clumsy_matmul_mma_ $mode _wide $($suffix)?>]::TYPED,
         [<clumsy_matmul_mma_ $mode _large $($suffix)?>]::TYPED,
         [<clumsy_matmul_mma_ $mode _deep $($suffix)?>]::TYPED][match $tile {MmaTile::Compact=>0,MmaTile::Wide=>1,MmaTile::Large=>2,MmaTile::Deep=>3}]
    }};
}
impl MmaMatmulKernel for f32 {
    const MINIMUM_SM: u32 = 80;
    fn mma_kernel(op: Gemm, tile: MmaTile) -> Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> {
        if op.mode(Self::DTYPE) == Some(GemmMode::Tf32) {
            Some(kernels!(tf32_f32, tile))
        } else {
            None
        }
    }
    fn mma_kernel_m_tail(op: Gemm, tile: MmaTile) -> Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> {
        (op.mode(Self::DTYPE) == Some(GemmMode::Tf32)).then(|| kernels!(tf32_f32, tile, _m_tail))
    }
}
impl MmaMatmulKernel for f64 {
    const MINIMUM_SM: u32 = u32::MAX;
    fn mma_kernel(_: Gemm, _: MmaTile) -> Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> {
        None
    }
}
impl MmaMatmulKernel for BF16 {
    const MINIMUM_SM: u32 = 80;
    #[cfg(not(clumsy_cuda))]
    const HIP_WIDE_SINGLE: Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> =
        Some(clumsy_matmul_mma_bf16_f32_wide_s1::TYPED);
    #[cfg(not(clumsy_cuda))]
    const HIP_WIDE_SINGLE_M_TAIL: Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> =
        Some(clumsy_matmul_mma_bf16_f32_wide_s1_m_tail::TYPED);
    const U32_WIDE: Option<Kernel<MatmulArgs<Self>, MmaLaunch>> = Some(clumsy_matmul_mma_bf16_f32_wide_u32::TYPED);
    const U32_WIDE_M_TAIL: Option<Kernel<MatmulArgs<Self>, MmaLaunch>> =
        Some(clumsy_matmul_mma_bf16_f32_wide_u32_m_tail::TYPED);
    fn mma_kernel(_: Gemm, tile: MmaTile) -> Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> {
        Some(kernels!(bf16_f32, tile))
    }
    fn mma_kernel_m_tail(_: Gemm, tile: MmaTile) -> Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> {
        Some(kernels!(bf16_f32, tile, _m_tail))
    }
}
macro_rules! storage {
    ($s:ty,$sm:literal,$full:ident,$half:ident $(,$single:ident)?) => {
        impl MmaMatmulKernel for $s {
            const MINIMUM_SM: u32 = $sm;
            $(
                #[cfg(not(clumsy_cuda))]
                const HIP_WIDE_SINGLE: Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> = Some($single::TYPED);
                paste::paste! {
                    #[cfg(not(clumsy_cuda))]
                    const HIP_WIDE_SINGLE_M_TAIL: Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> = Some([<$single _m_tail>]::TYPED);
                }
            )?
            fn mma_kernel(op: Gemm, tile: MmaTile) -> Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> {
                Some(if op.reduced_accumulator_precision {
                    kernels!($half, tile)
                } else {
                    kernels!($full, tile)
                })
            }
            fn mma_kernel_m_tail(op: Gemm, tile: MmaTile) -> Option<Kernel<WideMatmulArgs<Self>, MmaLaunch>> {
                Some(if op.reduced_accumulator_precision {
                    kernels!($half, tile, _m_tail)
                } else {
                    kernels!($full, tile, _m_tail)
                })
            }
        }
    };
}
storage!(F16, 80, f16_f32, f16_f16, clumsy_matmul_mma_f16_f32_wide_s1);
storage!(F8E4M3FN, 89, f8e4m3fn_f32, f8e4m3fn_f16);
storage!(F8E5M2, 89, f8e5m2_f32, f8e5m2_f16);
