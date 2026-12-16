//! Dense GEMM image capabilities and host selection for full-FP32 FMA GEMM. Numerical policy is
//! resolved by the caller; TF32 does not enter this full-F32 tuner.
//! Each choice resolves its typed entries during preparation and submits those
//! retained entries on repetition. The device's cache keeps configuration
//! parameters; invocation addresses, entry handles and scratch stay local.
use crate::{
    ImageFact,
    ImageReader,
    ModuleRuntime,
    Probe,
    ResolvedKernel,
    TuningLevel,
    autotune::{
        AutotunableImpl,
        NoApplicableCandidate,
        alignment_class,
    },
    module_runtime::Scratch,
    nn::{
        arguments::{
            MatmulKernel,
            WideMatmulArgs,
        },
        matmul,
    },
};
use anyhow::{
    Result,
    ensure,
};
use clumsy_compute::{
    DType,
    TypedKernel,
    image::{
        DenseMma as DenseModes,
        MmaImplementation,
    },
    launch::{
        Backend,
        Gpu,
        LaunchDecision,
        LaunchError,
    },
    memory::{
        Global,
        Memory,
    },
};
use matmul::TileWorker;
use std::{
    vec,
    vec::Vec,
};

/// Dense implementations compiled into the selected image. Entry availability
/// remains a separate check against the actual executable.
pub struct DenseMma;
impl ImageFact for DenseMma {
    type Value = DenseModes;
    fn read(image: &ImageReader<'_>) -> Result<Self::Value> {
        Ok(image
            .manifest()?
            .map_or(DenseModes::NONE, |record| record.capabilities.dense))
    }
}

/// Tail admission belongs to the selected executable, including when an
/// embedded archive's host symbol table is the union of several target images.
struct DenseMmaTails<T>(core::marker::PhantomData<T>);
impl<T: matmul::mma::MmaMatmulKernel + 'static> ImageFact for DenseMmaTails<T> {
    type Value = Box<[&'static str]>;
    fn read(image: &ImageReader<'_>) -> Result<Self::Value> {
        use clumsy_compute::nn::Gemm;
        use matmul::mma::MmaTile;
        let mut entries = Vec::new();
        let mut add = |name: &'static str| -> Result<()> {
            if !entries.contains(&name) && image.has_export(&std::ffi::CString::new(name)?)? {
                entries.push(name);
            }
            Ok(())
        };
        for reduced_accumulator_precision in [false, true] {
            let op = Gemm {
                reduced_precision: true,
                reduced_accumulator_precision,
            };
            for tile in [MmaTile::Compact, MmaTile::Wide, MmaTile::Large, MmaTile::Deep] {
                if let Some(kernel) = T::mma_kernel_m_tail(op, tile) {
                    add(kernel.name())?;
                }
            }
        }
        if let Some(kernel) = T::HIP_WIDE_SINGLE_M_TAIL {
            add(kernel.name())?;
        }
        if let Some(kernel) = T::U32_WIDE_M_TAIL {
            add(kernel.name())?;
        }
        Ok(entries.into_boxed_slice())
    }
}

/// Optional ALU entries are checked against the selected executable, including
/// archives whose host symbol table combines several targets.
struct DenseAluTransposed<T>(core::marker::PhantomData<T>);
impl<T: matmul::alu::AluMatmulKernel + 'static> ImageFact for DenseAluTransposed<T> {
    type Value = Box<[&'static str]>;
    fn read(image: &ImageReader<'_>) -> Result<Self::Value> {
        let mut entries = Vec::new();
        for kernel in [T::FULL_BT, T::HALF_BT, T::FULL_BT_SMALL, T::HALF_BT_SMALL, T::GEMV_BT]
            .into_iter()
            .flatten()
        {
            if image.has_export(&std::ffi::CString::new(kernel.name())?)? {
                entries.push(kernel.name());
            }
        }
        Ok(entries.into_boxed_slice())
    }
}

fn dense_mode(modes: DenseModes, dtype: DType, operation: clumsy_compute::nn::Gemm) -> MmaImplementation {
    use clumsy_compute::nn::GemmMode;
    match (dtype, operation.mode(dtype)) {
        (DType::F16, Some(GemmMode::F16F32)) => modes.f16_f32,
        (DType::F16, Some(GemmMode::F16F16)) => modes.f16_f16,
        (DType::BF16, Some(GemmMode::BF16F32)) => modes.bf16_f32,
        (DType::F32, Some(GemmMode::Tf32)) => modes.tf32,
        (DType::F8E4M3FN, Some(GemmMode::FP8F32)) => modes.e4m3_f32,
        (DType::F8E4M3FN, Some(GemmMode::FP8F16)) => modes.e4m3_f16,
        (DType::F8E5M2, Some(GemmMode::FP8F32)) => modes.e5m2_f32,
        (DType::F8E5M2, Some(GemmMode::FP8F16)) => modes.e5m2_f16,
        _ => MmaImplementation::Software,
    }
}

impl ModuleRuntime<'_> {
    /// Select a custom dense GEMM entry in the bound NN module. An unavailable
    /// MMA symbol or invalid launch geometry rejects only that candidate.
    pub fn dense_kernel<T: matmul::mma::MmaMatmulKernel>(
        &mut self,
        args: &WideMatmulArgs<T>,
        op: clumsy_compute::nn::Gemm,
    ) -> Result<Option<matmul::MatmulChoice<T>>> {
        use clumsy_compute::nn::GemmMode;
        use matmul::{
            GemmLaunch,
            MatmulChoice,
        };
        let target = match self.gpu().backend {
            // The ordinary CUDA ALU fallback does not require image discovery.
            // Optional MMA or BT entries below probe their selected executable.
            Backend::Cuda => self.gpu().into(),
            Backend::Hip => {
                let modes = *self.image_fact::<DenseMma>()?;
                matmul::NativeMma::Hip {
                    f16: modes.f16_f32.uses_matrix(),
                    bf16: modes.bf16_f32.uses_matrix(),
                    e4m3: modes.e4m3_f32.uses_matrix(),
                    e5m2: modes.e5m2_f32.uses_matrix(),
                }
            }
        };
        let work = GemmLaunch::default();
        matmul::select_available(args, op, target, None, clumsy_compute::nn::GEMM_MODE, |choice| {
            if let MatmulChoice::Alu(kernel) = choice {
                if op.mode(T::DTYPE) == Some(GemmMode::F16F16)
                    && clumsy_compute::nn::gemm::alu::tiled::<true, _>(args)
                    && !matmul::alu::wide_parallel_work(args, self.gpu().compute_unit_count)
                {
                    return Ok(false);
                }
                if [T::FULL_BT_SMALL, T::HALF_BT_SMALL]
                    .into_iter()
                    .flatten()
                    .any(|small| small.name() == kernel.name())
                    && !matmul::alu::small_parallel_work(args, self.gpu().compute_unit_count)
                {
                    return Ok(false);
                }
                if !self.image_fact::<DenseAluTransposed<T>>()?.contains(&choice.name()) {
                    return Ok(false);
                }
                return Ok(matches!(
                    Probe::from_result(self.plan(kernel, args, &work))?,
                    Probe::Eligible(_)
                ));
            }
            if !dense_mode(*self.image_fact::<DenseMma>()?, T::DTYPE, op).uses_matrix() {
                return Ok(false);
            }
            if choice.name().ends_with("_m_tail") && !self.image_fact::<DenseMmaTails<T>>()?.contains(&choice.name()) {
                return Ok(false);
            }
            let plan = match choice {
                MatmulChoice::NarrowMma { kernel, args } => self.plan(kernel, args, &work),
                MatmulChoice::Mma { kernel, .. } => self.plan(kernel, args, &work),
                MatmulChoice::Alu(_) => unreachable!("optional ALU entries are handled above"),
            };
            Ok(matches!(Probe::from_result(plan)?, Probe::Eligible(_)))
        })
    }
}

/// One existing implementation and its legal tunable parameters. Tile/workgroup
/// shapes are compiled into these entries, never arbitrary workgroup-size guesses.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum GemmImpl {
    Reference,
    Shared64,
    Fragment,
    Direct,
    Overlap,
    SplitK { partitions: u32, fused: bool },
}
/// Full-FP32, nonbatched shape/layout identity. Alignment classes replace raw
/// addresses; the prepared invocation always uses the current buffers. Dtype,
/// arithmetic and workspace policy are fixed by this family.
#[derive(Clone, Debug, Eq, PartialEq, Hash, serde::Serialize, serde::Deserialize)]
pub struct GemmKey {
    pub m: u64,
    pub n: u64,
    pub k: u64,
    pub lhs_strides: [u64; 2],
    pub rhs_strides: [u64; 2],
    pub aligned: [bool; 3],
}
/// Fresh invocation binding, including any stream-ordered partial allocation.
pub struct PreparedGemm {
    args: WideMatmulArgs<f32>,
    scratch: Option<Scratch>,
    entries: Entries,
}
enum Entries {
    Single(ResolvedKernel<WideMatmulArgs<f32>>),
    Split {
        compute: ResolvedKernel<matmul::splitk::SplitKArgs>,
        reduce: ResolvedKernel<matmul::splitk::SplitKReduceArgs>,
    },
    Fused(ResolvedKernel<matmul::fused::SplitKFusedArgs>),
}
// Fixed-tile GEMM entries require exactly 256 participants, not merely a legal launch.
fn accepts_plan<A>(
    runtime: &mut ModuleRuntime<'_>,
    kernel: &TypedKernel<A>,
    args: &A,
    fixed_workgroup: bool,
) -> Result<Option<ResolvedKernel<A>>> {
    Ok(match runtime.probe(kernel, args, &())? {
        crate::Probe::Eligible((entry, LaunchDecision::Run(plan)))
            if !fixed_workgroup || plan.config.workgroup_size == [256, 1, 1] =>
        {
            Some(entry)
        }
        crate::Probe::Eligible((entry, LaunchDecision::Skip)) if !fixed_workgroup => Some(entry),
        _ => None,
    })
}
impl GemmImpl {
    fn heuristic_choices(a: &WideMatmulArgs<f32>) -> &'static [Self] {
        // A short transposed product does not amortize the shared transpose.
        if a.rhs_strides == [1, a.k] && a.m < 64 {
            &[Self::Reference]
        } else {
            &[Self::Direct, Self::Fragment, Self::Shared64, Self::Reference]
        }
    }
    fn kernel(self, a: &WideMatmulArgs<f32>) -> Option<TypedKernel<WideMatmulArgs<f32>>> {
        const WORKERS: &[(GemmImpl, TypedKernel<WideMatmulArgs<f32>>)] = &[
            (
                GemmImpl::Shared64,
                matmul::fallback::clumsy_gemm_alu_shared64_fma_f32::TYPED,
            ),
            (
                GemmImpl::Fragment,
                matmul::fragment::clumsy_gemm_simt_frag4_64_f32::TYPED,
            ),
            (GemmImpl::Direct, matmul::direct::clumsy_gemm_alu_direct_a_s1_f32::TYPED),
            (
                GemmImpl::Overlap,
                matmul::overlap::clumsy_gemm_alu_direct_a_overlap2_f32::TYPED,
            ),
        ];
        match self {
            Self::Reference => Some(<f32 as MatmulKernel>::KERNEL),
            Self::Direct if a.rhs_strides == [1, a.k] => Some(matmul::direct::clumsy_gemm_alu_direct_a_bt_f32::TYPED),
            _ => WORKERS
                .iter()
                .find(|(choice, _)| *choice == self)
                .map(|&(_, kernel)| kernel),
        }
    }
    /// Whether this choice is offered for the invocation. It admits only work
    /// its own launch policies accept, and may decline work they would take. A
    /// choice admitted here may still not fit the device; its probe decides that.
    fn eligible(self, gpu: &Gpu, a: &WideMatmulArgs<f32>) -> Result<bool, LaunchError> {
        if a.batch_rank != 0 {
            return Ok(false);
        }
        if self == Self::Reference {
            return Ok(true);
        }
        if gpu.max_work_items_per_workgroup < 256 {
            return Ok(false);
        }
        if !matmul::fallback::eligible(a) {
            return Ok(false);
        }
        if self == Self::Shared64 {
            return Ok(true);
        }
        if a.rhs_strides != [a.n, 1] && self != Self::Direct {
            return Ok(false);
        }
        let admitted = match self {
            Self::Fragment => matmul::fragment::Worker::admit(a),
            Self::Overlap => matmul::overlap::Worker::admit(a),
            Self::SplitK { partitions, fused } => {
                // Preserve the workspace shortlist before computing the
                // worker's checked launch work.
                if Self::workspace(a, partitions, fused).is_none() {
                    return Ok(false);
                }
                if fused {
                    matmul::fused::Worker::preflight(
                        [a.m, a.n, a.k],
                        u64::from(partitions),
                        a.lhs.as_ptr(),
                        a.rhs.as_ptr(),
                        a.output.as_ptr(),
                    )
                } else {
                    matmul::splitk::Worker::preflight(
                        [a.m, a.n, a.k],
                        u64::from(partitions),
                        a.lhs.as_ptr(),
                        a.rhs.as_ptr(),
                    )
                }
            }
            Self::Direct => {
                return Ok(if a.rhs_strides == [1, a.k] {
                    matmul::direct::Worker::<true>::accepts_packet(a)
                } else {
                    matmul::direct::Worker::<false>::accepts_packet(a)
                });
            }
            _ => return Ok(false),
        };
        match admitted {
            Ok(_) => Ok(true),
            // Pre-selection omits entries outside their packet domain. Once an
            // entry is selected, its planner still reports all packet errors.
            Err(LaunchError::InvalidWork(_)) => Ok(false),
            Err(error) => Err(error),
        }
    }
    // The Tensor split-K workspace ceiling is fixed for this cache family.
    // Changing it requires clearing choices cached under this policy.
    fn workspace(a: &WideMatmulArgs<f32>, parts: u32, fused: bool) -> Option<(usize, usize)> {
        let partial = usize::try_from(a.m.checked_mul(a.n)?.checked_mul(u64::from(parts))?)
            .ok()?
            .checked_mul(4)?;
        let counters = if fused {
            usize::try_from((a.m / matmul::fused::Worker::TILE[0]).checked_mul(a.n / matmul::fused::Worker::TILE[1])?)
                .ok()?
                .checked_mul(4)?
        } else {
            0
        };
        let total = partial.checked_add(counters)?;
        (total <= 128 * 1024 * 1024).then_some((partial, total))
    }
}
impl AutotunableImpl for GemmImpl {
    const CACHE_FAMILY: &'static str = "gemm-f32-v1";
    type Key = GemmKey;
    type Args = WideMatmulArgs<f32>;
    type Runtime<'a> = ModuleRuntime<'a>;
    type Prepared = PreparedGemm;
    fn heuristic(runtime: &mut ModuleRuntime<'_>, args: &Self::Args) -> Result<(Self, Self::Prepared)> {
        for &choice in Self::heuristic_choices(args) {
            if let Some(prepared) = choice.prepare(runtime, args)? {
                return Ok((choice, prepared));
            }
        }
        Err(NoApplicableCandidate.into())
    }
    fn key(a: &Self::Args) -> GemmKey {
        GemmKey {
            m: a.m,
            n: a.n,
            k: a.k,
            lhs_strides: a.lhs_strides,
            rhs_strides: a.rhs_strides,
            aligned: [
                alignment_class(a.lhs.as_ptr() as usize) == 0,
                alignment_class(a.rhs.as_ptr() as usize) == 0,
                alignment_class(a.output.as_ptr() as usize) == 0,
            ],
        }
    }
    fn candidates(runtime: &ModuleRuntime<'_>, a: &Self::Args, level: TuningLevel) -> Result<Vec<Self>> {
        if level < TuningLevel::Plans {
            return Ok(Self::heuristic_choices(a).to_vec());
        }
        let mut choices = vec![
            Self::Reference,
            Self::Shared64,
            Self::Fragment,
            Self::Direct,
            Self::Overlap,
        ];
        let splits: &[u32] = if level >= TuningLevel::Parameters {
            &[2, 4, 8]
        } else {
            &[2]
        };
        for &partitions in splits {
            for fused in [false, true] {
                choices.push(Self::SplitK { partitions, fused });
            }
        }
        let mut accepted = 0;
        for index in 0..choices.len() {
            let choice = choices[index];
            if choice.eligible(runtime.gpu(), a)? {
                choices[accepted] = choice;
                accepted += 1;
            }
        }
        choices.truncate(accepted);
        Ok(choices)
    }
    fn prepare(&self, runtime: &mut ModuleRuntime<'_>, a: &Self::Args) -> Result<Option<PreparedGemm>> {
        ensure!(a.batch_rank == 0, "GEMM autotuning requires a nonbatched invocation");
        if !self.eligible(runtime.gpu(), a)? {
            return Ok(None);
        }
        let args = WideMatmulArgs {
            lhs: Global::new(a.lhs.as_ptr()),
            rhs: Global::new(a.rhs.as_ptr()),
            output: Global::new_mut(a.output.as_ptr() as *mut f32),
            len: a.len,
            m: a.m,
            n: a.n,
            k: a.k,
            lhs_strides: a.lhs_strides,
            rhs_strides: a.rhs_strides,
            axes: Global::new(a.axes.as_ptr()),
            batch_rank: a.batch_rank,
        };
        if let Some(kernel) = self.kernel(a) {
            let Some(entry) = accepts_plan(runtime, &kernel, &args, *self != Self::Reference)? else {
                return Ok(None);
            };
            return Ok(Some(PreparedGemm {
                args,
                scratch: None,
                entries: Entries::Single(entry),
            }));
        }
        if let Self::SplitK { partitions, fused } = *self {
            let (partial_bytes, bytes) = Self::workspace(a, partitions, fused).unwrap();
            let Some(scratch) = runtime.scratch(bytes)? else {
                return Ok(None);
            };
            let (partial, guard) = scratch.pointer(runtime)?;
            // The split-K policies take 16-byte-aligned partials as part of their work.
            if !partial.is_multiple_of(16) {
                return Ok(None);
            }
            let (compute, reduce, fused_args) = split_args(a, partitions, partial, partial_bytes);
            let entries = if fused {
                let Some(entry) = accepts_plan(
                    runtime,
                    &matmul::fused::clumsy_gemm_alu_splitk_fused_vec4_unroll8_f32::TYPED,
                    &fused_args,
                    true,
                )?
                else {
                    return Ok(None);
                };
                Entries::Fused(entry)
            } else {
                let Some(compute) = accepts_plan(
                    runtime,
                    &matmul::splitk::clumsy_gemm_alu_splitk_64x128_f32::TYPED,
                    &compute,
                    true,
                )?
                else {
                    return Ok(None);
                };
                let Some(reduce) = accepts_plan(
                    runtime,
                    &matmul::splitk::clumsy_gemm_alu_splitk_reduce_f32::TYPED,
                    &reduce,
                    false,
                )?
                else {
                    return Ok(None);
                };
                Entries::Split { compute, reduce }
            };
            drop(guard);
            return Ok(Some(PreparedGemm {
                args,
                scratch: Some(scratch),
                entries,
            }));
        }
        Ok(None)
    }
    unsafe fn run(&self, runtime: &mut ModuleRuntime<'_>, prepared: &mut PreparedGemm) -> Result<()> {
        if let Entries::Single(entry) = &prepared.entries {
            // SAFETY: prepare retained this entry for these arguments; run's
            // caller keeps the operand guards and matching runtime owner live.
            unsafe { runtime.launch_resolved(entry, &prepared.args, &())? };
            return Ok(());
        }
        if let Self::SplitK { partitions, fused } = *self {
            let scratch = prepared.scratch.as_ref().expect("prepared split-K workspace");
            let (partial, _guard) = scratch.pointer(runtime)?;
            let (partial_bytes, _) = Self::workspace(&prepared.args, partitions, fused).unwrap();
            let (compute, reduce, fused_args) = split_args(&prepared.args, partitions, partial, partial_bytes);
            if let Entries::Fused(entry) = &prepared.entries {
                ensure!(fused, "fused GEMM entry requires its prepared configuration");
                let counters = usize::try_from((prepared.args.m / 64) * (prepared.args.n / 128))?;
                // SAFETY: the guarded workspace includes these aligned counters
                // after the partials. Reset and the retained fused entry use one
                // stream; caller-owned operands outlive their queued accesses.
                unsafe {
                    runtime.zero_u32(partial + partial_bytes as u64, counters)?;
                    runtime.launch_resolved(entry, &fused_args, &())?;
                }
            } else if let Entries::Split {
                compute: compute_entry,
                reduce: reduce_entry,
            } = &prepared.entries
            {
                ensure!(!fused, "split GEMM entries require their prepared configuration");
                // SAFETY: the retained compute entry writes the prepared,
                // guarded partial extent; caller guards retain both operands.
                unsafe {
                    runtime.launch_resolved(compute_entry, &compute, &())?;
                }
                // SAFETY: this stream orders reduction after all partial writes;
                // the same scratch guard and caller's output owner stay live.
                unsafe {
                    runtime.launch_resolved(reduce_entry, &reduce, &())?;
                }
            } else {
                anyhow::bail!("GEMM candidate does not match its prepared entries");
            }
            return Ok(());
        }
        anyhow::bail!("GEMM candidate does not match its prepared backend")
    }
}
fn split_args(
    a: &WideMatmulArgs<f32>,
    parts: u32,
    partial: u64,
    partial_bytes: usize,
) -> (
    matmul::splitk::SplitKArgs,
    matmul::splitk::SplitKReduceArgs,
    matmul::fused::SplitKFusedArgs,
) {
    let compute = matmul::splitk::SplitKArgs {
        lhs: Global::new(a.lhs.as_ptr()),
        rhs: Global::new(a.rhs.as_ptr()),
        partial: Global::new_mut(partial as *mut f32),
        m: a.m,
        n: a.n,
        k: a.k,
        partitions: u64::from(parts),
    };
    let reduce = matmul::splitk::SplitKReduceArgs {
        partial: Global::new(partial as *const f32),
        output: Global::new_mut(a.output.as_ptr() as *mut f32),
        m: a.m,
        n: a.n,
        partitions: u64::from(parts),
    };
    let fused = matmul::fused::SplitKFusedArgs {
        lhs: Global::new(a.lhs.as_ptr()),
        rhs: Global::new(a.rhs.as_ptr()),
        partial: Global::new_mut(partial as *mut f32),
        m: a.m,
        n: a.n,
        k: a.k,
        partitions: u64::from(parts),
        output: Global::new_mut(a.output.as_ptr() as *mut f32),
        completed: Global::new_mut((partial + partial_bytes as u64) as *mut u32),
    };
    (compute, reduce, fused)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::module_runtime::test_gpu;
    use clumsy_compute::launch::LaunchContext;
    use clumsy_compute::launch::{
        Backend,
        KernelResources,
        LaunchError,
        PlanResult,
    };

    fn dense_fact(record: Option<&clumsy_compute::image::ImageManifest<std::string::String>>) -> Result<DenseModes> {
        DenseMma::read(&ImageReader {
            module: "nn",
            target: &crate::Target::Sm(89),
            gpu: test_gpu(Backend::Cuda),
            bytes: &[],
            manifest: &|| Ok(record),
            sections: Some(&|_| panic!("dense facts use the common manifest")),
            exports: &|_| panic!("entry availability is checked by typed selection"),
        })
    }

    #[test]
    fn m_tail_facts_use_actual_exports_from_each_selected_image() {
        use clumsy_compute::BF16;
        let name = "clumsy_matmul_mma_bf16_f32_wide_u32_m_tail";
        for present in [false, true] {
            let found = DenseMmaTails::<BF16>::read(&ImageReader {
                module: "nn",
                target: &crate::Target::Sm(89),
                gpu: test_gpu(Backend::Cuda),
                bytes: &[],
                manifest: &|| Ok(None),
                sections: None,
                exports: &|entry| Ok(present && entry.to_bytes() == name.as_bytes()),
            })
            .unwrap();
            assert_eq!(found.as_ref(), if present { core::slice::from_ref(&name) } else { &[] });
        }
    }

    #[test]
    fn image_fact_dense_projects_the_selected_manifest() {
        use clumsy_compute::image::{
            Capabilities,
            ImageBackend,
            ImageManifest,
        };
        let modes = DenseModes {
            e4m3_f32: MmaImplementation::Native,
            e4m3_f16: MmaImplementation::F32ThenF16,
            ..DenseModes::NONE
        };
        let record = ImageManifest {
            backend: ImageBackend::Cuda,
            cpu: "sm_89",
            ptx: Some(84),
            wave: 32,
            target_features: "",
            compute_features: "",
            package_features: None,
            capabilities: Capabilities {
                dense: modes,
                ..Capabilities::NONE
            },
        }
        .map_strings(std::string::String::from);
        assert_eq!(dense_fact(Some(&record)).unwrap(), modes);
        assert_eq!(dense_fact(None).unwrap(), DenseModes::NONE);
    }

    #[test]
    fn dense_image_modes_keep_input_and_accumulator_choices_independent() {
        use clumsy_compute::nn::Gemm;
        let modes = DenseModes {
            f16_f16: MmaImplementation::Native,
            tf32: MmaImplementation::Native,
            e4m3_f32: MmaImplementation::Native,
            e4m3_f16: MmaImplementation::F32ThenF16,
            e5m2_f32: MmaImplementation::Native,
            ..DenseModes::NONE
        };
        let full = Gemm::default();
        let half = Gemm {
            reduced_accumulator_precision: true,
            ..full
        };
        assert_eq!(dense_mode(modes, DType::F16, full), MmaImplementation::Software);
        assert_eq!(dense_mode(modes, DType::F16, half), MmaImplementation::Native);
        assert_eq!(dense_mode(modes, DType::F8E4M3FN, full), MmaImplementation::Native);
        assert_eq!(dense_mode(modes, DType::F8E4M3FN, half), MmaImplementation::F32ThenF16);
        assert!(dense_mode(modes, DType::F8E4M3FN, half).uses_matrix());
        assert!(!dense_mode(modes, DType::F8E5M2, half).uses_matrix());
        assert_eq!(dense_mode(modes, DType::F8E5M2, full), MmaImplementation::Native);
        assert!(!dense_mode(modes, DType::F32, full).uses_matrix());
        assert!(
            dense_mode(
                modes,
                DType::F32,
                Gemm {
                    reduced_precision: true,
                    ..full
                }
            )
            .uses_matrix()
        );
        assert!(!dense_mode(modes, DType::BF16, full).uses_matrix());
    }

    const RESOURCES: KernelResources = KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 32,
        static_shared_bytes: 0,
        local_bytes: 0,
        max_dynamic_shared_bytes: 48 << 10,
    };
    // A probe treats any other planning error as a defect and reports it.
    fn fits_or_does_not(plan: PlanResult) -> bool {
        matches!(plan, Ok(_) | Err(LaunchError::InvalidGeometry(_)))
    }

    // The plans a choice's preparation probes, with a workspace placed as the policies require.
    fn plans(choice: GemmImpl, a: &WideMatmulArgs<f32>, gpu: &Gpu) -> Vec<PlanResult> {
        if let Some(kernel) = choice.kernel(a) {
            return vec![kernel.plan(
                a,
                &(),
                &LaunchContext {
                    gpu,
                    function: &RESOURCES,
                },
            )];
        }
        let GemmImpl::SplitK { partitions, fused } = choice else {
            return vec![];
        };
        let (partial_bytes, _) = GemmImpl::workspace(a, partitions, fused).unwrap();
        let (compute, reduce, fused_args) = split_args(a, partitions, 0x7000_0000, partial_bytes);
        if fused {
            vec![
                matmul::fused::clumsy_gemm_alu_splitk_fused_vec4_unroll8_f32::TYPED.plan(
                    &fused_args,
                    &(),
                    &LaunchContext {
                        gpu,
                        function: &RESOURCES,
                    },
                ),
            ]
        } else {
            vec![
                matmul::splitk::clumsy_gemm_alu_splitk_64x128_f32::TYPED.plan(
                    &compute,
                    &(),
                    &LaunchContext {
                        gpu,
                        function: &RESOURCES,
                    },
                ),
                matmul::splitk::clumsy_gemm_alu_splitk_reduce_f32::TYPED.plan(
                    &reduce,
                    &(),
                    &LaunchContext {
                        gpu,
                        function: &RESOURCES,
                    },
                ),
            ]
        }
    }

    #[test]
    fn every_admitted_choice_is_work_its_policies_accept() {
        let mut choices = vec![
            GemmImpl::Reference,
            GemmImpl::Shared64,
            GemmImpl::Fragment,
            GemmImpl::Direct,
            GemmImpl::Overlap,
        ];
        for partitions in [2, 4, 8, 32, 33] {
            for fused in [false, true] {
                choices.push(GemmImpl::SplitK { partitions, fused });
            }
        }
        let mut admitted = vec![0usize; choices.len()];
        // Synthetic device addresses: policies read them as numbers and nothing is dereferenced.
        let address = |operand: usize, misaligned: usize| {
            0x1000_0000 * (operand + 1) + if (misaligned >> operand) & 1 == 1 { 4 } else { 0 }
        };
        for backend in [Backend::Cuda, Backend::Hip] {
            for max_work_items_per_workgroup in [128, 1024] {
                let gpu = Gpu {
                    max_work_items_per_workgroup,
                    ..test_gpu(backend)
                };
                for m in [1u64, 32, 64, 128] {
                    for n in [16u64, 32, 64, 128, 256] {
                        for k in [8u64, 16, 24, 32, 64, 128, 512] {
                            for lhs_strides in [[k, 1], [k + 1, 1]] {
                                for rhs_strides in [[n, 1], [1, k], [n + 1, 1]] {
                                    for misaligned in 0..8usize {
                                        for batch_rank in [0u64, 1] {
                                            let a = WideMatmulArgs {
                                                lhs: Global::new(address(0, misaligned) as *const f32),
                                                rhs: Global::new(address(1, misaligned) as *const f32),
                                                output: Global::new_mut(address(2, misaligned) as *mut f32),
                                                len: m * n,
                                                m,
                                                n,
                                                k,
                                                lhs_strides,
                                                rhs_strides,
                                                axes: Global::new(core::ptr::null::<u64>()),
                                                batch_rank,
                                            };
                                            for (count, &choice) in admitted.iter_mut().zip(&choices) {
                                                if choice.eligible(&gpu, &a).unwrap() {
                                                    *count += 1;
                                                    assert!(
                                                        plans(choice, &a, &gpu).into_iter().all(fits_or_does_not),
                                                        "{choice:?} on {backend:?} with a workgroup limit of {max_work_items_per_workgroup}: {m}x{n}x{k}, strides {lhs_strides:?} {rhs_strides:?}, misaligned {misaligned:03b}"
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
        // The sweep reaches every choice the menu can offer, and never one past the partition limit.
        for (choice, count) in choices.iter().zip(admitted) {
            let offered = !matches!(choice, GemmImpl::SplitK { partitions: 33, .. });
            assert_eq!(count > 0, offered, "{choice:?} admitted {count} times");
        }
    }

    fn fixed_args(m: u64, n: u64, k: u64) -> WideMatmulArgs<f32> {
        WideMatmulArgs {
            lhs: Global::new(0x1000 as *const f32),
            rhs: Global::new(0x2000 as *const f32),
            output: Global::new_mut(0x3000 as *mut f32),
            len: m.checked_mul(n).unwrap_or(0),
            m,
            n,
            k,
            lhs_strides: [k, 1],
            rhs_strides: [n, 1],
            axes: Global::new(core::ptr::null()),
            batch_rank: 0,
        }
    }

    #[test]
    fn direct_transposed_is_offered_on_both_native_backends() {
        for backend in [Backend::Cuda, Backend::Hip] {
            for k in [16, 32, 48] {
                let mut args = fixed_args(128, 256, k);
                args.rhs_strides = [1, k];
                // The tuner keeps its existing K >= 32 shortlist even though
                // the underlying Direct worker also accepts one K16 panel.
                assert_eq!(GemmImpl::Direct.eligible(&test_gpu(backend), &args), Ok(k >= 32));
            }
        }
    }

    #[test]
    fn shared_admission_keeps_tuner_heuristics_and_reports_overflow() {
        let gpu = test_gpu(Backend::Cuda);
        for k in [8, 16] {
            let a = fixed_args(64, 128, k);
            assert_eq!(matmul::fragment::Worker::admit(&a), Ok(512));
            assert_eq!(GemmImpl::Fragment.eligible(&gpu, &a), Ok(false));
        }
        let mut a = fixed_args(1 << 62, 128, 32);
        // The tuner restricts individual dimensions to the host index domain.
        let expected = if isize::BITS == 64 {
            Err(LaunchError::ArithmeticOverflow)
        } else {
            Ok(false)
        };
        for choice in [GemmImpl::Fragment, GemmImpl::Overlap] {
            assert_eq!(choice.eligible(&gpu, &a), expected);
        }
        // Direct shortlisting has always checked packet eligibility before
        // its selected plan computes the potentially overflowing work count.
        assert_eq!(GemmImpl::Direct.eligible(&gpu, &a), Ok(isize::BITS == 64));
        assert_eq!(
            matmul::direct::Worker::<false>::admit(&a),
            Err(LaunchError::ArithmeticOverflow)
        );
        // The established split-K workspace policy already declines this
        // shape before its worker becomes an offered candidate.
        for fused in [false, true] {
            assert_eq!(GemmImpl::SplitK { partitions: 2, fused }.eligible(&gpu, &a), Ok(false));
        }
        a.lhs = Global::new(0x1004 as *const f32);
        for choice in [GemmImpl::Fragment, GemmImpl::Overlap] {
            assert_eq!(choice.eligible(&gpu, &a), Ok(false));
        }
    }

    #[test]
    fn splitk_workspace_ceiling_includes_fused_counters() {
        let gpu = test_gpu(Backend::Hip);
        let a = fixed_args(1024, 1024, 512);
        let ceiling = 128 * 1024 * 1024;
        assert_eq!(GemmImpl::workspace(&a, 32, false), Some((ceiling, ceiling)));
        assert_eq!(GemmImpl::workspace(&a, 32, true), None);
        assert!(
            matmul::fused::Worker::preflight([a.m, a.n, a.k], 32, a.lhs.as_ptr(), a.rhs.as_ptr(), a.output.as_ptr(),)
                .is_ok()
        );
        assert_eq!(
            GemmImpl::SplitK {
                partitions: 32,
                fused: false
            }
            .eligible(&gpu, &a),
            Ok(true)
        );
        assert_eq!(
            GemmImpl::SplitK {
                partitions: 32,
                fused: true
            }
            .eligible(&gpu, &a),
            Ok(false)
        );
    }
}
