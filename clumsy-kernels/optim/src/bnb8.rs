//! Blockwise dynamic-8-bit AdamW moments, with native CPU/CUDA/HIP phases.
//! The codec derives from bitsandbytes (Facebook, Inc. and affiliates, MIT).
//! See THIRD_PARTY_NOTICES.md and LICENSE-BITSANDBYTES for full provenance.
use crate::AdamWCoefficients;
use clumsy_compute::{
    Cast,
    CastImpl,
    TypedKernel,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    subgroup::SubgroupValue,
    workgroup::{
        self,
        Workgroup,
    },
};
mod codebooks;
pub use codebooks::{
    CODEBOOK_SHA256,
    SIGNED,
    UNSIGNED,
};
pub const BLOCK: usize = 256;
const STRIDE: usize = 257;
const SUBGROUP_PARTIALS: usize = 4 * STRIDE;
const OLD: usize = SUBGROUP_PARTIALS + 16;
const NEXT: usize = OLD + 2;
const SCRATCH: usize = NEXT + 2;

#[inline(always)]
fn nearest<const SIGNED: bool>(code: impl Fn(usize) -> f32, x: f32) -> u8 {
    let mut pivot = 127usize;
    let mut upper_pivot = 255usize;
    let mut lower_pivot = 0usize;
    let mut lower = if SIGNED { -1. } else { 0. };
    let mut upper = 1.;
    let mut val = code(pivot);
    let mut step = 64usize;
    while step != 0 {
        if x > val {
            lower_pivot = pivot;
            lower = val;
            pivot += step;
        } else {
            upper_pivot = pivot;
            upper = val;
            pivot -= step;
        }
        val = code(pivot);
        step /= 2;
    }
    if x > val {
        if x > (upper + val) * 0.5 {
            upper_pivot as u8
        } else {
            pivot as u8
        }
    } else if x < (lower + val) * 0.5 {
        lower_pivot as u8
    } else {
        pivot as u8
    }
}
#[inline(always)]
fn signed_correction(code: u8, value: f32) -> u8 {
    if (code < 127) != value.is_sign_negative() {
        (code as i32 + if value > 0. { 1 } else { -1 }) as u8
    } else {
        code
    }
}
/// Raw codec: callers requiring finite state must validate values and scales.
/// Negative zero selects 126; positive zero selects 127, including zero scale.
pub fn encode_signed(value: f32, absmax: f32) -> u8 {
    signed_correction(
        if absmax == 0. {
            127
        } else {
            nearest::<true>(|i| SIGNED[i], value / absmax)
        },
        value,
    )
}
#[inline(always)]
fn second_moment_code(code: impl Fn(usize) -> f32, value: f32, absmax: f32) -> u8 {
    if absmax == 0. {
        0
    } else {
        // A lost variance with surviving momentum leaves only epsilon in AdamW's
        // denominator. Test the unscaled value: normalization can underflow.
        nearest::<false>(code, value / absmax).max(u8::from(value > 0.))
    }
}
/// Encode a nonnegative second moment. Reserve code zero for true zero in
/// nonempty-scale blocks; round other values to the nearest positive code.
pub fn encode_unsigned(value: f32, absmax: f32) -> u8 {
    second_moment_code(|i| UNSIGNED[i], value, absmax)
}
pub fn decode_signed(code: u8, absmax: f32) -> f32 {
    SIGNED[code as usize] * absmax
}
pub fn decode_unsigned(code: u8, absmax: f32) -> f32 {
    UNSIGNED[code as usize] * absmax
}
#[inline(always)]
fn nonnegative_finite(value: f32) -> bool {
    // Positive finite encodings precede +infinity; -0 also satisfies >= 0.
    // This is equivalent to is_finite() && value >= 0 without two floating
    // classification/comparison sequences in every worker's update.
    let bits = value.to_bits();
    bits < 0x7f80_0000 || bits == 0x8000_0000
}

#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
pub struct Bnb8Args<T> {
    pub parameter: Global<T, ReadWrite>,
    pub master: Global<f32, ReadWrite>,
    pub gradient: Global<u8>,
    pub first: Global<u8, ReadWrite>,
    pub second: Global<u8, ReadWrite>,
    pub first_scale: Global<f32, ReadWrite>,
    pub second_scale: Global<f32, ReadWrite>,
    pub status: Global<u8, ReadWrite>,
    pub len: u64,
    pub use_master: u32,
    pub gradient_bf16: u32,
    pub coefficients: AdamWCoefficients,
}

impl<T> Bnb8Args<T>
where
    Self: clumsy_compute::Entry,
{
    pub fn kernel(&self) -> TypedKernel<Self> {
        <Self as clumsy_compute::Entry>::KERNEL
    }
    #[cfg(not(any(clumsy_cuda, clumsy_hip, clumsy_spirv)))]
    /// # Safety
    /// The packet satisfies map's full extent, disjointness and initialization contract.
    pub unsafe fn dispatch(self) {
        self.kernel().dispatch(self);
    }
}
#[clumsy_compute::kernel(plan)]
pub fn plan<T>(
    a: &Bnb8Args<T>,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    let gpu = context.gpu;
    use clumsy_compute::launch::{
        LaunchConfig,
        LaunchDecision,
        LaunchError,
        LaunchPlan,
    };
    if a.len == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if a.use_master > 1 || a.gradient_bf16 > 1 {
        return Err(LaunchError::InvalidWork("invalid BNB8 precision mode"));
    }
    let work = a.len.div_ceil(BLOCK as u64);
    let cap = (u64::from(gpu.compute_unit_count) * 4).min(u64::from(gpu.max_grid(0, BLOCK as u32)));
    let config = LaunchConfig {
        workgroup_count: [work.min(cap) as u32, 1, 1],
        workgroup_size: [BLOCK as u32, 1, 1],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan {
        config,
        work_items: work,
    }))
}
#[derive(Clone, Copy)]
struct Worker {
    first: f32,
    second: f32,
    max_first: f32,
    max_second: f32,
}
#[cfg(any(clumsy_cuda, clumsy_hip))]
type Scratch = clumsy_compute::memory::SharedMemory<f32>;
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
type Scratch = Global<f32, ReadWrite>;
#[inline(always)]
unsafe fn with_scratch(body: impl FnOnce(Scratch)) {
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    clumsy_compute::shared_memory!(scratch:[f32;SCRATCH]);
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let mut storage = core::mem::MaybeUninit::<[f32; SCRATCH]>::uninit();
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let scratch = Global::new_mut(storage.as_mut_ptr().cast::<f32>());
    body(scratch);
}
#[inline(always)]
unsafe fn subgroup_max(workers: &mut Workgroup<Worker, BLOCK>) {
    let members = SubgroupValue::full_mask();
    workers.subgroup(
        |w| w.max_first,
        #[inline(always)]
        |v| v.fold_shuffle_down::<32>(members, 16, |offset| offset / 2, f32::max),
        |w, v| w.max_first = v,
    );
    workers.subgroup(
        |w| w.max_second,
        #[inline(always)]
        |v| v.fold_shuffle_down::<32>(members, 16, |offset| offset / 2, f32::max),
        |w, v| w.max_second = v,
    );
}
/// # Safety
/// Parameter `T[len]`, optional master `F32[len]`, gradient `BF16/F32[len]`, codes
/// `U8[len]`, scales `F32[ceil(len/256)]` and status `U8[ceil(len/256)]` are initialized,
/// aligned, same-owner and pairwise disjoint; writable values have no conflicting
/// access. All extents/address arithmetic fit usize/isize. Coefficients are valid.
/// Native launch uses exactly 256 work items, unit Y/Z dimensions. Status is set to
/// 1 for any nonfinite input/update or invalid scale, otherwise 0. An error can
/// leave partial weights and state; the caller must reject continuation.
#[inline(always)]
pub unsafe fn map<T: MemoryValue + CastImpl<f32>>(a: &impl Bnb8ArgsView<T>)
where
    f32: CastImpl<T>,
{
    if a.len() == 0 {
        return;
    }
    with_scratch(
        #[inline(always)]
        |scratch| {
            if a.coefficients().nesterov != 0 {
                map_mode::<T, true>(a, scratch);
            } else {
                map_mode::<T, false>(a, scratch);
            }
        },
    );
}
#[inline(always)]
unsafe fn map_mode<T: MemoryValue + CastImpl<f32>, const NESTEROV: bool>(a: &impl Bnb8ArgsView<T>, scratch: Scratch)
where
    f32: CastImpl<T>,
{
    let blocks = (a.len() as usize).div_ceil(BLOCK);
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    let (mut block_index, step) = (
        clumsy_compute::execution::workgroup_id_x() as usize,
        clumsy_compute::execution::num_workgroups_x() as usize,
    );
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    let (mut block_index, step) = (0usize, 1usize);
    if block_index >= blocks {
        return;
    }
    let mut workers = Workgroup::<Worker, BLOCK>::new(Worker {
        first: 0.,
        second: 0.,
        max_first: 0.,
        max_second: 0.,
    });
    workers.phase::<BLOCK>(
        #[inline(always)]
        |work_item, _| {
            let index = work_item.index as usize;
            for bank in 0..2 {
                scratch.set(bank * STRIDE + index, SIGNED[index]);
                scratch.set((bank + 2) * STRIDE + index, UNSIGNED[index]);
            }
        },
    );
    while block_index < blocks {
        workers.phase::<BLOCK>(
            #[inline(always)]
            |work_item, _| {
                if work_item.index == 0 {
                    scratch.set(OLD, a.first_scale().get(block_index));
                    scratch.set(OLD + 1, a.second_scale().get(block_index));
                }
            },
        );
        // Only staged codebooks and OLD scales are consumed across workers.
        workgroup::shared_barrier();
        workers.phase::<BLOCK>(
            #[inline(always)]
            |work_item, w| {
                w.first = 0.;
                w.second = 0.;
                w.max_first = 0.;
                w.max_second = 0.;
                let i = block_index * BLOCK + work_item.index as usize;
                if i < a.len() as usize {
                    let bank = (work_item.index & 1) as usize;
                    let sm = scratch.get(OLD);
                    let sv = scratch.get(OLD + 1);
                    let first = scratch.get(bank * STRIDE + a.first().get(i) as usize) * sm;
                    let second = scratch.get((bank + 2) * STRIDE + a.second().get(i) as usize) * sv;
                    let gradient = if a.gradient_bf16() != 0 {
                        a.gradient().cast::<clumsy_compute::BF16>().get(i).conv::<f32>()
                    } else {
                        a.gradient().cast::<f32>().get(i)
                    };
                    let parameter = if a.use_master() != 0 {
                        a.master().get(i)
                    } else {
                        a.parameter().get(i).conv::<f32>()
                    };
                    let [parameter, first, second] =
                        crate::scalar::adamw_f32::<NESTEROV>(parameter, first, second, gradient, &a.coefficients());
                    let shadow = parameter.conv::<T>();
                    w.first = first;
                    w.second = second;
                    let valid = nonnegative_finite(sm)
                        && nonnegative_finite(sv)
                        && gradient.is_finite()
                        && parameter.is_finite()
                        && shadow.conv::<f32>().is_finite()
                        && first.is_finite()
                        && second.is_finite()
                        && second >= 0.;
                    w.max_first = if valid { first.abs() } else { f32::INFINITY };
                    w.max_second = if valid { second.abs() } else { f32::INFINITY };
                    if valid {
                        if a.use_master() != 0 {
                            a.master().set(i, parameter);
                        }
                        a.parameter().set(i, shadow);
                    }
                }
            },
        );
        subgroup_max(&mut workers);
        workers.phase::<BLOCK>(
            #[inline(always)]
            |work_item, w| {
                if work_item.index % 32 == 0 {
                    let offset = SUBGROUP_PARTIALS + (2 * (work_item.index / 32)) as usize;
                    scratch.set(offset, w.max_first);
                    scratch.set(offset + 1, w.max_second);
                }
            },
        );
        workgroup::shared_barrier();
        // On wave64 the first complete physical subgroup participates; both
        // logical32 groups reduce identically, and only work item zero publishes.
        workers.first_subgroup(
            #[inline(always)]
            |workers| {
                workers.phase::<BLOCK>(
                    #[inline(always)]
                    |work_item, w| {
                        let lane = (work_item.index % 32) as usize;
                        w.max_first = if lane < 8 {
                            scratch.get(SUBGROUP_PARTIALS + 2 * lane)
                        } else {
                            f32::NAN
                        };
                        w.max_second = if lane < 8 {
                            scratch.get(SUBGROUP_PARTIALS + 2 * lane + 1)
                        } else {
                            f32::NAN
                        };
                    },
                );
                subgroup_max(workers);
                workers.phase::<BLOCK>(
                    #[inline(always)]
                    |work_item, w| {
                        if work_item.index == 0 {
                            scratch.set(NEXT, w.max_first);
                            scratch.set(NEXT + 1, w.max_second);
                            let valid = w.max_first.is_finite() && w.max_second.is_finite();
                            a.status().set(block_index, u8::from(!valid));
                            if valid {
                                a.first_scale().set(block_index, w.max_first);
                                a.second_scale().set(block_index, w.max_second);
                            }
                        }
                    },
                );
            },
        );
        // Encoding consumes NEXT in shared memory. Global outputs belong to
        // this quantization block and are not read by another worker here.
        workgroup::shared_barrier();
        workers.phase::<BLOCK>(
            #[inline(always)]
            |work_item, w| {
                let i = block_index * BLOCK + work_item.index as usize;
                if i < a.len() as usize {
                    let sm = scratch.get(NEXT);
                    let sv = scratch.get(NEXT + 1);
                    if sm.is_finite() && sv.is_finite() {
                        let bank = (work_item.index & 1) as usize;
                        let code = if sm == 0. {
                            127
                        } else {
                            nearest::<true>(|i| scratch.get(bank * STRIDE + i), w.first / sm)
                        };
                        a.first().set(i, signed_correction(code, w.first));
                        let code = second_moment_code(|i| scratch.get((bank + 2) * STRIDE + i), w.second, sv);
                        a.second().set(i, code);
                    }
                }
            },
        );
        // OLD and NEXT are separate: the next initial barrier also protects
        // reuse of subgroup partials until every worker has encoded this block.
        block_index += step;
    }
}
#[clumsy_compute::kernel(launch=plan, entry = ())]
/// # Safety
/// Packet satisfies map's initialized extents and phase/launch contract.
pub unsafe fn clumsy_adamw_bnb8_f32(a: Bnb8Args<f32>) {
    map(&a);
}
#[clumsy_compute::kernel(launch=plan, entry = ())]
/// # Safety
/// Packet satisfies map's initialized extents and phase/launch contract.
pub unsafe fn clumsy_adamw_bnb8_bf16(a: Bnb8Args<clumsy_compute::BF16>) {
    map(&a);
}
