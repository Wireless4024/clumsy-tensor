//! Attention backward preparation. The BF16 fragment layout, ordered dot product,
//! subgroup reduction and dQ clearing adapt FlashAttention-2's
//! flash_bwd_preprocess_kernel.h, kernel_traits.h and utils.h at
//! 6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15. Copyright (c) 2024, Tri Dao.
//! BSD-3-Clause; see LICENSE-FLASH-ATTENTION and THIRD_PARTY_NOTICES.md.
//!
//! Dense token/head rows replace the donor's batch/head grid. Tail and alignment
//! guards cover unpadded Clumsy storage. F32 dO retains the FP8 adjoint's full-subgroup
//! reduction order; BF16 dO uses the donor's row groups of four or eight work items.
use super::*;
use clumsy_compute::{
    row,
    subgroup::DEFAULT_LANES,
};

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct PrepareArgs {
    pub output: Global<BF16>,
    /// Dense BF16 when grad_is_f32 is zero; dense F32 when it is one.
    pub grad: Global<u8>,
    pub delta: Global<f32, ReadWrite>,
    pub dq: Global<f32, ReadWrite>,
    pub rows: u64,
    pub dim: u32,
    pub grad_is_f32: u32,
    /// Number of F32 scratch values to clear; BF16 may use padded tile storage.
    pub dq_elements: u64,
}

#[clumsy_compute::kernel(plan)]
fn plan(a: &PrepareArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    if a.grad_is_f32 == 1 {
        return row::plan(a.rows, context);
    }
    if a.grad_is_f32 != 0 || !(1..=128).contains(&a.dim) {
        return Err(LaunchError::InvalidGeometry("unsupported attention preparation input"));
    }
    let rows = if a.dim <= 32 { 128 } else { 64 };
    let dim = u64::from(a.dim.next_power_of_two().max(32));
    let work = a.rows.div_ceil(rows).max(a.dq_elements.div_ceil(rows * dim));
    if work == 0 {
        return Ok(LaunchDecision::Skip);
    }
    LaunchPlan::subgroups(work, 256 / context.gpu.lanes()?.get(), work, 0, context)
}

#[clumsy_compute::kernel(launch=plan, shader_workgroup=[32,1,1])]
/// Compute one F32 delta per row and initialize the complete dQ accumulator.
///
/// # Safety
/// Dense BF16 output and dO cover rows*dim initialized elements. grad_is_f32 is
/// zero for BF16 dO with dim in 1..=128, or one for F32 dO. delta covers rows F32
/// elements and dq covers dq_elements F32 elements; neither needs prior initialization.
/// F32 dO requires dq_elements == rows*dim; BF16 permits independent padded scratch.
/// Both writable outputs are disjoint from each other and all inputs. Extents
/// and offset products fit usize. CUDA/HIP use 256 work items for BF16, the row
/// plan for F32. Shaders use a single logical subgroup for both. All lanes
/// participate, with other block axes one. The main backward
/// launch follows this preparation on every invocation, including graph replay.
pub unsafe fn clumsy_attention_backward_prepare(a: PrepareArgs) {
    unsafe {
        if a.grad_is_f32 == 1 {
            f32_grad(a);
        } else if a.dim <= 32 {
            bf16_grad::<32, 4, 128>(a);
        } else if a.dim <= 64 {
            bf16_grad::<64, 8, 64>(a);
        } else {
            bf16_grad::<128, 8, 64>(a);
        }
    }
}

#[inline(always)]
unsafe fn load_eight(source: Global<BF16>, count: usize) -> [BF16; 8] {
    unsafe {
        if !cfg!(clumsy_spirv) && count >= 8 && (source.as_ptr() as usize).is_multiple_of(16) {
            source.load::<[BF16; 8]>()
        } else {
            core::array::from_fn(
                #[inline(always)]
                |i| if i < count { source.get(i) } else { BF16::from_bits(0) },
            )
        }
    }
}

#[inline(always)]
unsafe fn bf16_grad<const D: usize, const T: u32, const M: usize>(a: PrepareArgs) {
    // Only the number of rows per pass changes. Each dot still belongs to
    // the same group of T lanes, with the same loads and reduction order.
    const THREADS: usize = if cfg!(clumsy_spirv) { 32 } else { 256 };
    const W: usize = THREADS / DEFAULT_LANES;
    let rows = a.rows as usize;
    let dim = a.dim as usize;
    let grad = a.grad.cast::<BF16>();
    let mut subgroups = WorkgroupValue::<_, W>::from_fn(|_| ());
    let mut block = execution::workgroup_id_x() as usize;
    unsafe {
        while block < rows.div_ceil(M).max((a.dq_elements as usize).div_ceil(M * D)) {
            let first = block * M;
            subgroups.for_each_mut(
                #[inline(always)]
                |subgroup, _| {
                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                    for m in 0..M / (THREADS / T as usize) {
                        let partial = SubgroupValue::<f32>::from_fn(
                            #[inline(always)]
                            |lane| {
                                let local_id = subgroup as usize * DEFAULT_LANES + lane as usize;
                                let row = first + local_id / T as usize + m * (THREADS / T as usize);
                                let mut sum = 0f32;
                                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                                for page in 0..D / (T as usize * 8) {
                                    let col = local_id % T as usize * 8 + page * (T as usize * 8);
                                    let (output, gradient) = if row < rows && col < dim {
                                        let index = row * dim + col;
                                        (
                                            load_eight(a.output.offset_elements(index), dim - col),
                                            load_eight(grad.offset_elements(index), dim - col),
                                        )
                                    } else {
                                        ([BF16::from_bits(0); 8], [BF16::from_bits(0); 8])
                                    };
                                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                                    for i in 0..8 {
                                        let o = output[i].to_f32();
                                        let g = gradient[i].to_f32();
                                        if page == 0 && i == 0 {
                                            sum = g * o;
                                        } else {
                                            sum = FusedMulAdd::mul_add(g, o, sum);
                                        }
                                    }
                                }
                                sum
                            },
                        );
                        let total = partial.fold_shuffle_xor::<T>(
                            SubgroupValue::full_mask(),
                            T / 2,
                            #[inline(always)]
                            |offset| offset / 2,
                            #[inline(always)]
                            |value, peer| value + peer,
                        );
                        total.for_each(
                            #[inline(always)]
                            |lane, value| {
                                let local_id = subgroup as usize * DEFAULT_LANES + lane as usize;
                                let row = first + local_id / T as usize + m * (THREADS / T as usize);
                                if row < rows && local_id.is_multiple_of(T as usize) {
                                    a.delta.set(row, value);
                                }
                            },
                        );
                    }
                    SubgroupValue::<()>::from_fn(|_| ()).for_each(
                        #[inline(always)]
                        |lane, _| {
                            let local_id = subgroup as usize * DEFAULT_LANES + lane as usize;
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                            for chunk in 0..M * D / (THREADS * 4) {
                                let index = block * M * D + (local_id + chunk * THREADS) * 4;
                                if index < a.dq_elements as usize {
                                    let target = a.dq.offset_elements(index);
                                    if !cfg!(clumsy_spirv)
                                        && index + 4 <= a.dq_elements as usize
                                        && (target.as_ptr() as usize).is_multiple_of(16)
                                    {
                                        target.store([0f32; 4]);
                                    } else {
                                        for i in 0..4 {
                                            if index + i < a.dq_elements as usize {
                                                target.set(i, 0f32);
                                            }
                                        }
                                    }
                                }
                            }
                        },
                    );
                },
            );
            block += execution::num_workgroups_x() as usize;
        }
    }
}

#[inline(always)]
unsafe fn f32_grad(a: PrepareArgs) {
    unsafe {
        row::each_row(a.rows as usize, a.dim as usize, || {
            |index, row| {
                let delta = row.fold(
                    row::Value::splat(()),
                    0f32,
                    #[inline(always)]
                    |sum, d, _| {
                        let offset = index * a.dim as usize + d;
                        a.dq.set(offset, 0f32);
                        FusedMulAdd::mul_add(a.grad.cast::<f32>().get(offset), a.output.get(offset).to_f32(), sum)
                    },
                );
                row.combine(
                    delta,
                    #[inline(always)]
                    |a, b| a + b,
                )
                .for_each(
                    #[inline(always)]
                    |lane, value| {
                        if lane == 0 {
                            a.delta.set(index, value);
                        }
                    },
                );
            }
        });
    }
}
