//! Delta reduction adapted from flash_bwd_preprocess_kernel.h, kernel_traits.h
//! and utils.h at 6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15.
//! Copyright (c) 2024, Tri Dao. BSD-3-Clause; see LICENSE-FLASH-ATTENTION
//! and THIRD_PARTY_NOTICES.md.
use super::*;

/// Dense saved output and cotangent. BF16 training uses a rounded cotangent;
/// FP8 training computes delta from F32 before encoding dO. `rows = tokens * heads`.
/// `dq` may be null when only K/V gradients are requested.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Prepare<T = BF16> {
    pub output: Global<BF16>,
    pub grad: Global<T>,
    pub delta: Global<f32, ReadWrite>,
    pub dq: Global<f32, ReadWrite>,
    pub rows: u64,
    pub dim: u32,
}

#[clumsy_compute::kernel(plan)]
fn admit_prepare<T>(a: &Prepare<T>) -> Result<u64, LaunchError> {
    if !(1..=512).contains(&a.dim) {
        return Err(LaunchError::InvalidWork("invalid attention preparation width"));
    }
    extent(a.rows, a.dim, 1)?;
    Ok(a.rows.div_ceil(THREADS as u64 / if a.dim <= 32 { 4 } else { 8 }))
}

#[clumsy_compute::kernel(plan)]
fn prepare_plan<T>(a: &Prepare<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    plan(admit_prepare(a)?, 0, context)
}

/// Compute row-wise dO·O and clear the complete logical dQ accumulator.
/// # Safety
/// Use the selected plan, initialized `rows * dim` inputs, `rows` writable
/// delta values and, if nonnull, `rows * dim` writable dQ values. Outputs
/// are disjoint from one another and the inputs.
#[clumsy_compute::kernel(admit = admit_prepare, launch = prepare_plan, max_threads = THREADS)]
pub unsafe fn clumsy_flash_prepare(a: Prepare) {
    unsafe {
        if a.dim <= 32 {
            prepare::<_, 4>(a);
        } else {
            prepare::<_, 8>(a);
        }
    }
}

/// # Safety
/// As for [`clumsy_flash_prepare`], using the dense F32 cotangent.
#[clumsy_compute::kernel(admit = admit_prepare, launch = prepare_plan, max_threads = THREADS)]
pub unsafe fn clumsy_flash_prepare_f32(a: Prepare<f32>) {
    unsafe {
        if a.dim <= 32 {
            prepare::<_, 4>(a);
        } else {
            prepare::<_, 8>(a);
        }
    }
}

#[inline(always)]
unsafe fn load<T: MemoryValue + Into<f32> + Default>(source: Global<T>, index: usize, left: usize) -> [T; 8] {
    let src = source.offset_elements(index);
    unsafe {
        if left >= 8 && (src.as_ptr() as usize).is_multiple_of(16) {
            src.load::<[T; 8]>()
        } else {
            core::array::from_fn(|i| if i < left { src.get(i) } else { T::default() })
        }
    }
}

#[inline(always)]
unsafe fn prepare<T: MemoryValue + Into<f32> + Default, const W: u32>(a: Prepare<T>) {
    let mut block = execution::workgroup_id_x() as usize;
    let rows = a.rows as usize;
    let dim = a.dim as usize;
    let batch = THREADS / W as usize;
    unsafe {
        while block < rows.div_ceil(batch) {
            let mut state = Workgroup::<_, THREADS>::new(0f32);
            let row = |i| block * batch + (i / W) as usize;
            state.phase_linear(
                #[inline(always)]
                |item, sum| {
                    let mut col = (item % W) as usize * 8;
                    while row(item) < rows && col < dim {
                        let index = row(item) * dim + col;
                        let grad = load(a.grad, index, dim - col);
                        let output = load(a.output, index, dim - col);
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                        for i in 0..8 {
                            *sum = FusedMulAdd::mul_add(grad[i].into(), output[i].to_f32(), *sum);
                        }
                        if !a.dq.as_ptr().is_null() {
                            let dst = a.dq.offset_elements(index);
                            if col + 8 <= dim && (dst.as_ptr() as usize).is_multiple_of(16) {
                                dst.store([0f32; 4]);
                                dst.offset_elements(4).store([0f32; 4]);
                            } else {
                                for i in 0..8.min(dim - col) {
                                    dst.set(i, 0.);
                                }
                            }
                        }
                        col += W as usize * 8;
                    }
                },
            );
            state.subgroup(
                |&v| v,
                |v| v.fold_shuffle_xor::<W>(SubgroupValue::full_mask(), W / 2, |n| n / 2, |x, y| x + y),
                |v, x| *v = x,
            );
            state.phase_linear(
                #[inline(always)]
                |item, x| {
                    if item.is_multiple_of(W) && row(item) < rows {
                        a.delta.set(row(item), *x);
                    }
                },
            );
            block += execution::num_workgroups_x() as usize;
        }
    }
}

/// Convert accumulated derivatives from `[rows, group, dim]` to `[rows, dim]`.
/// Use group 1 for dQ, query heads per KV head for dK/dV. Apply `scale`
/// once per accumulated head, then round *before* reducing grouped heads.
/// Use `scale = 1` for BF16 contributions already scaled by dense backward.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Finalize<T = f32> {
    pub source: Global<T>,
    pub output: Global<BF16, ReadWrite>,
    pub rows: u64,
    pub dim: u32,
    pub group: u32,
    pub scale: f32,
}

#[clumsy_compute::kernel(plan)]
fn admit_finalize<T>(a: &Finalize<T>) -> Result<u64, LaunchError> {
    if !(1..=512).contains(&a.dim) || a.group == 0 {
        return Err(LaunchError::InvalidWork("invalid attention gradient geometry"));
    }
    extent(a.rows, a.dim, a.group)?;
    Ok(a.rows * u64::from(a.dim))
}

#[clumsy_compute::kernel(plan)]
fn finalize_plan<T>(a: &Finalize<T>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(admit_finalize(a)?, context)
}

/// # Safety
/// `source` contains all contributions as specified by [`Finalize`]. Output
/// has `rows * dim` writable elements disjoint from it. Use the selected plan.
#[clumsy_compute::kernel(admit = admit_finalize, launch = finalize_plan)]
pub unsafe fn clumsy_flash_finalize(a: Finalize) {
    unsafe { finalize(a) }
}

/// Reduce the per-query-head BF16 contributions from dense backward.
/// # Safety
/// As for [`clumsy_flash_finalize`], with a BF16 source.
#[clumsy_compute::kernel(admit = admit_finalize, launch = finalize_plan)]
pub unsafe fn clumsy_flash_finalize_bf16(a: Finalize<BF16>) {
    unsafe { finalize(a) }
}

#[inline(always)]
unsafe fn finalize<T: MemoryValue + Into<f32>>(a: Finalize<T>) {
    let dim = a.dim as usize;
    let mut index = execution::global_id_x();
    while index < a.rows as usize * dim {
        let base = index / dim * a.group as usize * dim + index % dim;
        let read = |head: u32| {
            let value = unsafe { a.source.get(base + head as usize * dim) };
            BF16::from_f32(value.into() * a.scale)
        };
        let mut out = read(0);
        if a.group != 1 {
            let mut sum = out.to_f32();
            for head in 1..a.group {
                sum += read(head).to_f32();
            }
            out = BF16::from_f32(sum);
        }
        unsafe {
            a.output.set(index, out);
        }
        index += execution::global_size_x();
    }
}
