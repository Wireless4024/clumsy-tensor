//! Finalize physical K/V accumulators after every query-head contribution.
//! Per-head BF16 rounding precedes the grouped-head F32 reduction.
use super::*;
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Cast,
    row,
    subgroup::DEFAULT_LANES,
};

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct FinalizeArgs {
    pub source: Global<f32>,
    pub output: Global<BF16, ReadWrite>,
    pub elements: u64,
    pub dim: u32,
    pub group: u32,
    pub scale: f32,
    pub scaled: u32,
}

#[clumsy_compute::kernel(plan)]
fn admit(a: &FinalizeArgs) -> Result<u64, LaunchError> {
    if !(1..128).contains(&a.group) || a.scaled > 1 || (a.elements != 0 && a.dim == 0) {
        return Err(LaunchError::InvalidGeometry("unsupported attention finalization"));
    }
    Ok(a.elements)
}

#[clumsy_compute::kernel(plan)]
fn plan(a: &FinalizeArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    admit(a)?;
    if a.group.is_power_of_two() && a.group <= 32 {
        LaunchPlan::linear(a.elements, 128, 4, context)
    } else {
        row::plan(a.elements, context)
    }
}

#[clumsy_compute::kernel(launch=plan, admit=admit, shader_workgroup=[32,1,1])]
/// Scale when requested, round each query head, sum its group, then round again.
///
/// # Safety
/// Source is dense initialized F32 [slots, kv_heads, group, dim]. Output holds
/// elements = slots*kv_heads*dim writable BF16 values, disjoint from source.
/// All products and offsets fit usize. group is in 1..128; scaled is zero or one.
/// Nonempty output requires dim > 0. The caller selects the generic row reduction
/// contract, not a full/column reduction. Native launches use the selected
/// one-dimensional plan. The source includes all physical-page alias contributions.
pub unsafe fn clumsy_attention_backward_finalize(a: FinalizeArgs) {
    if a.dim == 0 {
        return;
    }
    unsafe {
        match a.group {
            1 => return independent::<1>(a),
            2 => return independent::<2>(a),
            4 => return independent::<4>(a),
            8 => return independent::<8>(a),
            16 => return independent::<16>(a),
            32 => return independent::<32>(a),
            _ => {}
        }
        row::each_row(a.elements as usize, a.group as usize, || {
            |index, row| {
                let base = (index / a.dim as usize) * a.group as usize * a.dim as usize + index % a.dim as usize;
                let read = |head: usize| {
                    let value = a.source.get(base + head * a.dim as usize);
                    let value = if a.scaled == 1 { value * a.scale } else { value };
                    value.conv::<BF16>().to_f32()
                };
                let sum = if a.group == 1 {
                    // An identity sum_to_shape performs no addition, including
                    // no +0 that would change a negative zero.
                    row::Value::from_fn(|_| read(0))
                } else {
                    row.reduce(
                        row::Value::splat(()),
                        0f32,
                        #[inline(always)]
                        |head, _| read(head),
                        #[inline(always)]
                        |a, b| a + b,
                    )
                };
                sum.for_each(
                    #[inline(always)]
                    |lane, value| {
                        if lane == 0 {
                            a.output.set(index, value.conv::<BF16>());
                        }
                    },
                );
            }
        });
    }
}

/// Consecutive work items own consecutive channels, avoiding mostly idle subgroups
/// for small head groups. The balanced scalar tree reproduces row lane zero,
/// including its initial and padded-lane additions; it does not reassociate it.
#[inline(always)]
unsafe fn independent<const G: usize>(a: FinalizeArgs) {
    let mut index = execution::global_id_x();
    let stride = execution::global_size_x();
    unsafe {
        while index < a.elements as usize {
            let base = (index / a.dim as usize) * G * a.dim as usize + index % a.dim as usize;
            let mut values: [f32; G] = core::array::from_fn(
                #[inline(always)]
                |head| {
                    let value = a.source.get(base + head * a.dim as usize);
                    let value = if a.scaled == 1 { value * a.scale } else { value };
                    let value = value.conv::<BF16>().to_f32();
                    if G == 1 { value } else { 0f32 + value }
                },
            );
            let mut width = G;
            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
            while width > 1 {
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                for i in 0..width / 2 {
                    values[i] = values[2 * i] + values[2 * i + 1];
                }
                width /= 2;
            }
            let mut sum = values[0];
            if G > 1 {
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                for _ in G.ilog2()..DEFAULT_LANES.ilog2() {
                    sum += 0f32;
                }
            }
            a.output.set(index, sum.conv::<BF16>());
            index += stride;
        }
    }
}
