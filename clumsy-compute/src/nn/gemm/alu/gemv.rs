//! Single-row projection against contiguous weight rows. A workgroup shares
//! one long dot product instead of leaving each output to a single lane.
use super::{
    Dense,
    TileStorage,
    WORKGROUP_SIZE,
};
use crate::{
    BF16,
    FusedMulAdd,
    execution,
    memory::{
        Memory,
        ReadWrite,
    },
    subgroup::{
        DEFAULT_LANES,
        SubgroupValue,
    },
    workgroup::{
        self,
        WorkItemDomain,
        WorkgroupValue,
    },
};

pub const PARTIALS: usize = WORKGROUP_SIZE / DEFAULT_LANES;

/// Accumulate in F32, reducing within each subgroup before combining its
/// partials. This changes the rounding order relative to a serial dot product.
///
/// # Safety
/// One dense `[1,K]` input and `[N,K]` weights, each readable and 8-byte aligned,
/// K divisible by four. The N outputs and `PARTIALS` scratch words are writable
/// and disjoint from each other and the inputs. Launch `WORKGROUP_SIZE` workers.
#[inline(always)]
pub unsafe fn run(args: &impl Dense<BF16, Dim = u64>, scratch: impl Memory<f32, Access = ReadWrite>) {
    let k = args.k() as usize;
    let mut col = execution::workgroup_id_x() as usize;
    while col < args.n() as usize {
        let weights = args.rhs().offset_elements(col * k);
        let partials = WorkgroupValue::<_, PARTIALS>::from_fn(
            #[inline(always)]
            |group| {
                let sums = SubgroupValue::<f32>::from_fn(
                    #[inline(always)]
                    |lane| {
                        let mut sum = 0.0;
                        let mut p = (group as usize * DEFAULT_LANES + lane as usize) * 4;
                        while p < k {
                            let x = BF16::load_columns(args.lhs().offset_elements(p));
                            let w = BF16::load_columns(weights.offset_elements(p));
                            for i in 0..4 {
                                sum = FusedMulAdd::mul_add(x[i].to_f32(), w[i].to_f32(), sum);
                            }
                            p += WORKGROUP_SIZE * 4;
                        }
                        sum
                    },
                );
                sums.fold_shuffle_down::<{ DEFAULT_LANES as u32 }>(
                    SubgroupValue::full_mask(),
                    DEFAULT_LANES as u32 / 2,
                    |step| step / 2,
                    |a, b| a + b,
                )
            },
        );
        partials.for_each(|group, sum| sum.write_lane(scratch.offset_elements(group as usize), 0));
        workgroup::shared_barrier();
        WorkItemDomain::Prefix(1).for_each_item(|_| {
            let mut sum = 0.0;
            for group in 0..PARTIALS {
                sum += scratch.get(group);
            }
            args.output().set(col, BF16::from_f32(sum));
        });
        col += execution::num_workgroups_x() as usize;
        if col < args.n() as usize {
            workgroup::shared_barrier();
        }
    }
}
