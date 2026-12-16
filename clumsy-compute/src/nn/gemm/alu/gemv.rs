//! Project a few input rows against contiguous weight rows. A workgroup shares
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
/// Dense `[M,K]` input and `[N,K]` weights, each readable and 8-byte aligned,
/// N positive, K divisible by four. `len = M*N` contiguous outputs and `PARTIALS`
/// words of workgroup-local scratch are writable and disjoint from each other
/// and the inputs. Launch a positive 1D grid of `WORKGROUP_SIZE`-worker groups.
#[inline(always)]
pub unsafe fn run(args: &impl Dense<BF16, Dim = u64>, scratch: impl Memory<f32, Access = ReadWrite>) {
    let (len, n, k) = (args.len() as usize, args.n() as usize, args.k() as usize);
    let mut index = execution::workgroup_id_x() as usize;
    while index < len {
        // Fewer than one small tile of rows: skip division entirely for row zero.
        let mut input = args.lhs();
        let mut col = index;
        while col >= n {
            input = input.offset_elements(k);
            col -= n;
        }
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
                            let x = BF16::load_columns(input.offset_elements(p));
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
            args.output().set(index, BF16::from_f32(sum));
        });
        index += execution::num_workgroups_x() as usize;
        if index < len {
            // The reader must finish before any subgroup overwrites its partial.
            workgroup::shared_barrier();
        }
    }
}
