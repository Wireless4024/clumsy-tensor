//! A single contiguous row against transposed weights. Unlike native GEMV,
//! each subgroup owns two dots so it can write one complete shader word.
use super::GemmArgs;
use clumsy_compute::{
    BF16,
    BF16x2,
    Cast,
    FusedMulAdd,
    execution,
    memory::Memory,
    subgroup::{
        DEFAULT_LANES,
        SubgroupValue,
    },
};

#[clumsy_compute::kernel(plan)]
fn admit(args: &GemmArgs<BF16>) -> Result<u64, clumsy_compute::launch::LaunchError> {
    use clumsy_compute::{
        launch::LaunchError,
        memory::MemoryInfo,
    };
    if args.m != 1
        || args.batch_rank != 0
        || args.len != u64::from(args.n)
        || args.n == 0
        || !args.n.is_multiple_of(2)
        || args.k < super::vector::MIN_K
        || !args.k.is_multiple_of(2)
        || u64::from(args.k) * args.len > i32::MAX as u64
        || args.lhs_strides[1] != 1
        || args.rhs_strides != [1, args.k]
        || !args.lhs.is_aligned_by(4)
        || !args.rhs.is_aligned_by(4)
        || !args.output.is_aligned_by(4)
    {
        return Err(LaunchError::InvalidWork(
            "BF16 shader GEMV needs one word-aligned row and paired dense weight rows",
        ));
    }
    Ok(args.len / 2 * DEFAULT_LANES as u64)
}

// A BF16 is already the high half of an F32, even for subnormals. Feed the
// two halves straight to the FMAs instead of normalizing each significand.
#[inline(always)]
fn operands(pair: BF16x2) -> [f32; 2] {
    let bits = pair.to_bits();
    [f32::from_bits(bits << 16), f32::from_bits(bits & 0xffff_0000)]
}

/// Split K over a logical subgroup, sharing each input word between two F32 sums.
/// # Safety
/// The packet passes this entry's admission. Both inputs cover their initialized
/// dense rows and the output is exclusively writable and disjoint from them.
/// Launch one logical subgroup per workgroup, with a positive one-dimensional grid.
#[clumsy_compute::kernel(admit = admit, shader_workgroup = [DEFAULT_LANES as u32, 1, 1])]
pub unsafe fn clumsy_gemv_shader_bf16(args: GemmArgs<BF16>) {
    let x = args.lhs.cast::<BF16x2>();
    let w = args.rhs.cast::<BF16x2>();
    let out = args.output.cast::<BF16x2>();
    let words = args.k as usize / 2;
    let mut pair = execution::workgroup_id_x() as usize;
    while pair < args.n as usize / 2 {
        let first = pair * 2 * words;
        let sums = SubgroupValue::<_>::from_fn(|lane| {
            let mut sums = [0.0f32; 2];
            let mut p = lane as usize;
            while p < words {
                // SAFETY: K is even and each weight row starts on a word boundary.
                let a = operands(unsafe { x.get(p) });
                for (col, sum) in sums.iter_mut().enumerate() {
                    let b = operands(unsafe { w.get(first + col * words + p) });
                    for i in 0..2 {
                        *sum = FusedMulAdd::mul_add(a[i], b[i], *sum);
                    }
                }
                p += DEFAULT_LANES;
            }
            sums
        });
        // All lanes reach both trees, including those with a shorter last strip.
        let reduce = |col: usize| unsafe {
            sums.map(|s| s[col]).fold_shuffle_down::<{ DEFAULT_LANES as u32 }>(
                SubgroupValue::full_mask(),
                DEFAULT_LANES as u32 / 2,
                |step| step / 2,
                |a, b| a + b,
            )
        };
        let result = reduce(0).zip(reduce(1), |a, b| [a, b].conv::<BF16x2>());
        // SAFETY: only lane zero writes this pair, even on a capped grid.
        unsafe { result.write_lane(out.offset_elements(pair), 0) };
        pair += execution::num_workgroups_x() as usize;
    }
}

#[test]
fn both_operands_match_scalar_widening() {
    for bits in 0..=u16::MAX {
        let pair = BF16x2::from_lanes([BF16::from_bits(bits), BF16::from_bits(!bits)]);
        for (actual, lane) in operands(pair).into_iter().zip(pair.lanes()) {
            if lane.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), lane.to_f32().to_bits());
            }
        }
    }
}
