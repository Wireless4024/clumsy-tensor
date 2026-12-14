use clumsy_compute::{
    BF16,
    memory::Global,
    subgroup::DEFAULT_LANES,
};
use clumsy_kernels_nn::paged::flash::finalize::{
    FinalizeArgs,
    clumsy_attention_backward_finalize,
};

fn expected(source: &[f32], base: usize, group: usize, dim: usize, scale: Option<f32>) -> BF16 {
    let read = |head| {
        let value = source[base + head * dim];
        BF16::from_f32(scale.map_or(value, |scale| value * scale)).to_f32()
    };
    if group == 1 {
        return BF16::from_f32(read(0));
    }
    let mut lanes = [0f32; DEFAULT_LANES];
    for (lane, sum) in lanes.iter_mut().enumerate() {
        for head in (lane..group).step_by(DEFAULT_LANES) {
            *sum += read(head);
        }
    }
    let mut distance = 1;
    while distance < DEFAULT_LANES {
        let old = lanes;
        for (lane, sum) in lanes.iter_mut().enumerate() {
            *sum = old[lane] + old[lane ^ distance];
        }
        distance *= 2;
    }
    BF16::from_f32(lanes[0])
}

#[test]
fn finalization_preserves_rounding_tree_identity_and_memory_guards() {
    let terms = [
        0.0,
        -0.0,
        1.0039062,
        -1.0039062,
        33_554_432.0,
        1.0,
        -33_554_432.0,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for group in [1usize, 2, 3, 4, 8, 16, 32, 33, 64, 127] {
        for dim in [1usize, 3, 9] {
            for rows in [0usize, 1, 3] {
                for scale in [None, Some(0.125), Some(-0.0), Some(1.0039062)] {
                    let elements = rows * dim;
                    let source = (0..elements * group + 2)
                        .map(|i| terms[i % terms.len()])
                        .collect::<Vec<_>>();
                    let guard = BF16::from_f32(123.0);
                    let mut output = vec![guard; elements + 4];
                    unsafe {
                        clumsy_attention_backward_finalize::TYPED.dispatch(FinalizeArgs {
                            source: Global::new(source.as_ptr().add(1)),
                            output: Global::new_mut(output.as_mut_ptr().add(2)),
                            elements: elements as u64,
                            dim: dim as u32,
                            group: group as u32,
                            scale: scale.unwrap_or(1.0),
                            scaled: u32::from(scale.is_some()),
                        });
                    }
                    for i in 0..elements {
                        let expected = expected(&source, 1 + (i / dim) * group * dim + i % dim, group, dim, scale);
                        let actual = output[i + 2];
                        assert!(
                            (actual.to_f32().is_nan() && expected.to_f32().is_nan())
                                || actual.to_bits() == expected.to_bits(),
                            "group={group} dim={dim} rows={rows} scale={scale:?} i={i}: {actual:?} != {expected:?}"
                        );
                    }
                    assert!(
                        output[..2]
                            .iter()
                            .chain(&output[elements + 2..])
                            .all(|v| v.to_bits() == guard.to_bits())
                    );
                }
            }
        }
    }
}
