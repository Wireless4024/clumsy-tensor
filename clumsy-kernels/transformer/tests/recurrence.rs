use clumsy_compute::{
    BF16,
    memory::Global,
};
use clumsy_kernels_transformer::{
    delta_norm::{
        DeltaNormArgs,
        clumsy_delta_norm128_bf16_f32,
    },
    gated_delta::{
        GatedDelta128Args,
        clumsy_gated_delta_step128_f32,
    },
};

#[test]
fn normalized_heads_update_all_groups_of_columns() {
    let mut input = [BF16::from_f32(0.); 256];
    input[27] = BF16::from_f32(8.);
    input[255] = BF16::from_f32(-8.);
    let mut key = [0.; 256];
    let state = vec![2.; 2 * 128 * 128];
    let mut next = vec![0.; state.len()];
    let value = [3.; 256];
    let mut output = [0.; 256];
    // SAFETY: a complete two-head token, dense key-major matrices, two
    // disjoint outputs and initialized inputs for both calls.
    unsafe {
        clumsy_delta_norm128_bf16_f32(DeltaNormArgs {
            input: Global::new(input.as_ptr()),
            output: Global::new_mut(key.as_mut_ptr()),
            tokens: 1,
            heads: 2,
        });
        clumsy_gated_delta_step128_f32(GatedDelta128Args {
            state: Global::new(state.as_ptr()),
            key: Global::new(key.as_ptr()),
            query: Global::new(key.as_ptr()),
            value: Global::new(value.as_ptr()),
            decay: Global::new([0.5, 0.5].as_ptr()),
            beta: Global::new([0.5, 0.5].as_ptr()),
            next: Global::new_mut(next.as_mut_ptr()),
            output: Global::new_mut(output.as_mut_ptr()),
            heads: 2,
        });
    }
    assert_eq!(key[27], 1.);
    assert_eq!(key[255], -1.);
    assert_eq!(&output[..128], &[2.; 128]);
    assert_eq!(&output[128..], &[1.; 128]);
    for (row, values) in next.as_chunks::<128>().0.iter().enumerate() {
        let expected = match row {
            27 => 2.,
            255 => -1.,
            _ => 1.,
        };
        assert_eq!(values, &[expected; 128]);
    }
}
