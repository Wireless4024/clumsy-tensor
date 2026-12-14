use clumsy_compute::{
    BF16,
    memory::Global,
};
use clumsy_kernels_nn::paged::flash::prepare::{
    PrepareArgs,
    clumsy_attention_backward_prepare,
};

#[test]
fn bf16_prepare_clears_the_independent_padded_accumulator_extent() {
    for (rows, dim, scratch) in [(0usize, 33usize, 5usize), (1, 33, 4096), (65, 33, 8193)] {
        let output = vec![BF16::from_f32(2.0); rows * dim];
        let grad = vec![BF16::from_f32(0.5); rows * dim];
        let mut delta = vec![123.0f32; rows + 4];
        let mut dq = vec![456.0f32; scratch + 4];
        dq[2..2 + scratch].fill(f32::NAN);
        unsafe {
            clumsy_attention_backward_prepare::TYPED.dispatch(PrepareArgs {
                output: Global::new(output.as_ptr()),
                grad: Global::new(grad.as_ptr().cast::<u8>()),
                delta: Global::new_mut(delta.as_mut_ptr().add(2)),
                dq: Global::new_mut(dq.as_mut_ptr().add(2)),
                rows: rows as u64,
                dim: dim as u32,
                grad_is_f32: 0,
                dq_elements: scratch as u64,
            });
        }
        assert_eq!(&delta[2..2 + rows], vec![dim as f32; rows]);
        assert!(dq[2..2 + scratch].iter().all(|value| value.to_bits() == 0));
        assert_eq!(&delta[..2], &[123.0; 2]);
        assert_eq!(&delta[2 + rows..], &[123.0; 2]);
        assert_eq!(&dq[..2], &[456.0; 2]);
        assert_eq!(&dq[2 + scratch..], &[456.0; 2]);
    }
}

#[test]
fn bf16_prepare_covers_unpadded_rows_channels_and_misaligned_origins() {
    assert_eq!(core::mem::size_of::<PrepareArgs>(), 56);
    for dim in [1usize, 4, 31, 32, 33, 63, 64, 65, 80, 127, 128] {
        for rows in [0usize, 1, 63, 65, 129] {
            for origin in [0usize, 1, 3] {
                let count = rows * dim;
                let guard = BF16::from_f32(111.0);
                let mut output = vec![guard; origin + count + 8];
                let mut grad = vec![guard; origin + count + 8];
                for i in 0..count {
                    output[origin + i] = BF16::from_f32((i as i32 % 13 - 6) as f32 * 0.125);
                    grad[origin + i] = BF16::from_f32((i as i32 % 7 - 3) as f32 * 0.0625);
                }
                // Every product and bounded sum is exact in F32. An F64 scalar
                // oracle checks coverage independently of the fragment/tree map.
                let expected = (0..rows)
                    .map(|row| {
                        (0..dim)
                            .map(|col| {
                                let i = origin + row * dim + col;
                                f64::from(output[i].to_f32()) * f64::from(grad[i].to_f32())
                            })
                            .sum::<f64>() as f32
                    })
                    .collect::<Vec<_>>();
                let mut delta = vec![123.0f32; rows + 4];
                let mut dq = vec![456.0f32; count + 4];
                for _ in 0..2 {
                    delta[2..2 + rows].fill(f32::NAN);
                    dq[2..2 + count].fill(f32::NAN);
                    unsafe {
                        clumsy_attention_backward_prepare::TYPED.dispatch(PrepareArgs {
                            output: Global::new(output.as_ptr().add(origin)),
                            grad: Global::new(grad.as_ptr().add(origin).cast::<u8>()),
                            delta: Global::new_mut(delta.as_mut_ptr().add(2)),
                            dq: Global::new_mut(dq.as_mut_ptr().add(2)),
                            rows: rows as u64,
                            dim: dim as u32,
                            grad_is_f32: 0,
                            dq_elements: count as u64,
                        });
                    }
                    assert_eq!(&delta[2..2 + rows], expected, "D={dim} rows={rows} origin={origin}");
                    assert!(dq[2..2 + count].iter().all(|value| value.to_bits() == 0));
                    assert_eq!(&delta[..2], &[123.0; 2]);
                    assert_eq!(&delta[2 + rows..], &[123.0; 2]);
                    assert_eq!(&dq[..2], &[456.0; 2]);
                    assert_eq!(&dq[2 + count..], &[456.0; 2]);
                }
            }
        }
    }
}
