use clumsy_compute::memory::Global;
use clumsy_kernels_reduce::backward::bf16::softmax_output::{
    Args,
    map,
};

#[test]
fn separate_round_offsets_tails_and_guards() {
    for (rows, cols) in [(0usize, 0usize), (0, 127), (1, 1), (3, 7), (33, 129)] {
        let len = rows * cols;
        let values: Vec<f32> = (0..len + 1).map(|i| (128. + (i % 127) as f32) / 256.).collect();
        let mut terms: Vec<f32> = (0..len + 2).map(|i| ((i * 7 % 31) as f32 - 15.) / 13.7).collect();
        let mut dot: Vec<f32> = (0..rows + 3).map(|i| ((i * 13 % 17) as f32 - 8.) / 7.3).collect();
        if len > 0 {
            terms[2] = values[1] + f32::from_bits(0x3380_0000);
            dot[3] = f32::from_bits(0x3f80_0001);
        }
        if len > 2 {
            terms[3] = f32::NAN;
            terms[4] = f32::INFINITY;
        }
        let mut output = vec![37.; len + 4];
        // SAFETY: independently offset inputs and guarded output cover the
        // complete extents; empty work performs no loads or division by zero.
        unsafe {
            map(&Args {
                values: Global::new(values.as_ptr().add(1)),
                terms: Global::new(terms.as_ptr().add(2)),
                dot: Global::new(dot.as_ptr().add(3)),
                output: Global::new_mut(output.as_mut_ptr().add(2)),
                rows: rows as u64,
                cols: cols as u64,
            });
        }
        assert_eq!(&output[..2], &[37.; 2]);
        assert_eq!(&output[len + 2..], &[37.; 2]);
        for at in 0..len {
            let product = std::hint::black_box(values[at + 1] * dot[at / cols + 3]);
            let expected = terms[at + 2] - product;
            let actual = output[at + 2];
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
        if len > 0 {
            // p=129/256, dot=1+2^-23. FMA would produce -2^-31 here.
            assert_eq!(output[2].to_bits(), 0);
        }
    }
}
