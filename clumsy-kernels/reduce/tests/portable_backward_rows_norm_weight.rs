use clumsy_compute::memory::Global;
use clumsy_kernels_reduce::backward::{
    NormGradArgs,
    norm_weight,
    weight,
};

macro_rules! check_type {
    ($name:ident, $ty:ty) => {
        #[test]
        fn $name() {
            for rows in [0usize, 1, 4, 31, 32, 33, 63, 64, 65, 257] {
                for cols in [0usize, 1, 2, 3, 4, 5, 127, 129] {
                    for exceptional in [false, true] {
                        let source: Vec<$ty> = (0..rows * cols + 3)
                            .map(|i| ((i * 13 % 43) as $ty - 21.) / 7.3)
                            .collect();
                        let mut grad: Vec<$ty> = (0..rows * cols + 5)
                            .map(|i| ((i * 7 % 31) as $ty - 15.) / 13.7)
                            .collect();
                        if exceptional && !grad.is_empty() {
                            for (i, value) in grad.iter_mut().enumerate() {
                                if i.is_multiple_of(19) {
                                    *value = <$ty>::NAN;
                                } else if i.is_multiple_of(23) {
                                    *value = <$ty>::INFINITY;
                                } else if i.is_multiple_of(7) {
                                    *value = -0.;
                                }
                            }
                        }
                        let stats: Vec<$ty> = (0..2 * rows + 1)
                            .map(|i| if i % 2 == 0 { 0.375 } else { 0.913 })
                            .collect();
                        let mut expected = vec![37.; cols + 4];
                        let mut actual = expected.clone();
                        let args = |output: *mut $ty| NormGradArgs {
                            source: unsafe { Global::new(source.as_ptr().add(3)) },
                            weight: Global::new(core::ptr::null()),
                            grad: unsafe { Global::new(grad.as_ptr().add(5)) },
                            stats: unsafe { Global::new(stats.as_ptr().add(1)) },
                            output: unsafe { Global::new_mut(output.add(2)) },
                            rows: rows as u64,
                            cols: cols as u64,
                        };
                        // SAFETY: independently offset immutable sources span the
                        // packet. Both guarded outputs are disjoint and initialized.
                        unsafe {
                            weight(&args(expected.as_mut_ptr()));
                            norm_weight::tiled(&args(actual.as_mut_ptr()));
                        }
                        for (i, (a, e)) in actual.into_iter().zip(expected).enumerate() {
                            if e.is_nan() {
                                assert!(a.is_nan(), "{rows}x{cols}, {i}: {a} != NaN");
                            } else {
                                assert_eq!(a.to_bits(), e.to_bits(), "{rows}x{cols}, {i}: {a} != {e}");
                            }
                        }
                    }
                }
            }
        }
    };
}

check_type!(f32_stripes_transpose_and_guards, f32);
check_type!(f64_stripes_transpose_and_guards, f64);
