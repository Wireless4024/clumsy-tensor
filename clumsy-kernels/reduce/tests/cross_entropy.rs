#[test]
fn label_status_preserves_first_position_masks_guards_and_empty_reset() {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_reduce::cross_entropy::{
        ClassArgs,
        ClassKernel,
    };
    for (labels, expected) in [
        (&[0i64, i64::MAX, -1, 9][..], 3),
        (&[0, i64::MAX, 3, -1], 3),
        (&[0, i64::MAX, 2], 0),
        (&[], 0),
    ] {
        let mut output = [77u64, 99, 77];
        // The validator writes only the middle word, including an empty scan.
        let args = ClassArgs {
            labels: Global::from(labels),
            output: Global::new_mut(&mut output[1]),
            rows: labels.len() as u64,
            cols: 3,
        };
        assert_eq!(i64::VALIDATE.admission().unwrap()(&args), Ok(1));
        unsafe { i64::VALIDATE.dispatch(args) };
        assert_eq!(output, [77, expected, 77]);
    }
}

#[test]
fn workgroup_forward_executes_on_cpu() {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_reduce::cross_entropy::{
        CrossEntropyArgs,
        CrossEntropyKernel,
    };
    macro_rules! check {
        ($ty:ty,$atol:expr,$rtol:expr) => {{
            for cols in [4095usize, 4096, 4097, 8192, 32769] {
                for offset in 0..2 {
                    let labels = [0i64, -1, cols as i64 - 1, cols as i64, 1];
                    let rows = labels.len();
                    let input = (0..rows * cols + 4)
                        .map(|i| ((i % 101) as f64 / 17. - 3.) as $ty)
                        .collect::<Vec<_>>();
                    assert_eq!(input.as_ptr() as usize % 16, 0);
                    let mut output = vec![37 as $ty; rows + 2];
                    unsafe {
                        <$ty as CrossEntropyKernel<i64>>::FORWARD.dispatch(CrossEntropyArgs {
                            logits: Global::new(input.as_ptr().add(offset)),
                            labels: Global::new(labels.as_ptr()),
                            grad: Global::new(core::ptr::null()),
                            output: Global::new_mut(output.as_mut_ptr().add(1)),
                            rows: rows as u64,
                            cols: cols as u64,
                        });
                    }
                    for (row, &label) in labels.iter().enumerate() {
                        if label < 0 || label as usize >= cols {
                            assert!(output[row + 1].is_nan());
                            continue;
                        }
                        let values = &input[offset + row * cols..offset + (row + 1) * cols];
                        let maximum = values
                            .iter()
                            .copied()
                            .map(|x| x as f64)
                            .fold(f64::NEG_INFINITY, f64::max);
                        let sum = values.iter().map(|&x| (x as f64 - maximum).exp()).sum::<f64>();
                        let expected = (maximum - values[label as usize] as f64) + sum.ln();
                        let actual = output[row + 1] as f64;
                        assert!(
                            (actual - expected).abs() <= $atol + $rtol * expected.abs(),
                            "{} {cols} offset={offset} row={row}: {actual} != {expected}",
                            stringify!($ty)
                        );
                    }
                    assert_eq!((output[0], output[rows + 1]), (37 as $ty, 37 as $ty));
                }
            }
            let labels = [-1i64, 4096];
            let mut output = [37 as $ty; 2];
            for rows in [0, 2] {
                unsafe {
                    <$ty as CrossEntropyKernel<i64>>::FORWARD.dispatch(CrossEntropyArgs {
                        logits: Global::new(core::ptr::null()),
                        labels: Global::new(labels.as_ptr()),
                        grad: Global::new(core::ptr::null()),
                        output: Global::new_mut(output.as_mut_ptr()),
                        rows,
                        cols: 4096,
                    });
                }
            }
            assert!(output.iter().all(|x| x.is_nan()));
        }};
    }
    check!(f32, 1e-6, 1e-5);
    check!(f64, 1e-11, 1e-12);
}

#[test]
fn backward_rows_preserve_seeds_labels_guards_and_scalar_expression() {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_reduce::cross_entropy::{
        CrossEntropyArgs,
        CrossEntropyKernel,
    };
    macro_rules! check {
        ($ty:ty, $atol:expr, $rtol:expr) => {{
            for cols in [17usize, 4096, 16383, 16384, 16385, 131073] {
                for origin in [0, 1] {
                    let labels = [0i64, cols as i64 - 1, i64::MAX, -1, cols as i64];
                    let seeds = [0.75 as $ty, -1.125 as $ty, <$ty>::NAN, <$ty>::NAN, <$ty>::NAN];
                    let rows = labels.len();
                    let input = (0..rows * cols + origin)
                        .map(|i| ((i % 101) as $ty - 50.) / 16.)
                        .collect::<Vec<_>>();
                    let mut output = vec![37 as $ty; rows * cols + 2];
                    unsafe {
                        <$ty as CrossEntropyKernel<i64>>::BACKWARD.dispatch(CrossEntropyArgs {
                            logits: Global::new(input.as_ptr().add(origin)),
                            labels: Global::new(labels.as_ptr()),
                            grad: Global::new(seeds.as_ptr()),
                            output: Global::new_mut(output.as_mut_ptr().add(1)),
                            rows: rows as u64,
                            cols: cols as u64,
                        });
                    }
                    assert_eq!((output[0], output[rows * cols + 1]), (37 as $ty, 37 as $ty));
                    for (row, &label) in labels.iter().enumerate() {
                        let actual = &output[1 + row * cols..1 + (row + 1) * cols];
                        if label == i64::MAX {
                            assert!(actual.iter().all(|&x| x.to_bits() == (0 as $ty).to_bits()));
                        } else if label < 0 || label as usize >= cols {
                            assert!(actual.iter().all(|x| x.is_nan()));
                        } else {
                            let values = &input[origin + row * cols..origin + (row + 1) * cols];
                            let maximum = values.iter().map(|&x| x as f64).fold(f64::NEG_INFINITY, f64::max);
                            let sum = values.iter().map(|&x| (x as f64 - maximum).exp()).sum::<f64>();
                            for (col, (&x, &actual)) in values.iter().zip(actual.iter()).enumerate() {
                                let expected = ((x as f64 - maximum).exp() / sum - f64::from(col == label as usize))
                                    * seeds[row] as f64;
                                assert!(
                                    (actual as f64 - expected).abs() <= $atol + $rtol * expected.abs(),
                                    "{} cols={cols} origin={origin} row={row} col={col}: {actual} != {expected}",
                                    stringify!($ty)
                                );
                            }
                        }
                    }
                }
            }
            // Invalid and masked rows must not dereference logits or seeds.
            for cols in [0usize, 17, 16384, 16385] {
                let labels = [i64::MAX, -1, cols as i64];
                let mut output = vec![37 as $ty; 3 * cols + 2];
                unsafe {
                    <$ty as CrossEntropyKernel<i64>>::BACKWARD.dispatch(CrossEntropyArgs {
                        logits: Global::new(core::ptr::null()),
                        labels: Global::new(labels.as_ptr()),
                        grad: Global::new(core::ptr::null()),
                        output: Global::new_mut(output.as_mut_ptr().add(1)),
                        rows: 3,
                        cols: cols as u64,
                    });
                }
                assert_eq!((output[0], output[3 * cols + 1]), (37 as $ty, 37 as $ty));
                assert!(output[1..1 + cols].iter().all(|&x| x.to_bits() == (0 as $ty).to_bits()));
                assert!(output[1 + cols..1 + 3 * cols].iter().all(|x| x.is_nan()));
            }
        }};
    }
    check!(f32, 1e-6, 1e-5);
    check!(f64, 1e-11, 1e-12);
}

#[test]
fn wide_backward_masks_every_index_type_without_reading_inputs() {
    use clumsy_compute::{
        U24,
        memory::Global,
    };
    use clumsy_kernels_reduce::cross_entropy::{
        CrossEntropyArgs,
        CrossEntropyKernel,
    };
    macro_rules! check {
        ($ty:ty, $mask:expr) => {{
            let labels: [$ty; 1] = [$mask];
            let mut output = vec![37f32; 16384 + 2];
            unsafe {
                <f32 as CrossEntropyKernel<$ty>>::BACKWARD.dispatch(CrossEntropyArgs {
                    logits: Global::new(core::ptr::null()),
                    labels: Global::new(labels.as_ptr()),
                    grad: Global::new(core::ptr::null()),
                    output: Global::new_mut(output.as_mut_ptr().add(1)),
                    rows: 1,
                    cols: 16384,
                });
            }
            assert_eq!((output[0], output[16385]), (37., 37.));
            assert!(output[1..16385].iter().all(|x| x.to_bits() == 0));
        }};
    }
    check!(u8, u8::MAX);
    check!(u16, u16::MAX);
    check!(U24, U24::new(U24::MAX));
    check!(u32, u32::MAX);
    check!(i64, i64::MAX);
}

#[test]
fn backward_plan_preserves_f64_and_short_rows_across_subgroup_sizes() {
    use clumsy_compute::{
        launch::{
            Backend,
            Gpu,
            KernelResources,
            LaunchContext,
            LaunchDecision,
        },
        memory::Global,
    };
    use clumsy_kernels_reduce::cross_entropy::{
        CrossEntropyArgs,
        CrossEntropyKernel,
    };
    let function = KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 32,
        static_shared_bytes: 256,
        local_bytes: 0,
        max_dynamic_shared_bytes: 0,
    };
    for (backend, subgroup_size) in [(Backend::Cuda, 32), (Backend::Hip, 32), (Backend::Hip, 64)] {
        let gpu = Gpu {
            backend,
            compute_capability: (8, 9),
            compute_unit_count: 4,
            multiprocessor_count: 4,
            subgroup_size,
            max_work_items_per_workgroup: 1024,
            max_workgroup_size: [1024, 1024, 64],
            max_grid_dim: [2, 65535, 65535],
            max_work_items_per_multiprocessor: 2048,
            max_workgroups_per_multiprocessor: 16,
            registers_per_workgroup: 65536,
            registers_per_multiprocessor: 65536,
            shared_bytes_per_multiprocessor: 65536,
            shared_bytes_per_workgroup: 65536,
            shared_bytes_per_workgroup_optin: 65536,
            l2_bytes: 0,
        };
        let context = LaunchContext {
            gpu: &gpu,
            function: &function,
        };
        macro_rules! check {
            ($ty:ty, $wide:expr) => {
                for rows in [0, 7] {
                    for cols in [4096, 16383, 16384, 16385, 131072] {
                        let args = CrossEntropyArgs::<$ty, i64> {
                            logits: Global::new(core::ptr::null()),
                            labels: Global::new(core::ptr::null()),
                            grad: Global::new(core::ptr::null()),
                            output: Global::new_mut(core::ptr::null_mut()),
                            rows,
                            cols,
                        };
                        let decision = <$ty as CrossEntropyKernel<i64>>::BACKWARD
                            .plan(&args, &(), &context)
                            .unwrap();
                        if rows == 0 {
                            assert!(matches!(decision, LaunchDecision::Skip));
                        } else {
                            let LaunchDecision::Run(plan) = decision else {
                                panic!("nonempty work skipped")
                            };
                            assert_eq!(
                                plan.config.workgroup_size,
                                [if $wide && cols >= 16384 { 1024 } else { 128 }, 1, 1]
                            );
                            assert_eq!(plan.config.workgroup_count, [2, 1, 1]);
                            assert_eq!(plan.work_items, rows);
                        }
                    }
                }
            };
        }
        check!(f32, true);
        check!(f64, false);
    }
}
