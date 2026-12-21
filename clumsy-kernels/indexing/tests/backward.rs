use clumsy_compute::{
    BF16,
    U24,
    element::packet::Axes,
    memory::Global,
};
use clumsy_kernels_indexing::{
    arguments::IndexValue,
    backward::{
        IndexBackwardArgs,
        flat::{
            self,
            FlatArgs,
            FlatKernel,
        },
    },
};
mod fixtures;

fn check<I: FlatKernel<T, O>, T: IndexValue, O: IndexValue>(case: fixtures::Case<I, T, O>) {
    fn bytes<T>(values: &[T]) -> &[u8] {
        unsafe { core::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
    }
    let before_indices = bytes(&case.indices).to_vec();
    let before_gradient = bytes(&case.gradient).to_vec();
    let mut output = vec![case.guard; case.expected.len() + 2];
    let mut expected = vec![case.guard];
    expected.extend_from_slice(&case.expected);
    expected.push(case.guard);
    let args = IndexBackwardArgs {
        indices: Global::new(unsafe { case.indices.as_ptr().add(case.index_offset) }),
        gradient: Global::new(unsafe { case.gradient.as_ptr().add(case.gradient_offset) }),
        output: Global::new_mut(unsafe { output.as_mut_ptr().add(1) }),
        axes: Axes::external(Global::new(case.axes.as_ptr()), 2),
        len: case.target.iter().product::<usize>() as u64,
        axis: case.axis as u64,
        index_count: case.count as u64,
        mode: case.mode,
        vector_indices: u32::from(case.vector),
    };
    unsafe {
        I::BACKWARD.dispatch(args);
    }
    assert_eq!(bytes(&output), bytes(&expected), "{}", case.name);
    assert_eq!(bytes(&case.indices), before_indices);
    assert_eq!(bytes(&case.gradient), before_gradient);
    if case.mode == 0 && case.vector {
        for _ in 0..2 {
            output.fill(case.guard);
            unsafe {
                I::FLAT.dispatch(FlatArgs {
                    selection: args,
                    destinations: case.target[case.axis] as u64,
                });
            }
            assert_eq!(bytes(&output), bytes(&expected), "flat {}", case.name);
        }
        assert_eq!(bytes(&case.indices), before_indices);
        assert_eq!(bytes(&case.gradient), before_gradient);
    }
}

#[test]
fn grouped_selection_preserves_accumulation_and_index_widths() {
    macro_rules! values {
        ($zero:expr, $sentinel:expr) => {{
            check(fixtures::ordered_vector($zero, $sentinel, |v| v as f32, |v| v as f32));
            check(fixtures::ordered_vector($zero, $sentinel, |v| v, |v| v));
            check(fixtures::ordered_vector(
                $zero,
                $sentinel,
                |v| BF16::from_f32(v as f32),
                |v| BF16::from_f32(v as f32),
            ));
            check(fixtures::ordered_vector(
                $zero,
                $sentinel,
                |v| BF16::from_f32(v as f32),
                |v| v as f32,
            ));
            check(fixtures::ordered_vector(
                $zero,
                $sentinel,
                |v| v as f32,
                |v| BF16::from_f32(v as f32),
            ));
        }};
    }
    values!(0u8, u8::MAX);
    values!(0u16, u16::MAX);
    values!(0u32, u32::MAX);
    values!(0i64, i64::MAX);
    values!(U24::new(0), U24::new(U24::MAX));
}

#[test]
fn grouped_gather_preserves_cropped_domains_strides_and_empty_inputs() {
    check(fixtures::cropped_gather(false));
    check(fixtures::cropped_gather(true));
    check(fixtures::empty_selection());
    check(fixtures::oversized_selection());
}

#[test]
fn adjoint_write_modes_preserve_values_and_guards() {
    for mode in 0..4 {
        check(fixtures::modes(mode));
    }
}

#[test]
fn overwrite_keeps_independent_rows_and_last_writers_across_the_tile_boundary() {
    for case in fixtures::overwrite_columns() {
        check(case);
    }
}

#[test]
fn flat_admission_preserves_original_capacity_and_feature_controls() {
    for bytes in [49152, 65536] {
        let capacity = bytes / 4 - 256;
        assert!(!flat::admitted(4096 * 32, 4096, capacity, bytes));
        assert!(flat::admitted(4096 * 32, 4096, capacity + 1, bytes));
        assert!(!flat::admitted(4096 * 31, 4096, capacity + 1, bytes));
    }
    for (len, destinations, count, bytes) in [
        (0, 0, 1, 65536),
        (32, 1, 1, 0),
        (32, 1, 1, 1024),
        (32, 1, i32::MAX as usize + 1, 65536),
        (i32::MAX as usize + 1, 1, 20000, 65536),
        (33, 2, 20000, 65536),
    ] {
        assert!(!flat::admitted(len, destinations, count, bytes));
    }
}

#[test]
fn flat_large_selection_preserves_order_across_chunks() {
    let (destinations, columns, count) = (257usize, 33usize, 16129usize);
    for hot in [false, true] {
        let indices: Vec<i64> = (0..count)
            .map(|j| {
                if j % 251 == 17 {
                    i64::MAX
                } else if hot {
                    37
                } else {
                    ((j * 17 + 3) % destinations) as i64
                }
            })
            .collect();
        let gradient: Vec<f32> = (0..count * columns)
            .map(|i| {
                if indices[i / columns] == i64::MAX {
                    f32::NAN
                } else {
                    [16777216., 1., -16777216., 3.][(i / columns) % 4]
                }
            })
            .collect();
        let mut expected = vec![0f32; destinations * columns];
        for (j, &id) in indices.iter().enumerate() {
            if id == i64::MAX {
                continue;
            }
            for c in 0..columns {
                expected[id as usize * columns + c] += gradient[j * columns + c];
            }
        }
        let mut output = vec![-99f32; destinations * columns + 2];
        let axes = [
            destinations as u64,
            columns as u64,
            count as u64,
            columns as u64,
            columns as u64,
            1,
            1,
            0,
        ];
        let args = FlatArgs {
            selection: IndexBackwardArgs {
                indices: Global::new(indices.as_ptr()),
                gradient: Global::new(gradient.as_ptr()),
                output: Global::new_mut(unsafe { output.as_mut_ptr().add(1) }),
                axes: Axes::external(Global::new(axes.as_ptr()), 2),
                len: (destinations * columns) as u64,
                axis: 0,
                index_count: count as u64,
                mode: 0,
                vector_indices: 1,
            },
            destinations: destinations as u64,
        };
        unsafe {
            <i64 as FlatKernel<f32>>::FLAT.dispatch(args);
        }
        assert_eq!((output[0], output[output.len() - 1]), (-99., -99.));
        assert_eq!(&output[1..output.len() - 1], &expected);
    }
}
