use clumsy_compute::{
    memory::Global,
    row::{
        Value,
        each_row,
    },
};

#[test]
fn indexed_rows_cover_tails_and_combine_multiple_statistics() {
    for cols in [0usize, 1, 7, 31, 32, 33, 63, 64, 65, 257, 2048, 2049] {
        let rows = 5;
        let mut output = vec![u64::MAX; rows * cols + 2];
        let mut sums = vec![u64::MAX; rows * 2];
        let p = output.as_mut_ptr();
        let s = sums.as_mut_ptr();
        let mut preparations = 0;
        unsafe {
            each_row(rows, cols, || {
                preparations += 1;
                move |index, row| {
                    let partial = row.fold(Value::splat(index as u64), (0u64, 0u64), |(sum, squares), col, base| {
                        let v = base + col as u64;
                        (sum + v, squares + v * v)
                    });
                    let sum = row.combine(partial.map(|p| p.0), |a, b| a + b);
                    let squares = row.combine(partial.map(|p| p.1), |a, b| a + b);
                    sum.write_lane(Global::new_mut(s.add(index * 2)), 0);
                    squares.write_lane(Global::new_mut(s.add(index * 2 + 1)), 0);
                    row.for_each(sum, |col, total| {
                        assert_eq!(*p.add(1 + index * cols + col), u64::MAX);
                        *p.add(1 + index * cols + col) = total;
                    });
                }
            });
        }
        assert_eq!(preparations, 1);
        assert_eq!(output[0], u64::MAX);
        assert_eq!(output[rows * cols + 1], u64::MAX);
        for index in 0..rows {
            let values = (0..cols).map(|c| (index + c) as u64).collect::<Vec<_>>();
            let sum = values.iter().sum::<u64>();
            let squares = values.iter().map(|v| v * v).sum::<u64>();
            assert_eq!(&sums[index * 2..index * 2 + 2], &[sum, squares]);
            assert!(
                output[1 + index * cols..1 + (index + 1) * cols]
                    .iter()
                    .all(|&v| v == sum)
            );
        }
    }
    let mut prepared = false;
    unsafe {
        each_row(0, 2048, || {
            prepared = true;
            |_, _| panic!("empty rows must not execute")
        });
    }
    assert!(!prepared);
}

#[test]
fn first_lane_combination_preserves_the_tree_and_restricts_the_result() {
    for cols in [0usize, 1, 31, 32, 33, 64, 65, 257] {
        unsafe {
            each_row(1, cols, || {
                |_, row| {
                    let partial = row.fold(Value::splat(()), 0f64, |sum, col, ()| {
                        sum + match col % 4 {
                            0 => 1e16,
                            1 => 1.0,
                            2 => -1e16,
                            _ => -0.25,
                        }
                    });
                    let all = row.combine(partial, |a, b| a + b);
                    let first = row.combine_first(partial, |a, b| a + b);
                    let mut expected = 0f64;
                    all.write_lane(Global::new_mut(&raw mut expected), 0);
                    let mut visited = 0;
                    first.for_each(|lane, value| {
                        assert_eq!(lane, 0);
                        assert_eq!(value.to_bits(), expected.to_bits());
                        visited += 1;
                    });
                    assert_eq!(visited, 1);
                }
            });
        }
    }
}

#[test]
fn prefixes_preserve_masked_fold_order_lane_ownership_and_suffixes() {
    for cols in [0usize, 1, 31, 32, 33, 64, 65, 257] {
        for limit in [0usize, 1, 7, 31, 32, 33, 64, 65, 256, usize::MAX] {
            let mut visits = vec![0u8; cols + 1];
            let pointer = visits.as_mut_ptr();
            unsafe {
                each_row(1, cols, || {
                    |_, row| {
                        let prefix = row.prefix(limit).prefix(usize::MAX);
                        let term = |col| match col % 4 {
                            0 => 1e16,
                            1 => 1.0,
                            2 => -1e16,
                            _ => -0.25,
                        };
                        let masked = row.fold(
                            Value::splat(()),
                            0f64,
                            |sum, col, ()| {
                                if col < limit { sum + term(col) } else { sum }
                            },
                        );
                        let shortened = prefix.fold(Value::splat(()), 0f64, |sum, col, ()| sum + term(col));
                        masked
                            .zip(shortened, |a, b| (a, b))
                            .for_each(|_, (a, b)| assert_eq!(a.to_bits(), b.to_bits()));
                        row.combine(masked, |a, b| a + b)
                            .zip(prefix.combine(shortened, |a, b| a + b), |a, b| (a, b))
                            .for_each(|_, (a, b)| {
                                assert_eq!(a.to_bits(), b.to_bits());
                            });
                        prefix.for_each(Value::from_fn(|lane| lane), |col, lane| {
                            assert_eq!(col % clumsy_compute::subgroup::DEFAULT_LANES, lane as usize);
                            *pointer.add(col) += 1;
                        });
                    }
                });
            }
            for (col, &count) in visits.iter().enumerate() {
                assert_eq!(count, u8::from(col < cols && col < limit));
            }
        }
    }
}
