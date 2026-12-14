//! Exact native row sorting against the shared CPU body and independently
//! ordered bit-pattern tables. No floating arithmetic is part of the oracle.
use super::*;
use clumsy_kernels_data::row_sort::{
    RowSortArgs,
    RowSortKernel,
    Sort,
    SortOrder,
    SortStability,
};

fn check<T: RowSortKernel>(runner: &mut Runner, ordered: &[T]) -> Result<()> {
    let width = size_of::<T>();
    let prefix = 16 + width;
    let index_prefix = 20;
    for (rows, cols) in [
        (0usize, 7usize),
        (3, 0),
        (2, 1),
        (2, 2),
        (3, 5),
        (2, 17),
        (3, 257),
        (1, 1025),
    ] {
        let count = rows * cols;
        // The table position is an independent rank. Repeats exercise ties;
        // different rows prevent an accidental whole-tensor or transposed sort.
        let ranks: Vec<_> = (0..count)
            .map(|i| (i * 13 + i / cols.max(1) * 3 + 5) % ordered.len())
            .collect();
        let values: Vec<T> = ranks.iter().map(|&i| ordered[i]).collect();
        let mut source = padded(prefix + count * width + 17, 0x53);
        source[prefix..prefix + count * width].copy_from_slice(&bytes(&values));
        for order in [SortOrder::Asc, SortOrder::Desc] {
            for stability in [SortStability::Stable, SortStability::Unstable] {
                let options = Sort { order, stability };
                let initial = padded(index_prefix + count * 4 + 17, 0xa7);
                let mut expected = initial.clone();
                unsafe {
                    T::ARGSORT.dispatch(RowSortArgs::new(
                        source.as_ptr().add(prefix).cast::<T>(),
                        expected.as_mut_ptr().add(index_prefix).cast::<u32>(),
                        rows,
                        cols,
                        options,
                    ));
                }
                runner.bytes(
                    &expected[..index_prefix],
                    &initial[..index_prefix],
                    "CPU argsort prefix",
                );
                runner.bytes(
                    &expected[index_prefix + count * 4..],
                    &initial[index_prefix + count * 4..],
                    "CPU argsort suffix",
                );
                let mut oracle_keys = Vec::new();
                let mut gathered = Vec::new();
                for row in 0..if cols == 0 { 0 } else { rows } {
                    let at = index_prefix + row * cols * 4;
                    let actual: Vec<usize> = expected[at..at + cols * 4]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| u32::from_ne_bytes(*b) as usize)
                        .collect();
                    let mut permutation = actual.clone();
                    permutation.sort();
                    assert_eq!(permutation, (0..cols).collect::<Vec<_>>());
                    let mut oracle: Vec<usize> = (0..cols).collect();
                    oracle.sort_by(|&a, &b| {
                        let cmp = ranks[row * cols + a].cmp(&ranks[row * cols + b]);
                        if order == SortOrder::Desc { cmp.reverse() } else { cmp }
                    });
                    if stability == SortStability::Stable {
                        assert_eq!(actual, oracle, "stable original-column order");
                    }
                    for (&a, &b) in actual.iter().zip(&oracle) {
                        assert_eq!(ranks[row * cols + a], ranks[row * cols + b]);
                    }
                    oracle_keys.extend(oracle.iter().map(|&i| values[row * cols + i]));
                    gathered.extend(actual.iter().map(|&i| values[row * cols + i]));
                }
                assert_eq!(bytes(&gathered), bytes(&oracle_keys));
                let work = if cols == 0 { 0 } else { rows as u64 };
                let steps = [Step { work }, Step { work }];
                let result = runner.dispatch(
                    &clumsy_kernels::DATA,
                    T::ARGSORT,
                    &[(0, source.clone()), (2, initial.clone())],
                    &[],
                    &steps,
                    |_, p, _| {
                        RowSortArgs::new(
                            (p[0] + prefix) as *const T,
                            (p[1] + index_prefix) as *mut u32,
                            rows,
                            cols,
                            options,
                        )
                    },
                )?;
                runner.bytes(&result[0], &source, "row argsort source unchanged");
                runner.bytes(&result[1], &expected, "row argsort exact CPU/GPU output");
                let initial = padded(prefix + count * width + 17, 0xa7);
                let mut expected = initial.clone();
                unsafe {
                    T::KEYS.dispatch(RowSortArgs::new(
                        source.as_ptr().add(prefix).cast::<T>(),
                        expected.as_mut_ptr().add(prefix).cast::<T>(),
                        rows,
                        cols,
                        options,
                    ));
                }
                runner.bytes(&expected[..prefix], &initial[..prefix], "CPU keys prefix");
                runner.bytes(
                    &expected[prefix + count * width..],
                    &initial[prefix + count * width..],
                    "CPU keys suffix",
                );
                runner.bytes(
                    &expected[prefix..prefix + count * width],
                    &bytes(&oracle_keys),
                    "independent sorted-key oracle",
                );
                let result = runner.dispatch(
                    &clumsy_kernels::DATA,
                    T::KEYS,
                    &[(0, source.clone()), (2, initial.clone())],
                    &[],
                    &steps,
                    |_, p, _| {
                        RowSortArgs::new(
                            (p[0] + prefix) as *const T,
                            (p[1] + prefix) as *mut T,
                            rows,
                            cols,
                            options,
                        )
                    },
                )?;
                runner.bytes(&result[0], &source, "row key source unchanged");
                runner.bytes(&result[1], &expected, "row keys exact CPU/GPU output");
            }
        }
    }
    Ok(())
}
pub fn run(runner: &mut Runner) -> Result<()> {
    let before = runner.dispatches;
    check(runner, &[0u8, 1, 3, 127, 128, 254, 255])?;
    check(runner, &[0u16, 1, 3, 32767, 32768, 65534, 65535])?;
    check(runner, &[0u32, 1, 3, (1 << 31) - 1, 1 << 31, u32::MAX - 1, u32::MAX])?;
    check(
        runner,
        &[
            i64::MIN,
            i64::MIN + 1,
            -9_007_199_254_740_993,
            -1,
            0,
            1,
            9_007_199_254_740_992,
            9_007_199_254_740_993,
            i64::MAX - 1,
            i64::MAX,
        ],
    )?;
    check(
        runner,
        &[
            0xfe11u16, 0xfc01, 0xfc00, 0xc280, 0x8001, 0x8000, 0, 1, 0x4280, 0x7c00, 0x7c01, 0x7e11,
        ]
        .map(F16::from_bits),
    )?;
    check(
        runner,
        &[
            0xffd1u16, 0xff81, 0xff80, 0xc050, 0x8001, 0x8000, 0, 1, 0x4050, 0x7f80, 0x7f81, 0x7fd1,
        ]
        .map(BF16::from_bits),
    )?;
    check(
        runner,
        &[
            0xffc12345u32,
            0xff800001,
            0xff800000,
            0xc0500000,
            0x80000001,
            0x80000000,
            0,
            1,
            0x40500000,
            0x7f800000,
            0x7f800001,
            0x7fc12345,
        ]
        .map(f32::from_bits),
    )?;
    check(
        runner,
        &[
            0xfff8000000001234u64,
            0xfff0000000000001,
            0xfff0000000000000,
            0xc00a000000000000,
            0x8000000000000001,
            0x8000000000000000,
            0,
            1,
            0x400a000000000000,
            0x7ff0000000000000,
            0x7ff0000000000001,
            0x7ff8000000001234,
        ]
        .map(f64::from_bits),
    )?;
    eprintln!("row sorting: {} nonempty dispatches", runner.dispatches - before);
    Ok(())
}
