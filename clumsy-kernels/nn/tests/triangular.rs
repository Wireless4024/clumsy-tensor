use clumsy_compute::memory::Global;
use clumsy_kernels_nn::triangular::{
    SolveLowerUnitArgs,
    clumsy_solve_lower_unit_f32,
};

#[test]
fn shader_solve_counts_fine_bands_or_independent_columns() {
    let admit = clumsy_solve_lower_unit_f32::TYPED.admission().unwrap();
    let work = |rows, cols| {
        admit(&SolveLowerUnitArgs {
            a: Global::new(core::ptr::null()),
            b: Global::new(core::ptr::null()),
            output: Global::new_mut(core::ptr::null_mut()),
            batches: 2,
            rows,
            cols,
        })
    };
    assert_eq!(work(0, 9), Ok(0));
    assert_eq!(work(256, 9), Ok(2 * 2 * 256));
    assert_eq!(work(257, 9), Ok(2 * 9));
    assert!(work(1 << 15, 1).is_err());
    assert!(work(1, u64::MAX).is_err());
}

#[test]
fn unit_lower_solve_matches_f64_with_tile_tails_and_guards() {
    const GUARD: usize = 16;
    const SENTINEL: u32 = 0x7fc0_a5a5;
    for (batches, rows, cols) in [
        (0, 17, 65),
        (3, 0, 3),
        (3, 9, 0),
        (3, 1, 1),
        (3, 7, 3),
        (3, 8, 65),
        (3, 9, 65),
        (3, 16, 3),
        (3, 17, 65),
        (3, 33, 128),
        (3, 39, 65),
        (3, 40, 65),
        (3, 41, 65),
        (3, 64, 128),
        (3, 65, 3),
        (3, 255, 33),
        (3, 256, 65),
        (3, 257, 3),
    ] {
        let mut a = vec![f32::NAN; batches * rows * rows];
        let b = (0..batches * rows * cols)
            .map(|at| ((at * 11 + 7) % 127) as f32 / 64.0 - 1.0)
            .collect::<Vec<_>>();
        for batch in 0..batches {
            for row in 0..rows {
                for inner in 0..row {
                    a[(batch * rows + row) * rows + inner] =
                        ((row * 7 + inner * 13 + batch) % 17) as f32 / 512.0 - 4.0 / 512.0;
                }
            }
        }
        // Independent F64 forward substitution has no eight-row blocking.
        let mut expected = b.iter().copied().map(f64::from).collect::<Vec<_>>();
        for batch in 0..batches {
            for row in 0..rows {
                for col in 0..cols {
                    let at = (batch * rows + row) * cols + col;
                    for inner in 0..row {
                        expected[at] -= f64::from(a[(batch * rows + row) * rows + inner])
                            * expected[(batch * rows + inner) * cols + col];
                    }
                }
            }
        }
        let mut output = vec![f32::from_bits(SENTINEL); b.len() + 2 * GUARD];
        // SAFETY: independent dense allocations cover the packet's extents.
        // The output points to its guarded interior; diagonal and upper A are NaN sentinels.
        unsafe {
            clumsy_solve_lower_unit_f32(SolveLowerUnitArgs {
                a: Global::from(a.as_slice()),
                b: Global::from(b.as_slice()),
                output: Global::new_mut(output.as_mut_ptr().add(GUARD)),
                batches: batches as u64,
                rows: rows as u64,
                cols: cols as u64,
            });
        }
        assert!(output[..GUARD].iter().all(|value| value.to_bits() == SENTINEL));
        assert!(
            output[GUARD + b.len()..]
                .iter()
                .all(|value| value.to_bits() == SENTINEL)
        );
        for (at, (&actual, expected)) in output[GUARD..GUARD + b.len()].iter().zip(expected).enumerate() {
            assert!(
                (f64::from(actual) - expected).abs() <= 2e-6 + 2e-6 * expected.abs(),
                "batches={batches}, rows={rows}, cols={cols}, at={at}: actual={actual}, expected={expected}"
            );
        }
    }
}
