use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    Scalar,
    memory::{
        Global,
        MemoryValue,
    },
};
use clumsy_kernels_reduce::{
    arguments::{
        ColumnOutput,
        ColumnSumArgs,
    },
    backward::bf16::weight_sum::{
        self,
        Args,
    },
    column_sum,
};

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Packet([f32; 4]);

fn same(actual: &[f32], expected: &[f32]) {
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{i}: {a} != NaN");
        } else {
            assert_eq!(a.to_bits(), e.to_bits(), "{i}: {a} != {e}");
        }
    }
}

fn check<G: Scalar + MemoryValue + CastImpl<f32>>()
where
    f32: CastImpl<G>,
{
    for (rows, cols, vector, parts) in [
        (17usize, 128usize, 4, 1),
        (127, 130, 2, 1),
        (128, 131, 1, 1),
        (128, 129, 1, 2),
        (129, 128, 4, 3),
        (2048, 130, 2, 5),
    ] {
        for exceptional in [false, true] {
            let n = rows * cols;
            let x: Vec<_> = (0..n + 1)
                .map(|i| BF16::from_f32(((i * 13 % 43) as f32 - 21.) / 7.3))
                .collect();
            let mut g: Vec<G> = (0..n + 3)
                .map(|i| (((i * 7 % 31) as f32 - 15.) / 13.7).conv())
                .collect();
            if exceptional {
                for (i, value) in g.iter_mut().enumerate() {
                    if i % 71 == 0 {
                        *value = f32::NAN.conv();
                    } else if i % 73 == 0 {
                        *value = f32::INFINITY.conv();
                    } else if i % 11 == 0 {
                        *value = (-0f32).conv();
                    }
                }
            }
            let stats: Vec<_> = (0..2 * rows + 1).map(|i| 0.713 + (i % 13) as f32 / 113.7).collect();
            let mut terms = vec![Packet([0.; 4]); n.div_ceil(4)];
            for at in 0..n {
                let normalized = BF16::from_f32(x[at + 1].to_f32() * stats[2 * (at / cols) + 2]).to_f32();
                let term = std::hint::black_box(g[at + 3].conv::<f32>() * normalized);
                terms[at / 4].0[at % 4] = term.conv::<G>().conv::<f32>();
            }
            let schedule = ColumnOutput {
                columns: cols as u64,
                rows: rows as u64,
                parts,
                height: 16 / vector,
                output_vec: vector,
                final_pass: 0,
            };
            let mut actual = vec![37.; cols + 4];
            let mut expected = actual.clone();
            let mut scratch = vec![37.; schedule.scratch_len() + 4];
            let mut expected_scratch = scratch.clone();
            let args = Args {
                source: unsafe { Global::new(x.as_ptr().add(1)) },
                grad: unsafe { Global::new(g.as_ptr().add(3)) },
                stats: unsafe { Global::new(stats.as_ptr().add(1)) },
                partials: unsafe { Global::new(scratch.as_ptr().add(2)) },
                output: unsafe {
                    Global::new_mut(if parts > 1 {
                        scratch.as_mut_ptr().add(2)
                    } else {
                        actual.as_mut_ptr().add(2)
                    })
                },
                schedule,
            };
            let reference = ColumnSumArgs {
                source: Global::new(terms.as_ptr().cast::<f32>()),
                output: unsafe {
                    Global::new_mut(if parts > 1 {
                        expected_scratch.as_mut_ptr().add(2)
                    } else {
                        expected.as_mut_ptr().add(2)
                    })
                },
                columns: cols as u64,
                rows: rows as u64,
                column_stride: 1,
                row_stride: cols as u64,
                batches: 1,
                batch_stride: 0,
                parts,
                height: 16 / vector,
                output_vec: vector,
                reduce_x: 0,
                final_pass: 0,
                reserved: [0; _],
            };
            // SAFETY: independent offset operands cover their dense extents;
            // aligned materialized terms and guarded outputs satisfy both workers.
            unsafe {
                weight_sum::map(&args);
                column_sum::map(&reference);
            }
            same(&scratch, &expected_scratch);
            if parts > 1 {
                let args = Args {
                    output: unsafe { Global::new_mut(actual.as_mut_ptr().add(2)) },
                    schedule: ColumnOutput {
                        final_pass: 1,
                        ..schedule
                    },
                    ..args
                };
                let reference = ColumnSumArgs {
                    source: unsafe { Global::new(expected_scratch.as_ptr().add(2)) },
                    output: unsafe { Global::new_mut(expected.as_mut_ptr().add(2)) },
                    final_pass: 1,
                    ..reference
                };
                // SAFETY: first passes initialized the complete padded partial
                // layouts; final outputs remain disjoint and exclusive.
                unsafe {
                    weight_sum::map(&args);
                    column_sum::map(&reference);
                }
            }
            same(&actual, &expected);
            assert_eq!(&actual[..2], &[37.; 2]);
            assert_eq!(&actual[cols + 2..], &[37.; 2]);
            assert_eq!(&scratch[..2], &[37.; 2]);
            assert_eq!(&scratch[schedule.scratch_len() + 2..], &[37.; 2]);
        }
    }
}

#[test]
fn f32_seed_preserves_column_partitions() {
    check::<f32>();
}

#[test]
fn bf16_seed_preserves_term_rounding_and_partitions() {
    check::<BF16>();
}
