use clumsy_compute::{
    launch::{
        Backend,
        Gpu,
    },
    memory::Global,
    ops::NumericalPolicy,
};
use clumsy_kernels_reduce::{
    arguments::RowArgs,
    scan::{
        ScanDirection,
        ScanPlan,
    },
};

const GUARD: usize = 16;
const POISON: u32 = 0x7f7f_ffed;

fn same_numbers(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        if expected.is_nan() {
            assert!(actual.is_nan(), "NaN at {index}: {actual}");
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "value at {index}: {actual} vs {expected}"
            );
        }
    }
}

fn reverse_rows(source: &[f32], cols: usize) -> Vec<f32> {
    if cols == 0 {
        return Vec::new();
    }
    source
        .chunks_exact(cols)
        .flat_map(|row| row.iter().rev().copied())
        .collect()
}

fn execute(
    source: &[f32],
    rows: usize,
    cols: usize,
    output_offset: usize,
    direction: ScanDirection,
    plan: Option<ScanPlan>,
    scratch: &mut [f32],
) -> Vec<f32> {
    let begin = GUARD + output_offset;
    let end = begin + source.len();
    let mut output = vec![f32::from_bits(POISON); end + GUARD];
    // SAFETY: the source and guarded output/scratch are disjoint, initialized
    // allocations spanning their packet. Partition passes execute in order.
    unsafe {
        if let Some(plan) = plan {
            for (entry, args) in plan.bind(
                source.as_ptr(),
                output.as_mut_ptr().add(begin),
                scratch.as_mut_ptr().add(GUARD),
                direction,
            ) {
                entry.dispatch(args);
            }
        } else {
            direction.kernel().dispatch(RowArgs {
                source: Global::from(source),
                output: Global::new_mut(output.as_mut_ptr().add(begin)),
                rows: rows as u64,
                cols: cols as u64,
            });
        }
    }
    assert!(
        output[..begin]
            .iter()
            .chain(&output[end..])
            .all(|v| v.to_bits() == POISON)
    );
    assert!(
        scratch[..GUARD]
            .iter()
            .chain(&scratch[scratch.len() - GUARD..])
            .all(|v| v.to_bits() == POISON)
    );
    output[begin..end].to_vec()
}

fn values(len: usize, fixture: usize) -> Vec<f32> {
    (0..len)
        .map(|i| match fixture {
            0 => ((i * 13 + 7) % 31) as f32 / 32. - 15. / 32.,
            1 => match i % 257 {
                0 => 1048576.,
                2 => -1048576.,
                _ => ((i * 11 % 29) as f32 - 14.) * 0.0137,
            },
            _ => {
                if i % 2 == 0 {
                    -0.
                } else {
                    0.
                }
            }
        })
        .collect()
}

fn check(
    source: &[f32],
    rows: usize,
    cols: usize,
    output_offset: usize,
    plan: Option<ScanPlan>,
    scratch: &mut [f32],
    exact_suffix: bool,
) {
    let reversed = reverse_rows(source, cols);
    let mut forward_scratch = vec![f32::from_bits(POISON); scratch.len()];
    let forward = execute(
        &reversed,
        rows,
        cols,
        0,
        ScanDirection::Forward,
        plan,
        &mut forward_scratch,
    );
    let actual = execute(source, rows, cols, output_offset, ScanDirection::Reverse, plan, scratch);
    same_numbers(&actual, &reverse_rows(&forward, cols));
    same_numbers(scratch, &forward_scratch);
    if exact_suffix && cols != 0 {
        for (input, output) in source.chunks_exact(cols).zip(actual.chunks_exact(cols)) {
            let mut suffix = 0f64;
            for (&input, &output) in input.iter().zip(output).rev() {
                suffix += f64::from(input);
                assert_eq!(f64::from(output), suffix);
            }
        }
    }
}

#[test]
fn portable_backward_rows_reverse_scan_preserves_tree_and_guards() {
    for (rows, cols) in [
        (0, 8),
        (17, 0),
        (1, 1),
        (513, 1),
        (4097, 8),
        (17, 1025),
        (1, 1023),
        (1, 1024),
        (1, 1025),
        (1, 2047),
        (1, 2048),
        (1, 2049),
        (1, 10240),
    ] {
        let offsets = if (2047..=2049).contains(&cols) {
            (0..4).flat_map(|i| (0..4).map(move |o| (i, o))).collect::<Vec<_>>()
        } else {
            vec![(0, 0), (1, 3)]
        };
        for (input_offset, output_offset) in offsets {
            for fixture in 0..3 {
                let mut source = vec![f32::from_bits(POISON); GUARD + input_offset];
                source.extend(values(rows * cols, fixture));
                let mut scratch = vec![f32::from_bits(POISON); 2 * GUARD];
                check(
                    &source[GUARD + input_offset..],
                    rows,
                    cols,
                    output_offset,
                    None,
                    &mut scratch,
                    fixture == 0,
                );
            }
        }
    }
    for position in [3, 4, 127, 128, 2047, 2048] {
        for special in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut source = vec![0.25; 8193];
            let at = source.len() - 1 - position;
            source[at] = special;
            if special.is_infinite() && at >= 3 {
                source[at - 3] = -special;
            }
            check(
                &source,
                1,
                source.len(),
                3,
                None,
                &mut [f32::from_bits(POISON); 2 * GUARD],
                false,
            );
        }
    }
}

#[test]
fn portable_backward_rows_reverse_partitions_preserve_tails_and_reused_totals() {
    let gpu = Gpu {
        backend: Backend::Hip,
        compute_capability: (0, 0),
        compute_unit_count: 4,
        multiprocessor_count: 2,
        subgroup_size: 32,
        max_work_items_per_workgroup: 1024,
        max_workgroup_size: [1024, 1024, 64],
        max_grid_dim: [65535; 3],
        max_work_items_per_multiprocessor: 2048,
        max_workgroups_per_multiprocessor: 16,
        registers_per_workgroup: 65536,
        registers_per_multiprocessor: 65536,
        shared_bytes_per_multiprocessor: 65536,
        shared_bytes_per_workgroup: 65536,
        shared_bytes_per_workgroup_optin: 65536,
        l2_bytes: 0,
    };
    for cols in [10241, 12289, 16383, 16384, 16385, 65537] {
        let plan = ScanPlan::new(1, cols, Some(&gpu));
        assert_eq!(
            plan.is_some(),
            matches!(NumericalPolicy::default(), NumericalPolicy::Fast)
        );
        let Some(plan) = plan else { continue };
        for (input_offset, output_offset) in [(0, 0), (1, 3), (2, 2), (3, 1)] {
            let mut scratch = vec![f32::from_bits(POISON); plan.scratch_len() + 2 * GUARD];
            // The same scratch retains the preceding fixture's totals. Every
            // pass must refresh them, including the short final partition.
            for fixture in 0..5 {
                let mut source = vec![f32::from_bits(POISON); GUARD + input_offset];
                source.extend(values(cols, fixture.min(2)));
                let source = &mut source[GUARD + input_offset..];
                if fixture >= 3 {
                    source[cols - 1 - 4095] = if fixture == 3 { f32::INFINITY } else { f32::NAN };
                    if fixture == 3 {
                        source[cols - 1 - 4098] = f32::NEG_INFINITY;
                    }
                }
                check(source, 1, cols, output_offset, Some(plan), &mut scratch, fixture == 0);
            }
        }
    }
}
