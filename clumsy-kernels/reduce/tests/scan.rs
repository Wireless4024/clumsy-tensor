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
        clumsy_cumsum_rows_f32,
    },
};

#[test]
fn row_scan_matches_independent_prefix_across_partition_boundaries() {
    const GUARD: usize = 16;
    const SENTINEL: u32 = 0x7fc0_a5a5;
    for (rows, cols) in [
        (0, 8),
        (17, 0),
        (1, 1),
        (512, 1),
        (513, 1),
        (4096, 8),
        (4097, 8),
        (32769, 33),
        (17, 33),
        (3, 1025),
        (1, 1023),
        (1, 1024),
        (1, 1025),
        (1, 2047),
        (1, 2048),
        (1, 2049),
        (1, 8191),
        (1, 8192),
        (1, 8193),
        (1, 16384),
        (1, 65536),
    ] {
        let source = (0..rows * cols)
            .map(|i| ((i * 13 + 7) % 31) as f32 / 32.0 - 15.0 / 32.0)
            .collect::<Vec<_>>();
        let mut output = vec![f32::from_bits(SENTINEL); source.len() + 2 * GUARD];
        // SAFETY: the independent dense arrays cover the packet's extents.
        // The output points into its guarded, exclusive initialized allocation.
        unsafe {
            clumsy_cumsum_rows_f32(RowArgs {
                source: Global::from(source.as_slice()),
                output: Global::new_mut(output.as_mut_ptr().add(GUARD)),
                rows: rows as u64,
                cols: cols as u64,
            });
        }
        assert!(
            output[..GUARD]
                .iter()
                .chain(&output[GUARD + source.len()..])
                .all(|x| x.to_bits() == SENTINEL)
        );
        for row in 0..rows {
            let mut expected = 0.0f64;
            for col in 0..cols {
                let at = row * cols + col;
                expected += f64::from(source[at]);
                // These bounded dyadic prefixes are exactly representable in F32.
                assert_eq!(output[GUARD + at], expected as f32, "{rows}x{cols} [{row},{col}]");
            }
        }
    }
}

fn single_row(source: &[f32], output_offset: usize) -> Vec<f32> {
    const GUARD: usize = 16;
    const SENTINEL: u32 = 0x7f7f_ffed;
    let start = GUARD + output_offset;
    let end = start + source.len();
    let mut output = vec![f32::from_bits(SENTINEL); end + GUARD];
    // SAFETY: source is initialized and the disjoint, exclusive output covers
    // the complete row. The surrounding initialized values detect overwrites.
    unsafe {
        clumsy_cumsum_rows_f32(RowArgs {
            source: Global::from(source),
            output: Global::new_mut(output.as_mut_ptr().add(start)),
            rows: 1,
            cols: source.len() as u64,
        });
    }
    assert!(
        output[..start]
            .iter()
            .chain(&output[end..])
            .all(|value| value.to_bits() == SENTINEL)
    );
    assert!(output[start..end].iter().all(|value| value.to_bits() != SENTINEL));
    output[start..end].to_vec()
}

#[test]
fn single_row_vectors_handle_independent_alignment_and_tile_tails() {
    for cols in [2047usize, 2048, 2049] {
        for input_offset in 0..4 {
            let mut source = vec![0.; input_offset];
            source.extend((0..cols).map(|i| ((i * 11 % 31) as i32 - 15) as f32 / 32.));
            let source = &source[input_offset..];
            for output_offset in 0..4 {
                let actual = single_row(source, output_offset);
                let mut prefix = 0f64;
                for (i, (&input, &output)) in source.iter().zip(&actual).enumerate() {
                    prefix += f64::from(input);
                    assert_eq!(
                        output, prefix as f32,
                        "{cols} [{i}], offsets {input_offset}/{output_offset}"
                    );
                }
            }
        }
    }
}

#[test]
fn single_row_nonfinite_values_affect_only_their_prefix_suffix() {
    // Cross fragment, physical-subgroup and tile boundaries. A total-minus-input
    // exclusive prefix would produce a premature NaN in the infinity cases.
    for position in [3, 4, 127, 128, 1024, 2047, 2048, 8192] {
        for special in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut source = vec![0.25f32; 8193];
            source[position] = special;
            if special.is_infinite() && position + 3 < source.len() {
                source[position + 3] = -special;
            }
            let actual = single_row(&source, 1);
            let mut prefix = 0f64;
            for (i, (&input, &output)) in source.iter().zip(&actual).enumerate() {
                prefix += f64::from(input);
                if prefix.is_nan() {
                    assert!(output.is_nan(), "position {position}, output [{i}]");
                } else {
                    assert_eq!(f64::from(output), prefix, "position {position}, output [{i}]");
                }
            }
        }
    }
    let zeros = (0..8193).map(|i| if i % 2 == 0 { -0. } else { 0. }).collect::<Vec<_>>();
    assert!(single_row(&zeros, 3).iter().all(|&value| value == 0.));
}

const PART_GUARD: usize = 16;
const PART_POISON: u32 = 0x7f7f_ffed;

fn wide_plan(cols: usize) -> Option<ScanPlan> {
    let plan = ScanPlan::new(1, cols, None);
    assert_eq!(
        plan.is_some(),
        matches!(NumericalPolicy::default(), NumericalPolicy::Fast)
    );
    plan
}

fn assert_scan_number(actual: f32, expected: f64, label: &str, index: usize) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "{label} [{index}]: {actual:?}");
    } else {
        assert_eq!(f64::from(actual), expected, "{label} [{index}]");
    }
}

fn checked_partitioned_scan(plan: &ScanPlan, source: &[f32], output_offset: usize, scratch: &mut [f32]) {
    assert_eq!(scratch.len(), plan.scratch_len() + 2 * PART_GUARD);
    let begin = PART_GUARD + output_offset;
    let end = begin + source.len();
    let mut output = vec![f32::from_bits(PART_POISON); end + PART_GUARD];
    let passes = plan.bind(
        source.as_ptr(),
        // SAFETY: these offsets lie within the separately allocated buffers.
        unsafe { output.as_mut_ptr().add(begin) },
        unsafe { scratch.as_mut_ptr().add(PART_GUARD) },
        ScanDirection::Forward,
    );
    let packet = passes.first().1;
    assert!(passes.second().is_some());
    // SAFETY: the source spans cols initialized values; output and partials are
    // exclusive, disjoint, and cover the bound plan. Both passes run in order.
    unsafe {
        for (entry, args) in passes {
            entry.dispatch(args);
        }
    }
    assert!(
        output[..begin]
            .iter()
            .chain(&output[end..])
            .all(|v| v.to_bits() == PART_POISON)
    );
    let parts = plan.scratch_len();
    assert!(
        scratch[..PART_GUARD]
            .iter()
            .chain(&scratch[PART_GUARD + parts..])
            .all(|v| v.to_bits() == PART_POISON)
    );
    let mut prefix = 0f64;
    for (index, (&x, &y)) in source.iter().zip(&output[begin..end]).enumerate() {
        prefix += f64::from(x);
        assert_scan_number(y, prefix, "prefix", index);
    }
    for (part, values) in source.chunks(packet.part_cols as usize).enumerate() {
        let total = values.iter().copied().map(f64::from).sum::<f64>();
        assert_scan_number(scratch[PART_GUARD + part], total, "current partial", part);
    }
}

#[test]
fn partitioned_scan_refreshes_partials_for_tails_and_offsets() {
    for (cols, input_offset, output_offset) in [
        (10241usize, 0usize, 0usize),
        (10241, 1, 0),
        (10241, 0, 3),
        (16383, 3, 1),
        (16384, 0, 0),
        (65537, 2, 2),
        // CPU cap512 forces two-tile partitions and a one-value final tail.
        (512 * 2048 + 1, 0, 0),
    ] {
        let Some(plan) = wide_plan(cols) else { return };
        let mut storage = vec![f32::from_bits(PART_POISON); input_offset + cols + PART_GUARD];
        let source = &mut storage[input_offset..input_offset + cols];
        for (index, value) in source.iter_mut().enumerate() {
            *value = ((index * 13 + 7) % 31) as f32 / 32. - 15. / 32.;
        }
        let mut scratch = vec![f32::from_bits(PART_POISON); plan.scratch_len() + 2 * PART_GUARD];
        checked_partitioned_scan(&plan, source, output_offset, &mut scratch);
        // Reuse the written scratch without resetting it. Every previous total
        // differs from this second fixture, whose prefixes are also exact F32.
        source.fill(-0.25);
        checked_partitioned_scan(&plan, source, output_offset, &mut scratch);
    }
}

#[test]
fn partitioned_scan_preserves_nonfinite_suffixes() {
    let Some(plan) = wide_plan(16385) else { return };
    for position in [2047usize, 2048, 4095, 4096, 16384] {
        for special in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut source = vec![0.25; 16385];
            source[position] = special;
            if special.is_infinite() && position + 3 < source.len() {
                source[position + 3] = -special;
            }
            let mut scratch = vec![f32::from_bits(PART_POISON); plan.scratch_len() + 2 * PART_GUARD];
            checked_partitioned_scan(&plan, &source, 1, &mut scratch);
        }
    }
    let Some(plan) = wide_plan(10241) else { return };
    let zeros = (0..10241)
        .map(|i| if i % 2 == 0 { -0. } else { 0. })
        .collect::<Vec<_>>();
    let mut scratch = vec![f32::from_bits(PART_POISON); plan.scratch_len() + 2 * PART_GUARD];
    checked_partitioned_scan(&plan, &zeros, 3, &mut scratch);
}

#[test]
fn device_budget_scan_refreshes_scratch_across_partition_boundaries() {
    let cols = 6 * 2048 + 1;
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
    let plan = ScanPlan::new(1, cols, Some(&gpu));
    assert_eq!(
        plan.is_some(),
        matches!(NumericalPolicy::default(), NumericalPolicy::Fast)
    );
    let Some(plan) = plan else { return };
    let packet = plan.bind(
        core::ptr::null(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        ScanDirection::Forward,
    );
    assert_eq!((packet.first().1.parts, packet.first().1.part_cols), (4, 4096));
    let mut source = vec![0.25; cols];
    let mut scratch = vec![f32::from_bits(PART_POISON); plan.scratch_len() + 2 * PART_GUARD];
    checked_partitioned_scan(&plan, &source, 1, &mut scratch);
    source.fill(-0.25);
    checked_partitioned_scan(&plan, &source, 1, &mut scratch);
    // Reuse previous totals while crossing a two-tile partition boundary and
    // the one-value final partition, including opposite infinities.
    for position in [4095, 4096, cols - 1] {
        for special in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            source.fill(0.25);
            source[position] = special;
            if special.is_infinite() && position + 3 < cols {
                source[position + 3] = -special;
            }
            checked_partitioned_scan(&plan, &source, 1, &mut scratch);
        }
    }
}
