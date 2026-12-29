use clumsy_compute::memory::Memory;
use clumsy_kernels_data::row_sort::{
    RowSortKernel,
    Sort,
    SortOrder,
    large,
};

fn contract<T: RowSortKernel + core::fmt::Debug>(source: &[T], rows: usize, cols: usize, descending: bool) {
    let sort = Sort {
        order: if descending { SortOrder::Desc } else { SortOrder::Asc },
        ..Sort::default()
    };
    let mut input = vec![source[0]; source.len() + 6];
    input[3..source.len() + 3].copy_from_slice(source);
    let original = input.iter().map(|x| x.sort_key()).collect::<Vec<_>>();
    let mut indices = vec![u32::MAX; source.len() + 2];
    let mut index_scratch = indices.clone();
    let mut keys = input[..source.len() + 2].to_vec();
    let mut key_scratch = keys.clone();
    let key_guards = [keys[0].sort_key(), keys.last().unwrap().sort_key()];
    let index_plan = large::Plan::new(T::LARGE_ARGSORT, rows, cols, sort).unwrap();
    let key_plan = large::Plan::new(T::LARGE_KEYS, rows, cols, sort).unwrap();
    // SAFETY: disjoint guarded dense allocations cover the checked plan. Each
    // CPU pass completes before the next reads the initialized prior buffer.
    unsafe {
        for (entry, args) in index_plan.bind(
            input.as_ptr().add(3),
            indices.as_mut_ptr().add(1),
            index_scratch.as_mut_ptr().add(1),
        ) {
            entry.dispatch(args);
        }
        for (entry, args) in key_plan.bind(
            input.as_ptr().add(3),
            keys.as_mut_ptr().add(1),
            key_scratch.as_mut_ptr().add(1),
        ) {
            entry.dispatch(args);
        }
    }
    for row in 0..rows {
        let mut expected = (0..cols as u32).collect::<Vec<_>>();
        expected.sort_by_key(|&col| {
            let k = source[row * cols + col as usize].sort_key();
            if descending { !k } else { k }
        });
        assert_eq!(&indices[row * cols + 1..(row + 1) * cols + 1], expected);
        for (col, &index) in expected.iter().enumerate() {
            assert_eq!(
                keys[row * cols + col + 1].sort_key(),
                source[row * cols + index as usize].sort_key()
            );
        }
    }
    assert_eq!(indices[0], u32::MAX);
    assert_eq!(*indices.last().unwrap(), u32::MAX);
    assert_eq!(index_scratch[0], u32::MAX);
    assert_eq!(*index_scratch.last().unwrap(), u32::MAX);
    assert_eq!([keys[0].sort_key(), keys.last().unwrap().sort_key()], key_guards);
    assert_eq!(
        [key_scratch[0].sort_key(), key_scratch.last().unwrap().sort_key()],
        key_guards
    );
    assert_eq!(input.iter().map(|x| x.sort_key()).collect::<Vec<_>>(), original);
}

#[test]
fn large_float_rows_preserve_bits_stability_and_run_tails() {
    let edge32 = [
        0, 0x80000000, 1, 0x80000001, 0x7f800000, 0xff800000, 0x7fffffff, 0xffffffff, 0x7fc00003, 0xffc00003,
    ];
    let edge64 = [
        0,
        0x8000000000000000,
        1,
        0x8000000000000001,
        0x7ff0000000000000,
        0xfff0000000000000,
        0x7fffffffffffffff,
        0xffffffffffffffff,
        0x7ff8000000000003,
        0xfff8000000000003,
    ];
    for (rows, cols) in [
        (3, 4097),
        (2, 3 * 4096 + 2047),
        (2, 3 * 4096 + 2048),
        (2, 8191),
        (2, 8192),
        (2, 8193),
        (1, 16385),
        (1, 65537),
    ] {
        let source32 = (0..rows * cols)
            .map(|i| {
                f32::from_bits(if i % 3 == 0 {
                    edge32[(i / 3) % edge32.len()]
                } else {
                    (i as u32).wrapping_mul(2654435761)
                })
            })
            .collect::<Vec<_>>();
        let source64 = (0..rows * cols)
            .map(|i| {
                f64::from_bits(if i % 3 == 0 {
                    edge64[(i / 3) % edge64.len()]
                } else {
                    (i as u64).wrapping_mul(11400714819323198485)
                })
            })
            .collect::<Vec<_>>();
        for descending in [false, true] {
            contract(&source32, rows, cols, descending);
            contract(&source64, rows, cols, descending);
        }
    }
}

#[test]
fn integer_and_half_runs_keep_original_columns_and_bits() {
    // A one-key tail follows two full runs. Include extremes that tie padding,
    // both zeros and signed NaNs, and integers indistinguishable as F64.
    let cols = 8193;
    let raw = [0, u16::MAX, 1, 0x8000, 0x7fff, 0x7c01, 0xff81, 0x3c00];
    let wide = [i64::MIN, 0, 1 << 53, (1 << 53) + 1, -1, i64::MAX];
    let words = raw.into_iter().cycle().take(2 * cols).collect::<Vec<_>>();
    let signed = wide.into_iter().cycle().take(2 * cols).collect::<Vec<_>>();
    let bytes = words.iter().map(|&x| x as u8).collect::<Vec<_>>();
    let unsigned = signed.iter().map(|&x| x as u32).collect::<Vec<_>>();
    let half = words
        .iter()
        .copied()
        .map(clumsy_compute::F16::from_bits)
        .collect::<Vec<_>>();
    let bf = words
        .iter()
        .copied()
        .map(clumsy_compute::BF16::from_bits)
        .collect::<Vec<_>>();
    for descending in [false, true] {
        contract(&bytes, 2, cols, descending);
        contract(&words, 2, cols, descending);
        contract(&unsigned, 2, cols, descending);
        contract(&signed, 2, cols, descending);
        contract(&half, 2, cols, descending);
        contract(&bf, 2, cols, descending);
    }
}

#[test]
fn half_indices_span_the_packed_column_limit() {
    let source = (0..=65536)
        .map(|i| clumsy_compute::F16::from_bits((i as u16).wrapping_mul(40503)))
        .collect::<Vec<_>>();
    // Column 65535 still fits alongside a key; the next column needs a full word.
    contract(&source[..65536], 1, 65536, true);
    contract(&source, 1, 65537, true);
}

#[test]
fn real_padding_extremes_stay_before_padding_in_both_directions() {
    for descending in [false, true] {
        let bits32 = if descending { u32::MAX } else { 0x7fffffff };
        let bits64 = if descending { u64::MAX } else { 0x7fffffffffffffff };
        contract(&vec![f32::from_bits(bits32); 8193], 1, 8193, descending);
        contract(&vec![f64::from_bits(bits64); 8193], 1, 8193, descending);
    }
}

#[test]
fn checked_schedule_ends_in_output_without_a_copy() {
    let source = [0f32];
    let mut output = [0u32];
    let mut scratch = [0u32];
    for cols in [4097usize, 8191, 8192, 8193, 16385, 65537] {
        let plan = large::Plan::new(f32::LARGE_ARGSORT, 1, cols, Sort::default()).unwrap();
        let passes = plan
            .bind(source.as_ptr(), output.as_mut_ptr(), scratch.as_mut_ptr())
            .collect::<Vec<_>>();
        assert!(passes.len() >= 2 && passes.len() <= 21);
        assert_eq!(passes.last().unwrap().1.output.as_ptr(), output.as_ptr());
        for i in 1..passes.len() {
            assert_eq!(passes[i].1.previous.as_ptr(), passes[i - 1].1.output.as_ptr());
            assert_ne!(passes[i].1.previous.as_ptr(), passes[i].1.output.as_ptr());
            assert_eq!(passes[i].1.run_cols, 4096u64 << (i - 1));
        }
    }
    for (rows, cols) in [(0, 4097), (1, 4096), (usize::MAX, 4097)] {
        assert!(large::Plan::new(f32::LARGE_ARGSORT, rows, cols, Sort::default()).is_err());
    }
    #[cfg(target_pointer_width = "64")]
    {
        assert!(large::Plan::new(f32::LARGE_ARGSORT, 1, u32::MAX as usize + 1, Sort::default()).is_err());
        let plan = large::Plan::new(f32::LARGE_ARGSORT, 1, u32::MAX as usize, Sort::default()).unwrap();
        let passes = plan
            .bind(source.as_ptr(), output.as_mut_ptr(), scratch.as_mut_ptr())
            .collect::<Vec<_>>();
        assert_eq!(passes.len(), 21);
        assert_eq!(passes[20].1.run_cols, 1u64 << 31);
        assert_eq!(passes[20].1.output.as_ptr(), output.as_ptr());
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn seed_plan_bounds_hip_grid_and_shared_extent() {
    use clumsy_compute::launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
    };
    let gpu = Gpu {
        backend: Backend::Hip,
        compute_capability: (12, 1),
        compute_unit_count: 64,
        multiprocessor_count: 32,
        subgroup_size: 64,
        max_work_items_per_workgroup: 1024,
        max_workgroup_size: [1024, 1024, 64],
        max_grid_dim: [i32::MAX as u32; 3],
        max_work_items_per_multiprocessor: 2048,
        max_workgroups_per_multiprocessor: 32,
        registers_per_workgroup: 65536,
        registers_per_multiprocessor: 65536,
        shared_bytes_per_multiprocessor: 65536,
        shared_bytes_per_workgroup: 65536,
        shared_bytes_per_workgroup_optin: 65536,
        l2_bytes: 1 << 20,
    };
    let resources = KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 16,
        static_shared_bytes: 0,
        local_bytes: 0,
        max_dynamic_shared_bytes: 65536,
    };
    let context = LaunchContext {
        gpu: &gpu,
        function: &resources,
    };
    macro_rules! check {
        ($ty:ty) => {
            let plan = large::Plan::new(<$ty>::LARGE_ARGSORT, 1 << 40, 4097, Sort::default()).unwrap();
            let (entry, args) = plan
                .bind(std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                .next()
                .unwrap();
            let LaunchDecision::Run(seed) = entry.plan(&args, &(), &context).unwrap() else {
                panic!("nonempty large-row seed");
            };
            assert_eq!(seed.work_items, 2 << 40);
            assert_eq!(seed.config.workgroup_count, [u32::MAX / 128, 1, 1]);
            assert_eq!(seed.config.workgroup_size, [128, 1, 1]);
            assert_eq!(seed.config.dynamic_shared_bytes, 4224 * size_of::<$ty>().max(4));
        };
    }
    check!(u8);
    check!(clumsy_compute::F16);
    check!(f32);
    check!(f64);
}
