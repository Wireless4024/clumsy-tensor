use clumsy_kernels_data::row_sort::{
    RowSortArgs,
    RowSortKernel,
    Sort,
    SortKey,
    SortOrder,
    SortStability,
};
use std::cmp::Ordering;

fn check<T: RowSortKernel + std::fmt::Debug + PartialEq>(values: &[T], compare: impl Fn(&T, &T) -> Ordering) {
    check_rows(values, values.len(), compare);
}
fn check_rows<T: RowSortKernel + std::fmt::Debug + PartialEq>(
    values: &[T],
    cols: usize,
    compare: impl Fn(&T, &T) -> Ordering,
) {
    for order in [SortOrder::Asc, SortOrder::Desc] {
        for stability in [SortStability::Stable, SortStability::Unstable] {
            let options = Sort { order, stability };
            let mut indices = vec![77u32; values.len() + 2];
            let mut keys = vec![values[0]; values.len() + 2];
            let before = keys.clone();
            unsafe {
                T::ARGSORT.dispatch(RowSortArgs::new(
                    values.as_ptr(),
                    indices.as_mut_ptr().add(1),
                    values.len() / cols,
                    cols,
                    options,
                ));
                T::KEYS.dispatch(RowSortArgs::new(
                    values.as_ptr(),
                    keys.as_mut_ptr().add(1),
                    values.len() / cols,
                    cols,
                    options,
                ));
            }
            assert_eq!(indices[0], 77);
            assert_eq!(*indices.last().unwrap(), 77);
            assert_eq!(keys[0].sort_key(), before[0].sort_key());
            assert_eq!(keys.last().unwrap().sort_key(), before.last().unwrap().sort_key());
            for ((values, sorted), keys) in values
                .chunks_exact(cols)
                .zip(indices[1..indices.len() - 1].chunks_exact(cols))
                .zip(keys[1..keys.len() - 1].chunks_exact(cols))
            {
                let mut permutation = sorted.to_vec();
                permutation.sort();
                assert_eq!(permutation, (0..cols as u32).collect::<Vec<_>>());
                let mut expected = (0..cols as u32).collect::<Vec<_>>();
                expected.sort_by(|&a, &b| {
                    let cmp = compare(&values[a as usize], &values[b as usize]);
                    if order == SortOrder::Desc { cmp.reverse() } else { cmp }
                });
                if stability == SortStability::Stable {
                    assert_eq!(sorted, expected);
                }
                for ((&got, &at), expected) in keys.iter().zip(sorted).zip(expected) {
                    assert_eq!(got.sort_key(), values[expected as usize].sort_key());
                    assert_eq!(got.sort_key(), values[at as usize].sort_key());
                }
            }
        }
    }
}
#[test]
fn shared_float_tiles_preserve_bits_stability_and_row_ownership() {
    for cols in [
        2, 17, 127, 128, 129, 256, 257, 512, 513, 1024, 1025, 2048, 2049, 4096, 4097,
    ] {
        let mut state = 17u64;
        // Fill several comparison tiles and leave the last one partially occupied.
        let rows = if cols <= 64 { 131 } else { 3 };
        let values = (0..rows * cols)
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                match i % 13 {
                    0 => 0,
                    1 => 1 << 63,
                    2 => u64::MAX,
                    3 => 0x7ff8000000001234,
                    4 => 0x7ff0000000000001,
                    5 | 6 => u64::MAX >> 1,
                    _ => state,
                }
            })
            .collect::<Vec<_>>();
        check_rows(
            &values.iter().map(|&bits| f64::from_bits(bits)).collect::<Vec<_>>(),
            cols,
            f64::total_cmp,
        );
        check_rows(
            &values
                .iter()
                .map(|&bits| f32::from_bits((bits >> 32) as u32))
                .collect::<Vec<_>>(),
            cols,
            f32::total_cmp,
        );
    }
}
#[test]
fn reference_order_stability_and_guards() {
    check(&[3u8, 0, 255, 3, 128, 1, 3], u8::cmp);
    check(&[3u16, 0, u16::MAX, 3, 32768, 1, 3], u16::cmp);
    check(&[3u32, 0, u32::MAX, 3, 1 << 31, 1, 3], u32::cmp);
    check(
        &[
            i64::MIN,
            i64::MAX,
            0,
            -1,
            1,
            9_007_199_254_740_993,
            9_007_199_254_740_992,
            i64::MIN,
        ],
        i64::cmp,
    );
    let bits = [
        0x7fc12345u32,
        0x80000000,
        0,
        0xff800000,
        0x7f800000,
        0xffc12345,
        0x7f800001,
        0xff800001,
        1,
        0x80000001,
        0,
        0x7fc12345,
    ];
    check(&bits.map(f32::from_bits), f32::total_cmp);
    let bits = [
        0x7ff8000000001234u64,
        1 << 63,
        0,
        0xfff0000000000000,
        0x7ff0000000000000,
        0xfff8000000001234,
        0x7ff0000000000001,
        0xfff0000000000001,
        1,
        (1 << 63) | 1,
        0,
    ];
    check(&bits.map(f64::from_bits), f64::total_cmp);
    let mut state = 17u64;
    let mut values = Vec::new();
    for _ in 0..1025 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        values.push(f32::from_bits(state as u32));
    }
    check(&values, f32::total_cmp);
    // All equal keys must retain their positions under Stable in both directions.
    check(&[5u32; 17], u32::cmp);
}

#[test]
fn integer_rows_keep_extrema_and_column_ties_across_tile_boundaries() {
    let pattern = [0, -1, i64::MIN, i64::MAX, 1, 1 << 53, (1 << 53) + 1, -1, 0];
    for (rows, cols) in [
        (67, 2),
        (9, 17),
        (3, 64),
        (3, 65),
        (3, 128),
        (3, 129),
        (2, 2048),
        (2, 2049),
        (2, 4096),
    ] {
        let values = pattern.into_iter().cycle().take(rows * cols).collect::<Vec<_>>();
        check_rows(&values, cols, i64::cmp);
        check_rows(&values.iter().map(|&x| x as u32).collect::<Vec<_>>(), cols, u32::cmp);
        check_rows(&values.iter().map(|&x| x as u16).collect::<Vec<_>>(), cols, u16::cmp);
        check_rows(&values.iter().map(|&x| x as u8).collect::<Vec<_>>(), cols, u8::cmp);
    }
}

#[test]
fn narrow_total_order_and_empty_pointer_contract() {
    // Independently ordered bit patterns include both NaN signs and signaling,
    // subnormals, signed zero and infinities, without float conversion.
    let half = [
        0xffffu16, 0xfe11, 0xfc01, 0xfc00, 0xc280, 0x8001, 0x8000, 0, 1, 0x4280, 0x7c00, 0x7c01, 0x7e11, 0x7fff,
    ];
    let bf = [
        0xffffu16, 0xffd1, 0xff81, 0xff80, 0xc050, 0x8001, 0x8000, 0, 1, 0x4050, 0x7f80, 0x7f81, 0x7fd1, 0x7fff,
    ];
    let h = half.map(clumsy_compute::F16::from_bits);
    let b = bf.map(clumsy_compute::BF16::from_bits);
    assert!(h.windows(2).all(|w| w[0].sort_key() < w[1].sort_key()));
    assert!(b.windows(2).all(|w| w[0].sort_key() < w[1].sort_key()));
    // Repeated extremes tie the padding on all significant radix digits.
    for (rows, cols) in [(5, 17), (2, 257), (2, 4095)] {
        let values = h.into_iter().rev().cycle().take(rows * cols).collect::<Vec<_>>();
        check_rows(&values, cols, |a, b| {
            half.iter()
                .position(|&v| v == a.to_bits())
                .cmp(&half.iter().position(|&v| v == b.to_bits()))
        });
        let values = b.into_iter().rev().cycle().take(rows * cols).collect::<Vec<_>>();
        check_rows(&values, cols, |a, b| {
            bf.iter()
                .position(|&v| v == a.to_bits())
                .cmp(&bf.iter().position(|&v| v == b.to_bits()))
        });
    }
    for (rows, cols) in [(0, 17), (4, 0), (0, 0)] {
        unsafe {
            f32::ARGSORT.dispatch(RowSortArgs::new(
                std::ptr::null(),
                std::ptr::null_mut(),
                rows,
                cols,
                Sort::default(),
            ));
            f32::KEYS.dispatch(RowSortArgs::new(
                std::ptr::null(),
                std::ptr::null_mut(),
                rows,
                cols,
                Sort::default(),
            ));
        }
    }
}

#[test]
fn launch_checks_flags_indices_extents_and_empty_work() {
    use clumsy_compute::launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
    };
    let gpu = Gpu {
        backend: Backend::Cuda,
        compute_capability: (8, 9),
        compute_unit_count: 16,
        multiprocessor_count: 16,
        subgroup_size: 32,
        max_work_items_per_workgroup: 1024,
        max_workgroup_size: [1024, 1024, 64],
        max_grid_dim: [65535; 3],
        max_work_items_per_multiprocessor: 1536,
        max_workgroups_per_multiprocessor: 24,
        registers_per_workgroup: 65536,
        registers_per_multiprocessor: 65536,
        shared_bytes_per_multiprocessor: 102400,
        shared_bytes_per_workgroup: 49152,
        shared_bytes_per_workgroup_optin: 99328,
        l2_bytes: 1 << 20,
    };
    let resources = KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 16,
        static_shared_bytes: 0,
        local_bytes: 0,
        max_dynamic_shared_bytes: 49152,
    };
    let context = LaunchContext {
        gpu: &gpu,
        function: &resources,
    };
    // U8 tiles stage whole words. Only packed argsort needs a separate index plane.
    for (cols, words, index_words) in [
        (1, 0, 0),
        (16, 128, 256),
        (17, 128, 256),
        (128, 128, 256),
        (129, 1156, 1156),
        (2049, 4224, 4224),
        (4097, 0, 0),
    ] {
        let keys = RowSortArgs::new(std::ptr::null(), std::ptr::null_mut(), 2049, cols, Sort::default());
        let indices = RowSortArgs::new(std::ptr::null(), std::ptr::null_mut(), 2049, cols, Sort::default());
        let LaunchDecision::Run(values) = u8::KEYS.plan(&keys, &(), &context).unwrap() else {
            panic!("nonempty keys")
        };
        let LaunchDecision::Run(order) = u8::ARGSORT.plan(&indices, &(), &context).unwrap() else {
            panic!("nonempty indices")
        };
        assert_eq!(values.config.dynamic_shared_bytes, words * 4);
        assert_eq!(order.config.dynamic_shared_bytes, index_words * 4);
        // The short grid reuses its scratch without truncating the logical extent.
        assert_eq!(order.work_items, indices.rows);
        if cols == 16 {
            assert_eq!(order.config.workgroup_count, [192, 1, 1]);
        } else if cols == 17 {
            assert_eq!(order.config.workgroup_count, [513, 1, 1]);
        } else if cols == 2049 {
            assert_eq!(order.config.workgroup_size, [256, 1, 1]);
        }
    }
    let mut args = RowSortArgs::<f32, u32>::new(std::ptr::null(), std::ptr::null_mut(), 3, 17, Sort::default());
    let plan = |args: &RowSortArgs<f32, u32>| f32::ARGSORT.plan(args, &(), &context);
    let LaunchDecision::Run(tile) = plan(&args).unwrap() else {
        panic!("nonempty row sort")
    };
    assert_eq!(tile.config.workgroup_count, [1, 1, 1]);
    assert_eq!(tile.config.workgroup_size, [64, 1, 1]);
    assert_eq!(tile.config.dynamic_shared_bytes, 128 * 8);
    assert_eq!(tile.work_items, args.rows);
    args.rows = 5;
    let LaunchDecision::Run(tile) = plan(&args).unwrap() else {
        panic!("partial tile")
    };
    assert_eq!(tile.config.workgroup_count, [2, 1, 1]);
    args.cols = 256;
    let LaunchDecision::Run(tile) = plan(&args).unwrap() else {
        panic!("radix row sort")
    };
    assert_eq!(tile.config.workgroup_size, [128, 1, 1]);
    assert_eq!(tile.config.dynamic_shared_bytes, (9 * 128 + 4) * 4);
    let wide = RowSortArgs::<f64, u32>::new(std::ptr::null(), std::ptr::null_mut(), 3, 4096, Sort::default());
    let LaunchDecision::Run(tile) = f64::ARGSORT
        .plan(
            &wide,
            &(),
            &LaunchContext {
                gpu: &gpu,
                function: &resources,
            },
        )
        .unwrap()
    else {
        panic!("wide row sort")
    };
    assert_eq!(tile.config.workgroup_size, [128, 1, 1]);
    assert_eq!(tile.config.dynamic_shared_bytes, (4096 + 128) * 8);
    let keys = RowSortArgs::<f64, f64>::new(std::ptr::null(), std::ptr::null_mut(), 3, 4096, Sort::default());
    let LaunchDecision::Run(tile) = f64::KEYS
        .plan(
            &keys,
            &(),
            &LaunchContext {
                gpu: &gpu,
                function: &resources,
            },
        )
        .unwrap()
    else {
        panic!("keys row sort")
    };
    assert_eq!(tile.config.dynamic_shared_bytes, (4096 + 128) * 8);
    for wave in [32, 64] {
        let mut hip = gpu;
        hip.backend = Backend::Hip;
        hip.subgroup_size = wave;
        let LaunchDecision::Run(hip_tile) = f64::ARGSORT
            .plan(
                &wide,
                &(),
                &LaunchContext {
                    gpu: &hip,
                    function: &resources,
                },
            )
            .unwrap()
        else {
            panic!("HIP row sort")
        };
        assert_eq!(hip_tile.config.workgroup_size, tile.config.workgroup_size);
        assert_eq!(hip_tile.config.dynamic_shared_bytes, tile.config.dynamic_shared_bytes);
        // The tiles stride over the grid, so more rows than HIP counts on one
        // axis (grid times block in 32 bits) clamp instead of failing.
        hip.max_grid_dim = [i32::MAX as u32; 3];
        let many = RowSortArgs::<f64, u32>::new(std::ptr::null(), std::ptr::null_mut(), 1 << 40, 4096, Sort::default());
        let LaunchDecision::Run(clamped) = f64::ARGSORT
            .plan(
                &many,
                &(),
                &LaunchContext {
                    gpu: &hip,
                    function: &resources,
                },
            )
            .unwrap()
        else {
            panic!("HIP row sort")
        };
        assert_eq!(clamped.config.workgroup_count, [u32::MAX / 128, 1, 1]);
    }
    args.cols = 4097;
    let LaunchDecision::Run(serial) = plan(&args).unwrap() else {
        panic!("wide fallback")
    };
    assert_eq!(serial.config.dynamic_shared_bytes, 0);
    args.cols = 0;
    assert!(matches!(plan(&args).unwrap(), LaunchDecision::Skip));
    args.flags = 4;
    assert!(plan(&args).is_err());
    args.flags = 0;
    args.cols = u32::MAX as u64 + 1;
    assert!(plan(&args).is_err());
    args.cols = 2;
    args.rows = u64::MAX;
    assert!(plan(&args).is_err());
    args.rows = isize::MAX as u64;
    args.cols = 1;
    assert!(plan(&args).is_err());
}
