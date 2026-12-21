#![cfg(feature = "alloc")]
use clumsy_compute::{
    DynLayout,
    launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
        LaunchError,
    },
    memory::Global,
};
use clumsy_kernels_nn::{
    PreparedMatmul,
    arguments::WideMatmulArgs,
    matmul::fallback::{
        clumsy_gemm_alu_shared64_fma_f32,
        eligible,
    },
};

fn left_value(batch: usize, row: usize, p: usize) -> f32 {
    ((batch * 7 + row * 3 + p * 5) % 17) as f32 / 8. - 1.
}
fn right_value(batch: usize, p: usize, col: usize) -> f32 {
    ((batch * 11 + p * 7 + col * 3) % 19) as f32 / 8. - 1.
}

#[test]
fn shared_worker_covers_distinct_broadcast_and_gapped_batches() {
    let (m, n, k) = (65, 97, 35);
    for (left_batches, right_batches, gap, rank_two, transposed) in [
        ([2, 1], [2, 1], 0, false, false),
        ([2, 1], [2, 1], 0, false, true),
        ([2, 1], [1, 1], 7, false, false),
        ([2, 1], [1, 3], 5, false, false),
        ([2, 1], [1, 3], 5, false, true),
        ([1, 1], [1, 1], 0, false, false),
        ([1, 1], [1, 1], 0, true, false),
        ([1, 1], [1, 1], 0, true, true),
    ] {
        let ap = m * k + gap;
        let bp = k * n + gap;
        let mut a = vec![31f32; left_batches.iter().product::<usize>() * ap + 2];
        let mut b = vec![31f32; right_batches.iter().product::<usize>() * bp + 2];
        for batch in 0..left_batches.iter().product() {
            for row in 0..m {
                for p in 0..k {
                    a[1 + batch * ap + row * k + p] = left_value(batch, row, p);
                }
            }
        }
        for batch in 0..right_batches.iter().product() {
            for p in 0..k {
                for col in 0..n {
                    let offset = if transposed { col * k + p } else { p * n + col };
                    b[1 + batch * bp + offset] = right_value(batch, p, col);
                }
            }
        }
        let ad = [left_batches[0], left_batches[1], m, k];
        let bd = [right_batches[0], right_batches[1], k, n];
        let ast = [left_batches[1] * ap, ap, k, 1];
        let bst = if transposed {
            [right_batches[1] * bp, bp, 1, k]
        } else {
            [right_batches[1] * bp, bp, n, 1]
        };
        let start = if rank_two { 2 } else { 0 };
        let prepared = PreparedMatmul::new(
            &DynLayout::strided(&ad[start..], &ast[start..]).unwrap(),
            &DynLayout::strided(&bd[start..], &bst[start..]).unwrap(),
        )
        .unwrap();
        let batches = [
            left_batches[0].max(right_batches[0]),
            left_batches[1].max(right_batches[1]),
        ];
        let count = batches.iter().product::<usize>() * m * n;
        assert_eq!(prepared.output_layout().numel(), count);
        let mut output = vec![31f32; count + 2];
        let args = prepared.bind(
            a.as_ptr().wrapping_add(1),
            b.as_ptr().wrapping_add(1),
            output.as_mut_ptr().wrapping_add(1),
        );
        assert!(eligible(&args));
        // CPU emulation has one block, so this also crosses matrix boundaries
        // while reusing the same shared scratch and logical work item state.
        unsafe { clumsy_gemm_alu_shared64_fma_f32::TYPED.dispatch(args) };
        assert_eq!((output[0], output[count + 1]), (31., 31.));
        for first in 0..batches[0] {
            for second in 0..batches[1] {
                let a_batch = (first % left_batches[0]) * left_batches[1] + second % left_batches[1];
                let b_batch = (first % right_batches[0]) * right_batches[1] + second % right_batches[1];
                for row in 0..m {
                    for col in 0..n {
                        let expected = (0..k)
                            .map(|p| f64::from(left_value(a_batch, row, p)) * f64::from(right_value(b_batch, p, col)))
                            .sum::<f64>() as f32;
                        let index = ((first * batches[1] + second) * m + row) * n + col;
                        assert_eq!(
                            output[1 + index],
                            expected,
                            "batch={first}/{second} row={row} col={col}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn planner_counts_batches_and_preserves_resource_and_layout_rejection() {
    let gpu = Gpu {
        backend: Backend::Cuda,
        compute_capability: (8, 9),
        compute_unit_count: 76,
        multiprocessor_count: 76,
        subgroup_size: 32,
        max_work_items_per_workgroup: 1024,
        max_workgroup_size: [1024, 1024, 64],
        max_grid_dim: [3, 65535, 65535],
        max_work_items_per_multiprocessor: 1536,
        max_workgroups_per_multiprocessor: 24,
        registers_per_workgroup: 65536,
        registers_per_multiprocessor: 65536,
        shared_bytes_per_multiprocessor: 102400,
        shared_bytes_per_workgroup: 49152,
        shared_bytes_per_workgroup_optin: 101376,
        l2_bytes: 0,
    };
    let resources = KernelResources {
        max_work_items_per_workgroup: 256,
        registers_per_work_item: 32,
        static_shared_bytes: 16384,
        local_bytes: 0,
        max_dynamic_shared_bytes: 0,
    };
    let mut args = WideMatmulArgs {
        lhs: Global::new(core::ptr::null()),
        rhs: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        axes: Global::new(core::ptr::null()),
        len: 2 * 42 * 4096,
        m: 42,
        n: 4096,
        k: 12288,
        lhs_strides: [12288, 1],
        rhs_strides: [4096, 1],
        batch_rank: 1,
    };
    let plan = |args: &WideMatmulArgs<f32>, function: &KernelResources| {
        clumsy_gemm_alu_shared64_fma_f32::TYPED.plan(args, &(), &LaunchContext { gpu: &gpu, function })
    };
    let LaunchDecision::Run(selected) = plan(&args, &resources).unwrap() else {
        panic!("batch skipped")
    };
    assert_eq!(selected.work_items, 128 * 256);
    assert_eq!(selected.config.workgroup_size, [256, 1, 1]);
    assert_eq!(selected.config.workgroup_count, [3, 1, 1]);
    let limited = KernelResources {
        max_work_items_per_workgroup: 128,
        ..resources
    };
    assert!(matches!(plan(&args, &limited), Err(LaunchError::InvalidGeometry(_))));
    args.lhs_strides[0] += 1;
    assert!(!eligible(&args));
    args.lhs_strides[0] -= 1;
    args.rhs_strides = [1, args.k];
    assert_eq!(plan(&args, &resources), Ok(LaunchDecision::Run(selected)));
    args.rhs_strides = [1, args.k + 1];
    assert!(!eligible(&args));
    args.rhs_strides = [args.n, 1];
    args.len += 1;
    assert!(matches!(plan(&args, &resources), Err(LaunchError::InvalidWork(_))));
    args.len -= 1;
    args.batch_rank = 0;
    assert!(matches!(plan(&args, &resources), Err(LaunchError::InvalidWork(_))));
    args.batch_rank = 1;
    args.m = 1;
    args.n = 32;
    args.k = 32;
    args.lhs_strides = [32, 1];
    args.rhs_strides = [32, 1];
    args.len = u64::MAX / 32 * 32;
    assert_eq!(plan(&args, &resources), Err(LaunchError::ArithmeticOverflow));
    args.len = 32;
    args.k = 0;
    assert!(matches!(plan(&args, &resources), Err(LaunchError::InvalidWork(_))));
    args.len = 0;
    args.m = 0;
    args.n = 0;
    assert_eq!(plan(&args, &resources), Ok(LaunchDecision::Skip));
    // An empty direct CPU invocation must not inspect dimensions or metadata.
    unsafe { clumsy_gemm_alu_shared64_fma_f32::TYPED.dispatch(args) };
}
