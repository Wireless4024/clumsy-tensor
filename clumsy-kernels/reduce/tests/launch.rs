#![cfg(feature = "alloc")]
use clumsy_compute::{
    DynLayout,
    LayoutError,
    launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
        LaunchError,
    },
    memory::Global,
    ops::NumericalPolicy,
};
use clumsy_kernels_reduce::{
    ExtremeError,
    PreparedReduce,
    arguments::{
        ColumnSumArgs,
        ExtremeArgs,
        ExtremeEntry,
        ExtremeWidth,
        FullSumArgs,
        ReduceKernel,
        RowArgs,
        RowKernel,
        ScanArgs,
    },
    scan::{
        ScanDirection,
        ScanPlan,
    },
};

fn gpu() -> Gpu {
    Gpu {
        backend: Backend::Cuda,
        compute_capability: (8, 9),
        compute_unit_count: 76,
        multiprocessor_count: 76,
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
        shared_bytes_per_workgroup_optin: 101376,
        l2_bytes: 0,
    }
}
fn resources() -> KernelResources {
    KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 0,
        static_shared_bytes: 0,
        local_bytes: 0,
        max_dynamic_shared_bytes: 98304,
    }
}

#[test]
fn shader_row_admission_counts_invocations_without_reading_pointers() {
    let mut sum = PreparedReduce::new(&DynLayout::contiguous(&[9, 5, 8]).unwrap(), &[1, 5, 1])
        .unwrap()
        .bind::<f32>(core::ptr::null(), core::ptr::null_mut())
        .with_metadata(core::ptr::null());
    let admit = f32::KERNEL.admission().unwrap();
    assert_eq!(admit(&sum), Ok(5 * 32));
    sum.kept_rank = sum.rank + 1;
    assert!(admit(&sum).is_err());

    let packet = |cols| RowArgs::<f32> {
        source: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        rows: 17,
        cols,
    };
    // With two rows per logical group through width 128, then one.
    for (cols, work) in [
        (0, 0),
        (8, 128),
        (113, 3 * 128),
        (129, 5 * 128),
        (2049, 17 * 1024),
        (9217, 17 * 1024),
    ] {
        let admit = f32::softmax(cols).admission().unwrap();
        assert_eq!(admit(&packet(cols as u64)), Ok(work), "cols={cols}");
    }
    for cols in [128, 3072] {
        assert!(f32::softmax(cols).admission().unwrap()(&packet(cols as u64 + 1)).is_err());
    }
}

#[test]
fn shader_normalization_adjoints_count_output_rows_or_columns() {
    use clumsy_kernels_reduce::backward::{
        NormGradArgs,
        RowBackwardKernel,
    };
    let mut packet = NormGradArgs::<f64> {
        source: Global::new(core::ptr::null()),
        weight: Global::new(core::ptr::null()),
        grad: Global::new(core::ptr::null()),
        stats: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        rows: 7,
        cols: 513,
    };
    let input = f64::RMS_INPUT.admission().unwrap();
    let weight = f64::NORM_WEIGHT.admission().unwrap();
    assert_eq!(input(&packet), Ok(7 * 32));
    assert_eq!(weight(&packet), Ok(513 * 32));
    packet.rows = 1 << 22;
    assert!(input(&packet).is_err());
    assert!(weight(&packet).is_err());
}

#[test]
fn layernorm_shader_admission_follows_the_bound_row_plan() {
    use clumsy_kernels_reduce::LayerNormPlan;
    let vector = f32::LAYERNORM_VECTOR.unwrap();
    for (cols, offset) in [(32, 0), (32, 1), (33, 0), (0, 0)] {
        // Stand-ins only: the last affine parameter can independently
        // disqualify vector loads, even when the row width is a multiple of four.
        let input = core::ptr::without_provenance::<f32>(16);
        let passes = LayerNormPlan::new(3, cols).unwrap().bind_statistics(
            input,
            input,
            input.wrapping_add(offset),
            core::ptr::without_provenance_mut(1024),
            [
                core::ptr::without_provenance_mut(2048),
                core::ptr::without_provenance_mut(4096),
            ],
            1e-6,
        );
        let (entry, args) = passes.first();
        let work = entry.admission().unwrap()(args).unwrap();
        if cols == 0 {
            assert_eq!(work, 0);
        } else if cols == 32 && offset == 0 {
            assert_eq!(work, 3 * 128);
            assert!(passes.second().is_none());
        } else {
            let (affine, packet) = passes.second().unwrap();
            assert_eq!(work, 3 * 512);
            assert_eq!(affine.admission().unwrap()(packet), Ok(3 * 256));
            assert!(vector.admission().unwrap()(packet).is_err());
        }
    }
}

#[test]
fn bf16_softmax_covers_admitted_rows_beyond_its_grid_limit() {
    use clumsy_kernels_reduce::backward::bf16::rows::{
        SoftmaxArgs,
        clumsy_softmax_backward_bf16,
    };

    let function = resources();
    let (rows, cols) = (262141, 128);
    let args = SoftmaxArgs {
        values: Global::new(core::ptr::null()),
        grad: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        rows,
        cols,
    };
    for subgroup_size in [32, 64] {
        let facts = Gpu { subgroup_size, ..gpu() };
        let layout = DynLayout::contiguous(&[rows as usize, cols as usize]).unwrap();
        let admitted = PreparedReduce::new(&layout, &[rows as usize, 1]).unwrap();
        assert!(admitted.column_sum_plan::<f32>(&facts).unwrap().is_subgroup_input());
        let LaunchDecision::Run(plan) = clumsy_softmax_backward_bf16::TYPED
            .plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &function,
                },
            )
            .unwrap()
        else {
            panic!("nonempty admitted rows")
        };
        assert_eq!(plan.config.workgroup_count, [facts.max_grid(0, 128), 1, 1]);
        assert_eq!(plan.work_items, rows * cols);
    }
}

#[test]
fn column_selector_preserves_ordinary_launch_validation() {
    let function = resources();
    let eligible = PreparedReduce::new(&DynLayout::contiguous(&[128, 128]).unwrap(), &[1, 128]).unwrap();
    for subgroup_size in [32, 64] {
        let facts = Gpu { subgroup_size, ..gpu() };
        assert!(eligible.column_sum_plan::<f32>(&facts).is_some());
    }
    let fallback = |dims: &[usize], target: &[usize], facts: &Gpu| {
        let recipe = PreparedReduce::new(&DynLayout::contiguous(dims).unwrap(), target).unwrap();
        assert!(recipe.column_sum_plan::<f32>(facts).is_none());
        f32::KERNEL.plan(
            &recipe.bind(core::ptr::null(), core::ptr::null_mut()),
            &(),
            &LaunchContext {
                gpu: facts,
                function: &function,
            },
        )
    };
    assert!(matches!(
        fallback(&[16, 128], &[1, 128], &gpu()),
        Ok(LaunchDecision::Run(_))
    ));
    let constrained = Gpu {
        max_grid_dim: [65535, 65535, 1],
        ..gpu()
    };
    assert!(matches!(
        fallback(&[2, 128, 128], &[2, 1, 128], &constrained),
        Ok(LaunchDecision::Run(_))
    ));
    let unsupported = Gpu {
        subgroup_size: 16,
        ..gpu()
    };
    assert!(matches!(
        fallback(&[128, 128], &[1, 128], &unsupported),
        Err(LaunchError::InvalidGeometry(_))
    ));
    assert!(matches!(
        fallback(&[0, 128, 128], &[0, 1, 128], &unsupported),
        Ok(LaunchDecision::Skip)
    ));
    // An empty reduction still needs a launch when it must fill nonempty output.
    assert!(matches!(
        fallback(&[0, 128], &[1, 128], &unsupported),
        Err(LaunchError::InvalidGeometry(_))
    ));
    assert!(matches!(
        fallback(&[0, 128], &[1, 128], &gpu()),
        Ok(LaunchDecision::Run(_))
    ));
}

#[test]
fn scan_tall_rows_keep_the_narrow_lane_partition() {
    use clumsy_kernels_reduce::{
        arguments::RowArgs,
        scan::clumsy_cumsum_rows_f32,
    };

    let function = resources();
    let entry = clumsy_cumsum_rows_f32::TYPED;
    for (rows, cols, groups) in [
        (512, 1, 16),
        (513, 1, 17),
        (4096, 8, 128),
        (4097, 8, 129),
        (65536, 8, 2048),
        (32768, 33, 1024),
        (32769, 33, 1025),
        (17, 33, 2),
        (1, 8192, 1),
    ] {
        let args = RowArgs::<f32> {
            source: Global::new(core::ptr::null()),
            output: Global::new_mut(core::ptr::null_mut()),
            rows,
            cols,
        };
        let facts = gpu();
        let LaunchDecision::Run(plan) = entry
            .plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &function,
                },
            )
            .unwrap()
        else {
            panic!("nonempty scan")
        };
        assert_eq!(plan.config.workgroup_size, [512, 1, 1]);
        assert_eq!(plan.config.workgroup_count, [groups, 1, 1]);
        assert_eq!(plan.work_items, rows * cols);
        assert_eq!(entry.admission().unwrap()(&args), Ok(u64::from(groups) * 512));

        let capped = Gpu {
            max_grid_dim: [1; 3],
            ..facts
        };
        let LaunchDecision::Run(plan) = entry
            .plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &capped,
                    function: &function,
                },
            )
            .unwrap()
        else {
            panic!("nonempty capped scan")
        };
        assert_eq!(plan.config.workgroup_count, [1, 1, 1]);
        assert_eq!(plan.work_items, rows * cols);
    }
    let facts = gpu();
    for (rows, cols) in [(0, 8), (512, 0)] {
        let args = RowArgs::<f32> {
            source: Global::new(core::ptr::null()),
            output: Global::new_mut(core::ptr::null_mut()),
            rows,
            cols,
        };
        assert_eq!(
            entry.plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &function
                }
            ),
            Ok(LaunchDecision::Skip)
        );
    }
}

#[test]
fn short_split_columns_initialize_every_planned_partition() {
    let input = vec![1f32; 128 * 129];
    let mut partials = [-1.; 5 * 2 * 32];
    let mut output = [-1.; 129];
    let packet = ColumnSumArgs {
        source: Global::new(input.as_ptr()),
        output: Global::new_mut(partials.as_mut_ptr()),
        columns: 129,
        rows: 128,
        column_stride: 1,
        row_stride: 129,
        batches: 1,
        batch_stride: 0,
        parts: 2,
        height: 16,
        output_vec: 1,
        reduce_x: 0,
        final_pass: 0,
        reserved: [0; _],
    };
    let context = LaunchContext {
        gpu: &gpu(),
        function: &resources(),
    };
    let Ok(LaunchDecision::Run(plan)) = f32::COLUMN_SUM.plan(&packet, &(), &context) else {
        panic!("expected a split column launch");
    };
    assert_eq!(plan.config.workgroup_count, [5, 2, 1]);
    // SAFETY: dense input, padded partitions and final columns have disjoint storage.
    unsafe { f32::COLUMN_SUM.dispatch(packet) };
    for (i, value) in partials.iter().enumerate() {
        let column = i / 64 * 32 + i % 32;
        assert_eq!(*value, if column < 129 { 64. } else { 0. });
    }
    // SAFETY: all partials (including both tails) were initialized above.
    unsafe {
        f32::COLUMN_SUM.dispatch(ColumnSumArgs {
            source: Global::new(partials.as_ptr()),
            output: Global::new_mut(output.as_mut_ptr()),
            final_pass: 1,
            ..packet
        });
    }
    assert_eq!(output, [128.; 129]);
}

#[test]
fn sum_plans_separate_packets_from_device_fit() {
    let mut full = FullSumArgs::<f32> {
        source: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        axes: Global::new(core::ptr::null()),
        len: 1024,
        rank: 0,
        parts: 2,
        work_items: 256,
        vectorize: 0,
        final_pass: 0,
        reserved: 0,
    };
    let mut column = ColumnSumArgs::<f32> {
        source: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        columns: 64,
        rows: 128,
        column_stride: 1,
        row_stride: 64,
        batches: 1,
        batch_stride: 8192,
        parts: 1,
        height: 16,
        output_vec: 1,
        reduce_x: 0,
        final_pass: 0,
        reserved: [0; _],
    };
    let unsupported = Gpu {
        subgroup_size: 16,
        ..gpu()
    };
    for (facts, fits) in [(gpu(), true), (unsupported, false)] {
        for result in [
            f32::FULL_SUM.plan(
                &full,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources(),
                },
            ),
            f32::COLUMN_SUM.plan(
                &column,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources(),
                },
            ),
        ] {
            if fits {
                assert!(matches!(result, Ok(LaunchDecision::Run(_))), "{result:?}");
            } else {
                assert!(matches!(result, Err(LaunchError::InvalidGeometry(_))), "{result:?}");
            }
        }
    }
    for (work_items, vectorize) in [(1, 0), (2, 0), (1, 1), (2, 1), (4, 1)] {
        let args = FullSumArgs {
            work_items,
            vectorize,
            ..full
        };
        let result = f32::FULL_SUM.plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &resources(),
            },
        );
        assert_eq!(result.is_ok(), vectorize == 0 || work_items >= 4, "{result:?}");
    }
    full.final_pass = 2;
    column.output_vec = 0;
    for facts in [gpu(), unsupported] {
        for result in [
            f32::FULL_SUM.plan(
                &full,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources(),
                },
            ),
            f32::COLUMN_SUM.plan(
                &column,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources(),
                },
            ),
        ] {
            assert!(matches!(result, Err(LaunchError::InvalidWork(_))), "{result:?}");
        }
    }
}

#[test]
fn shader_extrema_use_one_pass_with_the_exported_tile_width() {
    for (shape, target) in [([1, 200_003], [1, 1]), ([33, 8], [1, 8]), ([5, 9], [5, 1])] {
        let layout = DynLayout::contiguous(&shape).unwrap();
        let prepared = PreparedReduce::new(&layout, &target).unwrap();
        for index in [false, true] {
            let plan = prepared.shader_extreme_plan::<f32>(index).unwrap();
            assert_eq!(plan.scratch_bytes(), 0);
            let passes = plan.bind(
                core::ptr::null(),
                core::ptr::null_mut(),
                plan.metadata().as_ptr(),
                core::ptr::null_mut(),
                true,
                true,
            );
            assert!(passes.second().is_none());
            let (kernel, mut args) = *passes.first();
            assert_eq!(kernel.name(), plan.kernel(true, true).name());
            let admit = kernel.admission().unwrap();
            assert_eq!(admit(&args).unwrap(), u64::from(args.groups) * 512);
            args.parts = 2;
            assert!(admit(&args).is_err());
            args.parts = 1;
            args.reduced_len = 1 << 31;
            assert!(admit(&args).is_err());
        }
    }
}

#[test]
fn extrema_plans_keep_packet_errors_fatal() {
    let mut args = ExtremeArgs::<f32> {
        source: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        partials: Global::new_mut(core::ptr::null_mut()),
        axes: Global::new(core::ptr::null()),
        len: 1,
        reduced_len: 256,
        rank: 1,
        reduced_rank: 1,
        workgroup_size_x: 128,
        workgroup_size_y: 1,
        groups: 1,
        parts: 1,
        reduce_x: 1,
        reduce_y: 0,
        input_vec: 0,
        output_vec: 1,
        final_pass: 0,
        reserved: 0,
    };
    let value = ExtremeEntry::Value {
        maximum: true,
        width: ExtremeWidth::V1,
    }
    .kernel::<f32>();
    let simple = ExtremeEntry::SimpleIndex {
        maximum: true,
        strict: false,
    }
    .kernel::<f32>();
    for entry in [value, simple] {
        assert!(matches!(
            entry.plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &resources()
                }
            ),
            Ok(LaunchDecision::Run(_))
        ));
    }
    let unsupported = Gpu {
        subgroup_size: 16,
        ..gpu()
    };
    assert!(matches!(
        value.plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &unsupported,
                function: &resources()
            }
        ),
        Err(LaunchError::InvalidGeometry(_))
    ));
    args.parts = 0;
    for facts in [gpu(), unsupported] {
        for entry in [value, simple] {
            assert!(matches!(
                entry.plan(
                    &args,
                    &(),
                    &LaunchContext {
                        gpu: &facts,
                        function: &resources()
                    }
                ),
                Err(LaunchError::InvalidWork(_))
            ));
        }
    }
}

#[test]
fn extreme_preparation_preserves_layout_errors_and_empty_work() {
    use std::error::Error as _;
    let unsupported = Gpu {
        subgroup_size: 16,
        ..gpu()
    };
    let prepared = PreparedReduce::new(&DynLayout::contiguous(&[256]).unwrap(), &[]).unwrap();
    let error = prepared.extreme_plan::<f32>(Some(&unsupported), false).err().unwrap();
    assert!(matches!(&error, ExtremeError::Launch(LaunchError::InvalidGeometry(_))));
    assert!(matches!(
        error.source().unwrap().downcast_ref::<LaunchError>(),
        Some(LaunchError::InvalidGeometry(_))
    ));
    for facts in [
        gpu(),
        Gpu {
            backend: Backend::Hip,
            subgroup_size: 64,
            ..gpu()
        },
    ] {
        assert!(prepared.extreme_plan::<f32>(Some(&facts), false).is_ok());
    }
    let empty = PreparedReduce::new(&DynLayout::contiguous(&[0]).unwrap(), &[]).unwrap();
    assert!(empty.extreme_plan::<f32>(Some(&unsupported), false).is_ok());
    #[cfg(target_pointer_width = "64")]
    {
        let too_wide = PreparedReduce::new(&DynLayout::contiguous(&[u32::MAX as usize + 2]).unwrap(), &[]).unwrap();
        let error = too_wide.extreme_plan::<f32>(Some(&gpu()), true).err().unwrap();
        assert_eq!(error, ExtremeError::Layout(LayoutError::ArithmeticOverflow));
        assert_eq!(
            error.source().unwrap().downcast_ref::<LayoutError>(),
            Some(&LayoutError::ArithmeticOverflow)
        );
    }
}

#[test]
fn wide_scan_plan_bounds_contiguous_partitions() {
    for (rows, cols) in [(0, 16384), (2, 16384), (1, 0), (1, 10240)] {
        assert!(ScanPlan::new(rows, cols, None).is_none());
    }
    if !matches!(NumericalPolicy::default(), NumericalPolicy::Fast) {
        assert!(ScanPlan::new(1, 10241, None).is_none());
        return;
    }
    assert!(ScanPlan::new(1, 10241, None).is_some());

    let cases: [(Gpu, usize, u32, u64); 5] = [
        // Occupancy units differ from work-distribution units intentionally.
        (
            Gpu {
                compute_unit_count: 99,
                multiprocessor_count: 2,
                max_work_items_per_multiprocessor: 1536,
                ..gpu()
            },
            12 * 2048,
            6,
            4096,
        ),
        (
            Gpu {
                compute_unit_count: 99,
                multiprocessor_count: 2,
                max_work_items_per_multiprocessor: 2048,
                ..gpu()
            },
            6 * 2048 + 1,
            4,
            4096,
        ),
        (
            Gpu {
                multiprocessor_count: 2,
                max_work_items_per_multiprocessor: 1536,
                max_workgroups_per_multiprocessor: 1,
                ..gpu()
            },
            12 * 2048,
            2,
            12288,
        ),
        (
            Gpu {
                max_grid_dim: [3, 65535, 65535],
                ..gpu()
            },
            12 * 2048,
            3,
            8192,
        ),
        (
            Gpu {
                multiprocessor_count: 1024,
                max_work_items_per_multiprocessor: 1536,
                ..gpu()
            },
            1024 * 2048,
            512,
            4096,
        ),
    ];
    for (facts, cols, expected_parts, expected_part_cols) in cases {
        let plan = ScanPlan::new(1, cols, Some(&facts)).unwrap();
        let passes = plan.bind(
            core::ptr::null(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            ScanDirection::Forward,
        );
        let args = passes.first().1;
        assert_eq!(
            (args.cols, args.parts, args.part_cols),
            (cols as u64, expected_parts, expected_part_cols)
        );
        assert_eq!(plan.scratch_len(), expected_parts as usize);
        assert_eq!(plan.scratch_bytes(), expected_parts as usize * size_of::<f32>());
        assert_eq!(args.reserved, 0);
        assert_eq!(passes.first().0.name(), "clumsy_cumsum_part_totals_f32");
        assert_eq!(passes.second().unwrap().0.name(), "clumsy_cumsum_parts_f32");
        assert!(u64::from(args.parts - 1) * args.part_cols < args.cols);
        assert!(u64::from(args.parts) * args.part_cols >= args.cols);
    }
    assert_eq!(ScanPlan::new(1, 1024 * 2048, None).unwrap().scratch_len(), 512);
    for facts in [
        Gpu {
            multiprocessor_count: 1,
            max_work_items_per_multiprocessor: 512,
            ..gpu()
        },
        Gpu {
            max_grid_dim: [1; 3],
            ..gpu()
        },
        Gpu {
            max_work_items_per_workgroup: 256,
            ..gpu()
        },
        Gpu {
            subgroup_size: 16,
            ..gpu()
        },
    ] {
        assert!(ScanPlan::new(1, 65536, Some(&facts)).is_none());
    }
}

#[test]
fn wide_scan_entries_validate_bound_geometry_and_resources() {
    if !matches!(NumericalPolicy::default(), NumericalPolicy::Fast) {
        return;
    }
    let facts = gpu();
    let function = resources();
    let plan = ScanPlan::new(1, 65537, Some(&facts)).unwrap();
    let passes = plan.bind(
        core::ptr::null(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        ScanDirection::Forward,
    );
    let context = LaunchContext {
        gpu: &facts,
        function: &function,
    };
    let smaller_grid = Gpu {
        max_grid_dim: [1; 3],
        ..gpu()
    };
    let smaller_function = KernelResources {
        max_work_items_per_workgroup: 256,
        ..resources()
    };
    for (entry, args) in passes {
        let LaunchDecision::Run(launch) = entry.plan(&args, &(), &context).unwrap() else {
            panic!("nonempty partitioned scan");
        };
        assert_eq!(launch.config.workgroup_size, [512, 1, 1]);
        assert_eq!(launch.config.workgroup_count, [args.parts, 1, 1]);
        assert_eq!(launch.work_items, args.cols);
        // Kernels use each_grid_workgroup: binding for one GPU and later presenting
        // a smaller grid must fail, not silently omit partitions.
        assert!(
            entry
                .plan(
                    &args,
                    &(),
                    &LaunchContext {
                        gpu: &smaller_grid,
                        function: &function,
                    }
                )
                .is_err()
        );
        assert!(
            entry
                .plan(
                    &args,
                    &(),
                    &LaunchContext {
                        gpu: &facts,
                        function: &smaller_function,
                    }
                )
                .is_err()
        );
        for bad in [
            ScanArgs { part_cols: 0, ..args },
            ScanArgs {
                part_cols: 2049,
                ..args
            },
            ScanArgs { parts: 513, ..args },
            ScanArgs {
                parts: args.parts + 1,
                ..args
            },
        ] {
            assert!(matches!(
                entry.plan(&bad, &(), &context),
                Err(LaunchError::InvalidWork(_))
            ));
        }
    }
}
