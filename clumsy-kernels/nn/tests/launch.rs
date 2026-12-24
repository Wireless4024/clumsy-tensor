use clumsy_compute::{
    BF16,
    encoding::{
        Fp8BlockLayout,
        Fp8Grid,
        QuantizedFormat,
    },
    launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
        LaunchError,
    },
    memory::Global,
    nn::fp8::Fp8ScaleLayout,
};
use clumsy_kernels_nn::{
    arguments::WideMatmulArgs,
    fp8::{
        self,
        Fp8MatmulArgs,
    },
    matmul::direct,
    paged::flash::{
        self,
        CombineArgs,
        Element,
        FlashArgs,
    },
    quantized::{
        QuantizedMatmulArgs,
        QuantizedMatmulKernel,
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

#[test]
#[cfg(feature = "ggml")]
fn q8_append_plans_complete_subgroups_and_checks_lane_count_overflow() {
    use clumsy_kernels_nn::paged::q8::{
        AppendArgs,
        clumsy_q8_kv_append,
    };
    let mut args = AppendArgs {
        input: [Global::new(core::ptr::null()); 2],
        cache: [Global::new_mut(core::ptr::null_mut()); 2],
        slots: Global::new(core::ptr::null()),
        strides: [[0; 3]; 2],
        tokens: 1,
        heads: 1,
        dim: 65,
    };
    let entry = clumsy_q8_kv_append::TYPED;
    let function = resources();
    for lanes in [32, 64] {
        let gpu = Gpu {
            subgroup_size: lanes,
            ..gpu()
        };
        let LaunchDecision::Run(plan) = entry
            .plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &gpu,
                    function: &function,
                },
            )
            .unwrap()
        else {
            panic!("nonempty append skipped");
        };
        assert_eq!(plan.work_items, 3 * 8);
        assert!(plan.config.workgroup_size[0].is_multiple_of(lanes));
        let limited = KernelResources {
            max_work_items_per_workgroup: lanes - 1,
            ..function
        };
        assert!(matches!(
            entry.plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &gpu,
                    function: &limited
                }
            ),
            Err(LaunchError::InvalidGeometry(_))
        ));
    }
    args.tokens = u32::MAX;
    args.heads = u32::MAX;
    args.dim = 512;
    assert_eq!(
        entry.plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &function
            }
        ),
        Err(LaunchError::ArithmeticOverflow)
    );
    args.tokens = 0;
    assert_eq!(
        entry.plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &function
            }
        ),
        Ok(LaunchDecision::Skip)
    );
}

#[test]
fn turboquant_rotations_keep_complete_matrix_blocks_and_scalar_fallbacks() {
    use clumsy_compute::ops::NumericalPolicy;
    use clumsy_kernels_nn::paged::turboquant::{
        TransformArgs,
        clumsy_turboquant_query,
        clumsy_turboquant_query_tiled,
        prefer_tiled_transform,
    };

    let entry = clumsy_turboquant_query_tiled::TYPED;
    let mut args = TransformArgs {
        input: Global::new(core::ptr::null()),
        rotation: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        strides: [2048, 128, 1],
        len: 2048,
        heads: 16,
        dim: 128,
    };
    let facts = gpu();
    let function = resources();
    let plan = |args: &TransformArgs<BF16, f32>, gpu: &Gpu, function: &KernelResources| {
        entry.plan(args, &(), &LaunchContext { gpu, function })
    };
    let LaunchDecision::Run(selected) = plan(&args, &facts, &function).unwrap() else {
        panic!("nonempty rotation was skipped");
    };
    assert_eq!(selected.config.workgroup_size, [128, 1, 1]);
    assert_eq!(selected.config.workgroup_count, [2, 1, 1]);
    let limited = KernelResources {
        max_work_items_per_workgroup: 64,
        ..function
    };
    assert!(matches!(
        plan(&args, &facts, &limited),
        Err(LaunchError::InvalidGeometry(_))
    ));
    args.len = 1;
    let LaunchDecision::Run(small) = plan(&args, &facts, &function).unwrap() else {
        panic!("prefix rotation was skipped");
    };
    assert_eq!(small.config.workgroup_size, [128, 1, 1]);
    args.len = 2048;
    assert!(!prefer_tiled_transform(args.len, args.dim, &facts));
    let row_tiles = u64::from(facts.compute_unit_count).div_ceil(2);
    assert!(!prefer_tiled_transform((row_tiles - 1) * 64 * 128, 128, &facts));
    assert_eq!(
        prefer_tiled_transform(row_tiles * 64 * 128, 128, &facts),
        matches!(NumericalPolicy::default(), NumericalPolicy::Fast)
    );
    assert!(!prefer_tiled_transform(1 << 20, 0, &facts));
    assert!(!prefer_tiled_transform(1 << 20, 1, &facts));
    let older = Gpu {
        compute_capability: (7, 5),
        ..facts
    };
    assert!(matches!(
        plan(&args, &older, &function),
        Err(LaunchError::InvalidGeometry(_))
    ));
    assert!(!prefer_tiled_transform(1 << 20, 128, &older));
    let LaunchDecision::Run(scalar) = clumsy_turboquant_query::TYPED
        .plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &older,
                function: &function,
            },
        )
        .unwrap()
    else {
        panic!("scalar rotation was skipped");
    };
    assert_eq!(scalar.config.workgroup_size, [256, 1, 1]);
    assert_eq!(scalar.config.workgroup_count, [8, 1, 1]);
    args.dim = 0;
    assert!(matches!(
        plan(&args, &facts, &function),
        Err(LaunchError::InvalidWork(_))
    ));
    args.heads = 0;
    args.len = 0;
    assert_eq!(plan(&args, &facts, &function), Ok(LaunchDecision::Skip));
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
fn triangular_plans_band_parallelism_and_checks_workspace_limits() {
    use clumsy_kernels_nn::triangular::{
        SolveLowerUnitArgs,
        clumsy_solve_lower_unit_f32,
    };

    let entry = clumsy_solve_lower_unit_f32::TYPED;
    let mut args = SolveLowerUnitArgs {
        a: Global::new(core::ptr::null()),
        b: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        batches: 1,
        rows: 48,
        cols: 65,
    };
    let mut facts = gpu();
    let function = resources();
    let plan = |args: &SolveLowerUnitArgs, facts: &Gpu, function: &KernelResources| {
        entry.plan(args, &(), &LaunchContext { gpu: facts, function })
    };

    // Nine fine bands exceed eight distribution units. At nine units, the
    // finer layout exposes more independent work without changing the packet.
    facts.compute_unit_count = 8;
    let LaunchDecision::Run(wide) = plan(&args, &facts, &function).unwrap() else {
        panic!("nonempty solve")
    };
    assert_eq!(wide.config.workgroup_size, [128, 1, 1]);
    assert_eq!(wide.config.workgroup_count, [3, 1, 1]);
    facts.compute_unit_count = 9;
    let LaunchDecision::Run(fine) = plan(&args, &facts, &function).unwrap() else {
        panic!("nonempty solve")
    };
    assert_eq!(fine.config.workgroup_size, [256, 1, 1]);
    assert_eq!(fine.config.workgroup_count, [9, 1, 1]);
    assert!(fine.config.dynamic_shared_bytes < wide.config.dynamic_shared_bytes);

    // The selector uses distribution units, independently of occupancy units.
    facts.multiprocessor_count = 1;
    assert_eq!(plan(&args, &facts, &function), Ok(LaunchDecision::Run(fine)));
    facts.max_grid_dim[0] = 2;
    let LaunchDecision::Run(capped) = plan(&args, &facts, &function).unwrap() else {
        panic!("nonempty solve")
    };
    assert_eq!(capped.config.workgroup_count, [2, 1, 1]);
    assert_eq!(capped.work_items, fine.work_items);
    assert_eq!(capped.config.workgroup_size, fine.config.workgroup_size);
    facts.max_grid_dim[0] = 65535;

    let limited_workgroup = KernelResources {
        max_work_items_per_workgroup: 128,
        ..function
    };
    assert_eq!(plan(&args, &facts, &limited_workgroup), Ok(LaunchDecision::Run(wide)));
    args.rows = 8;
    let LaunchDecision::Run(diagonal) = plan(&args, &facts, &function).unwrap() else {
        panic!("nonempty solve")
    };
    assert_eq!(diagonal.config.workgroup_size, [128, 1, 1]);
    for (rows, workgroup_size) in [(39, 128), (40, 256)] {
        args.rows = rows;
        let LaunchDecision::Run(boundary) = plan(&args, &facts, &function).unwrap() else {
            panic!("nonempty solve")
        };
        assert_eq!(boundary.config.workgroup_size, [workgroup_size, 1, 1]);
    }

    args.rows = 256;
    facts.compute_unit_count = 1;
    let LaunchDecision::Run(boundary) = plan(&args, &facts, &function).unwrap() else {
        panic!("nonempty solve")
    };
    assert_eq!(boundary.config.workgroup_size, [128, 1, 1]);
    let required = boundary.config.dynamic_shared_bytes;
    assert!(required > 0 && required <= facts.shared_bytes_per_workgroup);
    let exact_capacity = KernelResources {
        max_dynamic_shared_bytes: required,
        ..function
    };
    assert_eq!(plan(&args, &facts, &exact_capacity), Ok(LaunchDecision::Run(boundary)));
    let insufficient = KernelResources {
        max_dynamic_shared_bytes: required - 1,
        ..function
    };
    assert!(plan(&args, &facts, &insufficient).is_err());
    args.rows = 257;
    let no_shared = KernelResources {
        max_dynamic_shared_bytes: 0,
        ..function
    };
    let LaunchDecision::Run(scalar) = plan(&args, &facts, &no_shared).unwrap() else {
        panic!("nonempty solve")
    };
    assert_eq!(scalar.config.dynamic_shared_bytes, 0);
    assert_eq!(scalar.work_items, args.batches * args.cols);

    for (batches, rows, cols) in [(u64::MAX, 17, 65), (u64::MAX, 257, 2), (u64::MAX / 128 + 1, 17, 1)] {
        args.batches = batches;
        args.rows = rows;
        args.cols = cols;
        assert_eq!(plan(&args, &facts, &function), Err(LaunchError::ArithmeticOverflow));
    }
    let unusable = KernelResources {
        max_work_items_per_workgroup: 0,
        max_dynamic_shared_bytes: 0,
        ..function
    };
    for (batches, rows, cols) in [
        (0, u64::MAX, u64::MAX),
        (u64::MAX, 0, u64::MAX),
        (u64::MAX, u64::MAX, 0),
    ] {
        args.batches = batches;
        args.rows = rows;
        args.cols = cols;
        assert_eq!(plan(&args, &facts, &unusable), Ok(LaunchDecision::Skip));
    }
}

#[test]
fn spectral_frames_use_independent_blocks_with_checked_limits() {
    use clumsy_compute::spectral::{
        self,
        WORKGROUP_SIZE,
    };
    use clumsy_kernels_nn::spectral::{
        TransformArgs,
        clumsy_rfft_stft_f32,
    };

    let (radices, stages) = spectral::factors(400).unwrap();
    let mut args = TransformArgs {
        source: Global::new(core::ptr::null()),
        window: Global::new(core::ptr::null()),
        twiddles: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        n_fft: 400,
        batches: 2,
        samples: 480_000,
        frames: 3001,
        hop: 160,
        padding: 200,
        source_strides: [480_000, 1],
        window_stride: 1,
        radices,
        stages: stages as u32,
        reflect: 1,
        windowed: 1,
    };
    let entry = clumsy_rfft_stft_f32::TYPED;
    let admit = entry.admission().unwrap();
    assert_eq!(admit(&args), Ok(6002 * WORKGROUP_SIZE as u64));
    let function = resources();
    let plan = |args: &TransformArgs, gpu: &Gpu, function: &KernelResources| {
        entry.plan(args, &(), &LaunchContext { gpu, function })
    };
    for backend in [Backend::Cuda, Backend::Hip] {
        let facts = Gpu {
            backend,
            max_grid_dim: [u32::MAX; 3],
            ..gpu()
        };
        let LaunchDecision::Run(full) = plan(&args, &facts, &function).unwrap() else {
            panic!("nonempty transform skipped");
        };
        assert_eq!(full.config.workgroup_count, [6002, 1, 1]);
        assert_eq!(full.config.workgroup_size, [WORKGROUP_SIZE as u32, 1, 1]);
        assert_eq!(full.config.dynamic_shared_bytes, 6400);
        assert_eq!(full.work_items, 6002 * WORKGROUP_SIZE as u64);

        let limited = Gpu {
            max_grid_dim: [7, 1, 1],
            ..facts
        };
        let LaunchDecision::Run(clamped) = plan(&args, &limited, &function).unwrap() else {
            panic!("clamped transform skipped");
        };
        assert_eq!(clamped.config.workgroup_count, [7, 1, 1]);
        assert_eq!(clamped.config.workgroup_size, full.config.workgroup_size);
        assert_eq!(clamped.config.dynamic_shared_bytes, full.config.dynamic_shared_bytes);

        args.frames = u64::from(u32::MAX) + 17;
        let LaunchDecision::Run(wide) = plan(&args, &facts, &function).unwrap() else {
            panic!("wide transform skipped");
        };
        let limit = match backend {
            Backend::Cuda => u32::MAX,
            Backend::Hip => u32::MAX / WORKGROUP_SIZE as u32,
        };
        assert_eq!(wide.config.workgroup_count, [limit, 1, 1]);
        args.frames = 3001;
    }

    let facts = gpu();
    for limited in [
        KernelResources {
            max_work_items_per_workgroup: WORKGROUP_SIZE as u32 - 1,
            ..function
        },
        KernelResources {
            max_dynamic_shared_bytes: 6399,
            ..function
        },
    ] {
        assert!(matches!(
            plan(&args, &facts, &limited),
            Err(LaunchError::InvalidGeometry(_))
        ));
    }
    args.batches = u64::MAX;
    assert_eq!(plan(&args, &facts, &function), Err(LaunchError::ArithmeticOverflow));
    args.batches = 1;
    args.frames = u64::MAX / WORKGROUP_SIZE as u64 + 1;
    assert_eq!(plan(&args, &facts, &function), Err(LaunchError::ArithmeticOverflow));
    args.frames = 0;
    assert_eq!(plan(&args, &facts, &function), Ok(LaunchDecision::Skip));
    assert_eq!(admit(&args), Ok(0));
    // Each packet field fits u32, but the last padded sample may not.
    args.frames = 2;
    args.samples = u64::from(u32::MAX);
    args.source_strides = [0, 0];
    args.hop = args.samples - (args.n_fft - 1);
    assert_eq!(admit(&args), Ok(2 * WORKGROUP_SIZE as u64));
    args.hop += 1;
    assert_eq!(admit(&args), Err(LaunchError::ArithmeticOverflow));
    args.hop = 0;
    assert!(matches!(
        plan(&args, &facts, &function),
        Err(LaunchError::InvalidWork(_))
    ));
    args.hop = 160;
    args.stages = 0;
    assert!(matches!(
        plan(&args, &facts, &function),
        Err(LaunchError::InvalidWork(_))
    ));
    args.stages = stages as u32;
    args.padding = args.samples;
    assert!(matches!(
        plan(&args, &facts, &function),
        Err(LaunchError::InvalidWork(_))
    ));
}

fn matrix<T>(m: u64, n: u64, k: u64) -> WideMatmulArgs<T> {
    WideMatmulArgs {
        lhs: Global::new(core::ptr::null()),
        rhs: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        len: m * n,
        m,
        n,
        k,
        lhs_strides: [k, 1],
        rhs_strides: [1, k],
        axes: Global::new(core::ptr::null()),
        batch_rank: 0,
    }
}

#[test]
fn attention_subgroup_rejection_is_geometry() {
    let args: FlashArgs = FlashArgs {
        query: Global::new(core::ptr::null()),
        key: Global::new(core::ptr::null()),
        value: Global::new(core::ptr::null()),
        tables: Global::new(core::ptr::null()),
        tiles: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        partial: Global::new_mut(core::ptr::null_mut()),
        lse: Global::new_mut(core::ptr::null_mut()),
        query_strides: [32, 32, 1],
        key_strides: [32, 32, 1],
        value_strides: [32, 32, 1],
        tokens: 37,
        tile_count: 37,
        heads: 1,
        kv_heads: 1,
        dim: 32,
        block_size: 32,
        max_len: 32,
        splits: 1,
        grouped: 0,
        scale: 1.,
        causal: 0,
        window: 0,
    };
    let combine = CombineArgs::<f32> {
        partial: Global::new(core::ptr::null()),
        lse: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        final_lse: Global::new_mut(core::ptr::null_mut()),
        rows: 16 * 37,
        dim: 32,
        splits: 2,
    };
    let forward = flash::clumsy_bf16_d32_n128::TYPED;
    let finish = <f32 as Element<Global<BF16>>>::combine(32, 2).unwrap();
    for subgroup_size in [16, 32, 64] {
        let facts = Gpu {
            backend: Backend::Hip,
            subgroup_size,
            compute_unit_count: 2,
            multiprocessor_count: 1,
            ..gpu()
        };
        for result in [
            forward.plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources(),
                },
            ),
            finish.plan(
                &combine,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources(),
                },
            ),
        ] {
            if subgroup_size == 16 {
                assert!(matches!(result, Err(LaunchError::InvalidGeometry(_))), "{result:?}");
            } else {
                let Ok(LaunchDecision::Run(plan)) = result else {
                    panic!("expected work: {result:?}");
                };
                assert_eq!(plan.work_items, 37);
                assert_eq!(plan.config.workgroup_count, [37, 1, 1]);
                assert_eq!(plan.config.workgroup_size, [4 * subgroup_size, 1, 1]);
            }
        }
    }
}

#[test]
fn matrix_subgroup_plans_keep_their_own_compute_unit_caps() {
    use clumsy_kernels_nn::{
        matmul::mma,
        quantized,
    };
    let mma_args = matrix::<BF16>(8192, 256, 128);
    let fp8_args = Fp8MatmulArgs::new(
        matrix::<f32>(2048, 1024, 128),
        core::ptr::null(),
        core::ptr::null(),
        0,
        0,
    );
    let quantized_args = QuantizedMatmulArgs::new(matrix::<BF16>(2048, 1024, 128), core::ptr::null(), 0);
    for (backend, subgroup_size) in [(Backend::Cuda, 32), (Backend::Hip, 32), (Backend::Hip, 64)] {
        let facts = Gpu {
            backend,
            subgroup_size,
            compute_unit_count: 2,
            multiprocessor_count: 1,
            ..gpu()
        };
        for (result, workgroup_count) in [
            (
                mma::clumsy_matmul_mma_bf16_f32_compact::TYPED.plan(
                    &mma_args,
                    &mma::MmaLaunch::default(),
                    &LaunchContext {
                        gpu: &facts,
                        function: &resources(),
                    },
                ),
                8,
            ),
            (
                fp8::plan(
                    &fp8_args,
                    &(),
                    &LaunchContext {
                        gpu: &facts,
                        function: &resources(),
                    },
                ),
                8,
            ),
            (
                quantized::plan_mxfp8(
                    &quantized_args,
                    &(),
                    &LaunchContext {
                        gpu: &facts,
                        function: &resources(),
                    },
                ),
                16,
            ),
        ] {
            let LaunchDecision::Run(plan) = result.unwrap() else {
                panic!("expected work");
            };
            assert!(plan.work_items > u64::from(workgroup_count));
            assert_eq!(plan.config.workgroup_count, [workgroup_count, 1, 1]);
            assert_eq!(plan.config.workgroup_size, [4 * subgroup_size, 1, 1]);
            assert!(plan.config.dynamic_shared_bytes > 0);
        }
    }
}

#[test]
fn direct_native_subgroups_keep_packet_validation_and_fixed_workgroup_size() {
    use clumsy_compute::nn::gemm::direct::Shape;
    let mut args = matrix::<f32>(Shape::M as u64, Shape::N as u64, Shape::K as u64);
    let entry = direct::clumsy_gemm_alu_direct_a_bt_f32::TYPED;
    let hip = Gpu {
        backend: Backend::Hip,
        ..gpu()
    };
    for facts in [
        gpu(),
        hip,
        Gpu {
            subgroup_size: 64,
            ..hip
        },
    ] {
        let LaunchDecision::Run(plan) = entry
            .plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources(),
                },
            )
            .unwrap()
        else {
            panic!("one complete direct tile must launch");
        };
        assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
    }
    args.lhs_strides[1] = 2;
    for facts in [gpu(), hip] {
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
    args.lhs_strides[1] = 1;
    args.m = 1 << 63;
    for facts in [gpu(), hip] {
        assert_eq!(
            entry.plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources()
                }
            ),
            Err(LaunchError::ArithmeticOverflow)
        );
    }
}

#[test]
fn fp8_packet_and_arithmetic_errors_are_not_geometry() {
    let mut args = Fp8MatmulArgs::new(matrix::<f32>(16, 32, 128), core::ptr::null(), core::ptr::null(), 0, 0);
    assert!(matches!(
        fp8::plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &resources()
            }
        ),
        Ok(LaunchDecision::Run(_))
    ));
    let original = args.lhs_scale_layout;
    args.lhs_scale_layout = Fp8ScaleLayout {
        columns: 128,
        row_group: 32,
        column_group: 32,
    };
    assert!(matches!(
        fp8::plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &resources()
            }
        ),
        Err(LaunchError::InvalidWork(_))
    ));
    args.lhs_scale_layout = original;
    let unsupported = Gpu {
        subgroup_size: 16,
        ..gpu()
    };
    assert!(matches!(
        fp8::plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &unsupported,
                function: &resources()
            }
        ),
        Err(LaunchError::InvalidGeometry(_))
    ));
    for facts in [gpu(), unsupported] {
        args.m = 0;
        assert!(matches!(
            fp8::plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources()
                }
            ),
            Err(LaunchError::InvalidWork(_))
        ));
        args.m = u64::MAX;
        assert_eq!(
            fp8::plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources()
                }
            ),
            Err(LaunchError::ArithmeticOverflow)
        );
    }
}

#[test]
fn quantized_zero_matrix_is_work_and_overflow_is_arithmetic() {
    let mut args = QuantizedMatmulArgs::new(matrix::<f32>(16, 33, 128), core::ptr::null(), 0);
    let entry = f32::kernels(QuantizedFormat::ScaledF8E4M3FN, clumsy_compute::DType::F32)
        .unwrap()
        .optimized(&args)
        .unwrap();
    args.n = 0;
    assert!(matches!(
        entry.plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &resources()
            }
        ),
        Err(LaunchError::InvalidWork(_))
    ));
    args.n = 33;
    args.m = u64::MAX;
    assert_eq!(
        entry.plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &resources()
            }
        ),
        Err(LaunchError::ArithmeticOverflow)
    );

    let format = QuantizedFormat::BlockScaledF8E4M3FN(Fp8BlockLayout::new(33, 128, Fp8Grid::Row32).unwrap());
    let mut args = QuantizedMatmulArgs::new(matrix::<BF16>(16, 33, 128), core::ptr::null(), 0);
    let entry = BF16::kernels(format, clumsy_compute::DType::BF16)
        .unwrap()
        .optimized(&args)
        .unwrap();
    for facts in [
        gpu(),
        Gpu {
            subgroup_size: 16,
            ..gpu()
        },
        Gpu {
            compute_unit_count: 0,
            ..gpu()
        },
    ] {
        args.m = 16;
        args.n = 0;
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
        args.n = 33;
        args.m = u64::MAX;
        assert_eq!(
            entry.plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources()
                }
            ),
            Err(LaunchError::ArithmeticOverflow)
        );
    }
}

#[test]
fn mma_packet_errors_precede_device_rejection_without_changing_empty_work() {
    use clumsy_kernels_nn::matmul::mma;
    let entry = mma::clumsy_matmul_mma_bf16_f32_compact::TYPED;
    let tuning = mma::MmaLaunch::default();
    let mut args = matrix::<BF16>(128, 128, 128);
    let unsupported = Gpu {
        subgroup_size: 16,
        ..gpu()
    };
    assert!(matches!(
        entry.plan(
            &args,
            &tuning,
            &LaunchContext {
                gpu: &gpu(),
                function: &resources()
            }
        ),
        Ok(LaunchDecision::Run(_))
    ));
    assert!(matches!(
        entry.plan(
            &args,
            &tuning,
            &LaunchContext {
                gpu: &unsupported,
                function: &resources()
            }
        ),
        Err(LaunchError::InvalidGeometry(_))
    ));
    args.lhs_strides[1] = 2;
    for facts in [gpu(), unsupported] {
        assert!(matches!(
            entry.plan(
                &args,
                &tuning,
                &LaunchContext {
                    gpu: &facts,
                    function: &resources()
                }
            ),
            Err(LaunchError::InvalidWork(_))
        ));
    }
    args.lhs_strides[1] = 1;
    args.k = 1 << 62;
    args.lhs_strides[0] = args.k;
    args.rhs_strides[1] = args.k;
    for facts in [gpu(), unsupported] {
        assert_eq!(
            entry.plan(
                &args,
                &tuning,
                &LaunchContext {
                    gpu: &facts,
                    function: &resources()
                }
            ),
            Err(LaunchError::ArithmeticOverflow)
        );
    }
    args.m = 0;
    assert_eq!(
        entry.plan(
            &args,
            &tuning,
            &LaunchContext {
                gpu: &gpu(),
                function: &resources()
            }
        ),
        Ok(LaunchDecision::Skip)
    );
    assert!(matches!(
        entry.plan(
            &args,
            &tuning,
            &LaunchContext {
                gpu: &unsupported,
                function: &resources()
            }
        ),
        Err(LaunchError::InvalidGeometry(_))
    ));
}
