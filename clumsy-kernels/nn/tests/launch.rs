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
};
use clumsy_kernels_nn::{
    arguments::MatmulArgs,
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

use clumsy_kernels_nn::gemm::{
    Bf16Args,
    F32Image,
    HalfImage,
    select_bf16,
    select_f16,
};

fn f32_image(gpu: Gpu) -> F32Image {
    F32Image {
        gpu,
        tf32: true,
        packed_tf32: true,
    }
}

fn compact(gpu: Gpu) -> HalfImage {
    HalfImage {
        gpu,
        wide_bf16_f32: false,
        split_bf16: false,
        split_bf16_f32: false,
        split_packed_bf16_f32: false,
        split_bt_words: false,
        split_edges: false,
        split_wave: false,
        wide_f16_f32: false,
        wide_bf16: false,
        wide_f16: false,
        packed_bf16: false,
        packed_bf16_f32: false,
        packed_f16: false,
        packed_acc16: false,
    }
}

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
fn scaled_fp8_checks_view_geometry_before_launch() {
    use clumsy_compute::{
        Entry,
        F8E4M3FN,
        F8E5M2,
    };
    use clumsy_kernels_nn::gemm::{
        Fp8Scales,
        ScaledFp8Args,
    };

    let scale = Fp8Scales {
        values: Global::new(core::ptr::null()),
        columns: 259,
        offset: 259 + 128,
    };
    let mut args = ScaledFp8Args {
        gemm: dense_args::<F8E4M3FN, f32>(33, 35, 131, true),
        lhs: scale,
        rhs: scale,
    };
    args.gemm.lhs_strides = [259, 1];
    args.gemm.rhs_strides = [1, 259];
    let entry = ScaledFp8Args::<F8E4M3FN, f32>::KERNEL;
    let context = LaunchContext {
        gpu: &gpu(),
        function: &resources(),
    };
    let plan = |args: &_| entry.plan(args, &(), &context);
    let LaunchDecision::Run(run) = plan(&args).unwrap() else {
        panic!()
    };
    assert_eq!(run.config.workgroup_size, [128, 1, 1]);
    assert_eq!(run.config.workgroup_count, [4, 1, 1]);
    assert_eq!(run.config.dynamic_shared_bytes, 4096);

    let tensor = Fp8Scales { columns: 0, ..scale };
    assert!(plan(&ScaledFp8Args { lhs: tensor, ..args }).is_err());
    for offset in [259 + 1, 259 + 256] {
        let rhs = Fp8Scales { offset, ..scale };
        assert!(plan(&ScaledFp8Args { rhs, ..args }).is_err());
    }
    let e5 = ScaledFp8Args {
        gemm: dense_args::<F8E5M2, f32>(33, 35, 259, true),
        lhs: Fp8Scales { offset: 0, ..scale },
        rhs: tensor,
    };
    assert!(ScaledFp8Args::<F8E5M2, f32>::KERNEL.plan(&e5, &(), &context).is_err());
    args.gemm.rhs_strides = [259, 1];
    assert!(plan(&args).is_err());
    args.gemm.k = 0;
    assert!(matches!(plan(&args), Ok(LaunchDecision::Run(_))));
    args.gemm.len = 0;
    assert!(matches!(plan(&args), Ok(LaunchDecision::Skip)));
}

#[test]
fn scaled_fp8_selects_exported_tiles_and_rechecks_bound_views() {
    use clumsy_compute::F8E4M3FN;
    use clumsy_kernels_nn::gemm::{
        Fp8Scales,
        ScaledFp8Args,
        ScaledFp8Image,
    };
    type Args = ScaledFp8Args<F8E4M3FN, f32>;
    let scale = Fp8Scales {
        values: Global::new(core::ptr::null()),
        columns: 0,
        offset: 0,
    };
    let args = |m, n, k| Args {
        gemm: dense_args(m, n, k, true),
        lhs: scale,
        rhs: scale,
    };
    let cuda = gpu();
    let hip = Gpu {
        backend: Backend::Hip,
        ..cuda
    };
    let full = ScaledFp8Image::<Args>::from_exports(&hip, |_| Ok::<_, ()>(true)).unwrap();
    let compact = ScaledFp8Image::<Args>::from_exports(&cuda, |name| Ok::<_, ()>(name.ends_with("_f32"))).unwrap();
    let missing = ScaledFp8Image::<Args>::from_exports(&cuda, |_| Ok::<_, ()>(false)).unwrap();
    let large = args(1024, 1024, 192);
    assert!(large.select(Some(&missing)).is_none());
    assert!(large.select(Some(&compact)).unwrap().name().ends_with("_f32"));
    let wide = large.select(Some(&full)).unwrap();
    assert!(wide.name().ends_with("_bt_128x128"));
    let ctx = LaunchContext {
        gpu: &hip,
        function: &resources(),
    };
    let LaunchDecision::Run(run) = wide.plan(&large, &(), &ctx).unwrap() else {
        panic!()
    };
    assert_eq!(run.config.workgroup_size, [256, 1, 1]);
    assert_eq!(run.config.workgroup_count, [64, 1, 1]);
    assert_eq!(run.config.dynamic_shared_bytes, 8192);

    let mut narrow = args(42, 4096, 4096);
    let direct = narrow.select(Some(&full)).unwrap();
    assert!(direct.name().ends_with("_bt_16x16"));
    assert_eq!(args(42, 16, 1056).select(Some(&full)).unwrap().name(), direct.name());
    let LaunchDecision::Run(run) = direct.plan(&narrow, &(), &ctx).unwrap() else {
        panic!()
    };
    assert_eq!(run.config.workgroup_size, [32, 1, 1]);
    assert_eq!(run.config.workgroup_count, [8 * hip.compute_unit_count, 1, 1]);
    assert_eq!(run.config.dynamic_shared_bytes, 0);
    let staged = ScaledFp8Image::<Args>::from_exports(&hip, |name| Ok::<_, ()>(!name.ends_with("_bt_16x16"))).unwrap();
    assert!(narrow.select(Some(&staged)).unwrap().name().ends_with("_bt_32x32"));
    narrow.rhs.columns = 4096;
    assert!(direct.plan(&narrow, &(), &ctx).is_err());
    assert!(direct.admission().unwrap()(&narrow).is_err());
    assert!(direct.plan(&args(65, 4096, 4096), &(), &ctx).is_err());
    narrow.lhs.columns = 4096;
    assert!(narrow.select(Some(&full)).unwrap().name().ends_with("_bt_32x32"));
    assert_eq!(args(64, 4096, 4096).select(Some(&full)).unwrap().name(), direct.name());

    let mut tile = args(64, 64, 192);
    let bt = tile.select(Some(&full)).unwrap();
    assert!(bt.name().ends_with("_bt_64x64"));
    let ctx = LaunchContext {
        gpu: &cuda,
        function: &resources(),
    };
    let LaunchDecision::Run(run) = bt.plan(&tile, &(), &ctx).unwrap() else {
        panic!()
    };
    assert_eq!(run.config.dynamic_shared_bytes, 16384);
    tile.gemm.k = 96;
    assert!(bt.plan(&tile, &(), &ctx).is_err());
    assert_eq!(tile.select(Some(&full)).unwrap().name(), bt.name());
    assert!(tile.select(None).unwrap().name().ends_with("_f32_64x64"));
    let mut short = args(17, 32, 64);
    let entry = short.select(None).unwrap();
    assert!(entry.name().ends_with("_bt_32x32"));
    short.gemm.rhs = Global::new(core::ptr::without_provenance(1));
    assert!(entry.admission().unwrap()(&short).is_err());
    assert!(short.select(None).unwrap().name().ends_with("_f32"));
}

#[test]
fn gemm_plan_matches_the_active_tile_and_caps_only_the_grid() {
    use clumsy_kernels_nn::gemm::{
        GemmArgs,
        clumsy_gemm_f32_32x32,
        select_f32,
    };

    let mut facts = gpu();
    facts.max_grid_dim[0] = 2;
    let context = LaunchContext {
        gpu: &facts,
        function: &resources(),
    };
    for (m, name, jobs, shared) in [
        (511u32, "clumsy_gemm_f32_32x32", 256, 8192),
        (512, "clumsy_gemm_f32_64x64", 64, 16384),
    ] {
        let args = GemmArgs {
            lhs: Global::new(core::ptr::null()),
            rhs: Global::new(core::ptr::null()),
            output: Global::new_mut(core::ptr::null_mut()),
            axes: Global::new(core::ptr::null()),
            len: u64::from(m) * 512,
            m,
            n: 512,
            k: 17,
            batch_rank: 0,
            lhs_strides: [17, 1],
            rhs_strides: [512, 1],
        };
        let entry = select_f32(&args, Default::default(), Some(&f32_image(*context.gpu)));
        assert_eq!(entry.name(), name);
        let LaunchDecision::Run(plan) = entry.plan(&args, &(), &context).unwrap() else {
            panic!("nonempty product")
        };
        assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
        assert_eq!(plan.config.workgroup_count, [2, 1, 1]);
        assert_eq!(plan.config.dynamic_shared_bytes, shared);
        assert_eq!(plan.work_items, jobs * 128);
        assert_eq!(entry.admission().unwrap()(&args), Ok(plan.work_items));
        // A fixed entry never silently switches tile, even across the threshold.
        let small = clumsy_gemm_f32_32x32::TYPED;
        let LaunchDecision::Run(fixed) = small.plan(&args, &(), &context).unwrap() else {
            panic!("nonempty product")
        };
        assert_eq!(fixed.config.dynamic_shared_bytes, 8192);
        assert_eq!(fixed.work_items, 256 * 128);
        assert_eq!(small.admission().unwrap()(&args), Ok(fixed.work_items));
    }
}

#[test]
fn gemv_counts_only_active_strips_and_caps_the_grid() {
    use clumsy_kernels_nn::gemm::{
        GemmArgs,
        vector::clumsy_gemv_f32,
    };

    let mut facts = gpu();
    facts.max_grid_dim[0] = 2;
    let context = LaunchContext {
        gpu: &facts,
        function: &resources(),
    };
    let args = GemmArgs {
        lhs: Global::new(core::ptr::null()),
        rhs: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        axes: Global::new(core::ptr::null()),
        len: 2 * 3 * 17,
        m: 3,
        n: 17,
        k: 257,
        batch_rank: 1,
        lhs_strides: [257, 1],
        rhs_strides: [17, 1],
    };
    let plan = |args| clumsy_gemv_f32::TYPED.plan(&args, &(), &context);
    for (product, jobs) in [
        (args, 2 * 3 * 2),
        (
            GemmArgs {
                rhs_strides: [1, 257],
                ..args
            },
            2 * 3 * 5,
        ),
        (GemmArgs { m: 51, n: 1, ..args }, 2 * 13),
        (
            GemmArgs {
                m: 51,
                n: 1,
                lhs_strides: [1, 51],
                ..args
            },
            2 * 4,
        ),
    ] {
        let LaunchDecision::Run(plan) = plan(product).unwrap() else {
            panic!("nonempty vector")
        };
        assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
        assert_eq!(plan.config.workgroup_count, [2, 1, 1]);
        assert_eq!(plan.config.dynamic_shared_bytes, 0);
        assert_eq!(plan.work_items, jobs * 128);
    }
    assert_eq!(plan(GemmArgs { len: 0, ..args }), Ok(LaunchDecision::Skip));
    assert!(matches!(
        plan(GemmArgs { len: 1, ..args }),
        Err(LaunchError::InvalidWork(_))
    ));
    assert!(matches!(
        plan(GemmArgs {
            m: 1,
            n: 1,
            len: u64::MAX,
            ..args
        }),
        Err(LaunchError::ArithmeticOverflow)
    ));
}

fn dense_args<T, D>(m: u32, n: u32, k: u32, bt: bool) -> clumsy_kernels_nn::gemm::GemmArgs<T, T, D> {
    clumsy_kernels_nn::gemm::GemmArgs {
        lhs: Global::new(core::ptr::null()),
        rhs: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        axes: Global::new(core::ptr::null()),
        len: u64::from(m) * u64::from(n),
        m,
        n,
        k,
        batch_rank: 0,
        lhs_strides: [k, 1],
        rhs_strides: if bt { [1, k] } else { [n, 1] },
    }
}

#[test]
fn gemm_menu_rechecks_bound_panels_precision_and_split_limits() {
    use clumsy_compute::{
        nn::Gemm,
        ops::NumericalPolicy,
    };
    use clumsy_kernels_nn::gemm::{
        menu,
        split,
    };

    let image = HalfImage {
        packed_f16: true,
        packed_acc16: true,
        split_bf16: true,
        split_bf16_f32: true,
        split_packed_bf16_f32: true,
        split_bt_words: true,
        split_edges: true,
        split_wave: true,
        ..compact(gpu())
    };
    let mut a = dense_args(128, 256, 512, true);
    let packed = |a: &_| menu::f16(a, Gemm::default(), &image).any(|k| k.name().ends_with("packed_32x32"));
    assert!(packed(&a));
    a.lhs = Global::new(core::ptr::without_provenance(2));
    assert!(!packed(&a));
    let op = Gemm {
        reduced_accumulator_precision: true,
        ..Gemm::default()
    };
    let mut choices = menu::f16(&a, op, &image);
    assert_eq!(choices.next().unwrap().name(), "clumsy_gemm_f16_acc16_32x32");
    assert!(choices.next().is_none());
    let tf32 = F32Image {
        tf32: false,
        ..f32_image(gpu())
    };
    assert!(menu::tf32(&dense_args(32, 32, 64, false), &tf32).next().is_none());

    let bf = Bf16Args {
        gemm: dense_args(32, 64, 1024, true),
        bias: Global::new(core::ptr::null()),
        bias_stride: 0,
    };
    let fp = dense_args(32, 64, 1024, true);
    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    assert_eq!(split::splits_bf16(&bf, &image, 8).next().is_some(), fast);
    assert!(split::splits_bf16_f32(&fp, &image, 8).next().is_none());
    let broad = dense_args(512, 256, 1024, true);
    assert!(split::splits_bf16_f32(&broad, &image, 4).next().is_none());
    assert_eq!(split::splits_bf16_f32(&broad, &image, 2).next().is_some(), fast);
    for backend in [Backend::Cuda, Backend::Hip] {
        let image = HalfImage {
            gpu: Gpu { backend, ..gpu() },
            ..image
        };
        let workers = split::splits_bf16_f32(&fp, &image, 4);
        let mut widths = Vec::new();
        for worker in workers {
            let (cols, parts) = worker.geometry();
            assert_eq!(parts, 4);
            widths.push(cols);
        }
        assert_eq!(widths.contains(&64), fast && backend == Backend::Hip);
        assert_eq!(widths.contains(&16), fast && backend == Backend::Hip);
    }
}

#[test]
fn dense_precision_requires_the_right_permission_and_image() {
    use clumsy_compute::nn::Gemm;
    use clumsy_kernels_nn::gemm::select_f32;

    let wide = f32_image(gpu());
    let old = F32Image { tf32: false, ..wide };
    let half = compact(gpu());
    for (m, n, k) in [(1, 512, 2048), (33, 35, 17), (512, 512, 64)] {
        let f = dense_args(m, n, k, true);
        let h = dense_args(m, n, k, true);
        for reduced_precision in [false, true] {
            for reduced_accumulator_precision in [false, true] {
                let op = Gemm {
                    reduced_precision,
                    reduced_accumulator_precision,
                };
                let full = select_f32(&f, Gemm::default(), Some(&wide));
                assert!(!full.name().contains("tf32"));
                assert_eq!(select_f32(&f, op, Some(&old)).name(), full.name());
                assert_eq!(
                    select_f32(&f, op, Some(&wide)).name().contains("tf32"),
                    reduced_precision
                );
                assert_eq!(
                    select_f16(&h, op, Some(&half)).name().contains("acc16"),
                    reduced_accumulator_precision
                );
            }
        }
    }
}

#[test]
fn reduced_matrix_plans_require_the_selected_packet_layout() {
    use clumsy_compute::nn::Gemm;
    use clumsy_kernels_nn::gemm::select_f32;

    let op = Gemm {
        reduced_precision: true,
        reduced_accumulator_precision: true,
    };
    let image = f32_image(gpu());
    let ctx = LaunchContext {
        gpu: &image.gpu,
        function: &resources(),
    };
    let tf32 = |args| select_f32(args, op, Some(&image));
    let bt = dense_args(1024, 1024, 128, true);
    let square = tf32(&bt);
    assert!(square.name().ends_with("_bt_128x128"));
    let LaunchDecision::Run(plan) = square.plan(&bt, &(), &ctx).unwrap() else {
        panic!()
    };
    assert_eq!(plan.config.dynamic_shared_bytes, 32 * 1024);
    let row = dense_args(1024, 1024, 128, false);
    assert!(tf32(&row).name().ends_with("_128x64"));
    assert!(square.plan(&row, &(), &ctx).is_err());
    let underfilled = dense_args(128, 4096, 4096, true);
    assert!(tf32(&underfilled).name().ends_with("_64x64"));
    let strip = dense_args(32, 48, 128, false);
    let full = tf32(&strip);
    assert!(full.name().ends_with("_32x16"));
    let edge = dense_args(31, 48, 128, false);
    assert!(full.plan(&edge, &(), &ctx).is_err());
    assert!(tf32(&edge).name().ends_with("_16x16"));

    let half = HalfImage {
        packed_acc16: true,
        ..compact(gpu())
    };
    let shallow = dense_args(2048, 2048, 64, true);
    assert!(select_f16(&shallow, op, Some(&half)).name().ends_with("_128x64"));
    let odd_panels = dense_args(64, 1024, 96, true);
    assert!(select_f16(&odd_panels, op, Some(&half)).name().ends_with("_64x64"));
    let mut args = dense_args(35, 24, 64, true);
    let narrow = select_f16(&args, op, Some(&half));
    assert!(narrow.name().ends_with("_32x16"));
    assert_eq!(
        select_f16(&args, op, Some(&compact(gpu()))).name(),
        "clumsy_gemm_f16_acc16_32x32"
    );
    args.rhs_strides[1] += 1;
    assert!(narrow.plan(&args, &(), &ctx).is_err());
    assert_eq!(select_f16(&args, op, Some(&half)).name(), "clumsy_gemm_f16_acc16_32x32");
}

#[test]
fn half_output_plans_require_the_same_packet_guarantees_at_launch() {
    let image = HalfImage {
        packed_f16: true,
        ..compact(gpu())
    };
    let ctx = LaunchContext {
        gpu: &image.gpu,
        function: &resources(),
    };
    let select = |a: &_| select_f16(a, Default::default(), Some(&image));
    let mut nn = dense_args(512, 42, 5120, false);
    let small = select(&nn);
    assert_eq!(small.name(), "clumsy_gemm_f16_packed_32x32");
    assert_eq!(
        select_f16(&nn, Default::default(), Some(&compact(gpu()))).name(),
        "clumsy_gemm_f16_32x32"
    );
    nn.rhs_strides[0] += 1;
    assert!(small.plan(&nn, &(), &ctx).is_err());
    assert_eq!(select(&nn).name(), "clumsy_gemm_f16_32x32");

    let mut bt = dense_args(2048, 2048, 64, true);
    let full = select(&bt);
    assert_eq!(full.name(), "clumsy_gemm_f16_bt_128x128");
    bt.n -= 1;
    bt.len -= u64::from(bt.m);
    assert!(full.plan(&bt, &(), &ctx).is_err());
    let masked = select(&bt);
    assert_eq!(masked.name(), "clumsy_gemm_f16_packed_64x64");
    bt.rhs = Global::new(core::ptr::without_provenance(2));
    assert!(masked.plan(&bt, &(), &ctx).is_err());
    assert_eq!(select(&bt).name(), "clumsy_gemm_f16_64x64");
}

#[test]
fn gemm_f16_small_cuda_grids_can_use_shorter_packet_panels() {
    use clumsy_compute::ops::NumericalPolicy;

    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    let image = HalfImage {
        packed_f16: true,
        ..compact(gpu())
    };
    let ctx = LaunchContext {
        gpu: &image.gpu,
        function: &resources(),
    };
    let select = |a: &_| select_f16(a, Default::default(), Some(&image));
    let general = "clumsy_gemm_f16_32x32";
    let fallback = if fast { "clumsy_gemm_f16_packed_64x64" } else { general };
    for bt in [false, true] {
        let mut a = dense_args(464, 72, 3872, bt);
        a.lhs_strides[0] += 8;
        a.rhs_strides[usize::from(bt)] += 8;
        let picked = select(&a);
        assert_eq!(picked.name(), fallback);
        assert!(matches!(picked.plan(&a, &(), &ctx), Ok(LaunchDecision::Run(_))));
        // Row 33 would wrap only in the larger panel.
        a.lhs_strides[0] = 1 << 27;
        assert_eq!(select(&a).name(), general);
    }
    // One packet panel cannot pay for the wider tile. At three, a
    // complete 32-column load still beats staging, but a gather doesn't.
    assert_eq!(select(&dense_args(128, 168, 32, false)).name(), general);
    assert_eq!(select(&dense_args(128, 160, 96, false)).name(), general);
    assert_eq!(select(&dense_args(128, 168, 96, false)).name(), fallback);
}

#[test]
fn gemm_bf16_cuda_ranks_direct_packets_independently_of_split_k() {
    use clumsy_compute::ops::NumericalPolicy;

    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    let image = HalfImage {
        packed_bf16: true,
        split_bf16: true,
        split_edges: true,
        ..compact(gpu())
    };
    let select = |m, n, k, bt| {
        let args = Bf16Args {
            gemm: dense_args(m, n, k, bt),
            bias: Global::new(core::ptr::null()),
            bias_stride: 0,
        };
        select_bf16(&args, Some(&image))
    };
    let small = "clumsy_gemm_bf16_32x32";
    let packet = "clumsy_gemm_bf16_packed_64x64";
    let fallback = if fast { packet } else { small };
    // K32 fits but K64 doesn't. On short NN products whole strips
    // already load contiguously; transposed B would need a gather.
    assert_eq!(select(320, 576, 352, true).direct.name(), fallback);
    assert_eq!(select(64, 192, 160, false).direct.name(), small);
    assert_eq!(select(64, 192, 160, true).direct.name(), fallback);
    // Half an SM grid of complete BT squares, with or without splits.
    let full = if fast { "clumsy_gemm_bf16_bt_128x128" } else { packet };
    for k in [448, 896] {
        assert_eq!(select(256, 2432, k, true).direct.name(), full);
        assert_eq!(select(256, 2304, k, true).direct.name(), packet);
    }
    let plan = select(72, 640, 672, true);
    assert_eq!(plan.direct.name(), fallback);
    assert_eq!(plan.split.is_some(), fast);
}

#[test]
fn gemm_bf16_cuda_prices_direct_copies_without_a_split_export() {
    use clumsy_compute::ops::NumericalPolicy;

    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    let image = HalfImage {
        packed_bf16: true,
        ..compact(gpu())
    };
    let select = |gemm| {
        let args = Bf16Args {
            gemm,
            bias: Global::new(core::ptr::null()),
            bias_stride: 0,
        };
        select_bf16(&args, Some(&image)).direct.name()
    };
    let large = "clumsy_gemm_bf16_packed_64x64";
    // No K64 panel fits the last 32 terms. A complete strip still
    // needs a gather if successive B rows lose 16-byte alignment.
    let mut strip = dense_args(128, 800, 160, false);
    strip.rhs_strides[0] += 4;
    assert_eq!(select(strip), if fast { large } else { "clumsy_gemm_bf16_32x32" });

    // With K64 panels, a third round of jobs can pay for reuse sooner
    // when either pitch cuts sectors, but not during pipeline fill.
    let small = "clumsy_gemm_bf16_packed_32x32";
    let promoted = if fast { large } else { small };
    for bt in [false, true] {
        let mut a = dense_args(224, 928, 256, bt);
        assert_eq!(select(a), small);
        a.rhs_strides[usize::from(bt)] += 8;
        assert_eq!(select(a), promoted);
    }
    for (k, expected) in [(192, small), (256, promoted)] {
        let mut a = dense_args(224, 928, k, false);
        a.lhs_strides[0] += 8;
        assert_eq!(select(a), expected);
    }
    assert_eq!(select(dense_args(224, 928, 512, false)), promoted);
}

#[test]
fn gemm_f16_masked_tiles_rank_the_bound_copies_and_grid() {
    use clumsy_compute::ops::NumericalPolicy;
    use clumsy_kernels_nn::gemm::select_f16_f32;

    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    let cuda = HalfImage {
        packed_f16: true,
        ..compact(gpu())
    };
    let hip = compact(Gpu {
        backend: Backend::Hip,
        compute_unit_count: 64,
        multiprocessor_count: 32,
        ..gpu()
    });
    // A complete 32-column strip avoids the last 64-column gather, but
    // the dedicated packet worker can already mask it efficiently.
    let small = |a: &_, image| select_f16_f32(a, image).name() == "clumsy_gemm_f16_f32_32x32";
    let mut a = dense_args(704, 608, 1024, false);
    assert!(!small(&a, None));
    assert_eq!(small(&a, Some(&cuda)), fast);
    assert_eq!(small(&a, Some(&hip)), fast);
    let half = dense_args(a.m, a.n, a.k, false);
    assert_eq!(
        select_f16(&half, Default::default(), Some(&cuda)).name(),
        "clumsy_gemm_f16_packed_64x64"
    );
    a.rhs_strides[0] += 1;
    assert!(!small(&a, Some(&cuda)));
    a.lhs_strides[0] += 1;
    assert_eq!(small(&a, Some(&cuda)), fast);
    // Both widths mask the right edge. One extra row takes the 64²
    // grid from 120 to 130 blocks on 64 CUs, without filling two grids
    // worth of output cells.
    assert_eq!(small(&dense_args(768, 601, 769, false), Some(&hip)), fast);
    assert!(!small(&dense_args(769, 601, 769, false), Some(&hip)));
}

#[test]
fn gemm_f16_full_tiles_trade_reuse_against_device_passes() {
    use clumsy_compute::ops::NumericalPolicy;
    use clumsy_kernels_nn::gemm::select_f16_f32;

    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    let image = HalfImage {
        packed_f16: true,
        wide_f16_f32: true,
        ..compact(Gpu {
            compute_unit_count: 64,
            ..gpu()
        })
    };
    let half = |m, n, k, bt| select_f16(&dense_args(m, n, k, bt), Default::default(), Some(&image)).name();
    let float = |m, n, k| select_f16_f32(&dense_args(m, n, k, false), Some(&image)).name();
    // Half a grid of unmasked blocks beats the general square. A deep
    // packet pipeline competes only for F16 output.
    assert_eq!(float(512, 640, 768) == "clumsy_gemm_f16_f32_128x64", fast);
    assert_eq!(half(512, 640, 768, false), "clumsy_gemm_f16_packed_64x64");
    assert_eq!(half(512, 640, 128, false) == "clumsy_gemm_f16_128x64", fast);
    assert_eq!(half(1024, 1024, 768, true) == "clumsy_gemm_f16_bt_128x128", fast);
    assert_eq!(half(768, 1024, 128, true) == "clumsy_gemm_f16_bt_128x128", fast);
    assert_eq!(half(512, 512, 128, true), "clumsy_gemm_f16_packed_64x64");
    // 65 vs 72 wide blocks. The latter amortize the second pass, but
    // only with a complete K32 panel and the matching export.
    assert_eq!(float(5 * 128, 13 * 256, 768), "clumsy_gemm_f16_f32_128x64");
    assert_eq!(float(9 * 128, 8 * 256, 768) == "clumsy_gemm_f16_f32_128x256", fast);
    assert_eq!(float(9 * 128, 8 * 256, 784), "clumsy_gemm_f16_f32_128x64");
    assert_eq!(half(9 * 128, 8 * 256, 768, false), "clumsy_gemm_f16_128x64");
}

#[test]
fn gemm_bf16_f32_direct_bt_checks_the_bound_views_and_finishes_the_last_panel() {
    use clumsy_compute::{
        BF16,
        ops::NumericalPolicy,
    };
    use clumsy_kernels_nn::gemm::{
        packed::clumsy_gemm_bf16_f32_packed_32x32,
        select_bf16_f32,
    };

    let image = HalfImage {
        packed_bf16_f32: true,
        ..compact(gpu())
    };
    let context = LaunchContext {
        gpu: &image.gpu,
        function: &resources(),
    };
    let entry = clumsy_gemm_bf16_f32_packed_32x32::TYPED;
    let select = |a: &_| select_bf16_f32(a, Some(&image)).direct.name();
    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);

    // Neither the word pitch nor the last K term permits an eight-value copy.
    #[repr(align(16))]
    struct Aligned<const N: usize>([BF16; N]);
    let mut a = Aligned([BF16::from_f32(f32::NAN); 33 * 72]);
    let mut b = Aligned([BF16::from_f32(f32::NAN); 35 * 66]);
    for (i, row) in a.0.as_chunks_mut::<72>().0.iter_mut().enumerate() {
        row[..65].fill(BF16::from_f32((i + 1) as f32));
    }
    for (j, row) in b.0.as_chunks_mut::<66>().0.iter_mut().enumerate() {
        row[..65].fill(BF16::from_f32((j + 1) as f32));
    }
    let mut out = [f32::NAN; 33 * 35 + 2];
    let mut args = dense_args(33, 35, 65, true);
    args.lhs = Global::new(a.0.as_ptr());
    args.rhs = Global::new(b.0.as_ptr());
    args.lhs_strides = [72, 1];
    args.rhs_strides = [1, 66];
    args.output = Global::new_mut(out[1..].as_mut_ptr());
    assert_eq!(select(&args) == entry.name(), fast);
    assert_eq!(select_bf16_f32(&args, None).direct.name(), "clumsy_gemm_bf16_f32_32x32");
    assert_eq!(
        select_bf16_f32(&args, Some(&compact(gpu()))).direct.name(),
        "clumsy_gemm_bf16_f32_32x32"
    );
    assert!(entry.plan(&args, &(), &context).is_ok());
    // SAFETY: aligned padded rows, disjoint output and exactly the planned views.
    unsafe { entry.dispatch(args) };
    assert!(out[0].is_nan() && out[33 * 35 + 1].is_nan());
    for (i, &x) in out[1..=33 * 35].iter().enumerate() {
        assert_eq!(x, (65 * (i / 35 + 1) * (i % 35 + 1)) as f32);
    }

    for strides in [[1, 65], [40, 1], [2, 66]] {
        args.rhs_strides = strides;
        assert!(entry.plan(&args, &(), &context).is_err());
        assert_ne!(select(&args), entry.name());
    }
}

#[test]
fn gemm_bf16_f32_bt_ranks_whole_packets_against_long_masked_copies() {
    use clumsy_compute::ops::NumericalPolicy;
    use clumsy_kernels_nn::gemm::select_bf16_f32;

    let image = HalfImage {
        packed_bf16_f32: true,
        split_bf16_f32: true,
        split_packed_bf16_f32: true,
        split_edges: true,
        split_bt_words: true,
        ..compact(gpu())
    };
    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    // 96 tiles on 76 SMs. Splitting a long word copy still pays,
    // but a whole K64 packet grid can skip the second pass.
    let mut args = dense_args(1535, 43, 2048, true);
    let plan = select_bf16_f32(&args, Some(&image));
    assert_eq!(plan.direct.name() == "clumsy_gemm_bf16_f32_packed_32x32", fast);
    assert!(plan.split.is_none());
    args.rhs_strides[1] += 2;
    let word = select_bf16_f32(&args, Some(&image));
    assert_eq!(word.direct.name(), plan.direct.name());
    assert_eq!(word.split.is_some(), fast);

    // A 16-byte column pitch can still stagger B across 32-byte sectors.
    // Only the split can switch to words to avoid those extra reads.
    args.rhs_strides[1] = args.k + 8;
    let staggered = select_bf16_f32(&args, Some(&image));
    assert_eq!(
        staggered.split.map(|s| s.partial.name()),
        fast.then_some("clumsy_gemm_bf16_f32_bt_word_parts")
    );

    // The third round of 32² tiles has only six jobs. Halves can
    // shorten long word copies, but not enough to beat wide packets.
    let mut long = dense_args(2528, 64, 4352, true);
    long.rhs_strides[1] += 4;
    let plan = select_bf16_f32(&long, Some(&image));
    assert_eq!(
        plan.split.map(|s| s.partial.name()),
        fast.then_some("clumsy_gemm_bf16_f32_edge_parts")
    );
    long.rhs_strides[1] += 4;
    assert!(select_bf16_f32(&long, Some(&image)).split.is_none());

    // The 32² grid has 132 tiles, but 16² register tiles fit exactly.
    // Keep the HIP split even above two 32² tiles per CU.
    let hip = HalfImage {
        gpu: Gpu {
            backend: Backend::Hip,
            compute_unit_count: 64,
            multiprocessor_count: 32,
            ..gpu()
        },
        split_wave: true,
        ..image
    };
    let plan = select_bf16_f32(&dense_args(1392, 80, 3968, true), Some(&hip));
    assert_eq!(
        plan.split.map(|s| s.partial.name()),
        fast.then_some("clumsy_gemm_bf16_f32_wave_parts")
    );

    // With a short K panel and nearly three full rounds of direct
    // packets, split only the grid with an even number of column tiles.
    for n in [480, 512] {
        let mut args = dense_args(384, n, 2053, true);
        args.lhs_strides[0] = 2056;
        args.rhs_strides[1] = 2054;
        let plan = select_bf16_f32(&args, Some(&hip));
        assert_eq!(plan.split.is_some(), fast && n == 512);
    }
}

#[test]
fn gemm_bf16_vectors_rank_complete_plans_with_the_bound_pitches() {
    use clumsy_compute::{
        BF16,
        ops::NumericalPolicy,
    };
    use clumsy_kernels_nn::gemm::{
        GemmArgs,
        select_bf16_f32,
    };

    fn bt_row<D>(n: u32, k: u32, pitch: u32) -> GemmArgs<BF16, BF16, D> {
        let mut a = dense_args(1, n, k, true);
        a.lhs_strides[0] = k.next_multiple_of(8);
        a.rhs_strides[1] = pitch;
        a
    }

    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    for (backend, units) in [(Backend::Cuda, 76), (Backend::Hip, 64)] {
        let image = HalfImage {
            packed_bf16: true,
            packed_bf16_f32: true,
            split_bf16: true,
            split_bf16_f32: true,
            split_packed_bf16_f32: true,
            split_bt_words: true,
            split_edges: true,
            ..compact(Gpu {
                backend,
                compute_unit_count: units,
                l2_bytes: if backend == Backend::Cuda { 64 << 20 } else { 8 << 20 },
                ..gpu()
            })
        };
        // Same large B operand. K64 fits halves but not quarters. With
        // synchronous staging, four general planes expose more useful jobs
        // than the paired worker, even when both can use wide copies.
        let row = Bf16Args {
            gemm: dense_args(1, 3648, 4736, false),
            bias: Global::new(core::ptr::null()),
            bias_stride: 0,
        };
        let bf = select_bf16(&row, Some(&image));
        let fp = select_bf16_f32(&dense_args(1, 3648, 4736, false), Some(&image));
        assert_eq!(bf.split.is_some(), fast);
        assert_eq!(fp.split.is_some(), fast);
        if !fast {
            continue;
        }
        let (bf, fp) = (bf.split.unwrap(), fp.split.unwrap());
        let (worker, planes) = match backend {
            Backend::Cuda => ("clumsy_gemm_bf16_f32_packed_parts", 2),
            Backend::Hip => ("clumsy_gemm_bf16_f32_parts", 4),
        };
        assert_eq!(bf.partial.name(), worker);
        assert_eq!(fp.partial.name(), worker);
        assert_eq!(bf.scratch_len(), 3648 * planes);
        assert_eq!(fp.scratch_len(), bf.scratch_len());

        // Vary only B's pitch. Two planes hide the narrow row copies even
        // when a direct packet tile would have enough wide loads in flight.
        let mut padded = Bf16Args {
            gemm: dense_args(1, 4608, 4352, false),
            ..row
        };
        if backend == Backend::Cuda {
            assert!(select_bf16(&padded, Some(&image)).split.is_none());
        }
        padded.gemm.rhs_strides[0] += 2;
        let split = select_bf16(&padded, Some(&image)).split.unwrap();
        assert_eq!(split.scratch_len(), 2 * 4608);
        assert_eq!(split.partial.name(), "clumsy_gemm_bf16_f32_packed_parts");

        // With both origins shifted, the general worker must gather. Only
        // the last tile changes from partial to full at 2784 columns.
        let gather = |n, k, pitch| {
            let mut a = dense_args(1, n, k, false);
            a.rhs_strides[0] = pitch;
            a.lhs = Global::new(core::ptr::without_provenance(2));
            a.rhs = a.lhs;
            select_bf16_f32(&a, Some(&image)).split
        };
        assert!(gather(2763, 2641, 2784).is_none());
        assert_eq!(gather(2784, 2641, 2784).is_some(), backend == Backend::Hip);
        assert_eq!(gather(2175, 2641, 2784).is_some(), backend == Backend::Cuda);

        // A wide GEMV grid can cost more than four synchronous gathers,
        // but a short K still can't pay for the finish on either image.
        assert!(gather(5487, 777, 5488).is_none());
        let wide = gather(5487, 4361, 5488);
        assert_eq!(
            wide.map(|s| s.scratch_len()),
            (backend == Backend::Hip).then_some(4 * 5487)
        );

        // When word copies are available, even a short split can win.
        let mut words = dense_args(1, 6304, 1152, false);
        words.rhs_strides[0] += 4;
        let split = select_bf16_f32(&words, Some(&image)).split.unwrap();
        assert_eq!(split.scratch_len(), 2 * 6304);
        assert_eq!(split.partial.name(), "clumsy_gemm_bf16_f32_packed_parts");

        let nn = |n, k, pitch| {
            let mut a = Bf16Args {
                gemm: dense_args(1, n, k, false),
                ..row
            };
            a.gemm.lhs_strides[0] = k.next_multiple_of(8);
            a.gemm.rhs_strides[0] = pitch;
            select_bf16(&a, Some(&image))
        };
        // Same grid and B pitch. Only the odd row leaves a single half
        // for the word worker. At K3115 the general eighths cover 195
        // K16 steps in total, not eight copies of the longest 25.
        for (n, k) in [(5328, 4651), (5327, 4651), (5327, 3115)] {
            let split = nn(n, k, 5346).split.unwrap();
            let (worker, parts) = match backend {
                Backend::Cuda => ("clumsy_gemm_bf16_f32_edge_parts", 4),
                Backend::Hip if n == 5328 => ("clumsy_gemm_bf16_f32_edge_parts", 2),
                Backend::Hip => ("clumsy_gemm_bf16_f32_parts", 8),
            };
            assert_eq!(split.partial.name(), worker);
            assert_eq!(split.scratch_len(), n as usize * parts);
        }

        // Keep the grid fixed as B grows past L2. The pipelined word
        // worker loses first to fewer planes and then to GEMV, unless
        // the general worker can copy B in 16-byte packets.
        let stream = nn(7393, 5301, 7398);
        let aligned = nn(7393, 5301, 7400).split.unwrap();
        if backend == Backend::Cuda {
            assert_eq!(nn(7393, 4277, 7398).split.unwrap().scratch_len(), 4 * 7393);
            assert_eq!(nn(7393, 4789, 7398).split.unwrap().scratch_len(), 2 * 7393);
            assert!(stream.split.is_none());
            assert_eq!(stream.direct.name(), "clumsy_gemv_bf16");
            assert_eq!(aligned.partial.name(), "clumsy_gemm_bf16_f32_parts");

            // Same 217 tiles. A partial last tile loses 16-byte copies,
            // so shorter K chains can pay for more planes.
            assert_eq!(nn(6944, 6047, 6960).split.unwrap().scratch_len(), 2 * 6944);
            assert_eq!(nn(6925, 6047, 6960).split.unwrap().scratch_len(), 8 * 6925);
        } else {
            // With synchronous copies a longer stream can favor masked
            // quarters over general eighths even with an aligned B pitch.
            assert_eq!(nn(7393, 4789, 7398).split.unwrap().scratch_len(), 8 * 7393);
            for split in [stream.split.unwrap(), aligned] {
                assert_eq!(split.scratch_len(), 4 * 7393);
                assert_eq!(split.partial.name(), "clumsy_gemm_bf16_f32_edge_parts");
            }
        }

        // F32 output stops at four planes. Compare workers at that limit.
        let mut long = dense_args(1, 5363, 7337, false);
        long.lhs_strides[0] = 7344;
        long.rhs_strides[0] = 5400;
        let split = select_bf16_f32(&long, Some(&image)).split.unwrap();
        assert_eq!(split.scratch_len(), 4 * 5363);
        let worker = match backend {
            Backend::Cuda => "clumsy_gemm_bf16_f32_parts",
            Backend::Hip => "clumsy_gemm_bf16_f32_edge_parts",
        };
        assert_eq!(split.partial.name(), worker);

        // With transposed B, 172 direct tiles can already overlap K64
        // copies. K32 pairs still pay here, but not on the wider grid
        // unless padding breaks up the repeating B offsets.
        let bt = |n, pitch| select_bf16_f32(&bt_row(n, 3072, pitch), Some(&image));
        assert_eq!(bt(5504, 3072).split.is_some(), backend == Backend::Hip);
        let wide = bt(7296, 3072);
        assert!(wide.split.is_none());
        assert_eq!(wide.direct.name(), "clumsy_gemm_bf16_f32_packed_32x32");
        assert_eq!(bt(7296, 3088).split.is_some(), backend == Backend::Hip);

        // On a wide grid the overhead of short GEMV reductions can pay
        // for a direct F32 tile or two planes of paired word copies.
        let narrow = |n, k, pitch| {
            let bf = Bf16Args {
                gemm: bt_row(n, k, pitch),
                ..row
            };
            (
                select_bf16(&bf, Some(&image)),
                select_bf16_f32(&bt_row(n, k, pitch), Some(&image)),
            )
        };
        let (bf, fp) = narrow(7232, 704, 706);
        assert!(fp.split.is_none());
        assert_eq!(fp.direct.name(), "clumsy_gemm_bf16_f32_packed_32x32");
        assert_eq!(bf.split.is_some(), backend == Backend::Hip);
        if let Some(split) = bf.split {
            assert_eq!(split.partial.name(), "clumsy_gemm_bf16_f32_bt_word_parts");
            assert_eq!(split.scratch_len(), 2 * 7232);
        }

        // Fewer reductions, or a much larger B to stream in words.
        for (n, k, pitch) in [(3072, 704, 706), (6725, 5193, 5194)] {
            let (bf, fp) = narrow(n, k, pitch);
            assert!(bf.split.is_none() && fp.split.is_none());
            assert_eq!(bf.direct.name(), "clumsy_gemv_bf16");
            assert_eq!(fp.direct.name(), "clumsy_gemv_bf16_f32");
        }

        // No whole partitions. Staggered K16 loads leave enough of the
        // K chain exposed to pay for quarters rather than halves.
        let split = select_bf16_f32(&bt_row(3505, 3601, 3608), Some(&image)).split;
        assert_eq!(split.is_some(), backend == Backend::Hip);
        if let Some(split) = split {
            assert_eq!(split.partial.name(), "clumsy_gemm_bf16_f32_edge_parts");
            assert_eq!(split.scratch_len(), 4 * 3505);
        }

        // Both stream the matrix along K. Only the K16 panels can cover
        // four whole partitions here. Moving the origin rules those out.
        let mut col = dense_args(2831, 1, 3136, true);
        let plan = select_bf16_f32(&col, Some(&image));
        assert_eq!(plan.direct.name(), "clumsy_gemv_bf16_f32");
        assert_eq!(plan.split.is_some(), backend == Backend::Hip);
        if let Some(split) = plan.split {
            assert_eq!(split.scratch_len(), 4 * 2831);
            assert_eq!(split.partial.name(), "clumsy_gemm_bf16_f32_packed_parts");
        }
        col.lhs = Global::new(core::ptr::without_provenance(2));
        assert!(select_bf16_f32(&col, Some(&image)).split.is_none());

        let mut whole = dense_args(2831, 1, 3072, true);
        assert!(select_bf16_f32(&whole, Some(&image)).split.is_some());
        whole.lhs_strides[0] = 4096;
        assert_eq!(
            select_bf16_f32(&whole, Some(&image)).split.is_some(),
            backend == Backend::Cuda
        );

        // Broadcast rows also use four sums per strip, but the lanes
        // share the same K stream rather than gathering across rows.
        if backend == Backend::Hip {
            let mut broadcast = dense_args(7168, 1, 1024, true);
            broadcast.lhs_strides[0] = 0;
            assert!(select_bf16_f32(&broadcast, Some(&image)).split.is_none());
        }
    }
}

#[test]
fn gemm_bf16_split_k_bounds_plane_storage_by_physical_units() {
    use clumsy_compute::ops::NumericalPolicy;
    use clumsy_kernels_nn::gemm::{
        select_bf16_f32,
        split::clumsy_gemm_sum_f32,
    };

    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    for backend in [Backend::Cuda, Backend::Hip] {
        let mut device = gpu();
        device.backend = backend;
        device.compute_unit_count = 64;
        device.multiprocessor_count = if backend == Backend::Hip { 32 } else { 64 };
        let image = HalfImage {
            split_bf16_f32: true,
            ..compact(device)
        };
        for (m, n, k, batches, expected) in [
            (512, 42, 5120, 1, 4),
            (512, 48, 5120, 1, 4),
            // 99 tiles, then 192. Complete column strips need fewer
            // planes than a short strip on the same grid.
            (271, 351, 1765, 1, if backend == Backend::Hip { 4 } else { 2 }),
            (271, 352, 1765, 1, 2),
            (361, 511, 3721, 1, if backend == Backend::Hip { 2 } else { 0 }),
            (361, 512, 3721, 1, 0),
            // Same 104 tiles. Only the first fits four actual planes.
            (385, 255, 1551, 1, if backend == Backend::Hip { 4 } else { 2 }),
            (386, 255, 1551, 1, 2),
            (2048, 48, 5120, 1, if backend == Backend::Hip { 4 } else { 2 }),
            (512, 64, 5120, 2, 4),
            (512, 64, 5120, 4, 2),
            (512, 64, 5120, 5, 0),
            // Same 200 tiles. Only the first fits two planes in 1.5 MiB.
            // On a broad grid CUDA keeps the direct gather either way.
            (771, 255, 733, 1, if backend == Backend::Hip { 2 } else { 0 }),
            (772, 255, 733, 1, 0),
            // The four-tile admission limit is independent of storage.
            (2, 8192, 5120, 1, if backend == Backend::Hip { 4 } else { 2 }),
            (2, 8193, 5120, 1, 0),
            (512, 48, 512, 1, 4),
            (512, 48, 511, 1, 0),
            (0, 48, 5120, 1, 0),
            (512, 48, 0, 1, 0),
            (1, 48, 5120, 1, 0),
        ] {
            let mut args = dense_args(m, n, k, true);
            args.len *= batches;
            args.batch_rank = u32::from(batches > 1);
            assert!(select_bf16_f32(&args, None).split.is_none());
            assert!(select_bf16_f32(&args, Some(&compact(device))).split.is_none());
            let plan = select_bf16_f32(&args, Some(&image));
            let parts = if fast { expected } else { 0 };
            assert_eq!(plan.split.is_some(), parts != 0, "{m}×{n}×{k} b={batches}");
            if let Some(split) = plan.split {
                assert_eq!(split.scratch_len(), args.len as usize * parts);
                let (first, last) = split.bind(core::ptr::null_mut());
                let context = LaunchContext {
                    gpu: &device,
                    function: &resources(),
                };
                assert_eq!(split.partial.name(), "clumsy_gemm_bf16_f32_parts");
                let LaunchDecision::Run(first) = split.partial.plan(&first, &(), &context).unwrap() else {
                    panic!()
                };
                let LaunchDecision::Run(last) = clumsy_gemm_sum_f32::TYPED.plan(&last, &(), &context).unwrap() else {
                    panic!()
                };
                let tiles = m.div_ceil(32) * n.div_ceil(32) * batches as u32;
                assert_eq!(first.config.workgroup_count, [tiles * parts as u32, 1, 1]);
                assert_eq!(first.config.workgroup_size, [128, 1, 1]);
                assert_eq!(last.work_items, args.len);
                let cap = if backend == Backend::Hip { 4 * 64 } else { 32 * 64 };
                assert_eq!(
                    last.config.workgroup_count,
                    [(args.len.div_ceil(128) as u32).min(cap), 1, 1]
                );
            }
        }
        let args = dense_args(512, 48, 5120, true);
        let hip = backend == Backend::Hip;
        for (units, expected) in [
            (0, 0),
            (7, 0),
            (8, if hip { 2 } else { 0 }),
            (12, 2),
            (16, if hip { 4 } else { 2 }),
            (32, 4),
        ] {
            let mut smaller = image;
            smaller.gpu.compute_unit_count = units;
            let split = select_bf16_f32(&args, Some(&smaller)).split;
            let parts = split.map_or(0, |s| s.scratch_len() / args.len as usize);
            assert_eq!(parts, if fast { expected } else { 0 });
        }
    }
}

#[test]
fn gemm_bf16_split_k_ranks_staging_against_vectors_and_direct_tiles() {
    use clumsy_compute::ops::NumericalPolicy;
    use clumsy_kernels_nn::gemm::select_bf16_f32;

    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    for (backend, units) in [(Backend::Cuda, 76), (Backend::Hip, 64)] {
        let image = HalfImage {
            packed_bf16: true,
            split_bf16: true,
            split_bf16_f32: true,
            split_packed_bf16_f32: true,
            split_bt_words: true,
            split_edges: true,
            split_wave: backend == Backend::Hip,
            ..compact(Gpu {
                backend,
                compute_unit_count: units,
                ..gpu()
            })
        };
        // The edge worker reuses B across all five rows and can split
        // an incomplete K panel, beating both GEMV and direct packets.
        let args = Bf16Args {
            gemm: dense_args(5, 608, 5568, false),
            bias: Global::new(core::ptr::null()),
            bias_stride: 0,
        };
        let bf = select_bf16(&args, Some(&image));
        let fp = select_bf16_f32(&dense_args(5, 608, 5568, false), Some(&image));
        assert_eq!(bf.direct.name(), "clumsy_gemm_bf16_packed_32x32");
        let previous = select_bf16(&args, Some(&compact(image.gpu)));
        assert_eq!(previous.direct.name() == "clumsy_gemv_bf16", fast);
        assert_eq!(fp.direct.name() == "clumsy_gemv_bf16_f32", fast);
        assert_eq!(bf.split.is_some(), fast);
        assert_eq!(fp.split.is_some(), fast);
        if fast {
            let (bf, fp) = (bf.split.unwrap(), fp.split.unwrap());
            assert_eq!(bf.partial.name(), "clumsy_gemm_bf16_f32_edge_parts");
            assert_eq!(fp.partial.name(), bf.partial.name());
            assert_eq!(bf.scratch_len(), 8 * 5 * 608);
            assert_eq!(fp.scratch_len(), 4 * 5 * 608);

            // 90 square tiles. HIP has 48 paired jobs per plane, including
            // the short pair. CUDA can keep K64 copies only with halves.
            let mut staggered = dense_args(192, 480, 3200, true);
            staggered.rhs_strides[1] += 6;
            let plan = select_bf16_f32(&staggered, Some(&image)).split.unwrap();
            assert_eq!(plan.partial.name(), "clumsy_gemm_bf16_f32_bt_word_parts");
            let (parts, jobs) = if backend == Backend::Hip { (4, 192) } else { (2, 180) };
            assert_eq!(plan.scratch_len(), parts * 192 * 480);
            let (first, _) = plan.bind(core::ptr::null_mut());
            let context = LaunchContext {
                gpu: &image.gpu,
                function: &resources(),
            };
            let LaunchDecision::Run(run) = plan.partial.plan(&first, &(), &context).unwrap() else {
                panic!()
            };
            assert_eq!(run.config.workgroup_count, [jobs, 1, 1]);

            // Two whole K64 halves vs four masked quarters. With a
            // partial tile of A, row-major B dominates the copies.
            if backend == Backend::Cuda {
                let mut short = dense_args(8, 1504, 2944, false);
                short.lhs_strides[0] += 8;
                short.rhs_strides[0] += 8;
                let halves = select_bf16_f32(&short, Some(&image)).split.unwrap();
                assert_eq!(halves.scratch_len(), 2 * 8 * 1504);
                assert_eq!(halves.partial.name(), "clumsy_gemm_bf16_f32_packed_parts");

                // Five rounds of word quarters vs three of halves.
                let mut gemm = dense_args(160, 544, 3584, false);
                gemm.rhs_strides[0] += 4;
                let split = select_bf16(&Bf16Args { gemm, ..args }, Some(&image)).split.unwrap();
                assert_eq!(split.partial.name(), "clumsy_gemm_bf16_f32_edge_parts");
                assert_eq!(split.scratch_len(), 4 * 160 * 544);

                // Past two grids, a short final column of 64² tiles can
                // still cost more jobs than the reuse saves. K32 packets
                // remain available when K64 would require a gather.
                for (m, n, k, lda, ldb, large) in [
                    (256, 640, 3584, 3584, 644, true),
                    (320, 608, 4096, 4096, 608, true),
                    (320, 608, 4096, 4096, 612, false),
                    (320, 608, 4096, 4104, 612, true),
                    (320, 608, 4128, 4128, 612, true),
                    (2560, 64, 3200, 3200, 68, false),
                ] {
                    let mut gemm = dense_args(m, n, k, false);
                    gemm.lhs_strides[0] = lda;
                    gemm.rhs_strides[0] = ldb;
                    let plan = select_bf16(&Bf16Args { gemm, ..args }, Some(&image));
                    let expected = if large {
                        "clumsy_gemm_bf16_packed_64x64"
                    } else {
                        "clumsy_gemm_bf16_packed_32x32"
                    };
                    assert_eq!(plan.direct.name(), expected, "{m}×{n}×{k} pitches {lda}/{ldb}");
                    assert!(plan.split.is_none());
                }

                // Five rounds of masked halves vs three of direct words.
                let mut gemm = dense_args(2528, 64, 4352, false);
                gemm.rhs_strides[0] += 4;
                let halves = select_bf16(&Bf16Args { gemm, ..args }, Some(&image)).split.unwrap();
                assert_eq!(halves.partial.name(), "clumsy_gemm_bf16_f32_edge_parts");
                assert_eq!(halves.scratch_len(), 2 * 2528 * 64);

                // 114 tiles on 76 SMs: halves fit in three rounds. Only
                // the narrow B copies repay a split above one direct grid.
                for (n, pitch, split) in [(608, 608, false), (608, 612, true), (640, 644, false)] {
                    let mut gemm = dense_args(192, n, 3328, false);
                    gemm.rhs_strides[0] = pitch;
                    let plan = select_bf16(&Bf16Args { gemm, ..args }, Some(&image));
                    assert_eq!(plan.split.is_some(), split, "N={n} pitch={pitch}");
                }
            } else {
                // A third 32-column tile with no partner. Only real cells
                // count when comparing the direct grid with register tiles.
                for (m, n, k, split) in [(1392, 80, 3968, true), (1600, 96, 2048, false)] {
                    let input = Bf16Args {
                        gemm: dense_args(m, n, k, false),
                        ..args
                    };
                    assert_eq!(select_bf16(&input, Some(&image)).split.is_some(), split);
                }
            }

            // 24 output tiles. Extra masked groups cross an SM round
            // on CUDA. On HIP four planes already feed 384 wave jobs.
            let whole = Bf16Args {
                gemm: dense_args(256, 96, 4992, true),
                ..args
            };
            let split = select_bf16(&whole, Some(&image)).split.unwrap();
            let (worker, planes) = match backend {
                Backend::Cuda => ("clumsy_gemm_bf16_f32_packed_parts", 2),
                Backend::Hip => ("clumsy_gemm_bf16_f32_wave_parts", 4),
            };
            assert_eq!(split.partial.name(), worker);
            assert_eq!(split.scratch_len(), planes * 256 * 96);
        }

        // Too large even for two planes: trade a smaller grid for reuse.
        let tall = select_bf16_f32(&dense_args(512, 704, 640, false), Some(&image));
        assert_eq!(tall.direct.name() == "clumsy_gemm_bf16_f32_128x64", fast);
        assert!(tall.split.is_none());
        let bt = Bf16Args {
            gemm: dense_args(896, 1536, 704, true),
            ..args
        };
        let direct = select_bf16(&bt, Some(&image));
        assert_eq!(direct.direct.name() == "clumsy_gemm_bf16_bt_128x128", fast);
        assert!(direct.split.is_none());
        let mut tail = dense_args(1103, 401, 1477, false);
        tail.lhs = Global::new(core::ptr::dangling());
        tail.rhs = Global::new(core::ptr::dangling());
        let masked = select_bf16_f32(&tail, Some(&image));
        assert_eq!(masked.direct.name() == "clumsy_gemm_bf16_f32_32x32", fast);
    }
}

#[test]
fn gemm_bf16_split_k_short_dots_use_the_available_packet_depth() {
    use clumsy_compute::{
        BF16,
        ops::NumericalPolicy,
    };
    use clumsy_kernels_nn::gemm::select_bf16_f32;

    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    for backend in [Backend::Hip, Backend::Cuda] {
        let image = HalfImage {
            split_bf16_f32: true,
            split_packed_bf16_f32: true,
            split_wave: backend == Backend::Hip,
            ..compact(Gpu {
                backend,
                compute_unit_count: 64,
                multiprocessor_count: if backend == Backend::Hip { 32 } else { 64 },
                ..gpu()
            })
        };
        let staged = if backend == Backend::Hip { 4 } else { 2 };
        for (m, n, k, bt, expected) in [
            (128, 384, 896, true, 2),
            (128, 384, 896, false, staged),
            (512, 48, 1920, false, staged),
            (512, 48, 2048, false, 4),
            (512, 42, 2048, false, 4),
            (512, 48, 2048, true, 4),
            (513, 48, 2048, false, staged),
            // HIP has four K16-aligned partitions, but only two K32.
            // CUDA has no whole K64 split here and uses a gather.
            (512, 48, 2112, true, 4),
            (512, 48, 2112, false, if backend == Backend::Hip { 2 } else { 4 }),
            (512, 43, 2048, false, 4),
        ] {
            let args = dense_args::<BF16, f32>(m, n, k, bt);
            let split = select_bf16_f32(&args, Some(&image)).split;
            let cells = split.map_or(0, |s| s.scratch_len());
            assert_eq!(
                cells,
                if fast { expected * args.len as usize } else { 0 },
                "{backend:?} {m}×{n}×{k} bt={bt}"
            );
            if let Some(split) = split {
                let wave = image.split_wave && ((m == 512 && n == 48) || (k == 896 && bt));
                if k == 896 && !wave {
                    assert_eq!(split.partial.name(), "clumsy_gemm_bf16_f32_packed_parts");
                }
                assert_eq!(split.partial.name() == "clumsy_gemm_bf16_f32_wave_parts", wave);
                if wave {
                    let context = LaunchContext {
                        gpu: &image.gpu,
                        function: &resources(),
                    };
                    let (packet, _) = split.bind(core::ptr::null_mut());
                    let LaunchDecision::Run(plan) = split.partial.plan(&packet, &(), &context).unwrap() else {
                        panic!()
                    };
                    assert_eq!(plan.config.workgroup_size, [32, 1, 1]);
                    assert_eq!(plan.config.workgroup_count, [m * n / 256 * expected as u32, 1, 1]);
                    assert_eq!(plan.config.dynamic_shared_bytes, 0);
                }
            }
        }
    }
}

#[test]
fn gemm_bf16_output_split_preserves_packed_copies_and_limits_the_grid() {
    use clumsy_compute::ops::NumericalPolicy;

    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    let image = HalfImage {
        packed_bf16: true,
        split_bf16: true,
        split_packed_bf16_f32: true,
        ..compact(gpu())
    };
    let previous = HalfImage {
        split_bf16: false,
        split_bf16_f32: true,
        ..image
    };
    let hip = HalfImage {
        gpu: Gpu {
            backend: Backend::Hip,
            compute_unit_count: 64,
            ..gpu()
        },
        ..image
    };
    // Plan only: the null input origins stand in for aligned device addresses.
    for (m, k, cuda_parts, hip_parts) in [
        (512, 2112, 0, 2), // 33 K64 panels cannot split in two on CUDA.
        (512, 4224, 2, 4), // 66 K64 panels can split in two but not four.
        (512, 5120, 4, 8),
        (896, 5120, 4, 4), // 56 tiles still fit three CUDA rounds of quarters.
        (897, 5120, 2, 4), // Two more tiles would require a fourth round.
        // Without waves, 38 or 39 pairs still fit three CU rounds of quarters.
        (1216, 5120, 2, 4),
        (1217, 5120, 0, 4),
    ] {
        let a = Bf16Args {
            gemm: dense_args(m, 48, k, false),
            bias: Global::new(core::ptr::null()),
            bias_stride: 0,
        };
        assert!(select_bf16(&a, None).split.is_none());
        assert!(select_bf16(&a, Some(&previous)).split.is_none());
        for (facts, parts) in [(&image, cuda_parts), (&hip, hip_parts)] {
            let plan = select_bf16(&a, Some(facts));
            assert_eq!(plan.direct.name(), "clumsy_gemm_bf16_packed_32x32");
            let cells = plan.split.map_or(0, |s| {
                assert_eq!(s.partial.name(), "clumsy_gemm_bf16_f32_packed_parts");
                s.scratch_len()
            });
            assert_eq!(cells, if fast { parts * a.gemm.len as usize } else { 0 }, "{m}×48×{k}");
        }
    }
}

#[test]
fn gemm_bf16_output_split_adds_strided_bias_once_before_rounding() {
    use clumsy_compute::{
        BF16,
        ops::NumericalPolicy,
    };
    use clumsy_kernels_nn::gemm::split::clumsy_gemm_sum_bf16;

    const K: usize = 4096;
    const N: usize = 9;
    #[repr(align(16))]
    struct Row([BF16; K]);
    let a = Row([BF16::from_f32(1.); K]);
    let mut b = Row([BF16::from_f32(0.); K]);
    // The last plane and the bias each add half an ulp at 1.
    b.0[0] = BF16::from_f32(1.);
    b.0[K - 1] = BF16::from_f32(1. / 256.);
    let mut bias = [BF16::from_f32(f32::NAN); N * 2];
    for col in 0..N {
        bias[2 * col] = BF16::from_f32(if col.is_multiple_of(2) { 1. / 256. } else { -1. / 256. });
    }
    let mut out = [BF16::from_f32(f32::NAN); N * N + 2];
    let mut gemm = dense_args(N as u32, N as u32, K as u32, true);
    gemm.lhs = Global::new(a.0.as_ptr());
    gemm.rhs = Global::new(b.0.as_ptr());
    gemm.lhs_strides = [0, 1];
    gemm.rhs_strides = [1, 0];
    gemm.output = Global::new_mut(out[1..].as_mut_ptr());
    let args = Bf16Args {
        gemm,
        bias: Global::new(bias.as_ptr()),
        bias_stride: 2,
    };
    let image = HalfImage {
        packed_bf16: true,
        split_bf16: true,
        split_packed_bf16_f32: true,
        ..compact(Gpu {
            backend: Backend::Hip,
            ..gpu()
        })
    };
    let Some(split) = select_bf16(&args, Some(&image)).split else {
        assert!(!matches!(NumericalPolicy::default(), NumericalPolicy::Fast));
        return;
    };
    assert_eq!(split.scratch_len(), 8 * N * N);
    let mut scratch = vec![f32::NAN; split.scratch_len()];
    let (first, last) = split.bind(scratch.as_mut_ptr());
    // SAFETY: broadcast aligned rows, whole panels, disjoint planes and
    // output. Every other bias cell is readable through the last column.
    unsafe {
        split.partial.dispatch(first);
        clumsy_gemm_sum_bf16::TYPED.dispatch(last);
    }
    assert!(out[0].to_f32().is_nan() && out[N * N + 1].to_f32().is_nan());
    for (i, v) in out[1..=N * N].iter().enumerate() {
        assert_eq!(v.to_f32(), if (i % N).is_multiple_of(2) { 1. + 1. / 128. } else { 1. });
    }
}

#[test]
fn gemm_bf16_split_k_checks_both_packet_orders_and_whole_partitions() {
    use clumsy_compute::{
        BF16,
        ops::NumericalPolicy,
    };
    use clumsy_kernels_nn::gemm::{
        GemmArgs,
        select_bf16_f32,
        split::clumsy_gemm_bf16_f32_packed_parts,
    };

    if !matches!(NumericalPolicy::default(), NumericalPolicy::Fast) {
        return;
    }
    for backend in [Backend::Cuda, Backend::Hip] {
        let device = Gpu { backend, ..gpu() };
        let image = HalfImage {
            split_bf16_f32: true,
            split_packed_bf16_f32: true,
            ..compact(device)
        };
        let context = LaunchContext {
            gpu: &device,
            function: &resources(),
        };
        let worker = clumsy_gemm_bf16_f32_packed_parts::TYPED;
        let words = clumsy_kernels_nn::gemm::split::clumsy_gemm_bf16_f32_bt_word_parts::TYPED;
        let with_words = HalfImage {
            split_bt_words: true,
            ..image
        };
        // Origins stand in for device addresses. Both workers admit the
        // transposed views; the choice must not change partitioning.
        let offset = Global::new(core::ptr::without_provenance::<BF16>(16));
        let shifted_inputs = |bt| GemmArgs {
            lhs: offset,
            rhs: offset,
            ..dense_args::<BF16, f32>(512, 64, 5120, bt)
        };
        let pitched = |m, n| GemmArgs {
            lhs_strides: [5128, 1],
            rhs_strides: [1, 5128],
            ..dense_args::<BF16, f32>(m, n, 5120, true)
        };
        let aligned = dense_args(512, 64, 5120, true);
        let cuda = backend == Backend::Cuda;
        for (view, prefer) in [
            (pitched(512, 64), cuda),
            (shifted_inputs(true), cuda),
            (shifted_inputs(false), false),
            (GemmArgs { lhs: offset, ..aligned }, false),
            (GemmArgs { rhs: offset, ..aligned }, false),
            (pitched(512, 16), false),
            (pitched(128, 64), false), // Only 32 groups on 76 SMs.
            (pitched(320, 64), false), // 80 groups leave a thin second pass.
            (pitched(640, 64), cuda),  // Two full passes before the tail.
            (pitched(928, 64), cuda),  // 116 groups on CUDA after switching to halves.
        ] {
            let base = select_bf16_f32(&view, Some(&image)).split.unwrap();
            let selected = select_bf16_f32(&view, Some(&with_words)).split.unwrap();
            assert_eq!(base.partial.name(), worker.name());
            let expected = if prefer { words } else { worker };
            assert_eq!(selected.partial.name(), expected.name());
            assert_eq!(selected.scratch_len(), base.scratch_len());
        }
        let args = dense_args::<BF16, f32>(512, 42, 5120, true);
        let nn = dense_args::<BF16, f32>(512, 48, 5120, false);
        let shifted = Global::new(core::ptr::dangling::<BF16>());
        let padded = GemmArgs {
            rhs_strides: [1, 5122],
            ..args
        };
        for (view, packed) in [
            (args, true),
            (padded, false),
            // Whole K16 quarters on HIP, but not even K64 halves on CUDA.
            (dense_args(512, 42, 2112, true), backend == Backend::Hip),
            // 1040 terms: whole K16s only. HIP needs K32 for row-major B.
            (dense_args(512, 42, 2080, true), backend == Backend::Hip),
            (dense_args(512, 42, 2080, false), false),
            (dense_args(512, 42, 2049, true), false),
            (nn, true),
            (dense_args(512, 64, 5120, false), true),
            (dense_args(512, 42, 5120, false), true),
            (dense_args(512, 43, 5120, false), false),
            (dense_args(512, 48, 2112, false), backend == Backend::Hip),
            (GemmArgs { rhs: shifted, ..nn }, false),
            (
                GemmArgs {
                    rhs_strides: [49, 1],
                    ..nn
                },
                false,
            ),
            (
                GemmArgs {
                    rhs_strides: [96, 2],
                    ..nn
                },
                false,
            ),
            (
                GemmArgs {
                    rhs_strides: [48, 1],
                    ..args
                },
                true,
            ),
            (GemmArgs { lhs: shifted, ..args }, false),
            (GemmArgs { rhs: shifted, ..args }, false),
            (
                GemmArgs {
                    rhs_strides: [1, 5121],
                    ..args
                },
                false,
            ),
        ] {
            let split = select_bf16_f32(&view, Some(&image)).split.unwrap();
            let (packet, _) = split.bind(core::ptr::null_mut());
            assert_eq!(split.partial.name() == worker.name(), packed);
            assert_eq!(worker.plan(&packet, &(), &context).is_ok(), packed);
            let selected = select_bf16_f32(&view, Some(&with_words)).split.unwrap();
            let needs_words = view.rhs_strides == padded.rhs_strides;
            assert_eq!(selected.partial.name() == words.name(), needs_words);
            assert_eq!(selected.scratch_len(), split.scratch_len());
            let supports_words = needs_words || (packed && view.rhs_strides[0] == 1);
            assert_eq!(words.plan(&packet, &(), &context).is_ok(), supports_words);
            let LaunchDecision::Run(plan) = split.partial.plan(&packet, &(), &context).unwrap() else {
                panic!()
            };
            let bytes = match (backend, packed) {
                (Backend::Cuda, true) => 24576,
                (Backend::Cuda, false) => 4096,
                (Backend::Hip, true) if view.rhs_strides[0] != 1 => 4096,
                (Backend::Hip, true) if view.k.is_multiple_of(128) => 6144,
                _ => 2048,
            };
            assert_eq!(plan.config.dynamic_shared_bytes, bytes);
        }
    }
}

#[test]
fn gemm_bf16_hip_pairs_packed_column_tiles_unless_a_wave_can_skip_padding() {
    use clumsy_compute::{
        BF16,
        ops::NumericalPolicy,
    };
    use clumsy_kernels_nn::gemm::{
        GemmArgs,
        select_bf16_f32,
        split::clumsy_gemm_bf16_f32_packed_parts,
    };

    if !matches!(NumericalPolicy::default(), NumericalPolicy::Fast) {
        return;
    }
    let device = Gpu {
        backend: Backend::Hip,
        compute_unit_count: 64,
        multiprocessor_count: 32,
        ..gpu()
    };
    let image = HalfImage {
        split_bf16_f32: true,
        split_packed_bf16_f32: true,
        ..compact(device)
    };
    let context = LaunchContext {
        gpu: &device,
        function: &resources(),
    };
    let check = |args: GemmArgs<BF16, BF16, f32>, groups, kib: usize| {
        let split = select_bf16_f32(&args, Some(&image)).split.unwrap();
        assert_eq!(split.scratch_len(), 2 * args.len as usize);
        if args.rhs_strides[0] == 1 {
            // The K16 worker and general fallback both use 2 KiB.
            assert_eq!(split.partial.name(), clumsy_gemm_bf16_f32_packed_parts::TYPED.name());
        }
        let (packet, _) = split.bind(core::ptr::null_mut());
        let LaunchDecision::Run(plan) = split.partial.plan(&packet, &(), &context).unwrap() else {
            panic!()
        };
        assert_eq!(plan.config.workgroup_count, [groups, 1, 1]);
        assert_eq!(plan.config.dynamic_shared_bytes, kib * 1024);
    };
    // Two planes. One more row reaches three 32×32 groups per physical CU.
    for (m, n, pitch, groups, kib) in [
        (1504, 48, 48, 188, 4),
        (1504, 42, 42, 188, 4),
        (1505, 48, 48, 96, 6),
        (1505, 48, 50, 96, 6),
        (1505, 42, 48, 96, 6),
        (1505, 42, 42, 96, 6),
        // An odd width or pitch still needs the general worker. Keep
        // both outputs above the four-plane budget to compare halves.
        (2209, 45, 46, 280, 2),
        (2241, 44, 45, 284, 2),
        (1024, 80, 80, 192, 4),
        (160, 544, 548, 90, 6), // Nine pairs per row, including the short last pair.
        (2048, 48, 48, 128, 6), // No wave entry in this image.
        (2048, 64, 64, 128, 6),
    ] {
        let mut args = dense_args::<BF16, f32>(m, n, 2048, false);
        args.rhs_strides[0] = pitch;
        check(args, groups, kib);
    }
    // With no register tile, even two planes can share A and stage K32.
    check(dense_args(1504, 43, 2048, true), 94, 6);
    check(dense_args(1505, 43, 2048, true), 96, 6);
    check(dense_args(2048, 64, 2048, true), 128, 6);
    check(dense_args(1024, 80, 2048, true), 128, 6);
    // Two halves of 65 K16s cannot use K32.
    check(dense_args(2048, 64, 2080, true), 256, 2);

    // A wave skips padding. Doubling the rows of A can fill a grid of
    // pairs without changing the number of 32×32 tiles or the K split.
    let image = HalfImage {
        packed_bf16: true,
        split_bf16: true,
        split_edges: true,
        split_wave: true,
        ..image
    };
    let wave = clumsy_kernels_nn::gemm::split::clumsy_gemm_bf16_f32_wave_parts::TYPED;
    let edge = clumsy_kernels_nn::gemm::split::clumsy_gemm_bf16_f32_edge_parts::TYPED;
    let pair = clumsy_gemm_bf16_f32_packed_parts::TYPED;
    for (m, n, k, strides, parts, worker) in [
        (2048, 48, 2048, [48, 1], 2, wave),
        (2048, 48, 2048, [64, 1], 2, pair),
        (2048, 48, 2048, [1, 2048], 2, pair),
        (288, 544, 2048, [1, 2048], 2, pair), // 17 column tiles still save eight A reads.
        (2048, 64, 2048, [64, 1], 2, pair),
        (512, 48, 4096, [48, 1], 8, pair),
        (512, 48, 8192, [48, 1], 8, wave),
        (16, 1504, 2944, [1512, 1], 4, wave),
        (32, 1504, 2944, [1512, 1], 4, pair),
        // One row of 36 tiles: keep splitting past half a grid.
        (8, 1136, 1824, [1136, 1], 4, edge),
        (8, 1136, 1824, [1, 1824], 4, edge),
        // Whole K16 halves vs masked quarters. NN needs padding to save.
        (80, 672, 1568, [672, 1], 2, wave),
        (64, 672, 2080, [672, 1], 4, edge),
        (64, 672, 2080, [1, 2080], 2, wave),
        (80, 672, 2112, [1, 2112], 4, wave),
    ] {
        let mut gemm = dense_args(m, n, k, false);
        gemm.rhs_strides = strides;
        let args = Bf16Args {
            gemm,
            bias: Global::new(core::ptr::null()),
            bias_stride: 0,
        };
        let split = select_bf16(&args, Some(&image)).split.unwrap();
        assert_eq!(split.scratch_len(), parts * gemm.len as usize);
        assert_eq!(split.partial.name(), worker.name(), "{m}×{n}×{k} {strides:?}");
    }
}

#[test]
fn gemm_bf16_split_k_packed_keeps_the_same_planes_through_both_output_tails() {
    use clumsy_compute::{
        BF16,
        ops::NumericalPolicy,
    };
    use clumsy_kernels_nn::gemm::{
        select_bf16_f32,
        split::clumsy_gemm_bf16_f32_packed_parts,
    };

    // An odd number of K32 groups per quarter. Distinct columns, K
    // quarters and rows make a misplaced packet visible in the partials.
    const K: usize = 2176;
    const PITCH: usize = K + 8;
    #[derive(Clone)]
    #[repr(align(16))]
    struct Row([BF16; PITCH]);
    let mut a = vec![Row([BF16::from_f32(f32::NAN); PITCH]); 17];
    for (r, row) in a.iter_mut().enumerate() {
        row.0[..K].fill(BF16::from_f32(0.0));
        for part in 0..4 {
            row.0[part * (K / 4) + r * 31] = BF16::from_f32(1.0);
        }
    }
    // The same logical values cover transposed B, aligned rows, and
    // a pitch or valid width that supports only two BF16s per packet.
    for (m, n, strides) in [
        (17, 31, [1, PITCH]),
        (17, 35, [1, PITCH]),
        (17, 31, [1, K + 2]),
        (17, 35, [1, K + 2]),
        (17, 26, [26, 1]),
        (17, 48, [56, 1]),
        (17, 42, [42, 1]),
        (17, 34, [40, 1]),
        (17, 48, [50, 1]),
        (16, 48, [50, 1]),
        (16, 48, [1, PITCH]),
        (16, 48, [1, K + 2]),
    ] {
        let image = HalfImage {
            split_bf16_f32: true,
            split_packed_bf16_f32: true,
            split_bt_words: true,
            split_wave: true,
            ..compact(Gpu {
                backend: Backend::Hip,
                // Two CUs pair neighboring tiles. With three, the 16-row
                // cases can use a wave per full tile instead.
                compute_unit_count: if m == 16 { 3 } else { 2 },
                ..gpu()
            })
        };
        let [ks, ns] = strides;
        let len = (K - 1) * ks + (n - 1) * ns + 1;
        let mut buf = vec![BF16::from_f32(f32::NAN); len + 7];
        let start = buf.as_ptr().align_offset(16);
        let b = &mut buf[start..start + len];
        for c in 0..n {
            for k in 0..K {
                b[k * ks + c * ns] = BF16::from_f32((c + k % 67 + 40 * (k / (K / 4))) as f32);
            }
        }
        let mut args = dense_args(m as u32, n as u32, K as u32, ks == 1);
        args.lhs = Global::new(a.as_ptr().cast());
        args.rhs = Global::new(b.as_ptr());
        args.lhs_strides = [PITCH as u32, 1];
        args.rhs_strides = strides.map(|s| s as u32);
        let Some(split) = select_bf16_f32(&args, Some(&image)).split else {
            assert!(!matches!(NumericalPolicy::default(), NumericalPolicy::Fast));
            return;
        };
        let expected = if ns == K + 2 {
            clumsy_kernels_nn::gemm::split::clumsy_gemm_bf16_f32_bt_word_parts::TYPED
        } else if m == 16 {
            clumsy_kernels_nn::gemm::split::clumsy_gemm_bf16_f32_wave_parts::TYPED
        } else {
            clumsy_gemm_bf16_f32_packed_parts::TYPED
        };
        assert_eq!(split.partial.name(), expected.name());
        let mut scratch = vec![f32::NAN; split.scratch_len() + 2];
        let (packet, _) = split.bind(scratch[1..].as_mut_ptr());
        // SAFETY: aligned rows, disjoint guarded planes, full K panels in each partition.
        unsafe { split.partial.dispatch(packet) };
        assert_eq!(split.scratch_len(), 4 * m * n);
        assert!(scratch[0].is_nan() && scratch[1 + 4 * m * n].is_nan());
        for part in 0..4 {
            for r in 0..m {
                let k = part * (K / 4) + r * 31;
                for c in 0..n {
                    assert_eq!(scratch[1 + (part * m + r) * n + c], (c + k % 67 + 40 * part) as f32);
                }
            }
        }
    }
}

#[test]
fn gemm_bf16_split_edges_keep_the_general_k16_boundaries() {
    use clumsy_compute::{
        BF16,
        ops::NumericalPolicy,
    };
    use clumsy_kernels_nn::gemm::{
        select_bf16_f32,
        split::clumsy_gemm_bf16_f32_edge_parts,
    };

    if !matches!(NumericalPolicy::default(), NumericalPolicy::Fast) {
        return;
    }
    let image = HalfImage {
        split_bf16_f32: true,
        split_edges: true,
        ..compact(gpu())
    };
    let old = HalfImage {
        split_edges: false,
        ..image
    };
    let worker = clumsy_gemm_bf16_f32_edge_parts::TYPED;
    let (m, n, k) = (17, 35, 4097);
    let (a_pitch, len) = (4104, m * n);
    let padded = |size: usize| vec![BF16::from_f32(f32::NAN); size + 7];
    let mut a = padded(m * a_pitch);
    let start = a.as_ptr().align_offset(16);
    let a = &mut a[start..start + m * a_pitch];
    for row in a.chunks_exact_mut(a_pitch) {
        row[..k].fill(BF16::from_f32(1.0));
    }
    for [ks, ns] in [[36, 1], [1, 4098]] {
        let mut b = padded((k - 1) * ks + (n - 1) * ns + 2);
        let start = b.as_ptr().align_offset(16);
        let b = &mut b[start..];
        // Distinguish the middle planes, which both have 64 K16 steps.
        let depths = [1040, 1024, 1024, 1009];
        let mut start = 0;
        for (part, depth) in depths.into_iter().enumerate() {
            for i in start..start + depth {
                for j in 0..n {
                    b[i * ks + j * ns] = BF16::from_f32(((j + 1) * (part + 1)) as f32);
                }
            }
            start += depth;
        }
        let mut args = dense_args(m as u32, n as u32, k as u32, ks == 1);
        args.lhs = Global::new(a.as_ptr());
        args.rhs = Global::new(b.as_ptr());
        args.lhs_strides = [a_pitch as u32, 1];
        args.rhs_strides = [ks as u32, ns as u32];
        let prior = select_bf16_f32(&args, Some(&old)).split.unwrap();
        let split = select_bf16_f32(&args, Some(&image)).split.unwrap();
        assert_ne!(prior.partial.name(), worker.name());
        assert_eq!(split.partial.name(), worker.name());
        assert_eq!(split.scratch_len(), 4 * len);
        let mut scratch = vec![f32::NAN; 4 * len + 2];
        let (packet, _) = split.bind(scratch[1..].as_mut_ptr());
        let context = LaunchContext {
            gpu: &image.gpu,
            function: &resources(),
        };
        assert!(worker.plan(&packet, &(), &context).is_ok());
        // The view is still a legal gather after shifting the B origin.
        args.rhs = Global::new(b.as_ptr().wrapping_add(1));
        let shifted = select_bf16_f32(&args, Some(&image)).split.unwrap();
        assert_eq!(shifted.partial.name(), prior.partial.name());
        let (invalid, _) = shifted.bind(core::ptr::null_mut());
        assert!(worker.plan(&invalid, &(), &context).is_err());
        // SAFETY: aligned, padded inputs and four disjoint guarded planes.
        unsafe { split.partial.dispatch(packet) };
        assert!(scratch[0].is_nan() && scratch[1 + 4 * len].is_nan());
        for (part, plane) in scratch[1..].chunks_exact(len).enumerate() {
            for (i, &x) in plane.iter().enumerate() {
                assert_eq!(x, ((i % n + 1) * (part + 1) * depths[part]) as f32);
            }
        }
    }
}

#[test]
fn gemm_bf16_split_k_keeps_batch_axes_and_the_final_short_panel() {
    use clumsy_compute::{
        BF16,
        ops::NumericalPolicy,
    };
    use clumsy_kernels_nn::gemm::{
        select_bf16_f32,
        split::clumsy_gemm_sum_f32,
    };

    let image = HalfImage {
        split_bf16_f32: true,
        split_packed_bf16_f32: true,
        ..compact(gpu())
    };
    // Broadcast A, reverse the sign of the second B and leave holes between
    // K terms. One CPU group strides across batches, columns and planes.
    for (units, k, depths) in [(2, 2049, &[1040, 1009][..]), (4, 4097, &[1040, 1024, 1024, 1009][..])] {
        let mut image = image;
        image.gpu.compute_unit_count = units;
        let (m, n) = (9, 33);
        let mut a = vec![BF16::from_f32(f32::NAN); 2 * k * m];
        let mut b = vec![BF16::from_f32(f32::NAN); 4 * k * n];
        for x in a.iter_mut().step_by(2) {
            *x = BF16::from_f32(1.0);
        }
        for (i, x) in b.iter_mut().step_by(2).enumerate() {
            *x = BF16::from_f32(if i < k * n { 1.0 } else { -1.0 });
        }
        let axes = [2, 0, (2 * k * n) as u64];
        let len = 2 * m * n;
        let mut out = vec![f32::NAN; len + 2];
        let mut args = dense_args(m as u32, n as u32, k as u32, true);
        args.len = len as u64;
        args.batch_rank = 1;
        args.axes = Global::new(axes.as_ptr());
        args.lhs = Global::new(a.as_ptr());
        args.rhs = Global::new(b.as_ptr());
        args.output = Global::new_mut(out[1..].as_mut_ptr());
        args.lhs_strides = [2 * k as u32, 2];
        args.rhs_strides = [2, 2 * k as u32];
        let plan = select_bf16_f32(&args, Some(&image));
        if let Some(split) = plan.split {
            let mut scratch = vec![f32::NAN; split.scratch_len() + 2];
            let (first, last) = split.bind(scratch[1..].as_mut_ptr());
            // SAFETY: full input spans above, disjoint guarded scratch and output.
            unsafe { split.partial.dispatch(first) };
            assert!(out.iter().all(|x| x.is_nan()));
            assert_eq!(split.scratch_len(), len * depths.len());
            for (part, &depth) in depths.iter().enumerate() {
                for i in 0..len {
                    assert_eq!(
                        scratch[1 + part * len + i],
                        if i < m * n { depth } else { -depth } as f32
                    );
                }
            }
            assert!(scratch[0].is_nan() && scratch[1 + split.scratch_len()].is_nan());
            // SAFETY: all planes above are initialized and still live.
            unsafe { clumsy_gemm_sum_f32::TYPED.dispatch(last) };
        } else {
            assert!(!matches!(NumericalPolicy::default(), NumericalPolicy::Fast));
            // SAFETY: same views, no temporary storage.
            unsafe { plan.direct.dispatch(args) };
        }
        assert!(out[0].is_nan() && out[1 + len].is_nan());
        assert!(out[1..=m * n].iter().all(|&x| x == k as f32));
        assert!(out[1 + m * n..=len].iter().all(|&x| x == -(k as f32)));
    }
}

#[test]
fn raw_fp8_checks_the_requested_export_and_sizes_both_panel_formats() {
    use clumsy_compute::nn::Gemm;
    use clumsy_kernels_nn::gemm::{
        Fp8Image,
        GemmArgs,
        select_f8e4m3fn,
        select_f8e5m2,
    };

    let partial = Fp8Image::from_exports(gpu(), |name| {
        Ok::<_, ()>(matches!(
            name,
            "clumsy_gemm_f8e4m3fn_acc32_32x32" | "clumsy_gemm_f8e5m2_acc16_32x32"
        ))
    })
    .unwrap();
    let full = Gemm::default();
    let reduced = Gemm {
        reduced_accumulator_precision: true,
        ..full
    };
    // A complete grid still cannot use an absent tile or accumulator.
    let bt = dense_args(1024, 1024, 64, true);
    let nn = dense_args(1024, 1024, 64, false);
    assert!(select_f8e4m3fn(&bt, reduced, Some(&partial)).is_none());
    assert!(select_f8e5m2(&nn, full, Some(&partial)).is_none());
    let e4 = select_f8e4m3fn(&bt, full, Some(&partial)).unwrap();
    let e5 = select_f8e5m2(&nn, reduced, Some(&partial)).unwrap();
    assert_eq!(e4.name(), "clumsy_gemm_f8e4m3fn_acc32_32x32");
    assert_eq!(e5.name(), "clumsy_gemm_f8e5m2_acc16_32x32");
    let row = dense_args(1, 512, 256, true);
    assert_eq!(select_f8e4m3fn(&row, full, Some(&partial)).unwrap().name(), e4.name());
    let only_vector = Fp8Image::from_exports(gpu(), |name| Ok::<_, ()>(name == "clumsy_gemv_f8e4m3fn_acc16")).unwrap();
    assert!(select_f8e4m3fn(&row, full, Some(&only_vector)).is_none());
    assert!(select_f8e4m3fn(&bt, reduced, Some(&only_vector)).is_none());
    let fast = matches!(
        clumsy_compute::ops::NumericalPolicy::default(),
        clumsy_compute::ops::NumericalPolicy::Fast
    );
    assert_eq!(
        select_f8e4m3fn(&row, reduced, Some(&only_vector)).map(|entry| entry.name()),
        fast.then_some("clumsy_gemv_f8e4m3fn_acc16")
    );
    for facts in [
        gpu(),
        Gpu {
            backend: Backend::Hip,
            subgroup_size: 64,
            ..gpu()
        },
    ] {
        let context = LaunchContext {
            gpu: &facts,
            function: &resources(),
        };
        for decision in [
            e4.plan(&dense_args(35, 69, 67, false), &(), &context),
            e5.plan(&dense_args(35, 69, 67, true), &(), &context),
        ] {
            let LaunchDecision::Run(plan) = decision.unwrap() else {
                panic!("nonempty FP8 product")
            };
            assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
            assert_eq!(plan.config.workgroup_count, [6, 1, 1]);
            assert_eq!(plan.config.dynamic_shared_bytes, 2048);
        }
        // Fits a widened K16 panel, but the same symbol can consume K32.
        let mut args = dense_args(1, 1, 32, false);
        args.rhs_strides[0] = 1 << 28;
        assert!(select_f8e4m3fn(&args, full, Some(&partial)).is_none());
        assert!(matches!(
            e4.plan(&args, &(), &context),
            Err(LaunchError::InvalidWork(_))
        ));
        let empty = GemmArgs { m: 0, len: 0, ..args };
        let masked = select_f8e4m3fn(&empty, full, Some(&partial)).unwrap();
        assert_eq!(masked.plan(&empty, &(), &context), Ok(LaunchDecision::Skip));
        args.k = 16;
        assert!(e4.plan(&args, &(), &context).is_ok());
    }
}

#[test]
fn raw_fp8_vector_counts_packed_loads_but_preserves_the_scalar_grid() {
    use clumsy_compute::nn::Gemm;
    use clumsy_kernels_nn::gemm::{
        Fp8Image,
        select_f8e4m3fn,
        vector::clumsy_gemv_f8e4m3fn_acc32,
    };

    let hip = Gpu {
        backend: Backend::Hip,
        compute_unit_count: 64,
        ..gpu()
    };
    let context = LaunchContext {
        gpu: &hip,
        function: &resources(),
    };
    let full = Fp8Image::from_exports(hip, |name| Ok::<_, ()>(!name.ends_with("bt_32x64"))).unwrap();
    let compact = Fp8Image::from_exports(hip, |name| {
        Ok::<_, ()>(name.contains("gemv") || name.ends_with("32x32"))
    })
    .unwrap();
    let entry = clumsy_gemv_f8e4m3fn_acc32::TYPED;
    let fast = matches!(
        clumsy_compute::ops::NumericalPolicy::default(),
        clumsy_compute::ops::NumericalPolicy::Fast
    );
    for (image, n, k, preferred) in [
        (&full, 2048, 127, false),
        (&full, 2048, 128, true),
        (&full, 4096, 128, false),
        (&compact, 4096, 128, true),
        // K256 favors a direct wave, but only on the native image.
        (&full, 4096, 256, false),
        (&compact, 4096, 256, true),
    ] {
        let args = dense_args(1, n, k, true);
        let selected = select_f8e4m3fn(&args, Gemm::default(), Some(image)).unwrap();
        assert_eq!(selected.name() == entry.name(), fast && preferred, "N={n} K={k}");
    }
    let packed = dense_args(1, 2048, 1024, true);
    let mut unaligned = packed;
    unaligned.rhs = Global::new(core::ptr::dangling());
    let mut padded = packed;
    padded.rhs_strides[1] += 1;
    // Broadcast columns use four-column strips, not four values along K.
    let mut broadcast = dense_args(1, 8192, 512, true);
    broadcast.rhs_strides[1] = 0;
    for (args, groups) in [
        (packed, 384),
        (broadcast, 512),
        (dense_args(2048, 1, 1024, false), 384),
        (unaligned, 512),
        (padded, 512),
        (dense_args(1, 2048, 1025, true), 512),
        (dense_args(1, 2048, 4096, true), 512),
    ] {
        let LaunchDecision::Run(plan) = entry.plan(&args, &(), &context).unwrap() else {
            panic!("nonempty FP8 vector")
        };
        assert_eq!(plan.config.workgroup_count, [groups, 1, 1]);
        assert_eq!(plan.work_items, 512 * 128);
    }
}

#[test]
fn raw_fp8_vectors_rank_the_bound_tile_and_reduction_work() {
    use clumsy_compute::{
        nn::Gemm,
        ops::NumericalPolicy,
    };
    use clumsy_kernels_nn::gemm::{
        Fp8Image,
        select_f8e5m2,
    };

    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    let cuda = Fp8Image::from_exports(gpu(), |_| Ok::<_, ()>(true)).unwrap();
    let hip = Fp8Image::from_exports(
        Gpu {
            backend: Backend::Hip,
            compute_unit_count: 64,
            ..gpu()
        },
        |name| Ok::<_, ()>(name.contains("acc32") || name.contains("gemv") || name.ends_with("acc16_32x32")),
    )
    .unwrap();
    let vector = |args, image, reduced| {
        let op = Gemm {
            reduced_accumulator_precision: reduced,
            ..Gemm::default()
        };
        let entry = select_f8e5m2(&args, op, image).unwrap();
        entry.name().starts_with("clumsy_gemv_")
    };

    // Five masked tiles leave most units idle. More than eight rows can
    // still favor GEMV in either order. Batches keep the general rule.
    for bt in [false, true] {
        let mut tail = dense_args(21, 131, 563, bt);
        assert_eq!(vector(tail, Some(&hip), true), fast);
        assert_eq!(vector(tail, Some(&cuda), false), fast);
        assert!(!vector(tail, None, true));
        tail.batch_rank = 1;
        tail.len *= 2;
        assert!(!vector(tail, Some(&hip), true));
    }
    // The same narrow grid has twice as many strips per unit on a smaller GPU.
    let narrow = dense_args(512, 48, 2048, false);
    let mut smaller = hip;
    smaller.gpu.compute_unit_count /= 2;
    assert_eq!(vector(narrow, Some(&hip), true), fast);
    assert!(!vector(narrow, Some(&smaller), true));
    // Only the F32 sum has a direct BT tile here.
    let stack = dense_args(4, 2048, 1408, true);
    assert!(!vector(stack, Some(&hip), false));
    assert_eq!(vector(stack, Some(&hip), true), fast);
    // Lose CUDA's pipeline, then the GEMV word load, with the same shape.
    let mut pitched = dense_args(17, 512, 256, true);
    assert!(!vector(pitched, Some(&cuda), false));
    pitched.rhs_strides[1] += 4;
    assert_eq!(vector(pitched, Some(&cuda), false), fast);
    pitched.rhs_strides[1] += 1;
    assert!(!vector(pitched, Some(&cuda), false));

    // The K32 worker can't hide as much latency as CUDA's K64 pipeline.
    assert!(!vector(dense_args(64, 128, 2048, true), Some(&cuda), false));
    assert_eq!(vector(dense_args(64, 128, 2080, true), Some(&cuda), false), fast);

    // Losing either 64-byte pitch slows the HIP square without losing
    // its 16-byte packets. Long reductions can then favor streaming.
    let bt = dense_args(64, 128, 4096, true);
    assert!(!vector(bt, Some(&hip), false));
    let mut pad_a = bt;
    pad_a.lhs_strides[0] += 32;
    assert_eq!(vector(pad_a, Some(&hip), false), fast);
    let mut pad_b = bt;
    pad_b.rhs_strides[1] += 32;
    assert_eq!(vector(pad_b, Some(&hip), false), fast);
}

#[test]
fn raw_fp8_short_nn_checks_whole_packets_and_limits_the_grid_only_for_selection() {
    use clumsy_compute::nn::Gemm;
    use clumsy_kernels_nn::gemm::{
        Fp8Image,
        GemmArgs,
        select_f8e5m2,
    };

    const SHORT: &str = "clumsy_gemm_f8e5m2_acc32_nn_32x32";
    const MASKED: &str = "clumsy_gemm_f8e5m2_acc32_32x32";
    const VECTOR: &str = "clumsy_gemv_f8e5m2_acc32";
    let hip = Gpu {
        backend: Backend::Hip,
        compute_unit_count: 64,
        ..gpu()
    };
    let context = LaunchContext {
        gpu: &hip,
        function: &resources(),
    };
    // Check the fallback tile independently of the Fast vector ranking.
    let mut image = Fp8Image::from_exports(hip, |name| Ok::<_, ()>(matches!(name, SHORT | MASKED))).unwrap();
    let choose = |args| select_f8e5m2(&args, Gemm::default(), Some(&image)).unwrap();
    let nn = dense_args(17, 96, 320, false);
    let entry = choose(nn);
    assert_eq!(entry.name(), SHORT);
    let pitched = GemmArgs {
        lhs_strides: [336, 1],
        rhs_strides: [112, 1],
        ..nn
    };
    assert_eq!(choose(pitched).name(), SHORT);
    let LaunchDecision::Run(plan) = entry.plan(&pitched, &(), &context).unwrap() else {
        panic!("nonempty short NN")
    };
    assert_eq!(plan.config.workgroup_count, [3, 1, 1]);
    assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
    assert_eq!(plan.config.dynamic_shared_bytes, 8192);
    let masked = Fp8Image::from_exports(hip, |name| Ok::<_, ()>(name == MASKED)).unwrap();
    assert_eq!(
        select_f8e5m2(&nn, Gemm::default(), Some(&masked)).unwrap().name(),
        MASKED
    );
    assert!(
        select_f8e5m2(
            &nn,
            Gemm {
                reduced_accumulator_precision: true,
                ..Gemm::default()
            },
            Some(&image)
        )
        .is_none()
    );

    for args in [
        dense_args(17, 96, 320, true),
        dense_args(33, 96, 320, false),
        dense_args(17, 80, 320, false),
        dense_args(17, 96, 288, false),
        dense_args(17, 96, 0, false),
        GemmArgs { batch_rank: 1, ..nn },
        GemmArgs { len: 2 * nn.len, ..nn },
        GemmArgs {
            lhs_strides: [320, 2],
            ..nn
        },
        GemmArgs {
            rhs_strides: [100, 1],
            ..nn
        },
        GemmArgs {
            rhs_strides: [192, 2],
            ..nn
        },
        GemmArgs {
            rhs: Global::new(core::ptr::dangling()),
            ..nn
        },
        // 31 rows of this pitch fit in a masked K32 panel; 63 do not.
        GemmArgs {
            rhs_strides: [1 << 27, 1],
            ..nn
        },
    ] {
        assert_eq!(choose(args).name(), MASKED);
        assert!(matches!(
            entry.plan(&args, &(), &context),
            Err(LaunchError::InvalidWork(_))
        ));
    }
    assert_eq!(
        entry.plan(&GemmArgs { len: 0, ..nn }, &(), &context),
        Ok(LaunchDecision::Skip)
    );

    let fast = matches!(
        clumsy_compute::ops::NumericalPolicy::default(),
        clumsy_compute::ops::NumericalPolicy::Fast
    );
    image.e5m2_acc32.vector = true;
    for (m, n, k, expected) in [
        (32, 4096, 256, SHORT),
        (32, 4128, 256, MASKED),
        (32, 1024, 192, MASKED),
        (1, 1024, 4096, SHORT),
        (1, 1056, 4096, if fast { VECTOR } else { SHORT }),
        (4, 1024, 4096, SHORT),
    ] {
        let args = dense_args(m, n, k, false);
        let selected = select_f8e5m2(&args, Gemm::default(), Some(&image)).unwrap();
        assert_eq!(selected.name(), expected, "{m}×{n}×{k}");
        assert!(matches!(entry.plan(&args, &(), &context), Ok(LaunchDecision::Run(_))));
    }
}

#[test]
fn raw_fp8_direct_bt_checks_packets_and_caps_streams_not_work() {
    use clumsy_compute::nn::Gemm;
    use clumsy_kernels_nn::gemm::{
        Fp8Image,
        GemmArgs,
        select_f8e5m2,
    };

    const DIRECT: &str = "clumsy_gemm_f8e5m2_acc32_bt_16x16";
    const MASKED: &str = "clumsy_gemm_f8e5m2_acc32_32x32";
    let hip = Gpu {
        backend: Backend::Hip,
        compute_unit_count: 64,
        ..gpu()
    };
    let context = LaunchContext {
        gpu: &hip,
        function: &resources(),
    };
    let image = Fp8Image::from_exports(hip, |name| Ok::<_, ()>(matches!(name, DIRECT | MASKED))).unwrap();
    let choose = |args| select_f8e5m2(&args, Gemm::default(), Some(&image)).unwrap();
    let bt = GemmArgs {
        lhs_strides: [304, 1],
        rhs_strides: [1, 320],
        ..dense_args(17, 80, 288, true)
    };
    let entry = choose(bt);
    assert_eq!(entry.name(), DIRECT);
    assert_eq!(select_f8e5m2(&bt, Gemm::default(), None).unwrap().name(), DIRECT);
    for (args, jobs) in [
        (bt, 10),
        (dense_args(8, 1024, 4096, true), 64),
        (dense_args(16, 512, 256, true), 32),
        (dense_args(32, 4096, 4096, true), 512),
        (dense_args(32, 4112, 4096, true), 514),
    ] {
        assert_eq!(choose(args).name(), DIRECT);
        let LaunchDecision::Run(plan) = entry.plan(&args, &(), &context).unwrap() else {
            panic!("nonempty short BT")
        };
        assert_eq!(plan.work_items, u64::from(jobs) * 32);
        assert_eq!(plan.config.workgroup_count, [jobs.min(512), 1, 1]);
        assert_eq!(plan.config.workgroup_size, [32, 1, 1]);
        assert_eq!(plan.config.dynamic_shared_bytes, 0);
    }
    let masked = Fp8Image::from_exports(hip, |name| Ok::<_, ()>(name == MASKED)).unwrap();
    assert_eq!(
        select_f8e5m2(&bt, Gemm::default(), Some(&masked)).unwrap().name(),
        MASKED
    );
    for args in [
        dense_args(17, 80, 288, false),
        dense_args(33, 80, 288, true),
        dense_args(17, 79, 288, true),
        dense_args(17, 80, 272, true),
        dense_args(17, 80, 0, true),
        GemmArgs { batch_rank: 1, ..bt },
        GemmArgs { len: 2 * bt.len, ..bt },
        GemmArgs {
            lhs_strides: [304, 2],
            ..bt
        },
        GemmArgs {
            rhs_strides: [1, 296],
            ..bt
        },
        GemmArgs {
            lhs: Global::new(core::ptr::dangling()),
            ..bt
        },
        GemmArgs {
            rhs: Global::new(core::ptr::dangling()),
            ..bt
        },
    ] {
        assert_eq!(choose(args).name(), MASKED);
        assert!(matches!(
            entry.plan(&args, &(), &context),
            Err(LaunchError::InvalidWork(_))
        ));
    }
    let short_k = dense_args(17, 80, 224, true);
    assert_eq!(choose(short_k).name(), MASKED);
    assert!(matches!(
        entry.plan(&short_k, &(), &context),
        Ok(LaunchDecision::Run(_))
    ));
    assert_eq!(
        entry.plan(&GemmArgs { len: 0, ..bt }, &(), &context),
        Ok(LaunchDecision::Skip)
    );
    let wave64 = Gpu {
        subgroup_size: 64,
        ..hip
    };
    assert!(matches!(
        entry.plan(
            &bt,
            &(),
            &LaunchContext {
                gpu: &wave64,
                ..context
            }
        ),
        Err(LaunchError::InvalidGeometry(_))
    ));
}

#[test]
fn raw_fp8_full_tiles_require_packet_views_and_their_own_export() {
    use clumsy_compute::nn::Gemm;
    use clumsy_kernels_nn::gemm::{
        Fp8Image,
        Fp8Tiles,
        GemmArgs,
        select_f8e4m3fn,
        tiles_f8e4m3fn,
    };

    let tiles = Fp8Tiles {
        vector: true,
        masked: true,
        nn_short: false,
        bt_direct: false,
        bt_short: true,
        bt_square: true,
        bt_tall: true,
        square: true,
        tall: true,
        bt: true,
        largest: true,
    };
    let empty = Fp8Image::from_exports(gpu(), |_| Ok::<_, ()>(false)).unwrap();
    let choose = |args, tiles| {
        let image = Fp8Image {
            e4m3fn_acc32: tiles,
            ..empty
        };
        select_f8e4m3fn(&args, Gemm::default(), Some(&image)).unwrap()
    };
    let bt = dense_args(1024, 1024, 128, true);
    for (args, suffix, groups, bytes) in [
        (bt, "bt_128x64", 128, 36864),
        (dense_args(1024, 1024, 128, false), "128x64", 128, 12288),
        (dense_args(1024, 1024, 96, true), "128x64", 128, 12288),
        (dense_args(128, 4096, 256, true), "bt_64x64", 128, 24576),
        (dense_args(512, 64, 2048, true), "bt_64x64", 8, 24576),
        (dense_args(128, 128, 128, true), "bt_64x64", 4, 24576),
        (dense_args(256, 512, 96, true), "64x64", 32, 8192),
        (dense_args(512, 512, 64, true), "bt_64x64", 64, 24576),
        (dense_args(512, 512, 64, false), "64x64", 64, 8192),
        (dense_args(16, 4096, 128, true), "bt_32x64", 64, 18432),
        (dense_args(17, 512, 256, true), "bt_32x64", 8, 18432),
        (dense_args(17, 512, 288, true), "32x32", 16, 2048),
    ] {
        let entry = choose(args, tiles);
        assert_eq!(entry.name(), format!("clumsy_gemm_f8e4m3fn_acc32_{suffix}"));
        let context = LaunchContext {
            gpu: &gpu(),
            function: &resources(),
        };
        if suffix.ends_with("x64") && suffix.starts_with("bt_") {
            let nn = dense_args(args.m, args.n, args.k, false);
            assert!(matches!(
                entry.plan(&nn, &(), &context),
                Err(LaunchError::InvalidWork(_))
            ));
        }
        let LaunchDecision::Run(plan) = entry.plan(&args, &(), &context).unwrap() else {
            panic!("nonempty product")
        };
        assert_eq!(plan.config.workgroup_size[0], 128);
        assert_eq!(plan.config.workgroup_count[0], groups);
        assert_eq!(plan.config.dynamic_shared_bytes, bytes);
    }
    let no_tall = Fp8Tiles {
        bt_tall: false,
        ..tiles
    };
    assert!(choose(bt, no_tall).name().ends_with("bt_64x64"));
    let no_pipeline = Fp8Tiles {
        bt_square: false,
        bt_tall: false,
        ..tiles
    };
    assert!(choose(bt, no_pipeline).name().ends_with("bt_128x128"));
    assert!(
        choose(
            bt,
            Fp8Tiles {
                bt: false,
                ..no_pipeline
            }
        )
        .name()
        .ends_with("acc32_128x64")
    );
    let context = LaunchContext {
        gpu: &gpu(),
        function: &resources(),
    };
    // The wide square is also a tuning candidate for row-major B.
    // The BT-only workers cannot transpose in registers.
    let nn = dense_args(128, 128, 128, false);
    let image = Fp8Image {
        e4m3fn_acc32: tiles,
        ..empty
    };
    let mut square = false;
    for entry in tiles_f8e4m3fn(&nn, Gemm::default(), &image) {
        assert!(matches!(entry.plan(&nn, &(), &context), Ok(LaunchDecision::Run(_))));
        square |= entry.name().ends_with("bt_128x128");
    }
    assert!(square);
    for bt in [bt, dense_args(17, 512, 256, true)] {
        let entry = choose(bt, tiles);
        assert_eq!(
            entry.plan(&GemmArgs { len: 0, ..bt }, &(), &context),
            Ok(LaunchDecision::Skip)
        );
        for args in [
            GemmArgs {
                lhs: Global::new(core::ptr::dangling()),
                ..bt
            },
            GemmArgs {
                rhs: Global::new(core::ptr::dangling()),
                ..bt
            },
            GemmArgs {
                lhs_strides: [136, 1],
                ..bt
            },
            GemmArgs {
                rhs_strides: [1, 136],
                ..bt
            },
            GemmArgs {
                rhs_strides: [2, 256],
                ..bt
            },
            GemmArgs {
                lhs_strides: [256, 2],
                ..bt
            },
            GemmArgs { k: 0, ..bt },
            GemmArgs { k: 127, ..bt },
            GemmArgs { batch_rank: 1, ..bt },
            GemmArgs { len: bt.len * 2, ..bt },
            dense_args(17, 512, 288, true),
            dense_args(33, bt.n, bt.k, true),
            dense_args(bt.m, bt.n - 32, bt.k, true),
        ] {
            let tiled = Fp8Tiles { vector: false, ..tiles };
            assert!(choose(args, tiled).name().ends_with("32x32"));
            assert!(matches!(
                entry.plan(&args, &(), &context),
                Err(LaunchError::InvalidWork(_))
            ));
        }
    }
}

#[test]
fn raw_fp8_large_tiles_share_their_plan_and_selection_geometry() {
    use clumsy_compute::nn::Gemm;
    use clumsy_kernels_nn::gemm::{
        Fp8Image,
        GemmArgs,
        select_f8e4m3fn,
    };

    let cuda = gpu();
    let hip = Gpu {
        backend: Backend::Hip,
        compute_unit_count: 64,
        ..cuda
    };
    let full = Gemm::default();
    let reduced = Gemm {
        reduced_accumulator_precision: true,
        ..full
    };
    let bt = dense_args(2048, 1024, 768, true);
    for (gpu, op, args, suffix, groups, width, shared) in [
        (cuda, full, bt, "bt_128x64", 256, 128, 36864),
        (cuda, reduced, bt, "bt_128x64", 256, 128, 36864),
        (cuda, full, dense_args(2048, 1024, 800, true), "128x64", 256, 128, 12288),
        (
            cuda,
            reduced,
            dense_args(2048, 1024, 800, true),
            "256x128",
            64,
            256,
            24576,
        ),
        (
            cuda,
            reduced,
            dense_args(2048, 1024, 768, false),
            "128x64",
            256,
            128,
            12288,
        ),
        (
            cuda,
            reduced,
            dense_args(2048, 2048, 768, false),
            "256x128",
            128,
            256,
            24576,
        ),
        (
            cuda,
            full,
            dense_args(2048, 2048, 768, false),
            "128x64",
            512,
            128,
            12288,
        ),
        (
            cuda,
            full,
            dense_args(2560, 1024, 768, true),
            "bt_128x64",
            320,
            128,
            36864,
        ),
        // The masked grid fits in one CUDA pass at 76 groups, but not 80.
        (cuda, full, dense_args(64, 1216, 96, false), "32x32", 76, 128, 2048),
        (cuda, full, dense_args(256, 320, 96, false), "64x64", 20, 128, 8192),
        (hip, full, dense_args(128, 64, 1408, true), "bt_64x64", 2, 128, 4096),
        (hip, full, dense_args(512, 1024, 384, true), "bt_64x64", 128, 128, 4096),
        (hip, full, dense_args(512, 1024, 384, false), "64x64", 128, 128, 4096),
        (hip, full, dense_args(768, 1024, 384, false), "128x64", 96, 128, 6144),
        (hip, full, dense_args(1024, 1024, 96, true), "bt_128x128", 64, 256, 8192),
        (hip, full, dense_args(512, 512, 96, true), "bt_64x64", 64, 128, 4096),
        (hip, full, dense_args(2048, 1024, 96, false), "256x128", 64, 256, 12288),
        (hip, full, bt, "256x128", 64, 256, 12288),
    ] {
        let image = Fp8Image::from_exports(gpu, |_| Ok::<_, ()>(true)).unwrap();
        let entry = select_f8e4m3fn(&args, op, Some(&image)).unwrap();
        assert!(entry.name().ends_with(suffix), "{}", entry.name());
        let context = LaunchContext {
            gpu: &gpu,
            function: &resources(),
        };
        let LaunchDecision::Run(plan) = entry.plan(&args, &(), &context).unwrap() else {
            panic!("nonempty product")
        };
        assert_eq!(plan.config.workgroup_size[0], width);
        assert_eq!(plan.config.workgroup_count[0], groups);
        assert_eq!(plan.config.dynamic_shared_bytes, shared);
    }
    let mut image = Fp8Image::from_exports(cuda, |_| Ok::<_, ()>(true)).unwrap();
    // Force the wider alternative and exercise its own depth and offset limits.
    image.e4m3fn_acc32.bt_square = false;
    image.e4m3fn_acc32.bt_tall = false;
    let entry = select_f8e4m3fn(&bt, full, Some(&image)).unwrap();
    assert!(entry.name().ends_with("256x128"));
    let context = LaunchContext {
        gpu: &cuda,
        function: &resources(),
    };
    for args in [
        dense_args(2048, 1024, 800, true),
        GemmArgs {
            lhs_strides: [1 << 25, 1],
            ..bt
        },
    ] {
        assert!(entry.plan(&args, &(), &context).is_err());
        assert_ne!(select_f8e4m3fn(&args, full, Some(&image)).unwrap().name(), entry.name());
    }
    image.e4m3fn_acc32.largest = false;
    assert!(
        select_f8e4m3fn(&bt, full, Some(&image))
            .unwrap()
            .name()
            .ends_with("bt_128x128")
    );
}

#[test]
fn gemv_reuses_short_hip_grids_without_losing_logical_work() {
    use clumsy_kernels_nn::gemm::vector::clumsy_gemv_f32;

    for (backend, units, n, k, groups) in [
        (Backend::Hip, 64, 2048, 129, 384),
        (Backend::Hip, 64, 3072, 1023, 384),
        (Backend::Hip, 64, 3073, 129, 769),
        (Backend::Hip, 64, 2048, 1024, 512),
        (Backend::Hip, 0, 2048, 129, 512),
        (Backend::Cuda, 64, 2048, 129, 512),
    ] {
        let facts = Gpu {
            backend,
            compute_unit_count: units,
            ..gpu()
        };
        let context = LaunchContext {
            gpu: &facts,
            function: &resources(),
        };
        let args = dense_args(1, n, k, true);
        let LaunchDecision::Run(plan) = clumsy_gemv_f32::TYPED.plan(&args, &(), &context).unwrap() else {
            panic!("nonempty vector")
        };
        assert_eq!(plan.config.workgroup_count, [groups, 1, 1]);
        assert_eq!(plan.work_items, u64::from(n.div_ceil(4)) * 128);
    }
}

#[test]
fn gemv_selection_respects_depth_reuse_and_device_parallelism() {
    use clumsy_compute::{
        BF16,
        ops::NumericalPolicy,
    };
    use clumsy_kernels_nn::gemm::{
        select_bf16_f32,
        select_f32,
        select_f32_tiled,
    };

    let cuda = Gpu {
        compute_unit_count: 64,
        ..gpu()
    };
    let hip = Gpu {
        backend: Backend::Hip,
        ..cuda
    };
    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    for (gpu, m, n, k, bt, eligible) in [
        (cuda, 1, 4096, 127, false, false),
        (cuda, 1, 4096, 128, false, true),
        (cuda, 1, 4097, 128, false, false),
        (cuda, 1, 4097, 128, true, true),
        (hip, 1, 2048, 129, true, true),
        (
            Gpu {
                subgroup_size: 64,
                ..hip
            },
            1,
            2048,
            129,
            true,
            true,
        ),
        (hip, 4097, 1, 128, false, true),
        (cuda, 8, 512, 128, true, true),
        (cuda, 9, 32, 4096, true, false),
        (hip, 8, 512, 255, false, false),
        (hip, 8, 512, 256, false, true),
        (hip, 8, 512, 1023, true, false),
        (hip, 8, 512, 1024, true, true),
        (hip, 8, 513, 1024, true, false),
        (
            Gpu {
                compute_unit_count: 65,
                ..hip
            },
            8,
            513,
            1024,
            true,
            true,
        ),
    ] {
        let args = dense_args(m, n, k, bt);
        assert_eq!(
            select_f32(&args, Default::default(), Some(&f32_image(gpu))).name() == "clumsy_gemv_f32",
            fast && eligible
        );
        assert!(select_f32_tiled(&args).admission().is_some());
        let bf16 = dense_args::<BF16, _>(m, n, k, bt);
        let image = compact(gpu);
        assert_eq!(
            select_bf16_f32(&bf16, Some(&image)).direct.name() == "clumsy_gemv_bf16_f32",
            fast && eligible
        );
        let narrow = Bf16Args {
            gemm: dense_args(m, n, k, bt),
            bias: Global::new(core::ptr::null()),
            bias_stride: 0,
        };
        assert_eq!(
            select_bf16(&narrow, Some(&image)).direct.name() == "clumsy_gemv_bf16",
            fast && eligible
        );
    }
}

#[test]
fn gemv_f16_ranks_active_strips_against_the_available_tile() {
    use clumsy_compute::{
        F16,
        ops::NumericalPolicy,
    };
    use clumsy_kernels_nn::gemm::select_f16_f32;

    let cuda = Gpu {
        compute_unit_count: 64,
        ..gpu()
    };
    let hip = Gpu {
        backend: Backend::Hip,
        ..cuda
    };
    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    // Expected GEMV preference without and with the packet family.
    for (device, m, n, k, bt, pad, general, packets) in [
        (cuda, 1, 4096, 127, false, 0, false, false),
        (cuda, 2, 512, 128, true, 0, true, false),
        (cuda, 2, 512, 512, true, 0, true, true),
        (cuda, 2, 512, 512, false, 0, true, false),
        // When only K32 fits, streaming BT wins back more groups for
        // longer dots. NN can compete when the tile must copy pairs.
        (cuda, 8, 512, 160, true, 0, true, false),
        (cuda, 8, 512, 1056, true, 0, true, true),
        (cuda, 96, 16, 928, false, 0, true, false),
        (cuda, 96, 16, 928, false, 2, true, true),
        (cuda, 512, 2, 160, false, 0, true, true),
        (cuda, 2048, 2, 160, false, 0, false, false),
        // The same narrow result can stream K or lose the BT packet on pitch.
        (cuda, 96, 64, 2048, false, 0, false, false),
        (cuda, 96, 64, 2048, true, 0, true, false),
        (cuda, 96, 64, 2048, true, 1, true, true),
        // One more column needs a second strip in every row.
        (cuda, 512, 16, 1024, false, 0, true, false),
        (cuda, 512, 17, 1024, false, 0, false, false),
        (hip, 4097, 1, 128, false, 0, true, true),
        (hip, 8, 512, 255, false, 0, false, false),
        (hip, 8, 512, 256, false, 0, true, false),
        (hip, 8, 512, 512, true, 0, true, false),
        (hip, 8, 512, 1024, true, 0, true, true),
        // The shifted pitch still admits 16-byte packets but splits sectors.
        (hip, 5, 1024, 2048, true, 0, true, false),
        (hip, 5, 1024, 2048, true, 8, true, true),
    ] {
        let mut half = dense_args::<F16, f32>(m, n, k, bt);
        half.rhs_strides[usize::from(bt)] += pad;
        let mut narrow = dense_args(m, n, k, bt);
        narrow.rhs_strides = half.rhs_strides;
        let mut image = compact(device);
        assert_eq!(
            select_f16_f32(&half, Some(&image)).name() == "clumsy_gemv_f16_f32",
            fast && general
        );
        for (available, expected) in [(false, general), (true, packets)] {
            image.packed_f16 = available;
            assert_eq!(
                select_f16(&narrow, Default::default(), Some(&image)).name() == "clumsy_gemv_f16",
                fast && expected,
                "{m}×{n}×{k} bt={bt} pad={pad} packed={available}"
            );
        }
    }
}

#[test]
fn gemm_plan_bounds_only_addressed_panel_offsets() {
    use clumsy_kernels_nn::gemm::{
        GemmArgs,
        select_f32,
    };

    let context = LaunchContext {
        gpu: &gpu(),
        function: &resources(),
    };
    let plan = |k, stride| {
        let args = GemmArgs {
            lhs: Global::new(core::ptr::null()),
            rhs: Global::new(core::ptr::null()),
            output: Global::new_mut(core::ptr::null_mut()),
            axes: Global::new(core::ptr::null()),
            len: 4,
            m: 2,
            n: 2,
            k,
            batch_rank: 0,
            lhs_strides: [stride, 1],
            rhs_strides: [1, stride],
        };
        select_f32(&args, Default::default(), Some(&f32_image(*context.gpu))).plan(&args, &(), &context)
    };
    assert!(matches!(plan(0, u32::MAX), Ok(LaunchDecision::Run(_))));
    assert!(matches!(plan(2, u32::MAX - 1), Ok(LaunchDecision::Run(_))));
    assert!(matches!(plan(2, u32::MAX), Err(LaunchError::InvalidWork(_))));
}

#[test]
fn gemm_square_promotion_respects_both_panel_offset_limits() {
    use clumsy_kernels_nn::gemm::{
        GemmArgs,
        select_bf16_f32,
        select_f32,
        select_f64,
    };

    fn matrix<T, D>(m: u32, n: u32, lhs_strides: [u32; 2], rhs_strides: [u32; 2]) -> GemmArgs<T, T, D> {
        GemmArgs {
            lhs_strides,
            rhs_strides,
            ..dense_args(m, n, 1, false)
        }
    }
    let hip = Gpu {
        backend: Backend::Hip,
        compute_unit_count: 32,
        multiprocessor_count: 16,
        ..gpu()
    };
    let context = LaunchContext {
        gpu: &hip,
        function: &resources(),
    };
    // The 33rd row can start a new panel, but its offset in the first
    // panel would be exactly 2^32. One less in the pitch is still fine.
    let lhs = |pitch| matrix(33, 4096, [pitch, 1], [4096, 1]);
    let image = compact(hip);
    let large = select_bf16_f32(&lhs((1 << 27) - 1), Some(&image)).direct;
    assert_eq!(large.name(), "clumsy_gemm_bf16_f32_64x64");
    let args = lhs(1 << 27);
    assert!(matches!(
        large.plan(&args, &(), &context),
        Err(LaunchError::InvalidWork(_))
    ));
    let small = select_bf16_f32(&args, Some(&image)).direct;
    assert_eq!(small.name(), "clumsy_gemm_bf16_f32_32x32");
    assert!(matches!(small.plan(&args, &(), &context), Ok(LaunchDecision::Run(_))));
    let impossible = lhs(1 << 28);
    assert!(matches!(
        select_bf16_f32(&impossible, Some(&image))
            .direct
            .plan(&impossible, &(), &context),
        Err(LaunchError::InvalidWork(_))
    ));

    let rhs = matrix(8192, 33, [1, 1], [1, 1 << 27]);
    let entry = select_f32(&rhs, Default::default(), Some(&f32_image(*context.gpu)));
    assert_eq!(entry.name(), "clumsy_gemm_f32_32x32");
    assert!(matches!(entry.plan(&rhs, &(), &context), Ok(LaunchDecision::Run(_))));
    // A shader still needs the whole input span to fit, not just each panel.
    assert!(entry.admission().unwrap()(&rhs).is_err());

    // F64 crosses the same offset boundary on row 17, not row 33.
    for (pitch, name) in [
        ((1 << 28) - 1, "clumsy_gemm_f64_32x32"),
        (1 << 28, "clumsy_gemm_f64_16x16"),
    ] {
        let args = matrix(17, 4096, [pitch, 1], [4096, 1]);
        let entry = select_f64(&args, Some(context.gpu));
        assert_eq!(entry.name(), name);
        assert!(matches!(entry.plan(&args, &(), &context), Ok(LaunchDecision::Run(_))));
    }
}

#[test]
fn gemm_bf16_plans_native_register_tiles_or_one_shader_group_per_matrix_step() {
    use clumsy_kernels_nn::gemm::{
        GemmArgs,
        clumsy_gemm_bf16_f32_16x16,
        select_bf16_f32,
    };
    let args = GemmArgs {
        lhs: Global::new(core::ptr::null()),
        rhs: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        axes: Global::new(core::ptr::null()),
        len: 17 * 33,
        m: 17,
        n: 33,
        k: 17,
        batch_rank: 0,
        lhs_strides: [17, 1],
        rhs_strides: [33, 1],
    };
    let entry = select_bf16_f32(&args, None).direct;
    assert_eq!(entry.name(), "clumsy_gemm_bf16_f32_32x32");
    assert!(entry.admission().is_none());
    let plan = |gpu| {
        entry.plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu,
                function: &resources(),
            },
        )
    };
    let LaunchDecision::Run(native) = plan(gpu()).unwrap() else {
        panic!("nonempty product")
    };
    assert_eq!(native.config.workgroup_size, [128, 1, 1]);
    assert_eq!(native.config.workgroup_count, [2, 1, 1]);
    assert_eq!(native.config.dynamic_shared_bytes, 4096);
    let hip = Gpu {
        backend: Backend::Hip,
        ..gpu()
    };
    let LaunchDecision::Run(wave32) = plan(hip).unwrap() else {
        panic!("nonempty product")
    };
    assert_eq!(wave32.config.dynamic_shared_bytes, 2048);
    assert_eq!(
        plan(Gpu {
            subgroup_size: 64,
            ..hip
        }),
        Ok(LaunchDecision::Run(wave32))
    );
    assert!(matches!(
        plan(Gpu {
            subgroup_size: 16,
            ..hip
        }),
        Err(LaunchError::InvalidGeometry(_))
    ));
    assert!(matches!(
        plan(Gpu {
            subgroup_size: 64,
            ..gpu()
        }),
        Err(LaunchError::InvalidGeometry(_))
    ));
    let shader = clumsy_gemm_bf16_f32_16x16::TYPED;
    assert_eq!(shader.admission().unwrap()(&args), Ok(6 * 64));
}

#[test]
fn gemm_bf16_tall_tiles_require_complete_aligned_panels() {
    use clumsy_kernels_nn::gemm::{
        GemmArgs,
        clumsy_gemm_bf16_f32_16x16,
        select_bf16_f32,
    };
    let args = GemmArgs {
        lhs: Global::new(core::ptr::null()),
        rhs: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        axes: Global::new(core::ptr::null()),
        len: 1024 * 512,
        m: 1024,
        n: 512,
        k: 48,
        batch_rank: 0,
        lhs_strides: [48, 1],
        rhs_strides: [512, 1],
    };
    let tall = select_bf16_f32(&args, None).direct;
    assert_eq!(tall.name(), "clumsy_gemm_bf16_f32_128x64");
    let context = LaunchContext {
        gpu: &gpu(),
        function: &resources(),
    };
    let geometry = |args, backend| {
        let context = LaunchContext {
            gpu: &Gpu {
                backend,
                compute_unit_count: 64,
                ..gpu()
            },
            ..context
        };
        let image = compact(*context.gpu);
        let entry = select_bf16_f32(&args, Some(&image)).direct;
        let LaunchDecision::Run(plan) = entry.plan(&args, &(), &context).unwrap() else {
            panic!("nonempty product")
        };
        (plan.config.workgroup_count[0], plan.config.dynamic_shared_bytes)
    };
    assert_eq!(geometry(args, Backend::Cuda), (64, 12288));
    assert_eq!(geometry(args, Backend::Hip), (64, 6144));
    let shader = clumsy_gemm_bf16_f32_16x16::TYPED;
    assert_eq!(shader.admission().unwrap()(&args), Ok(64 * 32 * 64));
    assert!(matches!(
        tall.plan(&GemmArgs { len: 0, ..args }, &(), &context),
        Ok(LaunchDecision::Skip)
    ));
    for square in [
        GemmArgs {
            lhs: Global::new(core::ptr::dangling()),
            ..args
        },
        GemmArgs {
            rhs: Global::new(core::ptr::dangling()),
            ..args
        },
        GemmArgs {
            lhs_strides: [49, 1],
            ..args
        },
        GemmArgs {
            rhs_strides: [1, 48],
            ..args
        },
        GemmArgs { batch_rank: 1, ..args },
        GemmArgs { k: 47, ..args },
        // The 64-row panel still fits u32; the 128-row panel would wrap.
        GemmArgs {
            lhs_strides: [1 << 26, 1],
            ..args
        },
    ] {
        assert_eq!(
            select_bf16_f32(&square, None).direct.name(),
            "clumsy_gemm_bf16_f32_64x64"
        );
        assert_eq!(geometry(square, Backend::Cuda), (128, 8192));
        assert!(matches!(
            tall.plan(&square, &(), &context),
            Err(LaunchError::InvalidWork(_))
        ));
    }
}

#[test]
fn gemm_half_wide_tiles_need_full_panels_and_enough_work_per_device() {
    use clumsy_kernels_nn::gemm::{
        GemmArgs,
        select_bf16_f32,
        select_f16_f32,
    };
    let cuda = gpu();
    let hip = Gpu {
        backend: Backend::Hip,
        compute_unit_count: 64,
        multiprocessor_count: 32,
        ..cuda
    };
    let dense = |tiles: u32, k| dense_args(tiles * 128, 256, k, false);
    let args = dense(64, 768);
    let half = dense_args(args.m, args.n, args.k, false);
    let wide = select_bf16_f32(&args, None).direct;
    let tall = "clumsy_gemm_bf16_f32_128x64";
    assert_eq!(wide.name(), "clumsy_gemm_bf16_f32_128x256");
    let bf16_only = |gpu| HalfImage {
        wide_bf16_f32: true,
        ..compact(gpu)
    };
    let select = |args: &_, gpu| select_bf16_f32(args, Some(&bf16_only(gpu))).direct;
    for (gpu, bytes) in [(cuda, 49152), (hip, 12288)] {
        let entry = select(&args, gpu);
        assert_eq!(entry.name(), wide.name());
        let context = LaunchContext {
            gpu: &gpu,
            function: &resources(),
        };
        let LaunchDecision::Run(plan) = entry.plan(&args, &(), &context).unwrap() else {
            panic!("nonempty product")
        };
        assert_eq!(plan.config.workgroup_count, [64, 1, 1]);
        assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
        assert_eq!(plan.config.dynamic_shared_bytes, bytes);
        // Same card, same addresses: only the loaded image's export differs.
        let f16_only = HalfImage {
            wide_f16_f32: true,
            ..compact(gpu)
        };
        let bf = Bf16Args {
            gemm: dense_args(args.m, args.n, args.k, false),
            bias: Global::new(core::ptr::null()),
            bias_stride: 0,
        };
        let f = dense_args(args.m, args.n, args.k, false);
        let narrow = HalfImage {
            wide_bf16: true,
            wide_f16: true,
            ..compact(gpu)
        };
        assert_eq!(
            select_bf16(&bf, Some(&narrow)).direct.name(),
            "clumsy_gemm_bf16_128x256"
        );
        assert_eq!(
            select_f16(&f, Default::default(), Some(&narrow)).name(),
            "clumsy_gemm_f16_128x256"
        );
        assert_eq!(
            select_bf16(&bf, Some(&bf16_only(gpu))).direct.name(),
            "clumsy_gemm_bf16_128x64"
        );
        assert_eq!(
            select_f16(&f, Default::default(), Some(&f16_only)).name(),
            "clumsy_gemm_f16_128x64"
        );
        assert_eq!(select_bf16_f32(&args, Some(&narrow)).direct.name(), tall);
        assert_eq!(
            select_f16_f32(&half, Some(&f16_only)).name(),
            "clumsy_gemm_f16_f32_128x256"
        );
        assert_eq!(
            select_f16_f32(&half, Some(&bf16_only(gpu))).name(),
            "clumsy_gemm_f16_f32_128x64"
        );
        let fallback = select_bf16_f32(&args, Some(&f16_only)).direct;
        assert_eq!(fallback.name(), tall);
        let LaunchDecision::Run(plan) = fallback.plan(&args, &(), &context).unwrap() else {
            panic!("nonempty product")
        };
        assert_eq!(plan.config.workgroup_count, [256, 1, 1]);
        assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
        assert_eq!(
            plan.config.dynamic_shared_bytes,
            if gpu.backend == Backend::Cuda { 12288 } else { 6144 }
        );
        assert_eq!(select(&dense(63, 768), gpu).name(), tall);
        // The last 64 columns fill a tall tile, but not a wide one.
        let partial = GemmArgs {
            n: 320,
            len: u64::from(args.m) * 320,
            rhs_strides: [320, 1],
            ..args
        };
        assert_eq!(select(&partial, gpu).name(), tall);
        assert!(wide.plan(&partial, &(), &context).is_err());
        let unaligned = GemmArgs {
            rhs: Global::new(core::ptr::dangling()),
            ..args
        };
        assert_eq!(select(&unaligned, gpu).name(), "clumsy_gemm_bf16_f32_64x64");
        assert!(wide.plan(&unaligned, &(), &context).is_err());
    }
    let context = LaunchContext {
        gpu: &cuda,
        function: &resources(),
    };
    // These fit a K16 panel, but not the K32 pipeline.
    for short in [
        dense(64, 784),
        GemmArgs {
            rhs_strides: [1 << 28, 1],
            ..args
        },
    ] {
        let entry = select(&short, cuda);
        assert_eq!(entry.name(), tall);
        assert!(entry.plan(&short, &(), &context).is_ok());
        assert!(wide.plan(&short, &(), &context).is_err());
        assert_eq!(select(&short, hip).name(), wide.name());
        let hip_context = LaunchContext { gpu: &hip, ..context };
        assert!(wide.plan(&short, &(), &hip_context).is_ok());
    }
    assert_eq!(select(&dense(64, 32), hip).name(), tall);
    assert_eq!(select(&dense(64, 64), hip).name(), wide.name());
    let half = Gpu {
        compute_unit_count: 32,
        multiprocessor_count: 16,
        ..hip
    };
    for (tiles, larger, smaller) in [
        (32, wide.name(), tall),
        (8, tall, "clumsy_gemm_bf16_f32_64x64"),
        (4, "clumsy_gemm_bf16_f32_64x64", "clumsy_gemm_bf16_f32_32x32"),
    ] {
        let product = dense(tiles, 768);
        let entry = select(&product, half);
        assert_eq!(entry.name(), larger);
        assert_eq!(select(&product, hip).name(), smaller);
        assert!(
            entry
                .plan(&product, &(), &LaunchContext { gpu: &hip, ..context })
                .is_ok()
        );
    }
    assert_eq!(select(&dense(64, 512), cuda).name(), tall);
    // The 77th block starts a nearly empty pass on 76 SMs, not on 80.
    let more = Gpu {
        compute_unit_count: 80,
        ..cuda
    };
    assert_eq!(select(&dense(77, 2048), cuda).name(), tall);
    assert_eq!(select(&dense(77, 2048), more).name(), wide.name());
    assert_eq!(select(&dense(128, 2048), cuda).name(), wide.name());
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

fn matrix<T>(m: u64, n: u64, k: u64) -> MatmulArgs<T> {
    MatmulArgs {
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
fn mxfp8_matrix_grid_scales_with_compute_units() {
    let quantized_args = QuantizedMatmulArgs::new(matrix::<BF16>(2048, 1024, 128), core::ptr::null(), 0);
    for (backend, subgroup_size) in [(Backend::Cuda, 32), (Backend::Hip, 32), (Backend::Hip, 64)] {
        let facts = Gpu {
            backend,
            subgroup_size,
            compute_unit_count: 2,
            multiprocessor_count: 1,
            ..gpu()
        };
        let LaunchDecision::Run(plan) = clumsy_kernels_nn::quantized::plan_mxfp8(
            &quantized_args,
            &(),
            &LaunchContext {
                gpu: &facts,
                function: &resources(),
            },
        )
        .unwrap() else {
            panic!("expected work")
        };
        assert!(plan.work_items > 16);
        assert_eq!(plan.config.workgroup_count, [16, 1, 1]);
        assert_eq!(plan.config.workgroup_size, [4 * subgroup_size, 1, 1]);
        assert!(plan.config.dynamic_shared_bytes > 0);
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
