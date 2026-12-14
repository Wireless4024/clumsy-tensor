#![cfg(feature = "alloc")]
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    DynLayout,
    F8E4M3FN,
    F8E5M2,
    F16,
    launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
    },
    nn::Gemm,
};
use clumsy_kernels_nn::{
    PreparedMatmul,
    matmul::{
        self,
        MatmulChoice,
        mma::{
            MmaLaunch,
            MmaMatmulKernel,
            MmaTile,
        },
    },
};

fn gpu(backend: Backend) -> Gpu {
    Gpu {
        backend,
        compute_capability: (8, 9),
        compute_unit_count: 76,
        multiprocessor_count: 76,
        subgroup_size: 32,
        max_work_items_per_workgroup: 1024,
        max_workgroup_size: [1024, 1024, 64],
        max_grid_dim: [2147483647, 65535, 65535],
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
        max_dynamic_shared_bytes: 101376,
    }
}
#[test]
fn hip_f16_single_stage_keeps_f32_across_panels() {
    use clumsy_compute::nn::GemmKernelMode;
    use clumsy_kernels_nn::matmul::{
        NativeMma,
        select_available,
    };
    let (m, n, k) = (42, 128, 96);
    let lhs = DynLayout::contiguous(&[m, k]).unwrap();
    let mut a = vec![F16::from_f32(0.); m * k];
    for row in 0..m {
        a[row * k] = F16::from_f32(4096.);
        a[row * k + 32] = F16::from_f32(1. + (row % 8) as f32 / 1024.);
        a[row * k + 64] = F16::from_f32(-4096.);
    }
    for bt in [false, true] {
        let rhs = DynLayout::strided(&[k, n], &if bt { [1, k] } else { [n, 1] }).unwrap();
        let mut b = vec![F16::from_f32(0.); k * n];
        for col in 0..n {
            for p in [0, 32, 64] {
                b[if bt { col * k + p } else { p * n + col }] =
                    F16::from_f32(if p == 32 { (1 + col % 4) as f32 } else { 1. });
            }
        }
        let mut c = vec![F16::from_f32(-1.); m * n];
        let args = PreparedMatmul::new(&lhs, &rhs)
            .unwrap()
            .bind(a.as_ptr(), b.as_ptr(), c.as_mut_ptr());
        let select = |f16, available, reduced| {
            select_available(
                &args,
                Gemm {
                    reduced_accumulator_precision: reduced,
                    ..Gemm::default()
                },
                NativeMma::Hip {
                    f16,
                    bf16: true,
                    e4m3: false,
                    e5m2: false,
                },
                None,
                GemmKernelMode::Mma,
                |_| Ok::<_, ()>(available),
            )
            .unwrap()
            .unwrap()
        };
        for choice in [
            select(false, true, false),
            select(true, false, false),
            select(true, true, true),
        ] {
            assert!(matches!(choice, MatmulChoice::Alu(_)));
        }
        let MatmulChoice::Mma { kernel, .. } = select(true, true, false) else {
            panic!("expected native FP16/F32 tile")
        };
        assert_eq!(kernel.name(), "clumsy_matmul_mma_f16_f32_wide_s1_m_tail");
        unsafe { kernel.dispatch(args) };
        for (i, v) in c.into_iter().enumerate() {
            assert_eq!(
                v,
                F16::from_f32((1. + (i / n % 8) as f32 / 1024.) * (1 + i % n % 4) as f32)
            );
        }
    }
}
#[cfg(target_pointer_width = "64")]
#[test]
fn bf16_coordinates_select_without_narrowing_storage_spans() {
    use clumsy_compute::nn::{
        GemmKernelMode,
        gemm::Dense,
    };
    use clumsy_kernels_nn::matmul::{
        alu::AluMatmulKernel,
        select_with_mode,
    };
    fn dimensions<A: Dense<BF16>>(args: &A) -> [A::Dim; 3] {
        [args.m(), args.n(), args.k()]
    }
    let device = Gpu {
        compute_capability: (8, 0),
        ..gpu(Backend::Cuda)
    };
    let select = |m: usize, n: usize, k: usize, pitch: usize, bt: bool| {
        let lhs = DynLayout::strided(&[m, k], &[pitch, 1]).unwrap();
        let rhs = DynLayout::strided(&[k, n], &if bt { [1, k] } else { [n, 1] }).unwrap();
        let prepared = PreparedMatmul::new(&lhs, &rhs).unwrap();
        let args = prepared.bind::<BF16>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
        match args.try_narrow() {
            Some(narrow) => {
                let dims: [u32; 3] = dimensions(&narrow);
                let wide: [u64; 3] = dimensions(&args);
                assert_eq!(dims.map(u64::from), wide);
                assert_eq!(
                    (narrow.len, narrow.lhs_strides, narrow.rhs_strides),
                    (args.len, args.lhs_strides, args.rhs_strides)
                );
            }
            None => assert!(m.max(n).max(k) > u32::MAX as usize),
        }
        select_with_mode(
            &args,
            Gemm::default(),
            &device,
            Some(MmaTile::Wide),
            GemmKernelMode::Mma,
        )
        .unwrap()
        .name()
    };
    let wide = "clumsy_matmul_mma_bf16_f32_wide";
    assert_eq!(
        select(8 << 20, 4096, 4096, 4096, true),
        "clumsy_matmul_mma_bf16_f32_wide_u32"
    );
    assert_eq!(select(8 << 20, 4096, 4096, 4096, false), wide);
    assert_eq!(select(1 << 32, 128, 32, 32, true), wide);
    assert_eq!(select(64, 1 << 32, 32, 32, true), wide);
    assert_eq!(select(64, 128, 1 << 32, 1 << 32, true), wide);
    // Dimensions fit individually, but 2^16 by 2^16 tiles do not.
    assert_eq!(select(64 << 16, 128 << 16, 32, 32, true), wide);
    assert_eq!(
        select((64 << 16) - 1, 128 << 16, 32, 32, true),
        "clumsy_matmul_mma_bf16_f32_wide_m_tail"
    );
    assert_eq!(
        select(64, 128, 32, 1 << 32, true),
        BF16::alu_kernel(Gemm::default()).unwrap().name()
    );
}
#[test]
fn hip_bf16_auto_reserves_one_panel_only_for_its_own_entry() {
    use clumsy_compute::nn::GemmKernelMode;
    use clumsy_kernels_nn::matmul::{
        NativeMma,
        select_available,
    };

    let (m, n, k) = (64, 128, 96);
    let lhs = DynLayout::contiguous(&[m, k]).unwrap();
    let a = vec![BF16::from_f32(1.); m * k];
    let caps = NativeMma::Hip {
        f16: false,
        bf16: true,
        e4m3: false,
        e5m2: false,
    };
    for bt in [false, true] {
        let rhs = DynLayout::strided(&[k, n], &if bt { [1, k] } else { [n, 1] }).unwrap();
        let mut b = vec![BF16::from_f32(0.); n * k];
        for p in 0..k {
            for j in 0..n {
                b[if bt { j * k + p } else { p * n + j }] = BF16::from_f32((p / 32 + j % 2) as f32);
            }
        }
        let mut c = vec![BF16::from_f32(-1.); m * n];
        let args = PreparedMatmul::new(&lhs, &rhs)
            .unwrap()
            .bind(a.as_ptr(), b.as_ptr(), c.as_mut_ptr());
        let select = |single_available: bool| {
            select_available(&args, Gemm::default(), caps, None, GemmKernelMode::Mma, |choice| {
                Ok::<_, ()>(single_available || choice.name() != "clumsy_matmul_mma_bf16_f32_wide_s1")
            })
            .unwrap()
            .unwrap()
        };
        let MatmulChoice::Mma { kernel, .. } = select(true) else {
            panic!("expected single-stage Wide")
        };
        assert_eq!(kernel.name(), "clumsy_matmul_mma_bf16_f32_wide_s1");
        let hip = gpu(Backend::Hip);
        let work = MmaLaunch::default();
        let LaunchDecision::Run(single) = kernel
            .plan(
                &args,
                &work,
                &LaunchContext {
                    gpu: &hip,
                    function: &resources(),
                },
            )
            .unwrap()
        else {
            panic!()
        };
        assert_eq!(single.config.dynamic_shared_bytes, 12 * 1024);
        let fallback = match select(false) {
            MatmulChoice::Mma { kernel, .. } => kernel.plan(
                &args,
                &work,
                &LaunchContext {
                    gpu: &hip,
                    function: &resources(),
                },
            ),
            MatmulChoice::NarrowMma { kernel, args } => kernel.plan(
                &args,
                &work,
                &LaunchContext {
                    gpu: &hip,
                    function: &resources(),
                },
            ),
            MatmulChoice::Alu(_) => panic!("expected a usable three-stage entry"),
        };
        let LaunchDecision::Run(three) = fallback.unwrap() else {
            panic!()
        };
        assert_eq!(three.config.dynamic_shared_bytes, 36 * 1024);
        unsafe { kernel.dispatch(args) };
        for (i, &v) in c.iter().enumerate() {
            assert_eq!(v.to_f32(), (96 + 96 * (i % 2)) as f32);
        }
    }
}
#[test]
fn hip_bf16_projection_defaults_to_wide_and_honors_explicit_large() {
    use clumsy_compute::nn::GemmKernelMode;
    use clumsy_kernels_nn::matmul::{
        NativeMma,
        select_available,
    };

    let select = |preferred| {
        let (m, n, k) = (262144, 11008, 4096);
        let lhs = DynLayout::contiguous(&[m, k]).unwrap();
        let rhs = DynLayout::strided(&[k, n], &[1, k]).unwrap();
        let args = PreparedMatmul::new(&lhs, &rhs).unwrap().bind::<BF16>(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
        );
        let caps = NativeMma::Hip {
            bf16: true,
            f16: false,
            e4m3: false,
            e5m2: false,
        };
        select_available(&args, Gemm::default(), caps, preferred, GemmKernelMode::Mma, |_| {
            Ok::<_, ()>(true)
        })
        .unwrap()
        .unwrap()
        .name()
    };
    assert_eq!(select(None), "clumsy_matmul_mma_bf16_f32_wide_s1");
    assert_eq!(select(Some(MmaTile::Large)), "clumsy_matmul_mma_bf16_f32_large");
}
#[test]
fn fp8_launch_admits_older_cuda_processors_that_automatic_dispatch_skips() {
    use clumsy_kernels_nn::fp8::{
        Fp8MatmulArgs,
        plan,
        selects_gpu,
        supports_gpu,
    };
    let layout = DynLayout::contiguous(&[32, 32]).unwrap();
    let prepared = PreparedMatmul::new(&layout, &layout).unwrap();
    let args = Fp8MatmulArgs::new(
        prepared.bind::<f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut()),
        core::ptr::null(),
        core::ptr::null(),
        0,
        0,
    );
    for (backend, subgroup_size, capability, launches, automatic) in [
        (Backend::Cuda, 32, (7, 5), true, false),
        (Backend::Cuda, 32, (8, 0), true, false),
        (Backend::Cuda, 32, (8, 6), true, false),
        (Backend::Cuda, 32, (8, 9), true, true),
        (Backend::Cuda, 32, (9, 0), true, true),
        (Backend::Hip, 32, (0, 0), true, true),
        (Backend::Hip, 64, (0, 0), true, true),
        (Backend::Hip, 16, (0, 0), false, false),
    ] {
        let mut facts = gpu(backend);
        facts.subgroup_size = subgroup_size;
        facts.compute_capability = capability;
        assert_eq!(supports_gpu(&facts), launches);
        assert_eq!(selects_gpu(&facts), automatic);
        assert_eq!(
            plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources()
                }
            )
            .is_ok(),
            launches
        );
    }
}
#[test]
fn fp8_packets_reject_imported_weight_only_groups() {
    use clumsy_compute::encoding::{
        BlockError,
        Fp8BlockLayout,
        Fp8Grid,
        QuantizedFormat,
    };
    use clumsy_kernels_nn::fp8::{
        Fp8MatmulArgs,
        plan,
    };
    let shape = DynLayout::contiguous(&[32, 32]).unwrap();
    let prepared = PreparedMatmul::new(&shape, &shape).unwrap();
    let scalar = QuantizedFormat::ScaledF8E4M3FN;
    let grouped = QuantizedFormat::BlockScaledF8E4M3FN(Fp8BlockLayout::new(32, 32, Fp8Grid::Row128).unwrap());
    let blocked = QuantizedFormat::BlockScaledF8E4M3FN(Fp8BlockLayout::new(32, 32, Fp8Grid::Cell128).unwrap());
    let rows = QuantizedFormat::BlockScaledF8E4M3FN(Fp8BlockLayout::new(32, 32, Fp8Grid::FullRow).unwrap());
    let mx = QuantizedFormat::BlockScaledF8E4M3FN(Fp8BlockLayout::new(32, 32, Fp8Grid::Row32).unwrap());
    let packet = |lhs, rhs| {
        Fp8MatmulArgs::new_encoded(
            prepared.bind::<f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut()),
            core::ptr::null(),
            core::ptr::null(),
            0,
            0,
            lhs,
            rhs,
        )
    };
    for (lhs, rhs) in [(scalar, scalar), (grouped, blocked), (rows, scalar)] {
        assert!(packet(lhs, rhs).is_ok());
    }
    for (lhs, rhs) in [(mx, scalar), (scalar, mx), (QuantizedFormat::Q8_0, scalar)] {
        assert_eq!(packet(lhs, rhs).err(), Some(BlockError::UnsupportedLayout));
    }
    let mut invalid = packet(scalar, scalar).unwrap();
    invalid.rhs_scale_layout = clumsy_compute::nn::fp8::Fp8ScaleLayout {
        columns: 32,
        row_group: 1,
        column_group: 32,
    };
    assert!(
        plan(
            &invalid,
            &(),
            &LaunchContext {
                gpu: &gpu(Backend::Cuda),
                function: &resources()
            }
        )
        .is_err()
    );
}
fn check<S: MmaMatmulKernel + CastImpl<f32>>(half: bool, edge: bool)
where
    f32: CastImpl<S>,
{
    let op = Gemm {
        reduced_precision: true,
        reduced_accumulator_precision: half,
    };
    for tile in [MmaTile::Compact, MmaTile::Wide, MmaTile::Large, MmaTile::Deep] {
        for bt in [false, true] {
            let [bm, bn, bk] = tile.shape::<S>();
            // F16 and TF32 use AtomProduct on the host as well as CUDA. Cover
            // one complete eight-row group and its trailing strip with two N tiles.
            let (m, n, k) = if tile == MmaTile::Large
                && matches!(S::DTYPE, clumsy_compute::DType::F16 | clumsy_compute::DType::F32)
            {
                (bm * 9, bn * 2, bk * 4)
            } else {
                (bm * 2, bn, bk * 4)
            };
            let m = if edge {
                if tile == MmaTile::Wide { 42 } else { m - 1 }
            } else {
                m
            };
            let a: Vec<S> = (0..m * k).map(|i| ((i * 7 % 5) as f32 - 2.).conv()).collect();
            let b: Vec<S> = (0..n * k).map(|i| ((i * 11 % 7) as f32 - 3.).conv()).collect();
            let left = DynLayout::contiguous(&[m, k]).unwrap();
            let strides = if bt { [1, k] } else { [n, 1] };
            let right = DynLayout::strided(&[k, n], &strides).unwrap();
            let prepared = PreparedMatmul::new(&left, &right).unwrap();
            let mut c = vec![99f32.conv::<S>(); m * n + 2];
            let args = prepared.bind(a.as_ptr(), b.as_ptr(), c.as_mut_ptr().wrapping_add(1));
            for width in [32, 64] {
                let mut hip = gpu(Backend::Hip);
                hip.subgroup_size = width;
                let selected = matmul::select(&args, op, &hip, None).unwrap();
                assert!(matches!(selected, MatmulChoice::Alu(_)));
                assert_eq!(
                    selected.name(),
                    S::alu_transposed_kernel(&args, op)
                        .or_else(|| S::alu_kernel(op))
                        .unwrap()
                        .name()
                );
            }
            // Only the accumulator modes advertised by the selected image may go native.
            use clumsy_kernels_nn::matmul::{
                self,
                NativeMma,
            };
            let caps = NativeMma::Hip {
                f16: false,
                bf16: true,
                e4m3: true,
                e5m2: false,
            };
            let selected =
                matmul::select_with_mode(&args, op, caps, Some(tile), clumsy_compute::nn::GemmKernelMode::Mma).unwrap();
            let eligible =
                S::DTYPE == clumsy_compute::DType::BF16 || S::DTYPE == clumsy_compute::DType::F8E4M3FN && !half;
            assert_eq!(!matches!(selected, MatmulChoice::Alu(_)), eligible);
            assert_eq!(
                matches!(selected, MatmulChoice::NarrowMma { .. }),
                eligible && tile == MmaTile::Wide && bt && S::U32_WIDE.is_some()
            );
            let name = unsafe {
                if tile == MmaTile::Wide
                    && bt
                    && let Some(kernel) = if edge { S::U32_WIDE_M_TAIL } else { S::U32_WIDE }
                {
                    kernel.dispatch(args.try_narrow().unwrap());
                    kernel.name()
                } else {
                    let kernel = if edge {
                        S::mma_kernel_m_tail(op, tile)
                    } else {
                        S::mma_kernel(op, tile)
                    }
                    .unwrap();
                    kernel.dispatch(args);
                    kernel.name()
                }
            };
            assert_eq!(c[0].conv::<f32>(), 99f32.conv::<S>().conv::<f32>());
            assert_eq!(c[m * n + 1].conv::<f32>(), 99f32.conv::<S>().conv::<f32>());
            for row in 0..m {
                for col in 0..n {
                    let expected = (0..k)
                        .map(|p| {
                            a[row * k + p].conv::<f32>() * b[if bt { col * k + p } else { p * n + col }].conv::<f32>()
                        })
                        .sum::<f32>()
                        .conv::<S>()
                        .conv::<f32>();
                    assert_eq!(
                        c[1 + row * n + col].conv::<f32>(),
                        expected,
                        "{} bt={bt} at {row}/{col}",
                        name
                    );
                }
            }
        }
    }
}
#[test]
fn native_layouts_and_storage_modes_match_integer_oracle() {
    check::<f32>(false, false);
    check::<F16>(false, false);
    check::<F16>(true, false);
    check::<BF16>(false, false);
    check::<F8E4M3FN>(false, false);
    check::<F8E4M3FN>(true, false);
    check::<F8E5M2>(false, false);
    check::<F8E5M2>(true, false);
}
#[test]
fn native_m_edges_preserve_storage_modes_and_guards() {
    check::<f32>(false, true);
    check::<F16>(false, true);
    check::<F16>(true, true);
    check::<BF16>(false, true);
    check::<F8E4M3FN>(false, true);
    check::<F8E4M3FN>(true, true);
    check::<F8E5M2>(false, true);
    check::<F8E5M2>(true, true);
}
#[test]
fn bf16_short_rows_select_native_tiles_and_keep_complete_nk_panels() {
    use clumsy_compute::nn::GemmKernelMode;
    use clumsy_kernels_nn::matmul::NativeMma;
    let cuda = gpu(Backend::Cuda);
    let hip = NativeMma::Hip {
        f16: false,
        bf16: true,
        e4m3: false,
        e5m2: false,
    };
    for m in [1, 16, 42, 63, 64, 65] {
        let (n, k) = (256, 96);
        for bt in [false, true] {
            let a: Vec<_> = (0..m * k).map(|i| BF16::from_f32((i % 7) as f32 / 8.)).collect();
            let b: Vec<_> = (0..n * k).map(|i| BF16::from_f32((i % 5) as f32 / 8.)).collect();
            let mut c = vec![BF16::from_f32(-99.); m * n + 16];
            let lhs = DynLayout::contiguous(&[m, k]).unwrap();
            let rhs = DynLayout::strided(&[k, n], &if bt { [1, k] } else { [n, 1] }).unwrap();
            let prepared = PreparedMatmul::new(&lhs, &rhs).unwrap();
            let args = prepared.bind(a.as_ptr(), b.as_ptr(), unsafe { c.as_mut_ptr().add(8) });
            let choice = matmul::select_with_mode(&args, Gemm::default(), hip, None, GemmKernelMode::Mma).unwrap();
            let MatmulChoice::Mma { kernel, .. } = choice else {
                panic!("M edge must keep native HIP BF16")
            };
            assert_eq!(
                kernel.name(),
                if m % 64 == 0 {
                    "clumsy_matmul_mma_bf16_f32_wide_s1"
                } else {
                    "clumsy_matmul_mma_bf16_f32_wide_s1_m_tail"
                }
            );
            let LaunchDecision::Run(plan) = kernel
                .plan(
                    &args,
                    &MmaLaunch::default(),
                    &LaunchContext {
                        gpu: &cuda,
                        function: &resources(),
                    },
                )
                .unwrap()
            else {
                panic!()
            };
            assert_eq!(plan.config.workgroup_count[0] as usize, m.div_ceil(64) * (n / 128));
            unsafe { kernel.dispatch(prepared.bind(a.as_ptr(), b.as_ptr(), c.as_mut_ptr().add(8))) };
            assert!(
                c[..8]
                    .iter()
                    .chain(c[8 + m * n..].iter())
                    .all(|&v| v == BF16::from_f32(-99.))
            );
            for row in 0..m {
                for col in 0..n {
                    let sum = (0..k)
                        .map(|p| a[row * k + p].to_f32() * b[if bt { col * k + p } else { p * n + col }].to_f32())
                        .sum::<f32>();
                    assert_eq!(c[8 + row * n + col], BF16::from_f32(sum));
                }
            }
            assert!(!matches!(
                matmul::select_with_mode(&args, Gemm::default(), &cuda, None, GemmKernelMode::Mma),
                Some(MatmulChoice::Alu(_))
            ));
            for (edge_n, edge_k) in [(n - 1, k), (n, k - 1)] {
                let mut invalid = prepared.bind(a.as_ptr(), b.as_ptr(), unsafe { c.as_mut_ptr().add(8) });
                invalid.n = edge_n as u64;
                invalid.k = edge_k as u64;
                invalid.len = (m * edge_n) as u64;
                invalid.lhs_strides = [edge_k as u64, 1];
                invalid.rhs_strides = if bt { [1, edge_k as u64] } else { [edge_n as u64, 1] };
                assert!(matches!(
                    matmul::select_with_mode(&invalid, Gemm::default(), &cuda, None, GemmKernelMode::Mma),
                    Some(MatmulChoice::Alu(_))
                ));
            }
            if m % 64 != 0 {
                let context = LaunchContext {
                    gpu: &cuda,
                    function: &resources(),
                };
                assert!(
                    BF16::HIP_WIDE_SINGLE
                        .unwrap()
                        .plan(&args, &MmaLaunch::default(), &context)
                        .is_err()
                );
                assert!(
                    BF16::mma_kernel(Gemm::default(), MmaTile::Wide)
                        .unwrap()
                        .plan(&args, &MmaLaunch::default(), &context)
                        .is_err()
                );
                assert!(
                    BF16::U32_WIDE
                        .unwrap()
                        .plan(&args.try_narrow().unwrap(), &MmaLaunch::default(), &context)
                        .is_err()
                );
                for target in [hip, (&cuda).into()] {
                    let fallback =
                        matmul::select_available(&args, Gemm::default(), target, None, GemmKernelMode::Mma, |choice| {
                            Ok::<_, ()>(!choice.name().ends_with("_m_tail") && !matches!(choice, MatmulChoice::Alu(_)))
                        })
                        .unwrap();
                    assert!(
                        matches!(fallback, Some(MatmulChoice::Alu(_))),
                        "old image must not use its full-tile entry for a partial M tile"
                    );
                }
            }
        }
    }
}
#[test]
fn complete_m_tiles_take_precedence_over_padded_large_candidates() {
    use clumsy_compute::nn::GemmKernelMode;
    for (m, n) in [(64, 32768), (192, 8192)] {
        let k = 4096;
        let lhs = DynLayout::contiguous(&[m, k]).unwrap();
        let rhs = DynLayout::strided(&[k, n], &[1, k]).unwrap();
        let args = PreparedMatmul::new(&lhs, &rhs).unwrap().bind::<BF16>(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
        );
        let cuda = gpu(Backend::Cuda);
        let choice = matmul::select_with_mode(&args, Gemm::default(), &cuda, None, GemmKernelMode::Mma).unwrap();
        assert_eq!(choice.name(), "clumsy_matmul_mma_bf16_f32_wide_u32");
        let explicit =
            matmul::select_with_mode(&args, Gemm::default(), &cuda, Some(MmaTile::Large), GemmKernelMode::Mma).unwrap();
        assert_eq!(explicit.name(), "clumsy_matmul_mma_bf16_f32_large_m_tail");
    }
}
#[test]
fn selection_keeps_full_fp32_on_alu_and_falls_back_on_amd() {
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[128, 128]).unwrap(),
        &DynLayout::contiguous(&[128, 128]).unwrap(),
    )
    .unwrap();
    let args = prepared.bind::<f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    assert!(matches!(
        matmul::select(&args, Gemm::default(), &gpu(Backend::Cuda), None),
        Some(MatmulChoice::Alu(_))
    ));
    let reduced = Gemm {
        reduced_precision: true,
        reduced_accumulator_precision: false,
    };
    assert_eq!(
        matches!(
            matmul::select(&args, reduced, &gpu(Backend::Cuda), None),
            Some(MatmulChoice::Mma { .. })
        ),
        clumsy_compute::nn::GEMM_MODE == clumsy_compute::nn::GemmKernelMode::Mma
    );
    assert!(matches!(
        matmul::select(&args, reduced, &gpu(Backend::Hip), None),
        Some(MatmulChoice::Alu(_))
    ));
    let mut old = gpu(Backend::Cuda);
    old.compute_capability = (7, 5);
    assert!(matches!(
        matmul::select(&args, reduced, &old, None),
        Some(MatmulChoice::Alu(_))
    ));
    let mut edge = args;
    edge.m = 127;
    edge.len = 127 * 128;
    assert_eq!(
        matches!(
            matmul::select(&edge, reduced, &gpu(Backend::Cuda), None),
            Some(MatmulChoice::Mma { .. })
        ),
        clumsy_compute::nn::GEMM_MODE == clumsy_compute::nn::GemmKernelMode::Mma
    );
}
#[test]
fn launch_preserves_cooperative_shape_and_accepts_tunable_grid() {
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[128, 128]).unwrap(),
        &DynLayout::contiguous(&[128, 128]).unwrap(),
    )
    .unwrap();
    let args = prepared.bind::<F16>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    let kernel = F16::mma_kernel(Gemm::default(), MmaTile::Compact).unwrap();
    for (backend, subgroup_size) in [(Backend::Cuda, 32), (Backend::Hip, 32), (Backend::Hip, 64)] {
        let facts = Gpu {
            subgroup_size,
            ..gpu(backend)
        };
        for workgroup_count in [1, 2, 7, 512] {
            let LaunchDecision::Run(plan) = kernel
                .plan(
                    &args,
                    &MmaLaunch { workgroup_count },
                    &LaunchContext {
                        gpu: &facts,
                        function: &resources(),
                    },
                )
                .unwrap()
            else {
                panic!()
            };
            assert_eq!(plan.config.workgroup_count, [workgroup_count, 1, 1]);
            assert_eq!(plan.config.workgroup_size, [4 * subgroup_size, 1, 1]);
            assert_eq!(plan.config.dynamic_shared_bytes, MmaTile::Compact.shared_bytes::<F16>());
        }
    }
    let mut limits = resources();
    limits.max_work_items_per_workgroup = 64;
    assert!(
        kernel
            .plan(
                &args,
                &MmaLaunch::default(),
                &LaunchContext {
                    gpu: &gpu(Backend::Cuda),
                    function: &limits
                }
            )
            .is_err()
    );
    for width in [32, 64] {
        let mut hip = gpu(Backend::Hip);
        hip.subgroup_size = width;
        let LaunchDecision::Run(plan) = kernel
            .plan(
                &args,
                &MmaLaunch::default(),
                &LaunchContext {
                    gpu: &hip,
                    function: &resources(),
                },
            )
            .unwrap()
        else {
            panic!()
        };
        assert_eq!(plan.config.workgroup_size, [4 * width, 1, 1]);
        assert_eq!(plan.config.dynamic_shared_bytes, MmaTile::Compact.shared_bytes::<F16>());
    }
    limits = resources();
    limits.max_dynamic_shared_bytes = MmaTile::Compact.shared_bytes::<F16>() - 1;
    assert!(
        kernel
            .plan(
                &args,
                &MmaLaunch::default(),
                &LaunchContext {
                    gpu: &gpu(Backend::Cuda),
                    function: &limits
                }
            )
            .is_err()
    );
}
#[test]
fn tf32_ties_are_even_and_preserve_exceptional_values() {
    use clumsy_compute::mma::Tf32Rne as R;
    assert_eq!(R::convert(f32::from_bits(0x3f801000)), 0x3f800000);
    assert_eq!(R::convert(f32::from_bits(0x3f803000)), 0x3f804000);
    assert_eq!(R::convert(f32::from_bits(0xbf801000)), 0xbf800000);
    assert_eq!(R::convert(f32::INFINITY), f32::INFINITY.to_bits());
    assert!(f32::from_bits(R::convert(f32::NAN)).is_nan());
}
