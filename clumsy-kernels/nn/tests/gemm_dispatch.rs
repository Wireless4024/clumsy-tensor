#![cfg(feature = "alloc")]
use clumsy_compute::{
    DynLayout,
    F16,
    launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
        LaunchError,
    },
    memory::Global,
    nn::{
        Gemm,
        GemmKernelMode,
        gemm::{
            Alu,
            GemmConfig,
            GemmDispatch,
            GemmWork,
            Mma,
            Shape,
            arithmetic::Widen,
        },
    },
};
use clumsy_kernels_nn::{
    PreparedMatmul,
    arguments::WideMatmulArgs,
    matmul::{
        self,
        GemmLaunch,
        MatmulChoice,
        TileWorker,
        alu::AluMatmulKernel,
        mma::MmaMatmulKernel,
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
        max_grid_dim: [512, 65535, 65535],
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
fn const_shape_infers_view_and_stack_workspace() {
    use clumsy_compute::memory::Memory;
    let a = [1f32, 2., 3., 4., 5., 6.];
    let b = [2f32, 1., -1., 3., 4., -2.];
    let mut c = [99f32; 4];
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[1, 2, 3]).unwrap(),
        &DynLayout::contiguous(&[1, 1, 3, 2]).unwrap(),
    )
    .unwrap();
    let args = prepared.bind(a.as_ptr(), b.as_ptr(), c.as_mut_ptr());
    assert!(prepared.output_layout().dims().eq([1, 1, 2, 2]));
    assert!(prepared.metadata().is_empty());
    assert_eq!(args.batch_rank, 0);
    const WORDS: usize = GemmConfig::<Alu, f32, { Shape::Wide }>::SHARED.len();
    #[repr(align(16))]
    struct Aligned<T>(T);
    let mut storage = Aligned(core::mem::MaybeUninit::<[f32; WORDS]>::uninit());
    let scratch = storage.0.as_mut_ptr().cast::<f32>();
    unsafe {
        scratch.set(0, -99f32);
    }
    unsafe {
        GemmDispatch::<Alu>::dispatch::<{ Shape::Wide }>(GemmWork::<Widen<f32, f32>, _, _>::new(&args, scratch));
    }
    // Dense CPU dispatch must actually stage the shared tile, not call map_alu.
    assert_eq!(unsafe { scratch.get(0) }, a[0]);
    assert_eq!(c, [12., 1., 27., 7.]);
}

#[test]
fn transposed_f16_export_uses_the_wide_tiled_policy() {
    use clumsy_compute::memory::CpuScratch;
    const M: usize = 64;
    const N: usize = 128;
    const K: usize = 2;
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[M, K]).unwrap(),
        &DynLayout::strided(&[K, N], &[1, K]).unwrap(),
    )
    .unwrap();
    let a = [F16::from_f32(1.); M * K];
    let b = core::array::from_fn::<_, { N * K }, _>(|i| F16::from_f32((i / K + i % K) as f32));
    let expected = |i: usize| F16::from_f32((2 * (i % N) + 1) as f32);
    let guard = F16::from_f32(-1.);
    let mut out = [guard; M * N + 2];
    let bind = |out: &mut [F16]| prepared.bind(a.as_ptr(), b.as_ptr(), out.as_mut_ptr().wrapping_add(1));
    let kernel = F16::FULL;
    let args = bind(&mut out);
    let LaunchDecision::Run(plan) = kernel
        .plan(
            &args,
            &GemmLaunch { workgroup_count: 1 },
            &LaunchContext {
                gpu: &gpu(),
                function: &resources(),
            },
        )
        .unwrap()
    else {
        panic!("transposed tile was skipped")
    };
    const WORDS: usize = GemmConfig::<Alu, F16, { Shape::Wide }>::SHARED.len();
    assert_eq!(plan.config.dynamic_shared_bytes, WORDS * size_of::<F16>());
    assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
    unsafe { kernel.dispatch(args) };
    assert!(
        out[1..=M * N]
            .iter()
            .enumerate()
            .all(|(i, &value)| value == expected(i))
    );
    assert_eq!([out[0], out[M * N + 1]], [guard; 2]);

    // Distinguish the staged path from the numerically equivalent reference.
    out.fill(guard);
    let mut storage = CpuScratch::<F16, WORDS>::uninit();
    let mut requested = false;
    unsafe {
        GemmDispatch::<Alu>::wide_f16_f32(&bind(&mut out), || {
            requested = true;
            storage.view_mut()
        })
    };
    assert!(requested);
    assert!(
        out[1..=M * N]
            .iter()
            .enumerate()
            .all(|(i, &value)| value == expected(i))
    );
}

#[test]
fn exact_grid_applies_to_tiles_reference_and_empty_contraction() {
    let kernel = f32::alu_kernel(Gemm::default()).unwrap();
    for (m, n, k, batch, transpose) in [
        (129, 257, 17, false, false),
        (3, 5, 7, true, false),
        (3, 5, 7, false, true),
        (3, 5, 0, false, false),
    ] {
        let left = DynLayout::contiguous(&if batch { vec![2, m, k] } else { vec![m, k] }).unwrap();
        let right = DynLayout::strided(&[k, n], &if transpose { [1, k] } else { [n, 1] }).unwrap();
        let prepared = PreparedMatmul::new(&left, &right).unwrap();
        let args = prepared.bind::<f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
        for workgroup_count in [1, 7, 512] {
            let LaunchDecision::Run(plan) = kernel
                .plan(
                    &args,
                    &GemmLaunch { workgroup_count },
                    &LaunchContext {
                        gpu: &gpu(),
                        function: &resources(),
                    },
                )
                .unwrap()
            else {
                panic!()
            };
            assert_eq!(plan.config.workgroup_count, [workgroup_count, 1, 1]);
            if !batch && !transpose && k != 0 {
                assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
                assert_eq!(plan.config.dynamic_shared_bytes, 12544);
            } else {
                assert_eq!(plan.config.dynamic_shared_bytes, 0);
            }
        }
        assert!(
            kernel
                .plan(
                    &args,
                    &GemmLaunch { workgroup_count: 513 },
                    &LaunchContext {
                        gpu: &gpu(),
                        function: &resources()
                    }
                )
                .is_err()
        );
    }
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[0, 7]).unwrap(),
        &DynLayout::contiguous(&[7, 5]).unwrap(),
    )
    .unwrap();
    let args = prepared.bind::<f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    assert!(matches!(
        kernel
            .plan(
                &args,
                &GemmLaunch { workgroup_count: 7 },
                &LaunchContext {
                    gpu: &gpu(),
                    function: &resources()
                }
            )
            .unwrap(),
        LaunchDecision::Skip
    ));
}

#[test]
fn compiled_entries_share_requirements_without_a_shape_argument() {
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[128, 128]).unwrap(),
        &DynLayout::contiguous(&[128, 256]).unwrap(),
    )
    .unwrap();
    let args = prepared.bind::<F16>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    let mut names = std::collections::HashSet::new();
    for (shape, tiles) in [
        (Shape::Compact, 8),
        (Shape::Wide, 4),
        (Shape::Large, 2),
        (Shape::Deep, 4),
    ] {
        let kernel = F16::mma_kernel(Gemm::default(), shape).unwrap();
        assert!(names.insert(kernel.name()));
        assert_eq!(kernel.parameter_size(), size_of_val(&args));
        for (backend, subgroup_size) in [(Backend::Cuda, 32), (Backend::Hip, 32), (Backend::Hip, 64)] {
            let facts = Gpu {
                backend,
                subgroup_size,
                ..gpu()
            };
            for workgroup_count in [0, 1, 7] {
                let LaunchDecision::Run(plan) = kernel
                    .plan(
                        &args,
                        &GemmLaunch { workgroup_count },
                        &LaunchContext {
                            gpu: &facts,
                            function: &resources(),
                        },
                    )
                    .unwrap()
                else {
                    panic!()
                };
                assert_eq!(
                    plan.config.workgroup_count,
                    [if workgroup_count == 0 { tiles } else { workgroup_count }, 1, 1]
                );
                assert_eq!(plan.config.workgroup_size, [4 * subgroup_size, 1, 1]);
                assert_eq!(plan.config.dynamic_shared_bytes, shape.shared_bytes::<F16>());
            }
        }
        assert!(matches!(
            kernel.plan(
                &args,
                &GemmLaunch { workgroup_count: 513 },
                &LaunchContext {
                    gpu: &gpu(),
                    function: &resources()
                }
            ),
            Err(LaunchError::InvalidGeometry(_))
        ));
    }
    let deep = F16::mma_kernel(Gemm::default(), Shape::Deep).unwrap();
    let requirements = GemmConfig::<Mma, F16, { Shape::Deep }>::REQUIREMENTS;
    // Querying a wave64 image does not change this compilation's metadata.
    assert_eq!(
        requirements.workgroup_size,
        [4 * clumsy_compute::subgroup::DEFAULT_LANES as u32, 1, 1]
    );
    assert_eq!(requirements.workgroup_size, [128, 1, 1]);
    assert_eq!(requirements.shared_bytes, 73728);
    let mut limited = resources();
    limited.max_dynamic_shared_bytes = requirements.shared_bytes - 1;
    assert!(
        deep.plan(
            &args,
            &GemmLaunch { workgroup_count: 1 },
            &LaunchContext {
                gpu: &gpu(),
                function: &limited
            }
        )
        .is_err()
    );
}

#[test]
fn explicit_custom_mode_preserves_arithmetic_and_shape_selection() {
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[128, 128]).unwrap(),
        &DynLayout::contiguous(&[128, 128]).unwrap(),
    )
    .unwrap();
    let args = prepared.bind::<f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    let reduced = Gemm {
        reduced_precision: true,
        reduced_accumulator_precision: false,
    };
    assert!(matches!(
        matmul::select_with_mode(&args, reduced, &gpu(), None, GemmKernelMode::Alu),
        Some(MatmulChoice::Alu(_))
    ));
    assert!(matches!(
        matmul::select_with_mode(&args, Gemm::default(), &gpu(), None, GemmKernelMode::Mma),
        Some(MatmulChoice::Alu(_))
    ));
    assert!(matches!(
        matmul::select_with_mode(&args, reduced, &gpu(), Some(Shape::Deep), GemmKernelMode::Mma),
        Some(MatmulChoice::Mma { tile: Shape::Deep, .. })
    ));
    let mut hip = gpu();
    hip.backend = Backend::Hip;
    assert!(matches!(
        matmul::select_with_mode(&args, reduced, &hip, None, GemmKernelMode::Mma),
        Some(MatmulChoice::Alu(_))
    ));
}

#[test]
fn half_input_compact_requires_row_major_b_and_additional_parallelism() {
    for (compute_units, strides, expected) in [
        (76, [1024, 1], Shape::Compact),
        (76, [1, 1024], Shape::Wide),
        (64, [1024, 1], Shape::Wide),
    ] {
        let mut gpu = gpu();
        gpu.compute_unit_count = compute_units;
        let prepared = PreparedMatmul::new(
            &DynLayout::contiguous(&[1024, 1024]).unwrap(),
            &DynLayout::strided(&[1024, 1024], &strides).unwrap(),
        )
        .unwrap();
        let args = prepared.bind::<F16>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
        assert!(
            matches!(matmul::select_with_mode(&args, Gemm::default(), &gpu, None, GemmKernelMode::Mma),
            Some(MatmulChoice::Mma { tile, .. }) if tile == expected)
        );
    }
}

#[test]
fn projection_prefers_reuse_only_when_the_large_tiles_fill_the_device() {
    let mut gpu = gpu();
    let (m, n, k) = (512, 4096, 4096);
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[m, k]).unwrap(),
        &DynLayout::strided(&[k, n], &[1, k]).unwrap(),
    )
    .unwrap();
    let args = prepared.bind::<F16>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    let tile = |g: &Gpu| match matmul::select_with_mode(&args, Gemm::default(), g, None, GemmKernelMode::Mma) {
        Some(MatmulChoice::Mma { tile, .. }) => tile,
        _ => panic!("expected native F16 MMA"),
    };
    assert_eq!(tile(&gpu), Shape::Large);
    gpu.compute_unit_count = 129;
    assert_eq!(tile(&gpu), Shape::Wide);
}

/// A fixed-tile worker addresses some operands as aligned 128-bit packets. Its
/// plan refuses each of those operands when it is off a 16-byte boundary.
#[test]
fn fixed_tile_plans_reject_each_misaligned_packet_operand() {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_nn::matmul::{
        direct,
        fragment,
        fused,
        overlap,
        splitk,
    };
    #[repr(align(16))]
    struct Aligned([f32; 4]);
    let (a, b) = (Aligned([0.; 4]), Aligned([0.; 4]));
    let (mut c, mut p) = (Aligned([0.; 4]), Aligned([0.; 4]));
    let mut completed = 0u32;
    // Planning reads addresses and extents only; nothing dereferences these.
    let (lhs, rhs) = (a.0.as_ptr(), b.0.as_ptr());
    let (output, partial) = (c.0.as_mut_ptr(), p.0.as_mut_ptr());
    let completed = &raw mut completed;
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[64, 16]).unwrap(),
        &DynLayout::contiguous(&[16, 128]).unwrap(),
    )
    .unwrap();
    let runs = |result: clumsy_compute::launch::PlanResult| matches!(result, Ok(LaunchDecision::Run(_)));
    let mut admitted = Vec::new();

    // Element shifts of lhs, rhs and output.
    let wide =
        |[a, b, c]: [usize; 3]| prepared.bind::<f32>(lhs.wrapping_add(a), rhs.wrapping_add(b), output.wrapping_add(c));
    for (name, kernel, packets) in [
        (
            "fragment",
            fragment::clumsy_gemm_simt_frag4_64_f32::TYPED,
            &[[1, 0, 0], [0, 1, 0]][..],
        ),
        (
            "overlap",
            overlap::clumsy_gemm_alu_direct_a_overlap2_f32::TYPED,
            &[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        ),
        (
            "direct",
            direct::clumsy_gemm_alu_direct_a_s1_f32::TYPED,
            &[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        ),
    ] {
        assert!(
            runs(kernel.plan(
                &wide([0; 3]),
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &resources()
                }
            )),
            "{name}"
        );
        for &shift in packets {
            if runs(kernel.plan(
                &wide(shift),
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &resources(),
                },
            )) {
                admitted.push(format!("{name} {shift:?}"));
            }
        }
    }

    // Element shifts of lhs, rhs and the partials.
    let split = |[a, b, p]: [usize; 3]| splitk::SplitKArgs {
        lhs: Global::new(lhs.wrapping_add(a)),
        rhs: Global::new(rhs.wrapping_add(b)),
        partial: Global::new_mut(partial.wrapping_add(p)),
        m: 64,
        n: 128,
        k: 16,
        partitions: 1,
    };
    let kernel = splitk::clumsy_gemm_alu_splitk_64x128_f32::TYPED;
    assert!(
        runs(kernel.plan(
            &split([0; 3]),
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &resources()
            }
        )),
        "split-K"
    );
    for shift in [[1, 0, 0], [0, 1, 0], [0, 0, 1]] {
        if runs(kernel.plan(
            &split(shift),
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &resources(),
            },
        )) {
            admitted.push(format!("split-K {shift:?}"));
        }
    }

    // Element shifts of lhs, rhs, the partials and output.
    let fused = |[a, b, p, c]: [usize; 4]| fused::SplitKFusedArgs {
        lhs: Global::new(lhs.wrapping_add(a)),
        rhs: Global::new(rhs.wrapping_add(b)),
        partial: Global::new_mut(partial.wrapping_add(p)),
        m: 64,
        n: 128,
        k: 16,
        partitions: 1,
        output: Global::new_mut(output.wrapping_add(c)),
        completed: Global::new_mut(completed),
    };
    let kernel = fused::clumsy_gemm_alu_splitk_fused_vec4_unroll8_f32::TYPED;
    assert!(
        runs(kernel.plan(
            &fused([0; 4]),
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &resources()
            }
        )),
        "fused split-K"
    );
    for shift in [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] {
        if runs(kernel.plan(
            &fused(shift),
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &resources(),
            },
        )) {
            admitted.push(format!("fused split-K {shift:?}"));
        }
    }
    assert!(admitted.is_empty(), "misaligned packet operands admitted: {admitted:?}");
}

// Metadata fixtures use synthetic aligned addresses and are never dispatched
// successfully. Refused checked entries must not dereference any of them.
fn fixed_packet() -> WideMatmulArgs<f32> {
    WideMatmulArgs {
        lhs: Global::new(0x1000 as *const f32),
        rhs: Global::new(0x2000 as *const f32),
        output: Global::new_mut(0x3000 as *mut f32),
        len: 64 * 128,
        m: 64,
        n: 128,
        k: 16,
        lhs_strides: [16, 1],
        rhs_strides: [128, 1],
        axes: Global::new(core::ptr::null()),
        batch_rank: 0,
    }
}
fn split_packet() -> matmul::splitk::SplitKArgs {
    matmul::splitk::SplitKArgs {
        lhs: Global::new(0x1000 as *const f32),
        rhs: Global::new(0x2000 as *const f32),
        partial: Global::new_mut(0x4000 as *mut f32),
        m: 64,
        n: 128,
        k: 16,
        partitions: 1,
    }
}
fn fused_packet() -> matmul::fused::SplitKFusedArgs {
    matmul::fused::SplitKFusedArgs {
        lhs: Global::new(0x1000 as *const f32),
        rhs: Global::new(0x2000 as *const f32),
        partial: Global::new_mut(0x4000 as *mut f32),
        output: Global::new_mut(0x3000 as *mut f32),
        completed: Global::new_mut(0x5000 as *mut u32),
        m: 64,
        n: 128,
        k: 16,
        partitions: 1,
    }
}
fn refused<W: TileWorker>(args: W::Args) {
    let error = W::admit(&args).unwrap_err();
    assert!(matches!(error, LaunchError::InvalidWork(_)));
    assert_eq!(
        W::KERNEL.plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &resources()
            }
        ),
        Err(error)
    );
    // Admission was refused: no pointee validity is required by this entry.
    assert_eq!(unsafe { W::dispatch_checked(args) }, Err(error));
}

#[test]
fn checked_tile_entries_refuse_packet_domains_without_touching_pointers() {
    use matmul::{
        fragment,
        fused,
        overlap,
        splitk,
    };
    for shift in 0..3 {
        let make = || {
            let mut a = fixed_packet();
            match shift {
                0 => a.lhs = Global::new(0x1004 as *const f32),
                1 => a.rhs = Global::new(0x2004 as *const f32),
                _ => a.output = Global::new_mut(0x3004 as *mut f32),
            }
            a
        };
        if shift < 2 {
            refused::<fragment::Worker>(make());
        }
        refused::<overlap::Worker>(make());
        refused::<matmul::direct::Worker<false>>(make());
        let mut transposed = make();
        transposed.rhs_strides = [1, transposed.k];
        refused::<matmul::direct::Worker<true>>(transposed);
    }
    for shift in 0..4 {
        let mut a = split_packet();
        let mut b = fused_packet();
        match shift {
            0 => {
                a.lhs = Global::new(0x1004 as *const f32);
                b.lhs = a.lhs;
            }
            1 => {
                a.rhs = Global::new(0x2004 as *const f32);
                b.rhs = a.rhs;
            }
            2 => {
                a.partial = Global::new_mut(0x4004 as *mut f32);
                b.partial = a.partial;
            }
            _ => b.output = Global::new_mut(0x3004 as *mut f32),
        }
        if shift < 3 {
            refused::<splitk::Worker>(a);
        }
        refused::<fused::Worker>(b);
    }
    for axis in 0..3 {
        for value in [0, 1] {
            let make = || {
                let mut a = fixed_packet();
                match axis {
                    0 => a.m = value,
                    1 => {
                        a.n = value;
                        a.rhs_strides = [value, 1];
                    }
                    _ => {
                        a.k = value;
                        a.lhs_strides = [value, 1];
                    }
                }
                a
            };
            refused::<fragment::Worker>(make());
            refused::<overlap::Worker>(make());
            refused::<matmul::direct::Worker<false>>(make());
            let mut a = split_packet();
            let mut b = fused_packet();
            match axis {
                0 => {
                    a.m = value;
                    b.m = value;
                }
                1 => {
                    a.n = value;
                    b.n = value;
                }
                _ => {
                    a.k = value;
                    b.k = value;
                }
            }
            refused::<splitk::Worker>(a);
            refused::<fused::Worker>(b);
        }
    }
    for partitions in [0, 33, u64::MAX] {
        let mut a = split_packet();
        a.partitions = partitions;
        let mut b = fused_packet();
        b.partitions = partitions;
        refused::<splitk::Worker>(a);
        refused::<fused::Worker>(b);
    }
    for invalid in 0..3 {
        let make = || {
            let mut a = fixed_packet();
            match invalid {
                0 => a.batch_rank = 1,
                1 => a.lhs_strides = [17, 1],
                _ => a.rhs_strides = [1, 16],
            }
            a
        };
        refused::<fragment::Worker>(make());
        refused::<overlap::Worker>(make());
        refused::<matmul::direct::Worker<false>>(make());
    }
}

#[test]
fn tile_admission_retains_worker_specific_limits_and_work_units() {
    use matmul::{
        fragment,
        fused,
        overlap,
        splitk,
    };
    let mut a = fixed_packet();
    assert_eq!(fragment::Worker::admit(&a), Ok(512));
    assert_eq!(overlap::Worker::admit(&a), Ok(256));
    assert_eq!(matmul::direct::Worker::<false>::admit(&a), Ok(256));
    // Actual direct staging includes padded A, and fused staging adds an arrival flag.
    assert_eq!(matmul::direct::Worker::<false>::SCRATCH_BYTES, 12544);
    assert_eq!(splitk::Worker::SCRATCH_BYTES, 12544);
    assert_eq!(fused::Worker::SCRATCH_BYTES, 12548);
    assert_eq!(overlap::Worker::SCRATCH_BYTES, 25088);
    a.k = 8;
    a.lhs_strides = [8, 1];
    // The shader's internal K8 panel does not expand the public full-tile plan.
    assert!(overlap::Worker::admit(&a).is_err());
    a.output = Global::new_mut(0x3004 as *mut f32);
    assert_eq!(fragment::Worker::admit(&a), Ok(512));
    let mut a = split_packet();
    let mut b = fused_packet();
    for partitions in [1, 2, 32] {
        a.partitions = partitions;
        a.k = 16 * partitions;
        b.partitions = partitions;
        b.k = 16 * partitions;
        assert_eq!(splitk::Worker::admit(&a), Ok(256 * partitions));
        assert_eq!(fused::Worker::admit(&b), Ok(256 * partitions));
    }
    a.k -= 1;
    b.k -= 1;
    refused::<splitk::Worker>(a);
    refused::<fused::Worker>(b);
}

fn overflow_before_device<W: TileWorker>(args: W::Args, malformed: W::Args) {
    let limited = Gpu {
        max_work_items_per_workgroup: 128,
        ..gpu()
    };
    assert_eq!(W::admit(&args), Err(LaunchError::ArithmeticOverflow));
    assert_eq!(
        W::KERNEL.plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &limited,
                function: &resources()
            }
        ),
        Err(LaunchError::ArithmeticOverflow)
    );
    assert_eq!(
        unsafe { W::dispatch_checked(args) },
        Err(LaunchError::ArithmeticOverflow)
    );
    let error = W::admit(&malformed).unwrap_err();
    assert!(matches!(error, LaunchError::InvalidWork(_)));
    assert_eq!(
        W::KERNEL.plan(
            &malformed,
            &(),
            &LaunchContext {
                gpu: &limited,
                function: &resources()
            }
        ),
        Err(error)
    );
    assert_eq!(unsafe { W::dispatch_checked(malformed) }, Err(error));
}

#[test]
fn tile_packet_errors_precede_work_overflow_and_device_limits() {
    use matmul::{
        fragment,
        fused,
        overlap,
        splitk,
    };
    let wide = || {
        let mut a = fixed_packet();
        a.m = 1 << 63;
        a
    };
    let malformed = || {
        let mut a = wide();
        a.lhs = Global::new(0x1004 as *const f32);
        a
    };
    overflow_before_device::<fragment::Worker>(wide(), malformed());
    overflow_before_device::<overlap::Worker>(wide(), malformed());
    overflow_before_device::<matmul::direct::Worker<false>>(wide(), malformed());
    let mut a = split_packet();
    a.m = 1 << 63;
    let mut bad = split_packet();
    bad.m = a.m;
    bad.partial = Global::new_mut(0x4004 as *mut f32);
    overflow_before_device::<splitk::Worker>(a, bad);
    let mut a = fused_packet();
    a.m = 1 << 63;
    let mut bad = fused_packet();
    bad.m = a.m;
    bad.partial = Global::new_mut(0x4004 as *mut f32);
    overflow_before_device::<fused::Worker>(a, bad);
    let limited = Gpu {
        max_work_items_per_workgroup: 128,
        ..gpu()
    };
    for kernel in [
        fragment::Worker::KERNEL,
        overlap::Worker::KERNEL,
        matmul::direct::Worker::<false>::KERNEL,
    ] {
        assert!(matches!(
            kernel.plan(
                &fixed_packet(),
                &(),
                &LaunchContext {
                    gpu: &limited,
                    function: &resources()
                }
            ),
            Err(LaunchError::InvalidGeometry(_))
        ));
    }
    assert!(matches!(
        splitk::Worker::KERNEL.plan(
            &split_packet(),
            &(),
            &LaunchContext {
                gpu: &limited,
                function: &resources()
            }
        ),
        Err(LaunchError::InvalidGeometry(_))
    ));
    assert!(matches!(
        fused::Worker::KERNEL.plan(
            &fused_packet(),
            &(),
            &LaunchContext {
                gpu: &limited,
                function: &resources()
            }
        ),
        Err(LaunchError::InvalidGeometry(_))
    ));
}

#[test]
fn checked_fragment_cpu_entry_runs_admitted_host_storage() {
    #[repr(align(16))]
    struct Aligned<T>(T);
    let lhs = Aligned(core::array::from_fn::<_, { 64 * 8 }, _>(|i| (i % 5) as f32 - 2.));
    let rhs = Aligned(core::array::from_fn::<_, { 8 * 64 }, _>(|i| (i % 7) as f32 - 3.));
    let mut output = Aligned([99_f32; 64 * 64 + 8]);
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[64, 8]).unwrap(),
        &DynLayout::contiguous(&[8, 64]).unwrap(),
    )
    .unwrap();
    let args = prepared.bind(lhs.0.as_ptr(), rhs.0.as_ptr(), output.0[4..].as_mut_ptr());
    // Disjoint aligned arrays have full extents and remain alive throughout dispatch.
    unsafe { matmul::fragment::Worker::dispatch_checked(args).unwrap() };
    for row in 0..64 {
        for col in 0..64 {
            let expected = (0..8).map(|k| lhs.0[row * 8 + k] * rhs.0[k * 64 + col]).sum::<f32>();
            assert_eq!(output.0[4 + row * 64 + col], expected);
        }
    }
    assert_eq!(&output.0[..4], &[99.; 4]);
    assert_eq!(&output.0[4 + 64 * 64..], &[99.; 4]);
}

#[test]
fn direct_transposed_packet_errors_precede_resource_limits() {
    use matmul::direct::Worker;
    let device = Gpu {
        backend: Backend::Hip,
        ..gpu()
    };
    let context = LaunchContext {
        gpu: &device,
        function: &resources(),
    };
    let mut args = fixed_packet();
    args.rhs_strides = [1, args.k];
    assert_eq!(Worker::<true>::admit(&args), Ok(256));
    let LaunchDecision::Run(plan) = Worker::<true>::KERNEL.plan(&args, &(), &context).unwrap() else {
        panic!("one complete direct tile must launch");
    };
    assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
    let limited = Gpu {
        max_work_items_per_workgroup: 128,
        ..device
    };
    let context = LaunchContext {
        gpu: &limited,
        ..context
    };
    assert!(matches!(
        Worker::<true>::KERNEL.plan(&args, &(), &context),
        Err(LaunchError::InvalidGeometry(_))
    ));
    args.m = 1 << 63;
    assert_eq!(
        Worker::<true>::KERNEL.plan(&args, &(), &context),
        Err(LaunchError::ArithmeticOverflow)
    );
    args.lhs = Global::new(0x1004 as *const f32);
    assert_eq!(
        Worker::<true>::KERNEL.plan(&args, &(), &context),
        Err(LaunchError::InvalidWork(
            "direct A staging requires aligned contiguous F32 tiles"
        ))
    );
    refused::<Worker<true>>(args);
}

#[test]
fn checked_direct_cpu_entries_keep_both_dense_rhs_orientations() {
    #[repr(align(16))]
    struct Aligned<T>(T);
    let lhs = Aligned(core::array::from_fn::<_, { 64 * 16 }, _>(|i| (i % 5) as f32 - 2.));
    let rhs = Aligned(core::array::from_fn::<_, { 16 * 128 }, _>(|i| (i % 7) as f32 - 3.));
    let transposed = Aligned(core::array::from_fn::<_, { 16 * 128 }, _>(|i| {
        rhs.0[(i % 16) * 128 + i / 16]
    }));
    for bt in [false, true] {
        let mut output = Aligned([99_f32; 64 * 128 + 8]);
        let prepared = PreparedMatmul::new(
            &DynLayout::contiguous(&[64, 16]).unwrap(),
            &if bt {
                DynLayout::strided(&[16, 128], &[1, 16]).unwrap()
            } else {
                DynLayout::contiguous(&[16, 128]).unwrap()
            },
        )
        .unwrap();
        let args = prepared.bind(
            lhs.0.as_ptr(),
            if bt { transposed.0.as_ptr() } else { rhs.0.as_ptr() },
            output.0[4..].as_mut_ptr(),
        );
        // Live aligned operands and a disjoint guarded output cover the complete tile.
        unsafe {
            if bt {
                matmul::direct::Worker::<true>::dispatch_checked(args)
            } else {
                matmul::direct::Worker::<false>::dispatch_checked(args)
            }
            .unwrap();
        }
        for row in 0..64 {
            for col in 0..128 {
                let expected = (0..16).map(|k| lhs.0[row * 16 + k] * rhs.0[k * 128 + col]).sum::<f32>();
                assert_eq!(output.0[4 + row * 128 + col], expected);
            }
        }
        assert_eq!(&output.0[..4], &[99.; 4]);
        assert_eq!(&output.0[4 + 64 * 128..], &[99.; 4]);
    }
}
