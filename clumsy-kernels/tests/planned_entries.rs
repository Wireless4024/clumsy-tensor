use clumsy_compute::{
    DynLayout,
    launch::LaunchContext,
    ops::Add,
    raw_tensor::MapWork,
};
use clumsy_kernels::binary::arguments::BinaryArgs;
use clumsy_kernels::binary::arguments::BinaryEntry;
use clumsy_kernels::binary::arguments::BinaryKernel;
use clumsy_kernels::binary::prepare;

#[test]
fn six_axes_are_additive_and_large_fields_keep_the_wide_fallback() {
    assert_eq!(size_of::<BinaryArgs<f32>>(), 160);
    for rank in 1..=9 {
        let dims = vec![2; rank];
        let strides: Vec<usize> = (0..rank).map(|i| 3usize.pow(i as u32)).collect();
        let layout = DynLayout::strided(&dims, &strides).unwrap();
        let prepared = prepare(&layout, &layout).unwrap();
        let args = prepared.bind(
            core::ptr::null::<f32>(),
            core::ptr::null::<f32>(),
            core::ptr::null_mut::<f32>(),
        );
        assert_eq!(args.is_contiguous(), rank == 1);
        assert_eq!(args.is_indirect(), rank > 6);
        assert_eq!(prepared.metadata().is_empty(), rank <= 6);
    }
    if usize::BITS > 32 {
        let a = DynLayout::strided(&[2; 5], &[1usize << 40, 93, 27, 7, 2]).unwrap();
        let prepared = prepare(&a, &a).unwrap();
        assert_eq!(prepared.metadata().len(), 5 * 3 * 8);
        let args = prepared.bind(
            core::ptr::null::<f32>(),
            core::ptr::null::<f32>(),
            core::ptr::null_mut::<f32>(),
        );
        assert!(args.is_indirect());
    }
}

#[test]
fn prepared_selection_preserves_all_values_for_inline_and_external_ranks() {
    for rank in 1..=9 {
        for trial in 0usize..4 {
            let dims: Vec<_> = (0..rank).map(|i| 2 + (i + trial) % 2).collect();
            let mut sa = vec![0; rank];
            let mut sb = vec![0; rank];
            let mut a_span = 1;
            let mut b_span = 1;
            for i in (0..rank).rev() {
                sa[i] = a_span + 2 + i % 3;
                sb[i] = if (i + trial) % 3 == 0 {
                    0
                } else {
                    b_span + 3 + 2 * (i % 2)
                };
                a_span += (dims[i] - 1) * sa[i];
                b_span += (dims[i] - 1) * sb[i];
            }
            let a: Vec<f32> = (0..a_span + 2).map(|i| i as f32 * 0.25).collect();
            let b: Vec<f32> = (0..b_span + 3).map(|i| i as f32 * -0.125).collect();
            let al = DynLayout::strided(&dims, &sa).unwrap();
            let bl = DynLayout::strided(&dims, &sb).unwrap();
            let prepared = prepare(&al, &bl).unwrap();
            let len: usize = dims.iter().product();
            let work = prepared.work::<f32>().unwrap();
            let mut output = vec![-999.0f32; len + 2];
            let args = prepared
                .bind(
                    a.as_ptr().wrapping_add(1),
                    b.as_ptr().wrapping_add(2),
                    output.as_mut_ptr().wrapping_add(1),
                )
                .with_parameter(Add);
            assert_eq!(args.rank(), rank, "fixture must not normalize to a smaller rank");
            assert_eq!(args.is_indirect(), rank > 6);
            let kernel = args.kernel_with_work(&work).unwrap();
            assert_eq!(
                args.entry(),
                if rank <= 6 {
                    BinaryEntry::InlineStrided
                } else {
                    BinaryEntry::Strided
                }
            );
            assert_eq!(
                kernel.name(),
                if rank <= 6 {
                    "clumsy_add_f32_inline_strided"
                } else {
                    "clumsy_add_f32_strided"
                }
            );
            unsafe {
                kernel.dispatch(args);
            }
            let mut coordinates = vec![0; rank];
            for value in &output[1..len + 1] {
                let a_offset = 1 + coordinates.iter().zip(&sa).map(|(c, s)| c * s).sum::<usize>();
                let b_offset = 2 + coordinates.iter().zip(&sb).map(|(c, s)| c * s).sum::<usize>();
                assert_eq!(*value, a[a_offset] + b[b_offset]);
                for i in (0..rank).rev() {
                    coordinates[i] += 1;
                    if coordinates[i] < dims[i] {
                        break;
                    }
                    coordinates[i] = 0;
                }
            }
            assert_eq!((output[0], output[len + 1]), (-999.0, -999.0));
        }
    }
}

#[test]
fn selection_ignores_alignment_and_rejects_a_stale_count() {
    #[repr(align(16))]
    struct Aligned([f32; 20]);
    let a = Aligned([1.; 20]);
    let b = Aligned([2.; 20]);
    let mut out = Aligned([0.; 20]);
    let layout = DynLayout::contiguous(&[17]).unwrap();
    let prepared = prepare(&layout, &layout).unwrap();
    let work = prepared.work::<f32>().unwrap();
    let aligned = prepared
        .bind(a.0.as_ptr(), b.0.as_ptr(), out.0.as_mut_ptr())
        .with_parameter(Add);
    assert_eq!(
        aligned.kernel_with_work(&work).unwrap().name(),
        "clumsy_add_f32_contiguous"
    );
    let skewed = prepared
        .bind(a.0.as_ptr().wrapping_add(1), b.0.as_ptr(), out.0.as_mut_ptr())
        .with_parameter(Add);
    assert_eq!(
        skewed.kernel_with_work(&work).unwrap().name(),
        "clumsy_add_f32_contiguous"
    );
    assert!(aligned.kernel_with_work(&MapWork::scalar(16)).is_err());
    let scalar = aligned.kernel_with_work(&MapWork::scalar(17)).unwrap();
    unsafe {
        scalar.dispatch(aligned);
    }
    assert_eq!(&out.0[..17], &[3.; 17]);
}

fn gpu(compute_unit_count: u32) -> clumsy_compute::launch::Gpu {
    clumsy_compute::launch::Gpu {
        backend: clumsy_compute::launch::Backend::Cuda,
        compute_capability: (8, 9),
        compute_unit_count,
        multiprocessor_count: compute_unit_count,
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
fn resources() -> clumsy_compute::launch::KernelResources {
    clumsy_compute::launch::KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 32,
        static_shared_bytes: 0,
        local_bytes: 0,
        max_dynamic_shared_bytes: 49152,
    }
}

#[test]
fn contiguous_plan_counts_scalar_jobs_and_rejects_a_stale_count() {
    use clumsy_compute::launch::{
        LaunchDecision,
        LaunchError,
    };
    let layout = DynLayout::contiguous(&[4097]).unwrap();
    let prepared = prepare(&layout, &layout).unwrap();
    let work = prepared.work::<f32>().unwrap();
    let g = gpu(16);
    let f = resources();
    // Deliberately non-dereferenceable addresses: selection/planning only reads numbers.
    let args = BinaryArgs::new(
        0x1000usize as *const f32,
        0x2000usize as *const f32,
        0x3000usize as *mut f32,
        4097,
    )
    .with_parameter(Add);
    let kernel = args.kernel_with_work(&work).unwrap();
    assert!(kernel.name().ends_with("_contiguous"));
    assert!(matches!(
        kernel.plan(&args, &MapWork::scalar(4096), &LaunchContext { gpu: &g, function: &f }),
        Err(LaunchError::InvalidWork(_))
    ));
    let LaunchDecision::Run(plan) = kernel
        .plan(&args, &work, &LaunchContext { gpu: &g, function: &f })
        .unwrap()
    else {
        panic!("nonempty work")
    };
    assert_eq!(plan.work_items, 4097);
}

#[test]
fn mapper_plans_use_runtime_facts_without_reading_device_axes() {
    use clumsy_compute::{
        launch::LaunchDecision,
        work::LazyWork,
    };
    let g = gpu(2);
    let f = resources();
    let context = LaunchContext { gpu: &g, function: &f };
    let flat = BinaryArgs::<f32>::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), 100_000)
        .with_parameter(Add);
    let inline = flat.with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
        &[100_000],
        [&[1], &[2]],
        clumsy_compute::element::packet::Dividers::Count,
    ));
    // The external metadata is deliberately not host-readable. Planning only
    // projects the packet's count and rank into the mapper-owned policy.
    let low_rank = flat.with_strides(0x1000usize as *const u64, 4);
    let high_rank = flat.with_strides(0x1000usize as *const u64, 5);
    let wide = flat.with_strides(0x1000usize as *const u64, 7);
    for (args, workgroup_size, grid) in [
        (flat, 256, 64),
        (inline, 128, 391),
        (low_rank, 256, 8),
        (high_rank, 128, 16),
        (wide, 128, 16),
    ] {
        let plan = args.kernel().plan(&args, &MapWork::scalar(args.len), &context).unwrap();
        let LaunchDecision::Run(plan) = plan else {
            panic!("nonempty work");
        };
        assert_eq!(plan.config.workgroup_size, [workgroup_size, 1, 1]);
        assert_eq!(plan.config.workgroup_count, [grid, 1, 1]);
    }
    let work = clumsy_kernels::binary::map_contiguous(&Add, &flat);
    let limited = clumsy_compute::launch::KernelResources {
        max_work_items_per_workgroup: 64,
        ..f
    };
    let LaunchDecision::Run(plan) = work
        .launch_plan(&LaunchContext {
            gpu: &g,
            function: &limited,
        })
        .unwrap()
    else {
        panic!("nonempty work");
    };
    assert_eq!(plan.config.workgroup_size, [64, 1, 1]);
    let inline = clumsy_kernels::binary::map_inline_strided(&Add, &inline);
    assert!(
        inline
            .launch_plan(&LaunchContext {
                gpu: &g,
                function: &limited
            })
            .is_err(),
        "native fixed tiles cannot shrink their workgroup"
    );
}

#[test]
fn hip_contiguous_plans_use_bounded_dtype_work_targets() {
    use clumsy_compute::{
        BF16,
        F16,
        launch::{
            Backend,
            Gpu,
            KernelResources,
            LaunchDecision,
        },
        memory::MemoryValue,
    };
    fn check<T: MemoryValue>(g: &Gpu, f: &KernelResources, cases: &[(usize, u32, u32)])
    where
        Add: BinaryKernel<T, Output = T>,
    {
        for &(n, workgroup_size, grid) in cases {
            let args = BinaryArgs::<T>::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), n)
                .with_parameter(Add);
            let decision = args
                .kernel()
                .plan(
                    &args,
                    &MapWork::scalar(n as u64),
                    &LaunchContext { gpu: g, function: f },
                )
                .unwrap();
            if n == 0 {
                assert_eq!(decision, LaunchDecision::Skip);
                continue;
            }
            let LaunchDecision::Run(p) = decision else {
                panic!("nonempty work")
            };
            assert_eq!(p.work_items, n as u64);
            assert_eq!(p.config.workgroup_size, [workgroup_size, 1, 1]);
            assert_eq!(p.config.workgroup_count, [grid, 1, 1]);
            g.validate(f, &p.config).unwrap();
        }
    }
    let mut g = gpu(32);
    g.backend = Backend::Hip;
    let f = resources();
    let narrow = &[
        (0, 0, 0),
        (1, 32, 1),
        (257, 256, 1),
        (32767, 256, 32),
        (32768, 256, 32),
        (32769, 256, 33),
        (65536, 256, 64),
        (98304, 256, 96),
    ];
    check::<F16>(&g, &f, narrow);
    check::<BF16>(&g, &f, narrow);
    check::<f32>(&g, &f, narrow);
    check::<f64>(
        &g,
        &f,
        &[
            (0, 0, 0),
            (1, 32, 1),
            (257, 256, 1),
            (32767, 256, 32),
            (32768, 256, 64),
            (32769, 256, 65),
            (65536, 256, 128),
            (98304, 256, 128),
        ],
    );
    check::<F16>(&g, &f, &[(1048576, 256, 128)]);
    check::<BF16>(&g, &f, &[(1048576, 256, 128)]);
    check::<f64>(&g, &f, &[(1048576, 256, 128)]);
    check::<f32>(&g, &f, &[(1048576, 256, 1024)]);
    #[cfg(target_pointer_width = "64")]
    check::<f32>(&g, &f, &[(u32::MAX as usize + 257, 256, 1024)]);
    let limited = KernelResources {
        max_work_items_per_workgroup: 64,
        ..f
    };
    check::<f64>(&g, &limited, &[(4097, 64, 17)]);
    g.max_grid_dim[0] = 7;
    check::<f64>(&g, &limited, &[(32768, 64, 7)]);
    // Equal numeric limits must not apply HIP's work target to CUDA.
    g = gpu(32);
    check::<f32>(
        &g,
        &f,
        &[
            (32767, 256, 128),
            (32768, 256, 128),
            (32769, 256, 129),
            (65536, 256, 256),
        ],
    );
    check::<f64>(
        &g,
        &f,
        &[
            (32767, 256, 128),
            (32768, 256, 128),
            (32769, 256, 128),
            (65536, 256, 128),
        ],
    );
}

#[test]
fn inline_plan_owns_two_element_tiles_and_wide_domains_select_strided() {
    use clumsy_compute::{
        launch::{
            LaunchDecision,
            LaunchError,
        },
        work::LazyWork,
    };
    let g = gpu(76);
    let f = resources();
    let kernel = <Add as BinaryKernel<f32>>::KERNELS[BinaryEntry::InlineStrided as usize];
    for len in [0, 1, 127, 128, 129, 255, 256, 257, 2_097_152] {
        let args = BinaryArgs::<f32>::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), len)
            .with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
                &[len as u32],
                [&[1], &[2]],
                clumsy_compute::element::packet::Dividers::Count,
            ))
            .with_parameter(Add);
        let work = MapWork::scalar(len as u64);
        let decision = kernel
            .plan(&args, &work, &LaunchContext { gpu: &g, function: &f })
            .unwrap();
        assert!(matches!(
            kernel.plan(
                &args,
                &MapWork::scalar(len as u64 + 1),
                &LaunchContext { gpu: &g, function: &f }
            ),
            Err(LaunchError::InvalidWork(_))
        ));
        if len == 0 {
            assert_eq!(decision, LaunchDecision::Skip);
            continue;
        }
        let context = clumsy_compute::launch::LaunchContext { gpu: &g, function: &f };
        assert_eq!(
            clumsy_kernels::binary::map_inline_strided(&Add, &args).launch_plan(&context),
            Ok(decision)
        );
        let limited = clumsy_compute::launch::KernelResources {
            max_work_items_per_workgroup: 64,
            ..f
        };
        assert!(matches!(
            kernel.plan(
                &args,
                &work,
                &LaunchContext {
                    gpu: &g,
                    function: &limited
                }
            ),
            Err(LaunchError::InvalidGeometry(_))
        ));
        let LaunchDecision::Run(plan) = decision else {
            panic!("nonempty work")
        };
        assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
        assert_eq!(plan.config.workgroup_count, [(len as u32).div_ceil(256), 1, 1]);
        assert_eq!(plan.work_items, len as u64);
    }
    // Metadata storage is not a specialization: bounded fields can have a wide product.
    for dims in [[i32::MAX as u32 + 1, 1], [1 << 30, 3]] {
        let len = dims[0] as usize * dims[1] as usize;
        let args = BinaryArgs::<f32>::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), len)
            .with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
                &dims,
                [&[0, 0], &[0, 0]],
                clumsy_compute::element::packet::Dividers::Count,
            ))
            .with_parameter(Add);
        assert!(!args.is_indirect());
        assert_eq!(args.entry(), BinaryEntry::Strided);
        assert!(matches!(
            kernel.plan(
                &args,
                &MapWork::scalar(len as u64),
                &LaunchContext { gpu: &g, function: &f }
            ),
            Err(LaunchError::InvalidWork(_))
        ));
        assert!(matches!(
            args.kernel().plan(
                &args,
                &MapWork::scalar(len as u64),
                &LaunchContext { gpu: &g, function: &f }
            ),
            Ok(LaunchDecision::Run(_))
        ));
    }
    // Source offsets are not restricted to signed 32 bits by prepared division.
    let args = BinaryArgs::<f32>::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), 4)
        .with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
            &[2, 2],
            [&[u32::MAX, 1], &[0, 1]],
            clumsy_compute::element::packet::Dividers::Count,
        ))
        .with_parameter(Add);
    assert_eq!(args.entry(), BinaryEntry::InlineStrided);
    #[cfg(target_pointer_width = "64")]
    {
        let len = u32::MAX as usize + 257;
        let axes = [len as u64, 0, 0];
        let args = BinaryArgs::<f32>::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), len)
            .with_strides(axes.as_ptr(), 1)
            .with_parameter(Add);
        assert_eq!(args.entry(), BinaryEntry::Strided);
        let LaunchDecision::Run(plan) = args
            .kernel()
            .plan(
                &args,
                &MapWork::scalar(len as u64),
                &LaunchContext { gpu: &g, function: &f },
            )
            .unwrap()
        else {
            panic!("wide work")
        };
        assert_eq!(plan.work_items, len as u64);
    }
}

#[test]
fn prepared_unary_caps_grids_and_where_covers_fixed_tiles() {
    use clumsy_compute::ops::Identity;
    use clumsy_compute::{
        launch::{
            Backend,
            LaunchDecision,
            LaunchError,
        },
        raw_tensor::MapWork,
    };
    use clumsy_kernels::ternary::{
        WhereArgs,
        WhereKernel,
    };
    use clumsy_kernels::unary::{
        UnaryArgs,
        UnaryKernel,
    };
    let mut g = gpu(16);
    let f = resources();
    let plan = |n, g: &clumsy_compute::launch::Gpu| {
        let args = UnaryArgs::<f32>::new(core::ptr::null(), core::ptr::null_mut(), n, ()).with_inline(
            clumsy_compute::element::packet::Axes::<4>::inline(
                &[n as u32],
                [&[2]],
                clumsy_compute::element::packet::Dividers::CountAndSpans,
            ),
        );
        <Identity as UnaryKernel<f32>>::STRIDED
            .plan(
                &args,
                &MapWork::scalar(n as u64),
                &LaunchContext { gpu: g, function: &f },
            )
            .unwrap()
    };
    assert_eq!(plan(0, &g), LaunchDecision::Skip);
    for backend in [Backend::Cuda, Backend::Hip] {
        g.backend = backend;
        for (n, cuda, hip) in [
            (1, 1, 1),
            (255, 2, 2),
            (256, 2, 2),
            (257, 3, 3),
            (256 * 1024 - 1, 64, 64),
            (256 * 1024, 192, 64),
            (1024 * 1024 - 1, 192, 64),
            (1024 * 1024, 384, 192),
            (1024 * 1024 + 1, 384, 192),
        ] {
            let decision = plan(n, &g);
            let LaunchDecision::Run(p) = decision else {
                panic!("nonempty work")
            };
            assert_eq!(
                p.config.workgroup_count,
                [if backend == Backend::Cuda { cuda } else { hip }, 1, 1]
            );
            assert_eq!(p.config.workgroup_size, [if n == 1 { 32 } else { 128 }, 1, 1]);
            assert_eq!(p.work_items, n as u64);
            g.validate(&f, &p.config).unwrap();
            // A non-singleton shape selects prepared Where, rather than its dense scalar case.
            if n > 1 {
                let inline =
                    clumsy_compute::element::packet::Axes::<6>::try_prepared::<3>(&[n as u64, 2, 1, 0], 1, n).unwrap();
                let args = WhereArgs::<u8, f32>::new(
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    n,
                )
                .with_inline(inline);
                let LaunchDecision::Run(p) = <u8 as WhereKernel<f32>>::KERNEL
                    .plan(&args, &(), &LaunchContext { gpu: &g, function: &f })
                    .unwrap()
                else {
                    panic!("nonempty work")
                };
                assert_eq!(p.config.workgroup_count, [(n as u32).div_ceil(256), 1, 1]);
                assert_eq!(p.config.workgroup_size, [128, 1, 1]);
                assert_eq!(p.work_items, n as u64);
            }
        }
    }
    let flat = UnaryArgs::<f32>::new(core::ptr::null(), core::ptr::null_mut(), 1024 * 1024, ());
    let transpose = flat.with_inline(clumsy_compute::element::packet::Axes::<4>::inline(
        &[1024, 1024],
        [&[1, 1024]],
        clumsy_compute::element::packet::Dividers::CountAndSpans,
    ));
    let wide = flat.with_strides(0x1000usize as *const u64, 7);
    for (args, workgroups) in [(flat, 64), (transpose, 64), (wide, 64)] {
        let LaunchDecision::Run(p) = <Identity as UnaryKernel<f32>>::STRIDED
            .plan(
                &args,
                &MapWork::scalar(args.len),
                &LaunchContext { gpu: &g, function: &f },
            )
            .unwrap()
        else {
            panic!("nonempty work")
        };
        assert_eq!(p.config.workgroup_count, [workgroups, 1, 1]);
    }
    let args = UnaryArgs::<f64>::new(core::ptr::null(), core::ptr::null_mut(), 1024 * 1024 + 1, ()).with_inline(
        clumsy_compute::element::packet::Axes::<4>::inline(
            &[1024 * 1024 + 1],
            [&[2]],
            clumsy_compute::element::packet::Dividers::CountAndSpans,
        ),
    );
    let kernel = <Identity as UnaryKernel<f64>>::STRIDED;
    let LaunchDecision::Run(p) = kernel
        .plan(
            &args,
            &MapWork::scalar(args.len),
            &LaunchContext { gpu: &g, function: &f },
        )
        .unwrap()
    else {
        panic!("nonempty work")
    };
    assert_eq!(p.config.workgroup_count, [64, 1, 1]);
    assert!(matches!(
        kernel.plan(
            &args,
            &MapWork::scalar(args.len - 1),
            &LaunchContext { gpu: &g, function: &f }
        ),
        Err(LaunchError::InvalidWork(_))
    ));
    for backend in [Backend::Cuda, Backend::Hip] {
        g.backend = backend;
        for (n, cuda) in [
            (128 * 1024, 64),
            (256 * 1024, 256),
            (1024 * 1024, 128),
            (4 * 1024 * 1024, 128),
        ] {
            let matrix_cap = if backend == Backend::Cuda { 384 } else { 64 };
            for (dims, strides, expected) in [
                (
                    [n / 256, 256],
                    [1, n / 256],
                    if backend == Backend::Cuda { cuda } else { 64 },
                ),
                ([n / 256, 256], [0, 1], matrix_cap),
                ([n / 256, 256], [273, 1], matrix_cap),
                // Inline storage alone doesn't prove the source span is narrow.
                ([n / 256, 256], [u32::MAX, 1], 64),
                ([n, 1], [1, n], 64),
            ] {
                let axes = clumsy_compute::element::packet::Axes::<4>::inline(
                    &dims,
                    [&strides],
                    clumsy_compute::element::packet::Dividers::CountAndSpans,
                );
                let args =
                    UnaryArgs::<f32>::new(core::ptr::null(), core::ptr::null_mut(), n as usize, ()).with_inline(axes);
                let LaunchDecision::Run(p) = <Identity as UnaryKernel<f32>>::STRIDED
                    .plan(
                        &args,
                        &MapWork::scalar(n as u64),
                        &LaunchContext { gpu: &g, function: &f },
                    )
                    .unwrap()
                else {
                    panic!("nonempty work")
                };
                assert_eq!(p.config.workgroup_count, [expected, 1, 1]);
                assert_eq!(p.config.workgroup_size, [128, 1, 1]);
                let args =
                    UnaryArgs::<f64>::new(core::ptr::null(), core::ptr::null_mut(), n as usize, ()).with_inline(axes);
                let LaunchDecision::Run(p) = <Identity as UnaryKernel<f64>>::STRIDED
                    .plan(
                        &args,
                        &MapWork::scalar(n as u64),
                        &LaunchContext { gpu: &g, function: &f },
                    )
                    .unwrap()
                else {
                    panic!("nonempty work")
                };
                assert_eq!(p.config.workgroup_count, [64, 1, 1]);
                let args =
                    UnaryArgs::<u32>::new(core::ptr::null(), core::ptr::null_mut(), n as usize, ()).with_inline(axes);
                let LaunchDecision::Run(p) = <Identity as UnaryKernel<u32>>::STRIDED
                    .plan(
                        &args,
                        &MapWork::scalar(n as u64),
                        &LaunchContext { gpu: &g, function: &f },
                    )
                    .unwrap()
                else {
                    panic!("nonempty work")
                };
                assert_eq!(p.config.workgroup_count, [64, 1, 1]);
            }
        }
    }
}

#[test]
fn dense_where_plans_backend_schedules_tails_and_scalar_fallbacks() {
    use clumsy_compute::{
        launch::{
            Backend,
            LaunchDecision,
        },
        memory::MemoryValue,
    };
    use clumsy_kernels::ternary::{
        WhereArgs,
        WhereKernel,
    };
    fn check<I, T: MemoryValue>(width: u64, cuda_scalar: bool)
    where
        I: WhereKernel<T>,
    {
        for backend in [Backend::Cuda, Backend::Hip] {
            let mut g = gpu(76);
            g.backend = backend;
            let f = resources();
            for n in [0usize, 4096, 4097, 65536, 65537] {
                for aligned in [false, true] {
                    // Planning reads address numbers, never masks, values or metadata.
                    let output = 0x4000 + if aligned { 0 } else { core::mem::align_of::<T>() };
                    let args = WhereArgs::<I, T>::new(
                        0x1001usize as *const I,
                        (0x2000 + core::mem::align_of::<T>()) as *const T,
                        0x3000usize as *const T,
                        output as *mut T,
                        n,
                    );
                    let decision = <I as WhereKernel<T>>::KERNEL
                        .plan(&args, &(), &LaunchContext { gpu: &g, function: &f })
                        .unwrap();
                    if n == 0 {
                        assert_eq!(decision, LaunchDecision::Skip);
                        continue;
                    }
                    let jobs = if aligned && n > 4096 && !(backend == Backend::Cuda && cuda_scalar) {
                        n as u64 / width + n as u64 % width
                    } else {
                        n as u64
                    };
                    let LaunchDecision::Run(p) = decision else {
                        panic!("nonempty work")
                    };
                    assert_eq!(p.work_items, jobs);
                    assert_eq!(p.config.workgroup_size, [256, 1, 1]);
                    assert_eq!(p.config.workgroup_count, [(jobs.div_ceil(256) as u32).min(304), 1, 1]);
                }
            }
        }
    }
    check::<u8, f32>(4, true);
    check::<u8, u32>(4, true);
    check::<u16, f32>(4, false);
    check::<u8, clumsy_compute::F16>(8, false);
    check::<u8, f64>(2, false);
    check::<u8, u8>(16, false);
    check::<u8, clumsy_compute::BigDecimal<3>>(1, false);
}

#[test]
fn dense_fma_plans_joint_packets_tails_and_scalar_fallbacks() {
    use clumsy_compute::{
        launch::{
            Backend,
            LaunchDecision,
        },
        ops::{
            Fma,
            Policy,
        },
    };
    use clumsy_kernels::ternary::fma::{
        FmaArgs,
        FmaKernel,
    };
    fn check<T: FmaKernel>(width: u64) {
        let f = resources();
        for backend in [Backend::Cuda, Backend::Hip] {
            let mut g = gpu(76);
            g.backend = backend;
            if backend == Backend::Hip {
                g.subgroup_size = 64;
            }
            for n in [0, 1, width - 1, width, width + 1, 4096, 4097, 1048576] {
                for unaligned in 0..=4 {
                    for rank in [0, 6] {
                        // Only effective addresses are inspected, including all three inputs.
                        // External axes deliberately cannot be read by the host planner.
                        let pointers: [usize; 4] = core::array::from_fn(|i| {
                            (i + 1) * 0x1000 + if unaligned == i + 1 { align_of::<T>() } else { 0 }
                        });
                        let args = FmaArgs::<T>::new(
                            pointers[0] as *const T,
                            pointers[1] as *const T,
                            pointers[2] as *const T,
                            pointers[3] as *mut T,
                            n as usize,
                            Fma(Policy::Full),
                        )
                        .with_strides(core::ptr::null(), rank);
                        let decision = T::KERNEL
                            .plan(&args, &(), &LaunchContext { gpu: &g, function: &f })
                            .unwrap();
                        if n == 0 {
                            assert_eq!(decision, LaunchDecision::Skip);
                            continue;
                        }
                        let jobs = if rank == 0 && unaligned == 0 {
                            n / width + n % width
                        } else {
                            n
                        };
                        assert_eq!(
                            decision,
                            clumsy_compute::launch::LaunchPlan::linear(
                                jobs,
                                256,
                                4,
                                &LaunchContext { gpu: &g, function: &f }
                            )
                            .unwrap()
                        );
                    }
                }
            }
        }
    }
    check::<f32>(4);
    check::<f64>(2);
    check::<clumsy_compute::F8E4M3FN>(16);
    check::<clumsy_compute::F8E5M2>(16);
}

#[test]
fn prepared_fma_plans_use_shared_uncapped_two_element_tiles() {
    use clumsy_compute::{
        launch::{
            Backend,
            LaunchDecision,
        },
        ops::{
            Fma,
            Policy,
        },
    };
    use clumsy_kernels::ternary::fma::{
        FmaArgs,
        FmaKernel,
    };
    for backend in [Backend::Cuda, Backend::Hip] {
        let mut g = gpu(76);
        g.backend = backend;
        if backend == Backend::Hip {
            g.subgroup_size = 64;
        }
        let f = resources();
        for n in [1, 255, 256, 257, 65536, 1048576] {
            let inline =
                clumsy_compute::element::packet::Axes::<6>::try_prepared::<3>(&[n as u64, 2, 3, 0], 1, n).unwrap();
            let args = FmaArgs::<f32>::new(
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null_mut(),
                n,
                Fma(Policy::Full),
            )
            .with_inline(inline);
            let LaunchDecision::Run(plan) = <f32 as FmaKernel>::KERNEL
                .plan(&args, &(), &LaunchContext { gpu: &g, function: &f })
                .unwrap()
            else {
                panic!("nonempty work")
            };
            // A singleton shape becomes rank-zero dense work.
            if n > 1 {
                assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
                assert_eq!(plan.config.workgroup_count, [(n as u32).div_ceil(256), 1, 1]);
            }
            g.validate(&f, &plan.config).unwrap();
        }
    }
}

#[test]
fn metadata_plans_do_not_require_execution_value_traits() {
    struct MetadataOnly;
    let gpu = gpu(16);
    let function = resources();
    let context = LaunchContext {
        gpu: &gpu,
        function: &function,
    };
    let unary = clumsy_kernels::unary::UnaryArgs::<MetadataOnly>::new(core::ptr::null(), core::ptr::null_mut(), 0, ());
    assert_eq!(
        clumsy_kernels::unary::plan_strided(&unary, &clumsy_compute::raw_tensor::MapWork::scalar(0), &context).unwrap(),
        clumsy_compute::launch::LaunchDecision::Skip,
    );
    let selection = clumsy_kernels::ternary::WhereArgs::<MetadataOnly, MetadataOnly>::new(
        core::ptr::null(),
        core::ptr::null(),
        core::ptr::null(),
        core::ptr::null_mut(),
        0,
    );
    assert_eq!(
        clumsy_kernels::ternary::plan(&selection, &(), &context).unwrap(),
        clumsy_compute::launch::LaunchDecision::Skip,
    );
}
