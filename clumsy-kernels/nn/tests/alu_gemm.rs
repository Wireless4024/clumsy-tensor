#![cfg(feature = "alloc")]
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    DynLayout,
    F8E4M3FN,
    F8E5M2,
    F16,
    FusedMulAdd,
    nn::Gemm,
};
use clumsy_kernels_nn::{
    PreparedMatmul,
    matmul::alu::AluMatmulKernel,
};

fn check<S>(half: bool)
where
    S: AluMatmulKernel + CastImpl<f64>,
    f64: CastImpl<S>,
{
    let operation = Gemm {
        reduced_precision: false,
        reduced_accumulator_precision: half,
    };
    let kernel = S::alu_kernel(operation).unwrap();
    let (m, n, k) = (3, 5, 7);
    // Two LHS batches and a broadcast, transposed RHS expose indexing and lane order.
    let a: Vec<S> = (0..2 * m * k).map(|i| ((i * 7 % 19) as f64 / 8. - 1.).conv()).collect();
    let b: Vec<S> = (0..n * k).map(|i| ((i * 11 % 23) as f64 / 8. - 1.).conv()).collect();
    let left = DynLayout::contiguous(&[2, m, k]).unwrap();
    let right = DynLayout::strided(&[1, k, n], &[n * k, 1, k]).unwrap();
    let prepared = PreparedMatmul::new(&left, &right).unwrap();
    let guard: S = 31f64.conv();
    let mut c = vec![guard; 2 * m * n + 2];
    unsafe {
        kernel.dispatch(prepared.bind(a.as_ptr(), b.as_ptr(), c.as_mut_ptr().add(1)));
    }
    assert_eq!(c[0].conv::<f64>(), guard.conv::<f64>());
    assert_eq!(c[2 * m * n + 1].conv::<f64>(), guard.conv::<f64>());
    for batch in 0..2 {
        for row in 0..m {
            for col in 0..n {
                let mut sum = 0f64;
                for p in 0..k {
                    let av = a[(batch * m + row) * k + p].conv::<f64>();
                    let bv = b[col * k + p].conv::<f64>();
                    sum = if half {
                        F16::from_f64(av)
                            .mul_add(F16::from_f64(bv), F16::from_f64(sum))
                            .to_f64()
                    } else if S::DTYPE == clumsy_compute::DType::F64 {
                        av.mul_add(bv, sum)
                    } else {
                        f64::from((av as f32).mul_add(bv as f32, sum as f32))
                    };
                }
                let expected: S = sum.conv();
                assert_eq!(
                    c[1 + (batch * m + row) * n + col].conv::<f64>(),
                    expected.conv::<f64>(),
                    "{} {batch}/{row}/{col}",
                    kernel.name()
                );
            }
        }
    }
    // K=0 has no input reads even with intentionally unusable input strides.
    let left = DynLayout::strided(&[2, 0], &[usize::MAX, usize::MAX]).unwrap();
    let right = DynLayout::strided(&[0, 3], &[usize::MAX, usize::MAX]).unwrap();
    let prepared = PreparedMatmul::new(&left, &right).unwrap();
    let mut c = vec![guard; 6];
    unsafe {
        kernel.dispatch(prepared.bind(core::ptr::null(), core::ptr::null(), c.as_mut_ptr()));
    }
    assert!(c.iter().all(|x| (*x).conv::<f64>().to_bits() == 0));
}

#[test]
fn every_export_preserves_strides_broadcast_and_empty_k() {
    check::<f64>(false);
    check::<f32>(false);
    check::<BF16>(false);
    check::<F16>(false);
    check::<F16>(true);
    check::<F8E4M3FN>(false);
    check::<F8E4M3FN>(true);
    check::<F8E5M2>(false);
    check::<F8E5M2>(true);
}

fn dot<S>(a: &[S], b: &[S], half: bool) -> S
where
    S: AluMatmulKernel + CastImpl<f64>,
    f64: CastImpl<S>,
{
    let k = a.len();
    assert_eq!(k, b.len());
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[1, k]).unwrap(),
        &DynLayout::contiguous(&[k, 1]).unwrap(),
    )
    .unwrap();
    let mut c = [0f64.conv::<S>()];
    let kernel = S::alu_kernel(Gemm {
        reduced_precision: false,
        reduced_accumulator_precision: half,
    })
    .unwrap();
    unsafe {
        kernel.dispatch(prepared.bind(a.as_ptr(), b.as_ptr(), c.as_mut_ptr()));
    }
    c[0]
}

#[test]
fn working_accumulator_is_retained_until_output_conversion() {
    let a = vec![BF16::from_f32(1.); 512];
    assert_eq!(dot(&a, &a, false).to_f32(), 512.);
    let a = vec![F16::from_f32(1.); 4096];
    assert_eq!(dot(&a, &a, false).to_f32(), 4096.);
    assert_eq!(dot(&a, &a, true).to_f32(), 2048.);
    macro_rules! fp8 {
        ($ty:ty) => {{
            let a = vec![<$ty>::from_f32(1.); 8192];
            let b: Vec<_> = (0..8192)
                .map(|i| <$ty>::from_f32(if i < 4096 { 1. } else { -1. }))
                .collect();
            assert_eq!(dot(&a, &b, false).to_f32(), 0.);
            assert_eq!(dot(&a, &b, true).to_f32(), (-2048f64).conv::<$ty>().to_f32());
        }};
    }
    fp8!(F8E4M3FN);
    fp8!(F8E5M2);
}

#[test]
fn fused_cancellation_and_half_overflow_are_mode_specific() {
    let a = [F16::from_f32(-1.), F16::from_bits(0x3c01)];
    let b = [F16::from_f32(1.), F16::from_bits(0x3bfe)];
    assert_eq!(dot(&a, &b, false).to_bits(), 0x8010);
    assert_eq!(dot(&a, &b, true).to_bits(), 0x8010);
    let a = [F8E4M3FN::from_f32(448.); 2];
    let b = [a[0], F8E4M3FN::from_f32(-448.)];
    assert_eq!(dot(&a, &b, false).to_f32(), 0.);
    assert_eq!(dot(&a, &b, true).to_f32(), 448.);
    let e = f64::EPSILON;
    let a = [-1., 1. + e];
    let b = [1., 1. - e];
    assert_eq!(dot(&a, &b, false).to_bits(), (-e * e).to_bits());
}

#[test]
fn f64_tiled_layouts_keep_fused_order_and_mask_edges() {
    for (m, n, k, offset) in [(64, 128, 16, 0), (65, 131, 17, 1), (65, 132, 20, 0), (65, 132, 20, 1)] {
        for bt in [false, true] {
            let mut a = vec![0f64; m * k + 4];
            let mut b = vec![0f64; n * k + 4];
            let mut c = vec![79f64; m * n + 8];
            let a_start = a.as_ptr().align_offset(16) + offset;
            let b_start = b.as_ptr().align_offset(16) + offset;
            let c_start = c.as_ptr().align_offset(16) + offset + 2;
            for row in 0..m {
                for p in 0..k {
                    a[a_start + row * k + p] = if row == 0 {
                        match p {
                            0 => -1.,
                            1 => 1. + f64::EPSILON,
                            _ => 0.,
                        }
                    } else {
                        ((row * 7 + p * 3) % 17) as f64 / 8. - 1.
                    };
                }
            }
            for p in 0..k {
                for col in 0..n {
                    b[b_start + if bt { col * k + p } else { p * n + col }] = match p {
                        0 => 1.,
                        1 => 1. - f64::EPSILON,
                        _ => ((p * 5 + col * 11) % 13) as f64 / 8. - 0.75,
                    };
                }
            }
            let left = DynLayout::contiguous(&[m, k]).unwrap();
            let right = DynLayout::strided(&[k, n], &if bt { [1, k] } else { [n, 1] }).unwrap();
            let prepared = PreparedMatmul::new(&left, &right).unwrap();
            let args = prepared.bind(
                a.as_ptr().wrapping_add(a_start),
                b.as_ptr().wrapping_add(b_start),
                c.as_mut_ptr().wrapping_add(c_start),
            );
            // SAFETY: the prepared layouts fit the live input allocations and
            // disjoint output above. Host dispatch supplies the cooperative scratch.
            // Offset=1 exercises scalar copies even when the row pitch permits vectors.
            unsafe { f64::FULL.dispatch(args) };
            assert!(
                c[..c_start]
                    .iter()
                    .chain(c[c_start + m * n..].iter())
                    .all(|&x| x == 79.)
            );
            for row in 0..m {
                for col in 0..n {
                    let mut expected = 0f64;
                    for p in 0..k {
                        expected = a[a_start + row * k + p]
                            .mul_add(b[b_start + if bt { col * k + p } else { p * n + col }], expected);
                    }
                    assert_eq!(c[c_start + row * n + col].to_bits(), expected.to_bits());
                }
            }
            assert_eq!(c[c_start].to_bits(), (-f64::EPSILON * f64::EPSILON).to_bits());
        }
    }
}

#[test]
fn selector_allows_full_f32_fallback_and_ignores_irrelevant_accumulator_flags() {
    assert_eq!(
        f32::alu_kernel(Gemm {
            reduced_precision: true,
            reduced_accumulator_precision: false
        })
        .unwrap()
        .name(),
        "clumsy_matmul_f32_f32"
    );
    for reduced_precision in [false, true] {
        for reduced_accumulator_precision in [false, true] {
            let op = Gemm {
                reduced_precision,
                reduced_accumulator_precision,
            };
            assert_eq!(BF16::alu_kernel(op).unwrap().name(), "clumsy_matmul_bf16_f32");
            assert_eq!(f64::alu_kernel(op).unwrap().name(), "clumsy_matmul_f64_f64");
        }
    }
}

#[test]
fn bf16_gemv_projects_each_input_row_and_rejects_unaligned_views() {
    use clumsy_compute::ops::NumericalPolicy;
    let kernel = BF16::GEMV_BT.unwrap();
    let selected = |args: &_| BF16::alu_transposed_kernel(args, Gemm::default()).map(|entry| entry.name());
    for (n, k) in [(48, 5120), (3, 1028)] {
        // Dyadic terms keep every partial exact regardless of the reduction tree.
        let x: Box<[_]> = (0..7 * k + 4)
            .map(|i| BF16::from_f32((i % 13) as f32 / 8. - 0.75))
            .collect();
        let w: Box<[_]> = (0..k * n + 4)
            .map(|i| BF16::from_f32((i % 17) as f32 / 8. - 1.))
            .collect();
        let x = &x[x.as_ptr().align_offset(8)..];
        let w = &w[w.as_ptr().align_offset(8)..];
        for m in 1..=7 {
            let prepared = PreparedMatmul::new(
                &DynLayout::contiguous(&[m, k]).unwrap(),
                &DynLayout::strided(&[k, n], &[1, k]).unwrap(),
            )
            .unwrap();
            let guard = BF16::from_f32(-999.);
            let mut y = vec![guard; m * n + 2].into_boxed_slice();
            let out = y.as_mut_ptr().wrapping_add(1);
            let args = prepared.bind(x.as_ptr(), w.as_ptr(), out);
            let unaligned = prepared.bind(x.as_ptr(), w.as_ptr().wrapping_add(1), out);
            assert_ne!(selected(&unaligned), Some(kernel.name()));
            assert_eq!(
                selected(&args) == Some(kernel.name()),
                matches!(NumericalPolicy::default(), NumericalPolicy::Fast)
            );
            // SAFETY: aligned unbatched inputs cover each four-value load. The
            // guarded, contiguous output is disjoint from both inputs.
            unsafe { kernel.dispatch(args) };
            assert_eq!((y[0], y[m * n + 1]), (guard, guard));
            for (row, input) in x[..m * k].chunks_exact(k).enumerate() {
                for (col, weights) in w[..n * k].chunks_exact(k).enumerate() {
                    let sum: f32 = input.iter().zip(weights).map(|(a, b)| a.to_f32() * b.to_f32()).sum();
                    assert_eq!(y[1 + row * n + col], BF16::from_f32(sum));
                }
            }
        }
    }
}

#[test]
fn transposed_alu_candidates_require_admission_and_availability() {
    use clumsy_compute::nn::GemmKernelMode;
    use clumsy_kernels_nn::matmul::{
        MatmulChoice,
        NativeMma,
        select_available,
    };
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[64, 17]).unwrap(),
        &DynLayout::strided(&[17, 131], &[1, 17]).unwrap(),
    )
    .unwrap();
    macro_rules! check {
        ($storage:ty, $half:expr) => {
            let args = prepared.bind::<$storage>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
            let operation = Gemm {
                reduced_precision: false,
                reduced_accumulator_precision: $half,
            };
            let ordinary = <$storage>::alu_kernel(operation).unwrap();
            let expected = format!("{}_bt", ordinary.name());
            for mode in [GemmKernelMode::Mma, GemmKernelMode::Alu] {
                let mut probes = 0;
                let selected = select_available(&args, operation, NativeMma::None, None, mode, |choice| {
                    probes += 1;
                    assert!(matches!(choice, MatmulChoice::Alu(_)));
                    assert_eq!(choice.name(), expected);
                    Ok::<_, u8>(true)
                })
                .unwrap()
                .unwrap();
                assert_eq!(probes, 1);
                assert_eq!(selected.name(), expected);
                let fallback = select_available(&args, operation, NativeMma::None, None, mode, |_| {
                    Ok::<_, u8>(false)
                })
                .unwrap()
                .unwrap();
                assert_eq!(fallback.name(), ordinary.name());
                assert!(matches!(
                    select_available(&args, operation, NativeMma::None, None, mode, |_| Err::<bool, _>(
                        7_u8
                    )),
                    Err(7)
                ));
                let mut short = prepared.bind::<$storage>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
                short.m = 63;
                short.len = short.m * short.n;
                let selected = select_available(&short, operation, NativeMma::None, None, mode, |choice| {
                    assert_eq!(choice.name(), format!("{}_bt_small", ordinary.name()));
                    Ok::<_, u8>(true)
                })
                .unwrap()
                .unwrap();
                assert_eq!(selected.name(), format!("{}_bt_small", ordinary.name()));
                let selected = select_available(&short, operation, NativeMma::None, None, mode, |_| {
                    Ok::<_, u8>(false)
                })
                .unwrap()
                .unwrap();
                assert_eq!(selected.name(), ordinary.name());
                assert!(matches!(
                    select_available(
                        &short,
                        operation,
                        NativeMma::None,
                        None,
                        mode,
                        |_| Err::<bool, _>(9_u8)
                    ),
                    Err(9)
                ));
            }
        };
    }
    check!(BF16, false);
    check!(F16, true);
    check!(F8E4M3FN, false);
    check!(F8E4M3FN, true);
    check!(F8E5M2, false);
    check!(F8E5M2, true);
}

#[test]
fn f16_full_small_candidate_preserves_mma_priority_and_optional_fallback() {
    use clumsy_compute::nn::GemmKernelMode;
    use clumsy_kernels_nn::matmul::{
        MatmulChoice,
        NativeMma,
        select_available,
    };
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[42, 64]).unwrap(),
        &DynLayout::strided(&[64, 128], &[1, 64]).unwrap(),
    )
    .unwrap();
    let args = prepared.bind::<F16>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    let operation = Gemm::default();
    let expected = F16::FULL_BT_SMALL.unwrap().name();
    for target in [
        NativeMma::Cuda {
            sm: 89,
            compute_unit_count: 76,
            shared_limit: 101376,
        },
        NativeMma::Hip {
            f16: true,
            bf16: false,
            e4m3: false,
            e5m2: false,
        },
    ] {
        let selected = select_available(&args, operation, target, None, GemmKernelMode::Mma, |choice| {
            assert!(matches!(
                choice,
                MatmulChoice::Mma { .. } | MatmulChoice::NarrowMma { .. }
            ));
            Ok::<_, u8>(true)
        })
        .unwrap()
        .unwrap();
        assert!(matches!(
            selected,
            MatmulChoice::Mma { .. } | MatmulChoice::NarrowMma { .. }
        ));
    }
    for mode in [GemmKernelMode::Mma, GemmKernelMode::Alu] {
        let mut probes = 0;
        let selected = select_available(&args, operation, NativeMma::None, None, mode, |choice| {
            probes += 1;
            assert_eq!(choice.name(), expected);
            Ok::<_, u8>(true)
        })
        .unwrap()
        .unwrap();
        assert_eq!(probes, 1);
        assert_eq!(selected.name(), expected);
        let fallback = select_available(&args, operation, NativeMma::None, None, mode, |_| Ok::<_, u8>(false))
            .unwrap()
            .unwrap();
        assert_eq!(fallback.name(), F16::FULL.name());
        assert!(matches!(
            select_available(&args, operation, NativeMma::None, None, mode, |_| Err::<bool, _>(7_u8)),
            Err(7)
        ));
    }
}

#[test]
fn cooperative_plan_never_shrinks_the_required_workgroup() {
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
    };
    let mut resources = KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 0,
        static_shared_bytes: 0,
        local_bytes: 0,
        max_dynamic_shared_bytes: 49152,
    };
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[1, 7]).unwrap(),
        &DynLayout::contiguous(&[7, 3]).unwrap(),
    )
    .unwrap();
    let args = prepared.bind::<f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    let kernel = f32::FULL;
    let work = clumsy_kernels_nn::matmul::GemmLaunch::default();
    let plan = kernel
        .plan(
            &args,
            &work,
            &LaunchContext {
                gpu: &gpu,
                function: &resources,
            },
        )
        .unwrap();
    let LaunchDecision::Run(plan) = plan else {
        panic!("nonempty tile skipped")
    };
    assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
    assert_eq!(plan.config.workgroup_count, [1, 1, 1]);
    assert_eq!(plan.config.dynamic_shared_bytes, 12544);
    let short = PreparedMatmul::new(
        &DynLayout::contiguous(&[3, 5120]).unwrap(),
        &DynLayout::strided(&[5120, 48], &[1, 5120]).unwrap(),
    )
    .unwrap();
    let mut rows = short.bind::<BF16>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    let context = LaunchContext {
        gpu: &gpu,
        function: &resources,
    };
    let gemv = BF16::GEMV_BT.unwrap();
    let LaunchDecision::Run(plan) = gemv.plan(&rows, &work, &context).unwrap() else {
        panic!("nonempty projection skipped")
    };
    assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
    assert_eq!(plan.config.workgroup_count, [3 * 48, 1, 1]);
    rows.lhs_strides[0] += 4;
    assert!(gemv.plan(&rows, &work, &context).is_err());
    rows.lhs_strides[0] = rows.k;
    rows.m = 8;
    rows.len = rows.m * rows.n;
    assert!(gemv.plan(&rows, &work, &context).is_err());
    use clumsy_kernels_nn::matmul::alu::scratch;
    assert_eq!(scratch::<f64>().end(), 25088);
    assert_eq!(scratch::<F16>().end(), 6400);
    assert_eq!(scratch::<BF16>().end(), 6400);
    assert_eq!(scratch::<F8E4M3FN>().end(), 3328);
    assert_eq!(scratch::<F8E5M2>().end(), 3328);
    // Of the ordinary F16 entries, only the F32 accumulator stages transposed B.
    let transposed = PreparedMatmul::new(
        &DynLayout::contiguous(&[64, 16]).unwrap(),
        &DynLayout::strided(&[16, 128], &[1, 16]).unwrap(),
    )
    .unwrap();
    let bt = transposed.bind::<F16>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    for (entry, bytes) in [(F16::FULL, 6400), (F16::HALF.unwrap(), 0)] {
        let LaunchDecision::Run(plan) = entry
            .plan(
                &bt,
                &work,
                &LaunchContext {
                    gpu: &gpu,
                    function: &resources,
                },
            )
            .unwrap()
        else {
            panic!("nonempty transposed tile skipped")
        };
        assert_eq!(plan.config.dynamic_shared_bytes, bytes);
    }
    let f64_bt = transposed.bind::<f64>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    let LaunchDecision::Run(f64_plan) = f64::FULL
        .plan(
            &f64_bt,
            &work,
            &LaunchContext {
                gpu: &gpu,
                function: &resources,
            },
        )
        .unwrap()
    else {
        panic!("nonempty F64 transposed tile skipped")
    };
    assert_eq!(f64_plan.config.workgroup_size, [256, 1, 1]);
    assert_eq!(f64_plan.config.workgroup_count, [1, 1, 1]);
    assert_eq!(f64_plan.config.dynamic_shared_bytes, 25088);
    macro_rules! narrow_transposed_plan {
        ($storage:ty, $bytes:expr) => {
            let bt = transposed.bind::<$storage>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
            for entry in [<$storage>::FULL_BT, <$storage>::HALF_BT].into_iter().flatten() {
                let LaunchDecision::Run(plan) = entry
                    .plan(
                        &bt,
                        &work,
                        &LaunchContext {
                            gpu: &gpu,
                            function: &resources,
                        },
                    )
                    .unwrap()
                else {
                    panic!("nonempty narrow transposed tile skipped")
                };
                assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
                assert_eq!(plan.config.workgroup_count, [1, 1, 1]);
                assert_eq!(plan.config.dynamic_shared_bytes, $bytes);
            }
        };
    }
    narrow_transposed_plan!(BF16, 6400);
    narrow_transposed_plan!(F16, 6400);
    narrow_transposed_plan!(F8E4M3FN, 3328);
    narrow_transposed_plan!(F8E5M2, 3328);
    let compact = PreparedMatmul::new(
        &DynLayout::contiguous(&[9, 20]).unwrap(),
        &DynLayout::strided(&[20, 65], &[1, 20]).unwrap(),
    )
    .unwrap();
    macro_rules! compact_plan {
        ($storage:ty, $bytes:literal) => {
            let args = compact.bind::<$storage>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
            for entry in [<$storage>::FULL_BT_SMALL, <$storage>::HALF_BT_SMALL]
                .into_iter()
                .flatten()
            {
                for lanes in [32, 64] {
                    let mut gpu = gpu;
                    gpu.backend = Backend::Hip;
                    gpu.subgroup_size = lanes;
                    gpu.compute_unit_count = 1; // The compact plan still launches one workgroup per tile.
                    gpu.multiprocessor_count = 1;
                    let context = LaunchContext {
                        gpu: &gpu,
                        function: &resources,
                    };
                    let LaunchDecision::Run(plan) = entry.plan(&args, &work, &context).unwrap() else {
                        panic!("compact tile skipped")
                    };
                    assert_eq!(plan.config.workgroup_size, [32, 1, 1]);
                    assert_eq!(plan.config.workgroup_count, [10, 1, 1]);
                    assert_eq!(plan.config.dynamic_shared_bytes, $bytes);
                    let LaunchDecision::Run(plan) = entry
                        .plan(
                            &args,
                            &clumsy_kernels_nn::matmul::GemmLaunch { workgroup_count: 1 },
                            &context,
                        )
                        .unwrap()
                    else {
                        panic!("explicit compact grid skipped")
                    };
                    assert_eq!(plan.config.workgroup_count, [1, 1, 1]);
                }
                let mut limited = resources;
                limited.max_work_items_per_workgroup = 16;
                assert!(
                    entry
                        .plan(
                            &args,
                            &work,
                            &LaunchContext {
                                gpu: &gpu,
                                function: &limited
                            }
                        )
                        .is_err()
                );
                limited = resources;
                limited.max_dynamic_shared_bytes = $bytes - 1;
                assert!(
                    entry
                        .plan(
                            &args,
                            &work,
                            &LaunchContext {
                                gpu: &gpu,
                                function: &limited
                            }
                        )
                        .is_err()
                );
            }
        };
    }
    compact_plan!(BF16, 1024);
    compact_plan!(F16, 1024);
    compact_plan!(F8E4M3FN, 640);
    compact_plan!(F8E5M2, 640);
    resources.max_dynamic_shared_bytes = 12543;
    assert!(
        kernel
            .plan(
                &args,
                &work,
                &LaunchContext {
                    gpu: &gpu,
                    function: &resources
                }
            )
            .is_err()
    );
    resources.max_dynamic_shared_bytes = 49152;
    resources.max_work_items_per_workgroup = 128;
    assert!(
        kernel
            .plan(
                &args,
                &work,
                &LaunchContext {
                    gpu: &gpu,
                    function: &resources
                }
            )
            .is_err()
    );
    resources.max_work_items_per_workgroup = 1024;
    resources.max_dynamic_shared_bytes = 0;
    let mut empty_k = args;
    empty_k.k = 0;
    let LaunchDecision::Run(plan) = kernel
        .plan(
            &empty_k,
            &work,
            &LaunchContext {
                gpu: &gpu,
                function: &resources,
            },
        )
        .unwrap()
    else {
        panic!("empty K must write zeros")
    };
    assert_eq!(plan.config.dynamic_shared_bytes, 0);
}

#[test]
fn automatic_half_wide_tiles_require_packed_panels_and_useful_parallel_work() {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_nn::{
        arguments::WideMatmulArgs,
        matmul::alu::wide_parallel_work,
    };
    let make = |m, n, k| WideMatmulArgs::<F16> {
        lhs: Global::new(0x1000 as *const F16),
        rhs: Global::new(0x2000 as *const F16),
        output: Global::new_mut(core::ptr::null_mut()),
        len: m * n,
        m,
        n,
        k,
        lhs_strides: [k, 1],
        rhs_strides: [1, k],
        axes: Global::new(core::ptr::null()),
        batch_rank: 0,
    };
    assert!(wide_parallel_work(&make(64, 512, 64), 4));
    assert!(wide_parallel_work(&make(64, 512, 68), 4));
    assert!(!wide_parallel_work(&make(64, 511, 64), 4));
    assert!(!wide_parallel_work(&make(64, 512, 60), 4));
    assert!(!wide_parallel_work(&make(64, 512, 65), 4));
    assert!(!wide_parallel_work(&make(63, 1024, 64), 4));
    assert!(!wide_parallel_work(&make(1024, 127, 64), 4));
    assert!(!wide_parallel_work(&make(64, 512, 64), 0));
    let mut args = make(64, 512, 64);
    args.lhs = Global::new(0x1008 as *const F16);
    args.rhs = Global::new(0x2008 as *const F16);
    assert!(wide_parallel_work(&args, 4));
    args.lhs = Global::new(0x1002 as *const F16);
    assert!(!wide_parallel_work(&args, 4));
    args.lhs = Global::new(0x1000 as *const F16);
    args.rhs = Global::new(0x2002 as *const F16);
    assert!(!wide_parallel_work(&args, 4));
    let mut args = make(64, 512, 64);
    args.batch_rank = 1;
    assert!(!wide_parallel_work(&args, 4));
    args.batch_rank = 0;
    args.rhs_strides = [512, 1];
    assert!(!wide_parallel_work(&args, 4));
    args.rhs_strides = [1, 64];
    args.lhs_strides = [65, 1];
    assert!(!wide_parallel_work(&args, 4));
}

#[test]
fn half_bt_exports_keep_native_mma_precedence_and_full_accumulation_route() {
    use clumsy_compute::nn::GemmKernelMode;
    use clumsy_kernels_nn::matmul::{
        MatmulChoice,
        NativeMma,
        select_available,
    };
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[64, 64]).unwrap(),
        &DynLayout::strided(&[64, 128], &[1, 64]).unwrap(),
    )
    .unwrap();
    let args = prepared.bind::<F16>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
    for half in [false, true] {
        let op = Gemm {
            reduced_precision: false,
            reduced_accumulator_precision: half,
        };
        let choice = select_available(
            &args,
            op,
            NativeMma::Cuda {
                sm: 89,
                compute_unit_count: 76,
                shared_limit: 101376,
            },
            None,
            GemmKernelMode::Mma,
            |choice| {
                assert!(matches!(
                    choice,
                    MatmulChoice::Mma { .. } | MatmulChoice::NarrowMma { .. }
                ));
                Ok::<_, ()>(true)
            },
        )
        .unwrap()
        .unwrap();
        assert!(matches!(
            choice,
            MatmulChoice::Mma { .. } | MatmulChoice::NarrowMma { .. }
        ));
    }
    let choice = select_available(
        &args,
        Gemm::default(),
        NativeMma::None,
        None,
        GemmKernelMode::Mma,
        |_| -> Result<bool, ()> { panic!("F16/F32 must retain its ordinary entry, without an optional BT export") },
    )
    .unwrap()
    .unwrap();
    assert_eq!(choice.name(), F16::FULL.name());
}
