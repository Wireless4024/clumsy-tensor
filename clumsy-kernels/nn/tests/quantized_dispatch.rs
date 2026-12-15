#![cfg(feature = "alloc")]
use clumsy_compute::{
    BF16,
    DType,
    DynLayout,
    encoding::QuantizedFormat,
    launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
    },
};
use clumsy_kernels_nn::{
    PreparedMatmul,
    quantized::{
        self,
        Implementation,
        QuantizedMatmulArgs,
        QuantizedMatmulEntries,
        QuantizedMatmulKernel,
    },
};

#[test]
fn scaled_fp8_workers_cover_tails_and_project_broadcast_batches() {
    use clumsy_compute::memory::Global;
    const K: usize = 65;
    const N: usize = 33;
    #[repr(align(16))]
    struct Weight([u8; 16 + N * K]);
    let mut weight = Weight([0; 16 + N * K]);
    weight.0[..4].copy_from_slice(&0.5f32.to_le_bytes());
    for col in 0..N {
        let start = 16 + col * K;
        weight.0[start..start + K].fill(if col % 2 == 0 { 0x38 } else { 0x40 });
    }
    for (m, kernel) in [
        (
            1usize,
            quantized::clumsy_matmul_f32_scaled_f8e4m3fn_f32_mmvq as unsafe extern "C" fn(_),
        ),
        (17, quantized::clumsy_matmul_f32_scaled_f8e4m3fn_f32_mmq),
    ] {
        let axes = [2, (m * K) as u64, 0];
        let input: Vec<_> = (0..2 * m * K).map(|i| (i / K + 1) as f32).collect();
        let mut output = vec![f32::NAN; 2 * m * N];
        // SAFETY: two complete batches share an aligned scale header and N
        // contiguous K-wide weight rows. The dense result is disjoint.
        unsafe {
            kernel(QuantizedMatmulArgs {
                lhs: Global::new(input.as_ptr()),
                rhs: Global::new(weight.0.as_ptr()),
                output: Global::new_mut(output.as_mut_ptr()),
                len: output.len() as u64,
                m: m as u64,
                n: N as u64,
                k: K as u64,
                lhs_strides: [K as u64, 1],
                rhs_strides: [1, K as u64],
                axes: Global::new(axes.as_ptr()),
                batch_rank: 1,
                rhs_offset: 0,
            });
        }
        for (i, &value) in output.iter().enumerate() {
            assert_eq!(
                value,
                (i / N + 1) as f32 * K as f32 * if (i % N).is_multiple_of(2) { 0.5 } else { 1. }
            );
        }
    }
}

fn selected_plan<T>(
    entries: &QuantizedMatmulEntries<T>,
    args: &QuantizedMatmulArgs<T>,
    context: &LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    entries
        .optimized(args)
        .expect("an entry takes this layout")
        .plan(args, &(), context)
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

fn typed_packet<T>(m: usize, n: usize, k: usize, batch: usize) -> QuantizedMatmulArgs<T> {
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[batch, m, k]).unwrap(),
        &DynLayout::strided(&[k, n], &[1, k]).unwrap(),
    )
    .unwrap();
    // Selection and planning read geometry, never the input addresses.
    QuantizedMatmulArgs::new(
        prepared.bind(core::ptr::null(), core::ptr::null(), core::ptr::null_mut()),
        core::ptr::null(),
        0,
    )
}

fn mx_packet(m: usize, n: usize, k: usize, batch: usize) -> QuantizedMatmulArgs<BF16> {
    typed_packet(m, n, k, batch)
}

#[cfg(feature = "ggml")]
const GGML_MATRIX_FORMATS: [(QuantizedFormat, &str); 10] = [
    (QuantizedFormat::IQ1_S, "iq1_s"),
    (QuantizedFormat::IQ1_M, "iq1_m"),
    (QuantizedFormat::IQ2_XXS, "iq2_xxs"),
    (QuantizedFormat::IQ2_XS, "iq2_xs"),
    (QuantizedFormat::IQ2_S, "iq2_s"),
    (QuantizedFormat::IQ3_XXS, "iq3_xxs"),
    (QuantizedFormat::IQ3_S, "iq3_s"),
    (QuantizedFormat::IQ4_XS, "iq4_xs"),
    (QuantizedFormat::Q2_K, "q2_k"),
    (QuantizedFormat::Q4_K, "q4_k"),
];

#[cfg(feature = "ggml")]
#[test]
fn ggml_weights_have_no_single_launch_entry() {
    for (format, _) in GGML_MATRIX_FORMATS.into_iter().chain([(QuantizedFormat::Q8_0, "q8_0")]) {
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            assert!(BF16::kernels(format, dtype).is_none());
            assert!(clumsy_compute::F16::kernels(format, dtype).is_none());
            assert!(f32::kernels(format, dtype).is_none());
        }
    }
}
#[test]
fn mxfp8_matrix_entry_preserves_dtype_and_layout_admission() {
    use clumsy_compute::{
        F16,
        encoding::{
            Fp8BlockLayout,
            Fp8Grid,
        },
    };
    let format = QuantizedFormat::BlockScaledF8E4M3FN(Fp8BlockLayout::new(33, 96, Fp8Grid::Row32).unwrap());
    assert!(quantized::mxfp8_uses_matrix(17, 5120, [5120, 1], [1, 5120]));
    let entries = BF16::kernels(format, DType::BF16).unwrap();
    let eligible = mx_packet(16, 33, 65, 2);
    let kernel = entries.optimized(&eligible).unwrap();
    assert_eq!(kernel.name(), "clumsy_matmul_bf16_mxfp8_bf16_matrix");
    assert_ne!(
        f32::kernels(format, DType::BF16)
            .unwrap()
            .optimized(&typed_packet(16, 33, 65, 2))
            .unwrap()
            .name(),
        kernel.name()
    );
    assert_ne!(
        F16::kernels(format, DType::BF16)
            .unwrap()
            .optimized(&typed_packet(16, 33, 65, 2))
            .unwrap()
            .name(),
        kernel.name()
    );
    for dtype in [DType::F32, DType::F16] {
        assert_ne!(
            BF16::kernels(format, dtype)
                .unwrap()
                .optimized(&eligible)
                .unwrap()
                .name(),
            kernel.name()
        );
    }
    for layout in [
        Fp8BlockLayout::new(33, 96, Fp8Grid::Row128).unwrap(),
        Fp8BlockLayout::new(33, 96, Fp8Grid::Cell128).unwrap(),
        Fp8BlockLayout::new(33, 96, Fp8Grid::FullRow).unwrap(),
    ] {
        assert_ne!(
            BF16::kernels(QuantizedFormat::BlockScaledF8E4M3FN(layout), DType::BF16)
                .unwrap()
                .optimized(&eligible)
                .unwrap()
                .name(),
            kernel.name()
        );
    }
    for (backend, width) in [(Backend::Cuda, 32), (Backend::Hip, 32), (Backend::Hip, 64)] {
        let mut device = gpu();
        device.backend = backend;
        device.subgroup_size = width;
        for m in [16, 17, 33] {
            let args = mx_packet(m, 33, 65, 2);
            let LaunchDecision::Run(plan) = selected_plan(
                &entries,
                &args,
                &LaunchContext {
                    gpu: &device,
                    function: &resources(),
                },
            )
            .unwrap() else {
                panic!()
            };
            assert_eq!(plan.config.workgroup_size, [4 * width, 1, 1]);
            assert_eq!(plan.config.dynamic_shared_bytes, 6144);
            assert_eq!(plan.config.workgroup_count, [m.div_ceil(32) as u32 * 2, 1, 1]);
            assert_eq!(plan.work_items, u64::from(plan.config.workgroup_count[0]));
        }
        // Fewer rows than a tile go to the subgroup entry.
        let args = mx_packet(15, 33, 65, 2);
        assert_ne!(entries.optimized(&args).unwrap().name(), kernel.name());
        let LaunchDecision::Run(plan) = selected_plan(
            &entries,
            &args,
            &LaunchContext {
                gpu: &device,
                function: &resources(),
            },
        )
        .unwrap() else {
            panic!()
        };
        assert_eq!(plan.config.dynamic_shared_bytes, 0);
    }
    // A short or strided contraction has no entry.
    for (k, strides) in [(63, [63, 1]), (65, [130, 2])] {
        let mut args = mx_packet(16, 33, k, 2);
        args.lhs_strides = strides;
        assert!(entries.optimized(&args).is_none());
    }
    let mut args = mx_packet(16, 33, 65, 2);
    args.rhs_strides = [33, 1];
    assert!(entries.optimized(&args).is_none());
}

#[test]
fn mxfp8_matrix_plan_checks_resources_extents_and_empty_work() {
    use clumsy_compute::encoding::{
        Fp8BlockLayout,
        Fp8Grid,
    };
    let format = QuantizedFormat::BlockScaledF8E4M3FN(Fp8BlockLayout::new(33, 96, Fp8Grid::Row32).unwrap());
    let entries = BF16::kernels(format, DType::BF16).unwrap();
    let args = mx_packet(512, 6144, 2048, 1);
    let kernel = entries.optimized(&args).unwrap();
    let LaunchDecision::Run(plan) = kernel
        .plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu(),
                function: &resources(),
            },
        )
        .unwrap()
    else {
        panic!()
    };
    assert_eq!(plan.work_items, 1536);
    assert_eq!(plan.config.workgroup_count, [512, 1, 1]);
    let mut limited = resources();
    limited.max_dynamic_shared_bytes = 6143;
    assert!(
        kernel
            .plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &limited
                }
            )
            .is_err()
    );
    limited = resources();
    limited.max_work_items_per_workgroup = 64;
    assert!(
        kernel
            .plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &limited
                }
            )
            .is_err()
    );
    let mut invalid = mx_packet(16, 33, 65, 1);
    invalid.len -= 1;
    assert!(
        kernel
            .plan(
                &invalid,
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &resources()
                }
            )
            .is_err()
    );
    invalid.len = u64::MAX;
    assert!(
        kernel
            .plan(
                &invalid,
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &resources()
                }
            )
            .is_err()
    );
    let mut device = gpu();
    device.subgroup_size = 16;
    assert!(
        kernel
            .plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &device,
                    function: &resources()
                }
            )
            .is_err()
    );
    // An empty output launches nothing under the entry its layout selects.
    assert!(matches!(
        kernel
            .plan(
                &mx_packet(0, 33, 96, 1),
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &resources()
                }
            )
            .unwrap(),
        LaunchDecision::Skip
    ));
    // An empty contraction has no entry.
    assert!(entries.optimized(&mx_packet(16, 3, 0, 1)).is_none());
}
fn resources() -> KernelResources {
    KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 0,
        static_shared_bytes: 0,
        local_bytes: 0,
        max_dynamic_shared_bytes: 49152,
    }
}

#[test]
fn scaled_fp8_entries_and_launch_geometry_match_cooperative_algorithms() {
    let entries = BF16::kernels(QuantizedFormat::ScaledF8E4M3FN, DType::BF16).unwrap();
    for (backend, width) in [(Backend::Cuda, 32), (Backend::Hip, 32), (Backend::Hip, 64)] {
        let mut device = gpu();
        device.backend = backend;
        device.subgroup_size = width;
        for (m, k, implementation) in [
            (1, 63, None),
            (1, 64, Some(Implementation::Mmvq)),
            (15, 65, Some(Implementation::Mmvq)),
            (16, 65, Some(Implementation::Mmq)),
            (17, 65, Some(Implementation::Mmq)),
        ] {
            let args = typed_packet(m, 33, k, 2);
            assert_eq!(
                quantized::implementation(args.m, args.k, args.lhs_strides, args.rhs_strides),
                implementation
            );
            let Some(implementation) = implementation else {
                assert!(entries.optimized(&args).is_none());
                continue;
            };
            let kernel = entries.optimized(&args).unwrap();
            let suffix = match implementation {
                Implementation::Mmvq => "mmvq",
                Implementation::Mmq => "mmq",
            };
            assert_eq!(
                kernel.name(),
                format!("clumsy_matmul_bf16_scaled_f8e4m3fn_bf16_{suffix}")
            );
            let LaunchDecision::Run(plan) = kernel
                .plan(
                    &args,
                    &(),
                    &LaunchContext {
                        gpu: &device,
                        function: &resources(),
                    },
                )
                .unwrap()
            else {
                panic!()
            };
            assert_eq!(
                plan.config.dynamic_shared_bytes,
                if implementation == Implementation::Mmq { 6272 } else { 0 }
            );
            if implementation == Implementation::Mmvq {
                assert_eq!(plan.work_items, args.len * 32);
                assert_eq!(plan.config.workgroup_size[0] % width, 0);
            }
            if implementation == Implementation::Mmq {
                assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
                assert_eq!(plan.config.workgroup_count, [m.div_ceil(16) as u32 * 4, 1, 1]);
            }
        }
        let LaunchDecision::Run(plan) = selected_plan(
            &entries,
            &typed_packet(1, 1, 65, 1),
            &LaunchContext {
                gpu: &device,
                function: &resources(),
            },
        )
        .unwrap() else {
            panic!()
        };
        assert_eq!(plan.config.workgroup_size, [width, 1, 1]);
        assert_eq!(plan.work_items, 32);
    }
    let mut args = typed_packet(17, 33, 65, 2);
    args.lhs_strides[1] = 2;
    assert!(entries.optimized(&args).is_none());
    args.lhs_strides[1] = 1;
    args.rhs_strides = [33, 1];
    assert!(entries.optimized(&args).is_none());
}
#[test]
fn empty_work_resource_limits_and_overflow_are_checked() {
    let entries = f32::kernels(QuantizedFormat::ScaledF8E4M3FN, DType::F32).unwrap();
    let args = typed_packet(17, 33, 65, 2);
    let kernel = entries.optimized(&args).unwrap();
    // An empty output launches nothing under the entry its layout selects.
    assert!(matches!(
        kernel
            .plan(
                &typed_packet(0, 33, 65, 2),
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &resources()
                }
            )
            .unwrap(),
        LaunchDecision::Skip
    ));
    let mut limited = resources();
    limited.max_dynamic_shared_bytes = 6271;
    assert!(
        kernel
            .plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &limited
                }
            )
            .is_err()
    );
    limited = resources();
    limited.max_work_items_per_workgroup = 64;
    assert!(
        kernel
            .plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &limited
                }
            )
            .is_err()
    );
    let mut device = gpu();
    device.subgroup_size = 16;
    assert!(
        selected_plan(
            &entries,
            &typed_packet(1, 33, 65, 1),
            &LaunchContext {
                gpu: &device,
                function: &resources(),
            },
        )
        .is_err()
    );
    device.backend = Backend::Hip;
    device.subgroup_size = 64;
    limited = resources();
    limited.max_work_items_per_workgroup = 32;
    assert!(
        selected_plan(
            &entries,
            &typed_packet(1, 1, 65, 1),
            &LaunchContext {
                gpu: &device,
                function: &limited,
            },
        )
        .is_err()
    );
    let mut overflow = typed_packet(1, 33, 65, 1);
    overflow.len = u64::MAX;
    assert!(
        selected_plan(
            &entries,
            &overflow,
            &LaunchContext {
                gpu: &gpu(),
                function: &resources()
            }
        )
        .is_err()
    );
    // An empty contraction has no entry.
    assert!(entries.optimized(&typed_packet(2, 3, 0, 1)).is_none());
}
