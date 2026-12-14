use clumsy_compute::{
    BF16,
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
use clumsy_kernels_nn::paged::flash::{
    self,
    CombineArgs,
    FlashArgs,
    fp8,
    fp8_backward,
};

fn gpu() -> Gpu {
    Gpu {
        backend: Backend::Cuda,
        compute_capability: (8, 9),
        compute_unit_count: 2,
        multiprocessor_count: 2,
        subgroup_size: 32,
        max_work_items_per_workgroup: 1024,
        max_workgroup_size: [1024, 1024, 64],
        max_grid_dim: [65535; 3],
        max_work_items_per_multiprocessor: 1536,
        max_workgroups_per_multiprocessor: 24,
        registers_per_workgroup: 65536,
        registers_per_multiprocessor: 65536,
        shared_bytes_per_multiprocessor: 262144,
        shared_bytes_per_workgroup: 49152,
        shared_bytes_per_workgroup_optin: 262144,
        l2_bytes: 0,
    }
}
fn resources() -> KernelResources {
    KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 0,
        static_shared_bytes: 0,
        local_bytes: 0,
        max_dynamic_shared_bytes: 262144,
    }
}
fn attention<T, S: Copy, Q>(dim: u32, source: S) -> FlashArgs<T, S, Q> {
    FlashArgs {
        query: Global::new(core::ptr::null()),
        key: source,
        value: source,
        tables: Global::new(core::ptr::null()),
        tiles: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        partial: Global::new_mut(core::ptr::null_mut()),
        lse: Global::new_mut(core::ptr::null_mut()),
        query_strides: [u64::from(dim), u64::from(dim), 1],
        key_strides: [u64::from(dim), u64::from(dim), 1],
        value_strides: [u64::from(dim), u64::from(dim), 1],
        tokens: 1,
        tile_count: 1,
        heads: 1,
        kv_heads: 1,
        dim,
        block_size: 32,
        max_len: 32,
        splits: 1,
        grouped: 0,
        scale: 1.,
        causal: 0,
        window: 0,
    }
}
fn dense(dim: u32) -> FlashArgs {
    attention(dim, Global::new(core::ptr::null()))
}
fn encoded(dim: u32) -> fp8::Args {
    fp8::Args {
        query_scale: Global::new(core::ptr::null()),
        attention: attention(
            dim,
            fp8::Source {
                bytes: Global::new(core::ptr::null()),
                page_bytes: 1024,
                offset: 0,
            },
        ),
    }
}
fn backward(dim: u32) -> fp8_backward::Args {
    fp8_backward::Args {
        forward: encoded(dim),
        grad: Global::new(core::ptr::null()),
        grad_scale: Global::new(core::ptr::null()),
        delta: Global::new(core::ptr::null()),
        dq: Global::new_mut(core::ptr::null_mut()),
        dk: Global::new_mut(core::ptr::null_mut()),
        dv: Global::new_mut(core::ptr::null_mut()),
    }
}
fn combine(dim: u32, splits: u32) -> CombineArgs<f32> {
    CombineArgs {
        partial: Global::new(core::ptr::null()),
        lse: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        final_lse: Global::new_mut(core::ptr::null_mut()),
        rows: 1,
        dim,
        splits,
    }
}

#[test]
fn plans_reject_packets_that_do_not_fit_the_compiled_entry() {
    let g = gpu();
    let f = resources();
    let mut admitted = Vec::new();
    for (name, result) in [
        (
            "forward dimension",
            flash::clumsy_bf16_d32_n128::TYPED.plan(&dense(33), &(), &LaunchContext { gpu: &g, function: &f }),
        ),
        (
            "FP8 dimension",
            fp8::clumsy_fp8_d32::TYPED.plan(&encoded(33), &(), &LaunchContext { gpu: &g, function: &f }),
        ),
        (
            "FP8 single-stage dimension",
            fp8::clumsy_fp8_d32_single::TYPED.plan(&encoded(33), &(), &LaunchContext { gpu: &g, function: &f }),
        ),
        (
            "adjoint dimension",
            fp8_backward::clumsy_fp8_backward_d32::TYPED.plan(
                &backward(33),
                &(),
                &LaunchContext { gpu: &g, function: &f },
            ),
        ),
        (
            "adjoint single-stage dimension",
            fp8_backward::clumsy_fp8_backward_d32_single::TYPED.plan(
                &backward(33),
                &(),
                &LaunchContext { gpu: &g, function: &f },
            ),
        ),
        (
            "combine dimension",
            flash::clumsy_flash_combine_d32_s2::TYPED.plan(
                &combine(33, 2),
                &(),
                &LaunchContext { gpu: &g, function: &f },
            ),
        ),
        (
            "combine split ceiling",
            flash::clumsy_flash_combine_d32_s2::TYPED.plan(
                &combine(32, 3),
                &(),
                &LaunchContext { gpu: &g, function: &f },
            ),
        ),
        (
            "combine split floor",
            flash::clumsy_flash_combine_d32_s4::TYPED.plan(
                &combine(32, 2),
                &(),
                &LaunchContext { gpu: &g, function: &f },
            ),
        ),
        (
            "combine accumulator capacity",
            flash::clumsy_flash_combine_d256_s2::TYPED.plan(
                &combine(257, 2),
                &(),
                &LaunchContext { gpu: &g, function: &f },
            ),
        ),
    ] {
        if !matches!(result, Err(LaunchError::InvalidWork(_))) {
            admitted.push((name, result));
        }
    }
    assert!(admitted.is_empty(), "unrefused compiled-entry mismatches: {admitted:?}");
}

#[test]
fn checked_cpu_entries_refuse_before_reading_any_pointer() {
    for result in unsafe {
        [
            flash::clumsy_bf16_d32_n128::dispatch_checked(dense(33)),
            fp8::clumsy_fp8_d32::dispatch_checked(encoded(33)),
            fp8::clumsy_fp8_d32_single::dispatch_checked(encoded(33)),
            fp8_backward::clumsy_fp8_backward_d32::dispatch_checked(backward(33)),
            fp8_backward::clumsy_fp8_backward_d32_single::dispatch_checked(backward(33)),
            flash::clumsy_flash_combine_d32_s2::dispatch_checked(combine(33, 2)),
            flash::clumsy_flash_combine_d32_s2::dispatch_checked(combine(32, 3)),
            flash::clumsy_flash_combine_d32_s4::dispatch_checked(combine(32, 2)),
            flash::clumsy_flash_combine_d256_s2::dispatch_checked(combine(257, 2)),
        ]
    } {
        assert!(matches!(result, Err(LaunchError::InvalidWork(_))), "{result:?}");
    }
}

#[test]
fn padded_dimensions_preserve_grouped_schedule_and_combine_buckets() {
    let g = gpu();
    let f = resources();
    for result in [
        flash::clumsy_bf16_d128_n128::TYPED.plan(&dense(80), &(), &LaunchContext { gpu: &g, function: &f }),
        fp8::clumsy_fp8_d128::TYPED.plan(&encoded(80), &(), &LaunchContext { gpu: &g, function: &f }),
        fp8_backward::clumsy_fp8_backward_d128::TYPED.plan(
            &backward(80),
            &(),
            &LaunchContext { gpu: &g, function: &f },
        ),
        flash::clumsy_bf16_d512_n16::TYPED.plan(&dense(80), &(), &LaunchContext { gpu: &g, function: &f }),
    ] {
        assert!(matches!(result, Ok(LaunchDecision::Run(_))), "{result:?}");
    }
    for (dim, heads, fits) in [(80, 32, true), (80, 33, false), (80, 64, false), (320, 65, true)] {
        let mut args = dense(dim);
        args.heads = heads;
        args.grouped = 1;
        let result = flash::clumsy_bf16_d512_n16::TYPED.plan(&args, &(), &LaunchContext { gpu: &g, function: &f });
        if fits {
            assert!(matches!(result, Ok(LaunchDecision::Run(_))), "{result:?}");
        } else {
            assert!(matches!(result, Err(LaunchError::InvalidWork(_))), "{result:?}");
            assert!(matches!(
                unsafe { flash::clumsy_bf16_d512_n16::dispatch_checked(args) },
                Err(LaunchError::InvalidWork(_))
            ));
        }
    }
    for dim in [1, 32, 33, 64, 65, 80, 128, 256, 257, 320, 512] {
        for splits in [2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128] {
            let entry = <f32 as flash::Element>::combine(dim, splits).unwrap();
            let args = combine(dim as u32, splits as u32);
            assert!(matches!(
                entry.plan(&args, &(), &LaunchContext { gpu: &g, function: &f }),
                Ok(LaunchDecision::Run(_))
            ));
        }
    }
}

#[test]
fn empty_checked_work_skips_scale_loads_but_keeps_metadata_and_subgroup_rules() {
    let g = gpu();
    let unsupported = Gpu { subgroup_size: 16, ..g };
    let f = resources();
    let mut args = dense(32);
    args.tile_count = 0;
    assert_eq!(
        flash::clumsy_bf16_d32_n128::TYPED.plan(&args, &(), &LaunchContext { gpu: &g, function: &f }),
        Ok(LaunchDecision::Skip)
    );
    assert!(matches!(
        flash::clumsy_bf16_d32_n128::TYPED.plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &unsupported,
                function: &f
            }
        ),
        Err(LaunchError::InvalidGeometry(_))
    ));
    unsafe {
        flash::clumsy_bf16_d32_n128::dispatch_checked(args).unwrap();
    }
    let mut args = encoded(32);
    args.attention.tile_count = 0;
    unsafe {
        fp8::clumsy_fp8_d32::dispatch_checked(args).unwrap();
        fp8::clumsy_fp8_d32_single::dispatch_checked(args).unwrap();
    }
    let mut args = backward(32);
    args.forward.attention.tile_count = 0;
    unsafe {
        fp8_backward::clumsy_fp8_backward_d32::dispatch_checked(args).unwrap();
        fp8_backward::clumsy_fp8_backward_d32_single::dispatch_checked(args).unwrap();
    }
    let mut args = combine(32, 2);
    args.rows = 0;
    assert_eq!(
        flash::clumsy_flash_combine_d32_s2::TYPED.plan(&args, &(), &LaunchContext { gpu: &g, function: &f }),
        Ok(LaunchDecision::Skip)
    );
    assert!(matches!(
        flash::clumsy_flash_combine_d32_s2::TYPED.plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &unsupported,
                function: &f
            }
        ),
        Err(LaunchError::InvalidGeometry(_))
    ));
    unsafe {
        flash::clumsy_flash_combine_d32_s2::dispatch_checked(args).unwrap();
    }
    for facts in [g, unsupported] {
        let mut invalid = dense(0);
        invalid.tile_count = 0;
        assert!(matches!(
            flash::clumsy_bf16_d32_n128::TYPED.plan(
                &invalid,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &f
                }
            ),
            Err(LaunchError::InvalidWork(_))
        ));
        let mut invalid = combine(0, 0);
        invalid.rows = 0;
        assert!(matches!(
            flash::clumsy_flash_combine_d32_s2::TYPED.plan(
                &invalid,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &f
                }
            ),
            Err(LaunchError::InvalidWork(_))
        ));
    }
}

#[test]
fn metadata_errors_precede_device_rejection_and_work_overflow() {
    for facts in [
        gpu(),
        Gpu {
            subgroup_size: 16,
            ..gpu()
        },
    ] {
        for (heads, kv_heads, splits) in [(0, 1, 1), (1, 0, 1), (3, 2, 1), (1, 1, 0)] {
            let mut args = dense(32);
            args.heads = heads;
            args.kv_heads = kv_heads;
            args.splits = splits;
            assert!(matches!(
                flash::clumsy_bf16_d32_n128::TYPED.plan(
                    &args,
                    &(),
                    &LaunchContext {
                        gpu: &facts,
                        function: &resources()
                    }
                ),
                Err(LaunchError::InvalidWork(_))
            ));
            assert!(matches!(
                unsafe { flash::clumsy_bf16_d32_n128::dispatch_checked(args) },
                Err(LaunchError::InvalidWork(_))
            ));
        }
        let mut args = dense(32);
        args.tile_count = u32::MAX;
        args.heads = u32::MAX;
        args.splits = u32::MAX;
        assert_eq!(
            flash::clumsy_bf16_d32_n128::TYPED.plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources()
                }
            ),
            Err(LaunchError::ArithmeticOverflow)
        );
        assert_eq!(
            unsafe { flash::clumsy_bf16_d32_n128::dispatch_checked(args) },
            Err(LaunchError::ArithmeticOverflow)
        );
        args.kv_heads = 2;
        assert!(matches!(
            flash::clumsy_bf16_d32_n128::TYPED.plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources()
                }
            ),
            Err(LaunchError::InvalidWork(_))
        ));
        let mut args = backward(32);
        args.forward.attention.splits = 2;
        assert!(matches!(
            fp8_backward::clumsy_fp8_backward_d32::TYPED.plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources()
                }
            ),
            Err(LaunchError::InvalidWork(_))
        ));
        assert!(matches!(
            unsafe { fp8_backward::clumsy_fp8_backward_d32::dispatch_checked(args) },
            Err(LaunchError::InvalidWork(_))
        ));
    }
}

#[test]
fn checked_cpu_forward_and_combine_run_with_padded_dimensions() {
    let dim = 80usize;
    let query = vec![0f32; dim];
    let key = vec![BF16::from_f32(0.); dim];
    let value = (0..dim)
        .map(|i| BF16::from_f32((i % 7) as f32 - 3.))
        .collect::<Vec<_>>();
    let tiles = [0u32, 1, 0, 0, 0, 1];
    let mut output = vec![99f32; dim + 2];
    let mut lse = 99f32;
    let mut args = dense(dim as u32);
    args.query = Global::new(query.as_ptr());
    args.key = Global::new(key.as_ptr());
    args.value = Global::new(value.as_ptr());
    args.tiles = Global::new(tiles.as_ptr());
    args.output = Global::new_mut(output.as_mut_ptr().wrapping_add(1));
    args.lse = Global::new_mut(&mut lse);
    args.block_size = 0;
    args.max_len = 1;
    unsafe {
        flash::clumsy_bf16_d128_n64::dispatch_checked(args).unwrap();
    }
    assert_eq!(output[0], 99.);
    assert_eq!(output[dim + 1], 99.);
    for i in 0..dim {
        assert_eq!(output[1 + i], value[i].to_f32());
    }
    assert_eq!(lse, 0.);

    let partials = [vec![2f32; dim], vec![4f32; dim]].concat();
    let partial_lse = [0f32; 2];
    let mut args = combine(dim as u32, 2);
    args.partial = Global::new(partials.as_ptr());
    args.lse = Global::new(partial_lse.as_ptr());
    args.output = Global::new_mut(output.as_mut_ptr().wrapping_add(1));
    args.final_lse = Global::new_mut(&mut lse);
    unsafe {
        flash::clumsy_flash_combine_d256_s2::dispatch_checked(args).unwrap();
    }
    assert_eq!(output[0], 99.);
    assert_eq!(output[dim + 1], 99.);
    assert_eq!(output[1..=dim], vec![3f32; dim]);
    assert!((lse - core::f32::consts::LN_2).abs() < 1e-6);
}
