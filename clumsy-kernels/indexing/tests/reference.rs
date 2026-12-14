#![cfg(feature = "alloc")]
use clumsy_compute::DynLayout;
use clumsy_kernels_indexing::{
    IndexOp,
    PreparedIndex,
    arguments::{
        IndexKernel,
        ValidateArgs,
        ValidateKernel,
    },
};

#[test]
fn scatter_launch_carries_checked_shared_capacity_or_serial_fallback() {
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
        max_grid_dim: [i32::MAX as u32, 65535, 65535],
        max_work_items_per_multiprocessor: 1536,
        max_workgroups_per_multiprocessor: 24,
        registers_per_workgroup: 65536,
        registers_per_multiprocessor: 65536,
        shared_bytes_per_multiprocessor: 102400,
        shared_bytes_per_workgroup: 49152,
        shared_bytes_per_workgroup_optin: 101376,
        l2_bytes: 0,
    };
    let source = DynLayout::contiguous(&[2048, 256]).unwrap();
    let base = DynLayout::contiguous(&[4096, 256]).unwrap();
    let recipe = PreparedIndex::new(IndexOp::Scatter, &source, &source, Some(&base), 0).unwrap();
    let args = recipe.bind::<i64, f32>(
        core::ptr::null(),
        core::ptr::null(),
        core::ptr::null(),
        core::ptr::null_mut(),
    );
    for (limit, expected) in [
        (0, 0),
        (2048, 0),
        (8192, 8192),
        (16384, 16384),
        (32768, 32768),
        (65536, 65536),
    ] {
        let function = KernelResources {
            max_work_items_per_workgroup: 1024,
            registers_per_work_item: 40,
            static_shared_bytes: 0,
            local_bytes: 0,
            max_dynamic_shared_bytes: limit,
        };
        let LaunchDecision::Run(plan) = clumsy_kernels_indexing::operations::scatter_plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu,
                function: &function,
            },
        )
        .unwrap() else {
            panic!("live scatter")
        };
        assert_eq!(plan.config.dynamic_shared_bytes, expected);
        if expected == 0 {
            assert_eq!(plan.config.workgroup_size[1], 1);
            assert_eq!(plan.config.workgroup_count[0], 1);
        } else {
            let lanes = plan.config.workgroup_size[1] as usize / 2;
            assert_eq!(plan.config.workgroup_count[1], 2);
            assert_eq!(lanes * 2048 * 4, expected);
            assert_eq!(plan.config.workgroup_count[0] as usize * lanes, 256);
            assert_eq!(plan.config.workgroup_size[0] * plan.config.workgroup_size[1], 512);
        }
    }
    for (limit, expected) in [(8192, 0), (16384, 16384), (32768, 32768), (65536, 65536)] {
        let function = KernelResources {
            max_work_items_per_workgroup: 1024,
            registers_per_work_item: 40,
            static_shared_bytes: 0,
            local_bytes: 0,
            max_dynamic_shared_bytes: limit,
        };
        let LaunchDecision::Run(plan) = clumsy_kernels_indexing::operations::additive_plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu,
                function: &function,
            },
        )
        .unwrap() else {
            panic!("live additive update")
        };
        assert_eq!(plan.config.dynamic_shared_bytes, expected);
        if expected == 0 {
            assert_eq!(plan.config.workgroup_size[1], 1);
        } else {
            let lanes = plan.config.workgroup_size[1] as usize / 2;
            assert_eq!(lanes * (2048 + 2048) * 4, expected);
            assert_eq!(plan.config.workgroup_count[0] as usize * lanes, 256);
        }
        let LaunchDecision::Run(plan) = clumsy_kernels_indexing::operations::index_add_plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu,
                function: &function,
            },
        )
        .unwrap() else {
            panic!("live index add")
        };
        assert_eq!(plan.config.dynamic_shared_bytes, if expected == 0 { 0 } else { 9216 });
        if expected != 0 {
            assert_eq!(plan.config.workgroup_size[1], 64);
            assert_eq!(plan.config.workgroup_count, [8, 16, 1]);
        }
    }
    let function = KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 40,
        static_shared_bytes: 0,
        local_bytes: 0,
        max_dynamic_shared_bytes: 65536,
    };
    let recipe = PreparedIndex::new(IndexOp::ScatterAdd, &source, &source, Some(&base), 0).unwrap();
    assert_eq!(
        recipe.kernel::<i64, f32>().name(),
        <i64 as IndexKernel<f32>>::atomic_scatter_add().unwrap().name()
    );
    let (copy, add) = recipe.passes(args);
    let add = add.unwrap();
    assert_eq!((copy.update_phase, add.update_phase), (1, 2));
    for (args, work) in [(copy, 1048576), (add, 524288)] {
        let LaunchDecision::Run(plan) = clumsy_kernels_indexing::operations::atomic_plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu,
                function: &function,
            },
        )
        .unwrap() else {
            panic!("live atomic phase")
        };
        assert_eq!((plan.work_items, plan.config.dynamic_shared_bytes), (work, 0));
    }
    for source_dim in [i32::MAX as u64, i32::MAX as u64 + 1] {
        let mut args = args;
        args.source_dim = source_dim;
        let LaunchDecision::Run(plan) = clumsy_kernels_indexing::operations::scatter_plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu,
                function: &function,
            },
        )
        .unwrap() else {
            panic!("live scatter")
        };
        assert_eq!(plan.config.workgroup_size[1] > 1, source_dim <= i32::MAX as u64);
        let LaunchDecision::Run(plan) = clumsy_kernels_indexing::operations::additive_plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu,
                function: &function,
            },
        )
        .unwrap() else {
            panic!("live additive update")
        };
        assert_eq!(plan.config.workgroup_size[1], 1);
    }
}
#[test]
fn duplicate_updates_sentinels_and_untouched_guards() {
    let shape = DynLayout::contiguous(&[1, 4]).unwrap();
    let base_shape = DynLayout::contiguous(&[1, 3]).unwrap();
    let source = [1i64, 2, 3, 4];
    let indices = [1u32, 1, u32::MAX, 0];
    let base = [10i64, 20, 30];
    for (op, expected) in [
        (IndexOp::Scatter, [4, 2, 30]),
        (IndexOp::ScatterAdd, [14, 23, 30]),
        (IndexOp::IndexAdd, [14, 23, 30]),
    ] {
        let ids = if op == IndexOp::IndexAdd {
            DynLayout::contiguous(&[4]).unwrap()
        } else {
            shape.clone()
        };
        let prepared = PreparedIndex::new(op, &shape, &ids, Some(&base_shape), 1).unwrap();
        let mut output = [97i64; 5];
        let args = prepared.bind(source.as_ptr(), indices.as_ptr(), base.as_ptr(), unsafe {
            output.as_mut_ptr().add(1)
        });
        unsafe {
            <u32 as IndexKernel<i64>>::kernel(op).dispatch(args);
        }
        assert_eq!(output, [97, expected[0], expected[1], expected[2], 97]);
    }
    assert_eq!(source, [1, 2, 3, 4]);
    assert_eq!(base, [10, 20, 30]);
}

#[test]
fn single_lane_index_add_admission_obeys_native_resources() {
    use clumsy_compute::launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchConfig,
        LaunchContext,
        LaunchDecision,
    };

    fn plan(gpu: &Gpu, function: &KernelResources, source: usize, rows: usize, operation: IndexOp) -> LaunchConfig {
        let input = DynLayout::contiguous(&[rows, source]).unwrap();
        let base = DynLayout::contiguous(&[rows, 8192]).unwrap();
        let indices = if operation == IndexOp::IndexAdd {
            DynLayout::contiguous(&[source]).unwrap()
        } else {
            input.clone()
        };
        let prepared = PreparedIndex::new(operation, &input, &indices, Some(&base), 1).unwrap();
        let args = prepared.bind::<i64, f32>(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
        );
        let context = LaunchContext { gpu, function };
        let decision = match operation {
            IndexOp::IndexAdd => clumsy_kernels_indexing::operations::index_add_plan(&args, &(), &context),
            IndexOp::ScatterAdd => clumsy_kernels_indexing::operations::additive_plan(&args, &(), &context),
            _ => unreachable!(),
        };
        let LaunchDecision::Run(plan) = decision.unwrap() else {
            panic!("nonempty update")
        };
        plan.config
    }

    for subgroup_size in [32, 64] {
        let gpu = Gpu {
            backend: if subgroup_size == 32 {
                Backend::Cuda
            } else {
                Backend::Hip
            },
            compute_capability: (8, 9),
            compute_unit_count: 64,
            multiprocessor_count: 64,
            subgroup_size,
            max_work_items_per_workgroup: 1024,
            max_workgroup_size: [1024, 1024, 64],
            max_grid_dim: [i32::MAX as u32, 65535, 65535],
            max_work_items_per_multiprocessor: 1536,
            max_workgroups_per_multiprocessor: 24,
            registers_per_workgroup: 65536,
            registers_per_multiprocessor: 65536,
            shared_bytes_per_multiprocessor: 102400,
            shared_bytes_per_workgroup: 49152,
            shared_bytes_per_workgroup_optin: 101376,
            l2_bytes: 0,
        };
        let function = KernelResources {
            max_work_items_per_workgroup: 1024,
            registers_per_work_item: 40,
            static_shared_bytes: 0,
            local_bytes: 0,
            max_dynamic_shared_bytes: 65536,
        };
        let ordinary = plan(&gpu, &function, 8192, 1, IndexOp::IndexAdd);
        assert_eq!(
            (
                ordinary.workgroup_count,
                ordinary.workgroup_size,
                ordinary.dynamic_shared_bytes
            ),
            ([1, 1, 1], [128, 2, 1], 65536)
        );
        for (source, bytes) in [(8193, 49156), (12288, 65536)] {
            let admitted = plan(&gpu, &function, source, 1, IndexOp::IndexAdd);
            assert_eq!(
                admitted,
                LaunchConfig {
                    workgroup_count: [1, 2, 1],
                    workgroup_size: [subgroup_size / 2, 2, 1],
                    dynamic_shared_bytes: bytes,
                    cooperative: false,
                }
            );
        }
        for source in [12289, 16384] {
            let fallback = plan(&gpu, &function, source, 1, IndexOp::IndexAdd);
            assert_eq!((fallback.workgroup_size[1], fallback.dynamic_shared_bytes), (1, 0));
        }
        for (rows, operation) in [(2, IndexOp::IndexAdd), (1, IndexOp::ScatterAdd)] {
            assert_eq!(plan(&gpu, &function, 8193, rows, operation).workgroup_size[1], 1);
        }
        for (limit, admitted) in [(49155, false), (49156, true)] {
            let limited = KernelResources {
                max_dynamic_shared_bytes: limit,
                ..function
            };
            assert_eq!(
                plan(&gpu, &limited, 8193, 1, IndexOp::IndexAdd).workgroup_size[1] > 1,
                admitted
            );
        }
        let small = Gpu {
            shared_bytes_per_workgroup_optin: 49156 + 4096,
            ..gpu
        };
        for (static_shared_bytes, admitted) in [(4096, true), (4100, false)] {
            let limited = KernelResources {
                static_shared_bytes,
                ..function
            };
            assert_eq!(
                plan(&small, &limited, 8193, 1, IndexOp::IndexAdd).workgroup_size[1] > 1,
                admitted
            );
        }
        let short = KernelResources {
            max_work_items_per_workgroup: subgroup_size / 2,
            ..function
        };
        assert_eq!(plan(&gpu, &short, 8193, 1, IndexOp::IndexAdd).workgroup_size[1], 1);
        let narrow_grid = Gpu {
            max_grid_dim: [i32::MAX as u32, 1, 65535],
            ..gpu
        };
        assert_eq!(
            plan(&narrow_grid, &function, 8193, 1, IndexOp::IndexAdd).workgroup_size[1],
            1
        );
        let narrow_block = Gpu {
            max_workgroup_size: [1024, 1, 64],
            ..gpu
        };
        assert_eq!(
            plan(&narrow_block, &function, 8193, 1, IndexOp::IndexAdd).workgroup_size[1],
            1
        );
    }
}

#[test]
fn subdivided_strided_index_add_keeps_order_masks_and_guards() {
    use clumsy_compute::{
        element::packet::Axes,
        memory::Global,
    };
    use clumsy_kernels_indexing::arguments::IndexArgs;

    const DESTINATION: usize = 8192;
    const SOURCE: usize = 8193;
    for hot in [false, true] {
        let values = [16777216f32, 1., -16777216., 0.25, -0.25, -0., 3.5, -2.];
        let mut source = vec![f32::NAN; 2 * SOURCE + 2].into_boxed_slice();
        let mut indices = vec![i64::MAX; 2 * SOURCE + 2].into_boxed_slice();
        let mut base = vec![37f32; 2 * DESTINATION + 2].into_boxed_slice();
        let mut output = vec![37f32; DESTINATION + 2].into_boxed_slice();
        let mut expected = output.clone();
        for j in 0..DESTINATION {
            base[1 + 2 * j] = (j % 13) as f32 * 0.25;
            expected[1 + j] = base[1 + 2 * j];
        }
        for j in 0..SOURCE {
            if j != 17 {
                let id = if hot { 3 } else { j * 17 % DESTINATION };
                indices[1 + 2 * j] = id as i64;
                source[1 + 2 * j] = values[j % values.len()];
                expected[1 + id] += source[1 + 2 * j];
            }
        }
        let input_bits = source.iter().map(|x| x.to_bits()).collect::<Box<[_]>>();
        let base_bits = base.iter().map(|x| x.to_bits()).collect::<Box<[_]>>();
        let saved_indices = indices.clone();
        let metadata = [
            1,
            DESTINATION as u64,
            (2 * SOURCE) as u64,
            2,
            0,
            2,
            (2 * DESTINATION) as u64,
            2,
        ];
        let args = IndexArgs {
            source: Global::new(unsafe { source.as_ptr().add(1) }),
            indices: Global::new(unsafe { indices.as_ptr().add(1) }),
            base: Global::new(unsafe { base.as_ptr().add(1) }),
            output: Global::new_mut(unsafe { output.as_mut_ptr().add(1) }),
            axes: Axes::external(Global::new(metadata.as_ptr()), 2),
            axis: 1,
            left: 1,
            source_dim: SOURCE as u64,
            output_dim: DESTINATION as u64,
            right: 1,
            read_slice: 0,
            update_phase: 0,
        };
        unsafe { <i64 as IndexKernel<f32>>::kernel(IndexOp::IndexAdd).dispatch(args) };
        assert!(
            output
                .iter()
                .zip(expected.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(source.iter().zip(input_bits.iter()).all(|(a, b)| a.to_bits() == *b));
        assert!(base.iter().zip(base_bits.iter()).all(|(a, b)| a.to_bits() == *b));
        assert_eq!(indices, saved_indices);
    }
}
#[test]
fn layout_checks_and_strided_invalid_index_status() {
    let a = DynLayout::contiguous(&[2, 3]).unwrap();
    let small = DynLayout::contiguous(&[1, 2]).unwrap();
    assert!(PreparedIndex::new(IndexOp::Gather, &a, &small, None, 1).is_ok());
    assert!(PreparedIndex::new(IndexOp::Gather, &a, &small, None, 2).is_err());
    assert!(PreparedIndex::new(IndexOp::IndexSelect, &a, &small, None, 1).is_err());
    assert!(PreparedIndex::new(IndexOp::Scatter, &a, &small, Some(&a), 1).is_err());
    let ids = [1i64, 88, i64::MAX, 88, -1];
    let metadata = [3u64, 2];
    let mut out = [77u64; 3];
    let args = ValidateArgs::new(
        ids.as_ptr(),
        unsafe { out.as_mut_ptr().add(1) },
        metadata.as_ptr(),
        1,
        3,
        3,
    );
    unsafe {
        i64::VALIDATE.dispatch(args);
    }
    assert_eq!(out, [77, 3, 77]);
    // In a transposed view the later logical error is earlier in memory.
    let mut ids = [i64::MAX; 128];
    ids[2] = -1; // logical 64
    ids[121] = 3; // logical 62
    let metadata = [4u64, 32, 1, 4];
    unsafe {
        i64::VALIDATE.dispatch(ValidateArgs::new(
            ids.as_ptr(),
            out.as_mut_ptr().add(1),
            metadata.as_ptr(),
            2,
            ids.len(),
            3,
        ));
    }
    assert_eq!(out, [77, 63, 77]);
    // Logical order remains independent of physical order across chunk boundaries.
    let mut ids = [i64::MAX; 17 * 65];
    let metadata = [17u64, 65, 1, 17];
    let mut statuses = [77u64; 4];
    assert_eq!(
        clumsy_kernels_indexing::arguments::validation_status_count(ids.len()),
        2
    );
    for first in [0usize, 31, 32, 255, 256, 257, 1023, 1024, 1025, 1104] {
        ids.fill(i64::MAX);
        ids[first / 65 + first % 65 * 17] = -1;
        ids[1104 / 65 + 1104 % 65 * 17] = 3;
        unsafe {
            i64::VALIDATE.dispatch(ValidateArgs::new(
                ids.as_ptr(),
                statuses.as_mut_ptr().add(1),
                metadata.as_ptr(),
                2,
                ids.len(),
                3,
            ));
        }
        assert_eq!(
            statuses,
            [
                77,
                if first < 1024 { first as u64 + 1 } else { 0 },
                if first < 1024 { 1105 } else { first as u64 + 1 },
                77,
            ]
        );
    }
    ids.fill(i64::MAX);
    unsafe {
        i64::VALIDATE.dispatch(ValidateArgs::new(
            ids.as_ptr(),
            statuses.as_mut_ptr().add(1),
            metadata.as_ptr(),
            2,
            ids.len(),
            3,
        ));
    }
    assert_eq!(statuses, [77, 0, 0, 77]);
    let mut out = 99u64;
    unsafe {
        i64::VALIDATE.dispatch(ValidateArgs::new(
            core::ptr::null(),
            &mut out,
            core::ptr::null(),
            0,
            0,
            0,
        ));
    }
    assert_eq!(out, 0);
}
#[test]
fn slice_reads_preserve_bits_and_output_guards() {
    #[repr(align(16))]
    struct Aligned<const N: usize>([u32; N]);
    let source = Aligned(core::array::from_fn::<_, 118, _>(|i| 0x80000000 + i as u32));
    let shape = DynLayout::contiguous(&[2, 3, 19]).unwrap();
    let indices = [2u32, u32::MAX, 0, 2, 999];
    for op in [IndexOp::IndexSelect, IndexOp::Gather] {
        let ids = if op == IndexOp::IndexSelect {
            DynLayout::contiguous(&[5]).unwrap()
        } else {
            DynLayout::strided(&[2, 5, 19], &[0, 1, 0]).unwrap()
        };
        let prepared = PreparedIndex::new(op, &shape, &ids, None, 1).unwrap();
        for start in [0, 1] {
            let mut output = Aligned([97u32; 192]);
            let mut expected = output.0;
            for outer in 0..2 {
                for (j, &id) in indices.iter().enumerate() {
                    for inner in 0..19 {
                        expected[start + (outer * 5 + j) * 19 + inner] = if id >= 3 {
                            0
                        } else {
                            source.0[start + (outer * 3 + id as usize) * 19 + inner]
                        };
                    }
                }
            }
            let args = prepared.bind(
                unsafe { source.0.as_ptr().add(start) },
                indices.as_ptr(),
                core::ptr::null(),
                unsafe { output.0.as_mut_ptr().add(start) },
            );
            unsafe {
                <u32 as IndexKernel<u32>>::kernel(op).dispatch(args);
            }
            assert_eq!(output.0, expected);
        }
    }
}

#[test]
fn preparation_keeps_selected_singletons_and_ignores_empty_strides() {
    let source = DynLayout::contiguous(&[2, 1, 3]).unwrap();
    let indices = DynLayout::contiguous(&[1]).unwrap();
    let prepared = PreparedIndex::new(IndexOp::IndexSelect, &source, &indices, None, 1).unwrap();
    assert_eq!(prepared.metadata(), [2, 1, 3, 3, 3, 1, 0, 1, 0, 0, 0, 0]);
    let args = prepared.bind::<i64, f32>(
        core::ptr::null(),
        core::ptr::null(),
        core::ptr::null(),
        core::ptr::null_mut(),
    );
    assert_eq!((args.axes.rank(), args.axis, args.read_slice), (3, 1, 3));

    let source = DynLayout::strided(&[0, 2], &[usize::MAX, usize::MAX]).unwrap();
    let indices = DynLayout::strided(&[0, 2], &[usize::MAX, usize::MAX]).unwrap();
    let prepared = PreparedIndex::new(IndexOp::Gather, &source, &indices, None, 1).unwrap();
    assert_eq!(prepared.metadata(), [0, 2, 0, 0, 0, 0, 0, 0]);
    assert!(!prepared.needs_validation());
    assert_eq!(prepared.work(), 0);
}
