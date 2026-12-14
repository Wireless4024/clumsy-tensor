use clumsy_compute::{
    BF16,
    DynLayout,
    ops::Add,
};
use clumsy_kernels_binary::{
    accumulate,
    prepare,
};

#[test]
fn initialized_destination_and_identity_source_keep_guards() {
    for len in [0, 1, 17, 257] {
        let input = vec![0.25f32; len + 2];
        let mut output = vec![13f32; len + 2];
        output[1..len + 1].fill(0.5);
        let layout = DynLayout::contiguous(&[len]).unwrap();
        let prepared = prepare(&layout, &layout).unwrap();
        let pointer = unsafe { output.as_mut_ptr().add(1) };
        let args = prepared
            .bind::<f32, f32, f32>(core::ptr::null(), unsafe { input.as_ptr().add(1) }, pointer)
            .with_parameter(Add);
        unsafe {
            accumulate::map(&args);
        }
        assert!(output[1..len + 1].iter().all(|&x| x == 0.75));
        let args = prepared
            .bind::<f32, f32, f32>(core::ptr::null(), pointer.cast_const(), pointer)
            .with_parameter(Add);
        unsafe {
            accumulate::map(&args);
        }
        assert!(output[1..len + 1].iter().all(|&x| x == 1.5));
        assert_eq!([output[0], output[len + 1]], [13.; 2]);
    }
}

#[test]
fn inline_and_external_sources_preserve_logical_order() {
    for dims in [vec![3, 5], vec![2; 7]] {
        let len = dims.iter().product::<usize>();
        let dense = DynLayout::contiguous(&dims).unwrap();
        let mut stride = 1;
        let strides = dims
            .iter()
            .map(|&dim| {
                let current = stride;
                stride *= dim;
                current
            })
            .collect::<Vec<_>>();
        let source_layout = DynLayout::strided(&dims, &strides).unwrap();
        let source = (0..len + 1).map(|i| i as f64 / 8.).collect::<Vec<_>>();
        let mut output = vec![-99f64; len + 2];
        output[1..len + 1].fill(0.25);
        let prepared = prepare(&dense, &source_layout).unwrap();
        assert_eq!(prepared.metadata().is_empty(), dims.len() <= 6);
        let args = prepared
            .bind::<f64, f64, f64>(core::ptr::null(), unsafe { source.as_ptr().add(1) }, unsafe {
                output.as_mut_ptr().add(1)
            })
            .with_parameter(Add);
        unsafe {
            accumulate::map(&args);
        }
        for index in 0..len {
            let mut logical = index;
            let mut offset = 1;
            for axis in (0..dims.len()).rev() {
                offset += logical % dims[axis] * strides[axis];
                logical /= dims[axis];
            }
            assert_eq!(output[index + 1], 0.25 + source[offset]);
        }
        assert_eq!([output[0], output[len + 1]], [-99.; 2]);
    }
}

#[test]
fn bf16_rounds_each_update_and_broadcasts_matching_views() {
    let dense = DynLayout::contiguous(&[17]).unwrap();
    let broadcast = DynLayout::strided(&[17], &[0]).unwrap();
    let prepared = prepare(&dense, &broadcast).unwrap();
    let source = [BF16::from_f32(1. / 512.)];
    let mut output = [BF16::ONE; 17];
    let args = prepared
        .bind::<BF16, BF16, BF16>(core::ptr::null(), source.as_ptr(), output.as_mut_ptr())
        .with_parameter(Add);
    for _ in 0..3 {
        unsafe {
            accumulate::map(&args);
        }
        assert_eq!(output, [BF16::ONE; 17]);
    }
}

#[test]
fn transposed_tiles_cover_edges_without_reading_uninitialized_shared_cells() {
    use accumulate::transpose::{
        self,
        Args,
    };
    use clumsy_compute::memory::Global;
    for (rows, cols) in [(0, 33), (1, 1), (17, 33), (31, 65), (32, 32), (33, 65), (65, 33)] {
        let pitch = rows + 3;
        let source = (0..pitch * (cols + 1)).map(|i| i as f32 / 8.).collect::<Vec<_>>();
        let mut output = vec![-99f32; rows * cols + 2];
        output[1..rows * cols + 1].fill(0.25);
        let args = Args {
            source: Global::new(unsafe { source.as_ptr().add(pitch + 1) }),
            output: Global::new_mut(unsafe { output.as_mut_ptr().add(1) }),
            rows: rows as u64,
            cols: cols as u64,
            source_pitch: pitch as u64,
        };
        unsafe {
            transpose::map(&args);
        }
        for row in 0..rows {
            for col in 0..cols {
                assert_eq!(
                    output[1 + row * cols + col],
                    0.25 + source[pitch + 1 + row + col * pitch]
                );
            }
        }
        assert_eq!([output[0], output[rows * cols + 1]], [-99.; 2]);
    }
}

#[test]
fn transpose_planner_never_reduces_its_cooperative_block() {
    use clumsy_compute::{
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
    let args = accumulate::transpose::Args::<f32> {
        source: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        rows: 32,
        cols: 32,
        source_pitch: 32,
    };
    for (backend, subgroup_size) in [(Backend::Cuda, 32), (Backend::Hip, 64)] {
        let gpu = Gpu {
            backend,
            compute_capability: (0, 0),
            compute_unit_count: 16,
            multiprocessor_count: 16,
            subgroup_size,
            max_work_items_per_workgroup: 1024,
            max_workgroup_size: [1024, 1024, 64],
            max_grid_dim: [65535; 3],
            max_work_items_per_multiprocessor: 2048,
            max_workgroups_per_multiprocessor: 16,
            registers_per_workgroup: 65536,
            registers_per_multiprocessor: 65536,
            shared_bytes_per_multiprocessor: 65536,
            shared_bytes_per_workgroup: 32768,
            shared_bytes_per_workgroup_optin: 65536,
            l2_bytes: 1 << 20,
        };
        let mut function = KernelResources {
            max_work_items_per_workgroup: 256,
            registers_per_work_item: 16,
            static_shared_bytes: 0,
            local_bytes: 0,
            max_dynamic_shared_bytes: 32768,
        };
        let LaunchDecision::Run(plan) = accumulate::transpose::plan(
            &args,
            &(),
            &LaunchContext {
                gpu: &gpu,
                function: &function,
            },
        )
        .unwrap() else {
            panic!("nonempty transpose");
        };
        assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
        assert_eq!(plan.config.workgroup_count, [1, 1, 1]);
        assert_eq!(plan.config.dynamic_shared_bytes, 32 * 33 * size_of::<f32>());
        function.max_work_items_per_workgroup = 128;
        assert!(matches!(
            accumulate::transpose::plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &gpu,
                    function: &function
                }
            ),
            Err(LaunchError::InvalidGeometry(_))
        ));
    }
}
