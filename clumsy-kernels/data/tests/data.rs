use clumsy_compute::launch::{
    LaunchContext,
    LaunchDecision,
};
use clumsy_kernels_data::{
    PreparedCopy,
    arguments::{
        CopyArgs,
        FillArgs,
    },
};

/// Made-up CUDA device and function facts: planning reads them and launches nothing.
fn hardware() -> (clumsy_compute::launch::Gpu, clumsy_compute::launch::KernelResources) {
    (
        clumsy_compute::launch::Gpu {
            backend: clumsy_compute::launch::Backend::Cuda,
            compute_capability: (8, 9),
            compute_unit_count: 4,
            multiprocessor_count: 4,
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
            shared_bytes_per_workgroup_optin: 99328,
            l2_bytes: 1 << 20,
        },
        clumsy_compute::launch::KernelResources {
            max_work_items_per_workgroup: 1024,
            registers_per_work_item: 16,
            static_shared_bytes: 0,
            local_bytes: 0,
            max_dynamic_shared_bytes: 49152,
        },
    )
}

#[test]
fn fp8_init_leaves_codes_and_scales_untouched() {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_data::block_codec::init::{
        Fp8InitArgs,
        clumsy_fp8_init,
    };

    #[repr(align(16))]
    struct Aligned([u8; 64]);
    for (end, scale) in [(0, 0), (32, 32), (33, 48), (47, 48), (48, 48)] {
        let mut storage = Aligned([0xcc; 64]);
        let args = Fp8InitArgs {
            output: Global::new_mut(storage.0.as_mut_ptr()),
            header: [0x12; 16],
            grid_tail: [0x34; 16],
            grid_payload_end: end,
        };
        // SAFETY: the sole worker owns the aligned header and any gap up to byte 48.
        unsafe { clumsy_fp8_init::TYPED.dispatch(args) };
        let mut expected = [0xcc; 64];
        expected[..16].fill(0x12);
        if end != 0 {
            expected[16..32].fill(0x34);
            expected[end as usize..scale].fill(0);
        }
        assert_eq!(storage.0, expected, "payload end {end}");
    }
}

#[test]
fn fp8_grid_dedicates_blocks_when_full_height_cells_fit_the_grid_limit() {
    use clumsy_compute::encoding::{
        Fp8BlockLayout,
        Fp8Grid,
    };
    use clumsy_compute::memory::Global;
    use clumsy_kernels_data::block_codec::{
        Fp8BlockEncodeArgs,
        Fp8BlockEncodeKernel,
    };

    let (mut gpu, function) = hardware();
    for (grid, rows, columns, limit, expected) in [
        (Fp8Grid::Cell128, 128, 512, 16, 4),
        (Fp8Grid::Cell128, 129, 256, 16, 4),
        (Fp8Grid::Cell128, 127, 512, 16, 1),
        (Fp8Grid::Cell128, 128, 640, 5, 5),
        (Fp8Grid::Cell128, 128, 640, 4, 2),
        (Fp8Grid::FullRow, 3, 127, 16, 1),
        (Fp8Grid::Row128, 4, 128, 16, 1),
    ] {
        let layout = Fp8BlockLayout::new(rows, columns, grid).unwrap();
        let groups = layout.scale_count().unwrap() as u64;
        gpu.max_grid_dim[0] = limit;
        let context = LaunchContext {
            gpu: &gpu,
            function: &function,
        };
        let args = Fp8BlockEncodeArgs {
            source: Global::new(std::ptr::null()),
            parameters: Global::new(std::ptr::null()),
            output: Global::new_mut(std::ptr::null_mut()),
            scales: Global::new_mut(std::ptr::null_mut()),
            status: Global::new_mut(std::ptr::null_mut()),
            groups,
        };
        let LaunchDecision::Run(plan) = f32::FP8_BLOCK_ENCODE.plan(&args, &layout, &context).unwrap() else {
            panic!("nonempty FP8 grid")
        };
        assert_eq!(plan.work_items, groups);
        assert_eq!(plan.config.workgroup_count, [expected, 1, 1]);
        assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
    }
}

#[test]
fn shader_fill_preserves_the_high_word_only_for_the_value() {
    use clumsy_compute::shader_arg::ShaderArg;

    let value = f64::from_bits(0xfff8_1234_5678_0001);
    let mut args = FillArgs::new(core::ptr::null_mut(), 17, value);
    let form = args.kernel().shader_form().unwrap();
    let mut bytes = [0; size_of::<FillArgs<u64>>()];
    args.encode(bytes.as_mut_slice(), 0);
    let offset = core::mem::offset_of!(FillArgs<u64>, value);
    assert_eq!(&bytes[offset..offset + 8], &value.to_bits().to_le_bytes());
    assert!(form.decodes(&bytes));
    args.len = 1 << 32;
    args.encode(bytes.as_mut_slice(), 0);
    assert!(!form.decodes(&bytes));
}

#[test]
fn cpu_fill_and_copy_share_exported_entries() {
    let mut filled = [0u32; 17];
    let args = FillArgs::new(filled.as_mut_ptr(), filled.len(), 0x7fc1_2345);
    unsafe {
        args.kernel().dispatch(args);
    }
    assert_eq!(filled, [0x7fc1_2345; 17]);

    let source = [10u32, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
    let layout = clumsy_compute::DynLayout::strided(&[2, 3], &[6, 2]).unwrap();
    let prepared = PreparedCopy::new(&layout).unwrap();
    assert!(prepared.metadata().is_empty());
    let mut output = [0u32; 6];
    unsafe {
        prepared
            .bind(source.as_ptr().wrapping_add(1), output.as_mut_ptr())
            .dispatch();
    }
    assert_eq!(output, [11, 13, 15, 17, 19, 21]);
}

#[cfg(feature = "bigdecimal")]
#[test]
fn decimal_copy_uses_production_entries_without_changing_representation() {
    type Decimal = clumsy_compute::BigDecimal<15>;
    let bytes = size_of::<Decimal>();
    let input: Vec<u32> = (0..12 * bytes / 4)
        .map(|i| (i as u32).wrapping_mul(0x1234_5679))
        .collect();
    for strides in [[3, 1], [6, 2], [0, 1]] {
        let layout = clumsy_compute::DynLayout::strided(&[2, 3], &strides).unwrap();
        let prepared = PreparedCopy::new(&layout).unwrap();
        let mut output = vec![0xa5a5_a5a5u32; 6 * bytes / 4 + 2];
        let mut expected = output.clone();
        for at in 0..6 {
            let source = (at / 3 * strides[0] + at % 3 * strides[1]) * bytes / 4;
            expected[1 + at * bytes / 4..1 + (at + 1) * bytes / 4].copy_from_slice(&input[source..source + bytes / 4]);
        }
        unsafe {
            prepared
                .bind(
                    input.as_ptr().cast::<Decimal>(),
                    output.as_mut_ptr().add(1).cast::<Decimal>(),
                )
                .dispatch();
        }
        assert_eq!(output, expected);
    }
}

#[test]
fn a_three_byte_value_leaves_a_unit_axis_stride_unscaled() {
    use clumsy_compute::U24;
    let layout = clumsy_compute::DynLayout::strided(&[3, 1, 2], &[1, usize::MAX, 3]).unwrap();
    let prepared = PreparedCopy::<U24>::new(&layout).unwrap();
    let source: Vec<U24> = (0..6).map(|at| U24::new(at * 0x01_0203 + 5)).collect();
    let mut output = [U24::new(0); 6];
    unsafe { prepared.bind(source.as_ptr(), output.as_mut_ptr()).dispatch() };
    assert_eq!(output.map(U24::get), [0, 3, 1, 4, 2, 5].map(|at| source[at].get()));
}

#[test]
fn wide_copy_uses_external_metadata_only_when_inline_fields_do_not_fit() {
    let layout = clumsy_compute::DynLayout::strided(&[2], &[u32::MAX as usize + 1]).unwrap();
    let prepared = PreparedCopy::<u32>::new(&layout).unwrap();
    assert_eq!(prepared.metadata().len(), 16);
}

#[test]
fn contiguous_copy_needs_no_layout_metadata() {
    let layout = clumsy_compute::DynLayout::contiguous(&[3, 4]).unwrap();
    let prepared = PreparedCopy::new(&layout).unwrap();
    assert!(prepared.metadata().is_empty());
    let source = [3u8; 12];
    let mut output = [0u8; 12];
    unsafe {
        prepared.bind(source.as_ptr(), output.as_mut_ptr()).dispatch();
    }
    assert_eq!(output, source);
}

#[test]
fn copy_preserves_raw_axes_above_inline_capacity() {
    let layout =
        clumsy_compute::DynLayout::strided(&[2, 1, 1, 1, 3], &[6, usize::MAX, usize::MAX, usize::MAX, 2]).unwrap();
    let prepared = PreparedCopy::new(&layout).unwrap();
    let words: Vec<_> = prepared
        .metadata()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| u64::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(
        words,
        [
            2,
            1,
            1,
            1,
            3,
            6,
            usize::MAX as u64,
            usize::MAX as u64,
            usize::MAX as u64,
            2
        ]
    );
    let source: Vec<u32> = (0..11).collect();
    let mut output = [u32::MAX; 8];
    unsafe { prepared.bind(source.as_ptr(), output.as_mut_ptr().add(1)).dispatch() };
    assert_eq!(output, [u32::MAX, 0, 2, 4, 6, 8, 10, u32::MAX]);
}

#[test]
fn fill_and_copy_plans_launch_one_job_per_admitted_element() {
    let (gpu, function) = hardware();
    let context = LaunchContext {
        gpu: &gpu,
        function: &function,
    };
    let fill = FillArgs::new(core::ptr::null_mut::<u32>(), 8193, 7);
    let kernel = fill.kernel();
    assert_eq!(kernel.admission().unwrap()(&fill), Ok(8193));
    let planned = kernel.plan(&fill, &(), &context);
    assert_eq!(planned, context.linear(8193, 256, 4));
    assert!(matches!(planned, Ok(LaunchDecision::Run(plan)) if plan.work_items == 8193));
    let empty = FillArgs::new(core::ptr::null_mut::<u32>(), 0, 7);
    assert_eq!(kernel.admission().unwrap()(&empty), Ok(0));
    assert_eq!(kernel.plan(&empty, &(), &context), Ok(LaunchDecision::Skip));

    let flat = CopyArgs::new(core::ptr::null::<u32>(), core::ptr::null_mut(), 8193);
    let kernel = flat.kernel();
    assert_eq!(kernel.admission().unwrap()(&flat), Ok(8193));
    let planned = kernel.plan(&flat, &(), &context);
    assert_eq!(planned, context.linear(8193, 256, 4));
    assert!(matches!(planned, Ok(LaunchDecision::Run(plan)) if plan.work_items == 8193));
    let empty = CopyArgs::new(core::ptr::null::<u32>(), core::ptr::null_mut(), 0);
    assert_eq!(kernel.plan(&empty, &(), &context), Ok(LaunchDecision::Skip));

    // The strided entries count copied elements too; neither reads its axes.
    let inline = flat.with_inline(clumsy_compute::element::packet::Axes::<2, 4>::inline(
        &[8193],
        [&[2]],
        clumsy_compute::element::packet::Dividers::None,
    ));
    let kernel = inline.kernel();
    assert_eq!(kernel.admission().unwrap()(&inline), Ok(8193));
    assert_eq!(kernel.plan(&inline, &(), &context), context.linear(8193, 256, 4));
    let external = flat.with_strides(0x1000usize as *const u64, 1);
    let kernel = external.kernel();
    assert_eq!(kernel.admission().unwrap()(&external), Ok(8193));
    assert_eq!(kernel.plan(&external, &(), &context), context.linear(8193, 256, 4));
}
