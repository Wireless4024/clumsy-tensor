#![cfg(feature = "alloc")]
use clumsy_compute::{
    DynLayout,
    IeeeFloat,
    launch::{
        Backend,
        Gpu,
        LaunchContext,
    },
};
use clumsy_kernels_reduce::{
    PreparedReduce,
    arguments::{
        ExtremeEntry,
        ExtremeKernel,
        ExtremeWidth,
    },
};

trait Float: ExtremeKernel + IeeeFloat + PartialOrd + core::fmt::Debug {
    fn from_f64(value: f64) -> Self;
}
impl Float for f32 {
    fn from_f64(value: f64) -> Self {
        value as f32
    }
}
impl Float for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }
}
impl Float for clumsy_compute::BF16 {
    fn from_f64(value: f64) -> Self {
        Self::from_f32(value as f32)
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
        max_grid_dim: [i32::MAX as u32, 65535, 65535],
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
// Independent logical scan: no prepared metadata, kernel schedule or combiner.
fn reference<T: Float>(
    source: &[T],
    dims: &[usize],
    strides: &[usize],
    target: &[usize],
    maximum: bool,
) -> (Vec<T>, Vec<u32>) {
    let count = target.iter().product();
    let leading = dims.len() - target.len();
    let mut values = vec![if maximum { T::NEG_INFINITY } else { T::INFINITY }; count];
    let mut indices = vec![0; count];
    let mut selected = vec![false; count];
    let mut coordinates = vec![0; dims.len()];
    for flat in 0..dims.iter().product() {
        let mut remaining = flat;
        let mut physical = 0;
        for axis in (0..dims.len()).rev() {
            coordinates[axis] = remaining % dims[axis];
            remaining /= dims[axis];
            physical += coordinates[axis] * strides[axis];
        }
        let mut output = 0;
        let mut reduced = 0;
        for axis in 0..dims.len() {
            if axis >= leading && target[axis - leading] != 1 {
                output = output * dims[axis] + coordinates[axis];
            } else {
                reduced = reduced * dims[axis] + coordinates[axis];
            }
        }
        let value = source[physical];
        if !selected[output]
            || (!values[output].is_nan()
                && (value.is_nan()
                    || if maximum {
                        value > values[output]
                    } else {
                        value < values[output]
                    }))
        {
            values[output] = value;
            indices[output] = reduced as u32;
            selected[output] = true;
        }
    }
    (values, indices)
}
fn check<T: Float>(dims: &[usize], strides: &[usize], target: &[usize], origin: usize, replays: usize, edge: bool) {
    let layout = DynLayout::strided(dims, strides).unwrap();
    let len = if dims.contains(&0) {
        0
    } else {
        dims.iter().zip(strides).map(|(&d, &s)| (d - 1) * s).sum::<usize>() + 1
    };
    let mut input = vec![T::ZERO; origin + len];
    let recipe = PreparedReduce::new(&layout, target).unwrap();
    let count = recipe.output_layout().numel();
    for index in [false, true] {
        let plan = recipe.extreme_plan::<T>(Some(&gpu()), index).unwrap();
        let mut scratch = vec![u64::MAX; plan.scratch_bytes().div_ceil(8)];
        for maximum in [false, true] {
            let mut output = vec![T::ZERO; count];
            let mut indices = vec![u32::MAX; count];
            let pointer = if index {
                indices.as_mut_ptr().cast()
            } else {
                output.as_mut_ptr().cast()
            };
            let dispatch = plan.bind(
                input[origin..].as_ptr(),
                pointer,
                plan.metadata().as_ptr(),
                scratch.as_mut_ptr().cast(),
                maximum,
                true,
            );
            for replay in 0..replays {
                for (at, value) in input[origin..].iter_mut().enumerate() {
                    *value = T::from_f64(if edge {
                        match (at + replay * 7) % 31 {
                            0 => f64::NAN,
                            1 => f64::INFINITY,
                            2 => f64::NEG_INFINITY,
                            3 => -0.0,
                            4 => 0.0,
                            _ => (at % 13) as f64 - 6.0,
                        }
                    } else {
                        ((at * 19 + replay * 7) % 127) as f64 - 63.0
                    });
                }
                output.fill(T::from_f64(f64::NAN));
                indices.fill(u32::MAX);
                unsafe {
                    for (entry, args) in &dispatch {
                        entry.dispatch(*args);
                    }
                }
                let expected = reference(&input[origin..], dims, strides, target, maximum);
                if index {
                    assert_eq!(
                        indices, expected.1,
                        "{dims:?} {strides:?} -> {target:?}, origin {origin}, max {maximum}, replay {replay}"
                    );
                } else {
                    for (at, (&actual, &expected)) in output.iter().zip(&expected.0).enumerate() {
                        assert!(
                            actual == expected || (actual.is_nan() && expected.is_nan()),
                            "{dims:?} {strides:?} -> {target:?}, origin {origin}, max {maximum}, replay {replay}, output {at}: {actual:?} != {expected:?}"
                        );
                    }
                }
            }
        }
    }
}
fn edges<T: Float>() {
    for n in [1, 2, 3, 7, 16, 31, 32, 33, 65, 127, 128, 129, 257, 513] {
        for origin in [0, 1, 3] {
            check::<T>(&[3, n], &[n, 1], &[3, 1], origin, 1, true);
        }
    }
    // Y can own outputs (short columns) or input partitions; output vectors 1/2/4
    // are selected by the bound address, not the scalar or accumulator dtype.
    for origin in [0, 1, 2, 3] {
        check::<T>(&[17, 132], &[132, 1], &[1, 132], origin, 1, true);
    }
    for (dims, strides, target) in [
        (vec![3, 5, 7], vec![7, 21, 1], vec![1, 5, 1]),
        (vec![4, 5, 3], vec![1, 12, 4], vec![]),
        (vec![4, 5, 3], vec![0, 3, 1], vec![1, 5, 1]),
        (vec![2, 0, 7], vec![0, 7, 1], vec![2, 1, 7]),
        (vec![0, 7], vec![7, 1], vec![0, 1]),
        (vec![], vec![], vec![]),
    ] {
        check::<T>(&dims, &strides, &target, 1, 1, true);
    }
    check::<T>(&[1048579], &[1], &[], 1, 2, true);
    check::<T>(&[4096, 132], &[132, 1], &[1, 132], 0, 2, true);
}
#[test]
fn shared_extrema_edges_and_replay() {
    edges::<f32>();
    edges::<f64>();
}

fn matrix<T: Float>() {
    for rows in [16, 4096] {
        for strides in [[256, 1], [1, rows], [512, 2]] {
            for target in [&[][..], &[rows, 1][..], &[1, 256][..]] {
                check::<T>(&[rows, 256], &strides, target, 0, 1, false);
            }
        }
    }
}
#[test]
fn shared_extrema_144_case_layout_matrix() {
    matrix::<f32>();
    matrix::<f64>();
}

fn indexed_vectors<T: Float>() {
    // Physical order differs from logical reduction order, so these axes cannot
    // use the simple affine index scan. Logical positions 1 and 3 visit physical
    // offsets 16 and 8: a strict tie must retain 1 despite visiting 3 first.
    let layout = DynLayout::strided(&[2, 3, 8], &[8, 16, 1]).unwrap();
    let recipe = PreparedReduce::new(&layout, &[1, 1, 8]).unwrap();
    let plan = recipe.extreme_plan::<T>(Some(&gpu()), true).unwrap();
    let mut input = [T::ZERO; 48 + 5];
    let aligned = (0..4)
        .find(|&offset| (unsafe { input.as_ptr().add(offset) } as usize).is_multiple_of(4 * size_of::<T>()))
        .unwrap();
    for (offset, width) in [(0, ExtremeWidth::V4), (1, ExtremeWidth::V1), (2, ExtremeWidth::V2)] {
        let vector = width.elements();
        let origin = aligned + offset;
        for maximum in [false, true] {
            // Relaxed indices use unique, exactly representable finite extrema.
            // Strict indices also exercise ties and paired NaNs in logical order.
            for (strict, ties, nan) in [
                (false, false, false),
                (true, false, false),
                (true, true, false),
                (true, true, true),
            ] {
                let mut expected = [0u32; 8];
                for column in 0..8 {
                    let winner = if ties { 1 } else { column % 6 };
                    expected[column] = winner as u32;
                    for index in 0..6 {
                        let selected = index == winner || (ties && index == 3);
                        let value = if selected {
                            if nan {
                                f64::NAN
                            } else if maximum {
                                9.0
                            } else {
                                -9.0
                            }
                        } else {
                            0.0
                        };
                        input[origin + index / 3 * 8 + index % 3 * 16 + column] = T::from_f64(value);
                    }
                }
                let mut output = [u32::MAX; 10];
                let mut scratch = vec![u64::MAX; plan.scratch_bytes().div_ceil(8)];
                let dispatch = plan.bind(
                    input[origin..].as_ptr(),
                    output[1..].as_mut_ptr().cast(),
                    plan.metadata().as_ptr(),
                    scratch.as_mut_ptr().cast(),
                    maximum,
                    strict,
                );
                let entry = ExtremeEntry::Index { maximum, strict, width };
                assert_eq!(dispatch.first().0.name(), entry.kernel::<T>().name());
                assert_eq!(dispatch.first().1.output_vec, vector);
                assert_eq!(dispatch.first().1.reduced_rank, 2);
                assert!(dispatch.second().is_none());
                unsafe {
                    for (entry, args) in &dispatch {
                        entry.dispatch(*args);
                    }
                }
                assert_eq!(
                    &output[1..9],
                    &expected,
                    "vector {vector}, max {maximum}, strict {strict}, ties {ties}, NaN {nan}"
                );
                assert_eq!(output[0], u32::MAX);
                assert_eq!(output[9], u32::MAX);
            }
        }
    }
}
#[test]
fn shared_indexed_vectors_preserve_logical_ties_and_nans() {
    indexed_vectors::<f32>();
    indexed_vectors::<f64>();
    indexed_vectors::<clumsy_compute::BF16>();
}

#[test]
fn shared_bf16_extrema_use_value_and_index_entries() {
    for origin in 0..4 {
        check::<clumsy_compute::BF16>(&[2, 3, 8], &[8, 16, 1], &[1, 1, 8], origin, 1, true);
    }
    // Exercise a replay with multiple workgroups writing two-byte partials.
    check::<clumsy_compute::BF16>(&[1048579], &[1], &[], 1, 2, true);
}

#[test]
fn extrema_catalogue_names_cover_every_slot() {
    fn check<T: ExtremeKernel>(ty: &str) {
        let mut visited = [false; 22];
        let mut entry = |key: ExtremeEntry, stem: String| {
            assert_eq!(key.kernel::<T>().name(), format!("clumsy_extreme_{stem}_{ty}"));
            assert!(!core::mem::replace(&mut visited[key.slot()], true), "{key:?}");
        };
        for (maximum, op) in [(false, "min"), (true, "max")] {
            for (width, elements) in [(ExtremeWidth::V1, 1), (ExtremeWidth::V2, 2), (ExtremeWidth::V4, 4)] {
                entry(ExtremeEntry::Value { maximum, width }, format!("{op}_v{elements}"));
                for (strict, suffix) in [(false, ""), (true, "_strict")] {
                    entry(
                        ExtremeEntry::Index { maximum, strict, width },
                        format!("arg{op}{suffix}_v{elements}"),
                    );
                }
            }
            for (strict, suffix) in [(false, ""), (true, "_strict")] {
                entry(
                    ExtremeEntry::SimpleIndex { maximum, strict },
                    format!("arg{op}_simple{suffix}"),
                );
            }
        }
        assert!(visited.into_iter().all(|seen| seen));
    }
    check::<f32>("f32");
    check::<f64>("f64");
    check::<clumsy_compute::BF16>("bf16");
}

#[test]
fn extrema_geometry_and_scalar_scratch() {
    for (rows, target, workgroup_size, parts, width) in [
        (16, vec![1, 256], [32, 4], 1, ExtremeWidth::V4),
        (4096, vec![1, 256], [32, 4], 64, ExtremeWidth::V4),
        (16, vec![], [512, 1], 1, ExtremeWidth::V1),
        (4096, vec![], [512, 1], 128, ExtremeWidth::V1),
    ] {
        let prepared = PreparedReduce::new(&DynLayout::contiguous(&[rows, 256]).unwrap(), &target).unwrap();
        let value = prepared.extreme_plan::<f32>(Some(&gpu()), false).unwrap();
        let index = prepared.extreme_plan::<f32>(Some(&gpu()), true).unwrap();
        let args = value.bind(
            core::ptr::null(),
            core::ptr::null_mut(),
            value.metadata().as_ptr(),
            core::ptr::null_mut(),
            false,
            true,
        );
        let packet = args.second().map_or(args.first().1, |(_, a)| *a);
        assert_eq!([packet.workgroup_size_x, packet.workgroup_size_y], workgroup_size);
        assert_eq!(packet.parts, parts);
        assert_eq!(packet.output_vec, width.elements());
        assert_eq!(
            args.first().0.name(),
            ExtremeEntry::Value { maximum: false, width }.kernel::<f32>().name()
        );
        assert_eq!(args.first().1.final_pass, 0);
        assert_eq!(args.second().map(|(_, a)| a.final_pass), (parts > 1).then_some(1));
        let indexed = index.bind(
            core::ptr::null(),
            core::ptr::null_mut(),
            index.metadata().as_ptr(),
            core::ptr::null_mut(),
            false,
            true,
        );
        let indexed_packet = indexed.second().map_or(indexed.first().1, |(_, a)| *a);
        if target.is_empty() && parts > 1 {
            assert_eq!(
                indexed.first().0.name(),
                ExtremeEntry::Index {
                    maximum: false,
                    strict: true,
                    width: ExtremeWidth::V1
                }
                .kernel::<f32>()
                .name()
            );
            // A scalar result needs just one accumulator per part, with no counter.
            assert_eq!(value.scratch_bytes(), parts as usize * size_of::<f32>());
            assert_eq!(index.scratch_bytes(), parts as usize * size_of::<(u64, f32)>());
        } else {
            assert_eq!(
                indexed.first().0.name(),
                ExtremeEntry::SimpleIndex {
                    maximum: false,
                    strict: true
                }
                .kernel::<f32>()
                .name()
            );
            assert_eq!(index.scratch_bytes(), 0);
            assert_eq!(indexed_packet.groups, prepared.output_layout().numel() as u32);
            assert!(indexed.second().is_none());
        }
    }
}

#[test]
fn simple_arg_extrema_stay_inside_the_axis_work_item_limit() {
    let function = clumsy_compute::launch::KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 32,
        static_shared_bytes: 0,
        local_bytes: 0,
        max_dynamic_shared_bytes: 49152,
    };
    // One 1024-work-item workgroup per output: 2^22 outputs are one work item more than
    // HIP counts on an axis (grid times workgroup in 32 bits), so HIP keeps the
    // general geometry there.
    let prepared = PreparedReduce::new(&DynLayout::contiguous(&[1 << 22, 513]).unwrap(), &[1 << 22, 1]).unwrap();
    for (backend, simple) in [(Backend::Cuda, true), (Backend::Hip, false)] {
        let gpu = Gpu { backend, ..gpu() };
        let plan = prepared.extreme_plan::<f32>(Some(&gpu), true).unwrap();
        let bound = plan.bind(
            core::ptr::null(),
            core::ptr::null_mut(),
            plan.metadata().as_ptr(),
            core::ptr::null_mut(),
            false,
            true,
        );
        let simple_name = ExtremeEntry::SimpleIndex {
            maximum: false,
            strict: true,
        }
        .kernel::<f32>()
        .name();
        assert_eq!(bound.first().0.name() == simple_name, simple, "{backend:?}");
        bound
            .first()
            .0
            .plan(
                &bound.first().1,
                &(),
                &LaunchContext {
                    gpu: &gpu,
                    function: &function,
                },
            )
            .unwrap();
    }
}
