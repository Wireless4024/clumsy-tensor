#[test]
fn softmax_executes_shared_phases_on_cpu() {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_reduce::arguments::{
        RowArgs,
        RowKernel,
    };
    macro_rules! check {
        ($ty:ty,$atol:expr,$rtol:expr) => {{
            for cols in [
                0usize, 1, 2, 3, 16, 31, 32, 33, 64, 127, 128, 129, 256, 511, 512, 513, 1024, 1025, 2048, 2049, 4096,
                4097, 8192, 9216, 9217, 16384, 16385,
            ] {
                for rows in [0usize, 1, 3, 9] {
                    for (origin, out_origin) in [(0usize, 0usize), (1, 1), (0, 1)] {
                        let len = rows * cols;
                        let guard = 37 as $ty;
                        let source = (0..len + 2)
                            .map(|i| ((i * 17 % 97) as f64 / 6. - 8.) as $ty)
                            .collect::<Vec<_>>();
                        let mut output = vec![guard; len + 2];
                        unsafe {
                            <$ty>::softmax(cols).dispatch(RowArgs {
                                source: Global::new(source.as_ptr().add(origin)),
                                output: Global::new_mut(output.as_mut_ptr().add(out_origin)),
                                rows: rows as u64,
                                cols: cols as u64,
                            });
                        }
                        for row in 0..rows {
                            if cols != 0 {
                                let values = &source[origin + row * cols..origin + (row + 1) * cols];
                                let maximum = values.iter().copied().fold(<$ty>::NEG_INFINITY, <$ty>::max) as f64;
                                let sum = values.iter().map(|&x| (x as f64 - maximum).exp()).sum::<f64>();
                                for col in 0..cols {
                                    let expected = (values[col] as f64 - maximum).exp() / sum;
                                    let actual = output[out_origin + row * cols + col] as f64;
                                    assert!(
                                        (actual - expected).abs() <= $atol + $rtol * expected.abs(),
                                        "{} {rows}x{cols} origin={origin} [{row},{col}]: {actual} != {expected}",
                                        stringify!($ty)
                                    );
                                }
                            }
                        }
                        assert!(
                            output[..out_origin]
                                .iter()
                                .chain(&output[out_origin + len..])
                                .all(|&x| x == guard)
                        );
                    }
                }
            }
            for values in [
                [<$ty>::NEG_INFINITY; 3],
                [0., <$ty>::INFINITY, 1.],
                [0., <$ty>::NAN, 1.],
            ] {
                let mut output = [0. as $ty; 3];
                unsafe {
                    <$ty>::softmax(3).dispatch(RowArgs {
                        source: Global::new(values.as_ptr()),
                        output: Global::new_mut(output.as_mut_ptr()),
                        rows: 1,
                        cols: 3,
                    });
                }
                assert!(output.iter().all(|x| x.is_nan()));
            }
        }};
    }
    check!(f32, 1e-7, 1e-5);
    check!(f64, 1e-12, 1e-12);
    assert_ne!(f32::softmax(2048).name(), f32::SOFTMAX.name());
    assert_eq!(f32::softmax(2049).name(), f32::SOFTMAX_REG[0].name());
    assert_ne!(f64::softmax(1024).name(), f64::SOFTMAX.name());
    assert_eq!(f64::softmax(1025).name(), f64::SOFTMAX_REG[0].name());
    assert_eq!(f32::softmax(9217).name(), f32::SOFTMAX.name());
    assert_eq!(f64::softmax(9217).name(), f64::SOFTMAX.name());
}

#[test]
fn softmax_selection_matches_the_positional_rule() {
    use clumsy_kernels_reduce::arguments::RowKernel;

    fn check<T: RowKernel>(persistent_limit: usize) {
        for cols in (0..=10 * 1024).chain([usize::MAX]) {
            let expected = if cols != 0 && cols <= persistent_limit {
                T::SOFTMAX_SUBGROUP[cols.next_power_of_two().ilog2() as usize]
            } else if cols > persistent_limit && cols <= 9 * 1024 {
                T::SOFTMAX_REG[cols.div_ceil(1024) - persistent_limit / 1024 - 1]
            } else {
                T::SOFTMAX
            };
            assert_eq!(
                T::softmax(cols).name(),
                expected.name(),
                "{} cols={cols}",
                core::any::type_name::<T>()
            );
        }
    }

    check::<f32>(2048);
    check::<f64>(1024);
}

#[test]
fn layernorm_workgroup_entries_execute_on_cpu() {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_reduce::{
        arguments::NormArgs,
        rows::layernorm_as,
    };
    macro_rules! check {
        ($ty:ty,$tolerance:expr) => {{
            for cols in [1usize, 4, 32, 33, 128, 129, 512, 513, 8192] {
                for origin in [0usize, 1] {
                    let rows = 3;
                    let len = rows * cols;
                    let guard = 37 as $ty;
                    let source = (0..len + 4)
                        .map(|i| ((i % 29) as f64 / 17. - 0.8) as $ty)
                        .collect::<Vec<_>>();
                    let weight = (0..cols + 4)
                        .map(|i| (0.7 + (i % 7) as f64 / 13.) as $ty)
                        .collect::<Vec<_>>();
                    let bias = (0..cols + 4)
                        .map(|i| ((i % 5) as f64 / 19. - 0.2) as $ty)
                        .collect::<Vec<_>>();
                    let mut output = vec![guard; len + 4];
                    let mut stats = vec![<$ty>::NAN; rows * 2];
                    assert!(
                        [
                            source.as_ptr() as usize,
                            weight.as_ptr() as usize,
                            bias.as_ptr() as usize,
                            output.as_ptr() as usize
                        ]
                        .iter()
                        .all(|p| p % 16 == 0)
                    );
                    let recipe = clumsy_kernels_reduce::LayerNormPlan::new(rows, cols).unwrap();
                    let passes = unsafe {
                        recipe.bind(
                            source.as_ptr().add(origin),
                            weight.as_ptr().add(origin),
                            bias.as_ptr().add(origin),
                            output.as_mut_ptr().add(origin),
                            stats.as_mut_ptr(),
                            1e-5,
                        )
                    };
                    let args = &passes.first().1;
                    for _ in 0..2 {
                        stats.fill(<$ty>::NAN);
                        output.fill(guard);
                        unsafe {
                            for (entry, packet) in &passes {
                                entry.dispatch(*packet);
                            }
                        }
                        {
                            let mut ordinary = vec![guard; len + 4];
                            unsafe {
                                layernorm_as(&NormArgs {
                                    source: args.source,
                                    weight: args.weight,
                                    bias: args.bias,
                                    output: Global::new_mut(ordinary.as_mut_ptr().add(origin)),
                                    rows: args.rows,
                                    cols: args.cols,
                                    eps: args.eps,
                                });
                            }
                            assert_eq!(ordinary, output, "the host evaluator must match the bound passes");
                        }
                        for row in 0..rows {
                            let values = &source[origin + row * cols..origin + (row + 1) * cols];
                            let mean = values.iter().map(|&x| x as f64).sum::<f64>() / cols as f64;
                            let variance = values.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / cols as f64;
                            let inverse = 1. / (variance + args.eps as f64).sqrt();
                            assert!((stats[row] as f64 - mean).abs() <= $tolerance * (1. + mean.abs()));
                            assert!((stats[rows + row] as f64 - inverse).abs() <= $tolerance * (1. + inverse.abs()));
                            for col in 0..cols {
                                let expected = (values[col] as f64 - mean) * inverse * weight[origin + col] as f64
                                    + bias[origin + col] as f64;
                                let actual = output[origin + row * cols + col] as f64;
                                assert!(
                                    (actual - expected).abs() <= $tolerance * (1. + expected.abs()),
                                    "{} {rows}x{cols} origin={origin} [{row},{col}]: {actual} != {expected}",
                                    stringify!($ty)
                                );
                            }
                        }
                        assert!(
                            output[..origin]
                                .iter()
                                .chain(&output[origin + len..])
                                .all(|&x| x == guard)
                        );
                    }
                }
            }
        }};
    }
    check!(f32, 2e-6);
    check!(f64, 2e-12);
}

/// A vector workgroup's worker count decides how a row whose mean dwarfs its
/// deviation rounds. The CPU oracle uses the same partition as the vector entry.
#[test]
fn layernorm_merges_vector_rows_in_the_shared_order() {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_reduce::{
        LayerNormPlan,
        arguments::NormArgs,
        rows::layernorm_as,
    };
    const COLS: usize = 1024;
    #[repr(C, align(16))]
    struct Aligned([f32; COLS + 4]);
    // The mean is about 65,000 standard deviations from zero.
    let source = Aligned(core::array::from_fn(|i| 10000. + ((COLS + i) % 17) as f32 / 32.));
    let weight = Aligned(core::array::from_fn(|i| 0.75 + (i % 7) as f32 / 16.));
    let bias = Aligned(core::array::from_fn(|i| -0.25 + (i % 5) as f32 / 16.));
    let run = |origin: usize, planned: bool| {
        let mut output = Aligned([0.; COLS + 4]);
        // SAFETY: every operand holds `COLS` elements past `origin`, and the output is a
        // separate allocation.
        unsafe {
            let args = NormArgs {
                source: Global::new(source.0.as_ptr().add(origin)),
                weight: Global::new(weight.0.as_ptr().add(origin)),
                bias: Global::new(bias.0.as_ptr().add(origin)),
                output: Global::new_mut(output.0.as_mut_ptr().add(origin)),
                rows: 1,
                cols: COLS as u64,
                eps: 1e-6,
            };
            if planned {
                let mut stats = [f32::NAN; 2];
                for (entry, packet) in LayerNormPlan::new(1, COLS).unwrap().bind(
                    source.0.as_ptr().add(origin),
                    weight.0.as_ptr().add(origin),
                    bias.0.as_ptr().add(origin),
                    output.0.as_mut_ptr().add(origin),
                    stats.as_mut_ptr(),
                    args.eps,
                ) {
                    entry.dispatch(packet);
                }
            } else {
                layernorm_as(&args);
            }
        }
        output.0[origin..origin + COLS].to_vec()
    };
    // Aligned operands take the shared 128-worker partition.
    let vector = run(0, true);
    assert_eq!(vector[0], -0.863_734_5);
    assert_eq!(run(0, false), vector);
    // Operands off the 16-byte boundary take the scalar entries, which launch one workgroup size everywhere.
    assert_eq!(run(1, false), run(1, true));
}

#[test]
fn rmsnorm_workgroup_executes_on_cpu() {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_reduce::arguments::{
        NormArgs,
        RowKernel,
    };
    macro_rules! check {
        ($ty:ty,$widths:expr,$tolerance:expr) => {{
            for (rows, cols) in [1usize, 17]
                .into_iter()
                .flat_map(|rows| $widths.into_iter().map(move |cols| (rows, cols)))
            {
                for offset in 0..4 {
                    let (source_origin, weight_origin, output_origin) =
                        ((offset == 1) as usize, (offset == 2) as usize, (offset == 3) as usize);
                    let len = rows * cols;
                    let guard = 37 as $ty;
                    let source = (0..len + 4)
                        .map(|i| ((i % 29) as f64 / 17. - 0.8) as $ty)
                        .collect::<Vec<_>>();
                    let weight = (0..cols + 4)
                        .map(|i| (0.7 + (i % 7) as f64 / 13.) as $ty)
                        .collect::<Vec<_>>();
                    let mut output = vec![guard; len + 4];
                    assert!(
                        [
                            source.as_ptr() as usize,
                            weight.as_ptr() as usize,
                            output.as_ptr() as usize
                        ]
                        .iter()
                        .all(|p| p % 16 == 0)
                    );
                    unsafe {
                        <$ty>::RMSNORM.dispatch(NormArgs {
                            source: Global::new(source.as_ptr().add(source_origin)),
                            weight: Global::new(weight.as_ptr().add(weight_origin)),
                            bias: Global::new(core::ptr::null()),
                            output: Global::new_mut(output.as_mut_ptr().add(output_origin)),
                            rows: rows as u64,
                            cols: cols as u64,
                            eps: 1e-6,
                        });
                    }
                    for row in 0..rows {
                        let values = &source[source_origin + row * cols..source_origin + (row + 1) * cols];
                        let squares = values.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
                        let inverse = 1. / (squares / cols as f64 + (1e-6 as $ty) as f64).sqrt();
                        for col in 0..cols {
                            let expected = (values[col] as f64 * inverse) * weight[weight_origin + col] as f64;
                            let actual = output[output_origin + row * cols + col] as f64;
                            assert!(
                                (actual - expected).abs() <= $tolerance * (1. + expected.abs()),
                                "{} {rows}x{cols} offset={offset} [{row},{col}]: {actual} != {expected}",
                                stringify!($ty)
                            );
                        }
                    }
                    assert!(
                        output[..output_origin]
                            .iter()
                            .chain(&output[output_origin + len..])
                            .all(|&x| x == guard)
                    );
                }
            }
        }};
    }
    check!(
        f32,
        [0usize, 1, 2, 3, 16, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 256],
        1e-6
    );
    check!(f64, [8191usize, 8192, 8193, 16384], 1e-12);
}

/// The workgroup entry's packet has no bias; its values are the row entry's bit
/// for bit, and its metadata predicate takes workgroup rows only.
#[test]
fn rmsnorm_workgroup_entry_is_the_row_entry_over_workgroup_rows() {
    use clumsy_compute::{
        BF16,
        memory::Global,
    };
    use clumsy_kernels_reduce::{
        arguments::{
            NormArgs,
            RmsNormArgs,
        },
        exports::{
            clumsy_rmsnorm_bf16,
            clumsy_rmsnorm_bf16_workgroup,
        },
    };
    let admit = clumsy_rmsnorm_bf16_workgroup::TYPED
        .admission()
        .expect("the workgroup_output entry has a metadata predicate");
    let extent = |rows: u64, cols: u64| RmsNormArgs::<BF16, f32> {
        source: Global::new(core::ptr::null()),
        weight: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        rows,
        cols,
        eps: 1e-6,
    };
    // One workgroup of 256 invocations for each row.
    assert_eq!(admit(&extent(3, 128)), Ok(3 * 256));
    assert_eq!(admit(&extent((1 << 24) - 1, 128)), Ok(((1 << 24) - 1) * 256));
    // No rows, rows under the workgroup form's width, and values a 32-bit index
    // cannot reach or a 64-bit count cannot hold.
    for (rows, cols) in [(0, 128), (3, 0), (3, 127), (1 << 24, 128), (u64::MAX, 128)] {
        assert!(admit(&extent(rows, cols)).is_err(), "{rows}x{cols}");
    }
    for (rows, cols) in [(1usize, 128usize), (5, 131), (3, 1030), (2, 4099)] {
        let source = (0..rows * cols)
            .map(|i| BF16::from_f32((i % 29) as f32 / 17. - 0.8))
            .collect::<Vec<_>>();
        let weight = (0..cols)
            .map(|i| BF16::from_f32(0.7 + (i % 7) as f32 / 13.))
            .collect::<Vec<_>>();
        let guard = BF16::from_f32(37.);
        let (mut row, mut workgroup_output) = (vec![guard; rows * cols], vec![guard; rows * cols + 2]);
        unsafe {
            clumsy_rmsnorm_bf16::TYPED.dispatch(NormArgs {
                source: Global::new(source.as_ptr()),
                weight: Global::new(weight.as_ptr()),
                bias: Global::new(core::ptr::null()),
                output: Global::new_mut(row.as_mut_ptr()),
                rows: rows as u64,
                cols: cols as u64,
                eps: 1e-6,
            });
            clumsy_rmsnorm_bf16_workgroup::TYPED.dispatch(RmsNormArgs {
                source: Global::new(source.as_ptr()),
                weight: Global::new(weight.as_ptr()),
                output: Global::new_mut(workgroup_output.as_mut_ptr().add(1)),
                rows: rows as u64,
                cols: cols as u64,
                eps: 1e-6,
            });
        }
        let bits = |values: &[BF16]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        assert!(
            row.iter().all(|value| value.to_bits() != guard.to_bits()),
            "{rows}x{cols}"
        );
        assert_eq!(bits(&workgroup_output[1..=rows * cols]), bits(&row), "{rows}x{cols}");
        assert_eq!(
            [
                workgroup_output[0].to_bits(),
                workgroup_output[rows * cols + 1].to_bits()
            ],
            [guard.to_bits(); 2]
        );
    }
}

#[test]
fn rmsnorm_unit_offset_keeps_the_product_in_f32() {
    use clumsy_compute::{
        BF16,
        memory::Global,
    };
    use clumsy_kernels_reduce::{
        arguments::RmsNormArgs,
        exports::clumsy_rmsnorm_unit_offset_bf16_workgroup,
    };
    const COLS: usize = 131;
    // Exact square sum: 130 ones and a four. Neither the normalized value
    // nor the unit-offset weight should be rounded to BF16 before scaling.
    let mut source = [BF16::from_f32(1.); COLS];
    source[0] = BF16::from_f32(-2.);
    let weight = core::array::from_fn::<_, COLS, _>(|i| BF16::from_f32(i as f32 / 257. - 0.25));
    let mut output = [BF16::NAN; COLS];
    // SAFETY: one full workgroup row and a disjoint output of the same length.
    unsafe {
        clumsy_rmsnorm_unit_offset_bf16_workgroup::TYPED.dispatch(RmsNormArgs {
            source: Global::new(source.as_ptr()),
            weight: Global::new(weight.as_ptr()),
            output: Global::new_mut(output.as_mut_ptr()),
            rows: 1,
            cols: COLS as u64,
            eps: 1e-6,
        });
    }
    let inverse = (134. / COLS as f32 + 1e-6).sqrt().recip();
    for i in 0..COLS {
        let expected = BF16::from_f32(source[i].to_f32() * inverse * (weight[i].to_f32() + 1.));
        assert_eq!(output[i].to_bits(), expected.to_bits(), "column {i}");
    }
}

#[test]
fn native_workgroup_rows_share_admission_on_cuda_and_hip() {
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
    use clumsy_kernels_reduce::{
        arguments::{
            NormArgs,
            RowKernel,
        },
        cross_entropy::{
            CrossEntropyArgs,
            CrossEntropyKernel,
        },
    };
    let function = KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 32,
        static_shared_bytes: 256,
        local_bytes: 0,
        max_dynamic_shared_bytes: 64,
    };
    for (backend, subgroup_size) in [(Backend::Cuda, 32), (Backend::Hip, 32), (Backend::Hip, 64)] {
        let gpu = Gpu {
            backend,
            compute_capability: (8, 9),
            compute_unit_count: 4,
            multiprocessor_count: 4,
            subgroup_size,
            max_work_items_per_workgroup: 1024,
            max_workgroup_size: [1024, 1024, 64],
            max_grid_dim: [65535, 65535, 65535],
            max_work_items_per_multiprocessor: 2048,
            max_workgroups_per_multiprocessor: 16,
            registers_per_workgroup: 65536,
            registers_per_multiprocessor: 65536,
            shared_bytes_per_multiprocessor: 65536,
            shared_bytes_per_workgroup: 65536,
            shared_bytes_per_workgroup_optin: 65536,
            l2_bytes: 0,
        };
        for width in [0, 16, 48] {
            let unsupported = Gpu {
                subgroup_size: width,
                ..gpu
            };
            let context = LaunchContext {
                gpu: &unsupported,
                function: &function,
            };
            for (rows, cols) in [(3, 32), (3, 33), (0, 32), (0, 33), (3, 0)] {
                let recipe = clumsy_kernels_reduce::LayerNormPlan::new(rows, cols).unwrap();
                let passes = recipe.bind::<f32>(
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    1e-6,
                );
                for (entry, args) in core::iter::once(passes.first()).chain(passes.second()) {
                    let decision = entry.plan(args, &(), &context);
                    if rows == 0 || cols == 0 {
                        assert_eq!(decision, Ok(LaunchDecision::Skip));
                    } else {
                        assert!(matches!(decision, Err(LaunchError::InvalidGeometry(_))));
                    }
                }
            }
        }
        {
            use clumsy_kernels_reduce::arguments::RowArgs;
            let mut bounded = gpu;
            bounded.max_grid_dim = [2, 3, 2];
            for (cols, rows_per_workgroup, workgroup_size) in
                [(1025, 128 / subgroup_size, 128), (4096, 1, 1024), (16384, 1, 1024)]
            {
                let kernel = f32::softmax(cols as usize);
                for groups in [1u64, 2, 3, 6, 7, 12, 13] {
                    let args = RowArgs::<f32> {
                        source: Global::new(core::ptr::null()),
                        output: Global::new_mut(core::ptr::null_mut()),
                        rows: (groups - 1) * u64::from(rows_per_workgroup) + 1,
                        cols,
                    };
                    let decision = kernel.plan(
                        &args,
                        &(),
                        &LaunchContext {
                            gpu: &bounded,
                            function: &function,
                        },
                    );
                    if groups > 12 {
                        assert!(decision.is_err());
                        continue;
                    }
                    let LaunchDecision::Run(plan) = decision.unwrap() else {
                        panic!("nonempty softmax")
                    };
                    let x = groups.min(2);
                    let y = groups.div_ceil(x).min(3);
                    let z = groups.div_ceil(x * y);
                    assert_eq!(plan.config.workgroup_count, [x as u32, y as u32, z as u32]);
                    assert_eq!(plan.config.workgroup_size, [workgroup_size, 1, 1]);
                    assert_eq!(plan.work_items, args.rows);
                }
                let mut args = RowArgs::<f32> {
                    source: Global::new(core::ptr::null()),
                    output: Global::new_mut(core::ptr::null_mut()),
                    rows: 1,
                    cols,
                };
                let mut limited = function;
                limited.max_work_items_per_workgroup = workgroup_size - 1;
                assert!(
                    kernel
                        .plan(
                            &args,
                            &(),
                            &LaunchContext {
                                gpu: &bounded,
                                function: &limited
                            }
                        )
                        .is_err()
                );
                args.rows = 0;
                assert_eq!(
                    kernel
                        .plan(
                            &args,
                            &(),
                            &LaunchContext {
                                gpu: &bounded,
                                function: &limited
                            }
                        )
                        .unwrap(),
                    LaunchDecision::Skip
                );
                args.rows = 1;
                args.cols = 0;
                assert_eq!(
                    kernel
                        .plan(
                            &args,
                            &(),
                            &LaunchContext {
                                gpu: &bounded,
                                function: &limited
                            }
                        )
                        .unwrap(),
                    LaunchDecision::Skip
                );
            }
            let oversized = RowArgs::<f64> {
                source: Global::new(core::ptr::null()),
                output: Global::new_mut(core::ptr::null_mut()),
                rows: 1,
                cols: 2049,
            };
            assert!(
                f64::SOFTMAX_REG[0]
                    .plan(
                        &oversized,
                        &(),
                        &LaunchContext {
                            gpu: &gpu,
                            function: &function
                        }
                    )
                    .is_err()
            );
            // HIP counts an axis's work items, grid times workgroup, in 32 bits, so it
            // reaches the X limit sooner. Softmax then spills onto Y, and a
            // grid-stride row plan clamps there.
            let mut wide = gpu;
            wide.max_grid_dim = [i32::MAX as u32; 3];
            let limit = |workgroup_size: u32| {
                if backend == Backend::Hip {
                    u32::MAX / workgroup_size
                } else {
                    i32::MAX as u32
                }
            };
            let spilled = RowArgs::<f32> {
                source: Global::new(core::ptr::null()),
                output: Global::new_mut(core::ptr::null_mut()),
                rows: u64::from(limit(128)) * u64::from(128 / subgroup_size) + 1,
                cols: 1025,
            };
            let LaunchDecision::Run(plan) = f32::softmax(1025)
                .plan(
                    &spilled,
                    &(),
                    &LaunchContext {
                        gpu: &wide,
                        function: &function,
                    },
                )
                .unwrap()
            else {
                panic!("nonempty softmax")
            };
            assert_eq!(
                (plan.config.workgroup_count, plan.config.workgroup_size),
                ([limit(128), 2, 1], [128, 1, 1])
            );
            let many = CrossEntropyArgs::<f32, i64> {
                logits: Global::new(core::ptr::null()),
                labels: Global::new(core::ptr::null()),
                grad: Global::new(core::ptr::null()),
                output: Global::new_mut(core::ptr::null_mut()),
                rows: 1 << 40,
                cols: 4096,
            };
            let LaunchDecision::Run(plan) = <f32 as CrossEntropyKernel<i64>>::FORWARD
                .plan(
                    &many,
                    &(),
                    &LaunchContext {
                        gpu: &wide,
                        function: &function,
                    },
                )
                .unwrap()
            else {
                panic!("nonempty cross-entropy")
            };
            assert_eq!(
                (plan.config.workgroup_count, plan.config.workgroup_size),
                ([limit(256), 1, 1], [256, 1, 1])
            );
        }
        macro_rules! check {
            ($ty:ty,$rms_cases:expr) => {{
                for (cols, requested_size) in $rms_cases {
                    let args = NormArgs::<$ty> {
                        source: Global::new(core::ptr::null()),
                        weight: Global::new(core::ptr::null()),
                        bias: Global::new(core::ptr::null()),
                        output: Global::new_mut(core::ptr::null_mut()),
                        rows: 3,
                        cols,
                        eps: 1e-6,
                    };
                    let ordinary = clumsy_kernels_reduce::rows::norm_plan(
                        &args,
                        &(),
                        &LaunchContext {
                            gpu: &gpu,
                            function: &function,
                        },
                    )
                    .unwrap();
                    let decision = <$ty>::RMSNORM
                        .plan(
                            &args,
                            &(),
                            &LaunchContext {
                                gpu: &gpu,
                                function: &function,
                            },
                        )
                        .unwrap();
                    if let Some(workgroup_size) = requested_size {
                        let LaunchDecision::Run(plan) = decision else {
                            panic!("nonempty RMSNorm")
                        };
                        let workgroup_size = workgroup_size.max(subgroup_size);
                        assert_eq!(
                            (plan.config.workgroup_count, plan.config.workgroup_size),
                            ([3, 1, 1], [workgroup_size, 1, 1])
                        );
                        assert_eq!(plan.work_items, args.rows);
                        let mut limited = function;
                        limited.max_work_items_per_workgroup = workgroup_size;
                        assert_eq!(
                            <$ty>::RMSNORM
                                .plan(
                                    &args,
                                    &(),
                                    &LaunchContext {
                                        gpu: &gpu,
                                        function: &limited
                                    }
                                )
                                .unwrap(),
                            decision
                        );
                        limited.max_work_items_per_workgroup -= 1;
                        assert!(
                            <$ty>::RMSNORM
                                .plan(
                                    &args,
                                    &(),
                                    &LaunchContext {
                                        gpu: &gpu,
                                        function: &limited
                                    }
                                )
                                .is_err()
                        );
                        let empty = NormArgs { rows: 0, ..args };
                        assert_eq!(
                            <$ty>::RMSNORM
                                .plan(
                                    &empty,
                                    &(),
                                    &LaunchContext {
                                        gpu: &gpu,
                                        function: &limited
                                    }
                                )
                                .unwrap(),
                            LaunchDecision::Skip
                        );
                    } else {
                        assert_eq!(decision, ordinary);
                    }
                }
                for cols in [4095, 4096, 4097] {
                    let args = CrossEntropyArgs::<$ty, i64> {
                        logits: Global::new(core::ptr::null()),
                        labels: Global::new(core::ptr::null()),
                        grad: Global::new(core::ptr::null()),
                        output: Global::new_mut(core::ptr::null_mut()),
                        rows: 3,
                        cols,
                    };
                    let decision = <$ty as CrossEntropyKernel<i64>>::FORWARD
                        .plan(
                            &args,
                            &(),
                            &LaunchContext {
                                gpu: &gpu,
                                function: &function,
                            },
                        )
                        .unwrap();
                    if cols < 4096 {
                        assert_eq!(
                            decision,
                            clumsy_kernels_reduce::cross_entropy::backward_plan(
                                &args,
                                &(),
                                &LaunchContext {
                                    gpu: &gpu,
                                    function: &function
                                }
                            )
                            .unwrap()
                        );
                    } else {
                        let LaunchDecision::Run(plan) = decision else {
                            panic!("nonempty cross-entropy")
                        };
                        let workgroup_size = if size_of::<$ty>() == 4 && cols > 4096 {
                            1024
                        } else {
                            256
                        };
                        assert_eq!(
                            (plan.config.workgroup_count, plan.config.workgroup_size),
                            ([3, 1, 1], [workgroup_size, 1, 1])
                        );
                    }
                }
                for cols in [32, 33, 1 << 24, (1 << 24) + 4] {
                    let recipe = clumsy_kernels_reduce::LayerNormPlan::new(3, cols).unwrap();
                    assert_eq!(recipe.scratch_len(), 6);
                    for unaligned in 0..=4 {
                        let mut addresses = [16usize; 4];
                        if unaligned < 4 {
                            addresses[unaligned] += size_of::<$ty>();
                        }
                        let passes = recipe.bind::<$ty>(
                            addresses[0] as *const $ty,
                            addresses[1] as *const $ty,
                            addresses[2] as *const $ty,
                            addresses[3] as *mut $ty,
                            64 as *mut $ty,
                            1e-6,
                        );
                        let first = passes.first();
                        let second = passes.second();
                        let vector = size_of::<$ty>() == 4 && cols % 4 == 0 && unaligned == 4;
                        let LaunchDecision::Run(plan) = first
                            .0
                            .plan(
                                &first.1,
                                &(),
                                &LaunchContext {
                                    gpu: &gpu,
                                    function: &function,
                                },
                            )
                            .unwrap()
                        else {
                            panic!("nonempty LayerNorm")
                        };
                        assert_eq!(plan.config.workgroup_count, [3, 1, 1]);
                        if vector {
                            assert_eq!(first.0.name(), "clumsy_layernorm_vector_f32");
                            assert!(second.is_none());
                            let workgroup_size = 128;
                            assert_eq!(
                                plan.config.workgroup_size,
                                [subgroup_size, workgroup_size / subgroup_size, 1]
                            );
                            assert_eq!(
                                plan.config.dynamic_shared_bytes,
                                ((workgroup_size / subgroup_size) * 3 / 2 * 4) as usize
                            );
                        } else {
                            assert_eq!(first.0.name(), <$ty>::LAYERNORM_MOMENTS.name());
                            assert_eq!(plan.config.workgroup_size, [512, 1, 1]);
                            let (entry, args) = second.unwrap();
                            assert_eq!(entry.name(), <$ty>::LAYERNORM_AFFINE.name());
                            let LaunchDecision::Run(plan) = entry
                                .plan(
                                    args,
                                    &(),
                                    &LaunchContext {
                                        gpu: &gpu,
                                        function: &function,
                                    },
                                )
                                .unwrap()
                            else {
                                panic!("nonempty affine")
                            };
                            assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
                        }
                    }
                }
            }};
        }
        let f32_rms_cases = [
            (127, None),
            (128, Some(32u32)),
            (129, Some(32)),
            (511, Some(64)),
            (512, Some(128)),
        ];
        check!(f32, f32_rms_cases);
        check!(f64, [(8191, None), (8192, Some(256u32)), (8193, Some(256))]);
        // RMS admission follows the accumulator width, including narrow storage.
        for (cols, _) in f32_rms_cases {
            let args = NormArgs::<f32> {
                source: Global::new(core::ptr::null()),
                weight: Global::new(core::ptr::null()),
                bias: Global::new(core::ptr::null()),
                output: Global::new_mut(core::ptr::null_mut()),
                rows: 3,
                cols,
                eps: 1e-6,
            };
            let narrow = NormArgs::<clumsy_compute::BF16, f32> {
                source: Global::new(core::ptr::null()),
                weight: Global::new(core::ptr::null()),
                bias: Global::new(core::ptr::null()),
                output: Global::new_mut(core::ptr::null_mut()),
                rows: args.rows,
                cols,
                eps: args.eps,
            };
            assert_eq!(
                clumsy_kernels_reduce::exports::clumsy_rmsnorm_bf16::TYPED
                    .plan(
                        &narrow,
                        &(),
                        &LaunchContext {
                            gpu: &gpu,
                            function: &function
                        }
                    )
                    .unwrap(),
                f32::RMSNORM
                    .plan(
                        &args,
                        &(),
                        &LaunchContext {
                            gpu: &gpu,
                            function: &function
                        }
                    )
                    .unwrap()
            );
        }
    }
}

#[test]
fn rmsnorm_f32_workgroup_entry_is_the_row_entry_over_workgroup_rows() {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_reduce::{
        arguments::{
            NormArgs,
            RmsNormArgs,
        },
        exports::{
            clumsy_rmsnorm_f32,
            clumsy_rmsnorm_f32_workgroup,
        },
    };
    let admit = clumsy_rmsnorm_f32_workgroup::TYPED
        .admission()
        .expect("the workgroup_output entry has a metadata predicate");
    let extent = |rows: u64, cols: u64| RmsNormArgs::<f32> {
        source: Global::new(core::ptr::null()),
        weight: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        rows,
        cols,
        eps: 1e-6,
    };
    assert_eq!(admit(&extent(3, 128)), Ok(3 * 256));
    for (rows, cols) in [(0, 128), (3, 127), (1 << 24, 128)] {
        assert!(admit(&extent(rows, cols)).is_err(), "{rows}x{cols}");
    }
    for (rows, cols) in [(1usize, 128usize), (5, 131), (3, 1030), (2, 4099)] {
        let source = (0..rows * cols)
            .map(|i| (i % 29) as f32 / 17. - 0.8)
            .collect::<Vec<_>>();
        let weight = (0..cols).map(|i| 0.7 + (i % 7) as f32 / 13.).collect::<Vec<_>>();
        let (mut row, mut workgroup_output) = (vec![37f32; rows * cols], vec![37f32; rows * cols + 2]);
        unsafe {
            clumsy_rmsnorm_f32::TYPED.dispatch(NormArgs {
                source: Global::new(source.as_ptr()),
                weight: Global::new(weight.as_ptr()),
                bias: Global::new(core::ptr::null()),
                output: Global::new_mut(row.as_mut_ptr()),
                rows: rows as u64,
                cols: cols as u64,
                eps: 1e-6,
            });
            clumsy_rmsnorm_f32_workgroup::TYPED.dispatch(RmsNormArgs {
                source: Global::new(source.as_ptr()),
                weight: Global::new(weight.as_ptr()),
                output: Global::new_mut(workgroup_output.as_mut_ptr().add(1)),
                rows: rows as u64,
                cols: cols as u64,
                eps: 1e-6,
            });
        }
        let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&workgroup_output[1..=rows * cols]), bits(&row), "{rows}x{cols}");
        assert_eq!(
            (workgroup_output[0], workgroup_output[rows * cols + 1]),
            (37., 37.),
            "{rows}x{cols}"
        );
    }
}
