use clumsy_compute::{
    BF16,
    memory::{
        Global,
        MemoryValue,
    },
};
use clumsy_kernels_binary::backward::{
    MulBackwardKernel,
    transpose::{
        self,
        Args,
    },
};

trait TestFloat: MemoryValue + Copy {
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
}
impl TestFloat for f32 {
    fn from_f64(value: f64) -> Self {
        value as Self
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}
impl TestFloat for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }
    fn to_f64(self) -> f64 {
        self
    }
}
impl TestFloat for BF16 {
    fn from_f64(value: f64) -> Self {
        Self::from_f32(value as f32)
    }
    fn to_f64(self) -> f64 {
        f64::from(self.to_f32())
    }
}

fn equal(actual: f64, expected: f64) {
    assert!(
        actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(),
        "{actual:?} != {expected:?}"
    );
}

fn check_layout<S: TestFloat, G: TestFloat, D: TestFloat + MulBackwardKernel<S, G>>(rows: usize, cols: usize) {
    let seed_pitch = rows + 3;
    let saved_pitch = rows + 7;
    let len = rows * cols;
    let span = |pitch| if len == 0 { 0 } else { (cols - 1) * pitch + rows };
    let seed = (0..span(seed_pitch) + 6)
        .map(|i| G::from_f64(0.5 + (i % 7) as f64 / 16.))
        .collect::<Vec<_>>();
    let saved = (0..span(saved_pitch) + 8)
        .map(|i| S::from_f64(-0.75 + (i % 11) as f64 / 16.))
        .collect::<Vec<_>>();
    for mode in [0, 1] {
        let mut output = vec![D::from_f64(-99.); len + 2];
        output[1..len + 1].fill(D::from_f64(if mode == 0 { f64::NAN } else { 0.5 }));
        let args = Args {
            seed: Global::new(unsafe { seed.as_ptr().add(3) }),
            saved: Global::new(unsafe { saved.as_ptr().add(5) }),
            output: Global::new_mut(unsafe { output.as_mut_ptr().add(1) }),
            rows: rows as u64,
            cols: cols as u64,
            seed_pitch: seed_pitch as u64,
            saved_pitch: saved_pitch as u64,
            mode,
        };
        unsafe {
            transpose::map(&args);
        }
        for row in 0..rows {
            for col in 0..cols {
                let g = seed[3 + row + col * seed_pitch].to_f64();
                let s = saved[5 + row + col * saved_pitch].to_f64();
                // These dyadic products are exact in F64. Independently round
                // through the incoming and destination storage types.
                let product = D::from_f64(G::from_f64(g * s).to_f64()).to_f64();
                let expected = if mode == 0 {
                    product
                } else {
                    D::from_f64(0.5 + product).to_f64()
                };
                equal(output[1 + row * cols + col].to_f64(), expected);
            }
        }
        equal(output[0].to_f64(), -99.);
        equal(output[len + 1].to_f64(), -99.);
    }
}

fn check_dtype<S: TestFloat, G: TestFloat, D: TestFloat + MulBackwardKernel<S, G>>() {
    for (rows, cols) in [(0, 33), (33, 0), (1, 1), (31, 65), (32, 32), (33, 65), (65, 33)] {
        check_layout::<S, G, D>(rows, cols);
    }
}

#[test]
fn both_modes_cover_signatures_origins_independent_pitches_and_tile_edges() {
    check_dtype::<f32, f32, f32>();
    check_dtype::<f64, f64, f64>();
    check_dtype::<BF16, BF16, BF16>();
    check_dtype::<BF16, f32, f32>();
    check_dtype::<BF16, f32, BF16>();
}

fn rounding<S: TestFloat, G: TestFloat, D: TestFloat + MulBackwardKernel<S, G>>(
    seed_value: G,
    saved_value: S,
    old: D,
    product: D,
) {
    let (rows, cols, seed_pitch, saved_pitch) = (33usize, 65usize, 37usize, 41usize);
    let seed = vec![seed_value; cols * seed_pitch];
    let saved = vec![saved_value; cols * saved_pitch];
    let mut output = vec![D::from_f64(f64::NAN); rows * cols];
    let mut args = Args {
        seed: Global::new(seed.as_ptr()),
        saved: Global::new(saved.as_ptr()),
        output: Global::new_mut(output.as_mut_ptr()),
        rows: rows as u64,
        cols: cols as u64,
        seed_pitch: seed_pitch as u64,
        saved_pitch: saved_pitch as u64,
        mode: 0,
    };
    unsafe {
        transpose::map(&args);
    }
    for &actual in &output {
        equal(actual.to_f64(), product.to_f64());
    }
    output.fill(old);
    args.mode = 1;
    unsafe {
        transpose::map(&args);
    }
    for &actual in &output {
        equal(actual.to_f64(), 0.);
    }
}

#[test]
fn product_rounding_survives_the_shared_exchange_before_add() {
    rounding::<f32, f32, f32>(4097., 4097., -16785408., 16785408.);
    rounding::<f64, f64, f64>(134217729., 134217729., -18014398777917440., 18014398777917440.);
    rounding::<BF16, f32, f32>(131073., BF16::from_f32(129.), -16908416., 16908416.);
    rounding::<BF16, f32, BF16>(
        131073.,
        BF16::from_f32(129.),
        BF16::from_f32(-16908288.),
        BF16::from_f32(16908288.),
    );
    rounding::<BF16, BF16, BF16>(
        BF16::from_f32(129. / 128.),
        BF16::from_f32(129. / 128.),
        BF16::from_f32(-130. / 128.),
        BF16::from_f32(130. / 128.),
    );
    rounding::<BF16, f32, BF16>(
        257. / 256.,
        BF16::from_f32(129. / 128.),
        BF16::from_f32(-130. / 128.),
        BF16::from_f32(130. / 128.),
    );
}

#[test]
fn overwrite_preserves_special_values_and_read_sources_may_alias() {
    let (rows, cols, pitch) = (33usize, 65usize, 37usize);
    let seed = (0..cols * pitch)
        .map(|i| [-0f32, f32::INFINITY, f32::NAN, f32::NEG_INFINITY][i % 4])
        .collect::<Vec<_>>();
    let saved = vec![2f32; cols * pitch];
    let mut output = vec![f32::NAN; rows * cols];
    let args = Args {
        seed: Global::new(seed.as_ptr()),
        saved: Global::new(saved.as_ptr()),
        output: Global::new_mut(output.as_mut_ptr()),
        rows: rows as u64,
        cols: cols as u64,
        seed_pitch: pitch as u64,
        saved_pitch: pitch as u64,
        mode: 0,
    };
    unsafe {
        transpose::map(&args);
    }
    for row in 0..rows {
        for col in 0..cols {
            equal(
                f64::from(output[row * cols + col]),
                f64::from(seed[row + col * pitch] * 2.),
            );
        }
    }
    let source = (0..cols * pitch).map(|i| (i % 7) as f32 / 8.).collect::<Vec<_>>();
    output.fill(0.5);
    let args = Args {
        seed: Global::new(source.as_ptr()),
        saved: Global::new(source.as_ptr()),
        output: Global::new_mut(output.as_mut_ptr()),
        mode: 1,
        ..args
    };
    unsafe {
        transpose::map(&args);
    }
    for row in 0..rows {
        for col in 0..cols {
            let value = f64::from(source[row + col * pitch]);
            equal(f64::from(output[row * cols + col]), 0.5 + value * value);
        }
    }
    let zero = vec![-0f32; cols * pitch];
    output.fill(-0.);
    let args = Args {
        seed: Global::new(zero.as_ptr()),
        saved: Global::new(saved.as_ptr()),
        output: Global::new_mut(output.as_mut_ptr()),
        ..args
    };
    unsafe {
        transpose::map(&args);
    }
    assert!(output.iter().all(|v| v.to_bits() == (-0f32).to_bits()));
}

#[test]
fn planner_checks_mode_extents_shared_capacity_and_exact_block_width() {
    use clumsy_compute::launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
        LaunchError,
    };
    let args = Args::<BF16, f32, BF16> {
        seed: Global::new(core::ptr::null()),
        saved: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        rows: 32,
        cols: 32,
        seed_pitch: 37,
        saved_pitch: 41,
        mode: 1,
    };
    assert!(transpose::admitted(32, 32, 37, 41));
    assert!(!transpose::parallel_work(32, 32, 1));
    assert!(!transpose::parallel_work(33, 32 * 4 * 16 - 1, 16));
    assert!(transpose::parallel_work(33, 32 * 4 * 16, 16));
    assert!(transpose::parallel_work(32 * 4 * 16 + 1, 33, 16));
    assert!(!transpose::parallel_work(1024, 4096, 0));
    assert!(!transpose::parallel_work(1024, 4096, usize::MAX));
    for (rows, cols, seed_pitch, saved_pitch) in [
        (31, 32, 37, 41),
        (32, 31, 37, 41),
        (32, 32, 31, 41),
        (32, 32, 37, 31),
        (0, 32, 37, 41),
    ] {
        assert!(!transpose::admitted(rows, cols, seed_pitch, saved_pitch));
    }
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
        let context = LaunchContext {
            gpu: &gpu,
            function: &function,
        };
        let LaunchDecision::Run(plan) = transpose::plan(&args, &(), &context).unwrap() else {
            panic!("nonempty tile");
        };
        assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
        assert_eq!(plan.config.workgroup_count, [1, 1, 1]);
        assert_eq!(plan.config.dynamic_shared_bytes, 32 * 33 * size_of::<BF16>());
        for bad in [
            Args { mode: 2, ..args },
            Args { seed_pitch: 31, ..args },
            Args {
                saved_pitch: 31,
                ..args
            },
        ] {
            assert!(matches!(
                transpose::plan(&bad, &(), &context),
                Err(LaunchError::InvalidWork(_))
            ));
        }
        let empty = Args { rows: 0, ..args };
        assert!(matches!(
            transpose::plan(&empty, &(), &context),
            Ok(LaunchDecision::Skip)
        ));
        let too_wide_seed = Args {
            seed_pitch: (isize::MAX as u64 / 4) / 31 + 1,
            ..args
        };
        assert!(matches!(
            transpose::plan(&too_wide_seed, &(), &context),
            Err(LaunchError::InvalidWork(_))
        ));
        // The same element span is legal for the independently typed BF16 source.
        let wide_saved = Args {
            saved_pitch: too_wide_seed.seed_pitch,
            ..args
        };
        assert!(matches!(
            transpose::plan(&wide_saved, &(), &context),
            Ok(LaunchDecision::Run(_))
        ));
        let overflow = Args {
            seed_pitch: u64::MAX,
            ..args
        };
        assert!(matches!(
            transpose::plan(&overflow, &(), &context),
            Err(LaunchError::ArithmeticOverflow)
        ));
        function.max_work_items_per_workgroup = 128;
        assert!(matches!(
            transpose::plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &gpu,
                    function: &function
                }
            ),
            Err(LaunchError::InvalidGeometry(_))
        ));
        function.max_work_items_per_workgroup = 256;
        function.max_dynamic_shared_bytes = 1024;
        assert!(matches!(
            transpose::plan(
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
