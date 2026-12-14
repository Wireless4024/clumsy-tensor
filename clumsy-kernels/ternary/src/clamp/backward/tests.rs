extern crate alloc;
use self::alloc::{
    vec,
    vec::Vec,
};
use super::*;
use clumsy_compute::element::packet::Dividers;

trait TestFloat: MemoryValue + core::fmt::Debug {
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
}
impl TestFloat for f32 {
    fn from_f64(value: f64) -> Self {
        value as Self
    }
    fn to_f64(self) -> f64 {
        self as f64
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
        self.to_f32() as f64
    }
}

fn exact(actual: f64, expected: f64) {
    assert!(
        actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(),
        "{actual:?} != {expected:?}"
    );
}

// An independent coordinate odometer does not use the worker's prepared
// dividers, offset helper or projection schedule.
fn offset(mut index: usize, dims: &[usize], strides: &[usize]) -> usize {
    let mut result = 0;
    for axis in (0..dims.len()).rev() {
        result += index % dims[axis] * strides[axis];
        index /= dims[axis];
    }
    result
}

fn layout<S: TestFloat, G: TestFloat, D: TestFloat + transpose::TransposeClampKernel<S, G>>(
    dims: &[usize],
    strides: [&[usize]; 4],
    flat: bool,
) {
    layout_route::<S, G, D>(dims, strides, flat, false);
}

fn layout_route<S: TestFloat, G: TestFloat, D: TestFloat + transpose::TransposeClampKernel<S, G>>(
    dims: &[usize],
    strides: [&[usize]; 4],
    flat: bool,
    transposed: bool,
) {
    let len = dims.iter().product::<usize>();
    let span = |strides: &[usize]| {
        if len == 0 {
            0
        } else {
            1 + dims.iter().zip(strides).map(|(&d, &s)| (d - 1) * s).sum::<usize>()
        }
    };
    let seed = (0..span(strides[0]) + 2)
        .map(|i| G::from_f64([f64::NAN, -0., 257., -1., 0.5, f64::INFINITY][i % 6]))
        .collect::<Vec<_>>();
    let input = (0..span(strides[1]) + 4)
        .map(|i| S::from_f64(if i % 17 == 0 { f64::NAN } else { (i % 9) as f64 - 4. }))
        .collect::<Vec<_>>();
    let min = (0..span(strides[2]) + 6)
        .map(|i| S::from_f64((i % 5) as f64 - 2.))
        .collect::<Vec<_>>();
    let max = (0..span(strides[3]) + 8)
        .map(|i| S::from_f64((i % 7) as f64 - 1.))
        .collect::<Vec<_>>();
    let words = dims
        .iter()
        .chain(strides[0])
        .chain(strides[1])
        .chain(strides[2])
        .chain(strides[3])
        .map(|&v| v as u64)
        .collect::<Vec<_>>();
    let axes = if flat {
        Axes::flat()
    } else {
        Axes::try_prepared::<4>(&words, dims.len(), len)
            .unwrap_or_else(|| Axes::external(Global::new(words.as_ptr()), dims.len()))
    };
    if dims.len() > 6 {
        assert!(axes.is_indirect());
    }
    for parent in 0..3 {
        for mode in [0, 1] {
            let mut output = vec![D::from_f64(-99.); len + 2];
            output[1..len + 1].fill(D::from_f64(if mode == 0 { f64::NAN } else { -0. }));
            let args = Args {
                seed: Global::new(unsafe { seed.as_ptr().add(1) }),
                input: Global::new(unsafe { input.as_ptr().add(3) }),
                min: Global::new(unsafe { min.as_ptr().add(5) }),
                max: Global::new(unsafe { max.as_ptr().add(7) }),
                output: Global::new_mut(unsafe { output.as_mut_ptr().add(1) }),
                len: len as u64,
                axes,
                mode,
                parent,
            };
            unsafe {
                if transposed {
                    D::TRANSPOSE.dispatch(transpose::Args {
                        seed: args.seed,
                        input: args.input,
                        min: args.min,
                        max: args.max,
                        output: args.output,
                        rows: dims[0] as u64,
                        cols: dims[1] as u64,
                        pitches: strides.map(|s| s[1] as u64),
                        mode,
                        parent,
                    });
                } else {
                    D::KERNELS[args.entry()].dispatch(args);
                }
            }
            for i in 0..len {
                let x = input[3 + offset(i, dims, strides[1])].to_f64();
                let lo = min[5 + offset(i, dims, strides[2])].to_f64();
                let hi = max[7 + offset(i, dims, strides[3])].to_f64();
                let routing = [lo <= x && x <= hi, x < lo && lo < hi, hi < x || hi < lo];
                let contribution = D::from_f64(if routing[parent as usize] {
                    seed[1 + offset(i, dims, strides[0])].to_f64()
                } else {
                    0.
                });
                let expected = if mode == 0 {
                    contribution
                } else {
                    D::from_f64(-0. + contribution.to_f64())
                };
                exact(output[i + 1].to_f64(), expected.to_f64());
            }
            exact(output[0].to_f64(), -99.);
            exact(output[len + 1].to_f64(), -99.);
        }
    }
}

fn dtype<S: TestFloat, G: TestFloat, D: TestFloat + transpose::TransposeClampKernel<S, G>>() {
    for len in [0, 1, 17, 257] {
        layout::<S, G, D>(&[len], [&[1]; 4], true);
    }
    layout::<S, G, D>(&[3, 5], [&[5, 1], &[1, 4], &[0, 2], &[3, 0]], false);
    layout::<S, G, D>(&[3, 5], [&[0, 2], &[2, 0], &[1, 4], &[7, 1]], false);
    layout::<S, G, D>(
        &[2; 7],
        [
            &[64, 32, 16, 8, 4, 2, 1],
            &[1, 3, 9, 27, 81, 243, 729],
            &[2, 4, 8, 16, 32, 64, 128],
            &[5, 0, 15, 45, 135, 405, 1215],
        ],
        false,
    );
}

fn transposed_dtype<S: TestFloat, G: TestFloat, D: TestFloat + transpose::TransposeClampKernel<S, G>>() {
    for (rows, cols) in [(0, 33), (33, 0), (1, 1), (31, 33), (33, 65), (64, 64)] {
        layout_route::<S, G, D>(
            &[rows, cols],
            [&[1, rows + 1], &[1, rows + 2], &[1, rows + 3], &[1, rows + 4]],
            false,
            true,
        );
    }
}

#[test]
fn transposed_sources_preserve_independent_pitches_origins_and_edge_tiles() {
    transposed_dtype::<f32, f32, f32>();
    transposed_dtype::<f64, f64, f64>();
    transposed_dtype::<BF16, BF16, BF16>();
    transposed_dtype::<BF16, f32, f32>();
    transposed_dtype::<BF16, f32, BF16>();
    assert!(transpose::admitted(33, 65, [33, 34, 35, 36]));
    for source in 0..4 {
        let mut pitches = [33; 4];
        pitches[source] = 32;
        assert!(!transpose::admitted(33, 65, pitches));
    }
    assert!(!transpose::admitted(31, 65, [33; 4]));
    assert!(!transpose::parallel_work(32, 32 * 4 * 76 - 1, 76));
    assert!(transpose::parallel_work(32, 32 * 4 * 76, 76));
    assert!(transpose::parallel_work(32 * 4 * 76, 32, 76));
    assert!(!transpose::parallel_work(47, 32 * 4 * 76, 76));
    assert!(transpose::parallel_work(48, 32 * 4 * 76, 76));
    assert!(!transpose::parallel_work(32 * 4 * 76, 47, 76));
    assert!(transpose::parallel_work(32 * 4 * 76, 48, 76));
    assert!(!transpose::parallel_work(33, 32 * 4 * 76 + 3, 76));
    assert!(!transpose::parallel_work(32 * 4 * 76 + 3, 33, 76));
    assert!(transpose::parallel_work(641, 673, 76));
    assert!(!transpose::parallel_work(usize::MAX, usize::MAX, 76));
    assert!(!transpose::parallel_work(1024, 4096, 0));
}

#[test]
fn all_storage_signatures_and_typed_mapping_roles_preserve_four_origins_and_guards() {
    dtype::<f32, f32, f32>();
    dtype::<f64, f64, f64>();
    dtype::<BF16, BF16, BF16>();
    dtype::<BF16, f32, f32>();
    dtype::<BF16, f32, BF16>();
}

#[test]
fn transposed_planner_checks_each_typed_span_mode_parent_and_collective_resources() {
    use clumsy_compute::launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
        LaunchError,
    };
    let args = transpose::Args::<BF16, f32, BF16> {
        seed: Global::new(core::ptr::null()),
        input: Global::new(core::ptr::null()),
        min: Global::new(core::ptr::null()),
        max: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        rows: 32,
        cols: 32,
        pitches: [37, 41, 43, 47],
        mode: 1,
        parent: 2,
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
        let context = LaunchContext {
            gpu: &gpu,
            function: &function,
        };
        let LaunchDecision::Run(plan) = transpose::plan(&args, &(), &context).unwrap() else {
            panic!("nonempty tile")
        };
        assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
        assert_eq!(plan.config.workgroup_count, [1, 1, 1]);
        assert_eq!(plan.config.dynamic_shared_bytes, 32 * 33 * size_of::<BF16>());
        for bad in [
            transpose::Args { mode: 2, ..args },
            transpose::Args { parent: 3, ..args },
        ] {
            assert!(matches!(
                transpose::plan(&bad, &(), &context),
                Err(LaunchError::InvalidWork(_))
            ));
        }
        assert!(matches!(
            transpose::plan(&transpose::Args { rows: 0, ..args }, &(), &context),
            Ok(LaunchDecision::Skip)
        ));
        for source in 0..4 {
            let mut bad = args;
            bad.pitches[source] = 31;
            assert!(matches!(
                transpose::plan(&bad, &(), &context),
                Err(LaunchError::InvalidWork(_))
            ));
            let width = if source == 0 { 4 } else { 2 };
            bad.pitches[source] = (isize::MAX as u64 / width) / 31 + 1;
            assert!(matches!(
                transpose::plan(&bad, &(), &context),
                Err(LaunchError::InvalidWork(_))
            ));
            bad.pitches[source] = u64::MAX;
            assert!(matches!(
                transpose::plan(&bad, &(), &context),
                Err(LaunchError::ArithmeticOverflow)
            ));
        }
        let mut wide = args;
        wide.pitches[3] = (isize::MAX as u64 / 4) / 31 + 1;
        assert!(matches!(
            transpose::plan(&wide, &(), &context),
            Ok(LaunchDecision::Run(_))
        ));
        assert!(matches!(
            transpose::plan(
                &transpose::Args {
                    rows: u64::MAX,
                    cols: 2,
                    ..args
                },
                &(),
                &context
            ),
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

#[test]
fn destination_conversion_precedes_add_and_rejected_nan_seed_publishes_zero() {
    let seed = [257f32, f32::NAN, -0.];
    let input = [BF16::from_f32(1.), BF16::from_f32(-1.), BF16::from_f32(1.)];
    let min = [BF16::from_f32(0.); 3];
    let max = [BF16::from_f32(2.); 3];
    let mut output = [BF16::from_f32(-256.), BF16::from_f32(-0.), BF16::from_f32(-0.)];
    let args = Args {
        seed: Global::new(seed.as_ptr()),
        input: Global::new(input.as_ptr()),
        min: Global::new(min.as_ptr()),
        max: Global::new(max.as_ptr()),
        output: Global::new_mut(output.as_mut_ptr()),
        len: 3,
        axes: Axes::flat(),
        mode: 1,
        parent: 0,
    };
    unsafe {
        <BF16 as ClampBackwardKernel<BF16, f32>>::KERNELS[0].dispatch(args);
    }
    for (actual, expected) in output.into_iter().zip([0., 0., -0.]) {
        exact(actual.to_f32() as f64, expected);
    }
}

#[test]
fn admission_proves_count_parent_mode_and_each_source_span() {
    let mut args = Args::<f32, f32, f32> {
        seed: Global::new(core::ptr::null()),
        input: Global::new(core::ptr::null()),
        min: Global::new(core::ptr::null()),
        max: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        len: 4,
        axes: Axes::flat(),
        mode: 0,
        parent: 0,
    };
    assert!(admit_contiguous(&args).is_ok());
    args.mode = 2;
    assert!(admit_contiguous(&args).is_err());
    args.mode = 0;
    args.parent = 3;
    assert!(admit_contiguous(&args).is_err());
    args.parent = 0;
    assert!(validate(&args, &MapWork::scalar(3)).is_err());
    for source in 0..4 {
        let mut words = vec![2, 2, 2, 1, 2, 1, 2, 1, 2, 1];
        words[2 + source * 2] = u32::MAX as u64;
        assert!(Axes::<7>::try_prepared::<4>(&words, 2, 4).is_none());
    }
    args.axes = Axes::inline::<4>(&[2, 2], [&[2, 1]; 4], Dividers::Count);
    assert!(!args.axes.has_narrow_dividers());
    assert!(admit_inline_strided(&args).is_err());
    assert_eq!(args.entry(), 2);
    args.axes = Axes::inline::<4>(&[2, 2], [&[2, 1]; 4], Dividers::CountAndSpans);
    assert!(admit_inline_strided(&args).is_ok());
    assert!(admit_contiguous(&args).is_err());
    assert_eq!(args.entry(), 1);
}
