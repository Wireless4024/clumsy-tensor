use clumsy_compute::{
    BF16,
    DynLayout,
    memory::MemoryValue,
};
use clumsy_kernels_binary::{
    BinaryArgs,
    backward::{
        self,
        MulBackwardKernel,
    },
    prepare,
};

trait TestFloat: MemoryValue + PartialEq + core::fmt::Debug {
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

fn logical_offset(mut index: usize, dims: &[usize], strides: &[usize]) -> usize {
    let mut offset = 0;
    for axis in (0..dims.len()).rev() {
        offset += (index % dims[axis]) * strides[axis];
        index /= dims[axis];
    }
    offset
}

fn check_layout<S: TestFloat, G: TestFloat, D: TestFloat + MulBackwardKernel<S, G>>(
    dims: &[usize],
    seed_strides: &[usize],
    saved_strides: &[usize],
) {
    let len = dims.iter().product::<usize>();
    let span = |strides: &[usize]| {
        if len == 0 {
            0
        } else {
            1 + dims
                .iter()
                .zip(strides)
                .map(|(&dim, &stride)| (dim - 1) * stride)
                .sum::<usize>()
        }
    };
    let seed_span = span(seed_strides);
    let saved_span = span(saved_strides);
    let seed = (0..seed_span + 2)
        .map(|i| G::from_f64(0.5 + (i % 7) as f64 / 16.))
        .collect::<Vec<_>>();
    let saved = (0..saved_span + 4)
        .map(|i| S::from_f64(-0.75 + (i % 11) as f64 / 16.))
        .collect::<Vec<_>>();
    let seed_layout = DynLayout::strided(dims, seed_strides).unwrap();
    let saved_layout = DynLayout::strided(dims, saved_strides).unwrap();
    let prepared = prepare(&seed_layout, &saved_layout).unwrap();
    if dims.len() > 6 {
        assert!(!prepared.metadata().is_empty());
    }
    let guard = D::from_f64(-99.);
    for mode in [0, 1] {
        let mut output = vec![guard; len + 2];
        output[1..len + 1].fill(D::from_f64(if mode == 0 { f64::NAN } else { 0.5 }));
        let args = prepared
            .bind::<G, S, D>(
                unsafe { seed.as_ptr().add(1) },
                unsafe { saved.as_ptr().add(3) },
                unsafe { output.as_mut_ptr().add(1) },
            )
            .with_parameter(mode);
        unsafe {
            backward::map(&args);
        }
        for index in 0..len {
            let grad = seed[1 + logical_offset(index, dims, seed_strides)].to_f64();
            let other = saved[3 + logical_offset(index, dims, saved_strides)].to_f64();
            // These dyadic fixtures have exact F64 products. Independently round
            // through the incoming gradient and destination storage boundaries.
            let product = D::from_f64(G::from_f64(grad * other).to_f64());
            let expected = if mode == 0 {
                product
            } else {
                D::from_f64(0.5 + product.to_f64())
            };
            assert_eq!(
                output[index + 1],
                expected,
                "mode {mode}, logical index {index}, dims {dims:?}"
            );
        }
        assert_eq!([output[0], output[len + 1]], [guard; 2]);
    }
}

fn check_dtype<S: TestFloat, G: TestFloat, D: TestFloat + MulBackwardKernel<S, G>>() {
    for len in [0, 1, 17, 257] {
        check_layout::<S, G, D>(&[len], &[1], &[1]);
    }
    check_layout::<S, G, D>(&[3, 5], &[5, 1], &[1, 3]);
    check_layout::<S, G, D>(&[3, 5], &[0, 2], &[2, 0]);
    check_layout::<S, G, D>(&[3, 5], &[0, 0], &[1, 3]);
    check_layout::<S, G, D>(&[2; 7], &[64, 32, 16, 8, 4, 2, 1], &[1, 2, 4, 8, 16, 32, 64]);
}

#[test]
fn both_write_modes_cover_all_storage_signatures_and_mapping_roles() {
    check_dtype::<f32, f32, f32>();
    check_dtype::<f64, f64, f64>();
    check_dtype::<BF16, BF16, BF16>();
    check_dtype::<BF16, f32, f32>();
    check_dtype::<BF16, f32, BF16>();
}

fn check_rounding<S: TestFloat, G: TestFloat, D: TestFloat + MulBackwardKernel<S, G>>(
    grad: G,
    other: S,
    old: D,
    contribution: D,
) {
    let seed = [grad; 17];
    let saved = [other; 17];
    let mut output = [D::from_f64(f64::NAN); 17];
    let args = BinaryArgs::new(seed.as_ptr(), saved.as_ptr(), output.as_mut_ptr(), output.len()).with_parameter(0);
    unsafe {
        backward::map(&args);
    }
    assert_eq!(output, [contribution; 17]);
    output.fill(old);
    unsafe {
        backward::map(&args.with_parameter(1));
    }
    assert_eq!(output, [D::from_f64(0.); 17]);
}

#[test]
fn product_and_contribution_round_before_destination_addition() {
    check_rounding::<f32, f32, f32>(4097., 4097., -16785408., 16785408.);
    check_rounding::<f64, f64, f64>(134217729., 134217729., -18014398777917440., 18014398777917440.);
    check_rounding::<BF16, f32, f32>(131073., BF16::from_f32(129.), -16908416., 16908416.);
    check_rounding::<BF16, f32, BF16>(
        131073.,
        BF16::from_f32(129.),
        BF16::from_f32(-16908288.),
        BF16::from_f32(16908288.),
    );
    check_rounding::<BF16, BF16, BF16>(
        BF16::from_f32(129. / 128.),
        BF16::from_f32(129. / 128.),
        BF16::from_f32(-130. / 128.),
        BF16::from_f32(130. / 128.),
    );
    // Narrowing the F32 seed first would produce -1/128 instead of zero.
    check_rounding::<BF16, f32, BF16>(
        257. / 256.,
        BF16::from_f32(129. / 128.),
        BF16::from_f32(-130. / 128.),
        BF16::from_f32(130. / 128.),
    );
}

#[test]
fn overwrite_keeps_signed_zero_and_sources_can_alias() {
    let seed = [-0f32; 17];
    let saved = [2f32; 17];
    let mut output = [f32::NAN; 17];
    let args = BinaryArgs::new(seed.as_ptr(), saved.as_ptr(), output.as_mut_ptr(), output.len()).with_parameter(0);
    unsafe {
        backward::map(&args);
    }
    assert!(output.iter().all(|value| value.to_bits() == (-0f32).to_bits()));
    let source = [4097f32; 17];
    output.fill(-16785408.);
    let args = BinaryArgs::new(source.as_ptr(), source.as_ptr(), output.as_mut_ptr(), output.len()).with_parameter(1);
    unsafe {
        backward::map(&args);
    }
    assert_eq!(output, [0.; 17]);
}

#[test]
fn planners_reject_invalid_modes_and_mismatched_work() {
    use clumsy_compute::{
        launch::{
            Backend,
            Gpu,
            KernelResources,
            LaunchContext,
            LaunchError,
        },
        raw_tensor::MapWork,
    };
    let gpu = Gpu {
        backend: Backend::Cuda,
        compute_capability: (0, 0),
        compute_unit_count: 16,
        multiprocessor_count: 16,
        subgroup_size: 32,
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
    let function = KernelResources {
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
    let flat = DynLayout::contiguous(&[3, 5]).unwrap();
    let transposed = DynLayout::strided(&[3, 5], &[1, 3]).unwrap();
    for role in 0..3 {
        let prepared = prepare(&flat, if role == 0 { &flat } else { &transposed }).unwrap();
        let args = prepared
            .bind::<f32, f32, f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut())
            .with_parameter(0);
        let plan = |mode, work| {
            let args = args.with_parameter(mode);
            let work = MapWork::scalar(work);
            match role {
                0 => backward::plan_contiguous(&args, &work, &context),
                1 => backward::plan_inline_strided(&args, &work, &context),
                _ => backward::plan_strided(&args, &work, &context),
            }
        };
        assert!(plan(0, 15).is_ok());
        assert!(plan(1, 15).is_ok());
        assert!(matches!(plan(2, 15), Err(LaunchError::InvalidWork(_))));
        assert!(matches!(plan(0, 14), Err(LaunchError::InvalidWork(_))));
    }
}
