use clumsy_compute::{
    Contiguous,
    Layout,
    RawTensor,
    launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
    },
    memory::{
        Memory,
        MemoryValue,
        Writable,
    },
    ops::{
        Add,
        Equal,
    },
    raw_tensor::MapWork,
};
use clumsy_kernels_binary::{
    BinaryArgs,
    BinaryEntry,
    BinaryKernel,
    BinaryRecipe,
    mapping::{
        BinaryMapping,
        BinaryTensorConsumer,
    },
};

#[repr(align(64))]
struct Aligned<T, const N: usize>([T; N]);

struct Describe;
impl<T: MemoryValue, U: MemoryValue> BinaryTensorConsumer<T, U> for Describe {
    type Output = MapWork;
    unsafe fn call<L: Layout, A: Memory<T>, B: Memory<T>, O: Memory<U, Access: Writable>>(
        self,
        lhs: RawTensor<T, L, A>,
        rhs: RawTensor<T, L, B>,
        output: RawTensor<U, Contiguous, O>,
    ) -> MapWork {
        lhs.map2_work(&rhs, &output).unwrap()
    }
}
fn describe<T: MemoryValue, U: MemoryValue, P>(args: &BinaryArgs<T, U, P>) -> MapWork {
    // SAFETY: these fixtures have initialized inline fields or live external
    // metadata. Describe reads layout facts only, never numerical data pointers.
    unsafe { args.with_tensors(Describe) }
}

fn hardware() -> (Gpu, KernelResources) {
    (
        Gpu {
            backend: Backend::Cuda,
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
        KernelResources {
            max_work_items_per_workgroup: 1024,
            registers_per_work_item: 16,
            static_shared_bytes: 0,
            local_bytes: 0,
            max_dynamic_shared_bytes: 49152,
        },
    )
}

#[test]
fn recipes_preserve_the_ordinary_three_roles_and_native_abi() {
    assert_eq!(BinaryEntry::ALL.len(), 3);
    assert_eq!(<Add as BinaryKernel<f32>>::KERNELS.len(), 3);
    let (gpu, function) = hardware();
    let flat =
        BinaryArgs::<f32>::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), 8193).with_parameter(Add);
    let inline = flat.with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
        &[8193],
        [&[2], &[0]],
        clumsy_compute::element::packet::Dividers::Count,
    ));
    let external = flat.with_strides(0x1000usize as *const u64, 7);
    for (args, suffix) in [(flat, "contiguous"), (inline, "inline_strided"), (external, "strided")] {
        let work = MapWork::scalar(args.len);
        let ordinary = args.kernel();
        let (kernel, recipe_work) = args.recipe_kernel(BinaryRecipe::Heuristic, &work).unwrap().unwrap();
        assert_eq!(ordinary.name(), format!("clumsy_add_f32_{suffix}"));
        assert_eq!(kernel.name(), ordinary.name());
        assert_eq!(kernel.parameter_size(), ordinary.parameter_size());
        assert_eq!(recipe_work.recipe(), BinaryRecipe::Heuristic);
        assert_eq!(*recipe_work.mapping(), work);
        assert_eq!(kernel.abi().params.len(), ordinary.abi().params.len());
        for (actual, expected) in kernel.abi().params.iter().zip(ordinary.abi().params) {
            assert_eq!(
                (actual.offset, actual.layout, actual.type_name()),
                (expected.offset, expected.layout, expected.type_name())
            );
        }
        assert_eq!(
            kernel.plan(
                &args,
                &recipe_work,
                &LaunchContext {
                    gpu: &gpu,
                    function: &function
                }
            ),
            ordinary.plan(
                &args,
                &work,
                &LaunchContext {
                    gpu: &gpu,
                    function: &function
                }
            )
        );
    }
}

#[test]
fn all_eligible_recipes_cover_scalar_tails_and_independent_layouts() {
    let a = Aligned(core::array::from_fn::<_, 2112, _>(|i| (i % 37) as f32 * 0.25));
    let b = Aligned(core::array::from_fn::<_, 2112, _>(|i| (i % 23) as f32 * 0.125));
    let mut output = Aligned([-999f32; 1088]);
    for len in [0usize, 1, 3, 4, 5, 127, 128, 129, 255, 256, 257, 1025] {
        for role in BinaryEntry::ALL {
            let wide = [len as u64, 2, 0];
            let mut args = BinaryArgs::new(a.0.as_ptr(), b.0.as_ptr(), output.0.as_mut_ptr().wrapping_add(16), len)
                .with_parameter(Add);
            if role == BinaryEntry::InlineStrided {
                args = args.with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
                    &[len as u32],
                    [&[2], &[0]],
                    clumsy_compute::element::packet::Dividers::Count,
                ));
            } else if role == BinaryEntry::Strided {
                args = args.with_strides(wide.as_ptr(), 1);
            }
            let mapping = describe(&args);
            for recipe in BinaryRecipe::PARAMETERS {
                let Some((kernel, _)) = args.recipe_kernel(recipe, &mapping).unwrap() else {
                    continue;
                };
                output.0.fill(-999.);
                // SAFETY: the fixture's layouts address at most 2*len-1 input
                // values; output is disjoint, aligned, and guarded on both ends.
                unsafe { kernel.dispatch(args) };
                for i in 0..len {
                    let expected = if role == BinaryEntry::Contiguous {
                        a.0[i] + b.0[i]
                    } else {
                        a.0[2 * i] + b.0[0]
                    };
                    assert_eq!(
                        output.0[16 + i].to_bits(),
                        expected.to_bits(),
                        "{recipe:?} {role:?} {len} {i}"
                    );
                }
                assert!(output.0[..16].iter().chain(&output.0[16 + len..]).all(|&v| v == -999.));
            }
        }
    }
}

#[test]
fn scalar_presets_reuse_entries_and_recheck_resource_limits() {
    let (gpu, function) = hardware();
    let args = BinaryArgs::<f32>::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), 1 << 20)
        .with_parameter(Add);
    for (recipe, workgroup_size, workgroups_per_unit) in [
        (BinaryRecipe::Scalar128x4, 128, 4),
        (BinaryRecipe::Scalar256x4, 256, 4),
        (BinaryRecipe::Scalar256x16, 256, 16),
        (BinaryRecipe::Scalar256x32, 256, 32),
        (BinaryRecipe::Scalar512x4, 512, 4),
    ] {
        let (kernel, work) = args.recipe_kernel(recipe, &MapWork::scalar(args.len)).unwrap().unwrap();
        assert_eq!(kernel.name(), args.kernel().name());
        let LaunchDecision::Run(plan) = kernel
            .plan(
                &args,
                &work,
                &LaunchContext {
                    gpu: &gpu,
                    function: &function,
                },
            )
            .unwrap()
        else {
            panic!("nonempty work")
        };
        assert_eq!(plan.config.workgroup_size, [workgroup_size, 1, 1]);
        assert_eq!(
            plan.config.workgroup_count,
            [gpu.compute_unit_count * workgroups_per_unit, 1, 1]
        );
        let limited = KernelResources {
            max_work_items_per_workgroup: 64,
            ..function
        };
        let LaunchDecision::Run(plan) = kernel
            .plan(
                &args,
                &work,
                &LaunchContext {
                    gpu: &gpu,
                    function: &limited,
                },
            )
            .unwrap()
        else {
            panic!("nonempty work")
        };
        assert_eq!(plan.config.workgroup_size, [64, 1, 1]);
        let changed = args.with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
            &[1 << 20],
            [&[2], &[0]],
            clumsy_compute::element::packet::Dividers::Count,
        ));
        assert!(
            kernel
                .plan(
                    &changed,
                    &work,
                    &LaunchContext {
                        gpu: &gpu,
                        function: &function
                    }
                )
                .is_err()
        );
        assert!(
            changed
                .recipe_kernel(recipe, &MapWork::scalar(changed.len))
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn inline_recipes_keep_fixed_coverage_and_grid_stride_counter_bounds() {
    let (mut gpu, function) = hardware();
    let n = i32::MAX as usize;
    let args = BinaryArgs::<f32>::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), n)
        .with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
            &[n as u32],
            [&[2], &[0]],
            clumsy_compute::element::packet::Dividers::Count,
        ))
        .with_parameter(Add);
    let mapping = MapWork::scalar(args.len);
    for recipe in [
        BinaryRecipe::Heuristic,
        BinaryRecipe::InlineGridStride1,
        BinaryRecipe::InlineGridStride2,
    ] {
        let (kernel, work) = args.recipe_kernel(recipe, &mapping).unwrap().unwrap();
        let LaunchDecision::Run(plan) = kernel
            .plan(
                &args,
                &work,
                &LaunchContext {
                    gpu: &gpu,
                    function: &function,
                },
            )
            .unwrap()
        else {
            panic!("nonempty work")
        };
        if recipe == BinaryRecipe::Heuristic {
            assert_eq!(plan.config.workgroup_size, [128, 1, 1]);
            assert_eq!(u64::from(plan.config.workgroup_count[0]), args.len.div_ceil(256));
        } else {
            let values = if recipe == BinaryRecipe::InlineGridStride1 {
                1
            } else {
                2
            };
            let step = u64::from(plan.config.workgroup_count[0]) * u64::from(plan.config.workgroup_size[0]) * values;
            assert!(args.len - 1 + step <= u64::from(u32::MAX));
            assert!(plan.config.workgroup_count[0] <= gpu.compute_unit_count * 4);
        }
        let limited = KernelResources {
            max_work_items_per_workgroup: 64,
            ..function
        };
        assert_eq!(
            kernel
                .plan(
                    &args,
                    &work,
                    &LaunchContext {
                        gpu: &gpu,
                        function: &limited
                    }
                )
                .is_ok(),
            recipe != BinaryRecipe::Heuristic
        );
    }
    gpu.max_grid_dim[0] = 7;
    for recipe in [BinaryRecipe::InlineGridStride1, BinaryRecipe::InlineGridStride2] {
        let (kernel, work) = args.recipe_kernel(recipe, &mapping).unwrap().unwrap();
        let LaunchDecision::Run(plan) = kernel
            .plan(
                &args,
                &work,
                &LaunchContext {
                    gpu: &gpu,
                    function: &function,
                },
            )
            .unwrap()
        else {
            panic!("nonempty work")
        };
        assert_eq!(plan.config.workgroup_count, [7, 1, 1]);
        let too_wide = BinaryArgs::<f32>::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), n + 1)
            .with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
                &[(n + 1) as u32],
                [&[1], &[0]],
                clumsy_compute::element::packet::Dividers::Count,
            ))
            .with_parameter(Add);
        assert!(
            too_wide
                .recipe_kernel(recipe, &MapWork::scalar(too_wide.len))
                .unwrap()
                .is_none()
        );
    }
    assert!(
        args.recipe_kernel(BinaryRecipe::Heuristic, &MapWork::scalar(1))
            .is_err()
    );
}

#[test]
fn packet_recipe_checks_effective_addresses_and_broadcast_alignment() {
    let a = Aligned([2f32; 128]);
    let b = Aligned([3f32; 128]);
    let mut output = Aligned([-999f32; 128]);
    let args =
        BinaryArgs::new(a.0.as_ptr(), b.0.as_ptr(), output.0.as_mut_ptr().wrapping_add(16), 33).with_parameter(Add);
    let proof = describe(&args);
    let (kernel, work) = args.recipe_kernel(BinaryRecipe::Packet128, &proof).unwrap().unwrap();
    assert!(kernel.name().ends_with("_packet128"));
    assert_eq!(work.mapping().packet_jobs(), 8);
    assert_eq!(work.mapping().tail_jobs(), 1);
    let (gpu, function) = hardware();
    for misaligned in [
        BinaryArgs::new(
            a.0.as_ptr().wrapping_add(1),
            b.0.as_ptr(),
            output.0.as_mut_ptr().wrapping_add(16),
            33,
        )
        .with_parameter(Add),
        BinaryArgs::new(
            a.0.as_ptr(),
            b.0.as_ptr().wrapping_add(1),
            output.0.as_mut_ptr().wrapping_add(16),
            33,
        )
        .with_parameter(Add),
        BinaryArgs::new(a.0.as_ptr(), b.0.as_ptr(), output.0.as_mut_ptr().wrapping_add(17), 33).with_parameter(Add),
    ] {
        assert!(
            misaligned
                .recipe_kernel(BinaryRecipe::Packet128, &proof)
                .unwrap()
                .is_none()
        );
        assert!(
            kernel
                .plan(
                    &misaligned,
                    &work,
                    &LaunchContext {
                        gpu: &gpu,
                        function: &function
                    }
                )
                .is_err()
        );
    }
    let broadcast = BinaryArgs::new(
        a.0.as_ptr(),
        b.0.as_ptr().wrapping_add(1),
        output.0.as_mut_ptr().wrapping_add(16),
        32,
    )
    .with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
        &[2, 16],
        [&[20, 1], &[0, 0]],
        clumsy_compute::element::packet::Dividers::Count,
    ))
    .with_parameter(Add);
    let proof = describe(&broadcast);
    let (kernel, _) = broadcast
        .recipe_kernel(BinaryRecipe::Packet128, &proof)
        .unwrap()
        .unwrap();
    // SAFETY: both pitched rows fit a, the scalar broadcast fits b, and the
    // packet proof admits the effective addresses of this guarded output.
    unsafe { kernel.dispatch(broadcast) };
    assert_eq!(&output.0[16..48], &[5.; 32]);
    assert!(output.0[..16].iter().chain(&output.0[48..]).all(|&v| v == -999.));
    let partial_rows = BinaryArgs::new(a.0.as_ptr(), b.0.as_ptr(), output.0.as_mut_ptr(), 34)
        .with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
            &[2, 17],
            [&[20, 1], &[0, 1]],
            clumsy_compute::element::packet::Dividers::Count,
        ))
        .with_parameter(Add);
    assert!(
        partial_rows
            .recipe_kernel(BinaryRecipe::Packet128, &describe(&partial_rows))
            .unwrap()
            .is_none()
    );
    let comparison =
        BinaryArgs::new(a.0.as_ptr(), b.0.as_ptr(), output.0.as_mut_ptr().cast::<u8>(), 33).with_parameter(Equal);
    assert!(
        comparison
            .recipe_kernel(BinaryRecipe::Packet128, &describe(&comparison))
            .unwrap()
            .is_none()
    );
    assert!(<Equal as BinaryKernel<f32>>::PACKET128.is_none());
    assert!(<Equal as BinaryKernel<u8>>::PACKET128.is_some());
}

#[test]
fn recipe_traversals_preserve_division_policies_and_extreme_nan_payloads() {
    use clumsy_compute::{
        BF16,
        Cast,
        F16,
        ops::{
            BinaryOp,
            Div,
            Maximum,
            Minimum,
            Policy,
            Rounding,
        },
    };
    macro_rules! dtype {
        ($ty:ty) => {{
            let samples = [0f32, -0., 1., -3., 7., f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
            let a = Aligned(core::array::from_fn::<_, 48, _>(|i| {
                samples[i % samples.len()].conv::<$ty>()
            }));
            let b = Aligned(core::array::from_fn::<_, 48, _>(|i| {
                samples[(i + 3) % samples.len()].conv::<$ty>()
            }));
            let mut output = Aligned([0f32.conv::<$ty>(); 48]);
            macro_rules! operation {
                ($op:expr, $nan_payload:expr) => {{
                    let op = $op;
                    for inline in [false, true] {
                        let mut args = BinaryArgs::new(
                            a.0.as_ptr(),
                            b.0.as_ptr(),
                            output.0.as_mut_ptr().wrapping_add(16),
                            17,
                        )
                        .with_parameter(op);
                        if inline {
                            args = args.with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
                                &[17],
                                [&[1], &[1]],
                                clumsy_compute::element::packet::Dividers::Count,
                            ));
                        }
                        let mapping = describe(&args);
                        for recipe in BinaryRecipe::PARAMETERS {
                            let Some((kernel, _)) = args.recipe_kernel(recipe, &mapping).unwrap() else {
                                continue;
                            };
                            // SAFETY: all views cover 17 disjoint/aligned output
                            // values, and mapping proves the exact packet views.
                            unsafe { kernel.dispatch(args) };
                            for i in 0..17 {
                                let actual = output.0[16 + i];
                                let expected = op.scalar(a.0[i], b.0[i]);
                                assert!(
                                    actual.to_bits() == expected.to_bits()
                                        || (!$nan_payload && actual.is_nan() && expected.is_nan()),
                                    "{recipe:?} {inline} {i}"
                                );
                            }
                        }
                    }
                }};
            }
            operation!(Div(Policy::Full, Rounding::Default), false);
            operation!(Div(Policy::Approx, Rounding::Default), false);
            operation!(Maximum, true);
            operation!(Minimum, true);
        }};
    }
    dtype!(F16);
    dtype!(BF16);
    dtype!(f32);
    dtype!(f64);
}

#[test]
fn exported_signature_slots_are_dense_and_unique() {
    use clumsy_compute::{
        BF16,
        Complex,
        F16,
        ops::*,
    };
    let mut slots = std::collections::BTreeSet::new();
    macro_rules! arithmetic {
        ($($ty:ty $(=> $rhs:ty)?),+) => {$(
            assert!(slots.insert(<Add as BinaryKernel<$ty $(, $rhs)?>>::TUNING_SLOT));
            assert!(slots.insert(<Sub as BinaryKernel<$ty $(, $rhs)?>>::TUNING_SLOT));
            assert!(slots.insert(<Mul as BinaryKernel<$ty $(, $rhs)?>>::TUNING_SLOT));
            assert!(slots.insert(<Div as BinaryKernel<$ty $(, $rhs)?>>::TUNING_SLOT));
        )+};
    }
    macro_rules! comparison {
        ($($ty:ty),+) => {$(
            assert!(slots.insert(<Maximum as BinaryKernel<$ty>>::TUNING_SLOT));
            assert!(slots.insert(<Minimum as BinaryKernel<$ty>>::TUNING_SLOT));
            assert!(slots.insert(<Equal as BinaryKernel<$ty>>::TUNING_SLOT));
            assert!(slots.insert(<NotEqual as BinaryKernel<$ty>>::TUNING_SLOT));
            assert!(slots.insert(<Less as BinaryKernel<$ty>>::TUNING_SLOT));
            assert!(slots.insert(<LessEqual as BinaryKernel<$ty>>::TUNING_SLOT));
            assert!(slots.insert(<Greater as BinaryKernel<$ty>>::TUNING_SLOT));
            assert!(slots.insert(<GreaterEqual as BinaryKernel<$ty>>::TUNING_SLOT));
        )+};
    }
    arithmetic!(F16, BF16, f32, f64);
    arithmetic!(Complex<f32>, Complex<f32> => f32, f32 => Complex<f32>);
    arithmetic!(Complex<f64>, Complex<f64> => f64, f64 => Complex<f64>);
    assert!(slots.insert(<Equal as BinaryKernel<Complex<f32>>>::TUNING_SLOT));
    assert!(slots.insert(<NotEqual as BinaryKernel<Complex<f32>>>::TUNING_SLOT));
    assert!(slots.insert(<Equal as BinaryKernel<Complex<f64>>>::TUNING_SLOT));
    assert!(slots.insert(<NotEqual as BinaryKernel<Complex<f64>>>::TUNING_SLOT));
    comparison!(F16, BF16, f32, f64, u8, u16, u32, i64);
    assert!(slots.insert(<Add as BinaryKernel<clumsy_compute::BF16, f32>>::TUNING_SLOT));
    assert!(slots.insert(<clumsy_compute::ops::BitAnd as BinaryKernel<u8>>::TUNING_SLOT));
    assert!(slots.insert(<clumsy_compute::ops::BitOr as BinaryKernel<u8>>::TUNING_SLOT));
    #[cfg(feature = "bigdecimal")]
    {
        arithmetic!(clumsy_compute::BigDecimal<15>, clumsy_compute::BigDecimal<3>);
        comparison!(clumsy_compute::BigDecimal<15>, clumsy_compute::BigDecimal<3>);
    }
    assert_eq!(
        slots.into_iter().collect::<Vec<_>>(),
        (0..clumsy_kernels_binary::BINARY_TUNING_SLOTS).collect::<Vec<_>>()
    );
}
