//! Forward-only coverage for the first unary and uniform-power signatures.
use clumsy_compute::{
    BF16,
    Cast,
    F16,
    launch::Backend,
    ops::{
        BinaryOp,
        Cube,
        Powf,
        Powi,
        Sqr,
        UPowf,
        UPowi,
        UnaryOp,
    },
};
use clumsy_kernels_unary::{
    UnaryArgs,
    UnaryKernel,
};
use std::{
    collections::BTreeSet,
    fmt::Debug,
    hint::black_box,
};

#[test]
fn prepared_offsets_preserve_six_axes_origins_and_wide_fallbacks() {
    use clumsy_compute::ops::Abs;
    use clumsy_kernels_unary::mapping::UnaryMapping;
    let dims = [2u32, 3, 1, 5, 2, 7];
    let strides = [1u32, 2, 0, 12, 6, 60];
    let len = 420;
    let bits = [
        0xff80_0000,
        0xffc1_2345,
        0x8000_0000,
        0x8000_0001,
        0xc080_0000,
        0x3f80_0000,
    ];
    let input: Vec<_> = (0..len + 3).map(|i| f32::from_bits(bits[i % bits.len()])).collect();
    for rank in 1..=6 {
        for inline in [false, true] {
            let dims = &dims[6 - rank..];
            let strides = &strides[6 - rank..];
            let len = dims.iter().map(|&dim| dim as usize).product();
            let axes: Vec<_> = dims.iter().chain(strides).map(|&v| v as u64).collect();
            let mut output = vec![-999f32; len + 7];
            let args = UnaryArgs::new(
                input.as_ptr().wrapping_add(2),
                output.as_mut_ptr().wrapping_add(3),
                len,
                (),
            );
            let args = if inline {
                args.with_inline(clumsy_compute::element::packet::Axes::<4>::inline(
                    dims,
                    [strides],
                    clumsy_compute::element::packet::Dividers::CountAndSpans,
                ))
            } else {
                args.with_strides(axes.as_ptr(), rank)
            };
            assert_eq!(args.prepared_axes().is_some(), inline);
            unsafe {
                <Abs as UnaryKernel<f32>>::STRIDED.dispatch(args);
            }
            for at in 0..len {
                let mut index = at;
                let mut source = 2;
                for axis in (0..rank).rev() {
                    source += (index % dims[axis] as usize) * strides[axis] as usize;
                    index /= dims[axis] as usize;
                }
                assert_eq!(output[3 + at].to_bits(), input[source].to_bits() & 0x7fff_ffff);
            }
            assert!(output[..3].iter().chain(&output[len + 3..]).all(|&v| v == -999.));
        }
    }
    let axes: Vec<_> = dims.iter().chain(&strides).map(|&v| v as u64).collect();
    let descriptor = |dims: &[u32], strides: &[u32], len| {
        UnaryArgs::<f32>::new(core::ptr::null(), core::ptr::null_mut(), len, ()).with_inline(
            clumsy_compute::element::packet::Axes::<4>::inline(
                dims,
                [strides],
                clumsy_compute::element::packet::Dividers::CountAndSpans,
            ),
        )
    };
    assert!(
        descriptor(&[i32::MAX as u32], &[0], i32::MAX as usize)
            .prepared_axes()
            .is_some()
    );
    assert!(
        descriptor(&[i32::MAX as u32 + 1], &[0], i32::MAX as usize + 1)
            .prepared_axes()
            .is_none()
    );
    assert!(descriptor(&[2, 2], &[i32::MAX as u32, 1], 4).prepared_axes().is_none());
    let inline = descriptor(&[2, 3], &[1, 2], 6);
    assert!(inline.with_strides(axes.as_ptr(), 6).prepared_axes().is_none());
}

fn check<T: Copy + Debug + PartialEq, P: Copy, O: UnaryKernel<T, Parameter = P>>(
    op: &O,
    parameter: P,
    name: &str,
    sample: impl Fn(usize) -> T,
    expected: impl Fn(T) -> T,
    names: &mut BTreeSet<&'static str>,
) {
    #[repr(align(64))]
    struct Aligned<T>([T; 288]);
    let input = Aligned(core::array::from_fn(&sample));
    for n in 0usize..130 {
        for (kernel, strided) in [(O::CONTIGUOUS, false), (O::STRIDED, true)] {
            let offset = n % 8;
            let at = 17;
            let guard = sample(127);
            let mut output = Aligned([guard; 288]);
            let mut args = UnaryArgs::new(
                input.0.as_ptr().wrapping_add(offset),
                output.0.as_mut_ptr().wrapping_add(at),
                n,
                parameter,
            );
            let external = [n as u64, 1];
            if strided {
                args = if n % 2 == 0 {
                    args.with_inline(clumsy_compute::element::packet::Axes::<4>::inline(
                        &[n as u32],
                        [&[1]],
                        clumsy_compute::element::packet::Dividers::CountAndSpans,
                    ))
                } else {
                    args.with_strides(external.as_ptr(), 1)
                };
            }
            let suffix = if strided { "strided" } else { "contiguous" };
            assert_eq!(kernel.name(), format!("clumsy_{name}_{suffix}"));
            assert_eq!(kernel.parameter_size(), if size_of::<P>() == 0 { 128 } else { 136 });
            names.insert(kernel.name());
            unsafe {
                black_box(kernel).dispatch(args);
            }
            for i in 0..n {
                assert_eq!(output.0[at + i], expected(input.0[offset + i]), "{name} {suffix} {i}");
            }
            assert!(output.0[..at].iter().all(|v| *v == guard));
            assert!(output.0[at + n..].iter().all(|v| *v == guard));
        }
    }
    // Read-only broadcast/pitch/transpose, with non-vector-aligned output.
    for (dims, strides) in [([3u32, 17], [24u32, 1]), ([17, 3], [1, 24]), ([3, 17], [0, 1])] {
        let guard = sample(127);
        let mut output = Aligned([guard; 288]);
        let args = UnaryArgs::new(input.0.as_ptr(), output.0.as_mut_ptr().wrapping_add(1), 51, parameter).with_inline(
            clumsy_compute::element::packet::Axes::<4>::inline(
                &dims,
                [&strides],
                clumsy_compute::element::packet::Dividers::CountAndSpans,
            ),
        );
        unsafe {
            O::STRIDED.dispatch(args);
        }
        for i in 0..51 {
            let source = (i / dims[1] as usize) * strides[0] as usize + (i % dims[1] as usize) * strides[1] as usize;
            assert_eq!(output.0[1 + i], expected(input.0[source]));
        }
        assert_eq!(output.0[0], guard);
        assert_eq!(output.0[52], guard);
    }
    let flat = UnaryArgs::new(input.0.as_ptr(), core::ptr::null_mut(), 0, parameter);
    assert_eq!(flat.kernel(op).name(), O::CONTIGUOUS.name());
}

#[test]
fn polynomial_and_power_catalogue_has_only_declared_numerical_signatures() {
    let mut names = BTreeSet::new();
    macro_rules! polynomials {
        ($ty:ty,$tag:literal) => {{
            let sample = |i: usize| ((i % 13 + 1) as f32 * 0.25).conv::<$ty>();
            check(&Sqr, (), concat!("sqr_", $tag), sample, |x| Sqr.scalar(x), &mut names);
            check(
                &Cube,
                (),
                concat!("cube_", $tag),
                sample,
                |x| Cube.scalar(x),
                &mut names,
            );
        }};
    }
    polynomials!(u8, "u8");
    polynomials!(i8, "i8");
    polynomials!(u16, "u16");
    polynomials!(i16, "i16");
    polynomials!(u32, "u32");
    polynomials!(i32, "i32");
    polynomials!(u64, "u64");
    polynomials!(i64, "i64");
    polynomials!(f32, "f32");
    polynomials!(f64, "f64");
    polynomials!(F16, "f16");
    polynomials!(BF16, "bf16");
    assert_eq!(names.len(), 48);
    macro_rules! powers {
        ($ty:ty,$tag:literal,$param:ty) => {{
            let sample = |i: usize| ((i % 13 + 1) as f32 * 0.25).conv::<$ty>();
            check(
                &UPowf(0.5 as $param),
                0.5 as $param,
                concat!("powf_", $tag),
                sample,
                |x| Powf.scalar(x, 0.5 as $param),
                &mut names,
            );
            check(
                &UPowi(3),
                3u32,
                concat!("powi_", $tag),
                sample,
                |x| Powi.scalar(x, 3u32),
                &mut names,
            );
        }};
    }
    powers!(f32, "f32", f32);
    powers!(f64, "f64", f64);
    powers!(F16, "f16", f32);
    powers!(BF16, "bf16", f32);
    assert_eq!(names.len(), 64);
}

#[test]
fn root_policies_travel_through_the_same_typed_exports() {
    use clumsy_compute::ops::{
        Policy,
        Rsqrt,
        Sqrt,
    };
    let mut names = BTreeSet::new();
    macro_rules! dtype {
        ($ty:ty,$tag:literal) => {{
            for policy in [Policy::Full, Policy::Approx] {
                let op = Sqrt(policy);
                let parameter = <Sqrt as UnaryKernel<$ty>>::parameter(&op);
                assert_eq!(parameter, op);
                check(
                    &op,
                    parameter,
                    concat!("sqrt_", $tag),
                    |i: usize| ((i % 13 + 1) as f32 * 0.25).conv::<$ty>(),
                    |x| op.scalar(x),
                    &mut names,
                );
                let op = Rsqrt(policy);
                let parameter = <Rsqrt as UnaryKernel<$ty>>::parameter(&op);
                assert_eq!(parameter, op);
                check(
                    &op,
                    parameter,
                    concat!("rsqrt_", $tag),
                    |i: usize| ((i % 13 + 1) as f32 * 0.25).conv::<$ty>(),
                    |x| op.scalar(x),
                    &mut names,
                );
            }
        }};
    }
    dtype!(f32, "f32");
    dtype!(f64, "f64");
    dtype!(F16, "f16");
    dtype!(BF16, "bf16");
    assert_eq!(names.len(), 16, "policy must not multiply exports");
}

#[test]
fn gelu_configuration_uses_the_same_two_exports_for_every_choice() {
    use clumsy_compute::ops::{
        Gelu,
        GeluVariant,
    };
    let mut names = BTreeSet::new();
    macro_rules! dtype {
        ($ty:ty,$tag:literal) => {{
            for variant in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
                let op = Gelu::new(variant);
                let parameter = <Gelu as UnaryKernel<$ty>>::parameter(&op);
                assert_eq!(parameter, op);
                check(
                    &op,
                    parameter,
                    concat!("gelu_", $tag),
                    |i: usize| ((i % 25) as f32 * 0.25 - 3.).conv::<$ty>(),
                    |x| op.scalar(x),
                    &mut names,
                );
            }
        }};
    }
    dtype!(f32, "f32");
    dtype!(f64, "f64");
    dtype!(F16, "f16");
    dtype!(BF16, "bf16");
    assert_eq!(names.len(), 4 * 2, "variants must not multiply kernel exports");
    assert_eq!(size_of::<Gelu>(), 1);
    assert_eq!(core::mem::offset_of!(UnaryArgs<f32,Gelu>,parameter), 128);
    assert_eq!(size_of::<UnaryArgs<f32, Gelu>>(), 136);
}

#[test]
fn configured_activations_keep_two_exports_and_all_traversals() {
    use clumsy_compute::ops::{
        Sigmoid,
        SigmoidVariant,
        Silu,
        SiluVariant,
        Tanh,
        TanhVariant,
    };
    let mut names = BTreeSet::new();
    macro_rules! dtype {
        ($ty:ty,$tag:literal) => {{
            macro_rules! op {
                ($value:expr,$name:literal) => {{
                    let op = $value;
                    let parameter = <_ as UnaryKernel<$ty>>::parameter(&op);
                    assert_eq!(parameter, op);
                    check(
                        &op,
                        parameter,
                        concat!($name, "_", $tag),
                        |i: usize| ((i % 25) as f32 * 0.25 - 3.).conv::<$ty>(),
                        |x| op.scalar(x),
                        &mut names,
                    );
                }};
            }
            for variant in [SigmoidVariant::Native, SigmoidVariant::Accurate] {
                op!(Sigmoid::new(variant), "sigmoid");
            }
            for variant in [SiluVariant::Native, SiluVariant::Accurate] {
                op!(Silu::new(variant), "silu");
            }
            for variant in [TanhVariant::Native, TanhVariant::Accurate] {
                op!(Tanh::new(variant), "tanh");
            }
        }};
    }
    dtype!(f32, "f32");
    dtype!(f64, "f64");
    dtype!(F16, "f16");
    dtype!(BF16, "bf16");
    assert_eq!(names.len(), 3 * 4 * 2, "configuration must not multiply exports");
}

#[test]
fn rhs_bound_arithmetic_has_one_parameter_and_preserves_both_roles() {
    use clumsy_compute::ops::{
        UAdd,
        UDiv,
        UMul,
        USub,
    };
    let mut names = BTreeSet::new();
    macro_rules! dtype {
        ($ty:ty,$tag:literal) => {{
            let sample = |i: usize| ((i % 13 + 1) as f32 * 0.25).conv::<$ty>();
            let rhs = 0.75f32.conv::<$ty>();
            macro_rules! op {
                ($bound:ident,$name:literal) => {{
                    let op = $bound(rhs);
                    assert_eq!(op.parameter(), rhs);
                    check(
                        &op,
                        rhs,
                        concat!($name, "_", $tag),
                        sample,
                        |x| op.scalar(x),
                        &mut names,
                    );
                }};
            }
            op!(UAdd, "uadd");
            op!(USub, "usub");
            op!(UMul, "umul");
            op!(UDiv, "udiv");
        }};
    }
    dtype!(F16, "f16");
    dtype!(BF16, "bf16");
    dtype!(f32, "f32");
    dtype!(f64, "f64");
    assert_eq!(names.len(), 32);
}

#[cfg(feature = "alloc")]
#[test]
fn preparation_preserves_shapes_and_selects_from_host_work_without_dereferencing_rebound_metadata() {
    use clumsy_compute::DynLayout;
    use clumsy_kernels_unary as unary;
    #[repr(align(64))]
    struct Aligned([f32; 256]);
    let input = Aligned([2.0; 256]);
    let mut output = Aligned([0.0; 256]);
    for (dims, strides, indirect) in [
        (vec![8, 16], vec![16, 1], false),
        (vec![3, 17], vec![24, 1], false),
        (vec![2; 6], vec![121, 59, 28, 13, 5, 2], false),
        (vec![2; 7], vec![364, 121, 59, 28, 13, 5, 2], true),
        (vec![2], vec![u32::MAX as usize + 1], true),
    ] {
        let layout = DynLayout::strided(&dims, &strides).unwrap();
        let prepared = unary::prepare(&layout).unwrap();
        assert_eq!(prepared.output_layout().dims().collect::<Vec<_>>(), dims);
        let work = prepared.work::<f32>().unwrap();
        assert_eq!(work.elements(), layout.numel() as u64);
        let args = prepared.bind(input.0.as_ptr(), output.0.as_mut_ptr(), ());
        assert_eq!(args.is_indirect(), indirect);
        assert_eq!(prepared.metadata().is_empty(), !indirect);
        if indirect {
            // Selection has only numerical addresses/work facts, not a metadata read.
            let rebound = args.with_metadata(core::ptr::without_provenance(0x1000));
            assert_eq!(
                rebound.kernel_for(Backend::Cuda, &Cube, &work).unwrap().name(),
                <Cube as UnaryKernel<f32>>::STRIDED.name()
            );
        }
    }
    let prepared = unary::prepare(&DynLayout::contiguous(&[17]).unwrap()).unwrap();
    let work = prepared.work::<f32>().unwrap();
    let aligned = prepared.bind(input.0.as_ptr(), output.0.as_mut_ptr(), ());
    assert_eq!(
        aligned.kernel_for(Backend::Cuda, &Cube, &work).unwrap().name(),
        <Cube as UnaryKernel<f32>>::CONTIGUOUS.name()
    );
    let misaligned = prepared.bind(input.0.as_ptr().wrapping_add(1), output.0.as_mut_ptr(), ());
    assert_eq!(
        misaligned.kernel_for(Backend::Cuda, &Cube, &work).unwrap().name(),
        <Cube as UnaryKernel<f32>>::CONTIGUOUS.name()
    );
    assert!(
        aligned
            .kernel_for(Backend::Cuda, &Cube, &clumsy_compute::raw_tensor::MapWork::scalar(16))
            .is_err()
    );
    let empty = unary::prepare(&DynLayout::strided(&[usize::MAX, 0, usize::MAX], &[0, 0, 0]).unwrap()).unwrap();
    assert_eq!(empty.work::<f32>().unwrap().elements(), 0);
    assert!(empty.metadata().is_empty());
}

#[cfg(feature = "alloc")]
#[test]
fn grouped_selection_uses_shared_work_and_effective_addresses() {
    use clumsy_compute::DynLayout;
    use clumsy_compute::ops::{
        Abs,
        Tanh,
    };
    use clumsy_kernels_unary as unary;
    let grouped = <Cube as UnaryKernel<f32>>::GROUPED.unwrap();
    let tanh = Tanh::default();
    let dense_tanh = <Tanh as UnaryKernel<f32>>::HIP_CONTIGUOUS_GROUPED.unwrap();
    let general_tanh = <Tanh as UnaryKernel<f32>>::GROUPED.unwrap();
    let dense_abs = <Abs as UnaryKernel<f32>>::CONTIGUOUS_GROUPED.unwrap();
    let general_abs = <Abs as UnaryKernel<f32>>::GROUPED.unwrap();
    assert_ne!(dense_tanh.name(), general_tanh.name());
    assert_ne!(dense_abs.name(), general_abs.name());
    for (dims, strides, expected) in [
        (vec![4096], vec![1], false),
        (vec![65536], vec![1], false),
        (vec![262144], vec![1], true),
        (vec![4096, 256], vec![0, 1], true),
        (vec![4096, 256], vec![1, 4096], false),
        (vec![1048576], vec![2], false),
        (vec![4096, 255], vec![0, 1], false),
    ] {
        let prepared = unary::prepare(&DynLayout::strided(&dims, &strides).unwrap()).unwrap();
        let work = prepared.work::<f32>().unwrap();
        let args = prepared.bind(
            core::ptr::without_provenance::<f32>(0x1000),
            core::ptr::without_provenance_mut::<f32>(0x2000),
            (),
        );
        assert_eq!(
            args.kernel_for(Backend::Cuda, &Cube, &work).unwrap().name() == grouped.name(),
            expected
        );
        assert_eq!(
            args.kernel_for(Backend::Hip, &Cube, &work).unwrap().name(),
            args.kernel_for(Backend::Cuda, &Cube, &work).unwrap().name()
        );
        let abs = if expected {
            if args.is_contiguous() { dense_abs } else { general_abs }
        } else {
            args.kernel(&Abs)
        };
        assert_eq!(args.kernel_for(Backend::Cuda, &Abs, &work).unwrap().name(), abs.name());
        assert_eq!(args.kernel_for(Backend::Hip, &Abs, &work).unwrap().name(), abs.name());
        let args = prepared.bind(
            core::ptr::without_provenance::<f32>(0x1000),
            core::ptr::without_provenance_mut::<f32>(0x2000),
            tanh,
        );
        let standard = if expected { general_tanh } else { args.kernel(&tanh) };
        let hip = if expected && args.is_contiguous() {
            dense_tanh
        } else {
            standard
        };
        assert_eq!(
            args.kernel_for(Backend::Cuda, &tanh, &work).unwrap().name(),
            standard.name()
        );
        assert_eq!(args.kernel_for(Backend::Hip, &tanh, &work).unwrap().name(), hip.name());
        for misaligned in [
            prepared.bind(
                core::ptr::without_provenance::<f32>(0x1004),
                core::ptr::without_provenance_mut::<f32>(0x2000),
                (),
            ),
            prepared.bind(
                core::ptr::without_provenance::<f32>(0x1000),
                core::ptr::without_provenance_mut::<f32>(0x2004),
                (),
            ),
        ] {
            assert_ne!(
                misaligned.kernel_for(Backend::Cuda, &Cube, &work).unwrap().name(),
                grouped.name()
            );
            assert_eq!(
                misaligned.kernel_for(Backend::Hip, &Cube, &work).unwrap().name(),
                misaligned.kernel_for(Backend::Cuda, &Cube, &work).unwrap().name()
            );
            assert_eq!(
                misaligned.kernel_for(Backend::Cuda, &Abs, &work).unwrap().name(),
                misaligned.kernel(&Abs).name()
            );
            assert_eq!(
                misaligned.kernel_for(Backend::Hip, &Abs, &work).unwrap().name(),
                misaligned.kernel(&Abs).name()
            );
        }
    }
    // External metadata need not be accessible to selection after upload.
    let prepared = unary::prepare(&DynLayout::strided(&[2, 262144], &[u32::MAX as usize + 1, 1]).unwrap()).unwrap();
    let work = prepared.work::<f32>().unwrap();
    let args = prepared
        .bind(
            core::ptr::without_provenance::<f32>(0x1000),
            core::ptr::without_provenance_mut::<f32>(0x2000),
            (),
        )
        .with_metadata(core::ptr::without_provenance(0x3000));
    assert!(args.is_indirect());
    assert_eq!(
        args.kernel_for(Backend::Cuda, &Cube, &work).unwrap().name(),
        grouped.name()
    );
    assert_eq!(
        args.kernel_for(Backend::Cuda, &Abs, &work).unwrap().name(),
        general_abs.name()
    );
    assert!(<Cube as UnaryKernel<f64>>::GROUPED.is_none());
    #[repr(align(64))]
    struct Aligned([f32; 288]);
    let bits = [
        0xff80_0000,
        0xffc1_2345,
        0x8000_0000,
        0x8000_0001,
        0xc080_0000,
        0x3f80_0000,
    ];
    let input = Aligned(core::array::from_fn(|i| f32::from_bits(bits[i % bits.len()])));
    for n in [0, 1, 4, 7, 8, 9, 15, 16, 19, 267] {
        let mut output = Aligned([-999.; 288]);
        let args = UnaryArgs::new(input.0.as_ptr(), output.0.as_mut_ptr().wrapping_add(4), n, ());
        unsafe {
            dense_abs.dispatch(args);
        }
        for at in 0..n {
            assert_eq!(output.0[4 + at].to_bits(), input.0[at].to_bits() & 0x7fff_ffff);
        }
        assert!(output.0[..4].iter().chain(&output.0[4 + n..]).all(|&v| v == -999.));
    }
}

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
fn contiguous_plan_launches_the_admitted_jobs_and_refuses_strided_arguments() {
    use clumsy_compute::{
        launch::{
            LaunchContext,
            LaunchDecision,
            LaunchError,
        },
        ops::Abs,
        raw_tensor::MapWork,
    };
    let (gpu, function) = hardware();
    let context = LaunchContext {
        gpu: &gpu,
        function: &function,
    };
    let kernel = <Abs as UnaryKernel<f32>>::CONTIGUOUS;
    let dense = UnaryArgs::<f32>::new(core::ptr::null(), core::ptr::null_mut(), 8193, ());
    assert_eq!(kernel.name(), dense.kernel(&Abs).name());
    assert_eq!(kernel.admission().unwrap()(&dense), Ok(8193));
    let planned = kernel.plan(&dense, &MapWork::scalar(8193), &context);
    assert_eq!(planned, context.linear(8193, 128, 4));
    assert!(matches!(planned, Ok(LaunchDecision::Run(plan)) if plan.work_items == 8193));
    assert!(kernel.plan(&dense, &MapWork::scalar(8192), &context).is_err());

    let empty = UnaryArgs::<f32>::new(core::ptr::null(), core::ptr::null_mut(), 0, ());
    assert_eq!(kernel.admission().unwrap()(&empty), Ok(0));
    assert_eq!(
        kernel.plan(&empty, &MapWork::scalar(0), &context),
        Ok(LaunchDecision::Skip)
    );

    let strided = dense.with_inline(clumsy_compute::element::packet::Axes::<4>::inline(
        &[8193],
        [&[2]],
        clumsy_compute::element::packet::Dividers::CountAndSpans,
    ));
    let refused = Err(LaunchError::InvalidWork("unary contiguous entry requires dense input"));
    assert_eq!(kernel.admission().unwrap()(&strided), refused);
    assert_eq!(
        kernel.plan(&strided, &MapWork::scalar(8193), &context),
        refused.map(|_: u64| LaunchDecision::Skip)
    );
}

#[test]
fn strided_plan_launches_one_admitted_job_per_element_in_every_layout() {
    use clumsy_compute::{
        element::packet::{
            Axes,
            Dividers,
        },
        launch::{
            LaunchContext,
            LaunchDecision,
        },
        ops::Abs,
        raw_tensor::MapWork,
    };
    let (gpu, function) = hardware();
    let context = LaunchContext {
        gpu: &gpu,
        function: &function,
    };
    let kernel = <Abs as UnaryKernel<f32>>::STRIDED;
    let admit = kernel.admission().unwrap();
    let dense = UnaryArgs::<f32>::new(core::ptr::null(), core::ptr::null_mut(), 8193, ());
    let prepared = dense.with_inline(Axes::<4>::inline(&[8193], [&[2]], Dividers::CountAndSpans));
    let projected = dense.with_inline(Axes::<4>::inline(&[8193], [&[2]], Dividers::None));
    // Neither the predicate nor the policy reads the external words.
    let external = dense.with_strides(core::ptr::null(), 1);
    assert_eq!(kernel.name(), prepared.kernel(&Abs).name());
    for args in [dense, prepared, projected, external] {
        assert_eq!(admit(&args), Ok(8193));
        let planned = kernel.plan(&args, &MapWork::scalar(8193), &context);
        assert!(matches!(planned, Ok(LaunchDecision::Run(plan)) if plan.work_items == 8193));
        assert!(kernel.plan(&args, &MapWork::scalar(8192), &context).is_err());
    }

    let empty = UnaryArgs::<f32>::new(core::ptr::null(), core::ptr::null_mut(), 0, ());
    assert_eq!(admit(&empty), Ok(0));
    assert_eq!(
        kernel.plan(&empty, &MapWork::scalar(0), &context),
        Ok(LaunchDecision::Skip)
    );
}
