use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
#[cfg(feature = "cuda")]
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    Device,
    Tensor,
};

#[clumsy_compute_macros::test]
async fn cpu_default_division_supports_broadcasting_and_original_integer_behavior() {
    let a = Tensor::from_slice(&[3f32, 6., 9., 12.], &[2, 2]).unwrap();
    let b = Tensor::from_slice(&[2f32, 3.], &[2]).unwrap();
    assert_eq!(a.div(&b).await.unwrap().as_slice::<f32>().unwrap(), [1.5, 2., 4.5, 4.]);
    let x = Tensor::from_slice(&[17u32], &[1]).unwrap();
    let y = Tensor::from_slice(&[2u32], &[1]).unwrap();
    assert_eq!(x.div(&y).await.unwrap().as_slice::<u32>().unwrap(), [8]);
}

#[clumsy_compute_macros::test]
async fn default_division_retains_its_single_identity_and_backward_rule() {
    use clumsy_tensor::TensorMut;
    let a = TensorMut::from_slice(&[6f32, 8.], &[2]).unwrap().with_grad().unwrap();
    let b = TensorMut::from_slice(&[2f32], &[1]).unwrap().with_grad().unwrap();
    let output = a.div(&b).await.unwrap();
    for detach in [true, false] {
        let gradients = if detach {
            backward(&output, None, BackwardMode::Detached).await
        } else {
            backward(&output, None, BackwardMode::Recorded).await
        }
        .unwrap();
        assert_eq!(
            gradients.get(&a).unwrap().unwrap().as_slice::<f32>().unwrap(),
            [0.5, 0.5]
        );
        assert_eq!(gradients.get(&b).unwrap().unwrap().as_slice::<f32>().unwrap(), [-3.5]);
    }
}

/// Cases that separate the evaluation orders of a quotient's derivatives, with
/// the bits PyTorch 2.13.0 returns for them on CPU and CUDA: the divisor's
/// gradient in reverse mode, then forward mode with the divisor's tangent alone
/// and with both tangents. The quotient of the fourth case is out of range and
/// takes every derivative with it; the fifth overflows only in reverse mode.
async fn divisor_gradient(device: &Device) {
    use clumsy_tensor::autograd::{
        ConstantOutputs,
        jvp,
        vjp,
    };
    for (lhs, rhs, seed, expected) in [
        (1e-20f32, 1e-23f32, 1f32, [0xeaa5_6fa5u32, 0xeaa5_6fa5, 0xeaa5_454b]),
        (1e38, 1e20, 1., [0xbc23_d709; 3]),
        (3., 2., 1., [0xbf40_0000, 0xbf40_0000, 0xbe80_0000]),
        (1e38, 1e-10, 1e-30, [0xff80_0000; 3]),
        (1e20, 1e-10, 1e-20, [0xff80_0000, 0xe0ad_78ec, 0xe0ad_78ec]),
    ] {
        let a = Tensor::from_slice_on(&[lhs], &[1], device)
            .await
            .unwrap()
            .with_grad()
            .unwrap();
        let b = Tensor::from_slice_on(&[rhs], &[1], device)
            .await
            .unwrap()
            .with_grad()
            .unwrap();
        let seed = Tensor::from_slice_on(&[seed], &[1], device).await.unwrap();
        let output = a.div(&b).await.unwrap();
        for ((mode, result), expected) in [
            ("vjp", vjp(&[(&output, &seed)], &[&b], ConstantOutputs::Reject).await),
            ("jvp", jvp(&[&output], &[&b], &[&seed], ConstantOutputs::Reject).await),
            (
                "jvp of both",
                jvp(&[&output], &[&a, &b], &[&seed, &seed], ConstantOutputs::Reject).await,
            ),
        ]
        .into_iter()
        .zip(expected)
        {
            let gradient = result.unwrap().remove(0).to_device(&Device::Cpu).await.unwrap();
            assert_eq!(
                gradient.as_slice::<f32>().unwrap()[0].to_bits(),
                expected,
                "{mode} {lhs:e} / {rhs:e} on {device:?}"
            );
        }
    }
    // An approximate forward quotient does not reach the derivative: where CUDA's
    // approximate division returns zero, the tangent is still the full one.
    let a = Tensor::from_slice_on(&[f32::MAX], &[1], device).await.unwrap();
    let b = Tensor::from_slice_on(&[f32::MAX], &[1], device)
        .await
        .unwrap()
        .with_grad()
        .unwrap();
    let one = Tensor::from_slice_on(&[1f32], &[1], device).await.unwrap();
    let output = a.div_custom(&b, clumsy_compute::ops::Policy::Approx).await.unwrap();
    let tangent = jvp(&[&output], &[&b], &[&one], ConstantOutputs::Reject)
        .await
        .unwrap()
        .remove(0)
        .to_device(&Device::Cpu)
        .await
        .unwrap();
    assert_eq!(
        tangent.as_slice::<f32>().unwrap()[0].to_bits(),
        (-(1. / f32::MAX)).to_bits(),
        "approximate forward on {device:?}"
    );
    // BF16 operands take the same order in F32, as the BF16 scalar rule does.
    use clumsy_compute::ops::{
        BinaryBackward,
        Div,
    };
    use clumsy_tensor::{
        BF16,
        DType,
    };
    let (lhs, rhs) = (BF16::from_f32(1e38), BF16::from_f32(1e20));
    let a = Tensor::from_slice_on(&[lhs], &[1], device).await.unwrap();
    let b = Tensor::from_slice_on(&[rhs], &[1], device)
        .await
        .unwrap()
        .with_grad()
        .unwrap();
    let output = a.div(&b).await.unwrap();
    let gradients = backward(&output, None, BackwardMode::Detached).await.unwrap();
    let gradient = gradients.get(&b).unwrap().unwrap();
    let (_, expected) = Div::default().backward(lhs, rhs, BF16::from_f32(lhs.to_f32() / rhs.to_f32()), 1f32);
    assert!(expected < -0.009, "{expected}");
    let expected = if gradient.dtype() == DType::BF16 {
        BF16::from_f32(expected).to_f32()
    } else {
        expected
    };
    let gradient = gradient
        .to_dtype(DType::F32)
        .await
        .unwrap()
        .to_device(&Device::Cpu)
        .await
        .unwrap();
    assert_eq!(
        gradient.as_slice::<f32>().unwrap()[0].to_bits(),
        expected.to_bits(),
        "BF16 on {device:?}"
    );
}
#[clumsy_compute_macros::test]
async fn cpu_divisor_gradient_stays_in_range_with_the_quotient() {
    divisor_gradient(&Device::Cpu).await;
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn cuda_divisor_gradient_stays_in_range_with_the_quotient() {
    divisor_gradient(&Device::cuda(0).unwrap()).await;
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires a HIP device"]
async fn hip_divisor_gradient_stays_in_range_with_the_quotient() {
    divisor_gradient(&Device::hip(0).unwrap()).await;
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn cuda_division_selects_the_leaf_by_policy_within_the_working_range() {
    use clumsy_compute::ops::Policy;
    use clumsy_tensor::{
        BF16,
        F16,
    };
    let gpu = Device::cuda(0).unwrap();
    let len = 65539usize;
    let hash = |i: usize| {
        let mut x = (i as u32).wrapping_mul(747796405).wrapping_add(2891336453);
        x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277803737);
        (x >> 22) ^ x
    };
    let a: Vec<f32> = (0..len)
        .map(|i| {
            let x = hash(i);
            f32::from_bits((x & 0x807fffff) | (((x >> 24) % 180 + 30) << 23))
        })
        .collect();
    let b: Vec<f32> = (0..len)
        .map(|i| f32::from_bits(0x3f000000 | (hash(i + 29) & 0x7fffff)))
        .collect();
    let x = Tensor::from_slice_on(&a, &[len], &gpu).await.unwrap();
    let y = Tensor::from_slice_on(&b, &[len], &gpu).await.unwrap();
    assert_eq!(
        to_le_bytes(&x.div(&y).await.unwrap()).await.unwrap(),
        to_le_bytes(&x.div_custom(&y, Policy::Full).await.unwrap())
            .await
            .unwrap()
    );
    for (policy, approx) in [(Policy::Full, false), (Policy::Approx, true)] {
        let result = x
            .div_custom(&y, policy)
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap();
        let result = result.as_slice::<f32>().unwrap();
        let mut maximum = 0;
        for i in 0..len {
            let expected = a[i] / b[i];
            let error = result[i].to_bits().abs_diff(expected.to_bits());
            maximum = maximum.max(error);
            if approx {
                assert!(error <= 2, "F32 division ULP error {error} at {i}");
            } else {
                assert_eq!(error, 0, "full F32 division at {i}");
            }
        }
        println!("DIV_F32_RANGE_PASS policy={policy:?} values={len} maximum_ulp={maximum}");
        macro_rules! narrow {
            ($ty:ty) => {{
                let a: Vec<$ty> = (0..len).map(|i| <$ty>::from_bits(i as u16)).collect();
                let b: Vec<$ty> = (0..len)
                    .map(|i| <$ty>::from_f32(0.5 + (i % 7) as f32 * 0.125))
                    .collect();
                let x = Tensor::from_slice_on(&a, &[len], &gpu).await.unwrap();
                let y = Tensor::from_slice_on(&b, &[len], &gpu).await.unwrap();
                let result = x
                    .div_custom(&y, policy)
                    .await
                    .unwrap()
                    .to_device(&Device::Cpu)
                    .await
                    .unwrap();
                let result = result.as_slice::<$ty>().unwrap();
                let mut maximum = 0;
                for i in 0..len {
                    // Independent normal oracle: original F32 working divide then narrow.
                    let expected = <$ty>::from_f32(a[i].to_f32() / b[i].to_f32());
                    if expected.to_f32().is_nan() {
                        assert!(result[i].to_f32().is_nan());
                        continue;
                    }
                    let error = result[i].to_bits().abs_diff(expected.to_bits());
                    maximum = maximum.max(error);
                    // One stored ULP for this fixture, not a universal post-conversion bound.
                    if approx {
                        assert!(error <= 1, "{} at {i}: {error} ULP", stringify!($ty));
                    } else {
                        assert_eq!(error, 0, "full {} at {i}", stringify!($ty));
                    }
                }
                println!(
                    "DIV_NARROW_RANGE_PASS policy={policy:?} dtype={} values={len} maximum_ulp={maximum}",
                    stringify!($ty)
                );
            }};
        }
        narrow!(F16);
        narrow!(BF16);
    }
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn cuda_exported_division_selects_the_policy_for_contiguous_and_strided_roles() {
    use clumsy_compute::ops::Policy;
    use clumsy_tensor::{
        BF16,
        DynLayout,
    };
    let gpu = Device::cuda(0).unwrap();
    // MAX/MAX distinguishes the two leaves without a tolerance. Both entries
    // are shared; the launch parameter selects the body on the device.
    for (policy, approx) in [(Policy::Full, false), (Policy::Approx, true)] {
        for len in [1usize, 3, 4, 17, 257, 4099] {
            let values = vec![f32::MAX; 2 * len + 16];
            let backing = Tensor::from_slice_on(&values, &[values.len()], &gpu).await.unwrap();
            for (stride, offset) in [(1usize, 0usize), (1, 1), (2, 0)] {
                let a = backing
                    .view(DynLayout::strided(&[len], &[stride]).unwrap(), offset)
                    .unwrap();
                let result = a
                    .div_custom(&a, policy)
                    .await
                    .unwrap()
                    .to_device(&Device::Cpu)
                    .await
                    .unwrap();
                for value in result.as_slice::<f32>().unwrap().iter() {
                    assert_eq!(
                        value.to_bits(),
                        if approx { 0 } else { 1f32.to_bits() },
                        "{policy:?} len={len} stride={stride}"
                    );
                }
            }
        }
        let x = Tensor::from_slice_on(&[BF16::from_bits(0x7f7f); 34], &[34], &gpu)
            .await
            .unwrap();
        for (stride, offset) in [(1usize, 0usize), (1, 1), (2, 0)] {
            let x = x.view(DynLayout::strided(&[17], &[stride]).unwrap(), offset).unwrap();
            let result = x
                .div_custom(&x, policy)
                .await
                .unwrap()
                .to_device(&Device::Cpu)
                .await
                .unwrap();
            for value in result.as_slice::<BF16>().unwrap().iter() {
                assert_eq!(
                    value.to_bits(),
                    if approx { 0 } else { 0x3f80 },
                    "{policy:?} stride={stride}"
                );
            }
        }
        // F64 has no approximate leaf and stays full under either policy.
        let x = Tensor::from_slice_on(&[f64::MAX; 17], &[17], &gpu).await.unwrap();
        assert_eq!(
            x.div_custom(&x, policy)
                .await
                .unwrap()
                .to_device(&Device::Cpu)
                .await
                .unwrap()
                .as_slice::<f64>()
                .unwrap(),
            [1.; 17]
        );
    }
    println!("DIV_EXPORT_PASS policies=2 roles=2 f64_full=true");
}
