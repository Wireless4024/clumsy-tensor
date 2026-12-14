#![cfg(feature = "cuda")]
//! Real Tensor::apply submission, not a hand-launched approximation of the API.
use clumsy_compute::{
    Cast,
    CastImpl,
    ops::{
        UAdd,
        UDiv,
        UMul,
        UPowf,
        UPowi,
        USub,
        UnaryOp,
    },
};
use clumsy_tensor::{
    BF16,
    Device,
    DynLayout,
    F8E4M3FN,
    F8E5M2,
    F16,
    Tensor,
    TensorElement,
};

fn bits<T: clumsy_compute::memory::MemoryValue>(value: T) -> u64 {
    assert!(size_of::<T>() <= 8);
    let mut bytes = [0u8; 8];
    unsafe {
        core::ptr::copy_nonoverlapping((&value as *const T).cast::<u8>(), bytes.as_mut_ptr(), size_of::<T>());
    }
    u64::from_le_bytes(bytes)
}

async fn check<T, O>(device: &Device, values: &[T], layout: &DynLayout, offset: usize, op: O)
where
    T: TensorElement + CastImpl<f64> + clumsy_compute::memory::MemoryValue + core::fmt::Debug,
    O: UnaryOp<T, Output = T> + Copy + 'static,
{
    let base = Tensor::from_slice_on(values, &[values.len()], device).await.unwrap();
    let input = base.view(layout.clone(), offset).unwrap();
    let output = input.apply(op).await.unwrap();
    assert_eq!(
        output.layout().dims().collect::<Vec<_>>(),
        layout.dims().collect::<Vec<_>>()
    );
    assert!(output.layout().is_contiguous());
    assert_eq!(output.start_offset(), 0);
    let cpu = output.to_device(&Device::Cpu).await.unwrap();
    let actual = cpu.as_slice::<T>().unwrap();
    for (i, got) in actual.iter().enumerate() {
        let mut index = i;
        let mut at = offset;
        for axis in (0..layout.rank()).rev() {
            at += (index % layout.dim(axis)) * layout.stride(axis);
            index /= layout.dim(axis);
        }
        let expected = op.scalar(values[at]);
        let want = expected.conv::<f64>();
        let actual = (*got).conv::<f64>();
        if want.is_nan() {
            assert!(actual.is_nan());
        } else if want.is_infinite() || want == 0.0 {
            assert_eq!(bits(*got), bits(expected));
        } else {
            // Default CUDA division may differ by <=2 F32 working ULP; Pow's
            // cross-backend/narrow conversion path retains its documented bound.
            let ulps = if size_of::<T>() == 4 { 2 } else { 1 };
            assert!(
                actual.is_finite()
                    && actual.is_sign_negative() == want.is_sign_negative()
                    && bits(*got).abs_diff(bits(expected)) <= ulps,
                "{} index={i}, got={got:?}, expected={expected:?}",
                core::any::type_name::<O>()
            );
        }
    }
    let original = base.to_device(&Device::Cpu).await.unwrap();
    let original = original.as_slice::<T>().unwrap();
    for (a, b) in original.iter().zip(values) {
        assert_eq!(bits(*a), bits(*b));
    }
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn rhs_values_follow_tensor_views_without_a_scalar_tensor() {
    let device = Device::cuda(0).unwrap();
    let mut calls = 0;
    let layouts = [
        (vec![0], vec![1]),
        (vec![], vec![]),
        (vec![17], vec![1]),
        (vec![257], vec![1]),
        (vec![3, 16], vec![24, 1]),
        (vec![3, 17], vec![24, 1]),
        (vec![17, 3], vec![1, 24]),
        (vec![3, 17], vec![0, 1]),
        (vec![2; 6], vec![364, 121, 59, 28, 13, 5]),
        (vec![2; 7], vec![1093, 364, 121, 59, 28, 13, 5]),
    ];
    macro_rules! dtype {
        ($ty:ty,$exponent:ty) => {{
            for (dims, strides) in &layouts {
                for offset in [0usize, 1] {
                    let layout = DynLayout::strided(dims, strides).unwrap();
                    let values: Vec<$ty> = (0..layout.span_elements() + offset + 1)
                        .map(|i| ((i % 13 + 1) as f32 * 0.25).conv())
                        .collect();
                    let rhs = 0.75f32.conv::<$ty>();
                    check(&device, &values, &layout, offset, UAdd(rhs)).await;
                    check(&device, &values, &layout, offset, USub(rhs)).await;
                    check(&device, &values, &layout, offset, UMul(rhs)).await;
                    check(&device, &values, &layout, offset, UDiv(rhs)).await;
                    check(&device, &values, &layout, offset, UPowf(3.25 as $exponent)).await;
                    check(&device, &values, &layout, offset, UPowi(3)).await;
                    calls += 6;
                }
            }
        }};
    }
    dtype!(f32, f32);
    dtype!(f64, f64);
    dtype!(F16, f32);
    dtype!(BF16, f32);
    for offset in [0usize, 1] {
        let layout = DynLayout::contiguous(&[257]).unwrap();
        let e4: Vec<_> = (0..258)
            .map(|i| F8E4M3FN::from_f32_saturating((i % 7 + 1) as f32 * 0.25))
            .collect();
        let e5: Vec<_> = (0..258)
            .map(|i| F8E5M2::from_f32_saturating((i % 7 + 1) as f32 * 0.25))
            .collect();
        check(&device, &e4, &layout, offset, UPowf(0.5f32)).await;
        check(&device, &e4, &layout, offset, UPowi(3)).await;
        check(&device, &e5, &layout, offset, UPowf(0.5f32)).await;
        check(&device, &e5, &layout, offset, UPowi(3)).await;
        calls += 4;
    }
    println!("BOUND_UNARY_TENSOR_CUDA_PASS configurations={calls}");
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn full_width_parameter_bits_and_default_division_policy_reach_the_device() {
    let device = Device::cuda(0).unwrap();
    let x = Tensor::from_slice_on(&[-1.0f64], &[], &device).await.unwrap();
    assert_eq!(
        x.apply(UPowi(u32::MAX))
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap()
            .as_slice::<f64>()
            .unwrap(),
        [-1.]
    );
    let rhs = f64::from_bits(0x3ff0000000000001);
    let x = Tensor::from_slice_on(&[0.0f64], &[], &device).await.unwrap();
    assert_eq!(
        x.apply(UAdd(rhs))
            .await
            .unwrap()
            .to_device(&Device::Cpu)
            .await
            .unwrap()
            .as_slice::<f64>()
            .unwrap()[0]
            .to_bits(),
        rhs.to_bits()
    );
    let x = Tensor::from_slice_on(&[f32::MAX], &[], &device).await.unwrap();
    let actual = x
        .apply(UDiv(f32::MAX))
        .await
        .unwrap()
        .to_device(&Device::Cpu)
        .await
        .unwrap();
    assert_eq!(actual.as_slice::<f32>().unwrap()[0], 1.0);
}
