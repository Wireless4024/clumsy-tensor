//! The shared F64 scalar-division policy through actual Tensor submission.
use clumsy_compute::ops::{
    NumericalPolicy,
    UDiv,
};
use clumsy_tensor::{
    Device,
    DynLayout,
    Tensor,
};

async fn check(device: &Device) {
    let values = [
        0.0f64,
        -0.0,
        1.0,
        -1.0,
        0.3,
        -0.3,
        7.0,
        -7.0,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let base = Tensor::from_slice_on(&values, &[values.len()], device).await.unwrap();
    for (dims, strides) in [
        (vec![values.len()], vec![1]),
        (vec![7], vec![2]),
        (vec![2, values.len()], vec![0, 1]),
    ] {
        let layout = DynLayout::strided(&dims, &strides).unwrap();
        let input = base.view(layout.clone(), 0).unwrap();
        for rhs in [
            1.25f64,
            0.75,
            -3.0,
            0.0,
            -0.0,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ] {
            let output = input
                .apply(UDiv(rhs))
                .await
                .unwrap()
                .to_device(&Device::Cpu)
                .await
                .unwrap();
            let divisor = Tensor::from_slice_on(&[rhs], &[], device).await.unwrap();
            let binary = input
                .div(&divisor)
                .await
                .unwrap()
                .to_device(&Device::Cpu)
                .await
                .unwrap();
            let output = output.as_slice::<f64>().unwrap();
            let binary = binary.as_slice::<f64>().unwrap();
            for (i, (&got, &divided)) in output.iter().zip(binary.iter()).enumerate() {
                let mut index = i;
                let mut at = 0;
                for axis in (0..layout.rank()).rev() {
                    at += (index % layout.dim(axis)) * layout.stride(axis);
                    index /= layout.dim(axis);
                }
                let x = values[at];
                let quotient = x / rhs;
                let expected = if NumericalPolicy::default().prefer_torch() {
                    x * (1.0 / rhs)
                } else {
                    quotient
                };
                if expected.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), expected.to_bits(), "scalar rhs={rhs:?} x={x:?}");
                }
                if quotient.is_nan() {
                    assert!(divided.is_nan());
                } else {
                    assert_eq!(divided.to_bits(), quotient.to_bits(), "binary rhs={rhs:?} x={x:?}");
                }
            }
        }
    }
}

#[clumsy_compute_macros::test]
async fn cpu_scalar_division_follows_policy_without_changing_binary_division() {
    check(&Device::Cpu).await;
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn images() -> Vec<clumsy_kernels::Image> {
    let path =
        std::env::var("CLUMSY_TEST_KERNEL_IMAGES").expect("set CLUMSY_TEST_KERNEL_IMAGES to the rebuilt arity images");
    clumsy_kernels::Image::from_directory(std::path::Path::new(&path)).unwrap()
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA arity images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_scalar_division_follows_policy_without_changing_binary_division() {
    check(&Device::cuda_with_images(0, images()).unwrap()).await;
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP arity images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_scalar_division_follows_policy_without_changing_binary_division() {
    check(&Device::hip_with_images(0, images()).unwrap()).await;
}
