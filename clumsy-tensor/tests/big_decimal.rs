use clumsy_compute::{
    BigDecimal,
    BigInteger,
    ops::{
        Abs,
        Cube,
        Identity,
        Neg,
        Sqr,
        UAdd,
        UDiv,
        UMul,
        USub,
    },
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::{
    Device,
    DynLayout,
    Tensor,
    TensorMut,
};
#[path = "../../clumsy-compute/tests/support/big_decimal_fixtures.rs"]
mod fixtures;
macro_rules! width {
    ($module:ident,$limbs:literal) => {
        mod $module {
            use super::*;
            type Decimal = BigDecimal<$limbs>;

            fn positions(layout: &DynLayout, offset: usize) -> Vec<usize> {
                (0..layout.numel())
                    .map(|mut index| {
                        let mut at = offset;
                        for axis in (0..layout.rank()).rev() {
                            at += (index % layout.dim(axis)) * layout.stride(axis);
                            index /= layout.dim(axis);
                        }
                        at
                    })
                    .collect()
            }
            async fn check(device: Device) {
                let cases = fixtures::cases::<$limbs>();
                let layouts = [
                    (vec![96], vec![1], 0),
                    (vec![12, 8], vec![1, 12], 0),
                    (vec![2; 7], vec![729, 243, 81, 27, 9, 3, 1], 1),
                ];
                let mut compared = 0;
                for (dims, strides, offset) in layouts {
                    let layout = DynLayout::strided(&dims, &strides).unwrap();
                    let count = layout.span_elements() + offset;
                    let left: Vec<_> = (0..count).map(|i| cases[i % cases.len()].a).collect();
                    let right: Vec<_> = (0..count).map(|i| cases[i % cases.len()].b).collect();
                    let a = Tensor::from_slice_on(&left, &[count], &device)
                        .await
                        .unwrap()
                        .view(layout.clone(), offset)
                        .unwrap();
                    let b = Tensor::from_slice_on(&right, &[count], &device)
                        .await
                        .unwrap()
                        .view(layout.clone(), offset)
                        .unwrap();
                    let indices = positions(&layout, offset);
                    let outputs = [
                        a.add(&b).await.unwrap(),
                        a.sub(&b).await.unwrap(),
                        a.mul(&b).await.unwrap(),
                        a.div(&b).await.unwrap(),
                        a.apply(Neg).await.unwrap(),
                        a.apply(Abs).await.unwrap(),
                        a.apply(Sqr).await.unwrap(),
                        a.apply(Cube).await.unwrap(),
                    ];
                    for (operation, output) in outputs.into_iter().enumerate() {
                        assert_eq!(output.dtype(), <Decimal as clumsy_compute::Scalar>::DTYPE);
                        assert_eq!(output.layout().dims().collect::<Vec<_>>(), dims);
                        let cpu = output.to_device(&Device::Cpu).await.unwrap();
                        for (actual, index) in cpu.as_slice::<Decimal>().unwrap().iter().zip(&indices) {
                            fixtures::assert_parts(*actual, cases[*index % cases.len()].expected[operation]);
                            compared += 1;
                        }
                    }
                    for output in [
                        a.apply(Identity).await.unwrap(),
                        a.copy().await.unwrap(),
                        a.contiguous().await.unwrap(),
                    ] {
                        let cpu = output.to_device(&Device::Cpu).await.unwrap();
                        for (actual, index) in cpu.as_slice::<Decimal>().unwrap().iter().zip(&indices) {
                            fixtures::assert_parts(*actual, left[*index]);
                        }
                    }
                    let comparisons = [
                        a.eq(&b).await.unwrap(),
                        a.ne(&b).await.unwrap(),
                        a.lt(&b).await.unwrap(),
                        a.le(&b).await.unwrap(),
                        a.gt(&b).await.unwrap(),
                        a.ge(&b).await.unwrap(),
                    ];
                    for (operation, output) in comparisons.into_iter().enumerate() {
                        let cpu = output.to_device(&Device::Cpu).await.unwrap();
                        for (actual, index) in cpu.as_slice::<u8>().unwrap().iter().zip(&indices) {
                            let ordering = cases[*index % cases.len()].comparison;
                            let expected = [
                                ordering == 0,
                                ordering != 0,
                                ordering < 0,
                                ordering <= 0,
                                ordering > 0,
                                ordering >= 0,
                            ][operation];
                            assert_eq!(*actual, u8::from(expected));
                            compared += 1;
                        }
                    }
                    for (maximum, output) in [
                        (true, a.maximum(&b).await.unwrap()),
                        (false, a.minimum(&b).await.unwrap()),
                    ] {
                        let cpu = output.to_device(&Device::Cpu).await.unwrap();
                        for (actual, index) in cpu.as_slice::<Decimal>().unwrap().iter().zip(&indices) {
                            let case = &cases[*index % cases.len()];
                            let expected = if (case.comparison >= 0) == maximum {
                                case.a
                            } else {
                                case.b
                            };
                            assert_eq!(*actual, expected);
                            compared += 1;
                        }
                    }
                    let one = creation::ones_like(&a)
                        .await
                        .unwrap()
                        .contiguous()
                        .await
                        .unwrap()
                        .to_device(&Device::Cpu)
                        .await
                        .unwrap();
                    assert!(
                        one.as_slice::<Decimal>()
                            .unwrap()
                            .iter()
                            .all(|v| *v == Decimal::ONE)
                    );
                }
                // A full-width decimal parameter must survive the native launch argument ABI.
                let case = &cases[40];
                let input = TensorMut::full(case.a, &[257], &device).await.unwrap();
                let outputs = [
                    input.apply(UAdd(case.b)).await.unwrap(),
                    input.apply(USub(case.b)).await.unwrap(),
                    input.apply(UMul(case.b)).await.unwrap(),
                    input.apply(UDiv(case.b)).await.unwrap(),
                ];
                for (operation, output) in outputs.into_iter().enumerate() {
                    let cpu = output.to_device(&Device::Cpu).await.unwrap();
                    for value in cpu.as_slice::<Decimal>().unwrap().iter() {
                        fixtures::assert_parts(*value, case.expected[operation]);
                        compared += 1;
                    }
                }
                let mut filled = TensorMut::full(Decimal::ZERO, &[17], &device).await.unwrap();
                filled.fill(case.a).await.unwrap();
                let cpu = filled.to_device(&Device::Cpu).await.unwrap();
                for value in cpu.as_slice::<Decimal>().unwrap().iter() {
                    fixtures::assert_parts(*value, case.a);
                }
                let scalar = Tensor::from_slice_on(&[Decimal::ONE], &[], &device)
                    .await
                    .unwrap();
                let broadcast = scalar.broadcast_as(&[3, 17]).unwrap();
                let six = Tensor::from_slice_on(&[BigDecimal::from(BigInteger::<$limbs>::from(6))], &[], &device)
                    .await
                    .unwrap();
                let quotient = broadcast
                    .div(&six)
                    .await
                    .unwrap()
                    .to_device(&Device::Cpu)
                    .await
                    .unwrap();
                for value in quotient.as_slice::<Decimal>().unwrap().iter() {
                    fixtures::assert_parts(*value, cases[0].expected[3]);
                }
                let empty = TensorMut::full(Decimal::ZERO, &[0], &device).await.unwrap();
                assert_eq!(empty.add(&empty).await.unwrap().numel(), 0);
                assert_eq!(empty.apply(Neg).await.unwrap().numel(), 0);
                assert_eq!(empty.copy().await.unwrap().numel(), 0);
                println!(
                    "DECIMAL{}_TENSOR_PASS device={device:?} comparisons={compared}",
                    32 * ($limbs + 1)
                );
            }
            #[clumsy_compute_macros::test]
            async fn cpu_tensor_arithmetic_and_transport() {
                check(Device::Cpu).await;
            }

            #[cfg(any(feature = "cuda", feature = "hip"))]
            async fn missing_native_kernel(device: Device, backend: clumsy_kernels::BackendKey) {
                for module in clumsy_kernels::MODULES {
                    assert!(
                        clumsy_kernels::catalogue::with_variant(module, backend, |_, variant| {
                            variant.is_none_or(|variant| variant.symbols().iter()
                                .all(|symbol| !symbol.name.contains("decimal")))
                        }),
                        "{} exports a decimal kernel",
                        module.name()
                    );
                }
                let input = Tensor::from_slice_on(&[Decimal::ONE], &[1], &device).await.unwrap();
                let error = input.add(&input).await.expect_err("decimal GPU arithmetic needs an exported kernel");
                assert!(
                    matches!(error.downcast_ref::<clumsy_kernels::SymbolError>(),
                        Some(clumsy_kernels::SymbolError::Missing { module: "binary", name })
                            if name.contains(concat!("_", stringify!($module)))),
                    "{error:#}"
                );
                // A missing entry must not poison the device or affect ordinary arithmetic.
                let value = Tensor::from_slice_on(&[1f32], &[1], &device).await.unwrap();
                let sum = value.add(&value).await.unwrap().to_device(&Device::Cpu).await.unwrap();
                assert_eq!(sum.as_slice::<f32>().unwrap(), [2f32]);
            }
            #[cfg(feature = "cuda")]
            #[clumsy_compute_macros::test]
            #[ignore = "requires CUDA and current built-in images"]
            async fn cuda_missing_decimal_kernel() {
                missing_native_kernel(Device::cuda(0).unwrap(), clumsy_kernels::BackendKey::CUDA).await;
            }
            #[cfg(feature = "hip")]
            #[clumsy_compute_macros::test]
            #[ignore = "requires HIP and current built-in images"]
            async fn hip_missing_decimal_kernel() {
                missing_native_kernel(Device::hip(0).unwrap(), clumsy_kernels::BackendKey::HIP).await;
            }
        }
    };
}
width!(decimal128, 3);
width!(decimal512, 15);
