use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::operation::{
    creation,
    shape,
};
use clumsy_tensor::{
    Device,
    DynLayout,
    Gemm,
    Result,
    Tensor,
};
#[path = "../../clumsy-compute/tests/support/big_decimal_gemm_fixtures.rs"]
mod fixtures;

macro_rules! width {
    ($module:ident,$limbs:literal,$work:literal,$tail:literal) => {
        mod $module {
            use super::*;
            type Decimal = BigDecimal<$limbs>;
            fn integer(value: i64) -> Decimal {
                Decimal::from(BigInteger::from(value))
            }
            fn near(value: i64, tail: i64) -> Decimal {
                let mut unit = BigInteger::<$limbs>::ONE;
                for _ in 0..$tail {
                    unit = unit * BigInteger::TEN;
                }
                Decimal::from_parts(unit * BigInteger::from(value) + BigInteger::from(tail), $tail)
            }
            async fn make(values: &[Decimal], shape: &[usize], device: &Device) -> Result<Tensor> {
                Tensor::from_slice_on(values, shape, device).await
            }
            async fn values(value: &Tensor, expected: &[Decimal]) -> Result<()> {
                let cpu = value.detach().contiguous().await?.to_device(&Device::Cpu).await?;
                assert_eq!(&*cpu.as_slice::<Decimal>()?, expected);
                Ok(())
            }
            async fn forward(device: &Device) -> Result<()> {
                let lhs = make(&[1, 2, 3, 4, 5, 6].map(integer), &[2, 3], device).await?;
                let rhs = make(&[7, 8, 9, 10, 11, 12].map(integer), &[3, 2], device).await?;
                values(&lhs.matmul(&rhs, None).await?, &[58, 64, 139, 154].map(integer)).await?;
                for reduced_precision in [false, true] {
                    for reduced_accumulator_precision in [false, true] {
                        values(
                            &clumsy_tensor::operation::linalg::gemm(
                                &lhs,
                                &rhs,
                                Gemm {
                                    reduced_precision,
                                    reduced_accumulator_precision,
                                },
                            )
                            .await?,
                            &[58, 64, 139, 154].map(integer),
                        )
                        .await?;
                    }
                }
                let f = fixtures::fixture::<$limbs, $work>();
                let count = f.expected.len();
                let lhs = make(&f.lhs, &[count, 1, f.k], device).await?;
                let rhs = make(&f.rhs, &[count, f.k, 1], device).await?;
                let output = lhs.matmul(&rhs, None).await?.to_device(&Device::Cpu).await?;
                for ((actual, expected), label) in output.as_slice::<Decimal>()?.iter().zip(f.expected).zip(f.labels) {
                    assert_eq!(actual.coefficient(), expected.coefficient(), "{label}");
                    assert_eq!(actual.scale(), expected.scale(), "{label}");
                }
                // Products leave the stored scale range, cancel locally, then add one.
                for scale in [i32::MIN, i32::MAX] {
                    let extreme = Decimal::from_parts(BigInteger::ONE, scale);
                    let negative = Decimal::from_parts(BigInteger::NEG_ONE, scale);
                    let lhs = make(&[extreme, extreme, Decimal::ONE], &[1, 3], device).await?;
                    let rhs = make(&[extreme, negative, Decimal::ONE], &[3, 1], device).await?;
                    values(&lhs.matmul(&rhs, None).await?, &[Decimal::ONE]).await?;
                }
                let lhs = make(&[Decimal::from_parts(BigInteger::ONE, i32::MIN)], &[1, 1], device).await?;
                let rhs = make(&[Decimal::TEN], &[1, 1], device).await?;
                let output = lhs.matmul(&rhs, None).await?.to_device(&Device::Cpu).await?;
                assert_eq!(output.as_slice::<Decimal>()?[0].coefficient(), BigInteger::TEN);
                assert_eq!(output.as_slice::<Decimal>()?[0].scale(), i32::MIN);
                Ok(())
            }
            async fn batch(device: &Device, strided: bool) -> Result<()> {
                let mut av = Vec::new();
                let mut bv = Vec::new();
                for a in 0..2 {
                    for r in 0..2 {
                        for k in 0..3 {
                            av.push(near(1 + 6 * a + 3 * r + k, 1));
                        }
                    }
                }
                for b in 0..3 {
                    for k in 0..3 {
                        for c in 0..2 {
                            bv.push(integer(1 + 6 * b + 2 * k + c));
                        }
                    }
                }
                let (a, b) = if strided {
                    let mut storage = vec![integer(99); 33];
                    for batch in 0..2 {
                        for r in 0..2 {
                            for k in 0..3 {
                                storage[2 + 19 * batch + r + 5 * k] = av[6 * batch + 3 * r + k];
                            }
                        }
                    }
                    let a = make(&storage, &[33], device)
                        .await?
                        .view(DynLayout::strided(&[2, 1, 2, 3], &[19, 0, 1, 5])?, 2)?;
                    let mut storage = vec![integer(99); 62];
                    for batch in 0..3 {
                        for k in 0..3 {
                            for c in 0..2 {
                                storage[1 + 23 * batch + 6 * k + 2 * c] = bv[6 * batch + 2 * k + c];
                            }
                        }
                    }
                    let b = make(&storage, &[62], device)
                        .await?
                        .view(DynLayout::strided(&[1, 3, 3, 2], &[0, 23, 6, 2])?, 1)?;
                    (a, b)
                } else {
                    (
                        make(&av, &[2, 1, 2, 3], device).await?,
                        make(&bv, &[1, 3, 3, 2], device).await?,
                    )
                };
                let (a, b) = (a.with_grad()?, b.with_grad()?);
                let output = a.matmul(&b, None).await?;
                assert_eq!(output.layout().dims().collect::<Vec<_>>(), [2, 3, 2, 2]);
                let mut expected = Vec::new();
                let mut seed = Vec::new();
                for batch_a in 0..2 {
                    for batch_b in 0..3 {
                        for r in 0..2 {
                            for c in 0..2 {
                                let mut value = 0;
                                let mut tail = 0;
                                for k in 0..3 {
                                    let a = 1 + 6 * batch_a + 3 * r + k;
                                    let b = 1 + 6 * batch_b + 2 * k + c;
                                    value += a * b;
                                    tail += b;
                                }
                                expected.push(near(value, tail));
                                seed.push(integer(1 + ((batch_a * 3 + batch_b) * 4 + r * 2 + c) % 7));
                            }
                        }
                    }
                }
                values(&output, &expected).await?;
                {
                    use clumsy_tensor::autograd::{
                        self,
                        ConstantOutputs,
                    };
                    let mut backing = vec![Decimal::ZERO; 1 + seed.len() * 2];
                    for (i, &value) in seed.iter().enumerate() {
                        backing[1 + 2 * i] = value;
                    }
                    let seed = make(&backing, &[backing.len()], device)
                        .await?
                        .view(DynLayout::strided(&[2, 3, 2, 2], &[24, 8, 4, 2])?, 1)?
                        .with_grad()?;
                    let gradient = autograd::vjp_graph(&[(&output, &seed)], &[&a, &b], ConstantOutputs::Reject).await?;
                    assert_eq!(gradient[0].layout().dims().collect::<Vec<_>>(), [2, 1, 2, 3]);
                    assert_eq!(gradient[1].layout().dims().collect::<Vec<_>>(), [1, 3, 3, 2]);
                    let mut da = Vec::new();
                    let mut db = Vec::new();
                    for ba in 0..2 {
                        for r in 0..2 {
                            for k in 0..3 {
                                let mut value = 0;
                                for bb in 0..3 {
                                    for c in 0..2 {
                                        let g = 1 + ((ba * 3 + bb) * 4 + r * 2 + c) % 7;
                                        value += g * (1 + 6 * bb + 2 * k + c);
                                    }
                                }
                                da.push(integer(value));
                            }
                        }
                    }
                    for bb in 0..3 {
                        for k in 0..3 {
                            for c in 0..2 {
                                let mut value = 0;
                                let mut tail = 0;
                                for ba in 0..2 {
                                    for r in 0..2 {
                                        let g = 1 + ((ba * 3 + bb) * 4 + r * 2 + c) % 7;
                                        value += (1 + 6 * ba + 3 * r + k) * g;
                                        tail += g;
                                    }
                                }
                                db.push(near(value, tail));
                            }
                        }
                    }
                    values(&gradient[0], &da).await?;
                    values(&gradient[1], &db).await?;
                    let one = creation::ones_like(&a).await?;
                    let tangent = autograd::jvp(&[&output], &[&a], &[&one], ConstantOutputs::Reject).await?;
                    let mut expected = Vec::new();
                    for _ in 0..2 {
                        for bb in 0..3 {
                            for _ in 0..2 {
                                for c in 0..2 {
                                    expected.push(integer((0..3).map(|k| 1 + 6 * bb + 2 * k + c).sum()));
                                }
                            }
                        }
                    }
                    values(&tangent[0], &expected).await?;
                }
                Ok(())
            }
            async fn empty(device: &Device) -> Result<()> {
                for (lhs, rhs, shape) in [
                    (&[2, 0][..], &[0, 3][..], &[2, 3][..]),
                    (&[0, 3], &[3, 2], &[0, 2]),
                    (&[2, 3], &[3, 0], &[2, 0]),
                    (&[0, 2, 3], &[1, 3, 2], &[0, 2, 2]),
                ] {
                    let a = make(&vec![Decimal::ONE; lhs.iter().product()], lhs, device).await?;
                    let b = make(&vec![Decimal::ONE; rhs.iter().product()], rhs, device).await?;
                    let (a, b) = (a.with_grad()?, b.with_grad()?);
                    let output = a.matmul(&b, None).await?;
                    assert_eq!(output.layout().dims().collect::<Vec<_>>(), shape);
                    values(&output, &vec![Decimal::ZERO; shape.iter().product()]).await?;
                    {
                        let gradients = clumsy_tensor::autograd::grad(&output.sum(.., false).await?, &[&a, &b]).await?;
                        values(&gradients[0], &vec![Decimal::ZERO; a.numel()]).await?;
                        values(&gradients[1], &vec![Decimal::ZERO; b.numel()]).await?;
                    }
                }
                Ok(())
            }
            async fn polynomial(input: &Tensor) -> Result<(Tensor, Tensor)> {
                let device = input.device().to_owned();
                let x = input.narrow(0, 0, 1)?.reshape(&[1, 1])?;
                let y = input.narrow(0, 1, 1)?.reshape(&[1, 1])?;
                let one = make(&[Decimal::ONE], &[1, 1], &device).await?;
                let zero = make(&[Decimal::ZERO], &[1, 1], &device).await?;
                let upper = shape::cat(&[&x, &one], 1).await?;
                let lower = shape::cat(&[&zero, &y], 1).await?;
                let matrix = shape::cat(&[&upper, &lower], 0).await?;
                let result = matrix.matmul(&matrix, None).await?.matmul(&matrix, None).await?;
                let weights = make(&[1, 2, 0, 3].map(integer), &[2, 2], &device).await?;
                let loss = result.mul(&weights).await?.sum(.., false).await?;
                Ok((result, loss))
            }
            async fn derivatives(device: &Device) -> Result<()> {
                use clumsy_tensor::autograd::{
                    self,
                    ConstantOutputs,
                };
                let input = make(&[near(1, 1), near(2, -1)], &[2], device)
                    .await?
                    .with_grad()?;
                let (matrix, loss) = polynomial(&input).await?;
                values(&matrix, &[near(1, 3), near(7, -1), Decimal::ZERO, near(8, -12)]).await?;
                values(&loss, &[near(39, -35)]).await?;
                let expected = [near(11, 8), near(46, -38)];
                values(&autograd::grad(&loss, &[&input]).await?[0], &expected).await?;
                let gradient = autograd::grad_graph(&loss, &[&input]).await?;
                values(&gradient[0], &expected).await?;
                let hessian = autograd::jacrev(&[&gradient[0]], &[&input], ConstantOutputs::Allow).await?;
                values(
                    &hessian[0][0],
                    &[near(10, 6), integer(2), integer(2), near(40, -18)],
                )
                .await?;
                let direction = make(&[integer(3), integer(-2)], &[2], device)
                    .await?
                    .with_grad()?;
                let expected_hvp = [near(26, 18), near(-74, 36)];
                values(
                    &autograd::hvp(&loss, &[&input], &[&direction]).await?[0],
                    &expected_hvp,
                )
                .await?;
                let zero = make(&[Decimal::ZERO; 2], &[2], device).await?;
                let coefficients = [&direction, &zero, &zero];
                let series =
                    autograd::taylor_graph(&[&loss], &[&input], &[&coefficients], ConstantOutputs::Reject).await?;
                for (order, expected) in [near(39, -35), near(-59, 100), near(113, -9), integer(3)]
                    .into_iter()
                    .enumerate()
                {
                    values(&series[order][0], &[expected]).await?;
                }
                let retained = autograd::grad(&series[1][0], &[&input, &direction]).await?;
                values(&retained[0], &expected_hvp).await?;
                values(&retained[1], &expected).await?;
                let jet = autograd::jet(
                    &[&input],
                    &[&coefficients],
                    ConstantOutputs::Reject,
                    async |inputs| Ok(vec![polynomial(&inputs[0]).await?.1]),
                )
                .await?;
                for (order, expected) in [near(39, -35), near(-59, 100), near(113, -9), integer(3)]
                    .into_iter()
                    .enumerate()
                {
                    values(&jet[order][0], &[expected]).await?;
                }
                let seed = input.narrow(0, 0, 1)?.reshape(&[])?.sqr().await?;
                let seeded = autograd::vjp_graph(&[(&loss, &seed)], &[&input], ConstantOutputs::Reject).await?;
                values(&seeded[0], &[near(11, 30), near(46, 54)]).await?;
                let left = seeded[0].narrow(0, 0, 1)?.reshape(&[])?;
                values(
                    &autograd::grad(&left, &[&input]).await?[0],
                    &[near(32, 64), near(2, 4)],
                )
                .await?;
                Ok(())
            }
            async fn all(device: &Device) -> Result<()> {
                forward(device).await?;
                batch(device, false).await?;
                batch(device, true).await?;
                empty(device).await?;
                derivatives(device).await?;
                device.synchronize().await?;
                println!(
                    "DECIMAL{}_GEMM_PASS device={device:?} work_limbs={} work_scale_bits=64 fixtures=35",
                    32 * ($limbs + 1),
                    $work
                );
                Ok(())
            }
            #[clumsy_compute_macros::test]
            async fn cpu_decimal_gemm() -> Result<()> {
                all(&Device::Cpu).await
            }
        }
    };
}
width!(decimal128, 3, 9, 18);
width!(decimal512, 15, 33, 100);
