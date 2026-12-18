use clumsy_compute::{
    BigDecimal,
    BigInteger,
    ops::{
        Exp,
        Expm1,
        Tanh,
        TanhSlope,
        TanhVariant,
    },
};
use clumsy_tensor::autograd::{
    self,
    ConstantOutputs,
    TanhSeries,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    no_grad,
};

#[path = "common/decimal_fixture.rs"]
mod decimal_fixture;
use decimal_fixture::value;
macro_rules! width {
    ($module:ident,$n:literal,$fixture:literal,$tail:literal,$bound:literal) => {
        mod $module {
            use super::*;
            type Decimal = BigDecimal<$n>;
            fn integer(n: i64) -> Decimal {
                Decimal::from(BigInteger::from(n))
            }
            async fn scalar(x: Decimal, device: &Device) -> Result<Tensor> {
                Tensor::from_slice_on(&[x], &[], device).await
            }
            async fn host(x: &Tensor) -> Result<Vec<Decimal>> {
                let cpu = x.detach().contiguous().await?.to_device(&Device::Cpu).await?;
                Ok(cpu.as_slice::<Decimal>()?.to_vec())
            }
            async fn exact(x: &Tensor, expected: &[Decimal]) -> Result<()> {
                assert_eq!(host(x).await?, expected);
                Ok(())
            }
            async fn close(x: &Tensor, expected: Decimal) -> Result<()> {
                let tolerance = Decimal::from_parts(BigInteger::ONE, $bound);
                let values = host(x).await?;
                assert_eq!(values.len(), 1);
                assert!(
                    (values[0] - expected).abs()
                        <= tolerance
                            * if expected == Decimal::ZERO {
                                Decimal::ONE
                            } else {
                                expected.abs()
                            },
                    "{:e} != {expected:e}",
                    values[0]
                );
                Ok(())
            }
            async fn forward(device: &Device) -> Result<()> {
                let fixture: serde_json::Value = serde_json::from_str(include_str!($fixture))?;
                for operation in ["exp", "expm1", "tanh", "tanh_slope"] {
                    let cases = fixture["cases"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|c| {
                            c["function"] == operation
                                && c["rounding"] == "HalfEven"
                                && c["precision"] == Decimal::max_precision()
                        })
                        .collect::<Vec<_>>();
                    let inputs = cases.iter().map(|c| value::<$n>(&c["input"])).collect::<Vec<_>>();
                    let expected = cases
                        .iter()
                        .map(|c| value::<$n>(&c["expected"]))
                        .collect::<Vec<_>>();
                    for strided in [false, true] {
                        let input = if strided {
                            let mut backing = vec![integer(99); 2 * inputs.len() + 1];
                            for (i, &x) in inputs.iter().enumerate() {
                                backing[1 + 2 * i] = x;
                            }
                            Tensor::from_slice_on(&backing, &[backing.len()], device)
                                .await?
                                .view(DynLayout::strided(&[inputs.len()], &[2])?, 1)?
                        } else {
                            Tensor::from_slice_on(&inputs, &[inputs.len()], device).await?
                        };
                        let output = match operation {
                            "exp" => input.exp().await?,
                            "expm1" => input.expm1().await?,
                            "tanh" => input.apply(Tanh::new(TanhVariant::Accurate)).await?,
                            _ => input.apply(TanhSlope).await?,
                        };
                        assert_eq!(
                            output.dtype(),
                            if $n == 3 {
                                DType::DECIMAL128
                            } else {
                                DType::DECIMAL512
                            }
                        );
                        assert!(output.device().same_device(&input.device()));
                        exact(&output, &expected).await?;
                    }
                }
                let empty = Tensor::from_slice_on(&[] as &[Decimal], &[0], device).await?;
                assert_eq!(empty.exp().await?.numel(), 0);
                assert_eq!(empty.apply(TanhSlope).await?.numel(), 0);
                Ok(())
            }
            async fn derivatives(device: &Device) -> Result<()> {
                let zero = scalar(Decimal::ZERO, device).await?;
                let one = scalar(Decimal::ONE, device).await?.with_grad()?;
                let x = scalar(Decimal::ZERO, device).await?.with_grad()?;
                let y = x.apply(Tanh::new(TanhVariant::Accurate)).await?;
                let first = autograd::grad_graph(&y, &[&x]).await?;
                let second = autograd::grad_graph(&first[0], &[&x]).await?;
                exact(&first[0], &[Decimal::ONE]).await?;
                exact(&second[0], &[Decimal::ZERO]).await?;
                exact(&autograd::grad(&second[0], &[&x]).await?[0], &[integer(-2)]).await?;
                let coefficients = [&one, &zero, &zero, &zero, &zero];
                let default = x.apply(Tanh::default()).await?;
                let default_taylor =
                    autograd::taylor(&[&default], &[&x], &[&coefficients], ConstantOutputs::Reject).await?;
                let taylor = no_grad(autograd::taylor_graph(
                    &[&y],
                    &[&x],
                    &[&coefficients],
                    ConstantOutputs::Reject,
                ))
                .await?;
                for k in 0..=5 {
                    exact(&default_taylor[k][0], &host(&taylor[k][0]).await?).await?;
                }
                let expected = [
                    Decimal::ZERO,
                    Decimal::ONE,
                    Decimal::ZERO,
                    Decimal::NEG_ONE / integer(3),
                    Decimal::ZERO,
                    integer(2) / integer(15),
                ];
                for (k, want) in expected.iter().enumerate() {
                    close(&taylor[k][0], *want).await?;
                }
                close(
                    &autograd::grad(&taylor[3][0], &[&one]).await?[0],
                    Decimal::NEG_ONE,
                )
                .await?;
                // A returned slope graph remains valid input to the automatic Taylor plan.
                let short = [&one, &zero];
                let slope_series = autograd::taylor(&[&first[0]], &[&x], &[&short], ConstantOutputs::Reject).await?;
                exact(&slope_series[0][0], &[Decimal::ONE]).await?;
                exact(&slope_series[1][0], &[Decimal::ZERO]).await?;
                close(&slope_series[2][0], Decimal::NEG_ONE).await?;

                let fixture: serde_json::Value = serde_json::from_str(include_str!($fixture))?;
                let expected_slope = value::<$n>(
                    &fixture["cases"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|c| {
                            c["function"] == "tanh_slope" && c["label"] == "saturated" && c["rounding"] == "HalfEven"
                        })
                        .unwrap()["expected"],
                );
                let tail = scalar(integer($tail), device).await?.with_grad()?;
                let saturated = tail.apply(Tanh::new(TanhVariant::Accurate)).await?;
                exact(&saturated, &[Decimal::ONE]).await?;
                assert!(expected_slope > Decimal::ZERO);
                exact(&autograd::grad(&saturated, &[&tail]).await?[0], &[expected_slope]).await?;
                let tangent = autograd::jvp(&[&saturated], &[&tail], &[&one], ConstantOutputs::Reject).await?;
                exact(&tangent[0], &[expected_slope]).await?;
                let higher = autograd::grad_graph(&saturated, &[&tail]).await?;
                close(
                    &autograd::grad(&higher[0], &[&tail]).await?[0],
                    integer(-2) * expected_slope,
                )
                .await?;
                let retained =
                    autograd::taylor_graph(&[&saturated], &[&tail], &[&short], ConstantOutputs::Reject).await?;
                exact(&retained[1][0], &[expected_slope]).await?;
                close(
                    &autograd::grad(&retained[1][0], &[&tail]).await?[0],
                    integer(-2) * expected_slope,
                )
                .await?;

                let reference = fixture["cases"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|c| {
                        c["function"] == "exp" && c["label"] == "negative_far_tail" && c["rounding"] == "HalfEven"
                    })
                    .unwrap();
                let negative = scalar(value::<$n>(&reference["input"]), device)
                    .await?
                    .with_grad()?;
                let em1 = negative.apply(Expm1).await?;
                exact(&em1, &[Decimal::NEG_ONE]).await?;
                let expected = value::<$n>(&reference["expected"]);
                assert!(expected > Decimal::ZERO);
                exact(&negative.exp().await?, &[expected]).await?;
                exact(&autograd::grad(&em1, &[&negative]).await?[0], &[expected]).await?;
                let series = autograd::taylor_graph(&[&em1], &[&negative], &[&short], ConstantOutputs::Reject).await?;
                exact(&series[1][0], &[expected]).await?;
                exact(&series[2][0], &[expected / Decimal::TWO]).await?;
                exact(
                    &autograd::grad(&series[1][0], &[&negative]).await?[0],
                    &[expected],
                )
                .await?;
                let ex = negative.apply(Exp).await?;
                exact(&autograd::grad(&ex, &[&negative]).await?[0], &[expected]).await?;

                let mut cache = TanhSeries::new(2)?;
                cache.push(x.clone()).await?;
                let bad = Tensor::from_slice_on(&[Decimal::ONE; 2], &[2], device).await?;
                assert!(cache.push(bad).await.is_err());
                assert_eq!(cache.coefficients().len(), 1);
                cache.push(one).await?;
                cache.push(zero).await?;
                assert_eq!(cache.coefficients().len(), 3);
                Ok(())
            }
            async fn curved(device: &Device) -> Result<()> {
                let fixture: serde_json::Value = serde_json::from_str(include_str!($fixture))?;
                let reference = |operation: &str| {
                    value::<$n>(
                        &fixture["cases"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .find(|c| {
                                c["label"] == "fraction" && c["function"] == operation && c["rounding"] == "HalfEven"
                            })
                            .unwrap()["expected"],
                    )
                };
                let e = reference("exp");
                let y = reference("tanh");
                let s = reference("tanh_slope");
                let d2 = integer(-2) * y * s;
                let d3 = integer(4) * y * y * s - integer(2) * s * s;
                let d4 = integer(16) * y * s * s - integer(8) * y * y * y * s;
                let a_value = "0.2".parse::<Decimal>()?.exact_add(Decimal::from_parts(
                    BigInteger::ONE,
                    Decimal::max_precision() as i32 - 8,
                ))?;
                let b_value = "-0.3".parse::<Decimal>()?;
                let c_value = "0.4".parse::<Decimal>()?;
                let x = scalar("0.125".parse::<Decimal>()?, device).await?.with_grad()?;
                let a = scalar(a_value, device).await?.with_grad()?;
                let b = scalar(b_value, device).await?.with_grad()?;
                let c = scalar(c_value, device).await?.with_grad()?;
                let coefficients = [&a, &b, &c];
                for operation in ["exp", "expm1", "tanh", "tanh_slope"] {
                    let (output, derivative) = match operation {
                        "exp" => (x.exp().await?, [e, e, e]),
                        "expm1" => (x.expm1().await?, [e, e, e]),
                        "tanh" => (x.apply(Tanh::default()).await?, [s, d2, d3]),
                        _ => (x.apply(TanhSlope).await?, [d2, d3, d4]),
                    };
                    let expected = [
                        derivative[0] * a_value,
                        derivative[0] * b_value + derivative[1] * a_value * a_value / integer(2),
                        derivative[0] * c_value
                            + derivative[1] * a_value * b_value
                            + derivative[2] * a_value * a_value * a_value / integer(6),
                    ];
                    let series =
                        autograd::taylor_graph(&[&output], &[&x], &[&coefficients], ConstantOutputs::Reject).await?;
                    for k in 1..=3 {
                        close(&series[k][0], expected[k - 1]).await?;
                    }
                    close(
                        &autograd::grad(&series[3][0], &[&b]).await?[0],
                        derivative[1] * a_value,
                    )
                    .await?;
                    let terminal = autograd::vjp(&[(&output, &a)], &[&x], ConstantOutputs::Reject).await?;
                    let graph = autograd::vjp_graph(&[(&output, &a)], &[&x], ConstantOutputs::Reject).await?;
                    let tangent = autograd::jvp(&[&output], &[&x], &[&a], ConstantOutputs::Reject).await?;
                    for result in [&terminal[0], &graph[0], &tangent[0]] {
                        close(result, expected[0]).await?;
                    }
                    close(&autograd::grad(&graph[0], &[&a]).await?[0], derivative[0]).await?;
                }
                // Negative saturation keeps the even slope and flips its next derivative.
                let negative = scalar(integer(-$tail), device).await?.with_grad()?;
                let output = negative.apply(Tanh::default()).await?;
                let reference = value::<$n>(
                    &fixture["cases"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|c| {
                            c["function"] == "tanh_slope"
                                && c["label"] == "negative_saturated"
                                && c["rounding"] == "HalfEven"
                        })
                        .unwrap()["expected"],
                );
                let gradient = autograd::grad_graph(&output, &[&negative]).await?;
                exact(&gradient[0], &[reference]).await?;
                close(
                    &autograd::grad(&gradient[0], &[&negative]).await?[0],
                    integer(2) * reference,
                )
                .await?;
                Ok(())
            }
            async fn check(device: Device) -> Result<()> {
                forward(&device).await?;
                derivatives(&device).await?;
                curved(&device).await?;
                println!("DECIMAL{}_ELEMENTARY_PASS device={device:?}", 32 * ($n + 1));
                Ok(())
            }
            #[clumsy_compute_macros::test]
            async fn cpu() -> Result<()> {
                check(Device::Cpu).await
            }
        }
    };
}
width!(
    decimal128,
    3,
    "../../clumsy-compute/tests/fixtures/big_decimal_elementary_128.json",
    40,
    23
);
width!(
    decimal512,
    15,
    "../../clumsy-compute/tests/fixtures/big_decimal_elementary_512.json",
    200,
    139
);

#[clumsy_compute_macros::test]
async fn primitive_native_tanh_remains_rejected() -> Result<()> {
    let x = Tensor::from_slice_on(&[0.25f64], &[], &Device::Cpu)
        .await?
        .with_grad()?;
    let one = creation::ones_like(&x).await?;
    let output = x.apply(Tanh::new(TanhVariant::Native)).await?;
    let coefficients = [&one];
    assert!(
        autograd::taylor(&[&output], &[&x], &[&coefficients], ConstantOutputs::Reject)
            .await
            .is_err()
    );
    Ok(())
}
