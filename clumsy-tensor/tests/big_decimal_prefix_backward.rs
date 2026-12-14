//! Retained adjacent coefficient histories against the existing Arb fixtures.
use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
    autograd::{
        self,
        ConstantOutputs,
    },
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
#[path = "common/decimal_fixture.rs"]
mod decimal_fixture;
use decimal_fixture::value;
async fn prefix(input: &Tensor, first: u32, end: u32, function: &str) -> Result<Vec<Tensor>> {
    match function {
        "log_gamma" => input.log_gamma_coefficients(first, end).await,
        "zeta" => input.zeta_coefficients(first, end, false).await,
        "deflated_zeta" => input.zeta_coefficients(first, end, true).await,
        _ => unreachable!(),
    }
}
fn order_error<T>(result: Result<T>) {
    let message = format!("{:#}", result.err().expect("expected exhausted derivative"));
    assert!(message.contains("order exceeds"), "{message}");
}
macro_rules! width {
    ($module:ident,$n:literal,$fixture:literal) => {
        mod $module {
            use super::*;
            type Decimal = BigDecimal<$n>;
            fn integer(n: u32) -> Decimal {
                Decimal::from(BigInteger::from(n))
            }
            async fn scalar(value: Decimal, device: &Device, tracked: bool) -> Result<Tensor> {
                let tensor = Tensor::from_slice_on(&[value], &[], device).await?;
                if tracked { tensor.with_grad() } else { Ok(tensor) }
            }
            async fn host(tensor: &Tensor, device: &Device) -> Result<Decimal> {
                assert!(tensor.device().same_device(&device.as_ref()));
                assert_eq!(tensor.numel(), 1);
                Ok(tensor
                    .detach()
                    .contiguous()
                    .await?
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<Decimal>()?[0])
            }
            async fn check(tensor: &Tensor, expected: Decimal, device: &Device) -> Result<Decimal> {
                let actual = host(tensor, device).await?;
                let gate = Decimal::from_parts(BigInteger::ONE, Decimal::max_precision() as i32 - 5);
                if expected == Decimal::ZERO {
                    assert_eq!(actual, expected);
                } else {
                    assert!(
                        (actual - expected).abs() <= gate * expected.abs(),
                        "{actual:e} != {expected:e}"
                    );
                }
                Ok(actual)
            }
            pub async fn run(device: &Device) -> Result<()> {
                let fixture: serde_json::Value = serde_json::from_str(include_str!($fixture))?;
                for (index, first, end) in [(0, 1, 3), (3, 2, 3), (5, 1, 3)] {
                    let start = std::time::Instant::now();
                    let case = &fixture["cases"][index];
                    let function = case["function"].as_str().unwrap();
                    let input_value = value::<$n>(&case["input"]);
                    let reference_first = case["first"].as_u64().unwrap() as u32;
                    let coefficient = |degree: u32| value::<$n>(&case["expected"][(degree - reference_first) as usize]);
                    // The prefix center and both cotangents are produced from original leaves.
                    let root = scalar(input_value / integer(2), device, true).await?;
                    let center = root.mul_scalar(integer(2)).await?;
                    let a = scalar(integer(3), device, true).await?;
                    let b = scalar(Decimal::ZERO, device, true).await?;
                    let seed = a.sqr().await?;
                    let zero_seed = b.mul_scalar(integer(3)).await?;
                    let coefficients = prefix(&center, first, end, function).await?;
                    let mut saved = Vec::new();
                    for (at, tensor) in coefficients.iter().enumerate() {
                        assert!(tensor.requires_grad());
                        saved.push(check(tensor, coefficient(first + at as u32), device).await?);
                    }
                    let outputs = [
                        (&coefficients[0], &seed),
                        (coefficients.last().unwrap(), &zero_seed),
                    ];
                    let expected = ((integer(9) * coefficient(first + 1)) * integer(first + 1)) * integer(2);
                    let detached = autograd::vjp(&outputs, &[&root], REJECT).await?;
                    assert!(!detached[0].requires_grad());
                    let first_value = check(&detached[0], expected, device).await?;
                    // A detached sweep must not poison the following graph-producing sweep.
                    let recorded = clumsy_tensor::no_grad(autograd::vjp_graph(&outputs, &[&root], REJECT)).await?;
                    assert!(recorded[0].requires_grad());
                    assert_eq!(check(&recorded[0], expected, device).await?, first_value);
                    let later = autograd::grad(&recorded[0], &[&root, &a, &b]).await?;
                    check(
                        &later[0],
                        ((integer(9) * coefficient(first + 2)) * integer(first + 2)) * integer(first + 1) * integer(4),
                        device,
                    )
                    .await?;
                    check(
                        &later[1],
                        ((integer(6) * coefficient(first + 1)) * integer(first + 1)) * integer(2),
                        device,
                    )
                    .await?;
                    let zero_seed_derivative = check(
                        &later[2],
                        ((integer(3) * coefficient(end + 1)) * integer(end + 1)) * integer(2),
                        device,
                    )
                    .await?;
                    assert_ne!(
                        zero_seed_derivative,
                        Decimal::ZERO,
                        "tracked zero cotangent lost its producer"
                    );
                    let zero_interior =
                        autograd::vjp_graph(&[(&coefficients[0], &zero_seed)], &[&root], REJECT).await?;
                    assert!(zero_interior[0].requires_grad());
                    check(&zero_interior[0], Decimal::ZERO, device).await?;
                    let interior_seed_gradient = autograd::grad(&zero_interior[0], &[&b]).await?;
                    let interior_seed_value = check(
                        &interior_seed_gradient[0],
                        ((integer(3) * coefficient(first + 1)) * integer(first + 1)) * integer(2),
                        device,
                    )
                    .await?;
                    assert_ne!(
                        interior_seed_value,
                        Decimal::ZERO,
                        "adjacent coefficient pruned a tracked zero cotangent"
                    );
                    let repeated = autograd::vjp(&outputs, &[&root], REJECT).await?;
                    assert_eq!(host(&repeated[0], device).await?, first_value);
                    let tangent = autograd::jvp_graph(&[&coefficients[0]], &[&root], &[&seed], REJECT).await?;
                    check(&tangent[0], expected, device).await?;
                    let seed_gradient = autograd::grad(&tangent[0], &[&a]).await?;
                    check(
                        &seed_gradient[0],
                        ((integer(6) * coefficient(first + 1)) * integer(first + 1)) * integer(2),
                        device,
                    )
                    .await?;
                    let one = scalar(Decimal::ONE, device, false).await?;
                    let zero = scalar(Decimal::ZERO, device, false).await?;
                    let series =
                        autograd::taylor_graph(&[&coefficients[0]], &[&root], &[&[&one, &zero]], REJECT).await?;
                    check(
                        &series[1][0],
                        coefficient(first + 1) * integer(first + 1) * integer(2),
                        device,
                    )
                    .await?;
                    check(
                        &series[2][0],
                        coefficient(first + 2) * integer(first + 2) * integer(first + 1) * integer(2),
                        device,
                    )
                    .await?;
                    for (tensor, expected) in coefficients.iter().zip(saved) {
                        assert_eq!(host(tensor, device).await?, expected);
                    }
                    assert_eq!(host(&root, device).await?, input_value / integer(2));
                    assert_eq!(host(&a, device).await?, integer(3));
                    assert_eq!(host(&b, device).await?, Decimal::ZERO);
                    let plain = clumsy_tensor::no_grad(prefix(&center, first, end, function)).await?;
                    assert!(plain.iter().all(|value| !value.requires_grad()));
                    println!(
                        "PREFIX_BACKWARD_CASE width={} function={function} first={first} end={end} seconds={:.6}",
                        32 * ($n + 1),
                        start.elapsed().as_secs_f64()
                    );
                }
                // Empty inputs exercise both endpoint admission and errors on native devices
                // without paying for an unrelated order-128 numerical qualification.
                let empty = Tensor::from_slice_on(&[] as &[Decimal], &[0], device)
                    .await?
                    .with_grad()?;
                let seed = empty.detach();
                for function in ["log_gamma", "zeta", "deflated_zeta"] {
                    let coefficients = prefix(&empty, 127, 128, function).await?;
                    let lower = autograd::vjp_graph(&[(&coefficients[0], &seed)], &[&empty], REJECT).await?;
                    assert_eq!(lower[0].numel(), 0);
                    assert!(lower[0].requires_grad());
                    order_error(autograd::vjp(&[(&coefficients[1], &seed)], &[&empty], REJECT).await);
                    order_error(autograd::vjp_graph(&[(&coefficients[1], &seed)], &[&empty], REJECT).await);
                    let singleton = prefix(&empty, 128, 128, function).await?;
                    assert!(singleton[0].requires_grad());
                }
                println!("PREFIX_BACKWARD_PASS width={} device={device:?}", 32 * ($n + 1));
                Ok(())
            }

            pub async fn checkpoint_and_drop(device: &Device) -> Result<()> {
                use clumsy_tensor::{
                    OutputSpec,
                    ValueSpec,
                    operation::checkpoint::region,
                };
                use std::{
                    cell::Cell,
                    rc::Rc,
                };
                let fixture: serde_json::Value = serde_json::from_str(include_str!($fixture))?;
                let case = &fixture["cases"][0];
                assert_eq!(case["function"], "log_gamma");
                assert_eq!(case["first"], 0);
                assert_eq!(value::<$n>(&case["input"]), Decimal::ONE);
                let coefficient = |degree: usize| value::<$n>(&case["expected"][degree]);
                let root = scalar(Decimal::ONE / integer(2), device, true).await?;
                let a = scalar(integer(3), device, true).await?;
                let b = scalar(Decimal::ZERO, device, true).await?;
                let calls = Rc::new(Cell::new(0));
                let released = Rc::downgrade(&calls);
                let replay_calls = calls.clone();
                let description = OutputSpec {
                    value: ValueSpec::of(&root),
                    cotangent: root.gradient_spec(),
                };
                let [center] = region(
                    core::array::from_ref(&root),
                    [description],
                    async move |[x]: &[Tensor; 1]| {
                        replay_calls.set(replay_calls.get() + 1);
                        Ok([x.add(x).await?])
                    },
                )
                .await?;
                let description = OutputSpec {
                    value: ValueSpec::of(&center),
                    cotangent: center.gradient_spec(),
                };
                let mut descriptions = [description.clone(), description.clone(), description];
                // Prefix coefficients are views into one degree-major allocation. Describe
                // each slot's element origin (0, 1, 2 here), not the center's zero origin.
                for (slot, description) in descriptions.iter_mut().enumerate() {
                    description.value.offset = slot * center.numel();
                }
                let coefficients = region(
                    core::array::from_ref(&center),
                    descriptions,
                    async |[x]: &[Tensor; 1]| {
                        let mut values = prefix(x, 1, 3, "log_gamma").await?;
                        let high = values.pop().unwrap();
                        let middle = values.pop().unwrap();
                        let low = values.pop().unwrap();
                        Ok([low, middle, high])
                    },
                )
                .await?;
                for (degree, tensor) in coefficients.iter().enumerate() {
                    assert!(tensor.requires_grad());
                    check(tensor, coefficient(degree + 1), device).await?;
                }
                let seed = a.sqr().await?;
                let zero_seed = b.mul_scalar(integer(3)).await?;
                // Both selected leaves reuse a saved neighbor. The second cotangent is
                // numerically zero but its original b producer must remain differentiable.
                let retained = autograd::vjp_graph(
                    &[(&coefficients[0], &seed), (&coefficients[1], &zero_seed)],
                    &[&root],
                    REJECT,
                )
                .await?
                .remove(0);
                assert!(retained.requires_grad());
                let expected = coefficient(2) * integer(36);
                let saved = check(&retained, expected, device).await?;
                let one = scalar(Decimal::ONE, device, false).await?;
                let zero = scalar(Decimal::ZERO, device, false).await?;
                let mut series =
                    autograd::taylor_graph(&[&coefficients[0]], &[&root], &[&[&one, &zero]], REJECT).await?;
                check(&series[1][0], coefficient(2) * integer(4), device).await?;
                let retained_taylor = series.pop().unwrap().remove(0);
                assert!(retained_taylor.requires_grad());
                let expected_taylor = coefficient(3) * integer(12);
                let saved_taylor = check(&retained_taylor, expected_taylor, device).await?;
                assert!(calls.get() > 1, "the checkpoint center was never replayed");
                drop(series);
                drop(coefficients);
                drop(center);
                drop(seed);
                drop(zero_seed);
                drop(calls);
                let later = autograd::grad(&retained, &[&root, &a, &b]).await?;
                check(&later[0], coefficient(3) * integer(216), device).await?;
                check(&later[1], coefficient(2) * integer(24), device).await?;
                let zero_seed_gradient = check(&later[2], coefficient(3) * integer(18), device).await?;
                assert_ne!(
                    zero_seed_gradient,
                    Decimal::ZERO,
                    "checkpoint replay lost a tracked zero cotangent"
                );
                let taylor_gradient = autograd::grad(&retained_taylor, &[&root]).await?;
                check(&taylor_gradient[0], coefficient(4) * integer(96), device).await?;
                assert_eq!(host(&retained, device).await?, saved);
                assert_eq!(host(&retained_taylor, device).await?, saved_taylor);
                assert_eq!(host(&root, device).await?, Decimal::ONE / integer(2));
                assert_eq!(host(&a, device).await?, integer(3));
                assert_eq!(host(&b, device).await?, Decimal::ZERO);
                drop(retained);
                drop(retained_taylor);
                assert!(
                    released.upgrade().is_none(),
                    "adjacent coefficient histories retained the checkpoint callback"
                );
                Ok(())
            }
        }
    };
}
width!(decimal128, 3, "fixtures/big_decimal_prefix_128.json");
width!(decimal512, 15, "fixtures/big_decimal_prefix_512.json");
#[clumsy_compute_macros::test]
async fn cpu128() -> Result<()> {
    decimal128::run(&Device::Cpu).await
}
// Manual-only expensive CPU reference; --include-ignored must not select it.
// #[clumsy_compute_macros::test]
#[allow(dead_code)]
async fn cpu512() -> Result<()> {
    decimal512::run(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu128_checkpoint_and_drop() -> Result<()> {
    decimal128::checkpoint_and_drop(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu512_checkpoint_and_drop() -> Result<()> {
    decimal512::checkpoint_and_drop(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu128_frontier() -> Result<()> {
    type Decimal = BigDecimal<3>;
    let fixture: serde_json::Value = serde_json::from_str(include_str!("fixtures/big_decimal_special_128.json"))?;
    let half = "0.5".parse::<Decimal>()?;
    let x = Tensor::from_slice_on(&[half], &[], &Device::Cpu).await?.with_grad()?;
    for (function, reference) in [
        ("log_gamma", "log_gamma_coefficient"),
        ("zeta", "zeta"),
        ("deflated_zeta", "deflated_zeta"),
    ] {
        let case = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["function"] == reference && case["order"] == 128 && value::<3>(&case["input"]) == half)
            .unwrap();
        let expected = value::<3>(&case["expected"]);
        let coefficients = prefix(&x, 127, 128, function).await?;
        assert_eq!(coefficients[1].as_slice::<Decimal>()?, [expected]);
        let lower = autograd::grad_graph(&coefficients[0], &[&x]).await?;
        assert_eq!(
            lower[0].as_slice::<Decimal>()?,
            [expected * Decimal::from(BigInteger::from(128))]
        );
        order_error(autograd::grad(&lower[0], &[&x]).await);
        order_error(autograd::grad(&coefficients[1], &[&x]).await);
        order_error(autograd::grad_graph(&coefficients[1], &[&x]).await);
        assert_eq!(x.add(&x).await?.as_slice::<Decimal>()?, [Decimal::ONE]);
        println!("PREFIX_BACKWARD_FRONTIER_PASS function={function}");
    }
    Ok(())
}
