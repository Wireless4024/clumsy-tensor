#[path = "../examples/common/decimal_li.rs"]
mod workload;
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    Scalar,
};
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
    autograd,
};
#[path = "common/decimal_fixture.rs"]
mod decimal_fixture;
use decimal_fixture::value;
fn check<const N: usize>(
    actual: BigDecimal<N>,
    expected: BigDecimal<N>,
    gate: BigDecimal<N>,
    name: &str,
) -> BigDecimal<N> {
    assert_ne!(expected, BigDecimal::ZERO, "nonzero reference required for {name}");
    let relative = (actual - expected).abs() / expected.abs();
    assert!(
        relative <= gate,
        "{name}: relative error={relative:e}, actual={actual:e}, expected={expected:e}"
    );
    relative
}
async fn host<const N: usize>(tensor: &Tensor) -> Result<BigDecimal<N>> {
    assert_eq!(tensor.dtype(), BigDecimal::<N>::DTYPE);
    assert_eq!(tensor.layout().rank(), 0);
    assert!(tensor.device().same_device(&Device::Cpu.as_ref()));
    Ok(tensor.as_slice::<BigDecimal<N>>()?[0])
}
async fn run<const N: usize>(text: &str) -> Result<()> {
    let fixture: serde_json::Value = serde_json::from_str(text)?;
    assert_eq!(fixture["precision"], BigDecimal::<N>::max_precision());
    assert_eq!(fixture["relative_scale"], BigDecimal::<N>::max_precision() - 8);
    assert_eq!(fixture["order"], 4);
    assert_eq!(fixture["center"], serde_json::json!(["1", 0]));
    assert_eq!(
        fixture["seed"],
        serde_json::json!([["1", 0], ["0", 0], ["0", 0], ["0", 0]])
    );
    assert_eq!(fixture["log_xi_coefficients"].as_array().unwrap().len(), 6);
    assert_eq!(fixture["li_coefficients"].as_array().unwrap().len(), 4);
    let inputs = fixture["scalar_cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| case["input"].clone())
        .collect::<Vec<_>>();
    assert_eq!(
        inputs,
        serde_json::json!([["0", 0], ["1", 0], ["25", 2], ["75", 2], ["2", 0]])
            .as_array()
            .unwrap()
            .clone()
    );
    let gate = BigDecimal::<N>::from_parts(BigInteger::ONE, (BigDecimal::<N>::max_precision() - 8) as i32);
    let mut outcome = workload::run::<N>(&Device::Cpu).await?;
    let mut errors = std::collections::BTreeMap::new();
    let mut count = 0;
    for (name, reference) in [
        ("log_xi_coefficients", "log_xi_coefficients"),
        ("li_coefficients", "li_coefficients"),
        ("detached_log_xi_coefficients", "log_xi_coefficients"),
        ("detached_li_coefficients", "li_coefficients"),
    ] {
        let expected = fixture[reference].as_array().unwrap();
        assert_eq!(outcome.values[name].len(), if name.contains("log_xi") { 5 } else { 4 });
        let mut maximum = BigDecimal::<N>::ZERO;
        for (i, (&actual, wanted)) in outcome.values[name].iter().zip(expected).enumerate() {
            maximum = maximum.max(check(actual, value(wanted), gate, &format!("{name}[{i}]")));
            count += 1;
        }
        errors.insert(name, format!("{maximum:e}"));
    }
    for name in ["li4_center_derivative", "xi_at_one"] {
        assert_eq!(outcome.values[name].len(), 1);
        errors.insert(
            name,
            format!(
                "{:e}",
                check(outcome.values[name][0], value(&fixture[name]), gate, name)
            ),
        );
        count += 1;
    }
    assert!(
        outcome.values["li_coefficients"]
            .iter()
            .all(|&x| x > BigDecimal::<N>::ZERO)
    );
    let mut scalar_log = Vec::new();
    let mut scalar_xi = Vec::new();
    let mut scalar_error = BigDecimal::<N>::ZERO;
    for case in fixture["scalar_cases"].as_array().unwrap() {
        let input = value::<N>(&case["input"]);
        let (log, xi) = if input == BigDecimal::<N>::ONE {
            (outcome.values["log_xi_coefficients"][0], outcome.values["xi_at_one"][0])
        } else {
            let s = Tensor::from_slice_on(&[input], &[], &Device::Cpu).await?.with_grad()?;
            let log = workload::log_xi::<N>(&s).await?;
            let xi = log.exp().await?;
            if input == BigDecimal::<N>::ZERO {
                let derivative = autograd::grad(&log, &[&s]).await?.remove(0);
                let derivative = host::<N>(&derivative).await?;
                errors.insert(
                    "log_xi_derivative_at_zero",
                    format!(
                        "{:e}",
                        check(
                            derivative,
                            -value::<N>(&fixture["li_coefficients"][0]),
                            gate,
                            "log_xi'(0)"
                        )
                    ),
                );
                outcome
                    .values
                    .insert("log_xi_derivative_at_zero".into(), vec![derivative]);
                count += 1;
            }
            (host::<N>(&log).await?, host::<N>(&xi).await?)
        };
        scalar_error = scalar_error.max(check(log, value(&case["log_xi"]), gate, "scalar log_xi"));
        scalar_error = scalar_error.max(check(xi, value(&case["xi"]), gate, "scalar xi"));
        count += 2;
        scalar_log.push(log);
        scalar_xi.push(xi);
    }
    errors.insert("scalar_anchors", format!("{scalar_error:e}"));
    outcome.values.insert("scalar_log_xi".into(), scalar_log);
    outcome.values.insert("scalar_xi".into(), scalar_xi);
    assert_eq!(count, 31, "complete xi/Li reference coverage");
    println!(
        "DECIMAL_LI_PASS {}",
        serde_json::json!({"device":"Cpu","bits":32*(N+1),"order":4,
        "comparisons":count,"relative_scale":fixture["relative_scale"],"maximum_relative_errors":errors,
        "values":workload::exact_report(&outcome),"seconds":outcome.seconds})
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu128() -> Result<()> {
    run::<3>(include_str!("fixtures/big_decimal_li_128.json")).await
}
// Manual-only expensive CPU reference; --include-ignored must not select it.
// #[clumsy_compute_macros::test]
#[allow(dead_code)]
async fn cpu512() -> Result<()> {
    run::<15>(include_str!("fixtures/big_decimal_li_512.json")).await
}

#[clumsy_compute_macros::test]
async fn arbitrary_orders() -> Result<()> {
    let maximum = BigDecimal::<3>::MAX_SPECIAL_ORDER as usize;
    for (order, prefix) in [
        (0, true),
        (0, false),
        (maximum + 1, true),
        (maximum, false),
        (usize::MAX, true),
    ] {
        let error = workload::run_order::<3>(&Device::Cpu, order, prefix)
            .await
            .err()
            .expect("invalid order accepted");
        assert!(error.to_string().contains("xi/Li order must be in"));
    }
    let fixture: serde_json::Value = serde_json::from_str(include_str!("fixtures/big_decimal_li_128.json"))?;
    let gate = BigDecimal::<3>::from_parts(BigInteger::ONE, 20);
    let outcome = workload::run_order::<3>(&Device::Cpu, 3, false).await?;
    assert_eq!(outcome.order, 3);
    assert!(outcome.complete);
    assert_eq!(outcome.values["log_xi_coefficients"].len(), 4);
    assert_eq!(outcome.values["li_coefficients"].len(), 3);
    for (i, &actual) in outcome.values["li_coefficients"].iter().enumerate() {
        check(
            actual,
            value(&fixture["li_coefficients"][i]),
            gate,
            "arbitrary-order Li",
        );
    }
    // d/da [3*c1(a)+6*c2(a)+3*c3(a)] at a=1.
    let c = fixture["log_xi_coefficients"].as_array().unwrap();
    let expected = value::<3>(&c[2]) * BigDecimal::from(BigInteger::from(6))
        + value::<3>(&c[3]) * BigDecimal::from(BigInteger::from(18))
        + value::<3>(&c[4]) * BigDecimal::from(BigInteger::from(12));
    check(
        outcome.values["li3_center_derivative"][0],
        expected,
        gate,
        "arbitrary-order derivative",
    );
    assert!(workload::exact_report(&outcome)["li3_center_derivative"].is_array());
    let prefix = workload::run_order::<3>(&Device::Cpu, 1, true).await?;
    assert_eq!(prefix.order, 1);
    assert!(!prefix.complete);
    assert_eq!(prefix.values["li_coefficients"], outcome.values["li_coefficients"][..1]);
    Ok(())
}
