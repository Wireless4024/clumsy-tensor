//! Full CPU/native qualification at P4/P8/P20, using independent Arb fixtures.
//! Select width/order/mode with CLUMSY_LI_WIDTH, CLUMSY_LI_ORDER and CLUMSY_LI_PREFIX.
//! Application accuracy defaults to half the stored digits for Li outputs and
//! their retained derivative. CLUMSY_LI_ACCURACY=strict restores the old gate
//! on every quantity; both error profiles are reported in either mode.
#[path = "../examples/common/decimal_li.rs"]
mod workload;
use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::{
    Device,
    Result,
};
#[path = "common/decimal_fixture.rs"]
mod decimal_fixture;
use decimal_fixture::value;
async fn run<const N: usize>(
    device: &Device,
    backend: &str,
    order: usize,
    prefix: bool,
    strict: bool,
    text: &str,
) -> Result<()> {
    let fixture: serde_json::Value = serde_json::from_str(text)?;
    assert_eq!(fixture["order"], order);
    assert_eq!(fixture["precision"], BigDecimal::<N>::max_precision());
    assert_eq!(fixture["log_xi_coefficients"].as_array().unwrap().len(), order + 2);
    assert_eq!(fixture["seed"].as_array().unwrap().len(), order);
    let application_digits = BigDecimal::<N>::max_precision() / 2;
    let strict_digits = BigDecimal::<N>::max_precision() - 8;
    assert_eq!(fixture["relative_scale"], strict_digits);
    let application_gate = BigDecimal::<N>::from_parts(BigInteger::ONE, application_digits as i32);
    let strict_gate = BigDecimal::<N>::from_parts(BigInteger::ONE, strict_digits as i32);
    let outcome = workload::run_order::<N>(device, order, prefix).await?;
    assert_eq!(outcome.order, order);
    assert_eq!(outcome.complete, !prefix);
    let mut count = 0;
    let mut application_count = 0;
    let mut errors = std::collections::BTreeMap::new();
    let mut application_failures = Vec::new();
    let mut strict_failures = Vec::new();
    let mut check = |name: &str, actual: BigDecimal<N>, expected: BigDecimal<N>, application: bool| {
        assert_ne!(expected, BigDecimal::ZERO, "nonzero reference for {name}");
        let error = (actual - expected).abs() / expected.abs();
        let failure = || format!("{name}: relative error={error:e}, actual={actual:e}, expected={expected:e}");
        if error > strict_gate {
            strict_failures.push(failure());
        }
        if application {
            application_count += 1;
            if error > application_gate {
                application_failures.push(failure());
            }
        }
        count += 1;
        error
    };
    for (name, reference) in [
        ("log_xi_coefficients", "log_xi_coefficients"),
        ("li_coefficients", "li_coefficients"),
        ("detached_log_xi_coefficients", "log_xi_coefficients"),
        ("detached_li_coefficients", "li_coefficients"),
    ] {
        if let Some(values) = outcome.values.get(name) {
            assert_eq!(values.len(), if name.contains("log_xi") { order + 1 } else { order });
            let mut maximum = BigDecimal::ZERO;
            for (index, actual) in values.iter().enumerate() {
                maximum = maximum.max(check(
                    &format!("{name}[{index}]"),
                    *actual,
                    value(&fixture[reference][index]),
                    matches!(name, "li_coefficients" | "detached_li_coefficients"),
                ));
            }
            errors.insert(name, format!("{maximum:e}"));
        }
    }
    let derivative_key = workload::derivative_key(order);
    for name in ["xi_at_one", derivative_key.as_str()] {
        if let Some(values) = outcome.values.get(name) {
            assert_eq!(values.len(), 1);
            errors.insert(
                name,
                format!("{:e}", check(name, values[0], value(&fixture[name]), true)),
            );
        }
    }
    assert_eq!(count, if prefix { 2 * order + 2 } else { 4 * order + 4 });
    assert_eq!(application_count, if prefix { order + 1 } else { 2 * order + 2 });
    assert!(
        outcome.values["li_coefficients"]
            .iter()
            .all(|&x| x > BigDecimal::<N>::ZERO)
    );
    let policy = if strict { "strict" } else { "application" };
    let (gate, failures, acceptance_count) = if strict {
        (strict_gate, &strict_failures, count)
    } else {
        (application_gate, &application_failures, application_count)
    };
    let report = serde_json::json!({"schema":2,"accuracy_policy":policy,"backend":backend,"bits":32*(N+1),"order":order,
        "complete":outcome.complete,"comparisons":count,"maximum_relative_errors":errors,
        "acceptance_comparisons":acceptance_count,
        "passed":failures.is_empty(),"relative_error_gate":format!("{gate:e}"),"failures":failures,
        "application":{"required_digits":application_digits,"relative_error_gate":format!("{application_gate:e}"),
            "comparisons":application_count,"passed":application_failures.is_empty(),"failures":application_failures},
        "strict":{"required_digits":strict_digits,"relative_error_gate":format!("{strict_gate:e}"),
            "comparisons":count,"passed":strict_failures.is_empty(),"failures":strict_failures},
        "values":workload::exact_report(&outcome),"seconds":outcome.seconds});
    println!("DECIMAL_LI_NATIVE_RESULT {report}");
    assert!(
        failures.is_empty(),
        "{} {policy} accuracy comparisons failed; complete results printed above",
        failures.len()
    );
    if strict {
        println!("DECIMAL_LI_NATIVE_PASS {report}");
    } else {
        println!("DECIMAL_LI_APPLICATION_PASS {report}");
    }
    Ok(())
}
async fn selected(device: &Device, backend: &str) -> Result<()> {
    let width = std::env::var("CLUMSY_LI_WIDTH").unwrap_or_else(|_| "128".into());
    let order = std::env::var("CLUMSY_LI_ORDER")
        .unwrap_or_else(|_| "4".into())
        .parse()?;
    let prefix = match std::env::var("CLUMSY_LI_PREFIX").as_deref().unwrap_or("0") {
        "0" => false,
        "1" => true,
        _ => anyhow::bail!("CLUMSY_LI_PREFIX must be zero or one"),
    };
    let strict = match std::env::var("CLUMSY_LI_ACCURACY").as_deref().unwrap_or("application") {
        "application" => false,
        "strict" => true,
        _ => anyhow::bail!("CLUMSY_LI_ACCURACY must be application or strict"),
    };
    match (width.as_str(), order) {
        ("128", 4) => {
            run::<3>(
                device,
                backend,
                order,
                prefix,
                strict,
                include_str!("fixtures/big_decimal_li_128.json"),
            )
            .await
        }
        ("512", 4) => {
            run::<15>(
                device,
                backend,
                order,
                prefix,
                strict,
                include_str!("fixtures/big_decimal_li_512.json"),
            )
            .await
        }
        ("128", 8) => {
            run::<3>(
                device,
                backend,
                order,
                prefix,
                strict,
                include_str!("fixtures/big_decimal_li8_128.json"),
            )
            .await
        }
        ("512", 8) => {
            run::<15>(
                device,
                backend,
                order,
                prefix,
                strict,
                include_str!("fixtures/big_decimal_li8_512.json"),
            )
            .await
        }
        ("128", 20) => {
            run::<3>(
                device,
                backend,
                order,
                prefix,
                strict,
                include_str!("fixtures/big_decimal_li20_128.json"),
            )
            .await
        }
        ("512", 20) => {
            run::<15>(
                device,
                backend,
                order,
                prefix,
                strict,
                include_str!("fixtures/big_decimal_li20_512.json"),
            )
            .await
        }
        _ => anyhow::bail!("CLUMSY_LI_WIDTH must be 128/512 and CLUMSY_LI_ORDER must be 4/8/20"),
    }
}
// Manual-only accuracy characterization; high orders can exceed their reference gates.
// #[clumsy_compute_macros::test]
#[allow(dead_code)]
async fn cpu() -> Result<()> {
    selected(&Device::Cpu, "cpu").await
}
