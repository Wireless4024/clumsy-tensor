#[path = "../examples/common/decimal_neural_ode.rs"]
mod workload;
use clumsy_compute::BigInteger;
use clumsy_tensor::{
    Device,
    Result,
};
use workload::Decimal;
#[path = "common/decimal_fixture.rs"]
mod decimal_fixture;
use decimal_fixture::value;
async fn check(device: Device) -> Result<()> {
    let fixture: serde_json::Value = serde_json::from_str(include_str!("fixtures/big_decimal_neural_ode_512.json"))?;
    assert_eq!(fixture["solver_order"], workload::ORDER);
    assert_eq!(fixture["steps"], workload::STEPS);
    assert_eq!(fixture["precision"], Decimal::max_precision());
    assert_eq!(fixture["acceptance_relative_or_absolute_scale"], 136);
    let tolerance = Decimal::from_parts(BigInteger::ONE, 136);
    let outcome = workload::run(&device).await?;
    let expected = fixture["expected"].as_object().unwrap();
    assert_eq!(outcome.values.len(), expected.len());
    let mut maximum = Decimal::ZERO;
    let mut count = 0;
    for (&name, values) in &outcome.values {
        let references = expected[name].as_array().unwrap();
        assert_eq!(values.len(), references.len(), "{name}");
        for (i, (&actual, reference)) in values.iter().zip(references).enumerate() {
            let wanted = value(reference);
            let scale = wanted.abs().max(Decimal::ONE);
            let error = (actual - wanted).abs() / scale;
            maximum = maximum.max(error);
            count += 1;
            assert!(
                error <= tolerance,
                "{name}[{i}] error={error:e}; actual={actual:e}, expected={wanted:e}"
            );
        }
    }
    println!(
        "DECIMAL512_NEURAL_ODE_PASS {}",
        serde_json::json!({
            "device":format!("{device:?}"),"values":count,"maximum_scaled_error":format!("{maximum:e}"),
            "loss_before":format!("{:e}",outcome.values["loss"][0]),"loss_after":format!("{:e}",outcome.values["loss_after"][0]),
            "tail_loss_delta":format!("{:e}",outcome.values["tail_loss_delta"][0]),
            "values_exact":workload::exact_report(&outcome),
        })
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu() -> Result<()> {
    check(Device::Cpu).await
}
