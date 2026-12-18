//! Exact-input DECIMAL512 Taylor-Green fields and differentiable PDE verification.
use super::scientific_fields::{
    self,
    FieldJet,
};
use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::autograd;
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tensor,
};
use std::collections::BTreeMap;
pub type Decimal = BigDecimal<15>;
fn decimal(coefficient: i64, scale: i32) -> Decimal {
    Decimal::from_parts(BigInteger::from(coefficient), scale)
}
async fn scalar(value: Decimal, device: &Device) -> Result<Tensor> {
    Tensor::from_slice_on(&[value], &[], device).await
}
fn coordinates(tail: bool) -> [Decimal; 9] {
    let base = [2, 3, -4, 6, 7, 5, 4, -2, 8];
    let tails = [1, -2, 3, -1, 2, -3, 1, -2, 3];
    std::array::from_fn(|i| decimal(base[i], 1) + if tail { decimal(tails[i], 100) } else { Decimal::ZERO })
}
async fn values(tensors: &[&Tensor], device: &Device) -> Result<Vec<Decimal>> {
    let mut result = Vec::new();
    for tensor in tensors {
        anyhow::ensure!(tensor.dtype() == DType::DECIMAL512, "Taylor-Green output dtype");
        anyhow::ensure!(
            tensor.device().same_device(&device.as_ref()),
            "Taylor-Green output owner"
        );
        let host = tensor.detach().contiguous().await?.to_device(&Device::Cpu).await?;
        result.extend_from_slice(&host.as_slice::<Decimal>()?);
    }
    Ok(result)
}
pub struct Outcome {
    pub values: BTreeMap<&'static str, Vec<Decimal>>,
}
pub async fn run(device: &Device) -> Result<Outcome> {
    let x = Tensor::from_slice_on(&coordinates(true), &[3, 3], device).await?;
    let root = scalar(decimal(3, 1) + decimal(1, 100), device).await?.with_grad()?;
    // The generating viscosity is deliberately a nonleaf producer.
    let nu = root.sqr().await?;
    let fitted = scalar(decimal(17, 2) + decimal(2, 100), device).await?.with_grad()?;
    let j = scientific_fields::jets(&x, async |q| scientific_fields::taylor_green(q, &nu).await).await?;
    let matched = scientific_fields::residual(&j, &nu).await?;
    let residual = scientific_fields::residual(&j, &fitted).await?;
    let loss = scientific_fields::residual_loss(&residual).await?;
    let plain_fitted = scalar(decimal(17, 2), device).await?;
    let plain_loss = scientific_fields::residual_loss(&scientific_fields::residual(&j, &plain_fitted).await?).await?;
    let loss_delta = loss.sub(&plain_loss).await?;
    let gradients = autograd::grad_graph(&loss, &[&root, &fitted]).await?;
    let viscosity_second = autograd::grad(&gradients[1], &[&root, &fitted]).await?;
    // Check later history through each first/second jet, not just their cancelling residual.
    let mut history = Vec::new();
    for derivative in [&j.dt, &j.dx, &j.dy, &j.dxx, &j.dyy] {
        history.push(
            autograd::grad(&derivative.sum(.., false).await?, &[&root])
                .await?
                .remove(0),
        );
    }
    let plain_x = Tensor::from_slice_on(&coordinates(false), &[3, 3], device).await?;
    let plain_nu = scalar(decimal(9, 2), device).await?;
    let coordinate_delta = j
        .value
        .sub(&scientific_fields::taylor_green(&plain_x, &nu).await?)
        .await?;
    let viscosity_delta = j
        .value
        .sub(&scientific_fields::taylor_green(&x, &plain_nu).await?)
        .await?;
    let FieldJet {
        value,
        dt,
        dx,
        dy,
        dxx,
        dyy,
    } = j;
    let mut result = BTreeMap::new();
    for (name, tensor) in [
        ("coordinates", &x),
        ("field", &value),
        ("dt", &dt),
        ("dx", &dx),
        ("dy", &dy),
        ("dxx", &dxx),
        ("dyy", &dyy),
        ("matched_residual", &matched),
        ("residual", &residual),
        ("loss", &loss),
        ("coordinate_tail_delta", &coordinate_delta),
        ("viscosity_tail_delta", &viscosity_delta),
        ("loss_tail_delta", &loss_delta),
    ] {
        result.insert(name, values(&[tensor], device).await?);
    }
    result.insert("parameters", values(&[&root, &nu, &fitted], device).await?);
    for (name, tensors) in [
        ("gradients", &gradients),
        ("viscosity_second", &viscosity_second),
        ("jet_history", &history),
    ] {
        result.insert(name, values(&tensors.iter().collect::<Vec<_>>(), device).await?);
    }
    for name in [
        "gradients",
        "viscosity_second",
        "jet_history",
        "coordinate_tail_delta",
        "viscosity_tail_delta",
        "loss_tail_delta",
    ] {
        anyhow::ensure!(
            result[name].iter().all(|&v| v != Decimal::ZERO),
            "vacuous {name} witness"
        );
    }
    Ok(Outcome { values: result })
}
pub fn exact_report(outcome: &Outcome) -> serde_json::Value {
    outcome
        .values
        .iter()
        .map(|(&name, values)| {
            (
                name.to_owned(),
                serde_json::Value::Array(
                    values
                        .iter()
                        .map(|value| serde_json::json!([value.coefficient().to_string(), value.scale()]))
                        .collect(),
                ),
            )
        })
        .collect::<serde_json::Map<_, _>>()
        .into()
}
