//! A small nonlinear DECIMAL512 training workload with exact decimal inputs.
use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::autograd::{
    self,
    TanhSeries,
    TaylorSeries,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tensor,
    no_grad,
};
use std::collections::BTreeMap;
pub type Decimal = BigDecimal<15>;
pub const ORDER: usize = 4;
pub const STEPS: usize = 2;
fn decimal(coefficient: i64, scale: i32) -> Decimal {
    Decimal::from_parts(BigInteger::from(coefficient), scale)
}
fn integer(value: i64) -> Decimal {
    decimal(value, 0)
}
async fn scalar(value: Decimal, device: &Device) -> Result<Tensor> {
    Tensor::from_slice_on(&[value], &[], device).await
}
fn shapes() -> [&'static [usize]; 4] {
    [&[3, 2], &[2], &[2, 2], &[2]]
}
async fn blocks(values: &[Decimal], device: &Device, tracked: bool) -> Result<Vec<Tensor>> {
    let mut result = Vec::new();
    let mut start = 0;
    for shape in shapes() {
        let count = shape.iter().product::<usize>();
        let value = Tensor::from_slice_on(&values[start..start + count], shape, device).await?;
        result.push(if tracked { value.with_grad()? } else { value });
        start += count;
    }
    assert_eq!(start, values.len());
    Ok(result)
}
async fn parameters(device: &Device, tail: bool, tracked: bool) -> Result<Vec<Tensor>> {
    let mut values = [
        decimal(125, 3),
        decimal(-2, 1),
        decimal(3, 1),
        decimal(1, 1),
        decimal(-25, 2),
        decimal(4, 1),
        decimal(5, 2),
        decimal(-75, 3),
        decimal(2, 1),
        decimal(-1, 1),
        decimal(-3, 1),
        decimal(25, 2),
        decimal(25, 3),
        decimal(-5, 2),
    ];
    if tail {
        values[2] = values[2].exact_add(decimal(1, 100))?;
    }
    blocks(&values, device, tracked).await
}
fn append(series: &mut Option<TaylorSeries>, value: Tensor) -> Result<()> {
    match series {
        Some(series) => series.push(value),
        None => {
            *series = Some(TaylorSeries::constant(value)?);
            Ok(())
        }
    }
}
pub async fn rollout(parameters: &[Tensor], device: &Device) -> Result<Vec<Tensor>> {
    let parameters = parameters
        .iter()
        .cloned()
        .map(TaylorSeries::constant)
        .collect::<Result<Vec<_>>>()?;
    let mut state = Tensor::from_slice_on(&[decimal(2, 1), decimal(-3, 1)], &[1, 2], device).await?;
    let mut time = scalar(Decimal::ZERO, device).await?;
    let step = scalar(decimal(125, 3), device).await?;
    let mut output = Vec::new();
    for _ in 0..STEPS {
        let mut state_series = TaylorSeries::constant(state.clone())?;
        let time_series =
            TaylorSeries::new(vec![time.clone(), creation::ones_like(&time).await?])?.broadcast_as(&[1, 1])?;
        let mut inputs = None;
        let mut hidden = None;
        let mut activation = TanhSeries::new(ORDER - 1)?;
        for k in 0..ORDER {
            append(
                &mut inputs,
                TaylorSeries::cat_coefficient(&[&time_series, &state_series], 1, k).await?,
            )?;
            let preactivation = inputs
                .as_ref()
                .unwrap()
                .affine_coefficient(&parameters[0], &parameters[1], k)
                .await?;
            append(&mut hidden, activation.push(preactivation).await?)?;
            let rhs = hidden
                .as_ref()
                .unwrap()
                .affine_coefficient(&parameters[2], &parameters[3], k)
                .await?;
            state_series.push(rhs.div_scalar(integer((k + 1) as i64)).await?)?;
        }
        state = state_series.evaluate_through(&step, ORDER).await?;
        output.push(state.clone());
        time = time.add(&step).await?;
    }
    Ok(output)
}
async fn loss(states: &[Tensor], device: &Device) -> Result<Tensor> {
    let targets = [
        [decimal(23125, 5), decimal(-315625, 6)],
        [decimal(2625, 4), decimal(-33125, 5)],
    ];
    let mut loss = scalar(Decimal::ZERO, device).await?;
    for (state, target) in states.iter().zip(targets) {
        let target = Tensor::from_slice_on(&target, &[1, 2], device).await?;
        loss = loss
            .add(&state.sub(&target).await?.sqr().await?.sum(.., false).await?)
            .await?;
    }
    // Half the mean squared error over two times and two state coordinates.
    loss.div_scalar(integer(8)).await
}
async fn values(tensors: &[Tensor], device: &Device) -> Result<Vec<Decimal>> {
    let mut result = Vec::new();
    for tensor in tensors {
        anyhow::ensure!(tensor.dtype() == DType::DECIMAL512, "decimal workload dtype");
        anyhow::ensure!(tensor.device().same_device(&device.as_ref()), "decimal workload owner");
        let host = tensor.detach().contiguous().await?.to_device(&Device::Cpu).await?;
        result.extend_from_slice(&host.as_slice::<Decimal>()?);
    }
    Ok(result)
}
pub struct Outcome {
    pub values: BTreeMap<&'static str, Vec<Decimal>>,
}
pub async fn run(device: &Device) -> Result<Outcome> {
    let parameters = parameters(device, true, true).await?;
    let directions = blocks(
        &[1, -2, 3, -1, 2, -3, 1, 2, -1, 3, -2, 1, 2, -1].map(|v| decimal(v, 2)),
        device,
        true,
    )
    .await?;
    let states = rollout(&parameters, device).await?;
    let objective = loss(&states, device).await?;
    let inputs = parameters.iter().collect::<Vec<_>>();
    let gradients = autograd::grad_graph(&objective, &inputs).await?;
    let mut contraction = scalar(Decimal::ZERO, device).await?;
    for (gradient, direction) in gradients.iter().zip(&directions) {
        contraction = contraction
            .add(&gradient.mul(direction).await?.sum(.., false).await?)
            .await?;
    }
    let mut retained_inputs = inputs;
    retained_inputs.extend(directions.iter());
    let retained = autograd::grad(&contraction, &retained_inputs).await?;
    let updated = no_grad(async {
        let mut result = Vec::new();
        for (parameter, gradient) in parameters.iter().zip(&gradients) {
            result.push(parameter.sub(&gradient.mul_scalar(decimal(1, 2)).await?).await?);
        }
        Ok::<_, clumsy_tensor::Error>(result)
    })
    .await?;
    // Rebuild parameter series after the update; retain no stale prepared field.
    let after = rollout(&updated, device).await?;
    let after_loss = loss(&after, device).await?;
    let plain_parameters = self::parameters(device, false, false).await?;
    let plain = rollout(&plain_parameters, device).await?;
    let plain_loss = loss(&plain, device).await?;
    let loss_delta = objective.sub(&plain_loss).await?;
    let mut state_delta = Vec::new();
    for (a, b) in states.iter().zip(&plain) {
        state_delta.push(a.sub(b).await?);
    }
    let mut result = BTreeMap::new();
    for (name, tensors) in [
        ("states", states.as_slice()),
        ("loss", std::slice::from_ref(&objective)),
        ("gradients", gradients.as_slice()),
        ("hvp", &retained[..4]),
        ("direction_gradients", &retained[4..]),
        ("parameters_after", updated.as_slice()),
        ("states_after", after.as_slice()),
        ("loss_after", std::slice::from_ref(&after_loss)),
        ("tail_loss_delta", std::slice::from_ref(&loss_delta)),
        ("tail_states_delta", state_delta.as_slice()),
    ] {
        result.insert(name, values(tensors, device).await?);
    }
    anyhow::ensure!(
        result["loss_after"][0] < result["loss"][0],
        "one exact-rate SGD update decreases this fixture loss"
    );
    anyhow::ensure!(
        result["tail_loss_delta"][0] != Decimal::ZERO,
        "the 1e-100 parameter tail affects the loss"
    );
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
