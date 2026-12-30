use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    DType,
    Device,
    LoraConfig,
    Parameters,
    Result,
    Tensor,
    VarBuilder,
    VarStore,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation;

pub fn config(scope: &str) -> LoraConfig {
    LoraConfig {
        targets: Box::new([scope.into()]),
        rank: 4,
        alpha: 8.,
    }
}

/// Compare the trained component's real output with a separately loaded frozen base.
pub async fn qualify(
    scope: &str,
    parameters: Parameters,
    baseline: &Tensor,
    forward: impl AsyncFn() -> Result<Tensor>,
) -> Result<()> {
    ensure!(parameters.len() == 2, "{scope}: expected only A and B");
    let a = parameters.get(&format!("{scope}.lora.a.weight"))?.variable().clone();
    let b = parameters.get(&format!("{scope}.lora.b.weight"))?.variable().clone();
    let mut optimizer = AdamW::new(
        parameters,
        AdamWConfig {
            learning_rate: 0.05,
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, baseline.device().to_owned()),
    )
    .await?;
    let baseline = to_le_bytes(baseline).await?;
    for step in 0..2 {
        let output = forward().await?;
        if step == 0 {
            ensure!(
                to_le_bytes(&output).await? == baseline,
                "{scope}: zero-B forward differs"
            );
        }
        let output = output.to_dtype(DType::F32).await?;
        let grads = backward(
            &output.mul(&output).await?.mean(.., false).await?,
            None,
            BackwardMode::Detached,
        )
        .await?;
        for (factor, active) in [(&a, step != 0), (&b, true)] {
            let g = grads
                .get(factor.tensor())?
                .with_context(|| format!("missing gradient {}", factor.name()))?
                .to_device(&Device::Cpu)
                .await?;
            let values = g.as_slice::<f32>()?;
            ensure!(
                values.iter().all(|v| v.is_finite()) && values.iter().any(|v| *v != 0.) == active,
                "{scope}: gradient {} step {step}",
                factor.name()
            );
        }
        ensure!(optimizer.step(&grads).await? == 2, "{scope}: incomplete update");
    }
    ensure!(to_le_bytes(&forward().await?).await? != baseline, "{scope}: no effect");
    b.mutable().set(&creation::full_like(b.tensor(), 0.).await?).await?;
    ensure!(
        to_le_bytes(&forward().await?).await? == baseline,
        "{scope}: reset differs"
    );
    Ok(())
}
