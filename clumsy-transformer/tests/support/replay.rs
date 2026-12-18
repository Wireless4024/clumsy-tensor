//! Eager and block-replayed adapter training must leave the same record.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    DType,
    Device,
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

/// Two AdamW steps over `forward`, which returns an observed output and its scalar
/// loss. Records the bytes of each output, each factor gradient and each updated
/// factor. Every B factor must receive a nonzero gradient in every step, so a
/// record cannot match because nothing trained.
pub async fn trajectory(
    parameters: Parameters,
    device: &Device,
    forward: impl AsyncFn() -> Result<(Tensor, Tensor)>,
) -> Result<Vec<Vec<u8>>> {
    let factors: Vec<_> = parameters
        .iter()
        .map(|p| (p.name().to_string(), p.variable().tensor().clone()))
        .collect();
    ensure!(!factors.is_empty(), "no adapter factors");
    let mut optimizer = AdamW::new(
        parameters,
        AdamWConfig::default(),
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    let mut record = Vec::new();
    for step in 0..2 {
        let (output, loss) = forward().await?;
        record.push(to_le_bytes(&output).await?);
        let gradients = backward(&loss, None, BackwardMode::Detached).await?;
        for (name, factor) in &factors {
            let gradient = to_le_bytes(
                gradients
                    .get(factor)?
                    .with_context(|| format!("missing gradient {name}"))?,
            )
            .await?;
            ensure!(
                !name.ends_with(".lora.b.weight") || gradient.iter().any(|byte| *byte != 0),
                "{name}: zero gradient at step {step}"
            );
            record.push(gradient);
        }
        ensure!(optimizer.step(&gradients).await? == factors.len(), "incomplete update");
        for (_, factor) in &factors {
            record.push(to_le_bytes(factor).await?);
        }
    }
    Ok(record)
}

/// Replay recomputes the same operations on the same values, so on CPU the records agree
/// bit for bit. A native device can accumulate attention adjoints in a different order
/// between two identical runs, so equality there is an observation, not a guarantee.
pub fn same(eager: &[Vec<u8>], replayed: &[Vec<u8>]) -> Result<()> {
    ensure!(eager.len() == replayed.len(), "records differ in length");
    for (index, (eager, replayed)) in eager.iter().zip(replayed).enumerate() {
        ensure!(
            eager == replayed,
            "replay differs from eager at observation {index}; on a native device two eager runs can differ \
             too, so compare with CLUMSY_DEVICE=cpu"
        );
    }
    Ok(())
}

/// What an observer saw of `layer`, such as `layers.0`: always its output, and its
/// interior values `layers.0.*` exactly when the layer ran eagerly. An eager pass
/// cannot satisfy the replayed form, so this shows that replay engaged. `between`
/// names values under the same prefix that are computed after the layer, not inside it.
#[allow(dead_code)] // Only the targets with an observed forward use this.
pub fn observed(names: &[String], layer: &str, between: &[&str], replayed: bool) -> Result<()> {
    ensure!(names.iter().any(|name| name == layer), "{layer}: output not observed");
    let interior = names
        .iter()
        .any(|name| name.starts_with(&format!("{layer}.")) && !between.contains(&name.as_str()));
    ensure!(
        interior != replayed,
        "{layer}: interior values {} with replay {}",
        if interior { "observed" } else { "missing" },
        if replayed { "on" } else { "off" }
    );
    Ok(())
}
