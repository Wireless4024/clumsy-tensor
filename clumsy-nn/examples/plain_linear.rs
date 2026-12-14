//! Plain safetensors + caller configuration. CLUMSY_DEVICE selects the owner, never file metadata.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::*;
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let source = args
        .next()
        .context("usage: plain_linear <weights|index|directory> <linear-config.json> [prefix]")?;
    let config = args.next().context("missing caller-supplied Linear configuration")?;
    let prefix = args
        .next()
        .map(|s| s.into_string().map_err(|_| anyhow::anyhow!("prefix must be UTF-8")))
        .transpose()?
        .unwrap_or_default();
    ensure!(args.next().is_none(), "unexpected argument");
    let config: LinearConfig = serde_json::from_slice(&std::fs::read(config)?)?;
    let width = config.in_features;
    let device = Device::from_env()?;
    let spec = ModelSpec::new(ModuleSpec::typed::<Linear>(config)?.scoped(prefix), DType::F32);
    let model = Model::from_weights(
        spec,
        SourceArchive::open(source).await?,
        device.clone(),
        &ModuleRegistry::with_builtins()?,
    )
    .await?;
    let input = Tensor::from_slice_on(&vec![0.25f32; width], &[1, width], &device).await?;
    println!("device={device:?} output={}", model.forward_single(&input).await?[0]);
    Ok(())
}
