//! Inspect a single-file or sharded model without a registry, device or tensors.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Model,
    Result,
};
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let input = args
        .next()
        .context("usage: placement_inventory <model.safetensors|index.json|directory> [new-report.json]")?;
    let output = args.next();
    ensure!(args.next().is_none(), "unexpected argument");
    let inventory = Model::inspect(input).await?;
    match output {
        Some(path) => inventory.write_json(path).await?,
        None => println!("{}", inventory.to_json()?),
    }
    Ok(())
}
