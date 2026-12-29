//! Explicit I/O policy over an ordinary source, placement map and logical Linear.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::*;
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .context("usage: file_provider <weights> <auto|portable> <scope> <width> [probe]")?;
    let provider = match args.next().as_deref() {
        Some("auto") => IoProvider::Auto,
        Some("portable") => IoProvider::Portable,
        _ => anyhow::bail!("unknown provider"),
    };
    let scope = args.next().context("missing Linear scope")?;
    let width = args.next().context("missing width")?.parse::<usize>()?;
    let probe = args.next();
    ensure!(
        probe.as_deref().is_none_or(|v| v == "probe") && args.next().is_none(),
        "unexpected arguments"
    );
    let device = Device::from_env()?;
    let mut source = SourceArchive::open(path).await?.with_io_options(IoOptions {
        provider,
        policy: IoPolicy::Auto,
    })?;
    for report in source.prepare_io().await? {
        println!(
            "{}: route {}, direct {:?}, no payload submitted",
            report.provider.name(),
            report.route.name(),
            report.direct
        );
    }
    if probe.is_some() {
        return Ok(());
    }
    let bytes = width
        .checked_mul(width)
        .and_then(|n| n.checked_add(width))
        .and_then(|n| n.checked_mul(4))
        .context("Linear weight extent overflow")?;
    let placement = Placement::new(source, vec![PlacementOwner::new("compute", device, bytes as u64)])?;
    let layer = linear(width, width, placement.builder(DType::F32)?.pp(scope)).await?;
    placement.resolve(Some(&PlacementProfile {
        default_residency: Residency::Streamed,
        ..Default::default()
    }))?;
    let input = Tensor::from_slice(&vec![1f32; width], &[1, width])?;
    let output = layer.forward_single(&input).await?.to_device(&Device::Cpu).await?;
    println!("Output: {:?}", &*output.as_slice::<f32>()?);
    println!("{}", serde_json::to_string_pretty(&placement.stats()?.source)?);
    placement.trim_evictable().await?;
    Ok(())
}
