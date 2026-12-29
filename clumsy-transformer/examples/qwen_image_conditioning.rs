//! Encode one Image 2.1 text prompt into owned pre-final-norm conditioning.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Device,
    Result,
};
use clumsy_transformer::ResidentOptions;
use clumsy_transformer::qwen::image2_1::TextConditioner;

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|value| value == "export") {
        ensure!(
            args.len() == 4,
            "usage: qwen_image_conditioning export <format> <text-encoder-directory> <output.safetensors>"
        );
        let format = clumsy_nn::Direct::from_name(&args[1])?;
        ensure!(!std::path::Path::new(&args[3]).exists(), "output already exists");
        let encoder = clumsy_transformer::qwen::qwen3_vl::TextEncoder::load(&args[2], Device::Cpu).await?;
        let report = encoder
            .placement()
            .export(
                &args[3],
                clumsy_nn::ExportRequest::File {
                    buffer_bytes: 64 * 1024 * 1024,
                    metadata: &Default::default(),
                    encoding: clumsy_nn::EncodingPolicy::Selected {
                        format,
                        select: |name| name.ends_with("_proj.weight"),
                    },
                    observer: None,
                },
            )
            .await?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    ensure!(
        (2..=3).contains(&args.len()),
        "usage: qwen_image_conditioning <pipeline-directory> <prompt> [max-tokens]"
    );
    let max_tokens = args
        .get(2)
        .map(|value| value.parse())
        .transpose()
        .context("invalid max-tokens")?
        .unwrap_or(512);
    let conditioner = TextConditioner::load(&args[0], Device::from_env()?, ResidentOptions::default()).await?;
    let output = conditioner.encode(&args[1], max_tokens).await?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "component":"qwen_image_2_1_text",
            "shape":output.hidden_states().shape(),
            "dtype":format!("{:?}", output.hidden_states().dtype()),
            "conditioning_tokens":output.tokens().iter().map(|id| id.get()).collect::<Vec<_>>(),
            "weight_bytes":conditioner.encoder().placement().stats()?.resident_weight_bytes,
        }))?
    );
    Ok(())
}
