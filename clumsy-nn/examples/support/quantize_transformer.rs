//! Projection-only conversion for the supported BF16 text checkpoints.
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::encoding::ScaledF8E4M3FN;
use clumsy_nn::{
    DType,
    Device,
    SourceArchive,
    TensorMut,
    VarStore,
};
use clumsy_tensor::Fp8Scale;
use std::path::PathBuf;

fn projection(name: &str, prefix: &str) -> bool {
    let Some(rest) = name.strip_prefix(prefix).and_then(|s| s.strip_prefix(".layers.")) else {
        return false;
    };
    let Some((layer, rest)) = rest.split_once('.') else {
        return false;
    };
    layer.parse::<usize>().is_ok()
        && matches!(
            rest,
            "self_attn.q_proj.weight"
                | "self_attn.k_proj.weight"
                | "self_attn.v_proj.weight"
                | "self_attn.o_proj.weight"
                | "mlp.gate_proj.weight"
                | "mlp.up_proj.weight"
                | "mlp.down_proj.weight"
                | "linear_attn.in_proj_qkv.weight"
                | "linear_attn.in_proj_z.weight"
                | "linear_attn.in_proj_a.weight"
                | "linear_attn.in_proj_b.weight"
                | "linear_attn.out_proj.weight"
        )
}
pub async fn run() -> clumsy_nn::Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 3,
        "usage: quantize_transformer SOURCE_DIRECTORY OUTPUT.safetensors fp8|BLOCK_FORMAT"
    );
    let source = PathBuf::from(&args[0]);
    let output = PathBuf::from(&args[1]);
    ensure!(!output.exists(), "output already exists: {}", output.display());
    let format = args[2].to_str().context("format must be UTF-8")?;
    let direct = (format != "fp8")
        .then(|| clumsy_nn::Direct::from_name(format))
        .transpose()?;
    let config: serde_json::Value = serde_json::from_slice(&std::fs::read(source.join("config.json"))?)?;
    let text = config.get("text_config").unwrap_or(&config);
    let kind = text["model_type"].as_str().context("missing model_type")?;
    ensure!(
        matches!(kind, "smollm3" | "qwen3_5_text" | "gemma4_text"),
        "unsupported text model {kind}"
    );
    let layers = text["num_hidden_layers"]
        .as_u64()
        .context("missing num_hidden_layers")? as usize;
    let device = Device::from_env()?;
    let mut archive = SourceArchive::open(&source).await?;
    let prefix = if archive
        .tensors()
        .contains_key("model.language_model.embed_tokens.weight")
    {
        "model.language_model"
    } else {
        "model"
    };
    let descriptors = archive
        .tensors()
        .iter()
        .filter(|(name, _)| name.starts_with(&format!("{prefix}.")) || name.as_ref() == "lm_head.weight")
        .map(|(name, info)| (name.clone(), info.clone()))
        .collect::<Vec<_>>();
    let selected = descriptors.iter().filter(|(name, _)| projection(name, prefix)).count();
    ensure!(selected > 0, "checkpoint contains no selected projection matrices");
    if kind == "smollm3" {
        ensure!(
            selected == 7 * layers,
            "expected seven projection matrices per SmolLM3 layer"
        );
    }
    let store = VarStore::new();
    let mut packed = 0;
    let mut original_bytes = 0usize;
    for (name, info) in descriptors {
        let dtype = info.tensor_dtype()?;
        ensure!(
            matches!(dtype, DType::BF16 | DType::F32),
            "expected floating-point source tensor {name}"
        );
        original_bytes += info.length;
        if projection(&name, prefix) {
            ensure!(
                info.shape.len() == 2 && dtype == DType::BF16,
                "expected BF16 projection matrix {name}"
            );
            let dense = archive.load_tensor(&name, &device).await?;
            let value = match direct {
                Some(format) => clumsy_tensor::quantized::quantize_direct(&dense, format).await?,
                None => clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&dense, Fp8Scale::AbsMax).await?,
            }
            .to_device(&Device::Cpu)
            .await?;
            store.insert_quantized_parameter(&name, value)?;
            packed += 1;
            eprintln!("encoded {packed}/{selected} {name}");
        } else {
            // Embeddings/LM head, normalization, convolution and PLE stay unchanged.
            let value = TensorMut::copy(&archive.load_tensor(&name, &Device::Cpu).await?).await?;
            store.insert_parameter(&name, value)?;
        }
    }
    archive.check_generation().await?;
    store.save(&output).await?;
    println!(
        "TRANSFORMER_QUANTIZED model={kind} format={format} matrices={packed} source_bytes={original_bytes} saved_bytes={} output={}",
        std::fs::metadata(&output)?.len(),
        output.display()
    );
    Ok(())
}
