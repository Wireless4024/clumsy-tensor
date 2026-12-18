use super::{
    CONFIG,
    WEIGHTS,
};
use crate::{
    DType,
    LoraConfig,
    LoraFactors,
    Result,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::bytes::to_le_bytes;
use safetensors::{
    Dtype,
    tensor::TensorView,
};
use std::{
    fs,
    io::Write,
    path::Path,
};

/// Write a new PEFT directory. A and B are saved unchanged with the training
/// alpha in the config. Use `None` for a generic model with no PEFT task head.
/// The keys in `config` and `factors` must be the receiving model's exact names.
pub async fn save(
    directory: impl AsRef<Path>,
    config: &LoraConfig,
    factors: &LoraFactors,
    base: Option<&str>,
    task: Option<&str>,
) -> Result<()> {
    let directory = directory.as_ref();
    let bytes = encode(config, factors, "base_model.model.", 1.).await?;
    // PEFT suffix-matches list entries, but full-matches a single regex.
    // Export the exact named projections, not every layer ending in their name.
    let exact = config
        .targets
        .iter()
        .map(|name| {
            let mut literal = String::new();
            for ch in name.chars() {
                if r"\.^$|?*+()[]{}".contains(ch) {
                    literal.push('\\');
                }
                literal.push(ch);
            }
            literal
        })
        .collect::<Vec<_>>()
        .join("|");
    let metadata = serde_json::to_vec_pretty(
        &serde_json::json!({"peft_type":"LORA", "bias":"none", "inference_mode":true, "base_model_name_or_path":base,"task_type":task,"r":config.rank,"lora_alpha":config.alpha,"target_modules":format!("(?:{exact})")}),
    )?;
    fs::create_dir(directory).context("create new PEFT directory")?;
    fs::write(directory.join(WEIGHTS), bytes)?;
    fs::write(directory.join(CONFIG), metadata)?;
    Ok(())
}

/// Write one component-prefixed A/B file for Diffusers and model-only loaders.
/// The file uses unit scale: fold the *training* scale into the exported F32 B
/// copy, so consumers without alpha metadata cannot silently drop it. This is
/// an inference export, not a training-state checkpoint; non-binary scales can
/// round differently from scaling the product. A fold that overflows or rounds
/// a nonzero product to zero is refused before creating the file. No user strength is baked in.
pub async fn save_component(
    file: impl AsRef<Path>,
    component: &str,
    config: &LoraConfig,
    factors: &LoraFactors,
) -> Result<()> {
    ensure!(
        !component.is_empty() && !component.contains('.'),
        "expected one component name"
    );
    let scale = crate::lora::scaling(config.rank, config.alpha)? as f32;
    let bytes = encode(config, factors, &format!("{component}."), scale).await?;
    fs::File::create_new(file.as_ref())
        .context("create new component adapter")?
        .write_all(&bytes)?;
    Ok(())
}
async fn encode(config: &LoraConfig, factors: &LoraFactors, prefix: &str, scale: f32) -> Result<Vec<u8>> {
    config.check()?;
    ensure!(
        config.targets.len() == factors.iter().count(),
        "adapter targets and factor count differ"
    );
    let mut tensors = Vec::new();
    for target in &config.targets {
        ensure!(!target.is_empty(), "PEFT requires a named target");
        let [a, b] = factors
            .get(target)
            .with_context(|| format!("missing LoRA factors for {target}"))?;
        ensure!(a.shape()[0] == config.rank, "LoRA rank does not match {target}");
        for (name, t) in [("A", a), ("B", b)] {
            ensure!(t.dtype() == DType::F32, "expected F32 factors");
            let mut data = to_le_bytes(t).await?;
            if name == "B" && scale != 1. {
                for word in data.as_chunks_mut::<4>().0 {
                    let value = f32::from_le_bytes(*word);
                    let scaled = value * scale;
                    ensure!(
                        scaled.is_finite() && (scaled != 0. || value == 0. || scale == 0.),
                        "cannot fold LoRA scale {scale} into B for {target}: {value} * {scale} is outside the F32 range"
                    );
                    word.copy_from_slice(&scaled.to_le_bytes());
                }
            }
            tensors.push((format!("{prefix}{target}.lora_{name}.weight"), t.shape(), data));
        }
    }
    let views = tensors
        .iter()
        .map(|(name, shape, data)| Ok((name, TensorView::new(Dtype::F32, shape.clone(), data)?)))
        .collect::<Result<Vec<_>>>()?;
    Ok(safetensors::serialize(
        views,
        Some([("format".into(), "pt".into())].into_iter().collect()),
    )?)
}
