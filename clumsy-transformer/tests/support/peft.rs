//! PEFT adapter directories written the way PEFT saves them, without the writer under test.
#![allow(dead_code)] // Individual test targets use different parts of this module.

use anyhow::Result;
use clumsy_nn::{
    DType,
    Tensor,
};
use clumsy_tensor::bytes::to_le_bytes;
use safetensors::tensor::TensorView;
use std::path::{
    Path,
    PathBuf,
};

/// A scratch adapter directory, removed when dropped.
pub struct Directory(pub PathBuf);
impl Directory {
    pub fn path(&self) -> String {
        self.0.to_string_lossy().into_owned()
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A saved PEFT 0.22.0 `LoraConfig` at its defaults, with short-name `target_modules` as
/// users write them, so a reader has to take the adapted modules from the tensor names.
pub fn config(rank: usize, alpha: f64, overrides: serde_json::Value) -> serde_json::Value {
    // Parsed rather than built with `json!`, whose expansion recurses once per field.
    let mut config: serde_json::Value = serde_json::from_str(
        r#"{
        "alora_invocation_tokens": null, "alpha_pattern": {}, "arrow_config": null, "astra_config": null,
        "auto_mapping": null, "base_model_name_or_path": "tiny-base", "bias": "none", "corda_config": null,
        "ensure_weight_tying": false, "eva_config": null, "exclude_modules": null, "fan_in_fan_out": false,
        "inference_mode": true, "init_lora_weights": true, "kasa_config": null, "layer_replication": null,
        "layers_pattern": null, "layers_to_transform": null, "loftq_config": {}, "lora_bias": false,
        "lora_dropout": 0.05, "lora_ga_config": null, "megatron_config": null,
        "megatron_core": "megatron.core", "modules_to_save": null, "monteclora_config": null,
        "peft_type": "LORA", "peft_version": "0.22.0", "qalora_group_size": 16, "rank_pattern": {},
        "revision": null, "target_modules": ["o_proj", "q_proj", "v_proj"], "target_parameters": null,
        "task_type": "CAUSAL_LM", "trainable_token_indices": null, "use_bdlora": null, "use_dora": false,
        "use_qalora": false, "use_rslora": false, "velora_config": null
        }"#,
    )
    .expect("fixture configuration");
    config["r"] = rank.into();
    config["lora_alpha"] = alpha.into();
    for (name, value) in overrides.as_object().expect("override object") {
        config[name] = value.clone();
    }
    config
}

/// Serialized `adapter_model.safetensors` holding `tensors` under their full names.
pub async fn weights(tensors: &[(String, Tensor)]) -> Result<Vec<u8>> {
    let mut data = Vec::with_capacity(tensors.len());
    for (name, tensor) in tensors {
        let dtype = match tensor.dtype() {
            DType::F32 => safetensors::Dtype::F32,
            DType::F64 => safetensors::Dtype::F64,
            DType::F16 => safetensors::Dtype::F16,
            DType::BF16 => safetensors::Dtype::BF16,
            other => anyhow::bail!("no adapter fixture dtype for {other:?}"),
        };
        data.push((name, dtype, tensor.shape(), to_le_bytes(tensor).await?));
    }
    let views = data
        .iter()
        .map(|(name, dtype, shape, bytes)| Ok((*name, TensorView::new(*dtype, shape.clone(), bytes)?)))
        .collect::<Result<Vec<_>>>()?;
    Ok(safetensors::serialize(
        views,
        Some([("format".to_owned(), "pt".to_owned())].into_iter().collect()),
    )?)
}

/// `(A, B)` of `module` under PEFT's names, stored in `dtype`.
pub async fn factors(module: &str, a: &Tensor, b: &Tensor, dtype: DType) -> Result<Vec<(String, Tensor)>> {
    Ok(vec![
        (
            format!("base_model.model.{module}.lora_A.weight"),
            a.to_dtype(dtype).await?,
        ),
        (
            format!("base_model.model.{module}.lora_B.weight"),
            b.to_dtype(dtype).await?,
        ),
    ])
}

/// Write `adapter_config.json` and `adapter_model.safetensors` into a new directory under
/// `root`. Each call gets its own directory, so tests of one process do not collide.
pub async fn directory(root: &Path, config: &serde_json::Value, tensors: &[(String, Tensor)]) -> Result<Directory> {
    static DIRECTORIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let path = root.join(format!(
        "peft-adapter-{}-{}",
        std::process::id(),
        DIRECTORIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&path)?;
    let directory = Directory(path);
    std::fs::write(
        directory.0.join("adapter_config.json"),
        serde_json::to_vec_pretty(config)?,
    )?;
    std::fs::write(directory.0.join("adapter_model.safetensors"), weights(tensors).await?)?;
    Ok(directory)
}
