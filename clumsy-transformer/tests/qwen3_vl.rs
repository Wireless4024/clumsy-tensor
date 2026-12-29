//! Qwen3-VL conditioning contracts and saved HF boundary comparisons.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Result,
    SourceArchive,
    Tensor,
};
use clumsy_transformer::ResidentOptions;
use clumsy_transformer::{
    U24,
    progress::LoadProgress,
    qwen::{
        image2_1::{
            PromptProcessor,
            TextConditioner,
        },
        qwen3_vl::{
            Config,
            TextEncoder,
        },
    },
};
use serde::Deserialize;
#[cfg(feature = "ggml")]
use std::collections::BTreeMap;
use std::path::PathBuf;
mod fixtures;
mod support;

#[derive(Deserialize)]
struct Case {
    name: String,
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
}
#[derive(Deserialize)]
struct PromptCase {
    name: String,
    prompt: String,
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
    system_tokens: usize,
    #[serde(deserialize_with = "support::tokens")]
    conditioning_tokens: Vec<U24>,
}
#[derive(Deserialize)]
struct Reference {
    tensor_file: String,
    cases: Vec<Case>,
    prompts: Vec<PromptCase>,
}
fn fixture() -> PathBuf {
    fixtures::fixture("qwen3_vl")
}

#[clumsy_tensor::test]
#[ignore = "pinned odoma PEFT and Qwen-Image conditioner config; set CLUMSY_QWEN3_VL_ADAPTER_CASE"]
async fn published_text_adapter_fits_image_conditioner() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("CLUMSY_QWEN3_VL_ADAPTER_CASE").context("set conditioner case")?);
    let config = Config::from_json(serde_json::from_slice(&std::fs::read(root.join("config.json"))?)?)?;
    let file = clumsy_nn::peft::AdapterFile::open(root.join("adapter")).await?;
    config.validate_text_adapter(&file)?;
    let (lora, _factors) = file.read().await?;
    assert_eq!((lora.rank, lora.alpha, lora.targets.len()), (64, 128., 252));
    Ok(())
}
#[cfg(feature = "ggml")]
fn config() -> Result<Config> {
    Config::from_json(serde_json::from_slice(&std::fs::read(
        fixture().join("text_encoder/config.json"),
    )?)?)
}
fn small_config() -> serde_json::Value {
    serde_json::json!({
        "model_type":"qwen3_vl", "text_config":{
            "model_type":"qwen3_vl_text", "vocab_size":256,
            "hidden_size":64, "intermediate_size":128, "num_hidden_layers":2,
            "num_attention_heads":4, "num_key_value_heads":2, "head_dim":16,
            "max_position_embeddings":256, "rms_norm_eps":1e-6, "hidden_act":"silu",
            "rope_scaling":{"rope_type":"default","mrope_interleaved":true,"mrope_section":[4,2,2]},
            "rope_theta":5000000
        }
    })
}
#[test]
fn text_geometry_normalizes_legacy_rope_and_rejects_unsupported_models() -> Result<()> {
    let mut c = Config::from_json(small_config())?;
    assert_eq!(c.rope.rope_theta, 5_000_000.);
    assert_eq!(c.layer.head_dim, 16);
    assert_eq!(Config::from_json(serde_json::to_value(&c)?)?, c);
    c.edit_hf(|doc| doc["hidden_size"] = 96.into())?;
    assert_eq!((c.embedding.hidden_size, c.layer.hidden_size), (96, 96));
    let flat = serde_json::to_value(&c)?;
    assert_eq!(flat["rope_parameters"]["mrope_section"], serde_json::json!([4, 2, 2]));
    assert!(flat.get("layer").is_none() && flat.get("decoder").is_none());
    c.edit_hf(|doc| doc["head_dim"] = 7.into())?;
    assert_eq!(Config::from_json(serde_json::to_value(&c)?)?.layer.head_dim, 7);
    c.layer.hidden_size += 1;
    assert!(
        serde_json::to_value(c).is_err(),
        "one shared key cannot encode two different widths"
    );
    let mut invalid = small_config();
    invalid["text_config"]["hidden_act"] = "unknown".into();
    assert!(Config::from_json(invalid).is_err());
    let mut invalid = small_config();
    invalid["model_type"] = "qwen3_vl_moe".into();
    assert!(Config::from_json(invalid).is_err());
    // Transformers lets a filled rope_scaling replace rope_parameters.
    let mut both = small_config();
    both["text_config"]["rope_parameters"] = serde_json::json!(
        {"rope_type":"default","rope_theta":70,"mrope_section":[4,2,2],"mrope_interleaved":true});
    assert_eq!(Config::from_json(both.clone())?.rope.rope_theta, 5_000_000.);
    for unscaled in [serde_json::Value::Null, serde_json::json!({})] {
        both["text_config"]["rope_scaling"] = unscaled;
        assert_eq!(Config::from_json(both.clone())?.rope.rope_theta, 70.);
    }
    let mut edited = Config::from_json(small_config())?;
    edited.edit_hf(|doc| doc["rope_scaling"] = serde_json::json!({"rope_type":"linear","factor":2.0}))?;
    assert_eq!(serde_json::to_value(&edited)?["rope_parameters"]["rope_type"], "linear");
    // Transformers fills a legacy base only when rope_scaling lacks one: a nested base wins over the top-level key.
    let mut nested = small_config();
    nested["text_config"]["rope_scaling"]["rope_theta"] = 50.into();
    nested["text_config"].as_object_mut().unwrap().remove("rope_theta");
    assert_eq!(Config::from_json(nested.clone())?.rope.rope_theta, 50.);
    nested["text_config"]["rope_theta"] = 100.into();
    assert_eq!(Config::from_json(nested.clone())?.rope.rope_theta, 50.);
    // A present null is kept, as Transformers keeps it, and cannot be read as a base.
    nested["text_config"]["rope_scaling"]["rope_theta"] = serde_json::Value::Null;
    assert!(Config::from_json(nested).is_err());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn text_constructor_refuses_an_unsupported_rotary_kind_before_weights() -> Result<()> {
    let mut json = small_config();
    json["text_config"]["rope_scaling"]["rope_type"] = "linear".into();
    let config = Config::from_json(json)?;
    let archive = SourceArchive::from_bytes(b"\x08\0\0\0\0\0\0\0{}      ")?;
    let error = TextEncoder::from_archive(config, archive, Device::Cpu, ResidentOptions::default())
        .await
        .err()
        .expect("the text encoder does not implement linear RoPE");
    assert!(error.to_string().contains("rope_type Linear"), "{error:#}");
    Ok(())
}

async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?
        .as_slice::<f32>()?
        .to_vec())
}
async fn exact(actual: &Tensor, expected: &Tensor, name: &str) -> Result<()> {
    ensure!(actual.shape() == expected.shape(), "{name}: shape mismatch");
    ensure!(
        values(actual).await? == values(expected).await?,
        "{name}: values changed"
    );
    Ok(())
}
async fn compare(actual: &Tensor, expected: &Tensor, name: &str, strict: bool) -> Result<()> {
    ensure!(
        actual.dtype() == DType::BF16 && expected.dtype() == DType::BF16,
        "{name}: expected BF16 comparison"
    );
    let comparison = support::numerics::compare(actual, expected)
        .await
        .with_context(|| format!("{name}: invalid reference comparison"))?;
    println!(
        "HF_{} {name}: {comparison}",
        if strict { "PARITY" } else { "DIAGNOSTIC" }
    );
    ensure!(
        !strict || comparison.passed(),
        "{name}: HF reference budget exceeded: {comparison}"
    );
    Ok(())
}
#[cfg(feature = "ggml")]
async fn diagnose_internal(actual: &Tensor, expected: &Tensor, name: &str) -> Result<()> {
    ensure!(
        actual.dtype() == DType::BF16 && expected.dtype() == DType::BF16,
        "{name}: expected BF16 comparison"
    );
    let comparison =
        support::numerics::compare_with(actual, expected, support::numerics::Budget::SameImplementation).await?;
    println!("HF_INTERNAL_DIAGNOSTIC {name}: {comparison}");
    Ok(())
}

async fn check_reference(device: Device, backend: &str, strict: bool, raw_cases: Option<&[&str]>) -> Result<()> {
    let reference: Reference = serde_json::from_slice(&std::fs::read(
        fixture().join(format!("reference-bf16-{backend}.json")),
    )?)?;
    let mut answers = SourceArchive::open(fixture().join(reference.tensor_file)).await?;
    let model = TextEncoder::load(fixture().join("text_encoder"), device.clone()).await?;
    if let Some(names) = raw_cases {
        ensure!(
            !names.is_empty()
                && names
                    .iter()
                    .all(|name| reference.cases.iter().any(|case| case.name == *name)),
            "missing requested raw reference case"
        );
    }
    for case in reference
        .cases
        .iter()
        .filter(|case| raw_cases.is_none_or(|names| names.contains(&case.name.as_str())))
    {
        let mut observed = Vec::new();
        let output = model
            .encode_observed(&case.tokens, |name, value| {
                observed.push((name.to_owned(), value.clone()));
            })
            .await?;
        for (name, value) in observed {
            let expected = answers.load_tensor(&format!("{}.{}", case.name, name), &device).await?;
            compare(&value, &expected, &format!("{}.{}", case.name, name), strict).await?;
        }
        let expected = answers.load_tensor(&format!("{}.pre_norm", case.name), &device).await?;
        compare(&output, &expected, &format!("{}.pre_norm", case.name), strict).await?;
        let normalized = answers
            .load_tensor(&format!("{}.normalized", case.name), &device)
            .await?;
        let pre = values(&output).await?;
        let post = values(&normalized).await?;
        let difference = pre.iter().zip(post).map(|(&a, b)| (a - b).abs()).fold(0f32, f32::max);
        ensure!(difference > 0.1, "fixture must distinguish final normalization");
    }
    let conditioner = TextConditioner::new(model, PromptProcessor::load(fixture().join("processor"))?);
    for case in &reference.prompts {
        let prompt = conditioner.processor().prepare(&case.prompt, 256)?;
        assert_eq!(prompt.tokens(), case.tokens, "{} tokens", case.name);
        assert_eq!(prompt.system_tokens(), case.system_tokens, "{} prefix", case.name);
        assert_eq!(prompt.conditioning_tokens(), case.conditioning_tokens);
        let output = conditioner.encode(&case.prompt, 256).await?;
        assert_eq!(output.tokens(), case.conditioning_tokens);
        let expected = answers
            .load_tensor(&format!("{}.conditioning", case.name), &device)
            .await?;
        compare(
            output.hidden_states(),
            &expected,
            &format!("{}.conditioning", case.name),
            strict,
        )
        .await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF conditioning fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn cpu_qwen3_vl_reference_diagnostics() -> Result<()> {
    check_reference(Device::Cpu, "cpu", false, None).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated HF conditioning fixtures"]
async fn cuda_qwen3_vl_reference() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check_reference(device, "cuda", true, None).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated HF conditioning fixtures"]
async fn cuda_qwen3_vl_short_sequences_and_prompts_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check_reference(device, "cuda", true, Some(&["tokens1", "tokens9"])).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated HF conditioning fixtures; numerical diagnostics, not a parity gate"]
async fn cuda_qwen3_vl_reference_diagnostics() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check_reference(device, "cuda", false, None).await
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF conditioning fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn component_ownership_causality_limits_and_admission() -> Result<()> {
    let progress = LoadProgress::default();
    let rejection = TextEncoder::load_with_options(
        fixture().join("text_encoder"),
        Device::Cpu,
        ResidentOptions {
            phase_memory: clumsy_nn::resource::MemoryPolicy {
                host_bytes: Some(0),
                ..Default::default()
            },
            progress: Some(progress.clone()),
            ..Default::default()
        },
    )
    .await;
    assert!(rejection.is_err());
    let rejected = progress.snapshot();
    assert_eq!(rejected.completed_groups, 0);
    assert!(rejected.allocated_weight_bytes.values().all(|&bytes| bytes == 0));
    assert!(
        rejected
            .memory_admission
            .as_ref()
            .is_some_and(|report| report.require().is_err())
    );
    let model = TextEncoder::load_with_options(
        fixture().join("text_encoder"),
        Device::Cpu,
        ResidentOptions {
            progress: Some(progress.clone()),
            ..Default::default()
        },
    )
    .await?;
    assert!(
        progress
            .snapshot()
            .memory_admission
            .as_ref()
            .context("load report")?
            .require()
            .is_ok()
    );
    let names: Vec<_> = model
        .placement()
        .groups()?
        .into_iter()
        .flat_map(|g| g.members)
        .collect();
    assert_eq!(names.len(), 1 + 11 * model.config().decoder.num_hidden_layers);
    assert!(
        !names
            .iter()
            .any(|name| name.as_ref() == "model.language_model.norm.weight"
                || name.starts_with("lm_head.")
                || name.starts_with("model.visual."))
    );
    let full = [3, 11, 17, 29, 23, 41, 53, 71, 89].map(U24::new);
    let a = model.encode(&full).await?;
    let repeated = model.encode(&full).await?;
    exact(&a, &repeated, "fresh calls").await?;
    let mut changed = full;
    changed[5..].fill(U24::new(95));
    let b = model.encode(&changed).await?;
    exact(&a.narrow(0, 0, 5)?, &b.narrow(0, 0, 5)?, "causal prefix").await?;
    let before = model.placement().stats()?.outer_acquisitions;
    assert!(model.encode(&[]).await.is_err());
    assert!(
        model
            .encode(&[U24::new(model.config().embedding.vocab_size as u32)])
            .await
            .is_err()
    );
    assert!(
        model
            .encode(&vec![U24::new(1); model.config().decoder.max_position_embeddings + 1])
            .await
            .is_err()
    );
    assert_eq!(
        model.placement().stats()?.outer_acquisitions,
        before,
        "reject before acquiring execution"
    );
    let processor = PromptProcessor::load(fixture().join("processor"))?;
    assert!(processor.prepare("A red cube.", 1).is_err());
    assert!(processor.prepare("A red cube.", 0).is_err());
    for media in ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"] {
        assert!(processor.prepare(media, 256).is_err());
    }
    let conditioner = TextConditioner::new(model, processor);
    let prompt = conditioner.processor().prepare("A red cube.", 256)?;
    let full = conditioner.encoder().encode(prompt.tokens()).await?;
    let retained = conditioner.encode("A red cube.", 256).await?;
    exact(
        retained.hidden_states(),
        &full.narrow(0, prompt.system_tokens(), retained.tokens().len())?,
        "trim only the system",
    )
    .await?;
    assert_eq!(conditioner.encoder().placement().stats()?.active_leases, 0);
    let expected = values(retained.hidden_states()).await?;
    drop(full);
    drop(conditioner);
    assert_eq!(
        values(retained.hidden_states()).await?,
        expected,
        "conditioning owns its data"
    );
    Ok(())
}

#[cfg(feature = "ggml")]
struct Directory(PathBuf);
#[cfg(feature = "ggml")]
impl Directory {
    fn new() -> Result<Self> {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("target")
            .join(format!("qwen3-vl-export-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&path)?;
        Ok(Self(path))
    }
}
#[cfg(feature = "ggml")]
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
#[cfg(feature = "ggml")]
async fn check_q8(device: Device) -> Result<()> {
    let temporary = Directory::new()?;
    let dense = TextEncoder::load(fixture().join("text_encoder"), device.clone()).await?;
    let path = temporary.0.join("q8.safetensors");
    let report = dense
        .placement()
        .export(
            &path,
            clumsy_nn::ExportRequest::File {
                buffer_bytes: 4096,
                metadata: &BTreeMap::new(),
                encoding: clumsy_nn::EncodingPolicy::Selected {
                    format: clumsy_nn::QuantizedFormat::Q8_0,
                    select: |name| name.ends_with("_proj.weight"),
                },
                observer: None,
            },
        )
        .await?;
    let source = SourceArchive::open(&path).await?;
    let inventory = source.inspect_state()?;
    let encoded: Vec<_> = inventory
        .state
        .iter()
        .filter(|entry| entry.encoding.is_some())
        .collect();
    assert_eq!(encoded.len(), 7 * dense.config().decoder.num_hidden_layers);
    assert!(
        encoded
            .iter()
            .all(|entry| entry.encoding == Some(clumsy_compute::encoding::QuantizedFormat::Q8_0))
    );
    assert!(
        inventory
            .state
            .iter()
            .all(|entry| !entry.name.starts_with("model.visual.")
                && entry.name.as_ref() != "model.language_model.norm.weight"
                && !entry.name.starts_with("lm_head."))
    );
    let quantized = TextEncoder::from_archive(config()?, source, device.clone(), ResidentOptions::default()).await?;
    let tokens = [3, 11, 17, 29, 23, 41, 53, 71, 89].map(U24::new);
    let reference = dense.encode(&tokens).await?;
    let actual = quantized.encode(&tokens).await?;
    diagnose_internal(&actual, &reference, "Q8_0 versus dense (quantization diagnostic)").await?;
    let bundle = quantized.placement().resource_bundle()?;
    let resident_encoded: Vec<_> = bundle
        .backings
        .iter()
        .flat_map(|backing| &backing.members)
        .filter(|member| member.encoding.is_some())
        .collect();
    assert_eq!(resident_encoded.len(), encoded.len());
    for member in resident_encoded {
        assert_eq!(member.encoding, Some(clumsy_compute::encoding::QuantizedFormat::Q8_0));
        assert_eq!(
            member.payload_bytes,
            (member.shape.iter().product::<usize>() / 32 * 34) as u64
        );
    }
    println!(
        "QWEN3_VL_Q8 {device:?} tensors={} encoded={} payload_bytes={} bundle_bytes={}",
        report.tensors,
        report.quantized_tensors,
        report.payload_bytes,
        bundle.backings.iter().map(|backing| backing.bytes).sum::<u64>()
    );
    assert_eq!(quantized.placement().stats()?.active_leases, 0);
    // The component-only export contains neither the final norm nor an LM head,
    // yet it loads and evaluates through the ordinary archive/Linear machinery.
    Ok(())
}
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "generated HF conditioning fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn cpu_qwen3_vl_q8_component() -> Result<()> {
    check_q8(Device::Cpu).await
}
#[cfg(all(feature = "ggml", feature = "cuda"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated HF conditioning fixtures"]
async fn cuda_qwen3_vl_q8_component() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check_q8(device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_qwen3_vl_short_sequences_and_prompts_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check_reference(device, "cuda", true, Some(&["tokens1", "tokens9"])).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_qwen3_vl_reference_diagnostics() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check_reference(device, "cuda", false, None).await
}

#[cfg(all(feature = "ggml", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_qwen3_vl_q8_component() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check_q8(device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and the generated independent CUDA reference fixture"]
async fn hip_qwen3_vl_reference() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check_reference(device, "cuda", true, None).await
}
