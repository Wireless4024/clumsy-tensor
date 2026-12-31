//! Independent VoiceDesign/Base prompt and unequal-width predictor references.
//!
//! Install beside qwen3_tts_custom_voice.rs after generating the matching fixture.
//! CLUMSY_TTS_VOICES_REFERENCE selects the root containing voice_design/ and base/.
//! Both native backends use saved independent CUDA BF16 Flash logits as oracle:
//! CUDA and HIP use the shared BF16 reference budget; CPU retains diagnostic stages
//! and the existing one-percent perplexity gate. No reference job runs here.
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
    U24,
};
use clumsy_tensor::operation::shape;
use clumsy_transformer::qwen::qwen3_tts::{
    ModelIdentity,
    PreparedSpeaker,
    generator::{
        CodeFrame,
        Model,
        ModelKind,
        TextProcessor,
        TokenizedVoice,
    },
};
use serde::Deserialize;
use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    path::{
        Path,
        PathBuf,
    },
};
mod support;

const DONOR_REVISION: &str = "022e286b98fbec7e1e916cb940cdf532cd9f488e";

#[derive(Deserialize)]
struct Prompt {
    name: String,
    text: String,
    tokens: Vec<u32>,
    language: String,
    positions: usize,
    instruction: Option<String>,
    instruction_tokens: Vec<u32>,
    speaker_tensor: Option<String>,
}
#[derive(Deserialize)]
struct TalkerCase {
    name: String,
    trace: Vec<String>,
    labels: Vec<usize>,
    chunks: Vec<usize>,
}
#[derive(Deserialize)]
struct PredictorCase {
    name: String,
    trace: Vec<String>,
    cached_trace: Vec<String>,
    codes: [u32; 16],
}
#[derive(Deserialize)]
struct Reference {
    tensor_file: String,
    checkpoint: String,
    checkpoint_mode: String,
    source_revision: String,
    model_kind: String,
    dtype: String,
    backend: String,
    attention: String,
    sdpa_backend: String,
    prompts: Vec<Prompt>,
    talker_cases: Vec<TalkerCase>,
    predictor_cases: Vec<PredictorCase>,
}

fn token_ids(ids: &[u32]) -> Result<Vec<U24>> {
    ensure!(ids.iter().all(|&id| id <= U24::MAX), "fixture token exceeds U24");
    Ok(ids.iter().map(|&id| U24::new(id)).collect())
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

async fn compare(actual: &Tensor, expected: &Tensor, name: &str, strict: bool) -> Result<()> {
    ensure!(
        actual.dtype() == DType::BF16 && expected.dtype() == DType::BF16,
        "{name}: BF16 storage changed"
    );
    let comparison = support::numerics::compare(actual, expected)
        .await
        .with_context(|| format!("{name}: reference comparison"))?;
    println!(
        "TTS_VOICES_{} {name}: {comparison}",
        if strict { "PARITY" } else { "DIAGNOSTIC" }
    );
    ensure!(
        !strict || comparison.passed(),
        "{name}: strict BF16 reference gate failed: {comparison}"
    );
    Ok(())
}

async fn perplexity(actual: &Tensor, expected: &Tensor, labels: &[usize], name: &str) -> Result<()> {
    ensure!(
        actual.shape() == expected.shape() && actual.layout().dim(0) == labels.len() && !labels.is_empty(),
        "{name}: label/logit shape mismatch"
    );
    let width = actual.layout().dim(1);
    ensure!(
        labels.iter().all(|&label| label < width),
        "{name}: label outside vocabulary"
    );
    let nll = |values: &[f32]| -> Result<f64> {
        let mut sum = 0.;
        for (row, &label) in values.chunks_exact(width).zip(labels) {
            ensure!(row.iter().all(|value| value.is_finite()), "{name}: nonfinite logits");
            let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            sum += maximum
                + row
                    .iter()
                    .map(|&value| (f64::from(value) - maximum).exp())
                    .sum::<f64>()
                    .ln()
                - f64::from(row[label]);
        }
        Ok(sum / labels.len() as f64)
    };
    let actual_nll = nll(&values(actual).await?)?;
    let reference_nll = nll(&values(expected).await?)?;
    let relative = (actual_nll - reference_nll).exp() - 1.;
    println!(
        "TTS_VOICES_PERPLEXITY {name}: native_nll={actual_nll:.9} hf_nll={reference_nll:.9} relative={relative:.9}"
    );
    ensure!(
        relative.abs() <= 0.01,
        "{name}: CPU BF16 perplexity differs by more than 1%"
    );
    Ok(())
}

async fn observations(
    observed: Vec<(String, Tensor)>,
    expected: &[String],
    name: &str,
    answers: &mut SourceArchive<'_>,
    strict: bool,
    failures: &mut Vec<String>,
) -> Result<()> {
    let names = observed.iter().map(|(name, _)| name.clone()).collect::<BTreeSet<_>>();
    let expected_names = expected.iter().cloned().collect::<BTreeSet<_>>();
    ensure!(
        names == expected_names,
        "{name}: independently captured stages differ: native={names:?}, reference={expected_names:?}"
    );
    ensure!(observed.len() == names.len(), "{name}: duplicate native stage names");
    for (stage, actual) in observed {
        let key = format!("{name}.{stage}");
        let expected = answers.load_tensor(&key, &Device::Cpu).await?;
        if let Err(error) = compare(&actual, &expected, &key, strict).await {
            failures.push(error.to_string());
        }
    }
    Ok(())
}

async fn check(root: &Path, kind: ModelKind, device: Device, strict: bool) -> Result<()> {
    let reference: Reference = serde_json::from_slice(&std::fs::read(root.join("reference-bf16-cuda.json"))?)?;
    let kind_name = match kind {
        ModelKind::VoiceDesign => "voice_design",
        ModelKind::Base => "base",
        ModelKind::CustomVoice => anyhow::bail!("this fixture covers VoiceDesign and Base"),
    };
    ensure!(
        reference.source_revision == DONOR_REVISION
            && reference.model_kind == kind_name
            && reference.checkpoint == "model"
            && reference.checkpoint_mode == "seeded-saved-and-reloaded",
        "unexpected VoiceDesign/Base fixture provenance"
    );
    ensure!(
        reference.dtype == "bfloat16"
            && reference.backend == "cuda"
            && reference.attention == "sdpa"
            && reference.sdpa_backend == "flash",
        "expected independent CUDA BF16 Flash references"
    );
    let prompt_count = if kind == ModelKind::VoiceDesign { 4 } else { 3 };
    let talker_count = if kind == ModelKind::Base { 5 } else { 4 };
    ensure!(
        reference.prompts.len() == prompt_count
            && reference.talker_cases.len() == talker_count
            && reference.predictor_cases.len() == 4,
        "incomplete VoiceDesign/Base reference coverage"
    );
    let checkpoint = root.join(&reference.checkpoint);
    let mut answers = SourceArchive::open(root.join(&reference.tensor_file)).await?;
    let model = Model::load_with_options(&checkpoint, device.clone(), Default::default()).await?;
    let config = model.config();
    ensure!(config.tts_model_type == kind, "native model kind changed");
    ensure!(
        config.talker_config.stack.backbone.hidden_size == 64
            && config.talker_config.code_predictor_config.backbone.hidden_size == 32,
        "fixture must execute the real 64-to-32 predictor projection"
    );
    let processor = TextProcessor::load(&checkpoint, config)?;
    let serialized_processor = TextProcessor::load(root.join("processor"), config)?;
    let source = SourceArchive::open(&checkpoint).await?;
    let expected_weights: BTreeSet<_> = source
        .tensors()
        .keys()
        .filter(|name| name.starts_with("talker."))
        .cloned()
        .collect();
    for suffix in ["weight", "bias"] {
        ensure!(
            expected_weights.contains(format!("talker.code_predictor.small_to_mtp_projection.{suffix}").as_str()),
            "fixture omitted the learned predictor projection {suffix}"
        );
    }
    let report = model.placement().report()?;
    let declared: BTreeSet<_> = report
        .groups
        .iter()
        .flat_map(|group| group.members.iter().cloned())
        .collect();
    ensure!(
        declared == expected_weights,
        "native loader must own every selected talker tensor"
    );
    ensure!(
        report.weight_bytes.values().sum::<u64>()
            == source
                .tensors()
                .iter()
                .filter(|(name, _)| expected_weights.contains(*name))
                .map(|(_, tensor)| tensor.length as u64)
                .sum::<u64>(),
        "native resident weight bytes disagree with the independent checkpoint"
    );
    let identity = ModelIdentity {
        source: format!("seeded:{kind_name}"),
        revision: DONOR_REVISION.into(),
    };
    let mut failures = Vec::new();
    let mut prompt_last = BTreeMap::new();
    let mut reference_last = BTreeMap::new();
    for prompt in &reference.prompts {
        let ids = token_ids(&prompt.tokens)?;
        ensure!(
            processor.encode(&prompt.text)? == ids,
            "{}: local vocabulary/merges tokenization",
            prompt.name
        );
        ensure!(
            serialized_processor.encode(&prompt.text)? == ids,
            "{}: serialized tokenizer",
            prompt.name
        );
        let instructions = token_ids(&prompt.instruction_tokens)?;
        if let Some(text) = &prompt.instruction {
            ensure!(
                processor.encode_instruction(text)? == instructions,
                "{}: instruction tokenizer",
                prompt.name
            );
            ensure!(
                serialized_processor.encode_instruction(text)? == instructions,
                "{}: serialized instruction tokenizer",
                prompt.name
            );
        }
        let speaker = if let Some(name) = &prompt.speaker_tensor {
            let tensor = answers.load_tensor(name, &Device::Cpu).await?;
            ensure!(
                tensor.dtype() == DType::F32 && tensor.shape() == [64],
                "fixture speaker is a host F32 vector"
            );
            let original = PreparedSpeaker::new(identity.clone(), values(&tensor).await?)?;
            let restored = PreparedSpeaker::from_safetensors(&original.to_safetensors()?, identity.clone(), 64)?;
            ensure!(
                restored.values() == original.values(),
                "saved host speaker values changed"
            );
            restored.model().check_base(&identity)?;
            restored.validate_width(64)?;
            Some(restored)
        } else {
            None
        };
        let voice = match kind {
            ModelKind::VoiceDesign => {
                ensure!(
                    speaker.is_none() && prompt.instruction.is_some() && !instructions.is_empty(),
                    "VoiceDesign requires instruction-only conditioning"
                );
                TokenizedVoice::Design(&instructions)
            }
            ModelKind::Base => {
                ensure!(
                    prompt.instruction.is_none() && instructions.is_empty(),
                    "Base fixture uses x-vector-only conditioning"
                );
                TokenizedVoice::Speaker(speaker.as_ref().context("Base fixture omitted speaker vector")?)
            }
            ModelKind::CustomVoice => unreachable!(),
        };
        let mut observed = Vec::new();
        let conditioning = model
            .condition_observed(&ids, voice, &prompt.language, |name, tensor| {
                observed.push((name.to_owned(), tensor.clone()));
            })
            .await?;
        ensure!(
            conditioning.embeddings().shape() == [prompt.positions, 64],
            "{}: prompt geometry",
            prompt.name
        );
        for (part, actual) in [
            ("input", conditioning.embeddings()),
            ("pad", conditioning.pad_embedding()),
        ] {
            let key = format!("{}.{part}", prompt.name);
            let expected = answers.load_tensor(&key, &Device::Cpu).await?;
            if let Err(error) = compare(actual, &expected, &key, strict).await {
                failures.push(error.to_string());
            }
        }
        if prompt.instruction.is_some() {
            let actual = &observed
                .iter()
                .find(|(name, _)| name == "instruction")
                .context("native instruction projection was not observed")?
                .1;
            let key = format!("{}.instruction", prompt.name);
            let expected = answers.load_tensor(&key, &Device::Cpu).await?;
            if let Err(error) = compare(actual, &expected, &key, strict).await {
                failures.push(error.to_string());
            }
        }
        let output = model.forward_talker(conditioning.embeddings()).await?;
        let key = format!("{}.logits", prompt.name);
        let expected = answers.load_tensor(&key, &Device::Cpu).await?;
        if let Err(error) = compare(&output.logits, &expected, &key, strict).await {
            failures.push(error.to_string());
        }
        if !strict {
            let labels = (0..prompt.positions)
                .map(|index| (37 + 113 * index) % 2048)
                .collect::<Vec<_>>();
            if let Err(error) = perplexity(&output.logits, &expected, &labels, &key).await {
                failures.push(error.to_string());
            }
        }
        prompt_last.insert(
            prompt.name.clone(),
            values(&output.logits.narrow(0, prompt.positions - 1, 1)?).await?,
        );
        reference_last.insert(
            prompt.name.clone(),
            values(&expected.narrow(0, prompt.positions - 1, 1)?).await?,
        );
    }
    let (unchanged, changed) = if kind == ModelKind::VoiceDesign {
        ("design_en", "design_changed")
    } else {
        ("base_en", "base_changed")
    };
    ensure!(
        reference_last[unchanged] != reference_last[changed],
        "{kind_name}: independent changed-voice probe has no output signal"
    );
    ensure!(
        prompt_last[unchanged] != prompt_last[changed],
        "{kind_name}: changed voice must affect next-code logits"
    );

    for case in &reference.talker_cases {
        let input = answers.load_tensor(&format!("{}.input", case.name), &device).await?;
        let expected = answers
            .load_tensor(&format!("{}.logits", case.name), &Device::Cpu)
            .await?;
        let mut observed = Vec::new();
        let output = model
            .forward_talker_observed(&input, |name, tensor| observed.push((name.to_owned(), tensor.clone())))
            .await?;
        observations(observed, &case.trace, &case.name, &mut answers, strict, &mut failures).await?;
        if !strict && let Err(error) = perplexity(&output.logits, &expected, &case.labels, &case.name).await {
            failures.push(error.to_string());
        }
        let count = input.layout().dim(0);
        ensure!(
            case.chunks.iter().all(|&chunk| chunk > 0) && case.chunks.iter().sum::<usize>() == count,
            "{}: independent cache partition",
            case.name
        );
        let mut session = model.session(count).await?;
        let mut pieces = Vec::new();
        let mut offset = 0;
        for &chunk in &case.chunks {
            let output = session.forward(&input.narrow(0, offset, chunk)?).await?;
            pieces.push(output.logits);
            offset += chunk;
            ensure!(session.len() == offset, "{}: published cache length", case.name);
        }
        let cached = shape::cat(&pieces, 0).await?;
        let key = format!("{}.cached_logits", case.name);
        let expected = answers.load_tensor(&key, &Device::Cpu).await?;
        if let Err(error) = compare(&cached, &expected, &key, strict).await {
            failures.push(error.to_string());
        }
        if !strict && let Err(error) = perplexity(&cached, &expected, &case.labels, &key).await {
            failures.push(error.to_string());
        }
    }

    let mut predictor_outputs = BTreeMap::new();
    let mut cached_outputs = BTreeMap::new();
    for case in &reference.predictor_cases {
        let previous = answers.load_tensor(&format!("{}.previous", case.name), &device).await?;
        let expected = answers
            .load_tensor(&format!("{}.logits", case.name), &Device::Cpu)
            .await?;
        let frame = CodeFrame::new(case.codes)?;
        let mut observed = Vec::new();
        let logits = model
            .predictor_logits_observed(&previous, &frame, |name, tensor| {
                observed.push((name.to_owned(), tensor.clone()));
            })
            .await?;
        for (name, shape) in [("input", [16, 64]), ("projected_input", [16, 32])] {
            ensure!(
                observed
                    .iter()
                    .find(|(stage, _)| stage == name)
                    .context("missing predictor projection stage")?
                    .1
                    .shape()
                    == shape,
                "{}.{name}: predictor projection geometry",
                case.name
            );
        }
        observations(observed, &case.trace, &case.name, &mut answers, strict, &mut failures).await?;
        let mut observed = Vec::new();
        let cached = model
            .predictor_cached_logits_observed(&previous, &frame, |name, tensor| {
                observed.push((name.to_owned(), tensor.clone()));
            })
            .await?;
        observations(
            observed,
            &case.cached_trace,
            &case.name,
            &mut answers,
            strict,
            &mut failures,
        )
        .await?;
        let key = format!("{}.cached_logits", case.name);
        let cached_expected = answers.load_tensor(&key, &Device::Cpu).await?;
        if let Err(error) = compare(&cached, &cached_expected, &key, strict).await {
            failures.push(error.to_string());
        }
        if !strict {
            let labels = case.codes[1..].iter().map(|&code| code as usize).collect::<Vec<_>>();
            if let Err(error) = perplexity(&logits, &expected, &labels, &case.name).await {
                failures.push(error.to_string());
            }
            if let Err(error) = perplexity(&cached, &cached_expected, &labels, &key).await {
                failures.push(error.to_string());
            }
        }
        predictor_outputs.insert(case.name.clone(), logits);
        cached_outputs.insert(case.name.clone(), cached);
    }
    for outputs in [&predictor_outputs, &cached_outputs] {
        ensure!(
            values(&outputs["frame"]).await? == values(&outputs["changed_15"]).await?,
            "last codebook is not an input to its own frame's predictor"
        );
        ensure!(
            values(&outputs["frame"].narrow(0, 0, 1)?).await? == values(&outputs["changed_1"].narrow(0, 0, 1)?).await?,
            "c1 cannot affect its own prediction"
        );
        ensure!(
            values(&outputs["frame"]).await? != values(&outputs["changed_0"]).await?,
            "changed semantic code must affect the resized predictor"
        );
    }
    ensure!(
        model.placement().stats()?.active_leases == 0,
        "generator left an active weight lease"
    );
    ensure!(
        failures.is_empty(),
        "{kind_name} reference failures: {}",
        failures.join("; ")
    );
    Ok(())
}

fn fixture_root() -> Result<PathBuf> {
    Ok(PathBuf::from(std::env::var("CLUMSY_TTS_VOICES_REFERENCE").context(
        "set CLUMSY_TTS_VOICES_REFERENCE to the independently generated fixture root",
    )?))
}

#[clumsy_compute_macros::test]
#[ignore = "requires independent CUDA BF16 Flash VoiceDesign/Base references"]
async fn cpu_voice_design_base_reference_perplexity() -> Result<()> {
    let root = fixture_root()?;
    check(&root.join("voice_design"), ModelKind::VoiceDesign, Device::Cpu, false).await?;
    check(&root.join("base"), ModelKind::Base, Device::Cpu, false).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and independent BF16 Flash VoiceDesign/Base references"]
async fn cuda_voice_design_base_reference_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    let root = fixture_root()?;
    check(&root.join("voice_design"), ModelKind::VoiceDesign, device.clone(), true).await?;
    check(&root.join("base"), ModelKind::Base, device, true).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and independent CUDA BF16 Flash references"]
async fn hip_voice_design_reference_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    let root = fixture_root()?;
    check(&root.join("voice_design"), ModelKind::VoiceDesign, device, true).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and independent CUDA BF16 Flash references"]
async fn hip_base_reference_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    let root = fixture_root()?;
    check(&root.join("base"), ModelKind::Base, device, true).await
}
