#[cfg(feature = "ggml")]
#[path = "../examples/support/fixture_gguf.rs"]
mod fixture_gguf;
mod fixtures;
#[path = "support/peft.rs"]
mod peft;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Rng,
    SourceArchive,
    U24,
    VarBuilder,
    VarStore,
};
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::{
    AutoTransformerModel,
    DraftOptions,
    Drafter,
    ModelLoadOptions,
    TransformerConfig,
    decoder::{
        DecoderConfig,
        FinishReason,
        KvFormat,
    },
    smollm::smollm3,
};
use std::num::NonZeroUsize;
use std::path::{
    Path,
    PathBuf,
};

type Stream = Vec<(u32, Option<FinishReason>)>;

/// Compare the public generator, not just logits from the head. A nonterminal
/// round which evaluates more rows than it emits rejected a proposal; the next
/// emitted token tests that the rejected rows didn't become context.
async fn check(
    target: &Path,
    [mtp, dspark]: [PathBuf; 2],
    prompts: &[Vec<u32>],
    limit: u32,
    device: Device,
    placement: &str,
    format: KvFormat,
) -> Result<()> {
    let mut baseline = Vec::<Stream>::new();
    let mut differences = Vec::new();
    let check_partial = matches!(format, KvFormat::Q8_0 | KvFormat::TurboQuant { .. });
    let max_seq_len = prompts.iter().map(Vec::len).max().context("no prompts")? as u32 + limit + 2;
    for (kind, checkpoint) in [
        (Drafter::None, None),
        (Drafter::Mtp, Some(mtp)),
        (Drafter::Dspark, Some(dspark)),
    ] {
        let model = AutoTransformerModel::load_with_options(
            target,
            device.clone(),
            ModelLoadOptions {
                placement: placement.to_owned(),
                lanes: Some(DecoderConfig {
                    max_seq_len,
                    block_size: 8,
                    ..Default::default()
                }),
                kv_format: Some(format),
                drafting: DraftOptions {
                    drafter: kind,
                    max_tokens: check_partial.then_some(2),
                },
                draft_model: checkpoint,
                ..Default::default()
            },
        )
        .await?;
        let mut generator = model
            .without_eos_stops()
            .into_generator((max_seq_len as usize).try_into()?)?;
        let (mut proposed, mut accepted, mut rejected_rounds, mut partial) = (0, 0, 0, 0);
        for (i, prompt) in prompts.iter().enumerate() {
            generator.submit(Submission::new(prompt.iter().copied().map(U24::new).collect(), limit))?;
            let mut stream = Vec::new();
            while !generator.is_idle() {
                let step = generator.step().await?;
                ensure!(step.failed.is_empty(), "{kind:?}: {:?}", step.failed);
                if !stream.is_empty() && step.tokens.last().is_some_and(|t| t.finish.is_none()) {
                    let kept = step.tokens.len() - 1;
                    let attempts = step.processed_tokens - 1;
                    proposed += attempts;
                    accepted += kept;
                    rejected_rounds += usize::from(kept < attempts);
                    partial += usize::from(kept > 0 && kept < attempts);
                }
                stream.extend(step.tokens.iter().map(|t| (t.token.get(), t.finish)));
            }
            ensure!(stream.len() == limit as usize, "unexpected stream length");
            if kind == Drafter::None {
                baseline.push(stream);
            } else if let Some(j) = stream.iter().zip(&baseline[i]).position(|(x, y)| x != y) {
                differences.push(format!(
                    "{kind:?} prompt {i} token {j}: greedy {:?}, drafted {:?}",
                    baseline[i][j], stream[j]
                ));
            }
        }
        eprintln!(
            "{kind:?} {format}: {} streams x {limit} tokens; nonterminal proposed={proposed} accepted={accepted} rejected_rounds={rejected_rounds} partially_accepted={partial}",
            prompts.len()
        );
        ensure!(
            kind == Drafter::None || rejected_rounds > 0,
            "{kind:?}: no rejection followed by another step"
        );
        if check_partial && kind == Drafter::Dspark {
            ensure!(
                partial > 0,
                "no partially accepted {format} round followed by another token"
            );
        }
    }
    ensure!(differences.is_empty(), "{}", differences.join("; "));
    Ok(())
}

async fn check_archived(placement: &str, texts: &[&str], limit: u32, device: Device, format: KvFormat) -> Result<()> {
    let target = std::env::var("CLUMSY_SMOLLM3_MODEL").context("missing target path")?;
    let heads = std::path::PathBuf::from(std::env::var_os("CLUMSY_SMOLLM3_DRAFTERS").context("missing heads")?);
    let tokenizer = clumsy_transformer::PretrainedSource::resolve(
        &target,
        clumsy_transformer::PretrainedOptions {
            local_files_only: true,
            ..Default::default()
        },
    )
    .await?
    .load_text_tokenizer()
    .await?;
    let prompts = texts
        .iter()
        .map(|&text| {
            Ok(tokenizer
                .encode(text, false)
                .map_err(anyhow::Error::msg)?
                .get_ids()
                .to_vec())
        })
        .collect::<Result<Vec<_>>>()?;
    check(
        Path::new(&target),
        [heads.join("mtp/mtp.safetensors"), heads.join("dspark")],
        &prompts,
        limit,
        device,
        placement,
        format,
    )
    .await
}

/// Strict diagnostic: a block can flip a BF16 tie relative to a single row.
/// Report the first difference per stream, even when it is a known tie-break.
#[clumsy_tensor::test]
#[ignore = "set CLUMSY_SMOLLM3_MODEL and CLUMSY_SMOLLM3_DRAFTERS to the local model and archived head bundle"]
async fn archived_heads_match_ordinary_greedy_decoding() -> Result<()> {
    check_archived(
        "",
        &[
            "The city is located on the banks of the river",
            "During the Second World War, the ship was",
        ],
        24,
        Device::from_env()?,
        KvFormat::Bf16,
    )
    .await
}

#[clumsy_tensor::test]
#[ignore = "requires a native CLUMSY_DEVICE, CLUMSY_SMOLLM3_MODEL and CLUMSY_SMOLLM3_DRAFTERS"]
async fn archived_heads_with_cpu_embeddings() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(!matches!(device, Device::Cpu), "choose a native drafter device");
    check_archived(
        "model.embed_tokens=cpu",
        &["During the Second World War, the ship was"],
        8,
        device,
        KvFormat::Bf16,
    )
    .await
}

#[cfg(feature = "ggml")]
#[clumsy_tensor::test]
#[ignore = "set CLUMSY_SMOLLM3_MODEL and CLUMSY_SMOLLM3_DRAFTERS to the local target and head bundle"]
async fn q8_heads_match_ordinary_greedy_after_rejection() -> Result<()> {
    check_archived(
        "",
        &["During the Second World War, the ship was"],
        24,
        Device::from_env()?,
        KvFormat::Q8_0,
    )
    .await
}

#[clumsy_tensor::test]
#[ignore = "set CLUMSY_SMOLLM3_MODEL and CLUMSY_SMOLLM3_DRAFTERS to the local target and both heads"]
async fn turboquant_heads_match_ordinary_greedy_after_rejection() -> Result<()> {
    check_archived(
        "",
        &["During the Second World War, the ship was"],
        24,
        Device::from_env()?,
        KvFormat::TurboQuant { k: 6, v: 4 },
    )
    .await
}

#[clumsy_tensor::test]
async fn only_dspark_requires_valid_dspark_metadata() -> Result<()> {
    let (config, target) = tiny_target().await?;
    for drafter in [Drafter::None, Drafter::Auto, Drafter::Dspark] {
        let mut source = SourceArchive::from_bytes(&target)?;
        source.attach_metadata("clumsy.dspark.config", serde_json::Value::Null)?;
        let result = AutoTransformerModel::from_archive(
            config.clone(),
            source,
            Device::Cpu,
            ModelLoadOptions {
                lanes: Some(DecoderConfig {
                    max_seq_len: 16,
                    ..Default::default()
                }),
                kv_format: Some(KvFormat::Bf16),
                drafting: DraftOptions {
                    drafter,
                    max_tokens: None,
                },
                ..Default::default()
            },
        )
        .await;
        if drafter != Drafter::Dspark {
            result?;
        } else {
            let error = result.err().context("DSpark accepted invalid metadata")?;
            ensure!(
                error.to_string().contains("parse SmolLM3 DSpark configuration"),
                "{error:#}"
            );
        }
    }
    Ok(())
}

/// Load options for the lone short greedy stream that `drafts` runs.
fn stream_options(drafter: Drafter, draft_model: Option<PathBuf>) -> ModelLoadOptions {
    ModelLoadOptions {
        lanes: Some(DecoderConfig {
            max_seq_len: 16,
            block_size: 8,
            ..Default::default()
        }),
        kv_format: Some(KvFormat::Bf16),
        drafting: DraftOptions {
            drafter,
            max_tokens: None,
        },
        draft_model,
        ..Default::default()
    }
}

/// Whether a lone greedy stream advanced by a drafted round: a step after the
/// first emitted token that evaluates more rows than the one it continues.
async fn drafts(model: AutoTransformerModel) -> Result<bool> {
    let mut generator = model
        .without_eos_stops()
        .into_generator(NonZeroUsize::new(16).unwrap())?;
    generator.submit(Submission::new([1, 7, 13, 4, 9].map(U24::new).to_vec(), 6))?;
    let (mut emitted, mut drafted) = (false, false);
    while !generator.is_idle() {
        let step = generator.step().await?;
        ensure!(step.failed.is_empty(), "{:?}", step.failed);
        drafted |= emitted && step.processed_tokens > 1;
        emitted |= !step.tokens.is_empty();
    }
    Ok(drafted)
}

/// A one-step MTP head file for a target `width` wide, in the form `draft_model`
/// takes, with a `width`-long BF16 tensor added under each name in `extra`.
fn one_step_head(width: usize, extra: &[&str]) -> Result<Vec<u8>> {
    let bf16 = |values: Vec<f32>| -> Vec<u8> {
        values
            .into_iter()
            .flat_map(|v| clumsy_nn::BF16::from_f32(v).to_bits().to_le_bytes())
            .collect()
    };
    let fc = bf16((0..2 * width * width).map(|i| (i % 17) as f32 / 64. - 0.125).collect());
    let norm = bf16(vec![1.; width]);
    let mut tensors = vec![
        (
            "fc.weight",
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![width, 2 * width], &fc)?,
        ),
        (
            "norm.weight",
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![width], &norm)?,
        ),
    ];
    for &name in extra {
        tensors.push((
            name,
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![width], &norm)?,
        ));
    }
    Ok(safetensors::serialize(tensors, None)?)
}

/// A native export of a load with an attached one-step MTP head keeps the head
/// under `mtp.`. The default drafter drafts with it, as `Drafter::Mtp` does,
/// without a draft model, and `Drafter::None` leaves it out.
#[clumsy_tensor::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn an_exported_mtp_head_drafts_by_default() -> Result<()> {
    let scratch = peft::Directory(
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("smollm3-exported-mtp-{}", std::process::id())),
    );
    std::fs::create_dir_all(&scratch.0)?;
    let width = fixtures::json::<serde_json::Value>("smollm3/config.json")?["hidden_size"]
        .as_u64()
        .context("fixture hidden_size")? as usize;
    let head = scratch.0.join("mtp.safetensors");
    std::fs::write(&head, one_step_head(width, &[])?)?;
    let (target, exported) = (fixtures::fixture("smollm3"), scratch.0.join("exported"));
    for (source, drafter, draft_model, expected) in [
        (&target, Drafter::Auto, None, false),
        (&target, Drafter::Auto, Some(head), true),
        (&exported, Drafter::Auto, None, true),
        (&exported, Drafter::None, None, false),
        (&exported, Drafter::Mtp, None, true),
    ] {
        let export = draft_model.is_some();
        let model =
            AutoTransformerModel::load_with_options(source, Device::Cpu, stream_options(drafter, draft_model)).await?;
        if export {
            model
                .export(
                    &exported,
                    clumsy_transformer::TransformerExport::Shards(Default::default()),
                )
                .await?;
        }
        ensure!(
            drafts(model).await? == expected,
            "{} with {drafter:?}: drafting should be {expected}",
            source.display()
        );
    }
    Ok(())
}

/// Hidden width of `tiny_target`.
const TINY_WIDTH: usize = 32;

/// Matches the two taps, vocabulary and width of the generated DSpark fixture.
fn tiny_config() -> serde_json::Value {
    serde_json::json!({
        "model_type": "smollm3", "hidden_size": TINY_WIDTH, "intermediate_size": 32,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "vocab_size": 32, "max_position_embeddings": 32, "rms_norm_eps": 1e-6,
        "rope_theta": 10000., "hidden_act": "silu", "tie_word_embeddings": true, "eos_token_id": 31,
        "layer_types": ["full_attention", "full_attention"], "no_rope_layers": [1, 1]
    })
}

async fn tiny_target() -> Result<(TransformerConfig, Vec<u8>)> {
    let value = tiny_config();
    let store = VarStore::new();
    let _target = smollm3::Model::from_variables(
        smollm3::Config::from_json(value.clone())?,
        VarBuilder::from_store(store.clone(), DType::BF16, Device::Cpu).with_rng(Rng::new(42)),
    )
    .await?;
    Ok((TransformerConfig::from_json(value)?, store.to_safetensors().await?))
}

#[clumsy_tensor::test]
#[ignore = "generated qwen3_5_dspark fixture; select CPU or native with CLUMSY_DEVICE"]
async fn tiny_heads_keep_only_accepted_rows() -> Result<()> {
    let scratch = peft::Directory(
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("smollm3-drafts-{}", std::process::id())),
    );
    let target = scratch.0.join("target");
    std::fs::create_dir_all(&target)?;
    std::fs::write(target.join("config.json"), serde_json::to_vec(&tiny_config())?)?;
    std::fs::write(target.join("model.safetensors"), tiny_target().await?.1)?;
    let mtp = scratch.0.join("mtp.safetensors");
    std::fs::write(&mtp, one_step_head(TINY_WIDTH, &[])?)?;
    check(
        &target,
        [mtp, fixtures::fixture("qwen3_5_dspark")],
        &[vec![1, 7, 13, 4, 9], vec![8, 5]],
        10,
        Device::from_env()?,
        "",
        KvFormat::Bf16,
    )
    .await
}

#[cfg(feature = "ggml")]
#[clumsy_tensor::test]
async fn packed_tied_table_serves_input_logits_and_draft_verification() -> Result<()> {
    let (config, target) = tiny_target().await?;
    // A Q8_0 identity table and zero residual branches leave exactly one positive
    // logit per position, at the input token. Each row is one unit-scale block.
    let mut entries = Vec::new();
    for (name, tensor) in safetensors::SafeTensors::deserialize(&target)?.tensors() {
        let (kind, bytes) = if name == "model.embed_tokens.weight" {
            let mut table = Vec::new();
            for row in 0..TINY_WIDTH {
                table.extend(clumsy_compute::F16::from_f32(1.).to_bits().to_le_bytes());
                table.extend((0..TINY_WIDTH).map(|column| u8::from(row == column)));
            }
            (8, table)
        } else if tensor.shape().len() == 1 {
            (30, tensor.data().to_vec())
        } else {
            (30, vec![0; tensor.data().len()])
        };
        entries.push((name, tensor.shape().to_vec(), kind, bytes));
    }
    let bytes = fixture_gguf::gguf(None, &entries);
    let source = clumsy_nn::GgufArchive::from_bytes(&bytes)?.into_inference_weight_source()?;
    let model = with_stored_head(&config, source, &[], Drafter::Mtp).await?;
    let tokens = [29, 0, 7, 29].map(U24::new);
    let logits = model.forward(&tokens, clumsy_transformer::Logits::All).await?;
    let values = logits.to_dtype(DType::F32).await?;
    let values = values.as_slice::<f32>()?;
    let (rows, tail) = values.as_chunks::<TINY_WIDTH>();
    assert!(tail.is_empty());
    assert_eq!(rows.len(), tokens.len());
    for (row, token) in rows.iter().zip(tokens) {
        for (column, &value) in row.iter().enumerate() {
            if column == token.get() as usize {
                assert!(value > 0.);
            } else {
                assert_eq!(value, 0.);
            }
        }
    }
    assert!(drafts(model).await?);
    Ok(())
}

/// Load `tiny_target` with `drafter`, its weights holding `one_step_head` with
/// `extra` under `mtp.`, as a checkpoint with a head of its own does.
async fn with_stored_head(
    config: &TransformerConfig,
    mut source: SourceArchive<'_>,
    extra: &[&str],
    drafter: Drafter,
) -> Result<AutoTransformerModel> {
    source.adopt(
        SourceArchive::from_bytes(&one_step_head(TINY_WIDTH, extra)?)?.into_owned(),
        |name| Some(format!("mtp.{name}").into()),
    )?;
    AutoTransformerModel::from_archive(config.clone(), source, Device::Cpu, stream_options(drafter, None)).await
}

/// A tensor under `mtp.` beside the one-step head's `fc.weight` and
/// `norm.weight` describes a head SmolLM3 does not draft with, such as a
/// biased projection or a Qwen3.5-style decoder layer. The default drafter
/// then loads no head, and an explicit MTP request fails naming the tensor.
#[clumsy_tensor::test]
async fn foreign_mtp_tensors_leave_the_head_out() -> Result<()> {
    let (config, target) = tiny_target().await?;
    let source = || SourceArchive::from_bytes(&target);
    for drafter in [Drafter::Auto, Drafter::Mtp] {
        ensure!(
            drafts(with_stored_head(&config, source()?, &[], drafter).await?).await?,
            "a stored one-step head should draft with {drafter:?}"
        );
    }
    ensure!(
        !drafts(with_stored_head(&config, source()?, &["fc.bias"], Drafter::None).await?).await?,
        "Drafter::None loaded the head"
    );
    for extra in [
        "fc.bias",
        "layers.0.input_layernorm.weight",
        "pre_fc_norm_hidden.weight",
    ] {
        let name = format!("mtp.{extra}");
        ensure!(
            !drafts(with_stored_head(&config, source()?, &[extra], Drafter::Auto).await?).await?,
            "{name}: the default drafter loaded the head"
        );
        let error = with_stored_head(&config, source()?, &[extra], Drafter::Mtp)
            .await
            .err()
            .with_context(|| format!("{name}: an explicit MTP request loaded the head"))?;
        ensure!(format!("{error:#}").contains(&name), "{error:#}");
    }
    Ok(())
}
