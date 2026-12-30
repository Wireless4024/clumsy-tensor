//! Paired Qwen3.5/Gemma4 text perplexity with fully resident encoded candidate weights.
//! Usage: quantized_models_ppl MODEL_DIR QUANTIZED.safetensors SPLIT.parquet REPORT.json [TARGETS=4096] [CONTEXT=512]
//! [STRIDE=256] [CHUNK=64] CLUMSY_PPL_BASELINE_WEIGHT_BUDGET selects a streamed BF16 control (bytes).
//! CLUMSY_PPL_WEIGHT_BUDGET caps resident candidate weights; activations are extra.
//! Gemma contexts include one unscored BOS token within CONTEXT.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    Device,
    Placement,
    PlacementProfile,
    PlacementStats,
    Residency,
    ResolvedPlacement,
    SourceArchive,
    U24,
};
use clumsy_transformer::{
    decoder::{
        KvFormat,
        TokenModel,
    },
    gemma::gemma4,
    qwen::qwen3_5,
};
use serde::Serialize;
use std::path::Path;
#[path = "support/ppl.rs"]
mod ppl;
use ppl::{
    Evaluation,
    Window,
};

#[derive(Serialize)]
struct Arm {
    load_seconds: f64,
    evaluation: Evaluation,
    placement: ResolvedPlacement,
    before: PlacementStats,
    after: PlacementStats,
}
async fn evaluate<M: TokenModel>(
    model: &M,
    placement: &Placement,
    tokens: &[U24],
    windows: &[Window],
    context: usize,
    chunk: usize,
    label: &str,
    resident: bool,
    load_seconds: f64,
    bos: Option<U24>,
) -> Result<Arm> {
    ensure!(
        tokens.iter().all(|id| (id.get() as usize) < model.vocab_size()),
        "token outside model vocabulary"
    );
    let report = placement.report()?;
    let before = placement.stats()?;
    let mut allocations = std::collections::BTreeMap::<Box<str>, u64>::new();
    for block in &report.blocks {
        *allocations.entry(block.compute.as_ref().into()).or_default() += block.bytes;
    }
    if resident {
        ensure!(
            report.groups.iter().all(|group| group.residency == Residency::Resident),
            "candidate contains nonresident weight groups"
        );
        ensure!(
            before.resident_weight_bytes == allocations,
            "resident weight allocation does not match the resolved footprint"
        );
    }
    eprintln!(
        "PPL {label} loaded seconds={load_seconds:.3} weights={:?} resident={:?}",
        report.weight_bytes, before.resident_weight_bytes
    );
    let evaluation = ppl::evaluate(model, tokens, windows, context, chunk, label, KvFormat::Bf16, bos).await?;
    ensure!(
        evaluation.graph_captures == 0 && evaluation.graph_replays == 0,
        "this weight comparison requires eager execution"
    );
    let after = placement.stats()?;
    ensure!(
        after.failure.is_none() && after.active_leases == 0,
        "weight placement failed or retained an active lease"
    );
    if resident {
        ensure!(
            after.resident_weight_bytes == allocations,
            "weights did not remain resident"
        );
        ensure!(
            after.source.requested_bytes == before.source.requested_bytes
                && after.source.payload_bytes == before.source.payload_bytes
                && after.loaded_groups == before.loaded_groups
                && after.cache.miss_bytes == before.cache.miss_bytes,
            "weights were read or uploaded during resident inference"
        );
        ensure!(
            after.cache.evictions == 0 && after.cache.reloads == 0,
            "resident inference evicted or reloaded weights"
        );
    }
    Ok(Arm {
        load_seconds,
        evaluation,
        placement: report,
        before,
        after,
    })
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let directory=args.next().context("usage: quantized_models_ppl MODEL_DIR QUANTIZED.safetensors SPLIT.parquet REPORT.json [TARGETS=4096] [CONTEXT=512] [STRIDE=256] [CHUNK=64]")?;
    let checkpoint = args.next().context("missing native quantized checkpoint")?;
    let dataset = args.next().context("missing Parquet split")?;
    let report = args.next().context("missing report path")?;
    let targets = args.next().map(|x| x.parse::<usize>()).transpose()?.unwrap_or(4096);
    let context = args.next().map(|x| x.parse::<usize>()).transpose()?.unwrap_or(512);
    let stride = args.next().map(|x| x.parse::<usize>()).transpose()?.unwrap_or(256);
    let chunk = args.next().map(|x| x.parse::<usize>()).transpose()?.unwrap_or(64);
    ensure!(
        args.next().is_none() && chunk > 0,
        "unexpected argument or zero chunk size"
    );
    ensure!(!Path::new(&report).exists(), "report already exists: {report}");
    if let Ok(format) = std::env::var("CLUMSY_KV_CACHE_TYPE") {
        ensure!(format == "bf16", "this weight-only probe retains BF16 KV");
    }
    let directory = Path::new(&directory);
    let config: serde_json::Value = clumsy_nn::Sidecar::Config.json(directory.join("config.json"))?;
    let text_config = config.get("text_config").unwrap_or(&config);
    let kind = text_config["model_type"].as_str().context("missing model_type")?;
    ensure!(
        matches!(kind, "qwen3_5_text" | "gemma4_text"),
        "unsupported text model {kind}"
    );
    let bos = if kind == "gemma4_text" {
        Some(
            U24::checked(u32::try_from(
                text_config["bos_token_id"]
                    .as_u64()
                    .context("missing Gemma bos_token_id")?,
            )?)
            .context("BOS exceeds U24 capacity")?,
        )
    } else {
        None
    };
    let ppl::Corpus {
        rows,
        available,
        tokens,
    } = ppl::corpus(directory, &dataset, targets)?;
    let windows = ppl::windows(tokens.len(), context.saturating_sub(usize::from(bos.is_some())), stride)?;
    let device = Device::from_env()?;
    ensure!(
        !matches!(device, Device::Cpu),
        "resident model qualification requires a native device"
    );
    let baseline_budget = std::env::var("CLUMSY_PPL_BASELINE_WEIGHT_BUDGET")
        .ok()
        .map(|x| x.parse::<u64>())
        .transpose()?;
    let candidate_budget = std::env::var("CLUMSY_PPL_WEIGHT_BUDGET")
        .ok()
        .map(|x| x.parse::<u64>())
        .transpose()?
        .unwrap_or(u64::MAX);
    let streamed = PlacementProfile {
        default_residency: Residency::Streamed,
        host_cache_bytes: 32 << 30,
        pin_host_cache: true,
        ..Default::default()
    };
    let mut arms = Vec::new();
    for candidate in [false, true] {
        let started = std::time::Instant::now();
        let source = SourceArchive::open(if candidate { Path::new(&checkpoint) } else { directory }).await?;
        let profile = if !candidate && baseline_budget.is_some() {
            Some(&streamed)
        } else {
            None
        };
        let budget = if candidate {
            candidate_budget
        } else {
            baseline_budget.unwrap_or(u64::MAX)
        };
        let label = if candidate { "quantized" } else { "bf16" };
        let arm = match kind {
            "qwen3_5_text" => {
                let model = if profile.is_some() {
                    qwen3_5::Model::from_archive_rolling(
                        qwen3_5::Config::from_json(config.clone())?,
                        source,
                        device.clone(),
                        budget,
                        qwen3_5::RollingOptions {
                            slots: 2,
                            kv_format: Some(KvFormat::Bf16),
                            source: qwen3_5::WeightSource::Pinned { budget: 32 << 30 },
                            loading: clumsy_nn::LoadOptions {
                                slot_bytes: 16 << 20,
                                slots_per_owner: 2,
                            },
                        },
                    )
                    .await?
                } else {
                    qwen3_5::Model::from_archive(
                        qwen3_5::Config::from_json(config.clone())?,
                        source,
                        device.clone(),
                        budget,
                        profile,
                    )
                    .await?
                    .with_kv_format(KvFormat::Bf16)?
                };
                evaluate(
                    &model,
                    model.placement(),
                    &tokens,
                    &windows,
                    context,
                    chunk,
                    label,
                    profile.is_none(),
                    started.elapsed().as_secs_f64(),
                    bos,
                )
                .await?
            }
            "gemma4_text" => {
                let model = gemma4::Model::from_archive(
                    gemma4::Config::from_json(config.clone())?,
                    source,
                    device.clone(),
                    budget,
                    profile,
                )
                .await?;
                evaluate(
                    &model,
                    model.placement(),
                    &tokens,
                    &windows,
                    context,
                    chunk,
                    label,
                    profile.is_none(),
                    started.elapsed().as_secs_f64(),
                    bos,
                )
                .await?
            }
            _ => unreachable!(),
        };
        arms.push(arm);
    }
    let bf16 = &arms[0];
    let quantized = &arms[1];
    let delta_nll = quantized.evaluation.mean_nll - bf16.evaluation.mean_nll;
    let delta_percent = 100. * (quantized.evaluation.ppl / bf16.evaluation.ppl - 1.);
    let output = serde_json::json!({
        "schema":"clumsy-resident-quantized-model-ppl-v1","model_type":kind,"model_directory":directory,"quantized_checkpoint":checkpoint,
        "comparison":"quantized_weights","device":format!("{device:?}"),"activation_dtype":"BF16","scoring_dtype":"F64",
        "scoring":"tensor_cross_entropy_unreduced_sum_all","dataset":dataset,"dataset_rows":rows,"available_tokens":available,"full_split":tokens.len()==available,
        "row_separator":"\n\n","add_special_tokens":false,"context":context,"stride":stride,"chunk":chunk,
        "bos_token_id":bos.map(|token|token.get()),
        "token_ids":tokens.iter().map(|id|id.get()).collect::<Vec<_>>(),"windows":windows,"bf16":bf16,"quantized":quantized,
        "delta_mean_nll":delta_nll,"delta_ppl_percent":delta_percent
    });
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&report)?;
    serde_json::to_writer_pretty(file, &output)?;
    println!(
        "RESIDENT_PPL_COMPARE model={kind} targets={} bf16={:.8} quantized={:.8} delta_nll={delta_nll:.8} delta_percent={delta_percent:.6} resident_bytes={} report={report}",
        tokens.len() - 1,
        bf16.evaluation.ppl,
        quantized.evaluation.ppl,
        quantized.after.resident_weight_bytes.values().sum::<u64>()
    );
    Ok(())
}
