//! Teacher-forced perplexity on text-column Parquet; `score --help` describes model and dataset sources.
//! --bf16 evaluates once; a checkpoint or KV selector compares against that baseline.
//! Rows are joined by two newlines, then tokenized once without special tokens.
//! Each Linear selects supported compute from its weights and execution owner.
//! --ragged compares independent windows with the same BF16 weights in packed lanes.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::encoding::QuantizedFormat;
use clumsy_nn::{
    DType,
    Device,
    SourceArchive,
};
use clumsy_transformer::{
    AutoTransformerModel,
    ModelLoadOptions,
    TransformerConfig,
    decoder::{
        DecoderConfig,
        KvFormat,
    },
};
use std::{
    collections::BTreeMap,
    path::Path,
};
#[path = "support/ppl.rs"]
mod ppl;
use clap::{
    Parser,
    Subcommand,
};
use ppl::{
    corpus,
    evaluate_auto as evaluate,
    windows,
};
#[path = "support/ppl_source.rs"]
mod source;

#[derive(Parser)]
#[command(
    about = "Score a checkpoint on Parquet or compare local weights, KV formats and ragged lanes",
    subcommand_negates_reqs = true,
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    /// Local comparison: MODEL_DIR (--bf16|CHECKPOINT|--kv-cache|--turboquant-kv|--ragged) SPLIT.parquet REPORT.json
    /// [TARGETS CONTEXT STRIDE CHUNK [LANES]].
    #[arg(required=true, num_args=1.., trailing_var_arg=true)]
    local_comparison: Vec<String>,
}

#[derive(Subcommand)]
enum Command {
    /// Teacher-forced PPL and, with --reference, full-vocabulary KL(reference || checkpoint).
    Score(source::Args),
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(Command::Score(args)) = cli.command {
        return source::run(args).await;
    }
    let mut args = cli.local_comparison.into_iter();
    let directory=args.next().context("usage: auto_ppl MODEL_DIR (--bf16|QUANTIZED.safetensors|--kv-cache|--turboquant-kv|--ragged) SPLIT.parquet REPORT.json [TARGETS=4096] [CONTEXT=512] [STRIDE=256] [CHUNK=64] [RAGGED_LANES=2]; CLUMSY_KV_CACHE_TYPE selects candidate KV (BF16 by default with a checkpoint); TARGETS=0 scores the whole split")?;
    let checkpoint = args
        .next()
        .context("missing --bf16, native quantized checkpoint or comparison selector")?;
    let dataset = args.next().context("missing Parquet split")?;
    let report = args.next().context("missing report path")?;
    let max_targets = args.next().map(|x| x.parse::<usize>()).transpose()?.unwrap_or(4096);
    let context = args.next().map(|x| x.parse::<usize>()).transpose()?.unwrap_or(512);
    let stride = args.next().map(|x| x.parse::<usize>()).transpose()?.unwrap_or(256);
    let chunk = args.next().map(|x| x.parse::<usize>()).transpose()?.unwrap_or(64);
    let baseline_only = checkpoint == "--bf16";
    let ragged = checkpoint == "--ragged";
    let lanes = if ragged {
        args.next().map(|x| x.parse::<u32>()).transpose()?.unwrap_or(2)
    } else {
        1
    };
    ensure!(
        args.next().is_none() && chunk > 0 && (!ragged || lanes >= 2),
        "unexpected argument, zero chunk size or fewer than two ragged lanes"
    );
    ensure!(!Path::new(&report).exists(), "report already exists: {report}");
    let directory = Path::new(&directory);
    let config = TransformerConfig::from_json(serde_json::from_slice(&std::fs::read(directory.join("config.json"))?)?)?;
    ensure!(context <= config.max_seq_len(), "context exceeds model limit");
    let bos = config.evaluation_bos()?;
    let explicit_kv = !baseline_only && std::env::var_os("CLUMSY_KV_CACHE_TYPE").is_some();
    let kv_format = match checkpoint.as_str() {
        "--turboquant-kv" => Some(KvFormat::TurboQuant { k: 8, v: 8 }),
        "--kv-cache" if explicit_kv => Some(KvFormat::from_env()?),
        "--kv-cache" => Some(config.capabilities().default_kv_format),
        _ => None,
    };
    let kv = kv_format.is_some();
    let candidate_kv = if let Some(format) = kv_format {
        format
    } else if explicit_kv {
        KvFormat::from_env()?
    } else {
        KvFormat::Bf16
    };
    ensure!(
        !ragged || candidate_kv == KvFormat::Bf16,
        "ragged comparison retains BF16 KV"
    );
    let ppl::Corpus {
        rows,
        available,
        tokens,
    } = corpus(directory, &dataset, max_targets)?;
    ensure!(
        tokens.iter().all(|x| (x.get() as usize) < config.vocab_size()),
        "token outside model vocabulary"
    );
    let windows = windows(tokens.len(), context.saturating_sub(usize::from(bos.is_some())), stride)?;
    let device = Device::from_env()?;
    eprintln!(
        "PPL data_ready rows={rows} available_tokens={available} scored_targets={} windows={} device={device:?}",
        tokens.len() - 1,
        windows.len()
    );
    let options = ModelLoadOptions {
        lanes: Some(DecoderConfig {
            lane_count: lanes,
            max_seq_len: u32::try_from(context)?,
            ..Default::default()
        }),
        kv_format: Some(KvFormat::Bf16),
        ..Default::default()
    };
    let mut model = AutoTransformerModel::load_with_options(directory, device.clone(), options.clone()).await?;
    if ragged {
        model = model.without_native_replay();
    }
    let baseline = evaluate(
        &mut model,
        &tokens,
        &windows,
        context,
        chunk,
        "bf16",
        KvFormat::Bf16,
        bos,
        1,
    )
    .await?;
    eprintln!("PPL bf16 complete ppl={:.8}", baseline.ppl);
    if baseline_only {
        let output = serde_json::json!({
            "schema":"clumsy-model-ppl-v1","model_directory":directory,
            "architecture":config.architecture(),"bos_token_id":bos.map(|id|id.get()),
            "timing":"evaluation_only_excludes_model_loading_and_cache_setup",
            "dataset":dataset,"dataset_rows":rows,"available_tokens":available,"full_split":tokens.len()==available,
            "device":format!("{device:?}"),"activation_dtype":"BF16","scoring_dtype":"F64",
            "scoring":"tensor_cross_entropy_unreduced_sum_all","class_axis":-1,
            "row_separator":"\n\n","add_special_tokens":false,"context":context,"stride":stride,"chunk":chunk,
            "token_ids":tokens.iter().map(|x|x.get()).collect::<Vec<_>>(),"windows":windows,"bf16":baseline,
        });
        let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&report)?;
        serde_json::to_writer_pretty(file, &output)?;
        println!(
            "PPL targets={} bf16={:.8} report={report}",
            baseline.targets, baseline.ppl
        );
        return Ok(());
    }
    let mut formats = BTreeMap::new();
    let mut fp8_weights = 0usize;
    let mut model = if ragged {
        model
    } else if kv {
        model.reset_kv_cache(candidate_kv).await?;
        model
    } else {
        drop(model);
        let options = ModelLoadOptions {
            kv_format: Some(candidate_kv),
            ..options
        };
        let source = SourceArchive::open(&checkpoint).await?;
        for info in source.inspect_state()?.state {
            if let Some(format) = info.encoding {
                ensure!(
                    info.dtype == DType::BF16,
                    "encoded weights must retain BF16 execution dtype"
                );
                fp8_weights += usize::from(matches!(
                    format,
                    QuantizedFormat::ScaledF8E4M3FN | QuantizedFormat::ScaledF8E5M2
                ));
                *formats.entry(format.name()).or_insert(0usize) += 1;
            }
        }
        ensure!(!formats.is_empty(), "checkpoint contains no quantized parameters");
        AutoTransformerModel::from_archive(config.clone(), source, device.clone(), options)
            .await?
            .without_native_replay()
    };
    let label = if ragged {
        "ragged".into()
    } else if kv {
        candidate_kv.to_string()
    } else {
        "quantized".into()
    };
    let quantized = evaluate(
        &mut model,
        &tokens,
        &windows,
        context,
        chunk,
        &label,
        candidate_kv,
        bos,
        lanes,
    )
    .await?;
    let delta_nll = quantized.mean_nll - baseline.mean_nll;
    let delta_ppl = quantized.ppl - baseline.ppl;
    let delta_percent = 100. * (quantized.ppl / baseline.ppl - 1.);
    let quality_limit = if ragged {
        Some(0.015)
    } else if config.model_type() == "smollm3" {
        match kv_format {
            Some(KvFormat::Q8_0 | KvFormat::TurboQuant { k: 8, v: 8 }) => Some(0.005),
            _ => None,
        }
    } else {
        None
    };
    let quality_pass = quality_limit.map(|limit| quantized.ppl <= baseline.ppl * (1. + limit));
    let output = serde_json::json!({
        "schema":if ragged {"clumsy-ragged-model-ppl-v1"}else if kv {"clumsy-model-kv-ppl-v1"}else{"clumsy-model-paired-ppl-v1"},"model_directory":directory,
        "architecture":config.architecture(),"bos_token_id":bos.map(|id|id.get()),
        "timing":"evaluation_only_excludes_model_loading_and_cache_setup",
        "quantized_checkpoint":if kv || ragged {None}else{Some(&checkpoint)},
        "comparison":if ragged {"ragged_same_bf16_weights_and_kv"}else if kv {"kv_same_bf16_weights"}else if candidate_kv==KvFormat::Bf16 {"quantized_weights"}else{"quantized_weights_and_kv"},
        "quality_gate":quality_limit.map(|limit|serde_json::json!({"max_relative_ppl_increase":limit,"provisional":!ragged,"pass":quality_pass})),
        "dataset":dataset,"dataset_rows":rows,"available_tokens":available,"full_split":tokens.len()==available,
        "device":format!("{device:?}"),"activation_dtype":"BF16","scoring_dtype":"F64",
        "candidate_activation_arithmetic":if fp8_weights != 0 && device.as_ref().selects_fp8_matmul() {"fp8_absmax_for_scaled_fp8_linear_weights"}else{"bf16"},
        "scoring":"tensor_cross_entropy_unreduced_sum_all","class_axis":-1,
        "row_separator":"\n\n","add_special_tokens":false,"context":context,"stride":stride,"chunk":chunk,
        "token_ids":tokens.iter().map(|x|x.get()).collect::<Vec<_>>(),"windows":windows,"quantized_formats":formats,
        "bf16":baseline,(if ragged {"ragged"}else{"quantized"}):quantized,"delta_mean_nll":delta_nll,"delta_ppl":delta_ppl,"delta_ppl_percent":delta_percent
    });
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&report)?;
    serde_json::to_writer_pretty(file, &output)?;
    println!(
        "PPL_COMPARE targets={} bf16={:.8} candidate={:.8} delta_nll={delta_nll:.8} delta_ppl={delta_ppl:.8} delta_percent={delta_percent:.6} report={report}",
        tokens.len() - 1,
        baseline.ppl,
        quantized.ppl
    );
    ensure!(
        quality_pass != Some(false),
        "{label} exceeds the relative PPL limit {:?}; see {report}",
        quality_limit
    );
    Ok(())
}

#[cfg(test)]
#[path = "../tests/fixtures/mod.rs"]
mod fixtures;

#[cfg(test)]
mod tests {
    use super::ppl::nll;
    use super::*;
    use clumsy_nn::{
        BF16,
        Tensor,
        U24,
    };

    fn reference_nll(logits: &[BF16], targets: &[U24], vocab: usize) -> f64 {
        logits
            .chunks_exact(vocab)
            .zip(targets)
            .map(|(row, target)| {
                let maximum = row.iter().map(|x| x.to_f32() as f64).fold(f64::NEG_INFINITY, f64::max);
                let sum = row.iter().map(|x| (x.to_f32() as f64 - maximum).exp()).sum::<f64>();
                maximum - row[target.get() as usize].to_f32() as f64 + sum.ln()
            })
            .sum()
    }
    #[test]
    fn forward_kl_uses_all_classes_and_is_shift_invariant() -> Result<()> {
        let bf = |s: &[f32]| s.iter().copied().map(BF16::from_f32).collect::<Vec<_>>();
        let p = bf(&[1000., 1000., 0., 0.]);
        let q = bf(&[0., 0., 0., 2.]);
        let expected = ((1. + 2f64.exp()) / 2.).ln() - 1.;
        assert!((ppl::kl_sum(&p, &q, 2)? - expected).abs() < 1e-12);
        assert_eq!(ppl::kl_sum(&p, &p, 2)?, 0.);
        assert!(ppl::kl_sum(&p, &bf(&[0., 0., f32::NAN, 0.]), 2).is_err());
        Ok(())
    }
    #[test]
    fn shifted_targets_cover_overlap_and_tail_once() -> Result<()> {
        for (length, context, stride) in [(2, 8, 4), (9, 4, 2), (10, 4, 3), (10, 4, 1), (8, 8, 4)] {
            let plan = windows(length, context, stride)?;
            let mut scored = Vec::new();
            for window in plan {
                assert!(window.score_start > window.start && window.end - window.start <= context);
                for input in window.score_start - 1..window.end - 1 {
                    scored.push(input + 1);
                }
            }
            assert_eq!(scored, (1..length).collect::<Vec<_>>());
        }
        assert!(windows(9, 4, 4).is_err());
        Ok(())
    }
    #[clumsy_tensor::test]
    async fn tensor_nll_matches_reference() -> Result<()> {
        let device = Device::from_env()?;
        for vocab in [3, 128256] {
            let values = (0..2 * vocab)
                .map(|i| BF16::from_f32((i % 127) as f32 / 16. - 4. + 64. * (i / vocab) as f32))
                .collect::<Vec<_>>();
            let targets = [U24::new(vocab as u32 - 1), U24::new(0)];
            let logits = Tensor::from_slice_on(&values, &[2, vocab], &device).await?;
            let expected = reference_nll(&values, &targets, vocab);
            let actual = nll(&logits, &targets).await?;
            assert!(
                (actual - expected).abs() <= 2e-11 + 1e-12 * expected.abs(),
                "{device:?} {vocab}: {actual} != {expected}"
            );
        }
        let logits = Tensor::from_slice_on(&[BF16::from_f32(f32::NAN); 3], &[1, 3], &device).await?;
        assert!(nll(&logits, &[U24::new(0)]).await.is_err());
        Ok(())
    }
    #[clumsy_tensor::test]
    #[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
    async fn bos_is_unscored_and_reapplied_after_each_window_reset() -> Result<()> {
        let path = fixtures::fixture("smollm3");
        let model = clumsy_transformer::smollm::smollm3::Model::load(&path, Device::from_env()?)
            .await?
            .with_kv_format(KvFormat::Bf16);
        let mut auto = AutoTransformerModel::load_with_options(
            &path,
            Device::from_env()?,
            ModelLoadOptions {
                lanes: Some(DecoderConfig {
                    lane_count: 2,
                    max_seq_len: 5,
                    ..Default::default()
                }),
                kv_format: Some(KvFormat::Bf16),
                ..Default::default()
            },
        )
        .await?;
        let tokens = [1, 3, 4, 5, 6, 7, 8].map(U24::new);
        let bos = U24::new(2);
        let plan = windows(tokens.len(), 4, 2)?;
        let actual = evaluate(&mut auto, &tokens, &plan, 5, 1, "bos", KvFormat::Bf16, Some(bos), 1).await?;
        assert_eq!(actual.targets, tokens.len() - 1);
        let repeated = evaluate(
            &mut auto,
            &tokens,
            &plan,
            5,
            1,
            "bos-repeat",
            KvFormat::Bf16,
            Some(bos),
            1,
        )
        .await?;
        assert_eq!(actual.window_nll, repeated.window_nll);
        assert_eq!(actual.graph_captures, repeated.graph_captures);
        assert_eq!(actual.graph_replays, repeated.graph_replays);
        let ragged = evaluate(
            &mut auto,
            &tokens,
            &plan,
            5,
            1,
            "bos-ragged",
            KvFormat::Bf16,
            Some(bos),
            2,
        )
        .await?;
        assert_eq!(ragged.targets, actual.targets);
        assert_eq!(ragged.lanes, 2);
        assert_eq!(ragged.window_nll.len(), plan.len());
        for (&packed, &single) in ragged.window_nll.iter().zip(&actual.window_nll) {
            assert!(
                (packed - single).abs() <= 3e-5 + 3e-5 * single.abs(),
                "{packed} != {single}"
            );
        }
        for (window, &actual) in plan.iter().zip(&actual.window_nll) {
            let mut session = model.session(5)?;
            let mut expected = 0.;
            let inputs = std::iter::once(bos).chain(tokens[window.start..window.end - 1].iter().copied());
            for (position, token) in inputs.enumerate() {
                let logits = session.forward(&[token]).await?;
                let target = window.start + position;
                if position > 0 && target >= window.score_start {
                    expected += nll(&logits, &tokens[target..target + 1]).await?;
                }
            }
            assert!(
                (actual - expected).abs() <= 2e-11 + 1e-12 * expected.abs(),
                "{actual} != {expected}"
            );
        }
        Ok(())
    }
}
