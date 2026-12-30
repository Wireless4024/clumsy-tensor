//! Ordinary block-FP8 Qwen3.5-2B loading, cached decode and immutable HF export.
//! Usage: fp8_qwen35_smoke CHECKPOINT OUTPUT_DIRECTORY [--export]
//! CLUMSY_DEVICE and CLUMSY_KERNEL_IMAGES select the execution owner and images.
use anyhow::{
    Result,
    ensure,
};
use clumsy_compute::encoding::{
    Fp8BlockLayout,
    Fp8Grid,
};
use clumsy_nn::{
    DType,
    Device,
    ExportOptions,
    SourceArchive,
    Tensor,
    U24,
};
use clumsy_transformer::{
    AutoTransformerModel,
    Logits,
    decoder::{
        DecoderConfig,
        KvFormat,
        LaneInput,
    },
};
use serde_json::{
    Value,
    json,
};
use std::{
    collections::BTreeMap,
    path::Path,
};

async fn host(value: &Tensor) -> Result<Vec<f32>> {
    ensure!(value.dtype() == DType::BF16, "expected BF16 model logits");
    let value = value
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?;
    let values = value.as_slice::<f32>()?.to_vec();
    ensure!(values.iter().all(|x| x.is_finite()), "nonfinite logits");
    Ok(values)
}
fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().map(|x| x.to_bits()).eq(b.iter().map(|x| x.to_bits()))
}
fn comparison(actual: &[f32], expected: &[f32]) -> Result<Value> {
    ensure!(actual.len() == expected.len(), "comparison extent mismatch");
    let mut outside = 0usize;
    let mut maximum_absolute = 0f32;
    let mut maximum_over_budget = 0f32;
    let mut worst = None;
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        ensure!(got.is_finite() && want.is_finite(), "nonfinite comparison");
        let error = (got - want).abs();
        let budget = 3e-5 + 3e-5 * want.abs();
        outside += usize::from(error > budget);
        if error > maximum_absolute {
            maximum_absolute = error;
            worst = Some((index, got, want));
        }
        maximum_over_budget = maximum_over_budget.max(error / budget);
    }
    Ok(json!({"elements": actual.len(), "atol": 3e-5, "rtol": 3e-5,
        "outside_existing_budget": outside, "within_existing_budget": outside == 0,
        "maximum_absolute_error": maximum_absolute, "maximum_error_over_budget": maximum_over_budget,
        "worst_element": worst}))
}
async fn sample(stage: &str, device: &Device, model: Option<&AutoTransformerModel>) -> Result<Value> {
    device.synchronize().await?;
    let memory = device.memory_info()?.map(|m| {
        json!({"free_bytes": m.free_bytes,
        "total_bytes": m.total_bytes, "global_used_bytes": m.total_bytes.saturating_sub(m.free_bytes)})
    });
    let placement = model.map(|m| m.placement().stats()).transpose()?;
    let cache = model.map(|m| m.cache_usage()).transpose()?.map(|u| {
        json!({
        "allocated_bytes": u.allocated_bytes, "host_bytes": u.host_bytes,
        "capacity_blocks": u.capacity_blocks, "live_blocks": u.live_blocks,
        "cached_blocks": u.cached_blocks, "reused_tokens": u.reused_tokens})
    });
    let value = json!({"stage": stage, "device_snapshot": memory, "placement": placement, "cache": cache});
    eprintln!("FP8_QWEN35_SAMPLE {value}");
    Ok(value)
}
async fn cached_schedule(model: &mut AutoTransformerModel, tokens: &[U24]) -> Result<Vec<f32>> {
    ensure!(tokens.len() == 4, "fixture expects four tokens");
    let mut values = Vec::new();
    let mut offset = 0;
    for count in [2usize, 1, 1] {
        let output = model
            .append(
                &[LaneInput {
                    lane: 0,
                    tokens: &tokens[offset..offset + count],
                }],
                Logits::All,
            )
            .await?;
        ensure!(
            output.layout().dims().eq([count, model.config().vocab_size()]),
            "cached output shape"
        );
        values.extend(host(&output).await?);
        offset += count;
        ensure!(model.info(0)?.seq_len as usize == offset, "cache position");
    }
    let info = model.info(0)?;
    ensure!(
        info.history_groups > 0 && info.recurrent_groups > 0,
        "expected hybrid state"
    );
    ensure!(
        info.initialized_recurrent_groups == info.recurrent_groups,
        "recurrent state not committed"
    );
    Ok(values)
}
fn reset_is_empty(model: &AutoTransformerModel) -> Result<()> {
    let info = model.info(0)?;
    ensure!(
        (info.seq_len, info.active_bytes, info.initialized_recurrent_groups) == (0, 0, 0),
        "reset retained active sequence state: {info:?}"
    );
    Ok(())
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 2 || args.len() == 3 && args[2] == "--export",
        "usage: fp8_qwen35_smoke CHECKPOINT OUTPUT_DIRECTORY [--export]"
    );
    let checkpoint = &args[0];
    let output_directory = Path::new(&args[1]);
    ensure!(!output_directory.exists(), "output directory already exists");
    std::fs::create_dir_all(output_directory)?;
    let original_config: Value = clumsy_nn::Sidecar::Config.json(Path::new(checkpoint).join("config.json"))?;
    ensure!(
        original_config["tie_word_embeddings"] == true,
        "selected checkpoint must have tied embedding/head"
    );
    let inventory = SourceArchive::open(checkpoint).await?;
    let physical_tensors = inventory.tensors().len();
    let mut expected_fp8_bytes = BTreeMap::new();
    for (name, tensor) in inventory.tensors() {
        if tensor.tensor_dtype()? == DType::F8E4M3FN {
            ensure!(tensor.shape.len() == 2, "nonmatrix FP8 payload: {name}");
            let layout = Fp8BlockLayout::new(tensor.shape[0], tensor.shape[1], Fp8Grid::Cell128)?;
            expected_fp8_bytes.insert(name.clone(), layout.byte_len()? as u64);
        }
    }
    ensure!(
        expected_fp8_bytes.len() == 150,
        "expected the 2B checkpoint's 150 FP8 matrices"
    );
    let embedding_name = if inventory
        .tensors()
        .contains_key("model.language_model.embed_tokens.weight")
    {
        "model.language_model.embed_tokens.weight"
    } else {
        "model.embed_tokens.weight"
    };
    let embedding = inventory.tensor(embedding_name)?;
    ensure!(embedding.tensor_dtype()? == DType::BF16, "embedding was quantized");
    let embedding_bytes = embedding.shape.iter().product::<usize>() as u64 * 2;
    drop(inventory);
    let device = Device::from_env()?;
    ensure!(
        !matches!(device, Device::Cpu),
        "actual-checkpoint probe requires a native device"
    );
    let lanes = DecoderConfig {
        lane_count: 1,
        max_seq_len: 8,
        block_size: 2,
        ..Default::default()
    };
    let mut samples = vec![sample("before_load", &device, None).await?];
    eprintln!("FP8_QWEN35_LOAD_BEGIN {checkpoint}");
    let mut model = AutoTransformerModel::from_pretrained_with_options(
        checkpoint,
        device.clone(),
        clumsy_transformer::ModelLoadOptions {
            lanes: Some(lanes),
            kv_format: Some(KvFormat::Bf16),
            ..Default::default()
        },
        Default::default(),
    )
    .await?;
    ensure!(model.model_type() == "qwen3_5_text", "unexpected model family");
    // A resident cache keeps no host copies, so the decoder reports the host budget as zero.
    let lanes = DecoderConfig {
        max_host_bytes: clumsy_transformer::decoder::CacheBudget::Bytes(0),
        ..lanes
    };
    ensure!(model.lane_config()? == lanes, "lane configuration changed");
    reset_is_empty(&model)?;
    let entries = model.placement().cache_entries()?;
    for (name, expected_bytes) in &expected_fp8_bytes {
        let matches = entries.iter().filter(|entry| &entry.name == name).collect::<Vec<_>>();
        ensure!(matches.len() == 1, "missing/duplicate FP8 placement: {name}");
        ensure!(matches[0].bytes == *expected_bytes, "{name}: packed footprint mismatch");
    }
    let embeddings = entries
        .iter()
        .filter(|e| e.name.as_ref() == embedding_name)
        .collect::<Vec<_>>();
    ensure!(
        embeddings.len() == 1 && embeddings[0].bytes == embedding_bytes,
        "embedding must retain one canonical dense BF16 weight entry"
    );
    ensure!(
        !entries.iter().any(|e| e.name.ends_with("lm_head.weight")),
        "tied head acquired independent allocation"
    );
    let placement_report = model.placement().report()?;
    ensure!(
        placement_report
            .groups
            .iter()
            .any(|g| g.kind.as_ref() == "embedding" && matches!(&*g.members, [name] if name.as_ref() == embedding_name)),
        "embedding/head group lacks one canonical member"
    );
    samples.push(sample("after_load", &device, Some(&model)).await?);
    let tokens = [1, 3, 10, 17].map(U24::new);
    ensure!(model.config().vocab_size() > 17, "fixture token outside vocabulary");
    let full = clumsy_nn::no_grad(model.forward(&tokens, Logits::All)).await?;
    ensure!(
        full.layout().dims().eq([tokens.len(), model.config().vocab_size()]),
        "full output shape"
    );
    let full_values = host(&full).await?;
    samples.push(sample("after_full_forward", &device, Some(&model)).await?);
    let cached = cached_schedule(&mut model, &tokens).await?;
    let cross_schedule = comparison(&cached, &full_values)?;
    samples.push(sample("after_cached_decode", &device, Some(&model)).await?);
    let held_info = model.info(0)?;
    let held_usage = model.cache_usage()?;
    // No codec has a zero-bit width, so admission refuses this before it allocates.
    ensure!(
        model.reset_kv_cache(KvFormat::TurboQuant { k: 0, v: 0 }).await.is_err(),
        "a zero-width TurboQuant KV format was accepted"
    );
    ensure!(
        model.info(0)? == held_info && model.cache_usage()? == held_usage,
        "rejected KV reset changed state"
    );
    let continuation = [tokens[0]];
    let after_rejected_reset = host(
        &model
            .append(
                &[LaneInput {
                    lane: 0,
                    tokens: &continuation,
                }],
                Logits::All,
            )
            .await?,
    )
    .await?;
    ensure!(
        model.info(0)?.seq_len == 5,
        "continuation after rejected reset did not commit"
    );
    model.reset(0)?;
    reset_is_empty(&model)?;
    let lane_replay = cached_schedule(&mut model, &tokens).await?;
    ensure!(same_bits(&lane_replay, &cached), "lane reset changed the same schedule");
    let clean_continuation = host(
        &model
            .append(
                &[LaneInput {
                    lane: 0,
                    tokens: &continuation,
                }],
                Logits::All,
            )
            .await?,
    )
    .await?;
    ensure!(model.info(0)?.seq_len == 5, "clean continuation did not commit");
    ensure!(
        same_bits(&after_rejected_reset, &clean_continuation),
        "rejected KV reset changed continuation logits"
    );
    drop(after_rejected_reset);
    drop(clean_continuation);
    let before_reset = model.placement().stats()?;
    let allocated_cache_bytes = model.cache_usage()?.allocated_bytes;
    model.reset_kv_cache(KvFormat::Bf16).await?;
    reset_is_empty(&model)?;
    ensure!(model.lane_config()? == lanes, "KV reset changed lane configuration");
    let usage = model.cache_usage()?;
    ensure!(
        (usage.live_blocks, usage.cached_blocks, usage.reused_tokens) == (0, 0, 0),
        "KV replacement retained history"
    );
    ensure!(
        usage.allocated_bytes == allocated_cache_bytes,
        "BF16 replacement changed cache size"
    );
    let cache_replay = cached_schedule(&mut model, &tokens).await?;
    ensure!(
        same_bits(&cache_replay, &cached),
        "BF16 replacement changed the same schedule"
    );
    ensure!(
        same_bits(&host(&full).await?, &full_values),
        "reset changed a completed output"
    );
    let after_reset = model.placement().stats()?;
    ensure!(
        after_reset.source == before_reset.source,
        "cache replacement reread weights"
    );
    ensure!(
        after_reset.resident_weight_bytes == before_reset.resident_weight_bytes,
        "cache replacement changed weight accounting"
    );
    samples.push(sample("after_bf16_reset_replay", &device, Some(&model)).await?);
    model.reset_kv_cache(KvFormat::Fp8).await?;
    reset_is_empty(&model)?;
    ensure!(model.lane_config()? == lanes, "FP8 KV reset changed lane configuration");
    let fp8_kv = comparison(&cached_schedule(&mut model, &tokens).await?, &cached)?;
    let after_fp8 = model.placement().stats()?;
    ensure!(
        after_fp8.source == before_reset.source,
        "FP8 cache replacement reread weights"
    );
    ensure!(
        after_fp8.resident_weight_bytes == before_reset.resident_weight_bytes,
        "FP8 cache replacement changed weight accounting"
    );
    samples.push(sample("after_fp8_kv_replay", &device, Some(&model)).await?);
    let saved = clumsy_nn::VarStore::new();
    saved.insert_constant("full", full.detach())?;
    saved.insert_constant(
        "cached",
        Tensor::from_slice(&cached, &[tokens.len(), model.config().vocab_size()])?
            .to_dtype(DType::BF16)
            .await?,
    )?;
    saved.save(output_directory.join("logits.safetensors")).await?;
    let exported = if args.len() == 3 {
        let directory = output_directory.join("hf-export");
        let report = model
            .placement()
            .export(
                &directory,
                clumsy_nn::ExportRequest::HfFp8 {
                    options: ExportOptions::default(),
                    config: &original_config,
                },
            )
            .await?;
        ensure!(
            report.tensors == physical_tensors,
            "export omitted physical source tensors"
        );
        let saved: Value = clumsy_nn::Sidecar::Config.json(directory.join("config.json"))?;
        ensure!(saved == original_config, "export changed complete model config");
        samples.push(sample("after_export", &device, Some(&model)).await?);
        Some(report)
    } else {
        None
    };
    let report = json!({"checkpoint": checkpoint, "device": device.to_string(),
        "tokens": tokens.iter().map(|t| t.get()).collect::<Vec<_>>(),
        "physical_source_tensors": physical_tensors, "fp8_weight_placement_count": expected_fp8_bytes.len(),
        "tied_bf16_embedding_entry": embedding_name,
        "kv_policy": "BF16 attention and convolution history; F32 recurrent state; the last replay stores attention history as FP8",
        "lane_reset_logits_exact": true, "bf16_cache_replacement_logits_exact": true,
        "rejected_reset_continuation_logits_exact": true,
        "source_reads_on_cache_replacement_and_replay": false, "resident_weight_bytes_preserved": true,
        "full_vs_cached": cross_schedule,
        "full_vs_cached_qualification": "diagnostic cross-schedule comparison; attention paths, DeltaNet paths and row batch sizes differ; this is not a matched-runtime parity gate",
        "fp8_kv_vs_bf16_kv": fp8_kv,
        "fp8_kv_qualification": "diagnostic; FP8 attention history is lossy, so the same schedule is not expected to match BF16 history within this budget",
        "matched_hf_runtime_executed": false,
        "saved_logits": "logits.safetensors",
        "memory_qualification": "synchronized global snapshots, not process peak; placement peaks cover only placement pools",
        "samples": samples, "placement": placement_report, "export": exported});
    let path = output_directory.join("report.json");
    std::fs::write(&path, serde_json::to_vec_pretty(&report)?)?;
    println!("FP8_QWEN35_SMOKE_REPORT {}", path.display());
    println!("FP8_QWEN35_FULL_VS_CACHED {}", report["full_vs_cached"]);
    Ok(())
}
