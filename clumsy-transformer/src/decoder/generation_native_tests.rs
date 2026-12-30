//! Native owner and policy qualification. Generated fixtures bound the workload;
//! timings describe these trajectories, not full-model throughput.
use super::*;
use crate::decoder::{
    CacheMode,
    HostBackupPolicy,
    KvFormat,
};
use std::{
    path::PathBuf,
    time::Instant,
};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/generated")
        .join(name)
}

fn checkpoint_bytes(checkpoint: &crate::decoder::state::StateCheckpoint) -> Result<Vec<Vec<u8>>> {
    checkpoint
        .tensors()
        .map(|tensor| {
            let bytes = tensor.numel() * tensor.dtype().size_in_bytes();
            Ok(tensor
                .reinterpret_with_shape(DType::U8, &[bytes])?
                .as_slice::<u8>()?
                .to_vec())
        })
        .collect()
}

async fn live_run<M: TokenModel>(
    model: &M,
    config: DecoderConfig,
) -> Result<(Vec<Vec<U24>>, Vec<Vec<Vec<u8>>>, GenerationUsage)> {
    let mut batcher = ContinuousBatcher::new(model, config, NonZeroUsize::new(2).unwrap()).await?;
    batcher.set_limits(GenerationLimits {
        max_batch_tokens: 1,
        ..Default::default()
    })?;
    let sampling = Sampling::new(0.8, 1., Some(42))?;
    let ids = [
        batcher
            .submit_retained(Submission::new([1, 4, 7].map(U24::new).to_vec(), 6).with_sampling(sampling))?
            .0,
        batcher
            .submit_retained(Submission::new([3, 5, 9].map(U24::new).to_vec(), 6).with_sampling(sampling))?
            .0,
    ];
    batcher.force_tokens(ids[0], &[7, 8, 9, 10, 11].map(U24::new))?;
    batcher.force_tokens(ids[1], &[12, 13, 14, 15, 16].map(U24::new))?;
    let mut output = vec![Vec::new(), Vec::new()];
    let mut both = false;
    for _ in 0..40 {
        if batcher.is_idle() {
            break;
        }
        let step = batcher.step().await?;
        ensure!(
            step.failed.is_empty() && step.processed_tokens == 1,
            "native live progress failed: {:?}",
            step.failed
        );
        both |= batcher.generation_usage().running_requests == 2;
        for event in step.tokens {
            output[usize::from(event.request == ids[1])].push(event.token);
        }
        let host = batcher.backing_store().usage();
        assert!(host.retained_bytes + host.reserved_bytes <= host.capacity_bytes);
    }
    assert!(both && batcher.is_idle());
    assert_eq!(output.iter().map(Vec::len).collect::<Vec<_>>(), [6, 6]);
    assert_eq!(&output[0][..5], &[7, 8, 9, 10, 11].map(U24::new));
    assert_eq!(&output[1][..5], &[12, 13, 14, 15, 16].map(U24::new));
    batcher.quiesce().await?;
    let usage = batcher.generation_usage();
    let queue = batcher.decoder.cache.storage().transfer_queue()?;
    let copied = queue.stats();
    if usage.park_operations != 0 {
        assert!(usage.restore_operations > 0);
        assert!(copied.device_to_host_bytes > 0 && copied.host_to_device_bytes > 0);
    }
    let mut states = Vec::new();
    for lane in 0..2 {
        batcher.decoder.download(lane).await?;
        let saved = batcher.decoder.lanes[lane as usize].checkpoint.as_ref().unwrap();
        states.push(checkpoint_bytes(saved)?);
    }
    println!(
        "HOST_LIVE type={} pages={} parks={} restores={} d2h={} h2d={} peak_host={} peak_jobs={} staging={} peak_slots={}",
        std::any::type_name::<M>(),
        batcher.decoder.usage().capacity_blocks,
        usage.park_operations,
        usage.restore_operations,
        copied.device_to_host_bytes,
        copied.host_to_device_bytes,
        batcher.backing_store().usage().peak_bytes,
        queue.peak_jobs(),
        queue.staging_bytes(),
        queue.peak_staging_slots()
    );
    assert!(queue.peak_jobs() <= 2 && queue.peak_staging_slots() <= 2);
    Ok((output, states, usage))
}

async fn qualify_live<M: TokenModel>(model: &M) -> Result<()> {
    let config = DecoderConfig {
        lane_count: 2,
        max_seq_len: 8,
        block_size: 2,
        cache_mode: CacheMode::Host,
        max_host_bytes: crate::decoder::CacheBudget::Bytes(1024 * 1024),
        ..Default::default()
    };
    // The shorter plan supplies exactly four pages plus the same fixed state.
    let small = TokenDecoder::new(
        model,
        DecoderConfig {
            max_seq_len: 4,
            ..config
        },
    )
    .await?;
    assert_eq!(small.usage().capacity_blocks, 4);
    let budget = small.usage().allocated_bytes;
    drop(small);
    let reference = live_run(model, config).await?;
    let pressured = live_run(
        model,
        DecoderConfig {
            max_cache_bytes: budget,
            ..config
        },
    )
    .await?;
    assert_eq!(pressured.0, reference.0);
    assert_eq!(
        pressured.1, reference.1,
        "restored numerical state must match identical single-row execution"
    );
    assert!(pressured.2.park_operations > 0 && pressured.2.restore_operations > 0);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated SmolLM3/Qwen fixtures and native device: see MANUAL_TESTS.md"]
async fn live_host_parking_preserves_history_and_hybrid_state() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(
        !matches!(device, Device::Cpu),
        "native qualification needs a native device"
    );
    let smol = crate::smollm::smollm3::Model::load(fixture("smollm3"), device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16);
    qualify_live(&smol).await?;
    drop(smol);
    let qwen = crate::qwen::qwen3_5::Model::load(fixture("qwen3_5"), device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    qualify_live(&qwen).await?;
    device.synchronize().await?;
    Ok(())
}

async fn policy_run<M: TokenModel>(
    model: &M,
    policy: HostBackupPolicy,
    returning: bool,
    mode: CacheMode,
) -> Result<serde_json::Value> {
    let directory = crate::decoder::disk::tests::Fixture::new("native-policy");
    let mut batcher = ContinuousBatcher::new(
        model,
        DecoderConfig {
            lane_count: 2,
            max_seq_len: 32,
            block_size: 2,
            cache_mode: mode,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(if mode == CacheMode::Host { 1024 * 1024 } else { 0 }),
            host_backup_policy: policy,
            ..Default::default()
        },
        NonZeroUsize::new(2).unwrap(),
    )
    .await?;
    if mode == CacheMode::Disk {
        batcher.set_backing_store(crate::decoder::BackingStore::disk(directory.config(1024 * 1024)).await?)?;
    }
    let queue = batcher.decoder.cache.storage().transfer_queue()?;
    let warm = batcher.submit(Submission::new([20, 20, 20].map(U24::new).to_vec(), 2))?;
    batcher.force_tokens(warm, &[21, 22].map(U24::new))?;
    while !batcher.is_idle() {
        batcher.step().await?;
    }
    let start_stats = queue.stats();
    let prompt = [1, 4, 7, 3, 9, 5, 6, 8].map(U24::new).to_vec();
    let (old, context) = batcher.submit_retained(Submission::new(prompt.clone(), 1))?;
    batcher.force_tokens(old, &[U24::new(23)])?;
    while !batcher.is_idle() {
        batcher.step().await?;
    }
    let current = batcher.submit(Submission::new([10, 11, 12].map(U24::new).to_vec(), 6))?;
    batcher.force_tokens(current, &[13, 14, 15, 16, 17].map(U24::new))?;
    let submitted = Instant::now();
    let mut first = None;
    let mut gaps = Vec::new();
    let mut steps = Vec::new();
    let mut previous: Option<Instant> = None;
    while !batcher.is_idle() {
        let start = Instant::now();
        let step = batcher.step().await?;
        ensure!(step.failed.is_empty(), "foreground generation failed");
        steps.push(start.elapsed().as_secs_f64() * 1000.);
        if !step.tokens.is_empty() {
            let now = Instant::now();
            first.get_or_insert(now.duration_since(submitted).as_secs_f64() * 1000.);
            if let Some(previous) = previous.replace(now) {
                gaps.push(now.duration_since(previous).as_secs_f64() * 1000.);
            }
        }
    }
    let idle = Instant::now();
    batcher.quiesce().await?;
    let idle_ms = idle.elapsed().as_secs_f64() * 1000.;
    let before_eviction = queue.stats().device_to_host_bytes - start_stats.device_to_host_bytes;
    let mut eviction_bytes = 0;
    let (mut eviction_ms, mut restore_ms, mut resumed_ms) = (None, None, None);
    if returning {
        assert_eq!(before_eviction == 0, policy == HostBackupPolicy::Pressure);
        let lane = batcher
            .lanes
            .iter()
            .position(|slot| slot.context() == Some(context))
            .unwrap();
        let start = Instant::now();
        batcher.decoder.offload(lane as u32).await?;
        eviction_ms = Some(start.elapsed().as_secs_f64() * 1000.);
        eviction_bytes = queue.stats().device_to_host_bytes - start_stats.device_to_host_bytes - before_eviction;
        assert_eq!(eviction_bytes == 0, policy == HostBackupPolicy::Early);
        let start = Instant::now();
        batcher.decoder.restore(lane as u32).await?;
        restore_ms = Some(start.elapsed().as_secs_f64() * 1000.);
        let mut continuation = prompt;
        continuation.push(U24::new(18));
        assert!(matches!(
            batcher.resume_context(context, Submission::new(continuation, 1))?,
            ResumeContext::Submitted(_)
        ));
        let start = Instant::now();
        assert_eq!(batcher.step().await?.tokens.len(), 1);
        resumed_ms = Some(start.elapsed().as_secs_f64() * 1000.);
    }
    let copied = queue.stats();
    let d2h = copied.device_to_host_bytes - start_stats.device_to_host_bytes;
    let host_peak = batcher.backing_store().usage().peak_bytes;
    assert!(batcher.release_context(context));
    batcher.quiesce().await?;
    batcher.backing_store().clear_unused();
    assert_eq!(batcher.backing_store().usage().retained_bytes, 0);
    let result = serde_json::json!({
        "mode":mode, "policy":policy, "returning":returning, "ttft_ms":first,
        "token_gaps_ms":gaps, "steps_ms":steps, "idle_drain_ms":idle_ms,
        "eviction_ms":eviction_ms, "restore_ms":restore_ms, "resumed_first_ms":resumed_ms,
        "d2h_bytes":d2h, "h2d_bytes":copied.host_to_device_bytes-start_stats.host_to_device_bytes,
        "d2h_before_eviction_bytes":before_eviction, "eviction_d2h_bytes":eviction_bytes,
        "useful_backup_bytes":if returning { d2h } else { 0 },
        "unused_backup_bytes":if returning { 0 } else { d2h },
        "peak_backing_bytes":host_peak, "peak_host_bytes":batcher.backing_store().host_usage().peak_bytes,
        "io":batcher.backing_store().disk_status(), "peak_jobs":queue.peak_jobs(), "peak_transfer_bytes":queue.peak_retained_bytes(),
        "staging_bytes":queue.staging_bytes(), "peak_staging_slots":queue.peak_staging_slots()
    });
    println!("HOST_POLICY {result}");
    Ok(result)
}

#[clumsy_compute_macros::test]
#[ignore = "bounded native policy timing; generated fixture: see MANUAL_TESTS.md"]
async fn early_and_pressure_report_returning_and_one_off_costs() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(
        !matches!(device, Device::Cpu),
        "native qualification needs a native device"
    );
    let model = crate::smollm::smollm3::Model::load(fixture("smollm3"), device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16);
    for returning in [true, false] {
        for policy in [
            HostBackupPolicy::Pressure,
            HostBackupPolicy::Early,
            HostBackupPolicy::Early,
            HostBackupPolicy::Pressure,
        ] {
            let result = policy_run(&model, policy, returning, CacheMode::Host).await?;
            if returning || policy == HostBackupPolicy::Early {
                assert!(result["d2h_bytes"].as_u64().unwrap() > 0);
            } else {
                assert_eq!(result["d2h_bytes"], 0);
            }
            assert!(result["peak_jobs"].as_u64().unwrap() <= 2);
            assert!(result["peak_staging_slots"].as_u64().unwrap() <= 2);
        }
    }
    device.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "bounded native disk policy timing; generated fixture: see MANUAL_TESTS.md"]
async fn disk_early_and_pressure_report_returning_and_one_off_costs() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(
        !matches!(device, Device::Cpu),
        "native qualification needs a native device"
    );
    let model = crate::smollm::smollm3::Model::load(fixture("smollm3"), device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16);
    for returning in [true, false] {
        for policy in [
            HostBackupPolicy::Pressure,
            HostBackupPolicy::Early,
            HostBackupPolicy::Early,
            HostBackupPolicy::Pressure,
        ] {
            let result = policy_run(&model, policy, returning, CacheMode::Disk).await?;
            assert_eq!(result["peak_host_bytes"], 0);
            assert!(result["peak_jobs"].as_u64().unwrap() <= 2);
            assert!(result["peak_staging_slots"].as_u64().unwrap() <= 2);
        }
    }
    device.synchronize().await?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[path = "generation_native_tests_cuda.rs"]
mod cuda;
