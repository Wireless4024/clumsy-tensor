//! Qwen3.5 checks against saved PyTorch BF16 references. Native
//! backends must match every HF logit and layer state at their strict tolerance.
//! The CPU oracle rounds BF16 differently, so its element-wise comparison is a
//! printed `HF_DIAGNOSTIC` and its hard gate is the reference tokens' perplexity,
//! within one percent of the perplexity the HF logits give (`HF_PPL` lines).
//! Every backend also prints `HF_KLD` lines, the per-position KL divergence of
//! Clumsy's token distributions from HF's, which shows a damaged position that
//! the perplexity average hides; no gate uses it.
//! Resident, streamed and Auto forwards must agree exactly on every backend.
//! The PEFT checks hold a load with a saved adapter to the same gates, against
//! the logits PEFT gives with that adapter. The MTP checks hold the head's
//! drafts to them too, against a PyTorch composition of the head.

use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    PlacementProfile,
    Residency,
    Result,
    SourceArchive,
    Tensor,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
    extreme_index_on_owner,
};
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::decoder::{
    DecoderConfig,
    KvFormat,
    LaneInput,
    TokenDecoder,
};
use clumsy_transformer::qwen::qwen3_5::{
    Config,
    ForwardPoint,
    Model,
};
use clumsy_transformer::{
    AdapterSource,
    AutoTransformerModel,
    Logits,
    ModelLoadOptions,
    PretrainedOptions,
    U24,
};
use serde::Deserialize;
use std::num::NonZeroUsize;
use std::{
    collections::BTreeMap,
    path::{
        Path,
        PathBuf,
    },
};
mod fixtures;
mod support;
use support::metrics::{
    Divergence,
    Perplexity,
};

#[derive(Deserialize)]
struct Reference {
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
    continuation: u32,
    schedules: BTreeMap<String, Vec<usize>>,
    device: String,
    tensor_file: String,
}
impl Reference {
    /// Shift the prompt once, across cache-step boundaries. The final label was
    /// withheld from every forward, including the HF reference.
    fn next_tokens(&self) -> Result<Vec<Option<U24>>> {
        let continuation = U24::checked(self.continuation)
            .ok_or_else(|| anyhow::anyhow!("reference continuation exceeds U24 capacity"))?;
        Ok(self
            .tokens
            .iter()
            .skip(1)
            .copied()
            .chain([continuation])
            .map(Some)
            .collect())
    }
}

#[derive(Default)]
struct Scores {
    ours: Perplexity,
    hf: Perplexity,
    divergence: Divergence,
}
impl Scores {
    async fn add(&mut self, actual: &Tensor, expected: &Tensor, next: &[Option<U24>]) -> Result<()> {
        self.ours.add(actual, next).await?;
        self.hf.add(expected, next).await?;
        self.divergence.add(expected, actual).await
    }
    fn finish(&self, device: &Device, schedule: &str, prompt_len: usize, require_ppl: bool) -> Result<()> {
        let rows = if schedule == "single" { 1 } else { prompt_len };
        ensure!(
            rows != 0 && self.ours.predictions() == rows && self.hf.predictions() == rows,
            "{schedule}: expected a valid next-token label for all {rows} rows"
        );
        let (clumsy, hf) = (self.ours.value(), self.hf.value());
        println!(
            "HF_PPL {device:?} {schedule}: clumsy={clumsy:.6} hf={hf:.6} ratio={:.6} scored={rows}",
            clumsy / hf
        );
        println!("HF_KLD {device:?} {schedule}: {}", self.divergence.report());
        ensure!(
            !require_ppl || (clumsy / hf - 1.).abs() <= PPL_TOLERANCE,
            "{schedule}: perplexity {clumsy} differs from the HF logits' {hf} by more than {PPL_TOLERANCE}"
        );
        Ok(())
    }
}
fn fixture() -> PathBuf {
    fixtures::fixture("qwen3_5")
}
async fn compare(actual: &Tensor, expected: &Tensor, tolerance: f32, name: &str) -> Result<()> {
    let a = actual.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    let b = expected.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    ensure!(a.numel() == b.numel(), "{name}: output extent mismatch");
    let a = a.as_slice::<f32>()?;
    let b = b.as_slice::<f32>()?;
    let mut failed =
        a.iter().zip(b.iter()).enumerate().filter(|(_, (a, b))| {
            !a.is_finite() || !b.is_finite() || (*a - *b).abs() > tolerance + tolerance * b.abs()
        });
    if let Some(first) = failed.next() {
        let max = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        anyhow::bail!(
            "{name}: {}/{} failing elements, first {first:?}, max abs {max:e}, atol=rtol={tolerance}",
            1 + failed.count(),
            a.len()
        );
    }
    Ok(())
}
async fn check_batched_decoder(device: Device) -> Result<()> {
    let model = Model::load(fixture(), device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    let mut decoder = TokenDecoder::new(
        &model,
        DecoderConfig {
            lane_count: 2,
            max_seq_len: 8,
            block_size: 2,
            ..Default::default()
        },
    )
    .await?;
    let mut independent = [model.session(8)?, model.session(8)?];
    let a = [1, 3, 10, 17, 24, 31, 6, 13].map(U24::new);
    let mut b = a;
    b.reverse();
    let steps: &[(&[LaneInput<'_>], Logits)] = &[
        (
            &[
                LaneInput {
                    lane: 1,
                    tokens: &b[..2],
                },
                LaneInput {
                    lane: 0,
                    tokens: &a[..4],
                },
            ],
            Logits::All,
        ),
        (
            &[
                LaneInput {
                    lane: 0,
                    tokens: &a[4..5],
                },
                LaneInput {
                    lane: 1,
                    tokens: &b[2..3],
                },
            ],
            Logits::Last,
        ),
        (
            &[LaneInput {
                lane: 1,
                tokens: &b[3..4],
            }],
            Logits::Last,
        ),
        (
            &[
                LaneInput {
                    lane: 1,
                    tokens: &b[..3],
                },
                LaneInput {
                    lane: 0,
                    tokens: &a[5..6],
                },
            ],
            Logits::All,
        ),
        (
            &[
                LaneInput {
                    lane: 0,
                    tokens: &a[6..7],
                },
                LaneInput {
                    lane: 1,
                    tokens: &b[3..4],
                },
            ],
            Logits::Last,
        ),
    ];
    for (step, &(inputs, logits)) in steps.iter().enumerate() {
        let untouched = decoder.info(0)?;
        let blocks = decoder.block_table(0)?.to_vec();
        if step == 3 {
            decoder.reset(1)?;
            independent[1].reset();
            let reset = decoder.info(1)?;
            assert_eq!(
                (reset.seq_len, reset.active_bytes, reset.initialized_recurrent_groups),
                (0, 0, 0)
            );
            assert_eq!(decoder.info(0)?, untouched);
            assert_eq!(decoder.block_table(0)?, blocks);
        }
        let mut packed_rows = Vec::new();
        let actual = decoder
            .append_with_observed(inputs, logits, |name, tensor| {
                if name == ForwardPoint::InputNorm(0) {
                    packed_rows.push(tensor.layout().dim(0));
                }
            })
            .await?;
        assert_eq!(
            packed_rows,
            [inputs.iter().map(|lane| lane.tokens.len()).sum::<usize>()]
        );
        let rows = if logits == Logits::All {
            packed_rows[0]
        } else {
            inputs.len()
        };
        assert_eq!(
            actual.layout().dims().collect::<Vec<_>>(),
            [rows, model.config().embedding.vocab_size]
        );
        let mut offset = 0;
        for input in inputs {
            let reference = &mut independent[input.lane as usize];
            let expected = reference.forward_with(input.tokens, logits).await?;
            let rows = expected.layout().dim(0);
            compare(
                &actual.narrow(0, offset, rows)?,
                &expected,
                3e-5,
                &format!("packed vs independent {device:?} step {step} lane {}", input.lane),
            )
            .await?;
            let info = decoder.info(input.lane)?;
            assert_eq!(info.seq_len as usize, reference.len());
            assert_eq!(info.initialized_recurrent_groups, info.recurrent_groups);
            offset += rows;
        }
        if step == 2 {
            assert_eq!(decoder.info(0)?, untouched);
            assert_eq!(decoder.block_table(0)?, blocks);
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn cpu_qwen35_packed_ragged_lanes() -> Result<()> {
    check_batched_decoder(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=cuda and the selected model operation images"]
async fn cuda_qwen35_packed_ragged_lanes() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    check_batched_decoder(device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=hip and current CLUMSY_KERNEL_IMAGES"]
async fn hip_qwen35_packed_ragged_lanes() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    check_batched_decoder(device).await
}
async fn inspect_trace(trace: &[(String, Tensor)], path: &Path, backend: &str, tolerance: f32) -> Result<()> {
    let mut donor = SourceArchive::open(path.join(format!("trace-bf16-{backend}.safetensors"))).await?;
    let output = std::env::var_os("QWEN35_TRACE_OUTPUT");
    let mut saved = Vec::new();
    for (point, tensor) in trace {
        let source = point
            .strip_prefix("delta.0.")
            .map(|suffix| format!("delta.{suffix}"))
            .unwrap_or_else(|| point.clone());
        if donor.tensors().contains_key(source.as_str()) {
            let value = donor.load_tensor(&source, &Device::Cpu).await?;
            if let Err(error) = compare(
                tensor,
                &value,
                tolerance,
                &format!("Clumsy trace vs HF {backend} {point}"),
            )
            .await
            {
                eprintln!("TRACE {error}");
            }
        }
        if output.is_some() {
            let tensor = tensor.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
            let bytes: Vec<u8> = tensor
                .as_slice::<f32>()?
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            saved.push((point.clone(), tensor.layout().dims().collect::<Vec<_>>(), bytes));
        }
    }
    if let Some(output) = output {
        let views = saved
            .iter()
            .map(|(name, shape, bytes)| {
                Ok((
                    name.as_str(),
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        std::fs::write(output, safetensors::serialize(views, None)?)?;
    }
    Ok(())
}
/// Native backends must match every HF element at the strict tolerance. The CPU
/// oracle rounds BF16 differently from PyTorch, so a few percent of its logits
/// miss that tolerance by design: on CPU the element-wise result is printed as
/// `HF_DIAGNOSTIC`. CPU and trained CUDA compare perplexity against stock HF
/// logits; CUDA's element-wise comparison uses a matching attention reference.
const PPL_TOLERANCE: f64 = 0.01;
async fn compare_hf(device: &Device, actual: &Tensor, expected: &Tensor, tolerance: f32, name: &str) -> Result<()> {
    let strict = compare(actual, expected, tolerance, name).await;
    if !matches!(device, Device::Cpu) {
        return strict;
    }
    let Err(error) = strict else {
        return Ok(());
    };
    let actual = actual.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    let expected = expected.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    let a = actual.as_slice::<f32>()?;
    let b = expected.as_slice::<f32>()?;
    ensure!(a.len() == b.len(), "{name}: element counts differ");
    ensure!(
        a.iter().chain(b.iter()).all(|v| v.is_finite()),
        "{name}: non-finite values; {error}"
    );
    let beyond = a
        .iter()
        .zip(b.iter())
        .filter(|(x, y)| (*x - *y).abs() > tolerance + tolerance * y.abs())
        .count();
    let max = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    eprintln!(
        "HF_DIAGNOSTIC {name}: expected CPU BF16 drift, not a failure: {beyond}/{} elements beyond atol=rtol={tolerance}, max abs {max:e}",
        a.len()
    );
    Ok(())
}
async fn check(device: Device, backend: &str, tolerance: f32) -> Result<()> {
    let path = fixture();
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(path.join(format!("reference-bf16-{backend}.json")))?)?;
    let mut expected = SourceArchive::open(path.join(&reference.tensor_file)).await?;
    let model = Model::load(&path, device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    let mut auto = AutoTransformerModel::load_with_options(
        &path,
        device.clone(),
        ModelLoadOptions {
            lanes: Some(DecoderConfig {
                max_seq_len: reference.tokens.len() as u32,
                ..Default::default()
            }),
            kv_format: Some(KvFormat::Bf16),
            ..Default::default()
        },
    )
    .await?;
    let budget = model
        .placement()
        .report()?
        .groups
        .iter()
        .map(|g| g.weight_bytes)
        .max()
        .unwrap();
    let block = budget
        + 16 * model
            .placement()
            .report()?
            .groups
            .iter()
            .map(|g| g.members.len() as u64)
            .max()
            .unwrap();
    let profile = PlacementProfile {
        weight_blocks: Some(clumsy_nn::WeightBlocks::Fixed(block.try_into()?)),
        default_residency: Residency::Streamed,
        host_cache_bytes: 1 << 20,
        pin_host_cache: true,
        ..Default::default()
    };
    let streamed = Model::load_with_placement(&path, device.clone(), 2 * block, Some(&profile))
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    let next = reference.next_tokens()?;
    for schedule in ["fresh", "cached", "single"] {
        let mut resident = model.session(reference.tokens.len())?;
        auto.reset(0)?;
        let mut stream = streamed.session(reference.tokens.len())?;
        let mut offset = 0;
        let mut scores = Scores::default();
        for (step, &count) in reference.schedules[schedule].iter().enumerate() {
            let name = format!("{schedule}.{step}");
            let tokens = &reference.tokens[offset..offset + count];
            let mut trace = Vec::new();
            let actual = resident
                .forward_with_observed(tokens, Logits::All, |point, tensor| {
                    trace.push((point.to_string(), tensor.clone()))
                })
                .await?;
            if std::env::var_os("CLUMSY_MODEL_TRACE").is_some() && name == "fresh.0" {
                inspect_trace(&trace, &path, backend, tolerance).await?;
            }
            let target = expected.load_tensor(&format!("{name}.logits"), &Device::Cpu).await?;
            scores.add(&actual, &target, &next[offset..offset + count]).await?;
            compare_hf(
                &device,
                &actual,
                &target,
                tolerance,
                &format!("Clumsy {device:?} vs HF {} {name}", reference.device),
            )
            .await?;
            compare(
                &auto.session(0)?.forward(tokens).await?,
                &actual.narrow(0, count - 1, 1)?,
                3e-5,
                &format!("Auto last vs direct {name}"),
            )
            .await?;
            if name == "fresh.0" {
                let all = clumsy_nn::no_grad(auto.forward(tokens, Logits::All)).await?;
                assert!(!all.requires_grad());
                compare(&all, &actual, 0., "Auto all vs direct").await?;
            }
            for (point, tensor) in trace.iter().filter(|(name, _)| name.starts_with("state.")) {
                let suffix = point.strip_prefix("state.").unwrap();
                let target = expected
                    .load_tensor(&format!("{name}.layer{suffix}"), &Device::Cpu)
                    .await?;
                compare_hf(
                    &device,
                    tensor,
                    &target,
                    tolerance,
                    &format!("Clumsy {device:?} vs HF {} {name} {point}", reference.device),
                )
                .await?;
            }
            compare(
                &stream.forward_with(tokens, Logits::All).await?,
                &actual,
                0.,
                &format!("streamed vs resident {device:?} {name}"),
            )
            .await?;
            offset += count;
            assert_eq!(resident.len(), offset);
            assert_eq!(stream.len(), offset);
            assert_eq!(
                streamed
                    .placement()
                    .stats()?
                    .resident_weight_bytes
                    .values()
                    .sum::<u64>(),
                0
            );
        }
        scores.finish(&device, schedule, reference.tokens.len(), matches!(device, Device::Cpu))?;
        resident.reset();
        assert!(resident.is_empty());
        auto.reset(0)?;
        assert!(auto.session(0)?.is_empty());
        assert!(resident.forward(&[]).await.is_err());
        assert!(
            resident
                .forward(&[U24::new(model.config().embedding.vocab_size as u32)])
                .await
                .is_err()
        );
        assert!(resident.is_empty());
        let mut independent = model.session(1)?;
        let first = independent.forward(&reference.tokens[..1]).await?;
        compare(
            &auto.session(0)?.forward(&reference.tokens[..1]).await?,
            &first,
            3e-5,
            "Auto reset and independent session",
        )
        .await?;
        compare(
            &resident.forward(&reference.tokens[..1]).await?,
            &first,
            0.,
            "reset and independent session",
        )
        .await?;
        assert!(independent.forward(&[U24::new(1)]).await.is_err());
        assert_eq!(independent.len(), 1);
    }
    let mut invalid: Config = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
    invalid.delta.linear_num_value_heads = 3;
    assert!(
        Model::from_archive(
            invalid.clone(),
            SourceArchive::open(&path).await?,
            device.clone(),
            u64::MAX,
            None
        )
        .await
        .is_err()
    );
    invalid.delta.linear_num_value_heads = 4;
    invalid.embedding.hidden_size += 1;
    assert!(
        Model::from_archive(invalid, SourceArchive::open(&path).await?, device, u64::MAX, None)
            .await
            .is_err()
    );
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn cpu_qwen35_prefill_cached_reset_and_streaming() -> Result<()> {
    check(Device::Cpu, "cpu", 3e-5).await
}

#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 fixture; select CPU or native device with CLUMSY_DEVICE"]
async fn cached_block_rejection_replays_only_the_accepted_prefix() -> Result<()> {
    use clumsy_transformer::{
        decoder::{
            CacheState,
            DecoderStep,
            LaneStep,
            TokenModel,
        },
        qwen::qwen3_5::Cache,
    };
    let model = Model::load(&fixture(), Device::from_env()?)
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    let layout = DecoderConfig {
        max_seq_len: 16,
        block_size: 16,
        ..Default::default()
    }
    .cache_layout()?;
    let mut trial = model.allocate_cache(layout).await?;
    let mut clean = model.allocate_cache(layout).await?;
    let stage = async |cache: &mut Cache, position: u32, ids: &[u32]| -> Result<BTreeMap<String, Tensor>> {
        let tokens: Vec<_> = ids.iter().copied().map(U24::new).collect();
        let lanes = [LaneStep {
            lane: 0,
            position,
            tokens: &tokens,
            blocks: &[0],
            prepared: None,
            prepared_prefix: None,
        }];
        let step = DecoderStep {
            lanes: &lanes,
            block_size: layout.block_size,
            max_seq_len: 16,
        };
        let mut tensors = BTreeMap::new();
        let observe = |point: ForwardPoint, t: &Tensor| {
            if matches!(point, ForwardPoint::State(..)) {
                tensors.insert(point.to_string(), t.clone());
            }
        };
        let logits = clumsy_nn::no_grad(model.forward_batch(cache, &step, Logits::All, Some(observe))).await?;
        tensors.insert("logits".into(), logits);
        Ok(tensors)
    };
    let prefix = [1, 4, 8, 2];
    for cache in [&mut trial, &mut clean] {
        stage(cache, 0, &prefix).await?;
        cache.storage_mut().commit();
    }
    let proposed = [9, 7, 6, 4, 8];
    let pos = prefix.len() as u32;
    stage(&mut trial, pos, &proposed).await?;
    trial.storage_mut().rollback();
    // Replay the anchor and two accepted proposals, then decode the correction.
    for (position, ids) in [(pos, &proposed[..3]), (pos + 3, &[11][..])] {
        let actual = stage(&mut trial, position, ids).await?;
        let gold = stage(&mut clean, position, ids).await?;
        for name in [
            "logits",
            "state.0.conv_states.0",
            "state.0.recurrent_states.0",
            "state.1.keys",
            "state.1.values",
        ] {
            ensure!(
                to_le_bytes(&actual[name]).await? == to_le_bytes(&gold[name]).await?,
                "{name} differs at {position}"
            );
        }
        trial.storage_mut().commit();
        clean.storage_mut().commit();
    }
    Ok(())
}

/// Scheduled MTP hands its argmax IDs straight to dense target verification.
#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 MTP fixture; select CPU or native device with CLUMSY_DEVICE"]
async fn dense_mtp_verifies_proposals_as_device_rows() -> Result<()> {
    use clumsy_transformer::decoder::{
        CacheState,
        DecoderStep,
        LaneStep,
        Proposals,
        TokenModel,
    };

    let model = Model::load(fixtures::fixture("qwen3_5_mtp"), Device::from_env()?)
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    let layout = DecoderConfig {
        max_seq_len: 16,
        block_size: 16,
        ..Default::default()
    }
    .cache_layout()?;
    for count in [1, 3] {
        let mut cache = model.allocate_cache(layout).await?;
        let prompt = [1, 4, 8].map(U24::new);
        let lane = LaneStep {
            lane: 0,
            position: 0,
            tokens: &prompt,
            blocks: &[0],
            prepared: None,
            prepared_prefix: None,
        };
        let step = DecoderStep {
            lanes: std::slice::from_ref(&lane),
            block_size: 16,
            max_seq_len: 16,
        };
        clumsy_nn::no_grad(model.forward_batch(&mut cache, &step, Logits::Last, None::<fn(ForwardPoint, &Tensor)>))
            .await?;
        cache.storage_mut().commit();
        let lane = LaneStep {
            position: prompt.len() as u32,
            tokens: &[U24::new(2)],
            ..lane
        };
        let step = DecoderStep {
            lanes: std::slice::from_ref(&lane),
            ..step
        };
        let Some(Proposals::Device(ids)) = clumsy_nn::no_grad(model.draft(&mut cache, &step, count)).await? else {
            anyhow::bail!("dense MTP did not supply device proposals");
        };
        ensure!(ids.count() == count);
        let logits = clumsy_nn::no_grad(model.forward_drafted(&mut cache, &step, Some(&ids))).await?;
        ensure!(logits.layout().dims().eq([count + 1, model.vocab_size()]));
    }
    Ok(())
}

/// A kept prefix of a speculative block must leave the cache exactly as decoding
/// those rows one token at a time does: same row logits, then the same next step.
#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 fixture; select CPU or native device with CLUMSY_DEVICE"]
async fn speculative_block_keeps_a_prefix_without_another_forward() -> Result<()> {
    use clumsy_transformer::{
        decoder::{
            CacheState,
            DecoderStep,
            LaneStep,
            TokenModel,
        },
        qwen::qwen3_5::Cache,
    };
    let model = Model::load(&fixture(), Device::from_env()?)
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    let layout = DecoderConfig {
        max_seq_len: 16,
        block_size: 16,
        ..Default::default()
    }
    .cache_layout()?;
    let mut trial = model.allocate_cache(layout).await?;
    let mut clean = model.allocate_cache(layout).await?;
    fn lane(position: u32, tokens: &[U24]) -> [LaneStep<'_>; 1] {
        [LaneStep {
            lane: 0,
            position,
            tokens,
            blocks: &[0],
            prepared: None,
            prepared_prefix: None,
        }]
    }
    let tokens = |ids: &[u32]| ids.iter().copied().map(U24::new).collect::<Vec<_>>();
    let decode = async |cache: &mut Cache, position: u32, ids: &[u32]| -> Result<BTreeMap<String, Tensor>> {
        let tokens = tokens(ids);
        let lanes = lane(position, &tokens);
        let step = DecoderStep {
            lanes: &lanes,
            block_size: layout.block_size,
            max_seq_len: 16,
        };
        let mut tensors = BTreeMap::new();
        let observe = |point: ForwardPoint, t: &Tensor| {
            if matches!(point, ForwardPoint::State(..) | ForwardPoint::FinalNorm) {
                tensors.insert(point.to_string(), t.clone());
            }
        };
        let logits = clumsy_nn::no_grad(model.forward_batch(cache, &step, Logits::All, Some(observe))).await?;
        tensors.insert("logits".into(), logits);
        Ok(tensors)
    };
    let prefix = [1, 4, 8, 2];
    for cache in [&mut trial, &mut clean] {
        decode(cache, 0, &prefix).await?;
        cache.storage_mut().commit();
    }
    let proposed = [9, 7, 6, 4, 8];
    let kept = 3;
    let pos = prefix.len() as u32;
    let speculate = async |cache: &mut Cache| {
        let tokens = tokens(&proposed);
        let lanes = lane(pos, &tokens);
        let step = DecoderStep {
            lanes: &lanes,
            block_size: layout.block_size,
            max_seq_len: 16,
        };
        // The layer count selects the final normalized hidden state.
        clumsy_nn::no_grad(model.forward_speculative(cache, &step, &[0, model.config().decoder.num_hidden_layers]))
            .await
    };
    // A discarded block has no staged state left to keep.
    let discarded = speculate(&mut trial).await?;
    trial.storage_mut().rollback();
    assert!(trial.keep_rows(&discarded, kept).await.is_err());
    // A later forward restages the cache, whatever the earlier block still holds.
    let overtaken = speculate(&mut trial).await?;
    let block = speculate(&mut trial).await?;
    assert!(trial.keep_rows(&overtaken, kept).await.is_err());
    ensure!(block.logits.layout().dim(0) == proposed.len() && block.hidden[0].layout().dim(0) == proposed.len());
    assert!(trial.keep_rows(&block, 0).await.is_err());
    assert!(trial.keep_rows(&block, proposed.len() + 1).await.is_err());
    // Another cache never ran this forward.
    assert!(clean.keep_rows(&block, kept).await.is_err());
    trial.keep_rows(&block, kept).await?;
    trial.storage_mut().commit();
    // Publication ends the block's claim on the staged state.
    assert!(trial.keep_rows(&block, kept).await.is_err());
    for (row, &id) in proposed[..kept].iter().enumerate() {
        let single = decode(&mut clean, pos + row as u32, &[id]).await?;
        clean.storage_mut().commit();
        ensure!(
            to_le_bytes(&block.logits.narrow(0, row, 1)?).await? == to_le_bytes(&single["logits"]).await?,
            "speculative row {row} differs from its decode step"
        );
        ensure!(
            to_le_bytes(&block.hidden[1].narrow(0, row, 1)?).await?
                == to_le_bytes(&single["model.norm.output"]).await?,
            "final hidden state of speculative row {row} differs from its decode step"
        );
    }
    let actual = decode(&mut trial, pos + kept as u32, &[11]).await?;
    let gold = decode(&mut clean, pos + kept as u32, &[11]).await?;
    for name in [
        "logits",
        "state.0.conv_states.0",
        "state.0.recurrent_states.0",
        "state.1.keys",
        "state.1.values",
    ] {
        ensure!(
            to_le_bytes(&actual[name]).await? == to_le_bytes(&gold[name]).await?,
            "{name} differs after keeping {kept} rows"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=cuda and the selected model operation images"]
async fn cuda_qwen35_prefill_cached_reset_and_streaming() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    check(device, "cuda", 3e-5).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=hip and current CLUMSY_KERNEL_IMAGES"]
async fn hip_qwen35_prefill_cached_reset_and_streaming() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    check(device, "cuda", 1e-2).await
}

/// Resident execution and cache consistency, not a substitute for the HF
/// element-wise comparisons in `external_full_qwen35_checkpoint`.
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_QWEN_MODEL to the local BF16 Qwen3.5-0.8B checkpoint and CLUMSY_AUTO_TRANSFER=0"]
async fn external_qwen35_resident_cached_decode() -> Result<()> {
    use clumsy_transformer::chat::ChatTokenizer;

    let device = Device::from_env()?;
    ensure!(!clumsy_tensor::transfer::auto_transfer_enabled());
    let path = std::env::var("CLUMSY_QWEN_MODEL")?;
    let tokenizer = ChatTokenizer::load(&path)?;
    let tokens = tokenizer.encode("The capital of France is the city of")?;
    let held_out = tokenizer.encode(" Paris")?;
    ensure!(tokens.len() == 8 && held_out.len() == 1);
    let model = Model::load(path, device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    let mut session = model.session(tokens.len())?;
    let vocab = model.config().embedding.vocab_size;
    let mut snapshots = BTreeMap::<_, Tensor>::new();
    let labels = tokens[1..]
        .iter()
        .chain(&held_out)
        .copied()
        .map(Some)
        .collect::<Vec<_>>();
    for replay in [false, true] {
        let mut scores = Perplexity::default();
        for end in 5..=tokens.len() {
            let mut observed = BTreeMap::new();
            let start = session.len();
            let logits = session
                .forward_with_observed(&tokens[start..end], Logits::All, |name, tensor| {
                    if matches!(name, ForwardPoint::State(..)) {
                        observed.insert(name.to_string(), tensor.clone());
                    }
                })
                .await?;
            assert_eq!(session.len(), end);
            assert!(logits.layout().dims().eq([end - start, vocab]));
            assert_eq!(logits.dtype(), DType::BF16);
            assert_eq!(observed.len(), 2 * model.config().decoder.num_hidden_layers);
            let winners = extreme_index_on_owner(&logits, 1, Extremum::Max, true).await?;
            assert!(winners.device().same_device(&device.as_ref()));
            assert!(winners.layout().dims().eq([end - start, 1]));
            let winners = winners.to_device(&Device::Cpu).await?;
            observed.insert("logits".into(), logits);
            for (name, tensor) in observed {
                ensure!(tensor.device().same_device(&device.as_ref()), "{name} left {device:?}");
                let host = tensor
                    .to_device(&Device::Cpu)
                    .await?
                    .to_dtype(DType::F32)
                    .await?
                    .contiguous()
                    .await?;
                let key = (end, name);
                let name = &key.1;
                if replay {
                    let before = snapshots.remove(&key).context("unexpected replay state")?;
                    compare(&host, &before, 0., name).await?;
                    continue;
                }
                ensure!(
                    host.as_slice::<f32>()?.iter().any(|&x| x != 0.),
                    "empty {name} at {end}"
                );
                if name == "logits" {
                    scores.add(&host, &labels[start..end]).await?;
                    let values = host.as_slice::<f32>()?;
                    for (row, &winner) in values.chunks_exact(vocab).zip(winners.as_slice::<u32>()?.iter()) {
                        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        assert_eq!(row.iter().position(|&x| x == max), Some(winner as usize));
                    }
                } else {
                    let kv = name.ends_with(".keys") || name.ends_with(".values");
                    if kv {
                        assert_eq!(tensor.dtype(), DType::BF16);
                        assert_eq!(tensor.layout().dim(1), end);
                    }
                    if start != 0 {
                        let previous = &snapshots[&(start, name.clone())];
                        if kv {
                            let prefix = host.narrow(1, 0, start)?.contiguous().await?;
                            compare(&prefix, previous, 0., name).await?;
                        } else {
                            ensure!(
                                *host.as_slice::<f32>()? != *previous.as_slice::<f32>()?,
                                "stale {name} at {end}"
                            );
                        }
                    }
                }
                snapshots.insert(key, host);
            }
            let ids = winners.as_slice::<u32>()?;
            eprintln!("QWEN_RESIDENT {device:?} replay={replay} positions={start}..{end} greedy={ids:?}");
            if end == tokens.len() {
                assert_eq!(ids[0], held_out[0].get());
            }
        }
        if !replay {
            assert_eq!(scores.predictions(), tokens.len());
            eprintln!("QWEN_RESIDENT {device:?} ppl={:.6}", scores.value());
        }
        session.reset();
        assert!(session.is_empty());
    }
    Ok(())
}

/// The MTP head's attention history must make a block of input rows equal to
/// the same rows supplied one call at a time. Rows that drafts appended must
/// not reach a later call: once the target rejects those drafts, the head's
/// outputs equal the outputs of a cache that never held them.
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_QWEN_MODEL to a local HF checkpoint with mtp.* weights; select CPU or a native device"]
async fn external_qwen35_mtp_drafts_from_its_own_history() -> Result<()> {
    use clumsy_transformer::decoder::{
        CacheState,
        DecoderStep,
        LaneStep,
        TokenModel,
    };
    const DRAFTS: usize = 3;
    let model = Model::load(std::env::var("CLUMSY_QWEN_MODEL")?, Device::from_env()?)
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    ensure!(model.has_mtp(), "checkpoint has no MTP head");
    let layout = DecoderConfig {
        max_seq_len: 16,
        block_size: 16,
        ..Default::default()
    }
    .cache_layout()?;
    fn step<'a>(lanes: &'a [LaneStep<'a>]) -> DecoderStep<'a> {
        DecoderStep {
            lanes,
            block_size: 16,
            max_seq_len: 16,
        }
    }
    fn lane(position: usize, tokens: &[U24]) -> [LaneStep<'_>; 1] {
        [LaneStep {
            lane: 0,
            position: position as u32,
            tokens,
            blocks: &[0],
            prepared: None,
            prepared_prefix: None,
        }]
    }
    const UNOBSERVED: Option<fn(String, &Tensor)> = None;
    let prompt = [1u32, 4, 8, 2, 9, 7].map(U24::new);
    let mut whole = model.allocate_cache(layout).await?;
    let mut single = model.allocate_cache(layout).await?;
    let mut fresh = model.allocate_cache(layout).await?;
    let mut hidden = None;
    let mut next = 0;
    for cache in [&mut whole, &mut single, &mut fresh] {
        let mut normalized = None;
        let observe = |point: ForwardPoint, tensor: &Tensor| {
            if point == ForwardPoint::FinalNorm {
                normalized = Some(tensor.clone());
            }
        };
        let logits =
            clumsy_nn::no_grad(model.forward_batch(cache, &step(&lane(0, &prompt)), Logits::All, Some(observe)))
                .await?;
        cache.storage_mut().commit();
        next = extreme_index(&logits, 1, Extremum::Max, true)?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u32>()?[prompt.len() - 1];
        hidden = normalized;
    }
    let hidden = hidden.expect("final hidden state");
    // Row `p` pairs the token after position `p` with the hidden state at `p`.
    let mut shifted = prompt[1..].to_vec();
    shifted.push(U24::new(next));
    let drafts =
        clumsy_nn::no_grad(model.draft_mtp(&mut whole, &step(&lane(0, &shifted)), &hidden, DRAFTS, UNOBSERVED)).await?;
    ensure!(drafts.len() == DRAFTS);
    let last = shifted.len() - 1;
    for row in 0..last {
        clumsy_nn::no_grad(model.draft_mtp(
            &mut single,
            &step(&lane(row, &shifted[row..=row])),
            &hidden.narrow(0, row, 1)?,
            1,
            UNOBSERVED,
        ))
        .await?;
    }
    let stepped = clumsy_nn::no_grad(model.draft_mtp(
        &mut single,
        &step(&lane(last, &shifted[last..])),
        &hidden.narrow(0, last, 1)?,
        DRAFTS,
        UNOBSERVED,
    ))
    .await?;
    ensure!(
        stepped == drafts,
        "row-by-row drafts {stepped:?} differ from {drafts:?}"
    );
    // One draft appends no row, so `fresh` holds the prompt's rows and nothing after them.
    let first =
        clumsy_nn::no_grad(model.draft_mtp(&mut fresh, &step(&lane(0, &shifted)), &hidden, 1, UNOBSERVED)).await?;
    ensure!(first[0] == drafts[0]);
    // The target evaluates its own token and the drafts, then keeps only its own.
    let mut block: Vec<_> = drafts.iter().copied().map(U24::new).collect();
    block.insert(0, U24::new(next));
    let block = clumsy_nn::no_grad(model.forward_speculative(
        &mut whole,
        &step(&lane(prompt.len(), &block)),
        &[model.config().decoder.num_hidden_layers],
    ))
    .await?;
    whole.keep_rows(&block, 1).await?;
    whole.storage_mut().commit();
    let anchor = block.hidden[0].narrow(0, 0, 1)?;
    // The token the target chose instead replaces the first provisional row.
    let chosen = [U24::new(if drafts[0] == 5 { 6 } else { 5 })];
    let mut outcomes = Vec::new();
    for cache in [&mut whole, &mut fresh] {
        let mut tensors = Vec::new();
        let observe = |_: String, tensor: &Tensor| tensors.push(tensor.clone());
        let drafts = clumsy_nn::no_grad(model.draft_mtp(
            cache,
            &step(&lane(prompt.len(), &chosen)),
            &anchor,
            DRAFTS,
            Some(observe),
        ))
        .await?;
        let mut bytes = Vec::new();
        for tensor in &tensors {
            bytes.push(to_le_bytes(tensor).await?);
        }
        ensure!(
            bytes.len() == 2 * DRAFTS,
            "expected the head's state and logits for every draft"
        );
        outcomes.push((drafts, bytes));
    }
    ensure!(
        outcomes[0] == outcomes[1],
        "drafts after a rejection differ from a history that never held the rejected rows"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "full model: python clumsy-transformer/tests/fixture.py https://huggingface.co/Qwen/Qwen3.5-0.8B"]
async fn external_full_qwen35_checkpoint() -> Result<()> {
    let filter = std::env::var("RUST_LOG")
        .unwrap_or_else(|_| "warn,clumsy_nn=trace,qwen3_5=debug".into())
        .parse::<logforth::filter::RustLogFilter>()?;
    logforth::starter_log::builder()
        .dispatch(|dispatch| {
            dispatch
                .filter(filter)
                .append(logforth::append::Stderr::default().with_layout(logforth::layout::TextLayout::default()))
        })
        .try_apply()?;
    log::info!("full_qwen35_begin");
    let checkpoint = fixtures::fixture("Qwen/Qwen3.5-0.8B");
    let path = fixtures::fixture("references/qwen3_5");
    let device = Device::from_env()?;
    let tolerance = 3e-5;
    #[cfg(feature = "hip")]
    let tolerance = if matches!(device, Device::Hip(_)) {
        1e-2
    } else {
        tolerance
    };
    let reference: Reference = serde_json::from_slice(&std::fs::read(path.join("reference-bf16-cuda.json"))?)?;
    #[derive(Deserialize)]
    struct Prepared {
        checkpoint: PathBuf,
    }
    let prepared: Prepared = fixtures::json("references/qwen3_5/complete.json")?;
    ensure!(
        checkpoint.canonicalize()? == prepared.checkpoint,
        "checkpoint differs from the prepared Qwen fixture; use the original source or prepare a new fixture"
    );
    ensure!(
        reference.tokens.len() == 8 && reference.schedules.get("cached").map(Vec::as_slice) == Some(&[5, 1, 2]),
        "trained Qwen qualification requires eight prompt tokens and cached schedule [5, 1, 2]"
    );
    let mut expected = SourceArchive::open(path.join(&reference.tensor_file)).await?;
    ensure!(
        expected.tensors().contains_key("flash.cached.2.logits"),
        "trained Qwen fixture is missing the two-token Flash reference"
    );
    log::info!("full_qwen35_reference_ready");
    #[cfg(feature = "cuda")]
    let cuda = matches!(device, Device::Cuda(_));
    #[cfg(not(feature = "cuda"))]
    let cuda = false;
    // Dynamic providers such as WGPU use ordinary resident uploads, not
    // the pinned host cache exercised by the CPU, CUDA and HIP tests.
    let streamed = matches!(device, Device::Cpu) || device.as_ref().native_gpu().is_some();
    let placement = if streamed { "streamed" } else { "resident" };
    let profile = streamed.then_some(PlacementProfile {
        default_residency: Residency::Streamed,
        host_cache_bytes: 32 << 30,
        pin_host_cache: true,
        ..Default::default()
    });
    let model = Model::load_with_placement(&checkpoint, device.clone(), 5 << 30, profile.as_ref())
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    log::info!("full_qwen35_model_ready");
    let next = reference.next_tokens()?;
    // Report all schedules' scores even if the first layer already differs.
    let mut failures = 0;
    for schedule in ["fresh", "cached", "single"] {
        let mut session = model.session(reference.tokens.len())?;
        let mut offset = 0;
        let mut scores = Scores::default();
        for (step, &count) in reference.schedules[schedule].iter().enumerate() {
            let name = format!("{schedule}.{step}");
            let mut trace = Vec::new();
            log::info!("full_qwen35_forward_begin step={name} tokens={count}");
            let actual = session
                .forward_with_observed(
                    &reference.tokens[offset..offset + count],
                    Logits::All,
                    |point, tensor| {
                        log::debug!("full_qwen35_forward_stage step={name} stage={point}");
                        if matches!(point, ForwardPoint::State(..))
                            || (name == "fresh.0" && std::env::var_os("CLUMSY_MODEL_TRACE").is_some())
                        {
                            trace.push((point.to_string(), tensor.clone()));
                        }
                    },
                )
                .await?;
            if name == "fresh.0" && std::env::var_os("CLUMSY_MODEL_TRACE").is_some() {
                inspect_trace(&trace, &path, "cuda", tolerance).await?;
            }
            let target = expected.load_tensor(&format!("{name}.logits"), &Device::Cpu).await?;
            scores.add(&actual, &target, &next[offset..offset + count]).await?;
            // Compare the whole chunk to one independent PyTorch execution, not
            // whichever reference happens to be closer for an individual value.
            let (element_step, target) = if cuda && offset > 0 && count > 1 {
                let step = format!("flash.{name}");
                let logits = expected.load_tensor(&format!("{step}.logits"), &Device::Cpu).await?;
                (step, logits)
            } else {
                (name.clone(), target)
            };
            let states = trace.iter().filter(|(name, _)| name.starts_with("state."));
            assert_eq!(states.clone().count(), 2 * model.config().decoder.num_hidden_layers);
            for (point, tensor) in states {
                let suffix = point.strip_prefix("state.").unwrap();
                let target = expected
                    .load_tensor(&format!("{element_step}.layer{suffix}"), &Device::Cpu)
                    .await?;
                if let Err(error) = compare_hf(
                    &device,
                    tensor,
                    &target,
                    tolerance,
                    &format!(
                        "full Clumsy {device:?} vs HF {} {element_step} {point}",
                        reference.device
                    ),
                )
                .await
                {
                    failures += 1;
                    eprintln!("HF_MISMATCH {error}");
                }
            }
            if let Err(error) = compare_hf(
                &device,
                &actual,
                &target,
                tolerance,
                &format!(
                    "full Clumsy {device:?} vs HF {} {element_step} {placement} logits",
                    reference.device
                ),
            )
            .await
            {
                failures += 1;
                eprintln!("HF_MISMATCH {error}");
            }
            if streamed {
                assert_eq!(
                    model.placement().stats()?.resident_weight_bytes.values().sum::<u64>(),
                    0
                );
            } else {
                assert!(model.placement().is_resident_on(&device)?);
            }
            offset += count;
            log::info!("QWEN35_FULL_STEP {name} {placement} failures={failures}");
        }
        scores.finish(
            &device,
            schedule,
            reference.tokens.len(),
            cuda || matches!(device, Device::Cpu),
        )?;
        if cuda {
            let report = scores.divergence.report();
            ensure!(
                report.agreements == report.decided,
                "{schedule}: top token differs from stock HF on a decided row: {report}"
            );
        }
    }
    ensure!(failures == 0, "{failures} tensors failed the HF comparison");
    Ok(())
}

/// Reference written by `fixture_generators/qwen3_5_peft.py` beside the adapter
/// directory PEFT saved: the logits Transformers gives the tiny checkpoint for one
/// token sequence with that adapter applied by PEFT, and without it.
#[derive(Deserialize)]
struct PeftReference {
    #[serde(flatten)]
    reference: Reference,
    modules: usize,
}
/// An inference load with an adapter directory PEFT saved gives the logits PEFT gives
/// with it, in one forward and through the cached lane as a prefill followed by
/// single-token steps. The gates are those of [`compare_hf`] and [`Scores`]. PEFT's
/// logits without the adapter must miss the perplexity gate, so a load that ignored
/// the adapter cannot pass.
async fn check_peft(device: Device, backend: &str, tolerance: f32) -> Result<()> {
    let path = fixtures::fixture("qwen3_5_peft");
    let record = path.join(format!("reference-bf16-{backend}.json"));
    let PeftReference { reference, modules } = serde_json::from_slice(&std::fs::read(&record).map_err(|error| {
        anyhow::anyhow!(
            "{}: {error}; run clumsy-transformer/tests/fixture.py qwen3-5-peft first",
            record.display()
        )
    })?)?;
    let mut expected = SourceArchive::open(path.join(&reference.tensor_file)).await?;
    let unadapted = expected.load_tensor("plain.logits", &Device::Cpu).await?;
    let adapter = AdapterSource::resolve(path.join("adapter").to_string_lossy(), PretrainedOptions::default()).await?;
    ensure!(
        adapter.file().modules().len() == modules,
        "the adapter names {} modules; PEFT adapted {modules}",
        adapter.file().modules().len()
    );
    let mut model = AutoTransformerModel::load_with_options(
        fixture(),
        device.clone(),
        ModelLoadOptions {
            adapter: Some(adapter),
            lanes: Some(DecoderConfig {
                max_seq_len: reference.tokens.len() as u32,
                ..Default::default()
            }),
            kv_format: Some(KvFormat::Bf16),
            ..Default::default()
        },
    )
    .await?;
    let next = reference.next_tokens()?;
    for schedule in ["fresh", "cached"] {
        model.reset(0)?;
        let mut offset = 0;
        let mut scores = Scores::default();
        let mut ignored = Perplexity::default();
        for (step, &count) in reference.schedules[schedule].iter().enumerate() {
            let name = format!("{schedule}.{step}");
            let tokens = &reference.tokens[offset..offset + count];
            let actual = if schedule == "fresh" {
                clumsy_nn::no_grad(model.forward(tokens, Logits::All)).await?
            } else {
                model.append(&[LaneInput { lane: 0, tokens }], Logits::All).await?
            };
            let target = expected.load_tensor(&format!("{name}.logits"), &Device::Cpu).await?;
            let labels = &next[offset..offset + count];
            scores.add(&actual, &target, labels).await?;
            ignored.add(&unadapted.narrow(0, offset, count)?, labels).await?;
            compare_hf(
                &device,
                &actual,
                &target,
                tolerance,
                &format!("Clumsy {device:?} vs PEFT {} {name}", reference.device),
            )
            .await?;
            offset += count;
        }
        scores.finish(&device, schedule, reference.tokens.len(), true)?;
        let ratio = ignored.value() / scores.hf.value();
        println!("PEFT_PPL {device:?} {schedule}: without the adapter ratio={ratio:.6}");
        ensure!(
            (ratio - 1.).abs() > PPL_TOLERANCE,
            "{schedule}: PEFT's logits without the adapter are within {PPL_TOLERANCE} of its adapted perplexity"
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "PEFT references: python clumsy-transformer/tests/fixture.py qwen3-5-peft"]
async fn cpu_qwen35_adapter_saved_by_peft() -> Result<()> {
    check_peft(Device::Cpu, "cpu", 3e-5).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "PEFT references, CLUMSY_DEVICE=cuda and the selected model operation images"]
async fn cuda_qwen35_adapter_saved_by_peft() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    check_peft(device, "cuda", 3e-5).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "PEFT references, CLUMSY_DEVICE=hip and current CLUMSY_KERNEL_IMAGES"]
async fn hip_qwen35_adapter_saved_by_peft() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    check_peft(device, "cuda", 1e-2).await
}

/// Reference written by `fixture_generators/qwen3_5_mtp.py` beside the tiny
/// checkpoint it gave an MTP head: for each call, the hidden states the head
/// reads and the head's normalized output and logits for every draft.
#[derive(Deserialize)]
struct MtpReference {
    device: String,
    tensor_file: String,
    draft_count: usize,
    calls: Vec<MtpCall>,
}
#[derive(Deserialize)]
struct MtpCall {
    position: u32,
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
    drafts: Vec<u32>,
}
/// The MTP head gives the drafts PyTorch gives from the same rows: a prompt's
/// rows, one row after every draft was rejected and three rows after two
/// drafts were kept, on one cache, so later calls read the history earlier
/// ones wrote. Each call reads the reference's hidden states, which leaves the
/// head as the only thing compared. The gates are those of [`compare_hf`] and
/// of [`Scores`] on the reference's drafts, and the drafted tokens themselves.
async fn check_mtp(device: Device, backend: &str, tolerance: f32) -> Result<()> {
    use clumsy_transformer::decoder::{
        DecoderStep,
        LaneStep,
        TokenModel,
    };
    const MAX_SEQ_LEN: u32 = 16;
    let path = fixtures::fixture("qwen3_5_mtp");
    let record = path.join(format!("reference-bf16-{backend}.json"));
    let reference: MtpReference = serde_json::from_slice(&std::fs::read(&record).map_err(|error| {
        anyhow::anyhow!(
            "{}: {error}; run clumsy-transformer/tests/fixture.py qwen3-5-mtp first",
            record.display()
        )
    })?)?;
    let mut expected = SourceArchive::open(path.join(&reference.tensor_file)).await?;
    let model = Model::load(&path, device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    ensure!(model.has_mtp(), "the fixture checkpoint loaded without its MTP head");
    let layout = DecoderConfig {
        max_seq_len: MAX_SEQ_LEN,
        block_size: MAX_SEQ_LEN,
        ..Default::default()
    }
    .cache_layout()?;
    let mut cache = model.allocate_cache(layout).await?;
    let mut scores = Scores::default();
    for (index, call) in reference.calls.iter().enumerate() {
        ensure!(call.drafts.len() == reference.draft_count, "call {index}: draft count");
        let hidden = expected.load_tensor(&format!("call.{index}.hidden"), &device).await?;
        let lanes = [LaneStep {
            lane: 0,
            position: call.position,
            tokens: &call.tokens,
            blocks: &[0],
            prepared: None,
            prepared_prefix: None,
        }];
        let step = DecoderStep {
            lanes: &lanes,
            block_size: MAX_SEQ_LEN,
            max_seq_len: MAX_SEQ_LEN,
        };
        let mut observed = BTreeMap::new();
        let observe = |name: String, tensor: &Tensor| {
            observed.insert(name, tensor.clone());
        };
        let drafts =
            clumsy_nn::no_grad(model.draft_mtp(&mut cache, &step, &hidden, reference.draft_count, Some(observe)))
                .await?;
        for (draft, &token) in call.drafts.iter().enumerate() {
            for output in ["norm.output", "lm_head.output"] {
                let name = format!("mtp.{draft}.{output}");
                let actual = observed
                    .get(&name)
                    .ok_or_else(|| anyhow::anyhow!("call {index}: {name} was not observed"))?;
                let target = expected
                    .load_tensor(&format!("call.{index}.{name}"), &Device::Cpu)
                    .await?;
                if output == "lm_head.output" {
                    scores.add(actual, &target, &[U24::checked(token)]).await?;
                }
                compare_hf(
                    &device,
                    actual,
                    &target,
                    tolerance,
                    &format!("Clumsy {device:?} vs PyTorch {} call {index} {name}", reference.device),
                )
                .await?;
            }
        }
        ensure!(
            drafts == call.drafts,
            "call {index} drafted {drafts:?}, PyTorch {:?}",
            call.drafts
        );
    }
    scores.finish(&device, "drafts", reference.calls.len() * reference.draft_count, true)
}
#[clumsy_compute_macros::test]
#[ignore = "MTP references: python clumsy-transformer/tests/fixture.py qwen3-5-mtp"]
async fn cpu_qwen35_mtp_drafts_match_pytorch() -> Result<()> {
    check_mtp(Device::Cpu, "cpu", 3e-5).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "MTP references, CLUMSY_DEVICE=cuda and the selected model operation images"]
async fn cuda_qwen35_mtp_drafts_match_pytorch() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    check_mtp(device, "cuda", 3e-5).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "MTP references, CLUMSY_DEVICE=hip and current CLUMSY_KERNEL_IMAGES"]
async fn hip_qwen35_mtp_drafts_match_pytorch() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    check_mtp(device, "cuda", 1e-2).await
}

#[clumsy_compute_macros::test]
#[ignore = "generated Qwen3.5 MTP fixture"]
async fn fp8_verification_rejects_direct_blocks_and_generation_uses_single_steps() -> Result<()> {
    use clumsy_transformer::{
        DraftOptions,
        Drafter,
        decoder::{
            DecoderStep,
            LaneStep,
            TokenModel,
        },
    };
    let path = fixtures::fixture("qwen3_5_mtp");
    let device = Device::from_env()?;
    let model = Model::load(&path, device.clone()).await?;
    let tokens = [U24::new(1), U24::new(4)];
    for block_size in [1, 4] {
        let config = DecoderConfig {
            block_size,
            max_seq_len: 8,
            ..Default::default()
        };
        let mut cache = model
            .allocate_cache_with_format(config.cache_layout()?, KvFormat::Fp8)
            .await?;
        let lanes = [LaneStep {
            lane: 0,
            position: 1,
            tokens: &tokens,
            blocks: &[0, 1, 2],
            prepared: None,
            prepared_prefix: None,
        }];
        let step = DecoderStep {
            block_size,
            max_seq_len: 8,
            lanes: &lanes,
        };
        let error = model
            .forward_speculative(&mut cache, &step, &[])
            .await
            .err()
            .context("staged an FP8 block")?;
        ensure!(error.to_string().contains("independent row scales"), "{error:#}");

        let model = AutoTransformerModel::load_with_options(
            &path,
            device.clone(),
            ModelLoadOptions {
                kv_format: Some(KvFormat::Fp8),
                lanes: Some(config),
                drafting: DraftOptions {
                    drafter: Drafter::Mtp,
                    max_tokens: Some(2),
                },
                ..Default::default()
            },
        )
        .await?;
        let mut generator = model
            .without_eos_stops()
            .into_generator(NonZeroUsize::new(4).unwrap())?;
        generator.submit(Submission::new(tokens.to_vec(), 5))?;
        let mut emitted = 0;
        while !generator.is_idle() {
            let step = generator.step().await?;
            ensure!(step.failed.is_empty() && step.tokens.len() == 1);
            if emitted > 0 {
                ensure!(
                    step.processed_tokens == 1,
                    "FP8 evaluated proposals on {block_size}-token pages"
                );
            }
            emitted += 1;
        }
        ensure!(emitted == 5);
    }
    Ok(())
}

/// Greedy generation that drafts with the MTP head emits what generation
/// without the head emits, in a first request and in a continuation of its
/// retained context. The proposals come from a seeded head, so the model keeps
/// few of them; every round still evaluates them in one forward and keeps a
/// prefix of its rows. The history spans several pages.
async fn check_mtp_generation(device: Device, kv_format: Option<KvFormat>) -> Result<()> {
    use clumsy_transformer::decoder::{
        FinishReason,
        ResumeContext,
    };
    use clumsy_transformer::{
        DraftOptions,
        Drafter,
    };
    const DRAFTS: usize = 3;
    type Stream = Vec<(u32, Option<FinishReason>)>;
    /// The emitted tokens of each turn and, for every step after a turn's
    /// first token, the rows it evaluated.
    type Run = (Vec<Stream>, Vec<usize>);
    let path = fixtures::fixture("qwen3_5_mtp");
    ensure!(
        path.join("model.safetensors").is_file(),
        "{}: run clumsy-transformer/tests/fixture.py qwen3-5-mtp first",
        path.display()
    );
    let prompt = [1, 10, 17, 24, 31, 6].map(U24::new).to_vec();
    // With `base`, that checkpoint, which carries no head, takes the head from `path`.
    let run = async |drafter: Drafter,
                     eos: bool,
                     max_seq_len: u32,
                     limits: [u32; 2],
                     single_first: bool,
                     base: Option<&std::path::Path>|
           -> Result<Run> {
        let model = AutoTransformerModel::load_with_options(
            base.unwrap_or(&path),
            device.clone(),
            ModelLoadOptions {
                lanes: Some(DecoderConfig {
                    max_seq_len,
                    block_size: 4,
                    ..Default::default()
                }),
                kv_format,
                drafting: DraftOptions {
                    drafter,
                    max_tokens: Some(DRAFTS),
                },
                draft_model: base.map(|_| path.clone()),
                ..Default::default()
            },
        )
        .await?;
        let model = if eos { model } else { model.without_eos_stops() };
        let mut generator = model.into_generator(NonZeroUsize::new(4).unwrap())?;
        let mut turns = Vec::new();
        let mut rows = Vec::new();
        let mut context = None;
        let mut tokens = prompt.clone();
        for limit in limits {
            match context {
                None => {
                    let (request, retained) = generator.submit_retained(Submission::new(tokens.clone(), limit))?;
                    if single_first {
                        generator.single_steps(request)?;
                    }
                    context = Some(retained);
                }
                Some(context) => {
                    if single_first && !matches!(device, Device::Cpu) {
                        let stats = generator.replay_stats();
                        ensure!(stats.replays > 0, "first turn did not replay: {stats:?}");
                    }
                    let resumed = generator.resume_context(context, Submission::new(tokens.clone(), limit))?;
                    ensure!(
                        matches!(resumed, ResumeContext::Submitted(_)),
                        "context was not resumed: {resumed:?}"
                    );
                }
            }
            let mut turn = Stream::new();
            while !generator.is_idle() {
                let step = generator.step().await?;
                if !turn.is_empty() {
                    rows.push(step.processed_tokens);
                }
                turn.extend(step.tokens.iter().map(|token| (token.token.get(), token.finish)));
            }
            // The next turn continues past everything this one emitted.
            tokens.extend(turn.iter().map(|token| U24::new(token.0)));
            tokens.extend([5, 9].map(U24::new));
            turns.push(turn);
        }
        Ok((turns, rows))
    };
    let mut kept = 0;
    for (eos, max_seq_len, limits) in [
        (false, 64, [12, 9]),
        (false, 64, [1, 2]),
        (true, 64, [12, 9]),
        (false, 30, [12, 40]),
    ] {
        let (plain, single) = run(Drafter::None, eos, max_seq_len, limits, false, None).await?;
        let (drafted, rounds) = run(Drafter::Mtp, eos, max_seq_len, limits, false, None).await?;
        ensure!(
            drafted == plain,
            "eos {eos} context {max_seq_len} limits {limits:?}: drafted {drafted:?}, plain {plain:?}"
        );
        ensure!(
            single.iter().all(|&rows| rows == 1),
            "an ordinary step evaluated {single:?} rows"
        );
        if max_seq_len == 64 {
            // Away from the context limit every step after a turn's first
            // token is a full round, in the continued turn too.
            ensure!(
                rounds.iter().all(|&rows| rows == 1 + DRAFTS),
                "rounds evaluated {rounds:?} rows, expected {}",
                1 + DRAFTS
            );
        }
        ensure!(
            max_seq_len != 30
                || plain[1]
                    .last()
                    .is_some_and(|token| token.1 == Some(FinishReason::ContextLimit)),
            "the short context did not end the continued turn: {plain:?}"
        );
        let emitted = plain.iter().map(|turn| turn.len().saturating_sub(1)).sum::<usize>();
        kept += emitted - rounds.len();
        println!(
            "QWEN3_5_MTP_GENERATION eos={eos} context={max_seq_len} limits={limits:?} tokens={:?} rounds={}",
            plain.iter().map(Vec::len).collect::<Vec<_>>(),
            rounds.len()
        );
    }
    // The head drafts the same rounds when a checkpoint without one takes it
    // from a second file.
    let base = fixtures::fixture("qwen3_5");
    let own = run(Drafter::Mtp, false, 64, [12, 9], false, None).await?;
    let attached = run(Drafter::Auto, false, 64, [12, 9], false, Some(&base)).await?;
    ensure!(
        own == attached,
        "a head from a second file drafted {attached:?}, the checkpoint's own {own:?}"
    );
    // A single-step restriction belongs to the request, not the retained lane.
    let (continued, rows) = run(Drafter::Mtp, false, 64, [12, 9], true, None).await?;
    assert_eq!(continued, own.0);
    let (first, resumed) = rows.split_at(continued[0].len() - 1);
    assert!(first.iter().all(|&n| n == 1));
    assert!(
        !resumed.is_empty() && resumed.iter().all(|&n| n == 1 + DRAFTS),
        "{rows:?}"
    );
    println!("QWEN3_5_MTP_GENERATION_PASS device={device:?} kv={kv_format:?} kept_proposals={kept}");
    Ok(())
}
/// Next-token logits after `tokens` from one uncached forward.
async fn last_logits(path: &str, device: &Device, tokens: &[u32]) -> Result<Vec<f32>> {
    let tokens = tokens.iter().copied().map(U24::new).collect::<Vec<_>>();
    let model = clumsy_transformer::PretrainedSource::resolve(path, Default::default())
        .await?
        .load_model(
            device.clone(),
            ModelLoadOptions {
                lanes: Some(DecoderConfig {
                    max_seq_len: 512,
                    ..Default::default()
                }),
                drafting: clumsy_transformer::DraftOptions {
                    drafter: clumsy_transformer::Drafter::None,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .await?;
    let logits = clumsy_nn::no_grad(model.forward(&tokens, Logits::Last)).await?;
    let logits = logits.to_dtype(DType::F32).await?.to_device(&Device::Cpu).await?;
    Ok(logits.as_slice::<f32>()?.to_vec())
}
/// On a trained checkpoint the model keeps many of its drafter's proposals,
/// which the seeded fixtures cannot show: the rounds are fewer than the tokens,
/// and every prompt's greedy tokens with the drafter equal those without it up
/// to a token where the model scores two candidates within rounding of each
/// other. The drafter is the checkpoint's MTP head, or what
/// `CLUMSY_QWEN_DRAFT_MODEL` names: a DSpark draft model, or a checkpoint whose
/// head drafts for a model without one. Prints the decode rate after each
/// prompt's first token and the recordings each run made as measurements.
/// `CLUMSY_QWEN_PROMPTS` names a JSON object of token ID lists and
/// `CLUMSY_QWEN_DRAFTS` lists the proposal counts to run.
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_QWEN_MODEL to a local Qwen3.5 checkpoint with mtp.* weights, or CLUMSY_QWEN_DRAFT_MODEL to \
            a draft model for it; select CPU or a native device"]
async fn external_qwen35_drafted_generation_keeps_the_greedy_tokens() -> Result<()> {
    use clumsy_transformer::{
        DraftOptions,
        Drafter,
    };
    const TOKENS: u32 = 65;
    const REPEATS: usize = 3;
    let path = std::env::var("CLUMSY_QWEN_MODEL")?;
    // A DSpark draft model, or the head of a model that has none of its own, such as a GGUF import.
    let draft_model = std::env::var_os("CLUMSY_QWEN_DRAFT_MODEL").map(std::path::PathBuf::from);
    let kv_format = match std::env::var("CLUMSY_QWEN_KV") {
        Ok(format) => Some(format.parse::<KvFormat>()?),
        Err(_) => None,
    };
    let device = Device::from_env()?;
    let prompts: BTreeMap<String, Vec<u32>> = match std::env::var("CLUMSY_QWEN_PROMPTS") {
        Ok(file) => serde_json::from_slice(&std::fs::read(file)?)?,
        Err(_) => BTreeMap::from([("ids".to_owned(), vec![760, 6511, 314, 9338, 369])]),
    };
    // Proposals per round of each drafted run; unset runs the drafter's default once.
    let drafts = match std::env::var("CLUMSY_QWEN_DRAFTS") {
        Ok(list) => list
            .split(',')
            .map(|count| Ok(Some(count.trim().parse()?)))
            .collect::<Result<Vec<Option<usize>>>>()?,
        Err(_) => vec![None],
    };
    // Each prompt's tokens, its steps after the first token and its median rate after that token.
    let run = async |drafting: DraftOptions| -> Result<BTreeMap<String, (Vec<u32>, usize, f64)>> {
        let model = clumsy_transformer::PretrainedSource::resolve(&path, Default::default())
            .await?
            .load_model(
                device.clone(),
                ModelLoadOptions {
                    lanes: Some(DecoderConfig {
                        max_seq_len: 512,
                        ..Default::default()
                    }),
                    kv_format,
                    drafting,
                    draft_model: draft_model.clone().filter(|_| drafting.drafter != Drafter::None),
                    ..Default::default()
                },
            )
            .await?;
        let mut generator = model
            .without_eos_stops()
            .into_generator(NonZeroUsize::new(512).unwrap())?;
        let mut results = BTreeMap::new();
        // The first pass warms kernels and recordings.
        for repeat in 0..=REPEATS {
            for (name, prompt) in &prompts {
                generator.submit(Submission::new(prompt.iter().copied().map(U24::new).collect(), TOKENS))?;
                let mut tokens = Vec::new();
                let mut rounds = 0;
                let mut start = None;
                while !generator.is_idle() {
                    let step = generator.step().await?;
                    rounds += usize::from(!tokens.is_empty());
                    tokens.extend(step.tokens.iter().map(|token| token.token.get()));
                    start.get_or_insert_with(std::time::Instant::now);
                }
                let start = start.ok_or_else(|| anyhow::anyhow!("{name}: the request emitted no token"))?;
                let rate = f64::from(TOKENS - 1) / start.elapsed().as_secs_f64();
                let entry = results
                    .entry(name.clone())
                    .or_insert_with(|| (tokens.clone(), rounds, Vec::new()));
                ensure!(entry.0 == tokens, "{name}: tokens changed between repeats");
                if repeat > 0 {
                    entry.2.push(rate);
                }
            }
        }
        let replay = generator.replay_stats();
        println!(
            "QWEN3_5_DRAFTED_GENERATION drafter={:?} drafts={:?} captures={} replays={}",
            drafting.drafter, drafting.max_tokens, replay.captures, replay.replays
        );
        Ok(results
            .into_iter()
            .map(|(name, (tokens, rounds, mut rates))| {
                rates.sort_by(f64::total_cmp);
                (name, (tokens, rounds, rates[rates.len() / 2]))
            })
            .collect())
    };
    let plain = run(DraftOptions {
        drafter: Drafter::None,
        ..Default::default()
    })
    .await?;
    for (name, (tokens, rounds, rate)) in &plain {
        ensure!(
            *rounds == tokens.len() - 1,
            "{name}: an ordinary step emitted several tokens"
        );
        println!("QWEN3_5_DRAFTED_GENERATION prompt={name} drafts=0 rounds={rounds} rate={rate:.1}");
    }
    for max_tokens in drafts {
        // The draft model decides the drafter; without one it is the checkpoint's head.
        let drafted = run(DraftOptions {
            drafter: Drafter::Auto,
            max_tokens,
        })
        .await?;
        let max_tokens = max_tokens.map_or("default".to_owned(), |count| count.to_string());
        for (name, (tokens, rounds, rate)) in &drafted {
            let (expected, single, base) = &plain[name];
            println!(
                "QWEN3_5_DRAFTED_GENERATION prompt={name} drafts={max_tokens} rounds={rounds} tokens_per_round={:.2} \
                 rate={rate:.1} speedup={:.2}",
                (tokens.len() - 1) as f64 / *rounds as f64,
                rate / base
            );
            ensure!(rounds < single, "{name}: the model kept no proposal in {rounds} rounds");
            let Some(first) = tokens
                .iter()
                .zip(expected)
                .position(|(drafted, plain)| drafted != plain)
            else {
                continue;
            };
            // A round evaluates its rows in one forward, whose rounding differs
            // from a single step's. That may only decide between two tokens the
            // model scores within a few BF16 steps of each other, after which the
            // two streams are different valid continuations.
            let mut context = prompts[name].clone();
            context.extend_from_slice(&expected[..first]);
            let logits = last_logits(&path, &device, &context).await?;
            let (drafted, plain) = (logits[tokens[first] as usize], logits[expected[first] as usize]);
            let step = 2f32.powi(drafted.abs().max(plain.abs()).log2().floor() as i32 - 7);
            println!(
                "QWEN3_5_DRAFTED_GENERATION prompt={name} drafts={max_tokens} first_difference={first} \
                 logits={drafted}/{plain} bf16_step={step}"
            );
            ensure!(
                (drafted - plain).abs() <= 4. * step,
                "{name} with {max_tokens} drafts differs from single steps at token {first}, where the model \
                 scores the two tokens {drafted} and {plain}"
            );
        }
    }
    println!("QWEN3_5_DRAFTED_GENERATION_PASS device={device:?}");
    Ok(())
}
/// Drafting with the seeded DSpark draft model leaves the tiny model's greedy
/// tokens as single steps give them. Its random weights propose tokens the
/// model rarely keeps, so this covers attaching the draft model, the tapped
/// layer outputs, its context and query passes and the rounds that reject. The
/// long prompt exceeds the draft model's attention window and the rows one
/// lane holds before the drafter reads them. On a native device every step
/// after the prefill runs from a recording, with or without the draft model,
/// and a round runs two: the model's block and the draft pass.
async fn check_dspark_generation(device: Device, format: KvFormat) -> Result<()> {
    use clumsy_transformer::{
        DraftOptions,
        Drafter,
        decoder::{
            FinishReason,
            ReplayStats,
        },
    };
    const TOKENS: u32 = 24;
    let native = !matches!(device, Device::Cpu);
    let path = fixtures::fixture("qwen3_5").to_string_lossy().into_owned();
    let draft = fixtures::fixture("qwen3_5_dspark");
    ensure!(
        draft.join("model.safetensors").is_file(),
        "{}: run clumsy-transformer/tests/fixture.py qwen3-5-dspark first",
        draft.display()
    );
    // The tokens, the tokens each step emitted and the recordings made and launched.
    type Stream = Vec<(u32, Option<FinishReason>)>;
    let run = async |drafter: Drafter, prompt: &[u32]| -> Result<(Stream, Vec<usize>, ReplayStats)> {
        let model = clumsy_transformer::PretrainedSource::resolve(&path, Default::default())
            .await?
            .load_model(
                device.clone(),
                ModelLoadOptions {
                    lanes: Some(DecoderConfig {
                        max_seq_len: 128,
                        ..Default::default()
                    }),
                    kv_format: Some(format),
                    drafting: DraftOptions {
                        drafter,
                        max_tokens: Some(3),
                    },
                    draft_model: (drafter != Drafter::None).then(|| draft.clone()),
                    ..Default::default()
                },
            )
            .await?;
        let mut generator = model
            .without_eos_stops()
            .into_generator(NonZeroUsize::new(128).unwrap())?;
        generator.submit(Submission::new(prompt.iter().copied().map(U24::new).collect(), TOKENS))?;
        let (mut tokens, mut emitted) = (Vec::new(), Vec::new());
        while !generator.is_idle() {
            let step = generator.step().await?;
            emitted.push(step.tokens.len());
            tokens.extend(step.tokens.iter().map(|token| (token.token.get(), token.finish)));
        }
        Ok((tokens, emitted, generator.replay_stats()))
    };
    for length in [5, 80] {
        let prompt: Vec<u32> = (0..length).map(|index| 3 + (index * 7) % 29).collect();
        let (plain, steps, single) = run(Drafter::None, &prompt).await?;
        let (drafted, emitted, recorded) = run(Drafter::Dspark, &prompt).await?;
        let (steps, rounds) = (steps.len(), emitted.len());
        ensure!(
            plain.len() == TOKENS as usize && steps == plain.len() && rounds <= steps,
            "prompt of {length}: {steps} steps and {rounds} rounds for {} tokens",
            plain.len()
        );
        ensure!(
            drafted == plain,
            "prompt of {length}: drafted {drafted:?}, single steps {plain:?}"
        );
        // The prefill is eager. Every later step launches the model's
        // recording, and a round the draft pass's too: more launches of an
        // earlier recording than the model's block alone could make.
        let launches = |stats: ReplayStats| stats.captures + stats.replays;
        let after = |count: usize| if native { count as u64 - 1 } else { 0 };
        ensure!(
            launches(single) == after(steps)
                && launches(recorded) == 2 * after(rounds)
                && (!native || recorded.replays > after(rounds)),
            "prompt of {length}: {single:?} in {steps} steps and {recorded:?} in {rounds} rounds"
        );
        println!(
            "QWEN3_5_DSPARK_GENERATION prompt={length} steps={steps} rounds={rounds} emitted={emitted:?} \
             single={single:?} recorded={recorded:?}"
        );
    }
    // A drafter the load requires fails it when no draft model is named.
    let missing = clumsy_transformer::PretrainedSource::resolve(&path, Default::default())
        .await?
        .load_model(
            device.clone(),
            ModelLoadOptions {
                lanes: Some(Default::default()),
                drafting: DraftOptions {
                    drafter: Drafter::Dspark,
                    max_tokens: Some(3),
                },
                ..Default::default()
            },
        )
        .await;
    ensure!(missing.is_err(), "DSpark drafting loaded without a draft model");
    println!("QWEN3_5_DSPARK_GENERATION_PASS device={device:?} kv={format}");
    Ok(())
}
/// Fine-tuning the seeded DSpark draft model on the tiny model's own choices
/// lowers its loss on them, through a windowed query block, and the saved
/// draft model attaches to the model again.
#[clumsy_compute_macros::test]
#[ignore = "DSpark draft model: python clumsy-transformer/tests/fixture.py qwen3-5-dspark"]
async fn cpu_qwen35_dspark_training_lowers_the_loss() -> Result<()> {
    use clumsy_nn::{
        AdamW,
        AdamWConfig,
        VarBuilder,
        VarStore,
    };
    use clumsy_transformer::dspark::training::{
        Sequence,
        Trainer,
    };
    let device = Device::Cpu;
    let path = fixtures::fixture("qwen3_5");
    let draft = fixtures::fixture("qwen3_5_dspark");
    ensure!(
        draft.join("model.safetensors").is_file(),
        "{}: run clumsy-transformer/tests/fixture.py qwen3-5-dspark first",
        draft.display()
    );
    let model = Model::load(&path, device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    let trainer = Trainer::load(&draft, device.clone()).await?;
    let config = trainer.config().clone();
    let layers = config.taps();
    // The target's logits, embeddings and tapped layer outputs for `tokens`.
    let observed = async |tokens: &[u32]| -> Result<(Tensor, Tensor, Vec<Tensor>)> {
        let ids = tokens.iter().copied().map(U24::new).collect::<Vec<_>>();
        let (mut embedding, mut taps) = (None, vec![None; layers.len()]);
        let logits = model
            .session(ids.len())?
            .forward_with_observed(&ids, Logits::All, |point, tensor| {
                if point == ForwardPoint::Embedding {
                    embedding = Some(tensor.clone());
                } else if let ForwardPoint::LayerOutput(layer) = point
                    && let Some(index) = layers.iter().position(|&tap| tap == layer)
                {
                    taps[index] = Some(tensor.clone());
                }
            })
            .await?;
        Ok((
            logits,
            embedding.ok_or_else(|| anyhow::anyhow!("no embedding observed"))?,
            taps.into_iter()
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| anyhow::anyhow!("a tapped layer was not observed"))?,
        ))
    };
    let (_, mask, _) = observed(&[config.mask_token_id]).await?;
    let tokens: Vec<u32> = (0..40).map(|index| 3 + (index * 7) % 29).collect();
    let (logits, embeddings, taps) = observed(&tokens).await?;
    let choices = extreme_index(&logits, 1, Extremum::Max, true)?
        .to_device(&Device::Cpu)
        .await?;
    let sequence = Sequence {
        tokens,
        choices: choices.as_slice::<u32>()?.to_vec(),
        taps,
        embeddings,
    };
    // Every block ends past the draft model's window of 6 positions.
    let anchors = [8, 16, 24, 32];
    let mut optimizer = AdamW::new(
        trainer.parameters(),
        AdamWConfig {
            learning_rate: 1e-3,
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()).pp("optimizer"),
    )
    .await?;
    let mut losses = Vec::new();
    for _ in 0..12 {
        let (loss, agreement) = trainer
            .loss(&sequence, &mask, &anchors)
            .await?
            .ok_or_else(|| anyhow::anyhow!("no chosen token is in the draft vocabulary"))?;
        ensure!(agreement.blocks == anchors.len() && agreement.rows > 0);
        losses.push(loss.detach().to_dtype(DType::F32).await?.as_slice::<f32>()?[0]);
        optimizer
            .step(&backward(&loss, None, BackwardMode::Detached).await?)
            .await?;
    }
    let (first, last) = (losses[0], losses[losses.len() - 1]);
    ensure!(last.is_finite() && last < first, "the loss did not fall: {losses:?}");
    let saved = std::env::temp_dir().join(format!("clumsy-dspark-training-{}", std::process::id()));
    trainer.save(&saved).await?;
    let attached = clumsy_transformer::PretrainedSource::resolve(&path.to_string_lossy(), Default::default())
        .await?
        .load_model(
            device.clone(),
            ModelLoadOptions {
                lanes: Some(DecoderConfig {
                    max_seq_len: 64,
                    ..Default::default()
                }),
                kv_format: Some(KvFormat::Bf16),
                drafting: clumsy_transformer::DraftOptions {
                    drafter: clumsy_transformer::Drafter::Dspark,
                    max_tokens: Some(3),
                },
                draft_model: Some(saved.clone()),
                ..Default::default()
            },
        )
        .await;
    std::fs::remove_dir_all(&saved)?;
    attached?;
    println!("QWEN3_5_DSPARK_TRAINING_PASS loss={first}->{last}");
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "DSpark draft model: python clumsy-transformer/tests/fixture.py qwen3-5-dspark"]
async fn cpu_qwen35_dspark_generation_matches_single_steps() -> Result<()> {
    check_dspark_generation(Device::Cpu, KvFormat::Bf16).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "DSpark draft model, CLUMSY_DEVICE=cuda and the selected model operation images"]
async fn cuda_qwen35_dspark_generation_matches_single_steps() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    check_dspark_generation(device, KvFormat::Bf16).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "DSpark draft model, CLUMSY_DEVICE=hip and current CLUMSY_KERNEL_IMAGES"]
async fn hip_qwen35_dspark_generation_matches_single_steps() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    check_dspark_generation(device, KvFormat::Bf16).await
}
#[clumsy_compute_macros::test]
#[ignore = "Qwen3.5 MTP and DSpark fixtures; select CPU or a native CLUMSY_DEVICE"]
async fn turboquant_drafters_match_ordinary_greedy_decoding() -> Result<()> {
    let device = Device::from_env()?;
    let format = KvFormat::TurboQuant { k: 6, v: 4 };
    check_dspark_generation(device.clone(), format).await?;
    check_mtp_generation(device, Some(format)).await
}
#[clumsy_compute_macros::test]
#[ignore = "MTP checkpoint: python clumsy-transformer/tests/fixture.py qwen3-5-mtp"]
async fn cpu_qwen35_mtp_generation_matches_single_steps() -> Result<()> {
    check_mtp_generation(Device::Cpu, Some(KvFormat::Bf16)).await?;
    check_mtp_generation(Device::Cpu, None).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "MTP checkpoint, CLUMSY_DEVICE=cuda and the selected model operation images"]
async fn cuda_qwen35_mtp_generation_matches_single_steps() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    check_mtp_generation(device.clone(), Some(KvFormat::Bf16)).await?;
    check_mtp_generation(device, None).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "MTP checkpoint, CLUMSY_DEVICE=hip and current CLUMSY_KERNEL_IMAGES"]
async fn hip_qwen35_mtp_generation_matches_single_steps() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    check_mtp_generation(device.clone(), Some(KvFormat::Bf16)).await?;
    check_mtp_generation(device, None).await
}

/// Squared distance of `ours` from the rows of `other`.
async fn squared_distance(ours: &[f32], other: &Tensor) -> Result<f64> {
    let other = other
        .to_dtype(DType::F32)
        .await?
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?;
    let other = other.as_slice::<f32>()?;
    Ok(ours
        .iter()
        .zip(other.iter())
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum())
}
/// A checkpoint whose `rope_parameters` select YaRN gives PyTorch's logits for a
/// prompt that runs past the positions it names as trained, in one forward and
/// in a prefill followed by single-token steps. The tiny model's perplexity
/// hardly notices the scaling, so the logits must also lie several times nearer
/// to the scaled reference than to the unscaled checkpoint's.
async fn check_yarn(fixture: &str, device: Device, backend: &str, tolerance: f32, gguf: Option<&str>) -> Result<()> {
    let path = fixtures::fixture(fixture);
    let record = path.join(format!("reference-bf16-{backend}.json"));
    let reference: Reference = serde_json::from_slice(&std::fs::read(&record).map_err(|error| {
        anyhow::anyhow!(
            "{}: {error}; generate the matching YaRN fixture first",
            record.display()
        )
    })?)?;
    let mut expected = SourceArchive::open(path.join(&reference.tensor_file)).await?;
    let unscaled = expected.load_tensor("plain.logits", &Device::Cpu).await?;
    let options = ModelLoadOptions {
        lanes: Some(DecoderConfig {
            max_seq_len: reference.tokens.len() as u32,
            ..Default::default()
        }),
        kv_format: Some(KvFormat::Bf16),
        ..Default::default()
    };
    let mut model = match gguf {
        Some(file) => {
            clumsy_transformer::PretrainedSource::resolve(file, Default::default())
                .await?
                .load_model(device.clone(), options)
                .await?
        }
        None => AutoTransformerModel::load_with_options(&path, device.clone(), options).await?,
    };
    let next = reference.next_tokens()?;
    for schedule in ["fresh", "cached"] {
        model.reset(0)?;
        let (mut offset, mut scores) = (0, Scores::default());
        let (mut near, mut far) = (0f64, 0f64);
        for (step, &count) in reference.schedules[schedule].iter().enumerate() {
            let name = format!("{schedule}.{step}");
            let tokens = &reference.tokens[offset..offset + count];
            let actual = if schedule == "fresh" {
                clumsy_nn::no_grad(model.forward(tokens, Logits::All)).await?
            } else {
                model.append(&[LaneInput { lane: 0, tokens }], Logits::All).await?
            };
            let target = expected.load_tensor(&format!("{name}.logits"), &Device::Cpu).await?;
            scores.add(&actual, &target, &next[offset..offset + count]).await?;
            let ours = actual
                .to_dtype(DType::F32)
                .await?
                .to_device(&Device::Cpu)
                .await?
                .contiguous()
                .await?;
            let ours = ours.as_slice::<f32>()?;
            near += squared_distance(&ours, &target).await?;
            far += squared_distance(&ours, &unscaled.narrow(0, offset, count)?).await?;
            compare_hf(
                &device,
                &actual,
                &target,
                tolerance,
                &format!("Clumsy {device:?} vs HF {} YaRN {name}", reference.device),
            )
            .await?;
            offset += count;
        }
        scores.finish(&device, schedule, reference.tokens.len(), true)?;
        let (near, far) = (near.sqrt(), far.sqrt());
        println!("YARN_DISTANCE {device:?} {schedule}: scaled={near:.6} unscaled={far:.6}");
        ensure!(
            4. * near < far,
            "{schedule}: the logits are {near} from the scaled reference and {far} from the unscaled one"
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "YaRN references: python clumsy-transformer/tests/fixture.py qwen3-5-yarn"]
async fn cpu_qwen35_yarn_logits_match_transformers() -> Result<()> {
    check_yarn("qwen3_5_yarn", Device::Cpu, "cpu", 3e-5, None).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "YaRN references, CLUMSY_DEVICE=cuda and the selected model operation images"]
async fn cuda_qwen35_yarn_logits_match_transformers() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    check_yarn("qwen3_5_yarn", device, "cuda", 3e-5, None).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "YaRN references, CLUMSY_DEVICE=hip and current CLUMSY_KERNEL_IMAGES"]
async fn hip_qwen35_yarn_logits_match_transformers() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    check_yarn("qwen3_5_yarn", device, "cuda", 1e-2, None).await
}
/// The same checkpoint as a GGUF whose `qwen35.rope.scaling.*` fields
/// llama.cpp's converter wrote.
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "YaRN references and CLUMSY_QWEN_YARN_GGUF from fixture_generators/qwen3_5_yarn_gguf.py"]
async fn cpu_qwen35_yarn_gguf_logits_match_transformers() -> Result<()> {
    check_yarn(
        "qwen3_5_yarn",
        Device::Cpu,
        "cpu",
        3e-5,
        Some(&std::env::var("CLUMSY_QWEN_YARN_GGUF")?),
    )
    .await
}

#[clumsy_compute_macros::test]
#[ignore = "SmolLM3 mixed RoPE/NoPE reference: tests/fixture.py smollm3-yarn"]
async fn smollm3_yarn_logits_match_transformers() -> Result<()> {
    text_yarn_fixture("smollm3_yarn").await
}

#[clumsy_compute_macros::test]
#[ignore = "Gemma 4 per-kind rotary references: tests/fixture.py gemma4-yarn"]
async fn gemma4_yarn_logits_match_transformers() -> Result<()> {
    for fixture in ["gemma4_yarn_sliding_attention", "gemma4_yarn_full_attention"] {
        text_yarn_fixture(fixture).await?;
    }
    Ok(())
}

async fn text_yarn_fixture(fixture: &str) -> Result<()> {
    let device = Device::from_env()?;
    let backend = match device {
        Device::Cpu => "cpu",
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => "cuda",
        _ => anyhow::bail!("this check needs CPU or CUDA"),
    };
    check_yarn(fixture, device, backend, 3e-5, None).await
}
