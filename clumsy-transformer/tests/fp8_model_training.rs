//! Full-model FP8 gradients and dense canonical parameter updates.

use anyhow::Context;
use clumsy_compute::encoding::{
    QuantizedFormat,
    ScaledF8E4M3FN,
    ScaledF8E5M2,
};
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    AdamWOptions,
    DType,
    Device,
    Fp8Scale,
    MasterWeights,
    MomentFormat,
    MomentPolicy,
    Result,
    Role,
    StepSchedules,
    Tensor,
    U24,
    VarBuilder,
    VarStore,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_transformer::TransformerModel;
use clumsy_transformer::decoder::{
    DecoderConfig,
    DecoderStep,
    KvFormat,
    LaneStep,
    TokenModel,
};
use clumsy_transformer::smollm::smollm3::{
    Config,
    ForwardPoint,
    Model,
};
use clumsy_transformer::{
    Logits,
    causal_lm_loss,
};
use serde::Deserialize;
use std::collections::{
    BTreeMap,
    BTreeSet,
};
mod support;
use std::rc::Rc;

#[derive(Clone, Copy, Debug)]
enum Format {
    E4,
    E5,
}
impl Format {
    fn kind(self) -> QuantizedFormat {
        match self {
            Self::E4 => QuantizedFormat::ScaledF8E4M3FN,
            Self::E5 => QuantizedFormat::ScaledF8E5M2,
        }
    }
    async fn encode(self, value: &Tensor) -> Result<Tensor> {
        match self {
            Self::E4 => clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(value, Fp8Scale::AbsMax).await,
            Self::E5 => clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(value, Fp8Scale::AbsMax).await,
        }
    }
}

#[derive(Deserialize)]
struct Reference {
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
    #[serde(deserialize_with = "support::tokens")]
    labels: Vec<U24>,
    parameters: Box<[Rc<str>]>,
}

type Parameters = BTreeMap<Rc<str>, Tensor>;
type Bytes = BTreeMap<Rc<str>, Vec<u8>>;

async fn bytes(value: &Tensor) -> Result<Vec<u8>> {
    if value.quantization().is_some() {
        clumsy_tensor::quantized::encoded_bytes(&value.detach()).await
    } else {
        to_le_bytes(value).await
    }
}

async fn unchanged(parameters: &Parameters, expected: &Bytes) -> Result<()> {
    for (name, parameter) in parameters {
        assert_eq!(
            bytes(parameter).await?,
            expected[name],
            "parameter bytes changed: {name}"
        );
    }
    Ok(())
}

async fn values(value: &Tensor) -> Result<Vec<f32>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .as_slice::<f32>()?
        .to_vec())
}

mod fixtures;

async fn model(device: &Device, format: Format, reference: &Reference) -> Result<(Model, Parameters, Bytes)> {
    let config = Config::from_json(fixtures::json("smollm3/config.json")?)?;
    assert_eq!(
        (
            config.decoder.num_hidden_layers,
            config.decoder.hidden_size,
            config.mlp.intermediate_size.get()
        ),
        (4, 16, 24)
    );
    assert!(config.decoder.tie_word_embeddings);
    let projections = (0..config.decoder.num_hidden_layers)
        .flat_map(|layer| {
            [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ]
            .map(|name| Rc::<str>::from(format!("model.layers.{layer}.{name}.weight")))
        })
        .collect::<BTreeSet<_>>();
    let mut source = fixtures::archive("smollm3/model.safetensors")?;
    let names = source.tensors().keys().cloned().collect::<BTreeSet<_>>();
    assert_eq!(names, reference.parameters.iter().cloned().collect::<BTreeSet<_>>());
    assert_eq!((names.len(), projections.len()), (38, 28));
    assert!(projections.is_subset(&names));
    let mut parameters = Parameters::new();
    let mut initial = Bytes::new();
    let mut encoded = 0;
    for name in names {
        let value = source.load_tensor(&name, device).await?;
        assert_eq!(value.dtype(), DType::BF16, "fixture dtype: {name}");
        let (value, gradient_dtype) = if projections.contains(&name) {
            let value = format.encode(&value).await?;
            let gradient_dtype = if encoded % 2 == 0 { DType::BF16 } else { DType::F32 };
            encoded += 1;
            (value.with_dequant_dtype(DType::BF16)?, gradient_dtype)
        } else {
            (value, DType::BF16)
        };
        // Track the final representation itself. No dense parameter master or
        // quantization graph is retained for these encoded projection leaves.
        let value = value.with_grad_dtype(gradient_dtype)?;
        assert_eq!(value.dtype(), DType::BF16);
        assert!(value.requires_grad(), "untracked original parameter: {name}");
        initial.insert(name.clone(), bytes(&value).await?);
        parameters.insert(name, value);
    }
    assert_eq!(encoded, 28);
    assert_eq!(
        parameters
            .values()
            .filter(|p| p.gradient_spec().unwrap().dtype() == DType::F32)
            .count(),
        14
    );
    assert!(!parameters["model.embed_tokens.weight"].quantization().is_some());
    assert!(!parameters["model.norm.weight"].quantization().is_some());
    // BTreeMap is a read-only Backend. Builder lookup must keep the original
    // tracked identities, including the embedding shared by the output head.
    let variables =
        VarBuilder::new(parameters.clone(), DType::BF16, device.clone()).with_fp8_compute(Fp8Scale::AbsMax)?;
    let model = Model::from_variables(config, variables)
        .await?
        .with_kv_format(KvFormat::Fp8);
    assert_eq!(model.kv_format(), KvFormat::Fp8);
    Ok((model, parameters, initial))
}

async fn run(device: &Device) -> Result<()> {
    let reference: Reference = fixtures::json("smollm3/training.json")?;
    assert_eq!(reference.tokens.len(), 6);
    assert_eq!(reference.labels.len(), reference.tokens.len());
    let other_tokens = reference.tokens.iter().rev().copied().collect::<Vec<_>>();
    let other_labels = reference
        .labels
        .iter()
        .zip(&other_tokens)
        .map(|(label, token)| if label.get() == U24::MAX { *label } else { *token })
        .collect::<Vec<_>>();
    for format in [Format::E4, Format::E5] {
        let (model, parameters, initial) = model(device, format, &reference).await?;
        let first = model.sft_loss(&reference.tokens, &reference.labels).await?;
        let second = model.sft_loss(&other_tokens, &other_labels).await?;
        // Each forward's private FP8 KV cache is already out of scope. Retain
        // two tapes, release the model, and consume the tapes in reverse order.
        drop(model);
        unchanged(&parameters, &initial).await?;
        let mut later_gradients = BTreeMap::<Rc<str>, Vec<f32>>::new();
        for (pass, loss) in [(1, second), (0, first)] {
            assert!(loss.requires_grad(), "{format:?} pass {pass}: detached loss");
            assert_eq!(loss.dtype(), DType::F32);
            assert_eq!(loss.numel(), 1);
            let loss_value = values(&loss).await?[0];
            assert!(
                loss_value.is_finite() && loss_value > 0.,
                "{format:?} pass {pass}: invalid loss {loss_value}"
            );
            let gradients = backward(&loss, None, BackwardMode::Detached).await?;
            drop(loss);
            let mut changed_projection = false;
            let mut minimum_peak = f32::INFINITY;
            for (name, parameter) in &parameters {
                let gradient = gradients
                    .get(parameter)?
                    .with_context(|| format!("{format:?} pass {pass}: missing original parameter gradient {name}"))?;
                assert!(
                    gradient.quantization().is_none(),
                    "{name}: logical gradient must be dense"
                );
                assert_eq!(
                    gradient.dtype(),
                    parameter.gradient_spec().unwrap().dtype(),
                    "{name}: gradient dtype"
                );
                assert!(
                    gradient.layout().dims().eq(parameter.layout().dims()),
                    "{name}: gradient shape"
                );
                assert!(
                    gradient.device().same_device(&parameter.device()),
                    "{name}: gradient owner"
                );
                let actual = values(gradient).await?;
                assert!(
                    actual.iter().all(|v| v.is_finite()),
                    "{format:?} pass {pass}: nonfinite gradient {name}"
                );
                let peak = actual.iter().copied().map(f32::abs).fold(0f32, f32::max);
                assert!(
                    peak > 1e-9,
                    "{format:?} pass {pass}: missing gradient signal {name}, peak={peak:e}"
                );
                minimum_peak = minimum_peak.min(peak);
                if pass == 1 {
                    later_gradients.insert(name.clone(), actual);
                } else if parameter.quantization().is_some() {
                    changed_projection |= actual
                        .iter()
                        .zip(&later_gradients[name])
                        .any(|(a, b)| (a - b).abs() > 1e-8);
                }
            }
            if pass == 0 {
                assert!(
                    changed_projection,
                    "{format:?}: distinct sequences reused the same projection gradients"
                );
            }
            unchanged(&parameters, &initial).await?;
            println!(
                "FP8_MODEL_BACKWARD {device:?} {format:?} pass={pass}: parameters=38 encoded=28 loss={loss_value} minimum_gradient_peak={minimum_peak:e}"
            );
        }
    }
    Ok(())
}

async fn checked_training_forward(
    model: &Model,
    store: &VarStore,
    format: Format,
    reference: &Reference,
) -> Result<(f32, Vec<f32>)> {
    clumsy_nn::no_grad(async {
        let count = u32::try_from(reference.tokens.len())?;
        let lanes = [LaneStep {
            lane: 0,
            position: 0,
            tokens: &reference.tokens,
            blocks: &[0],
            prepared: None,
            prepared_prefix: None,
        }];
        let step = DecoderStep {
            block_size: count,
            max_seq_len: count,
            lanes: &lanes,
        };
        let mut cache = model
            .allocate_cache(
                DecoderConfig {
                    lane_count: 1,
                    max_seq_len: count,
                    block_size: count,
                    ..Default::default()
                }
                .cache_layout()?,
            )
            .await?;
        let mut normalized = None::<Tensor>;
        let logits = model
            .forward_batch(
                &mut cache,
                &step,
                Logits::All,
                Some(|point, value: &Tensor| {
                    if matches!(point, ForwardPoint::FinalNorm) {
                        normalized = Some(value.clone());
                    }
                }),
            )
            .await?;
        drop(cache);
        let normalized = normalized.context("missing final-norm observation")?;
        let head = format.encode(&store.get("model.embed_tokens.weight")?.detach()).await?;
        let expected =
            clumsy_tensor::operation::linalg::scaled_mm(&normalized, &head.permute(&[1, 0])?, Fp8Scale::AbsMax).await?;
        let actual = values(&logits).await?;
        assert_eq!(
            actual,
            values(&expected).await?,
            "{format:?}: tied head must encode the current canonical weight"
        );

        // A fresh model over independent current-value copies cannot reuse a
        // temporary encoded weight retained by an earlier training forward.
        let mut copied = Parameters::new();
        for name in &reference.parameters {
            let original = store.get(name)?;
            let copy = original.detach().copy().await?;
            assert!(!copy.shares_storage(&original), "reference must copy {name}");
            copied.insert(name.clone(), copy);
        }
        let variables = VarBuilder::new(copied, DType::BF16, model.device().clone()).with_fp8_training(
            format.kind(),
            Fp8Scale::AbsMax,
            Fp8Scale::AbsMax,
        )?;
        let fresh = Model::from_variables(model.config().clone(), variables)
            .await?
            .with_kv_format(KvFormat::Fp8);
        let reference_logits = fresh.forward(&reference.tokens, Logits::All).await?;
        assert_eq!(
            actual,
            values(&reference_logits).await?,
            "{format:?}: retained model used stale parameter values"
        );
        let loss = values(&causal_lm_loss(&logits, &reference.labels).await?).await?[0];
        assert!(
            loss.is_finite() && loss > 0.,
            "{format:?}: invalid evaluation loss {loss}"
        );
        Ok((loss, actual))
    })
    .await
}

async fn train(device: &Device) -> Result<()> {
    let reference: Reference = fixtures::json("smollm3/training.json")?;
    for format in [Format::E4, Format::E5] {
        let config = Config::from_json(fixtures::json("smollm3/config.json")?)?;
        assert_eq!((config.decoder.num_hidden_layers, config.decoder.hidden_size), (4, 16));
        assert!(config.decoder.tie_word_embeddings);
        let source = fixtures::archive("smollm3/model.safetensors")?;
        let (variables, store) = VarBuilder::from_archive_for_training(source, DType::BF16, device.clone())?;
        let variables = variables.with_fp8_training(format.kind(), Fp8Scale::AbsMax, Fp8Scale::AbsMax)?;
        let model = Model::from_variables(config, variables)
            .await?
            .with_kv_format(KvFormat::Fp8);
        assert_eq!(store.parameters().len(), 38);
        assert_eq!(store.len(), 38);
        assert!(
            !store.contains("lm_head.weight")?,
            "the output head must share the embedding parameter"
        );
        let mut originals = Parameters::new();
        for name in &reference.parameters {
            let parameter = store.get(name)?;
            assert!(
                parameter.quantization().is_none(),
                "canonical parameter must remain dense: {name}"
            );
            assert_eq!(parameter.dtype(), DType::BF16);
            assert_eq!(parameter.gradient_spec().unwrap().dtype(), DType::BF16);
            assert!(
                parameter.id().is_some(),
                "canonical parameter must remain tracked: {name}"
            );
            originals.insert(name.clone(), parameter);
        }
        let state = VarStore::new();
        let mut optimizer = AdamW::new_with_options(
            store.parameters(),
            AdamWConfig {
                learning_rate: 0.01f32,
                weight_decay: 0.,
                ..Default::default()
            },
            StepSchedules::default(),
            AdamWOptions {
                moments: MomentPolicy::Dense,
                master_weights: MasterWeights::Parameter,
            },
            VarBuilder::from_store(state.clone(), DType::F32, device.clone()).pp("optimizer"),
        )
        .await?;
        assert_eq!(state.len(), 76);
        assert!(state.parameters().is_empty());
        let (initial_loss, mut old_logits) = checked_training_forward(&model, &store, format, &reference).await?;
        let mut final_loss = initial_loss;
        for step in 1..=2 {
            let mut before = Bytes::new();
            for (name, parameter) in &originals {
                before.insert(name.clone(), bytes(parameter).await?);
            }
            let loss = model.sft_loss(&reference.tokens, &reference.labels).await?;
            assert!(loss.requires_grad());
            let loss_value = values(&loss).await?[0];
            assert!(
                loss_value.is_finite() && loss_value > 0.,
                "{format:?} step {step}: invalid loss {loss_value}"
            );
            let gradients = backward(&loss, None, BackwardMode::Detached).await?;
            drop(loss);
            for (name, parameter) in &originals {
                let gradient = gradients
                    .get(parameter)?
                    .with_context(|| format!("{format:?} step {step}: missing gradient {name}"))?;
                assert_eq!(gradient.dtype(), DType::BF16, "{name}: optimizer cotangent");
                assert!(
                    gradient.layout().dims().eq(parameter.layout().dims()),
                    "{name}: gradient shape"
                );
                assert!(
                    gradient.device().same_device(&device.as_ref()),
                    "{name}: gradient owner"
                );
                let actual = values(gradient).await?;
                assert!(
                    actual.iter().all(|v| v.is_finite()),
                    "{format:?} step {step}: nonfinite gradient {name}"
                );
                let peak = actual.iter().copied().map(f32::abs).fold(0f32, f32::max);
                assert!(
                    peak > 1e-9,
                    "{format:?} step {step}: missing gradient signal {name}, peak={peak:e}"
                );
            }
            unchanged(&originals, &before).await?;
            assert_eq!(optimizer.step(&gradients).await?, originals.len());
            drop(gradients);
            assert_eq!(optimizer.step_count()?, step);
            assert_eq!(store.parameters().len(), originals.len());
            assert_eq!(store.len(), originals.len());
            for (name, original) in &originals {
                let parameter = store.get(name)?;
                assert!(
                    parameter.quantization().is_none(),
                    "{name}: encoded storage replaced the canonical parameter"
                );
                assert_eq!(parameter.dtype(), DType::BF16);
                assert_eq!(
                    parameter.id(),
                    original.id(),
                    "{name}: optimizer replaced the canonical leaf"
                );
                assert!(
                    parameter.shares_storage(original),
                    "{name}: optimizer replaced canonical storage"
                );
                assert_ne!(
                    bytes(&parameter).await?,
                    before[name],
                    "{format:?} step {step}: parameter did not update {name}"
                );
                assert_eq!(optimizer.parameter_update_count(name)?, step);
                assert!(
                    optimizer.master_weight(name)?.is_none(),
                    "{name}: unexpected auxiliary master"
                );
                assert_eq!(optimizer.moment_format(name)?, &MomentFormat::Dense);
                let (first, second) = optimizer.moments(name)?;
                for moment in [first, second] {
                    assert_eq!(moment.dtype(), DType::F32);
                    assert!(
                        moment.layout().dims().eq(parameter.layout().dims()),
                        "{name}: moment shape"
                    );
                    assert!(moment.device().same_device(&device.as_ref()), "{name}: moment owner");
                    assert!(
                        values(moment).await?.iter().all(|v| v.is_finite()),
                        "{name}: nonfinite moment"
                    );
                }
            }
            for info in state.info() {
                assert_eq!(info.role, Role::Buffer);
                let buffer = state.get(&info.name)?;
                assert!(!buffer.requires_grad());
                assert!(
                    buffer.device().same_device(&device.as_ref()),
                    "optimizer state moved owner: {}",
                    info.name
                );
            }
            let (updated_loss, logits) = checked_training_forward(&model, &store, format, &reference).await?;
            assert_ne!(
                logits, old_logits,
                "{format:?} step {step}: forward ignored parameter updates"
            );
            old_logits = logits;
            final_loss = updated_loss;
            println!(
                "FP8_MODEL_TRAINING {device:?} {format:?} step={step}: updated=38 loss={loss_value} next_loss={updated_loss}"
            );
        }
        assert!(
            final_loss < initial_loss,
            "{format:?}: two-step loss did not decrease: {initial_loss} -> {final_loss}"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn cpu_fp8_model_first_order_gradients() -> Result<()> {
    run(&Device::Cpu).await
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn cpu_fp8_model_training_updates_dense_parameters() -> Result<()> {
    train(&Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=cuda on SM89+ and CLUMSY_KERNEL_IMAGES with current full-model CUDA artifacts"]
async fn cuda_fp8_model_first_order_gradients() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(&device, Device::Cuda(_)), "select CUDA with CLUMSY_DEVICE");
    run(&device).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=cuda on SM89+ and CLUMSY_KERNEL_IMAGES with current full-model CUDA artifacts"]
async fn cuda_fp8_model_training_updates_dense_parameters() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(&device, Device::Cuda(_)), "select CUDA with CLUMSY_DEVICE");
    train(&device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=hip and CLUMSY_KERNEL_IMAGES with current full-model HIP artifacts"]
async fn hip_fp8_model_first_order_gradients() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(&device, Device::Hip(_)), "select HIP with CLUMSY_DEVICE");
    run(&device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=hip and CLUMSY_KERNEL_IMAGES with current full-model HIP artifacts"]
async fn hip_fp8_model_training_updates_dense_parameters() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(&device, Device::Hip(_)), "select HIP with CLUMSY_DEVICE");
    train(&device).await
}
