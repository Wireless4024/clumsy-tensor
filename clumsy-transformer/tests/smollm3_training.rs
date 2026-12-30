use clumsy_nn::{
    AdamW,
    AdamWConfig,
    AdamWOptions,
    DType,
    Device,
    LoadMode,
    MasterWeights,
    MomentFormat,
    MomentPolicy,
    Result,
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
use clumsy_transformer::TransformerModel;
use clumsy_transformer::decoder::KvFormat;
use clumsy_transformer::smollm::smollm3::{
    Config,
    Model,
};
use clumsy_transformer::{
    AutoTransformerModel,
    Logits,
    ModelLoadOptions,
    causal_lm_loss,
};
use serde::Deserialize;
mod fixtures;
mod support;

#[derive(Deserialize)]
struct Reference {
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
    #[serde(deserialize_with = "support::tokens")]
    labels: Vec<U24>,
    parameters: Vec<String>,
}
fn reference() -> Result<Reference> {
    fixtures::json("smollm3/training.json")
}
fn config() -> Result<Config> {
    Config::from_json(fixtures::json("smollm3/config.json")?)
}
async fn model(device: &Device) -> Result<(Model, VarStore)> {
    let source = fixtures::archive("smollm3/model.safetensors")?;
    let (variables, store) = VarBuilder::from_archive_for_training(source, DType::BF16, device.clone())?;
    Ok((
        Model::from_variables(config()?, variables)
            .await?
            .with_kv_format(KvFormat::Bf16),
        store,
    ))
}
fn close(actual: &Tensor, expected: &Tensor, name: &str) -> impl Future<Output = Result<()>> {
    close_at(actual, expected, name, 3e-5)
}
async fn close_at(actual: &Tensor, expected: &Tensor, name: &str, tol: f32) -> Result<()> {
    assert!(actual.layout().dims().eq(expected.layout().dims()), "{name} shape");
    let actual = actual.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    let expected = expected.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    for (i, (&actual, &expected)) in actual
        .as_slice::<f32>()?
        .iter()
        .zip(expected.as_slice::<f32>()?.iter())
        .enumerate()
    {
        anyhow::ensure!(
            actual.is_finite() && (actual - expected).abs() <= tol + tol * expected.abs(),
            "{name}[{i}]: {actual} != {expected}"
        );
    }
    Ok(())
}
async fn scalar(value: &Tensor) -> Result<f32> {
    Ok(value.to_device(&Device::Cpu).await?.as_slice::<f32>()?[0])
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn placed_bf16_sft_matches_hf_and_updates_local_bnb8_state() -> Result<()> {
    let path = fixtures::fixture("smollm3");
    let options = ModelLoadOptions {
        mode: LoadMode::Training,
        placement: std::env::var("CLUMSY_PLACEMENT").unwrap_or_default(),
        lanes: Some(clumsy_transformer::decoder::DecoderConfig {
            max_seq_len: 32,
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut model = AutoTransformerModel::load_with_options(path, Device::from_env()?, options).await?;
    let placement = model.placement().clone();
    let store = model.training_state().unwrap().clone();
    assert!(placement.report()?.blocks.iter().all(|block| block.members.len() == 1));
    eprintln!("SFT_PLACEMENT {}", placement.report()?.to_json()?);
    let parameters = model.parameters()?;
    let partitions = parameters.by_device();
    let owners = partitions.len();
    let optimizer_state = VarStore::new();
    let mut optimizers = Vec::new();
    for (index, (owner, parameters)) in partitions.into_iter().enumerate() {
        let options = AdamWOptions {
            moments: MomentPolicy::Bnb8 { min_elements: 0 },
            master_weights: MasterWeights::Parameter,
        };
        let optimizer = AdamW::new_with_options(
            parameters.clone(),
            AdamWConfig {
                learning_rate: 0.001f32,
                weight_decay: 0.,
                ..Default::default()
            },
            StepSchedules::default(),
            options,
            VarBuilder::from_store(optimizer_state.clone(), DType::F32, owner.clone())
                .pp(format!("optimizer.owner{index}")),
        )
        .await?;
        for parameter in &parameters {
            assert!(optimizer.master_weight(parameter.name())?.is_none());
            assert!(matches!(
                optimizer.moment_format(parameter.name())?,
                MomentFormat::Bnb8 { .. }
            ));
            let moments = optimizer.encoded_moments(parameter.name())?;
            assert!(moments.first.device().same_device(&owner.as_ref()));
            assert!(moments.second.device().same_device(&owner.as_ref()));
        }
        optimizers.push(optimizer);
    }
    let reference = reference()?;
    let mut expected = fixtures::archive("smollm3/training.safetensors")?;
    let logits = model.forward(&reference.tokens, Logits::All).await?;
    close(
        &logits,
        &expected.load_tensor("logits", &Device::Cpu).await?,
        "placed Auto logits",
    )
    .await?;
    let evaluation = clumsy_nn::no_grad(model.forward(&reference.tokens, Logits::All)).await?;
    assert!(!evaluation.requires_grad());
    close(&evaluation, &logits, "no-grad all logits").await?;
    let last = model.forward(&reference.tokens, Logits::Last).await?;
    assert!(last.requires_grad());
    close(
        &last,
        &logits.narrow(0, reference.tokens.len() - 1, 1)?,
        "tracked last logits",
    )
    .await?;
    drop(last);
    drop(evaluation);
    let loss = causal_lm_loss(&logits, &reference.labels).await?;
    drop(logits);
    close(&loss, &expected.load_tensor("loss", &Device::Cpu).await?, "placed loss").await?;
    let gradients = backward(&loss, None, BackwardMode::Detached).await?;
    drop(loss);
    assert_eq!(parameters.len(), reference.parameters.len());
    for name in &reference.parameters {
        let parameter = store.get(name)?;
        let gradient = gradients.get(&parameter)?.unwrap();
        assert_eq!(gradient.dtype(), DType::BF16);
        assert!(gradient.device().same_device(&parameter.device()));
        close(
            gradient,
            &expected.load_tensor(&format!("grad.{name}"), &Device::Cpu).await?,
            name,
        )
        .await?;
    }
    if owners > 1 {
        assert!(placement.stats()?.input_transfer_bytes > 0);
    }
    let prefix = reference.tokens.iter().copied().cycle().take(17).collect::<Vec<_>>();
    drop(model.session(0)?.forward(&prefix).await?);
    let mut updated = 0;
    for optimizer in &mut optimizers {
        updated += optimizer.step(&gradients).await?;
        assert_eq!(optimizer.step_count()?, 1);
    }
    assert_eq!(updated, parameters.len());
    assert!(
        scalar(&model.sft_loss(&reference.tokens, &reference.labels).await?)
            .await?
            .is_finite()
    );
    model.clear()?;
    let cached = model.session(0)?.forward(&prefix).await?;
    let fresh = clumsy_nn::no_grad(model.forward(&prefix, Logits::Last)).await?;
    close(&cached, &fresh, "reset after parameter update").await?;
    assert_eq!(placement.stats()?.active_leases, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn bf16_sft_matches_hf_cuda_loss_gradients_and_adamw_step() -> Result<()> {
    use clumsy_kernels::{
        BackendKey,
        Variant,
        catalogue,
    };
    use sha2::{
        Digest,
        Sha256,
    };

    let device = Device::from_env()?;
    assert!(!clumsy_tensor::transfer::auto_transfer_enabled());
    for module in clumsy_kernels::MODULES {
        if let Some(shaders) = catalogue::with_variant(module, BackendKey::WGPU, |_, v| v.and_then(Variant::shaders)) {
            for (format, bytes) in shaders.archives() {
                let digest = Sha256::digest(bytes);
                eprintln!("Embedded WGPU {} {format}_sha256={:02x?}", module.name(), &digest[..]);
            }
        }
    }
    let reference = reference()?;
    let (model, store) = model(&device).await?;
    let mut expected = fixtures::archive("smollm3/training.safetensors")?;
    let logits = model.forward(&reference.tokens, Logits::All).await?;
    assert_eq!(logits.dtype(), DType::BF16);
    assert!(logits.device().same_device(&device.as_ref()));
    close(&logits, &expected.load_tensor("logits", &Device::Cpu).await?, "logits").await?;
    drop(logits);
    let loss = model.sft_loss(&reference.tokens, &reference.labels).await?;
    assert_eq!(loss.dtype(), DType::F32);
    assert!(loss.device().same_device(&device.as_ref()));
    close(&loss, &expected.load_tensor("loss", &Device::Cpu).await?, "loss").await?;
    eprintln!("SmolLM3 BF16 {device:?}: SFT loss {}", scalar(&loss).await?);
    let gradients = backward(&loss, None, BackwardMode::Detached).await?;
    drop(loss);
    assert_eq!(store.parameters().len(), reference.parameters.len());
    let mut failures = Vec::new();
    for name in reference.parameters.iter().rev() {
        let parameter = store.get(name)?;
        assert_eq!(parameter.dtype(), DType::BF16);
        assert_eq!(parameter.gradient_spec().unwrap().dtype(), DType::BF16);
        let actual = gradients.get(&parameter)?.unwrap();
        assert_eq!(actual.dtype(), DType::BF16);
        assert!(actual.device().same_device(&device.as_ref()), "grad.{name}");
        if let Err(error) = close(
            actual,
            &expected.load_tensor(&format!("grad.{name}"), &Device::Cpu).await?,
            name,
        )
        .await
        {
            failures.push(error.to_string());
        }
    }
    anyhow::ensure!(
        failures.is_empty(),
        "parameter gradient mismatches:\n{}",
        failures.join("\n")
    );
    let masked = model
        .sft_loss(&reference.tokens, &vec![U24::new(U24::MAX); reference.tokens.len()])
        .await?;
    assert!(scalar(&masked).await?.is_nan());
    let masked_gradients = backward(&masked, None, BackwardMode::Detached).await?;
    for parameter in store.parameters().iter() {
        let value = masked_gradients
            .get(&store.get(parameter.name())?)?
            .unwrap()
            .to_dtype(DType::F32)
            .await?;
        assert_eq!(scalar(&value.sqr().await?.sum(.., false).await?).await?, 0.);
    }
    assert!(model.sft_loss(&reference.tokens, &[U24::new(32); 6]).await.is_err());
    assert!(model.sft_loss(&reference.tokens, &[U24::new(1)]).await.is_err());
    // Match torch.optim.AdamW on F32 masters, not the automatic BNB8 policy.
    let mut adam = AdamW::new_with_options(
        store.parameters(),
        AdamWConfig::<f32>::default(),
        StepSchedules::default(),
        AdamWOptions {
            moments: MomentPolicy::Dense,
            master_weights: MasterWeights::Working,
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    let updated = adam.step(&gradients).await?;
    assert_eq!(updated, reference.parameters.len());
    assert_eq!(adam.step_count()?, 1);
    for name in &reference.parameters {
        let parameter = store.get(name)?;
        let master = adam.master_weight(name)?.unwrap();
        let (first, second) = adam.moments(name)?;
        for (role, value, dtype) in [
            ("weight", &parameter, DType::BF16),
            ("master", master, DType::F32),
            ("exp_avg", first, DType::F32),
            ("exp_avg_sq", second, DType::F32),
        ] {
            let key = format!("{role}.{name}");
            assert!(value.device().same_device(&device.as_ref()), "{key}");
            assert!(value.layout().is_contiguous(), "{key}");
            assert_eq!(value.dtype(), dtype, "{key}");
            let target = expected.load_tensor(&key, &Device::Cpu).await?;
            assert_eq!(target.dtype(), dtype, "{key}");
            // Use the classifier's AdamW tolerance for the post-step comparison.
            close_at(value, &target, &key, 1e-6).await?;
        }
    }
    eprintln!("AdamW step 1: {updated} BF16 parameters, F32 masters and both moments matched CUDA");
    Ok(())
}

async fn sft_loss_value(model: &Model, reference: &Reference) -> Result<f32> {
    scalar(&model.sft_loss(&reference.tokens, &reference.labels).await?).await
}

async fn sft_step(model: &Model, optimizer: &mut AdamW, reference: &Reference) -> Result<()> {
    let loss = model.sft_loss(&reference.tokens, &reference.labels).await?;
    let gradients = backward(&loss, None, BackwardMode::Detached).await?;
    drop(loss);
    optimizer.step(&gradients).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn bf16_sft_overfits_and_resumes_the_same_optimizer_state() -> Result<()> {
    let device = Device::from_env()?;
    let reference = reference()?;
    let (model, store) = model(&device).await?;
    let optimizer_config = AdamWConfig {
        learning_rate: 0.03f32,
        weight_decay: 0.,
        ..Default::default()
    };
    let mut optimizer = AdamW::new(
        store.parameters(),
        optimizer_config,
        VarBuilder::from_store(store.clone(), DType::F32, device.clone()).pp("optimizer"),
    )
    .await?;
    let initial = sft_loss_value(&model, &reference).await?;
    for _ in 0..16 {
        sft_step(&model, &mut optimizer, &reference).await?;
    }
    let final_loss = sft_loss_value(&model, &reference).await?;
    assert!(final_loss < initial * 0.5, "bounded overfit: {initial} -> {final_loss}");
    println!("BF16 SFT 16-step loss: {initial} -> {final_loss}");
    let bytes = store.to_safetensors().await?;
    let restored = VarStore::from_safetensors(&bytes, device.clone(), LoadMode::Training).await?;
    let resumed = Model::from_variables(
        config()?,
        VarBuilder::from_store(restored.clone(), DType::BF16, device.clone()),
    )
    .await?
    .with_kv_format(KvFormat::Bf16);
    let mut resumed_optimizer = AdamW::new(
        restored.parameters(),
        optimizer_config,
        VarBuilder::from_store(restored.clone(), DType::F32, device).pp("optimizer"),
    )
    .await?;
    assert_eq!(resumed_optimizer.step_count()?, optimizer.step_count()?);
    close(
        &resumed.forward(&reference.tokens, Logits::All).await?,
        &model.forward(&reference.tokens, Logits::All).await?,
        "reloaded logits",
    )
    .await?;
    for (model, optimizer) in [(&model, &mut optimizer), (&resumed, &mut resumed_optimizer)] {
        sft_step(model, optimizer, &reference).await?;
    }
    for info in store.info() {
        close(&restored.get(&info.name)?, &store.get(&info.name)?, &info.name).await?;
    }
    Ok(())
}
