//! Actual Diffusers references and standalone Image 2.1 velocity contracts.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    BF16,
    DType,
    Device,
    Result,
    SourceArchive,
    Tensor,
    VarBuilder,
    VarStore,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::{
    creation,
    shape,
};
use clumsy_transformer::ResidentOptions;
use clumsy_transformer::{
    progress::LoadProgress,
    qwen::image2_1::dit::{
        Config,
        TrainingWeights,
        Transformer,
    },
};
use serde::Deserialize;
use std::{
    collections::BTreeSet,
    path::PathBuf,
};
mod fixtures;
#[path = "support/lora.rs"]
mod lora;
#[path = "support/replay.rs"]
mod replay;
mod support;

#[derive(Deserialize)]
struct Case {
    name: String,
    timestep: f32,
    trace: Vec<String>,
}
#[derive(Deserialize)]
struct Reference {
    tensor_file: String,
    cases: Vec<Case>,
}
fn fixture() -> PathBuf {
    fixtures::fixture("qwen_image21_dit")
}
/// One text-only velocity loss against zero; the input latent is the only tracked leaf.
#[clumsy_compute_macros::test]
#[ignore = "requires an Image 2.1 transformer directory; GGUF requires ggml"]
async fn frozen_dit_latent_backward() -> Result<()> {
    let device = Device::from_env()?;
    let dir = std::env::var_os("CLUMSY_IMAGE21_GRAD_COMPONENT")
        .map(PathBuf::from)
        .unwrap_or_else(|| fixture().join("transformer"));
    let model = Transformer::load(&dir, device.clone())
        .await
        .context("loading frozen denoiser")?;
    let c = model.config();
    let pattern = |n: usize| {
        (0..n)
            .map(|i| BF16::from_f32(((i % 31) as f32 - 15.) / 16.))
            .collect::<Vec<_>>()
    };
    let latent = Tensor::from_slice_on(&pattern(c.in_channels * 4), &[c.in_channels, 2, 2], &device)
        .await?
        .with_grad()?;
    let text = Tensor::from_slice_on(&pattern(c.context_in_dim), &[1, c.context_in_dim], &device).await?;
    eprintln!(
        "frozen DiT: {} layers, hidden {}, latent {:?}",
        c.num_layers,
        c.hidden_size()?,
        latent.shape()
    );
    let velocity = model
        .velocity(&latent, &text, &[], 0.5)
        .await
        .context("uncached velocity")?
        .to_dtype(DType::F32)
        .await?;
    let loss = velocity.mul(&velocity).await?.mean(.., false).await?;
    let value = loss.to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
    ensure!(
        value.is_finite() && loss.requires_grad(),
        "invalid or untracked loss {value}"
    );
    let grads = backward(&loss, None, BackwardMode::Detached)
        .await
        .context("velocity backward")?;
    let grad = grads.get(&latent)?.context("missing latent gradient")?;
    ensure!(grad.shape() == latent.shape(), "latent gradient shape mismatch");
    let host = grad
        .to_dtype(DType::F32)
        .await?
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?;
    let g = host.as_slice::<f32>()?;
    let nonzero = g.iter().filter(|&&v| v != 0.).count();
    ensure!(
        g.iter().all(|v| v.is_finite()) && nonzero > 0,
        "missing finite nonzero dloss/dlatent"
    );
    let rms = (g.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / g.len() as f64).sqrt();
    eprintln!(
        "velocity loss={value}; finite dloss/dlatent={}/{}, nonzero={nonzero}, RMS={rms:.8e}",
        g.len(),
        latent.numel()
    );
    Ok(())
}

fn flow_directory() -> PathBuf {
    std::env::var_os("CLUMSY_IMAGE21_GRAD_COMPONENT")
        .map(PathBuf::from)
        .unwrap_or_else(|| fixture().join("transformer"))
}
async fn fixed_flow_case(device: &Device, weights: TrainingWeights) -> Result<(Transformer, Tensor, Tensor, Tensor)> {
    let model = Transformer::load_for_training(flow_directory(), device.clone(), weights).await?;
    let c = model.config();
    ensure!(c.in_channels == c.out_channels, "flow target must match latent width");
    let shape = [c.in_channels, 2, 2];
    let mut noisy = Vec::new();
    let mut target = Vec::new();
    for i in 0..shape.iter().product() {
        let clean = ((i % 31) as f32 - 15.) / 16.;
        let noise = (((17 * i + 9) % 37) as f32 - 18.) / 16.;
        noisy.push(BF16::from_f32(0.5 * (clean + noise)));
        target.push(noise - clean);
    }
    let latent = Tensor::from_slice_on(&noisy, &shape, device).await?;
    let target = Tensor::from_slice_on(&target, &shape, device).await?;
    let text = (0..3 * c.context_in_dim)
        .map(|i| BF16::from_f32(((i % 29) as f32 - 14.) / 16.))
        .collect::<Vec<_>>();
    let text = Tensor::from_slice_on(&text, &[3, c.context_in_dim], device).await?;
    Ok((model, latent, text, target))
}

async fn velocity_mse(velocity: &Tensor, target: &Tensor) -> Result<Tensor> {
    let error = velocity.to_dtype(DType::F32).await?.sub(target).await?;
    error.mul(&error).await?.mean(.., false).await
}

#[clumsy_compute_macros::test]
#[ignore = "requires a seeded dense BF16 Image 2.1 transformer directory"]
async fn velocity_adapter() -> Result<()> {
    const SCOPE: &str = "transformer_blocks.0.attn.to_q";
    let device = Device::from_env()?;
    let (model, latent, text, _) = fixed_flow_case(&device, TrainingWeights::Lora(lora::config(SCOPE))).await?;
    let baseline = Transformer::load(flow_directory(), device)
        .await?
        .velocity(&latent, &text, &[], 0.5)
        .await?;
    lora::qualify(SCOPE, model.parameters()?, &baseline, async || {
        model.velocity(&latent, &text, &[], 0.5).await
    })
    .await
}

#[clumsy_compute_macros::test]
#[ignore = "requires a seeded Image 2.1 transformer directory"]
async fn diffusers_adapter_predicts_trained_velocity() -> Result<()> {
    use clumsy_transformer::qwen::image2_1::dit::LoraAdapter;
    use safetensors::{
        Dtype,
        tensor::TensorView,
    };
    const SCOPE: &str = "transformer_blocks.0.attn.to_q";
    let device = Device::from_env()?;
    let config = lora::config(SCOPE);
    let (trained, latent, text, _) = fixed_flow_case(&device, TrainingWeights::Lora(config.clone())).await?;
    // The ordinary training path is the oracle: install known, nonzero A/B and save
    // exactly those values using the denoiser checkpoint's Diffusers spelling.
    let plain = to_le_bytes(&trained.velocity(&latent, &text, &[], 0.5).await?).await?;
    let parameters = trained.parameters()?;
    let mut factors = Vec::new();
    for (param, file, seed) in [("a", "down", 7), ("b", "up", 13)] {
        let var = parameters.get(&format!("{SCOPE}.lora.{param}.weight"))?.variable();
        let shape = var.tensor().shape();
        let data: Vec<_> = (0..var.tensor().numel())
            .map(|i| (((i * seed) % 23) as f32 - 11.) / 64.)
            .collect();
        var.mutable()
            .set(&Tensor::from_slice_on(&data, &shape, &device).await?)
            .await?;
        factors.push((
            format!("transformer.{SCOPE}.lora.{file}.weight"),
            shape,
            to_le_bytes(var.tensor()).await?,
        ));
    }
    let expected = to_le_bytes(&trained.velocity(&latent, &text, &[], 0.5).await?).await?;
    assert_ne!(expected, plain);
    drop(parameters);
    let export = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("image-export-{}.safetensors", std::process::id()));
    trained.save_lora(&export).await?;
    drop(trained);
    let exported = LoraAdapter::resolve(export.to_str().unwrap(), Default::default()).await?;
    let served =
        Transformer::load_with_adapter(flow_directory(), device.clone(), Default::default(), &exported).await?;
    assert_eq!(
        expected,
        to_le_bytes(&served.velocity(&latent, &text, &[], 0.5).await?).await?
    );
    drop(served);
    drop(exported);
    if let Some(path) = std::env::var_os("CLUMSY_IMAGE21_EXPORT_LORA") {
        std::io::copy(
            &mut std::fs::File::open(&export)?,
            &mut std::fs::File::create_new(path)?,
        )?;
    }
    std::fs::remove_file(export)?;
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("image-lora-{}.safetensors", std::process::id()));
    let write = |extra: Option<&str>| -> Result<()> {
        let meta = serde_json::json!({"transformer.peft_type":"LORA","transformer.r":config.rank,"transformer.lora_alpha":config.alpha});
        let mut views = factors
            .iter()
            .map(|(key, shape, data)| Ok((key.clone(), TensorView::new(Dtype::F32, shape.clone(), data)?)))
            .collect::<Result<Vec<_>>>()?;
        if let Some(name) = extra {
            views.push((name.to_owned(), views[0].1.clone()));
        }
        safetensors::serialize_to_file(
            views,
            Some(
                [("lora_adapter_metadata".to_string(), meta.to_string())]
                    .into_iter()
                    .collect(),
            ),
            &path,
        )?;
        Ok(())
    };
    let id = path.to_str().unwrap();
    write(None)?;
    let adapter = LoraAdapter::resolve(id, Default::default()).await?;
    assert_eq!(adapter.source().file().modules(), [Box::<str>::from(SCOPE)]);
    let mut frozen =
        Transformer::load_with_adapter(flow_directory(), device.clone(), Default::default(), &adapter).await?;
    assert!(frozen.parameters().is_err() && frozen.set_activation_checkpointing(true).is_err());
    assert_eq!(
        expected,
        to_le_bytes(&frozen.velocity(&latent, &text, &[], 0.5).await?).await?
    );
    drop(adapter);
    drop(frozen);
    let unsupported = "text_encoder.proj.lora.down.weight";
    write(Some(unsupported))?;
    let error = LoraAdapter::resolve(id, Default::default()).await.unwrap_err();
    assert!(format!("{error:#}").contains(unsupported), "{error:#}");
    // The Comfy model-only file has no sidecar. Twice the configured alpha at
    // half model strength must reproduce the same training result, not just
    // a nonzero change to the bare model.
    let alpha = (2. * config.alpha as f32).to_le_bytes();
    let mut views = vec![(format!("{SCOPE}.alpha"), TensorView::new(Dtype::F32, vec![], &alpha)?)];
    for ((_, shape, data), factor) in factors.iter().zip(["lora_A", "lora_B"]) {
        views.push((
            format!("{SCOPE}.{factor}.weight"),
            TensorView::new(Dtype::F32, shape.clone(), data)?,
        ));
    }
    safetensors::serialize_to_file(views, None, &path)?;
    let adapter = LoraAdapter::resolve(id, Default::default()).await?;
    for (strength, reference) in [(0., &plain), (0.5, &expected)] {
        let adjusted = adapter.clone().with_strength(strength)?;
        let model =
            Transformer::load_with_adapter(flow_directory(), device.clone(), Default::default(), &adjusted).await?;
        assert_eq!(
            &to_le_bytes(&model.velocity(&latent, &text, &[], 0.5).await?).await?,
            reference
        );
    }
    drop(adapter);
    std::fs::remove_file(path)?;
    Ok(())
}

/// Replaying each block reproduces eager adapter training with a reference image in
/// the prefix, for adapters inside a block and for the two inputs every block reads:
/// the image rows and the modulation rows.
#[clumsy_compute_macros::test]
#[ignore = "requires a seeded dense BF16 Image 2.1 transformer directory"]
async fn velocity_block_replay_matches_eager() -> Result<()> {
    let device = Device::from_env()?;
    let run = async |replayed| -> Result<Vec<Vec<u8>>> {
        let adapters = clumsy_nn::LoraConfig {
            targets: [
                "img_in",
                "modulation.1",
                "transformer_blocks.0.attn.to_q",
                "transformer_blocks.0.img_mlp.out",
            ]
            .map(Box::<str>::from)
            .into(),
            rank: 4,
            alpha: 8.,
        };
        let (mut model, latent, text, target) = fixed_flow_case(&device, TrainingWeights::Lora(adapters)).await?;
        model.set_activation_checkpointing(replayed)?;
        // One conditioning slot stands for the four latent rows of the reference.
        let reference = latent.add_scalar(BF16::from_f32(0.25)).await?;
        replay::trajectory(model.parameters()?, &device, async || {
            let image = clumsy_transformer::qwen::image2_1::dit::ReferenceImage {
                latents: &reference,
                slots: 1..2,
            };
            let velocity = model.velocity(&latent, &text, &[image], 0.5).await?;
            let loss = velocity_mse(&velocity, &target).await?;
            Ok((velocity, loss))
        })
        .await
    };
    replay::same(&run(false).await?, &run(true).await?)?;
    let (mut frozen, ..) = fixed_flow_case(&device, TrainingWeights::Dense).await?;
    ensure!(
        frozen.set_activation_checkpointing(true).is_err(),
        "full-weight training has no replayed blocks"
    );
    Ok(())
}

/// One fixed flow-matching example. Only denoiser weights are optimizer leaves.
#[clumsy_compute_macros::test]
#[ignore = "requires a seeded dense BF16 Image 2.1 transformer directory"]
async fn fixed_velocity_overfit() -> Result<()> {
    let device = Device::from_env()?;
    let (model, latent, text, target) = fixed_flow_case(&device, TrainingWeights::Dense).await?;
    ensure!(
        model.prefill(&latent, &text, &[], 0.5, usize::MAX).await.is_err(),
        "training admitted a stale prefix"
    );
    let params = model.parameters()?;
    let probe = params.get("img_in.weight")?.variable().tensor();
    let before = to_le_bytes(probe).await?;
    let mut optimizer = AdamW::new(
        params.clone(),
        AdamWConfig {
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device),
    )
    .await?;
    let mut baseline = 0.;
    for updates in 0usize..=32 {
        let velocity = model.velocity(&latent, &text, &[], 0.5).await?;
        let loss = velocity_mse(&velocity, &target).await?;
        let mse = values(&loss).await?[0];
        ensure!(mse.is_finite(), "nonfinite velocity loss at update {updates}");
        if updates == 0 || updates.is_power_of_two() {
            eprintln!("updates={updates} velocity_mse={mse:.8}");
        }
        if updates == 0 {
            baseline = mse;
        } else if updates == 32 {
            ensure!(mse < baseline, "fixed velocity prediction did not improve");
            break;
        }
        let grads = backward(&loss, None, BackwardMode::Detached).await?;
        if updates == 0 {
            for p in &params {
                let grad = grads
                    .get(p.variable().tensor())?
                    .with_context(|| format!("missing gradient {}", p.name()))?;
                ensure!(
                    values(grad).await?.iter().all(|x| x.is_finite()),
                    "nonfinite gradient {}",
                    p.name()
                );
            }
        }
        ensure!(
            optimizer.step(&grads).await? == params.len(),
            "incomplete DiT optimizer step"
        );
    }
    ensure!(before != to_le_bytes(probe).await?, "img_in.weight did not change");
    eprintln!(
        "AdamW stepped {} denoiser parameters; img_in.weight changed",
        params.len()
    );
    Ok(())
}

/// Compare the unmodified first backward pass, separately from the optimizer run.
#[clumsy_compute_macros::test]
#[ignore = "requires the fixed-flow Diffusers CUDA gradient archive and matching component"]
async fn fixed_velocity_backward_reference() -> Result<()> {
    let path = std::env::var_os("CLUMSY_IMAGE21_GRAD_REFERENCE").context("set CLUMSY_IMAGE21_GRAD_REFERENCE")?;
    let mut answers = SourceArchive::open(path).await?;
    let device = Device::from_env()?;
    let (model, latent, text, target) = fixed_flow_case(&device, TrainingWeights::Dense).await?;
    for (name, actual) in [("latent", &latent), ("text", &text), ("target", &target)] {
        let expected = answers.load_tensor(name, &Device::Cpu).await?;
        ensure!(expected.dtype() == actual.dtype(), "{name}: dtype mismatch");
        exact(actual, &expected, name).await?;
    }
    let velocity = model.velocity(&latent, &text, &[], 0.5).await?;
    let expected = answers.load_tensor("velocity", &Device::Cpu).await?;
    let forward = support::numerics::compare(&velocity, &expected).await?;
    let loss = velocity_mse(&velocity, &target).await?;
    let expected_loss = answers.load_tensor("loss", &Device::Cpu).await?;
    eprintln!(
        "velocity: {forward}; MSE: Clumsy={} Diffusers={}",
        values(&loss).await?[0],
        values(&expected_loss).await?[0]
    );
    let grads = backward(&loss, None, BackwardMode::Detached).await?;
    let params = model.parameters()?;
    let mut misses = Vec::new();
    ensure!(
        answers.tensors().len() == params.len() + 5,
        "unexpected Diffusers archive entries"
    );
    for p in &params {
        let actual = grads
            .get(p.variable().tensor())?
            .with_context(|| format!("missing gradient {}", p.name()))?;
        let expected = answers.load_tensor(&format!("grad.{}", p.name()), &Device::Cpu).await?;
        let comparison = support::numerics::compare(actual, &expected).await?;
        eprintln!("{} donor gradient: {comparison}", p.name());
        if !comparison.passed() {
            misses.push(p.name());
        }
    }
    eprintln!(
        "gradient comparisons passed {}/{}; misses={misses:?}",
        params.len() - misses.len(),
        params.len()
    );
    ensure!(
        matches!(device, Device::Cpu) || (forward.passed() && misses.is_empty()),
        "Diffusers velocity/gradient parity failed"
    );
    Ok(())
}

fn small_config() -> serde_json::Value {
    serde_json::json!({"_class_name":"QwenImage21Transformer2DModel", "patch_size":1,
        "in_channels":64, "out_channels":64, "num_layers":2, "attention_head_dim":128,
        "num_attention_heads":2, "context_in_dim":64, "mlp_ratio":3,
        "axes_dims_rope":[16,56,56], "eps":1e-6, "causal_condition":true})
}
#[clumsy_compute_macros::test]
async fn config_roundtrips_but_denoiser_checks_mode_and_epsilon() -> Result<()> {
    let c = Config::from_json(small_config())?;
    assert_eq!(c.hidden_size()?, 256);
    assert_eq!(Config::from_json(serde_json::to_value(&c)?)?, c);
    let mut missing_output = small_config();
    missing_output.as_object_mut().unwrap().remove("out_channels");
    assert_eq!(Config::from_json(missing_output)?.out_channels, 64);
    let bytes = safetensors::serialize(
        [(
            "txt_in.text_norm.weight",
            safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, vec![64], &[0; 128])?,
        )],
        None,
    )?;
    for (key, value, reason) in [
        ("patch_size", serde_json::json!(2), "patch_size=1"),
        ("eps", serde_json::json!(1e-100), "epsilon"),
    ] {
        let mut invalid = small_config();
        invalid[key] = value;
        let config = Config::from_json(invalid.clone())?;
        assert_eq!(serde_json::to_value(&config)?[key], invalid[key], "{key}");
        let err = Transformer::from_archive(
            config,
            SourceArchive::from_bytes(&bytes)?,
            Device::Cpu,
            ResidentOptions::default(),
        )
        .await
        .err()
        .expect("unusable denoiser");
        assert!(format!("{err:#}").contains(reason), "{key}: {err:#}");
    }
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
    let comparison = support::numerics::compare(actual, expected)
        .await
        .with_context(|| format!("{name}: invalid reference comparison"))?;
    println!(
        "DIT_{} {name}: {comparison}",
        if strict { "PARITY" } else { "DIAGNOSTIC" }
    );
    ensure!(
        !strict || comparison.passed(),
        "{name}: Diffusers reference budget exceeded: {comparison}"
    );
    Ok(())
}
#[cfg(feature = "ggml")]
async fn diagnose_internal(actual: &Tensor, expected: &Tensor, name: &str) -> Result<()> {
    let comparison =
        support::numerics::compare_with(actual, expected, support::numerics::Budget::SameImplementation).await?;
    println!("DIT_INTERNAL_DIAGNOSTIC {name}: {comparison}");
    Ok(())
}

async fn check_reference(device: Device, backend: &str, strict: bool, selected: Option<&[&str]>) -> Result<()> {
    let reference: Reference = serde_json::from_slice(&std::fs::read(
        fixture().join(format!("reference-bf16-{backend}.json")),
    )?)?;
    ensure!(
        reference.cases.len() == 3,
        "expected all rectangular/timestep reference cases"
    );
    let mut answers = SourceArchive::open(fixture().join(reference.tensor_file)).await?;
    let model = Transformer::load(fixture().join("transformer"), device.clone()).await?;
    if let Some(names) = selected {
        ensure!(
            !names.is_empty() && names.iter().all(|name| reference.cases.iter().any(|c| c.name == *name)),
            "missing requested reference case"
        );
    }
    for case in reference
        .cases
        .into_iter()
        .filter(|c| selected.is_none_or(|names| names.contains(&c.name.as_str())))
    {
        let latents = answers.load_tensor(&format!("{}.latents", case.name), &device).await?;
        let text = answers
            .load_tensor(&format!("{}.conditioning", case.name), &device)
            .await?;
        let mut observed = Vec::new();
        let output = model
            .velocity_observed(&latents, &text, &[], case.timestep, |name, value| {
                observed.push((name.to_owned(), value.clone()));
            })
            .await?;
        let expected_names: BTreeSet<_> = case
            .trace
            .iter()
            .filter(|name| !matches!(name.as_str(), "latents" | "conditioning"))
            .cloned()
            .collect();
        let actual_names: BTreeSet<_> = observed.iter().map(|(name, _)| name.clone()).collect();
        assert_eq!(
            actual_names, expected_names,
            "{}: every recorded intermediate",
            case.name
        );
        assert_eq!(observed.len(), actual_names.len(), "unique observation names");
        for (name, value) in observed {
            let expected = answers.load_tensor(&format!("{}.{name}", case.name), &device).await?;
            compare(&value, &expected, &format!("{}.{name}", case.name), strict).await?;
        }
        assert_eq!(output.shape(), latents.shape());
    }
    assert_eq!(model.placement().stats()?.active_leases, 0);
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers fixture: see clumsy-transformer/MANUAL_TESTS.md"]
async fn cpu_dit_reference_diagnostics() -> Result<()> {
    check_reference(Device::Cpu, "cpu", false, None).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture"]
async fn cuda_dit_reference_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check_reference(device, "cuda", true, None).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture"]
async fn cuda_dit_short_rectangles_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check_reference(device, "cuda", true, Some(&["rect2x4", "rect4x2"])).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture; numerical diagnostics"]
async fn cuda_dit_reference_diagnostics() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check_reference(device, "cuda", false, None).await
}
async fn full_output(model: &Transformer, latents: &Tensor, text: &Tensor, timestep: f32) -> Result<(Tensor, Tensor)> {
    let mut full = None;
    let velocity = model
        .velocity_observed(latents, text, &[], timestep, |name, value| {
            if name == "proj_out" {
                full = Some(value.clone());
            }
        })
        .await?;
    let full = full.context("joint projection observation")?;
    ensure!(
        !velocity.shares_storage(&full),
        "velocity must own a target-only allocation"
    );
    assert_eq!(
        velocity.storage().num_bytes(),
        velocity.shape().iter().product::<usize>() * 2
    );
    Ok((velocity, full))
}
async fn check_structure(device: Device) -> Result<()> {
    let model = Transformer::load(fixture().join("transformer"), device.clone()).await?;
    let mut inputs = SourceArchive::open(fixture().join("reference-bf16-cpu.safetensors")).await?;
    let latents = inputs.load_tensor("rect2x4.latents", &device).await?;
    let text = inputs.load_tensor("rect2x4.conditioning", &device).await?;
    let (base, full) = full_output(&model, &latents, &text, 0.73).await?;
    exact(
        &base,
        &model.velocity(&latents, &text, &[], 0.73).await?,
        "fresh repeat",
    )
    .await?;

    let packed = latents.reshape(&[64, 8])?;
    let changed = shape::cat(
        &[
            &packed.narrow(1, 0, 7)?,
            &packed.narrow(1, 7, 1)?.add_scalar(BF16::from_f32(4.)).await?,
        ],
        1,
    )
    .await?
    .reshape(&[64, 2, 4])?;
    let (changed_image, changed_full) = full_output(&model, &changed, &text, 0.73).await?;
    exact(
        &full.narrow(0, 0, 3)?,
        &changed_full.narrow(0, 0, 3)?,
        "text cannot see image",
    )
    .await?;
    ensure!(
        values(&base.reshape(&[64, 8])?.narrow(1, 0, 1)?).await?
            != values(&changed_image.reshape(&[64, 8])?.narrow(1, 0, 1)?).await?,
        "first image position must see the last image position"
    );
    let (_, changed_time) = full_output(&model, &latents, &text, 0.1).await?;
    exact(
        &full.narrow(0, 0, 3)?,
        &changed_time.narrow(0, 0, 3)?,
        "prefix is timestep independent",
    )
    .await?;
    ensure!(
        values(&full.narrow(0, 3, 8)?).await? != values(&changed_time.narrow(0, 3, 8)?).await?,
        "target must use actual timestep"
    );
    let changed_text = shape::cat(
        &[
            &text.narrow(0, 0, 2)?,
            &text.narrow(0, 2, 1)?.add_scalar(BF16::from_f32(3.)).await?,
        ],
        0,
    )
    .await?;
    let (_, changed_full) = full_output(&model, &latents, &changed_text, 0.73).await?;
    exact(&full.narrow(0, 0, 2)?, &changed_full.narrow(0, 0, 2)?, "text is causal").await?;
    let strided = text.transpose(0, 1)?.contiguous().await?.transpose(0, 1)?;
    exact(
        &base,
        &model.velocity(&latents, &strided, &[], 0.73).await?,
        "strided text",
    )
    .await?;
    let transposed = latents.permute(&[0, 2, 1])?;
    exact(
        &model.velocity(&transposed, &text, &[], 0.73).await?,
        &model
            .velocity(&transposed.contiguous().await?, &text, &[], 0.73)
            .await?,
        "strided grid",
    )
    .await?;

    let before = model.placement().stats()?.outer_acquisitions;
    for timestep in [-0.1, 1.1, f32::NAN] {
        assert!(model.velocity(&latents, &text, &[], timestep).await.is_err());
    }
    for invalid in [
        creation::full(BF16::from_f32(0.), &[0, 64], &device).await?,
        creation::full(BF16::from_f32(0.), &[8192, 64], &device).await?,
        creation::full(BF16::from_f32(0.), &[3, 32], &device).await?,
        text.to_dtype(DType::F32).await?,
    ] {
        assert!(model.velocity(&latents, &invalid, &[], 0.5).await.is_err());
    }
    for invalid in [
        creation::full(BF16::from_f32(0.), &[64, 1, 4], &device).await?,
        creation::full(BF16::from_f32(0.), &[32, 2, 4], &device).await?,
        creation::full(BF16::from_f32(0.), &[64, 8], &device).await?,
        creation::full(BF16::from_f32(0.), &[64, 2, 2050], &device).await?,
    ] {
        assert!(model.velocity(&invalid, &text, &[], 0.5).await.is_err());
    }
    if !matches!(device, Device::Cpu) {
        assert!(
            model
                .velocity(&latents, &text.to_device(&Device::Cpu).await?, &[], 0.5)
                .await
                .is_err()
        );
    }
    assert_eq!(
        model.placement().stats()?.outer_acquisitions,
        before,
        "validation before execution lease"
    );
    assert_eq!(model.placement().stats()?.active_leases, 0);
    let retained = values(&base).await?;
    drop(model);
    assert_eq!(values(&base).await?, retained, "owned velocity survives component drop");
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers fixture"]
async fn cpu_dit_structure_and_limits() -> Result<()> {
    check_structure(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture"]
async fn cuda_dit_structure_and_limits() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check_structure(device).await
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers fixture"]
async fn dit_loading_admission_and_inventory() -> Result<()> {
    let progress = LoadProgress::default();
    let rejected = Transformer::load_with_options(
        fixture().join("transformer"),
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
    assert!(rejected.is_err());
    let snapshot = progress.snapshot();
    assert_eq!(snapshot.completed_groups, 0);
    assert!(snapshot.allocated_weight_bytes.values().all(|&n| n == 0));
    assert!(snapshot.memory_admission.as_ref().is_some_and(|r| r.require().is_err()));
    let model = Transformer::load_with_options(
        fixture().join("transformer"),
        Device::Cpu,
        ResidentOptions {
            progress: Some(progress.clone()),
            ..Default::default()
        },
    )
    .await?;
    progress
        .snapshot()
        .memory_admission
        .context("load admission")?
        .require()?;
    let names: Vec<_> = model
        .placement()
        .groups()?
        .into_iter()
        .flat_map(|g| g.members)
        .collect();
    assert_eq!(names.len(), 9 + 9 * model.config().num_layers);
    assert_eq!(model.placement().stats()?.active_leases, 0);
    // A config error on a reused progress reporter must not retain an old
    // successful admission report.
    let mut invalid = model.config().clone();
    invalid.patch_size = 2;
    let archive = SourceArchive::open(fixture().join("transformer/diffusion_pytorch_model.safetensors")).await?;
    assert!(
        Transformer::from_archive(
            invalid,
            archive,
            Device::Cpu,
            ResidentOptions {
                progress: Some(progress.clone()),
                ..Default::default()
            }
        )
        .await
        .is_err()
    );
    assert!(progress.snapshot().memory_admission.is_none());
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
            .join(format!("qwen-image21-dit-export-{}-{stamp}", std::process::id()));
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
    let dense = Transformer::load(fixture().join("transformer"), device.clone()).await?;
    let path = temporary.0.join("q8.safetensors");
    let report = dense
        .placement()
        .export(
            &path,
            clumsy_nn::ExportRequest::File {
                buffer_bytes: 4096,
                metadata: &std::collections::BTreeMap::new(),
                encoding: clumsy_nn::EncodingPolicy::Selected {
                    format: clumsy_nn::QuantizedFormat::Q8_0,
                    select: |name| {
                        name.starts_with("transformer_blocks.")
                            && [
                                "attn.to_q.weight",
                                "attn.to_k.weight",
                                "attn.to_v.weight",
                                "attn.to_out.0.weight",
                                "img_mlp.proj.weight",
                                "img_mlp.gate_layer.weight",
                                "img_mlp.out.weight",
                            ]
                            .iter()
                            .any(|suffix| name.ends_with(suffix))
                    },
                },
                observer: None,
            },
        )
        .await?;
    let source = SourceArchive::open(&path).await?;
    let inventory = source.inspect_state()?;
    let encoded: Vec<_> = inventory.state.iter().filter(|e| e.encoding.is_some()).collect();
    assert_eq!(encoded.len(), 7 * dense.config().num_layers);
    assert!(
        encoded
            .iter()
            .all(|e| e.encoding == Some(clumsy_compute::encoding::QuantizedFormat::Q8_0))
    );
    let quantized = Transformer::from_archive(
        dense.config().clone(),
        source,
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let mut inputs = SourceArchive::open(fixture().join("reference-bf16-cpu.safetensors")).await?;
    let latents = inputs.load_tensor("rect2x4.latents", &device).await?;
    let text = inputs.load_tensor("rect2x4.conditioning", &device).await?;
    diagnose_internal(
        &quantized.velocity(&latents, &text, &[], 0.73).await?,
        &dense.velocity(&latents, &text, &[], 0.73).await?,
        "Q8_0 versus dense (quantization diagnostic)",
    )
    .await?;
    let scheduler = clumsy_transformer::qwen::image2_1::scheduler::Config::from_json(serde_json::json!({
        "_class_name":"FlowMatchEulerDiscreteScheduler", "num_train_timesteps":1000,
        "base_image_seq_len":256, "max_image_seq_len":8192, "base_shift":0.5, "max_shift":0.9,
        "shift":1.0, "shift_terminal":0.02, "use_dynamic_shifting":true, "time_shift_type":"exponential"
    }))?;
    let mut dense_session = clumsy_transformer::qwen::image2_1::scheduler::DenoisingSession::new(
        &dense,
        &text,
        latents.clone(),
        &scheduler,
        40,
    )?;
    let mut q8_session = clumsy_transformer::qwen::image2_1::scheduler::DenoisingSession::new(
        &quantized,
        &text,
        latents.clone(),
        &scheduler,
        40,
    )?;
    for _ in 0..40 {
        dense_session.advance().await?;
        q8_session.advance().await?;
    }
    assert!(dense_session.state().is_complete() && q8_session.state().is_complete());
    diagnose_internal(
        q8_session.state().sample(),
        dense_session.state().sample(),
        "Q8_0 versus dense 40-step denoising (quantization diagnostic)",
    )
    .await?;
    let bytes = dense.config().prefix_cache_bytes(text.layout().dim(0), &[])?;
    assert_eq!(bytes, quantized.config().prefix_cache_bytes(text.layout().dim(0), &[])?);
    let mut dense_cached = clumsy_transformer::qwen::image2_1::scheduler::DenoisingSession::new(
        &dense,
        &text,
        latents.clone(),
        &scheduler,
        40,
    )?
    .with_prefix_cache(bytes)?;
    let mut q8_cached = clumsy_transformer::qwen::image2_1::scheduler::DenoisingSession::new(
        &quantized, &text, latents, &scheduler, 40,
    )?
    .with_prefix_cache(bytes)?;
    for _ in 0..40 {
        dense_cached.advance().await?;
        q8_cached.advance().await?;
        assert_eq!(dense_cached.prefix_cache().unwrap().retained_bytes(), bytes);
        assert_eq!(q8_cached.prefix_cache().unwrap().retained_bytes(), bytes);
    }
    assert!(dense_cached.state().is_complete() && q8_cached.state().is_complete());
    for (actual, expected, label) in [
        (
            q8_cached.state().sample(),
            dense_cached.state().sample(),
            "cached Q8_0 versus dense (quantization diagnostic)",
        ),
        (
            dense_cached.state().sample(),
            dense_session.state().sample(),
            "dense cached versus uncached 40-step denoising",
        ),
        (
            q8_cached.state().sample(),
            q8_session.state().sample(),
            "Q8_0 cached versus uncached 40-step denoising",
        ),
    ] {
        diagnose_internal(actual, expected, label).await?;
    }
    assert_eq!(dense.placement().stats()?.active_leases, 0);
    let bundle = quantized.placement().resource_bundle()?;
    let resident: Vec<_> = bundle
        .backings
        .iter()
        .flat_map(|b| &b.members)
        .filter(|m| m.encoding.is_some())
        .collect();
    assert_eq!(resident.len(), encoded.len());
    for member in resident {
        assert_eq!(member.encoding, Some(clumsy_compute::encoding::QuantizedFormat::Q8_0));
        assert_eq!(
            member.payload_bytes,
            (member.shape.iter().product::<usize>() / 32 * 34) as u64
        );
    }
    println!(
        "IMAGE21_DIT_Q8 {device:?} tensors={} encoded={} payload_bytes={}",
        report.tensors, report.quantized_tensors, report.payload_bytes
    );
    assert_eq!(quantized.placement().stats()?.active_leases, 0);
    Ok(())
}
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers fixture"]
async fn cpu_dit_q8_storage_and_execution() -> Result<()> {
    check_q8(Device::Cpu).await
}
#[cfg(all(feature = "ggml", feature = "cuda"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture"]
async fn cuda_dit_q8_storage_and_execution() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check_q8(device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_dit_short_rectangles_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check_reference(device, "cuda", true, Some(&["rect2x4", "rect4x2"])).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_dit_reference_diagnostics() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check_reference(device, "cuda", false, None).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_dit_structure_and_limits() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check_structure(device).await
}

#[cfg(all(feature = "ggml", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_dit_q8_storage_and_execution() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check_q8(device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and the generated independent CUDA reference fixture"]
async fn hip_dit_reference_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check_reference(device, "cuda", true, None).await
}
