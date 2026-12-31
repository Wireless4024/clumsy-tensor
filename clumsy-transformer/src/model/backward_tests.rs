use super::*;
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    AdamWOptions,
    MasterWeights,
    MomentPolicy,
    StepSchedules,
    VarBuilder,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};

async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .as_slice::<f32>()?
        .to_vec())
}

fn smoke(directory: &Path, expected_type: &str) -> impl Future<Output = Result<()>> {
    training_step(directory, expected_type, None)
}

async fn training_step(directory: &Path, expected_type: &str, mut reference: Option<SourceArchive<'_>>) -> Result<()> {
    let device = Device::from_env()?;
    let loaded = AutoTransformerModel::load_with_options(
        directory,
        device.clone(),
        ModelLoadOptions {
            mode: LoadMode::Training,
            lanes: None,
            ..Default::default()
        },
    )
    .await
    .context("training construction")?;
    assert_eq!(loaded.model_type(), expected_type);
    let parameters = loaded.parameters()?;
    ensure!(!parameters.is_empty(), "no training parameters");
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    let logits = loaded.forward(&tokens, Logits::All).await.context("tracked forward")?;
    assert!(logits.requires_grad());
    let labels = [U24::MAX, U24::MAX, U24::MAX, 4, 9, 2].map(U24::new);
    let loss = causal_lm_loss(&logits, &labels).await.context("causal loss")?;
    let loss_value = values(&loss).await?[0];
    ensure!(loss_value.is_finite(), "nonfinite loss: {loss_value}");
    if let Some(reference) = &mut reference {
        assert_eq!(
            reference.tensors().len(),
            parameters.len() + 2,
            "HF parameters plus logits and loss"
        );
        let expected = reference.load_tensor("logits", &Device::Cpu).await?;
        let comparison = crate::test_numerics::compare(&logits, &expected).await?;
        let expected_loss = values(&reference.load_tensor("loss", &Device::Cpu).await?).await?[0];
        let ppl_ratio = (loss_value - expected_loss).exp();
        eprintln!("Gemma HF logits: {comparison}; masked perplexity ratio={ppl_ratio}");
        if matches!(device, Device::Cpu) {
            ensure!((ppl_ratio - 1.).abs() <= 0.01, "CPU perplexity mismatch");
        } else {
            ensure!(comparison.passed(), "native logits mismatch: {comparison}");
        }
    }
    drop(logits);
    let gradients = backward(&loss, None, BackwardMode::Detached)
        .await
        .context("model backward")?;
    drop(loss);
    let mut changed_parameter = None;
    let mut mismatches = Vec::new();
    for parameter in &parameters {
        let value = parameter.variable().tensor();
        let gradient = gradients
            .get(value)?
            .with_context(|| format!("missing gradient for {}", parameter.name()))?;
        assert_eq!(
            gradient.dtype(),
            value.gradient_spec().unwrap().dtype(),
            "{}",
            parameter.name()
        );
        assert!(
            gradient.layout().dims().eq(value.layout().dims()),
            "{}",
            parameter.name()
        );
        assert!(gradient.device().same_device(&value.device()), "{}", parameter.name());
        if let Some(reference) = &mut reference {
            let name = parameter.name();
            let expected = reference.load_tensor(&format!("grad.{name}"), &Device::Cpu).await?;
            let comparison = crate::test_numerics::compare(gradient, &expected).await?;
            if !comparison.passed() {
                mismatches.push(format!("{name}: {comparison}"));
            }
        }
        let data = values(gradient).await?;
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "nonfinite gradient for {}",
            parameter.name()
        );
        if data.iter().any(|v| *v != 0.)
            && changed_parameter
                .is_none_or(|p: &clumsy_nn::SelectedParameter| value.numel() < p.variable().tensor().numel())
        {
            changed_parameter = Some(parameter);
        }
    }
    if !mismatches.is_empty() {
        let report = mismatches.join("\n");
        ensure!(matches!(device, Device::Cpu), "native gradient mismatches:\n{report}");
        eprintln!(
            "CPU gradient diagnostics ({} of {} outside native budget):\n{report}",
            mismatches.len(),
            parameters.len()
        );
    }
    let parameter = changed_parameter.context("all parameter gradients are zero")?;
    let before = values(parameter.variable().tensor()).await?;
    let mut optimizer = AdamW::new_with_options(
        parameters.clone(),
        AdamWConfig {
            learning_rate: 0.01f32,
            weight_decay: 0.,
            ..Default::default()
        },
        StepSchedules::default(),
        AdamWOptions {
            moments: MomentPolicy::Bnb8 { min_elements: 0 },
            master_weights: MasterWeights::Parameter,
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()).pp("optimizer"),
    )
    .await?;
    assert_eq!(optimizer.step(&gradients).await?, parameters.len());
    assert_eq!(optimizer.step_count()?, 1);
    let after = values(parameter.variable().tensor()).await?;
    ensure!(after.iter().all(|v| v.is_finite()), "nonfinite updated parameter");
    ensure!(before != after, "optimizer did not change {}", parameter.name());
    eprintln!(
        "BACKWARD_SMOKE model={expected_type} device={device:?} tokens={} loss={loss_value} gradients={} updated={} changed={}",
        tokens.len(),
        parameters.len(),
        parameters.len(),
        parameter.name()
    );
    Ok(())
}

#[path = "../../tests/fixtures/mod.rs"]
mod fixtures;
use fixtures::fixture;

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn smollm3_backward_smoke() -> Result<()> {
    smoke(&fixture("smollm3"), "smollm3").await
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn qwen35_backward_smoke() -> Result<()> {
    smoke(&fixture("qwen3_5"), "qwen3_5_text").await
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn gemma4_backward_smoke() -> Result<()> {
    smoke(&fixture("gemma4"), "gemma4_text").await
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF CUDA gradient reference: see clumsy-transformer/MANUAL_TESTS.md"]
async fn gemma4_backward_hf_reference() -> Result<()> {
    let reference = fixtures::archive("gemma4/training-cuda.safetensors")?;
    training_step(&fixture("gemma4"), "gemma4_text", Some(reference)).await
}

#[clumsy_compute_macros::test]
#[ignore = "full model: python clumsy-transformer/tests/fixture.py https://huggingface.co/Qwen/Qwen3.5-0.8B"]
async fn external_qwen35_checkpoint_backward_smoke() -> Result<()> {
    smoke(&fixtures::fixture("Qwen/Qwen3.5-0.8B"), "qwen3_5_text").await
}
