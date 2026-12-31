use anyhow::{
    Context,
    Result,
};
#[cfg(feature = "ggml")]
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
#[cfg(feature = "ggml")]
use clumsy_tensor::bytes::to_le_bytes;
#[cfg(feature = "ggml")]
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_transformer::{
    AutoTransformerModel,
    ModelLoadOptions,
    PreparedPrompt,
    U24,
    decoder::{
        DecoderConfig,
        KvFormat,
    },
    image::{
        ImageRequestLimits,
        RgbImage,
    },
};

/// Re-encode the pixels with this load's processor and projection, not saved features.
pub async fn prompt(
    model: &AutoTransformerModel,
    image: &RgbImage,
    bos: u32,
    suffix: &[u32],
) -> Result<PreparedPrompt> {
    let owner = model.image_input().context("missing visual component")?;
    let mut tokens = vec![U24::new(bos)];
    tokens.extend(owner.placeholder_tokens());
    tokens.extend(suffix.iter().copied().map(U24::new));
    let plan = owner.plan(
        tokens,
        &[image.size()],
        ImageRequestLimits {
            max_images: 1,
            max_patch_rows: 256,
            max_context_tokens: 64,
            max_output_bytes: 2 << 20,
        },
    )?;
    let features = owner.encode(&plan, std::slice::from_ref(image)).await?;
    owner.prepare(plan, &features)
}

pub fn inference_options() -> ModelLoadOptions {
    ModelLoadOptions {
        images: Some(Default::default()),
        lanes: Some(DecoderConfig {
            max_seq_len: 64,
            ..Default::default()
        }),
        kv_format: Some(KvFormat::Bf16),
        ..Default::default()
    }
}

#[cfg(feature = "ggml")]
pub async fn qat_round_trip(
    checkpoint: &std::path::Path,
    scope: &str,
    image: &RgbImage,
    bos: u32,
    suffix: &[u32],
) -> Result<()> {
    use anyhow::ensure;
    use clumsy_nn::{
        AdamW,
        AdamWConfig,
        DType,
        Device,
        LoadMode,
        QatExport,
        QuantizedFormat,
        SourceArchive,
        Tensor,
        VarBuilder,
        VarStore,
    };
    use clumsy_transformer::{
        Logits,
        TransformerModel,
    };
    let weight = format!("{scope}.weight");
    let format = QuantizedFormat::Q8_0;
    let device = Device::from_env()?;
    let forward = async |model: &AutoTransformerModel| -> Result<Tensor> {
        let input = prompt(model, image, bos, suffix).await?;
        let logits = model.forward_prepared(&input, Logits::All).await?;
        // The last input is the labeled answer; the preceding row predicts it.
        logits.narrow(0, input.tokens().len() - 2, 1)
    };
    let dense = AutoTransformerModel::load_with_options(checkpoint, device.clone(), inference_options()).await?;
    let baseline = to_le_bytes(&forward(&dense).await?).await?;
    let qat = AutoTransformerModel::load_with_options(
        checkpoint,
        device.clone(),
        ModelLoadOptions {
            mode: LoadMode::Training,
            weight_qat: [Box::from(scope)].into(),
            weight_qat_format: Some(format),
            images: Some(Default::default()),
            ..Default::default()
        },
    )
    .await?;
    let params = qat.parameters()?;
    ensure!(params.len() == 1);
    let master = params.get(&weight)?.variable().tensor().clone();
    let before = forward(&qat).await?;
    let initial = to_le_bytes(&before).await?;
    ensure!(initial != baseline, "visual QAT bypassed the encoded forward");
    let answer = U24::new(*suffix.last().context("missing labeled answer")?);
    let target = Tensor::from_slice_on(&[answer], &[1], &device).await?;
    let grads = backward(
        &cross_entropy(&before.to_dtype(DType::F32).await?, &target, -1, Reduction::Mean).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    ensure!(grads.get(&master)?.context("visual master gradient")?.dtype() == DType::F32);
    let mut opt = AdamW::new(
        params,
        AdamWConfig {
            learning_rate: 0.05,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    ensure!(opt.step(&grads).await? == 1);
    let trained = to_le_bytes(&forward(&qat).await?).await?;
    ensure!(trained != initial, "visual update did not reach the answer logits");

    let dir = super::peft::Directory(
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("visual-qat-{}", std::process::id())),
    );
    std::fs::create_dir(&dir.0)?;
    let path = dir.0.join("deploy.safetensors");
    ensure!(
        qat.export(&path, clumsy_transformer::TransformerExport::Qat(QatExport::Full))
            .await?
            .quantized_tensors
            == 1
    );
    let mut original = SourceArchive::open(checkpoint).await?;
    let mut deployed = SourceArchive::open(&path).await?;
    let inventory = deployed.inspect_state()?;
    ensure!(inventory.state_info(&weight)?.encoding == Some(format));
    for entry in inventory.state.iter().filter(|e| e.name.as_ref() != weight) {
        let range = deployed.range(&entry.name)?;
        let mut saved = vec![0; range.len()];
        deployed.read_range(&range, &mut saved).await?;
        let range = original.range(&entry.name)?;
        let mut frozen = vec![0; range.len()];
        original.read_range(&range, &mut frozen).await?;
        ensure!(saved == frozen, "changed frozen weight {}", entry.name);
    }
    let restored =
        AutoTransformerModel::from_checkpoint(SourceArchive::open(&path).await?, device, inference_options()).await?;
    let result = forward(&restored).await?;
    ensure!(
        !result.requires_grad() && to_le_bytes(&result).await? == trained,
        "deployment logits differ"
    );
    Ok(())
}
