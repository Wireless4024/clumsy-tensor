//! Weight and input backward checks on decoded floating-point pixels.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    BF16,
    DType,
    Device,
    Parameters,
    Tensor,
    VarBuilder,
    VarStore,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation;
use clumsy_transformer::{
    U24,
    image::RgbImage,
    qwen::{
        image2_1::{
            dit::{
                ReferenceImage,
                Transformer,
            },
            vae::{
                Decoder,
                Encoder,
            },
        },
        qwen3_vl::{
            TextEncoder,
            vision::{
                ImageProcessor,
                VisionEncoder,
            },
        },
    },
};
use std::path::{
    Path,
    PathBuf,
};
#[path = "support/lora.rs"]
mod lora;
#[path = "support/peft.rs"]
mod peft;

async fn nonzero(name: &str, g: &Tensor) -> Result<()> {
    let h = g
        .to_dtype(DType::F32)
        .await?
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?;
    let values = h.as_slice::<f32>()?;
    let count = values.iter().filter(|&&x| x != 0.).count();
    ensure!(
        count != 0 && values.iter().all(|x| x.is_finite()),
        "invalid {name} gradient"
    );
    eprintln!("{name}: {count}/{} nonzero, all finite", values.len());
    Ok(())
}

async fn visual_prompt(checkpoint: &Path, device: &Device) -> Result<(Tensor, Parameters, Parameters)> {
    let vision = VisionEncoder::load_for_training(checkpoint, device.clone(), None).await?;
    let text = TextEncoder::load_for_training(checkpoint, None, device.clone(), None).await?;
    let proc = ImageProcessor::from_json(serde_json::from_slice(&std::fs::read(
        checkpoint.join("preprocessor_config.json"),
    )?)?)?;
    let rgb = RgbImage::new([8, 8], (0..192).map(|i| ((i * 7 + 3) % 251) as u8).collect())?;
    let features = vision.encode(&proc.prepare(&[rgb], device, 1 << 20).await?).await?;
    let ids = [1, 28, 30, 30, 30, 30, 29, 4, 5].map(U24::new);
    let rows = text
        .encode_visuals(&ids, std::slice::from_ref(&(2..6)), std::slice::from_ref(&features))
        .await?;
    Ok((rows, vision.parameters()?, text.parameters()?))
}

async fn fixed_rgba(device: &Device, width: usize) -> Result<Tensor> {
    Tensor::from_slice_on(
        &(0..4 * 32 * width)
            .map(|i| ((i * 7 + 3) % 251) as f32 / 250.)
            .collect::<Vec<_>>(),
        &[4, 32, width],
        device,
    )
    .await
}

#[clumsy_compute_macros::test]
#[ignore = "requires a seeded complete BF16 Qwen-Image 2.1 VAE"]
async fn fixed_rgba_pointwise_adapters() -> Result<()> {
    let device = Device::from_env()?;
    let vae = std::env::var("CLUMSY_IMAGE21_GRAD_VAE")?;
    let rgba = fixed_rgba(&device, 48).await?;
    let latents = Encoder::load(&vae, device.clone())
        .await?
        .encode(&rgba, Default::default())
        .await?;
    // Each half's quantization projection, both attention projections and the shortcut of a stage that changes width.
    for scope in [
        "quant_conv",
        "encoder.mid_block.attentions.0.to_qkv",
        "encoder.mid_block.attentions.0.proj",
        "encoder.down_blocks.1.resnets.0.conv_shortcut",
    ] {
        let encoder = Encoder::load_for_training(&vae, device.clone(), Some(lora::config(scope))).await?;
        lora::qualify(scope, encoder.parameters()?, &latents, async || {
            encoder.encode(&rgba, Default::default()).await
        })
        .await?;
    }

    // Keep the input latents fixed so that only the decoder adapter can change the pixels.
    let pixels = Decoder::load(&vae, device.clone())
        .await?
        .decode(&latents, Default::default())
        .await?;
    for scope in [
        "post_quant_conv",
        "decoder.mid_block.attentions.0.to_qkv",
        "decoder.mid_block.attentions.0.proj",
        "decoder.up_blocks.2.resnets.0.conv_shortcut",
    ] {
        let decoder = Decoder::load_for_training(&vae, device.clone(), Some(lora::config(scope))).await?;
        lora::qualify(scope, decoder.parameters()?, &pixels, async || {
            decoder.decode(&latents, Default::default()).await
        })
        .await?;
    }

    // A wider kernel mixes neighbouring positions, which the channel-wise factors cannot express.
    let refused = Decoder::load_for_training(&vae, device, Some(lora::config("decoder.conv_in")))
        .await
        .err()
        .context("a 3×3 convolution accepted channel-wise factors")?;
    ensure!(
        format!("{refused:#}").contains("adapter-capable"),
        "unexpected refusal: {refused:#}"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a seeded complete BF16 Qwen-Image 2.1 VAE"]
async fn fixed_rgba_decoder_adapter_reload() -> Result<()> {
    const SCOPE: &str = "post_quant_conv";
    let device = Device::from_env()?;
    let vae = std::env::var("CLUMSY_IMAGE21_GRAD_VAE")?;
    let rgba = fixed_rgba(&device, 32).await?;
    let latents = Encoder::load(&vae, device.clone())
        .await?
        .encode(&rgba, Default::default())
        .await?;
    let base = to_le_bytes(
        &Decoder::load(&vae, device.clone())
            .await?
            .decode(&latents, Default::default())
            .await?,
    )
    .await?;
    let config = lora::config(SCOPE);
    let decoder = Decoder::load_for_training(&vae, device.clone(), Some(config.clone())).await?;
    let params = decoder.parameters()?;
    assert_eq!(params.len(), 2);
    let b = params.get("post_quant_conv.lora.b.weight")?.variable().clone();
    let initial = to_le_bytes(b.tensor()).await?;
    let reconstruction = decoder.decode(&latents, Default::default()).await?;
    assert_eq!(to_le_bytes(&reconstruction).await?, base);
    let loss = reconstruction
        .to_dtype(DType::F32)
        .await?
        .sub(&rgba)
        .await?
        .sqr()
        .await?
        .mean(.., false)
        .await?;
    let grads = backward(&loss, None, BackwardMode::Detached).await?;
    nonzero(SCOPE, grads.get(b.tensor())?.context("missing post-quant B gradient")?).await?;
    let mut optimizer = AdamW::new(
        params.clone(),
        AdamWConfig {
            learning_rate: 0.05,
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    assert_eq!(optimizer.step(&grads).await?, 2);
    assert_ne!(to_le_bytes(b.tensor()).await?, initial);
    let trained = to_le_bytes(&decoder.decode(&latents, Default::default()).await?).await?;
    assert_ne!(trained, base);
    let dir = peft::Directory(
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("vae-post-quant-{}", std::process::id())),
    );
    let factors = clumsy_nn::LoraFactors::from_parameters(&config, &params).await?;
    clumsy_nn::peft::save(&dir.0, &config, &factors, None, None).await?;
    b.mutable().set(&creation::full_like(b.tensor(), 0.).await?).await?;
    assert_eq!(
        to_le_bytes(&decoder.decode(&latents, Default::default()).await?).await?,
        base
    );
    let file = clumsy_nn::peft::AdapterFile::open(&dir.0).await?;
    let frozen = Decoder::load_with_adapter(&vae, device, &file).await?;
    assert!(frozen.parameters().is_err());
    let pixels = frozen.decode(&latents, Default::default()).await?;
    assert!(!pixels.requires_grad());
    assert_eq!(to_le_bytes(&pixels).await?, trained);
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "requires a seeded complete BF16 Qwen-Image 2.1 VAE"]
async fn fixed_rgba_decoder_pointwise_qat() -> Result<()> {
    use clumsy_nn::SourceArchive;
    use clumsy_tensor::QuantizedFormat::Q8_0;
    const WEIGHT: &str = "post_quant_conv.weight";
    let device = Device::from_env()?;
    let vae = PathBuf::from(std::env::var("CLUMSY_IMAGE21_GRAD_VAE")?);
    let rgba = fixed_rgba(&device, 32).await?;
    let latents = Encoder::load(&vae, device.clone())
        .await?
        .encode(&rgba, Default::default())
        .await?;
    let bare = to_le_bytes(
        &Decoder::load(&vae, device.clone())
            .await?
            .decode(&latents, Default::default())
            .await?,
    )
    .await?;
    let decoder = Decoder::load_for_post_quant_qat(&vae, device.clone(), clumsy_nn::QuantizedFormat::Q8_0).await?;
    let params = decoder.parameters()?;
    assert_eq!(params.len(), 1);
    let master = params.get(WEIGHT)?.variable().tensor().clone();
    assert_eq!(master.shape(), [64, 64, 1, 1]);
    let initial = to_le_bytes(&master).await?;
    let pixels = decoder.decode(&latents, Default::default()).await?;
    let before = to_le_bytes(&pixels).await?;
    assert_ne!(before, bare, "training forward bypassed the encoder");
    let loss = pixels
        .to_dtype(DType::F32)
        .await?
        .sub(&rgba)
        .await?
        .sqr()
        .await?
        .mean(.., false)
        .await?;
    let grads = backward(&loss, None, BackwardMode::Detached).await?;
    nonzero(
        WEIGHT,
        grads.get(&master)?.context("missing pointwise master gradient")?,
    )
    .await?;
    let mut optimizer = AdamW::new(
        params,
        AdamWConfig {
            learning_rate: 0.01,
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    assert_eq!(optimizer.step(&grads).await?, 1);
    assert_ne!(to_le_bytes(&master).await?, initial);
    let trained = to_le_bytes(&decoder.decode(&latents, Default::default()).await?).await?;
    assert_ne!(trained, before);

    let dir =
        peft::Directory(PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("vae-qat-{}", std::process::id())));
    std::fs::create_dir(&dir.0)?;
    let file = dir.0.join("decoder.safetensors");
    decoder.save_weight_qat(&file).await?;
    let mut saved = SourceArchive::open(&file).await?;
    let mut base = SourceArchive::open(vae.join("diffusion_pytorch_model.safetensors")).await?;
    let state = saved.inspect_state()?;
    let kernel = state.state_info(WEIGHT)?;
    assert_eq!(kernel.shape, [64, 64, 1, 1]);
    assert_eq!(kernel.encoding, Some(Q8_0));
    let rows = clumsy_tensor::quantized::encoded_bytes(
        &clumsy_tensor::quantized::quantize_weight_training(&master.detach().reshape(&[64, 64])?, Q8_0).await?,
    )
    .await?;
    for info in state.state {
        let read = async |a: &mut SourceArchive<'_>| -> Result<Vec<u8>> {
            let range = a.range(&info.name)?;
            let mut bytes = vec![0; range.len()];
            a.read_range(&range, &mut bytes).await?;
            Ok(bytes)
        };
        assert_eq!(info.dtype, DType::BF16);
        if info.name.as_ref() == WEIGHT {
            assert_eq!(read(&mut saved).await?, rows);
        } else {
            assert!(info.encoding.is_none());
            assert_eq!(read(&mut saved).await?, read(&mut base).await?, "{}", info.name);
        }
    }
    let frozen = Decoder::load(&file, device).await?;
    assert!(frozen.parameters().is_err());
    let reopened = frozen.decode(&latents, Default::default()).await?;
    assert!(!reopened.requires_grad());
    assert_eq!(to_le_bytes(&reopened).await?, trained);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a seeded complete BF16 Qwen-Image 2.1 VAE"]
async fn fixed_rgba_reconstruction_backward() -> Result<()> {
    let device = Device::from_env()?;
    let vae = std::env::var("CLUMSY_IMAGE21_GRAD_VAE")?;
    let rgba = fixed_rgba(&device, 32).await?;
    {
        let encoder = Encoder::load(&vae, device.clone()).await?;
        let decoder = Decoder::load(&vae, device.clone()).await?;
        ensure!(encoder.parameters().is_err() && decoder.parameters().is_err());
        let latents = encoder.encode(&rgba, Default::default()).await?;
        ensure!(!latents.requires_grad() && !decoder.decode(&latents, Default::default()).await?.requires_grad());
    }
    let encoder = Encoder::load_for_training(&vae, device.clone(), None).await?;
    let decoder = Decoder::load_for_training(&vae, device.clone(), None).await?;
    let latents = encoder.encode(&rgba, Default::default()).await?;
    ensure!(latents.requires_grad() && latents.shape() == [64, 2, 2]);
    let reconstruction = decoder.decode(&latents, Default::default()).await?;
    ensure!(reconstruction.requires_grad() && reconstruction.shape() == rgba.shape());
    let loss = reconstruction
        .to_dtype(DType::F32)
        .await?
        .sub(&rgba)
        .await?
        .sqr()
        .await?
        .mean(.., false)
        .await?;
    let mse = loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
    ensure!(mse.is_finite() && mse > 0.);
    let grads = backward(&loss, None, BackwardMode::Detached).await?;
    let mut params = encoder.parameters()?;
    let decoder_params = decoder.parameters()?;
    // The still-image topology skips the temporal convolution pairs in both halves.
    ensure!(
        (params.len(), decoder_params.len()) == (98, 128),
        "first-frame inventory: {} encoder, {} decoder",
        params.len(),
        decoder_params.len()
    );
    params.extend(decoder_params)?;
    let mut active = 0;
    for p in &params {
        let weight = p.variable().tensor();
        let grad = grads
            .get(weight)?
            .with_context(|| format!("missing gradient for {}", p.name()))?;
        ensure!(
            grad.shape() == weight.shape() && grad.dtype() == DType::BF16,
            "gradient layout: {}",
            p.name()
        );
        let host = grad
            .to_dtype(DType::F32)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .contiguous()
            .await?;
        let values = host.as_slice::<f32>()?;
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite gradient: {}", p.name());
        active += usize::from(values.iter().any(|&x| x != 0.));
    }
    let first = params.get("encoder.conv_in.weight")?.variable().tensor();
    let last = params.get("decoder.conv_out.weight")?.variable().tensor();
    nonzero(
        "encoder.conv_in.weight",
        grads.get(first)?.context("encoder input convolution")?,
    )
    .await?;
    nonzero(
        "decoder.conv_out.weight",
        grads.get(last)?.context("decoder output convolution")?,
    )
    .await?;
    let before = (to_le_bytes(first).await?, to_le_bytes(last).await?);
    let mut optimizer = AdamW::new(
        params.clone(),
        AdamWConfig {
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device),
    )
    .await?;
    let stepped = optimizer.step(&grads).await?;
    ensure!(
        stepped == params.len() && to_le_bytes(first).await? != before.0 && to_le_bytes(last).await? != before.1,
        "missing reconstruction update"
    );
    eprintln!(
        "reconstruction MSE={mse}; {active}/{} gradients nonzero, all finite; AdamW stepped {stepped}, encoder.conv_in.weight and decoder.conv_out.weight changed",
        params.len()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires local DiT and complete BF16 VAE; optional width-matched seeded Qwen3-VL"]
async fn decoded_edit_gradients() -> Result<()> {
    let device = Device::from_env()?;
    let dit = Transformer::load(std::env::var("CLUMSY_IMAGE21_GRAD_COMPONENT")?, device.clone()).await?;
    let vae = PathBuf::from(std::env::var("CLUMSY_IMAGE21_GRAD_VAE")?);
    let encoder = Encoder::load(&vae, device.clone()).await?;
    let decoder = Decoder::load(&vae, device.clone()).await?;
    let rgba = Tensor::from_slice_on(
        &(0..4 * 64 * 64)
            .map(|i| ((i * 7 + 3) % 251) as f32 / 250.)
            .collect::<Vec<_>>(),
        &[4, 64, 64],
        &device,
    )
    .await?
    .with_grad()?;
    let reference = encoder
        .encode(&rgba, Default::default())
        .await
        .context("VAE reference encode")?;
    let pattern = |n: usize| {
        (0..n)
            .map(|i| BF16::from_f32(((i % 31) as f32 - 15.) / 16.))
            .collect::<Vec<_>>()
    };
    let target = Tensor::from_slice_on(&pattern(256), &[64, 2, 2], &device)
        .await?
        .with_grad()?;
    let width = dit.config().context_in_dim;
    let (rows, params) = if let Some(ck) = std::env::var_os("CLUMSY_IMAGE21_GRAD_VL") {
        let (rows, vision, text) = visual_prompt(Path::new(&ck), &device).await?;
        (rows, Some((vision, text)))
    } else {
        (
            Tensor::from_slice_on(&pattern(9 * width), &[9, width], &device)
                .await?
                .with_grad()?,
            None,
        )
    };
    let velocity = dit
        .velocity(
            &target,
            &rows,
            &[ReferenceImage {
                latents: &reference,
                slots: 2..6,
            }],
            0.5,
        )
        .await
        .context("edit velocity")?;
    // A single Euler step, keeping the scheduler's F32 arithmetic without a mutable session or prefix cache.
    let next = target
        .to_dtype(DType::F32)
        .await?
        .sub(&velocity.to_dtype(DType::F32).await?.mul_scalar(0.5f32).await?)
        .await?
        .to_dtype(DType::BF16)
        .await?;
    let decoded = decoder
        .decode(&next, Default::default())
        .await
        .context("VAE decode")?
        .to_dtype(DType::F32)
        .await?;
    let loss = decoded.sqr().await?.mean(.., false).await?;
    let value = loss.to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
    ensure!(
        value.is_finite() && loss.requires_grad(),
        "invalid decoded loss {value}"
    );
    eprintln!(
        "decoded RGBA loss={value}, DiT layers={}, context width={width}",
        dit.config().num_layers
    );
    let grads = backward(&loss, None, BackwardMode::Detached)
        .await
        .context("decoded edit backward")?;
    for (name, input) in [("target latent", &target), ("reference RGBA", &rgba)] {
        nonzero(
            name,
            grads.get(input)?.with_context(|| format!("missing {name} gradient"))?,
        )
        .await?;
    }
    if let Some((vision, text)) = params {
        for (group, name) in [
            (&vision, "model.visual.merger.linear_fc2.weight"),
            (&vision, "model.visual.deepstack_merger_list.0.linear_fc2.weight"),
            (&text, "model.language_model.layers.1.self_attn.q_proj.weight"),
        ] {
            let p = group
                .iter()
                .find(|p| p.name() == name)
                .with_context(|| format!("missing {name}"))?;
            nonzero(
                name,
                grads
                    .get(p.variable().tensor())?
                    .with_context(|| format!("missing {name} gradient"))?,
            )
            .await?;
        }
    } else {
        let g = grads.get(&rows)?.context("missing conditioning gradient")?;
        nonzero("conditioning", g).await?;
        ensure!(
            g.narrow(0, 2, 4)?
                .to_dtype(DType::F32)
                .await?
                .to_device(&Device::Cpu)
                .await?
                .contiguous()
                .await?
                .as_slice::<f32>()?
                .iter()
                .all(|&v| v == 0.),
            "replaced image slots contributed directly"
        );
    }
    Ok(())
}
