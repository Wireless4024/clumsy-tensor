//! Stock GGUF names/layouts compared with the same packed arithmetic on native weight names.
#![cfg(feature = "ggml")]
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    BF16,
    DType,
    Device,
    GgufArchive,
    QuantizedFormat,
    Result,
    SourceArchive,
    Tensor,
    U24,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use clumsy_transformer::ResidentOptions;
use clumsy_transformer::qwen::{
    image2_1::{
        dit::{
            TrainingWeights,
            Transformer,
        },
        pipeline::{
            ComponentSource,
            Event,
            GenerateOptions,
            Pipeline,
            Sources,
        },
    },
    qwen3_vl::{
        Config,
        TextEncoder,
    },
};
use safetensors::tensor::SafeTensors;
use std::{
    collections::BTreeMap,
    path::{
        Path,
        PathBuf,
    },
};
mod fixtures;
#[path = "support/lora.rs"]
mod lora;
#[path = "support/replay.rs"]
mod replay;

struct Directory(PathBuf);
impl Directory {
    fn new() -> Result<Self> {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../target")
            .join(format!("qwen-image-stock-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone)]
struct Entry {
    name: String,
    shape: Vec<usize>,
    kind: u32,
    bytes: Vec<u8>,
}
fn string(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend(text.as_bytes());
}
fn gguf(entries: &[Entry], config: Option<&Config>) -> Vec<u8> {
    let mut metadata = Vec::new();
    let mut count = 0u64;
    if let Some(c) = config {
        string(&mut metadata, "general.architecture");
        metadata.extend(8u32.to_le_bytes());
        string(&mut metadata, "qwen3vl");
        count += 1;
        for (name, value) in [
            ("block_count", c.decoder.num_hidden_layers),
            ("context_length", c.decoder.max_position_embeddings),
            ("embedding_length", c.embedding.hidden_size),
            ("feed_forward_length", c.layer.intermediate_size),
            ("attention.head_count", c.layer.num_attention_heads),
            ("attention.head_count_kv", c.layer.num_key_value_heads),
            ("attention.key_length", c.layer.head_dim),
            ("attention.value_length", c.layer.head_dim),
        ] {
            string(&mut metadata, &format!("qwen3vl.{name}"));
            metadata.extend(4u32.to_le_bytes());
            metadata.extend((value as u32).to_le_bytes());
            count += 1;
        }
        for (name, value) in [
            ("rope.freq_base", c.rope.rope_theta),
            ("attention.layer_norm_rms_epsilon", c.layer.rms_norm_eps),
        ] {
            string(&mut metadata, &format!("qwen3vl.{name}"));
            metadata.extend(6u32.to_le_bytes());
            metadata.extend(value.to_le_bytes());
            count += 1;
        }
        if let Some(sections) = c.rope.mrope_section {
            string(&mut metadata, "qwen3vl.rope.dimension_sections");
            metadata.extend(9u32.to_le_bytes());
            metadata.extend(5u32.to_le_bytes());
            metadata.extend(4u64.to_le_bytes());
            for section in sections.into_iter().chain([0]) {
                metadata.extend((section as i32).to_le_bytes());
            }
            count += 1;
        }
    }
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((entries.len() as u64).to_le_bytes());
    out.extend(count.to_le_bytes());
    out.extend(metadata);
    let mut offset = 0usize;
    for e in entries {
        string(&mut out, &e.name);
        out.extend((e.shape.len() as u32).to_le_bytes());
        for &dim in e.shape.iter().rev() {
            out.extend((dim as u64).to_le_bytes());
        }
        out.extend(e.kind.to_le_bytes());
        out.extend((offset as u64).to_le_bytes());
        offset = (offset + e.bytes.len()).next_multiple_of(32);
    }
    out.resize(out.len().next_multiple_of(32), 0);
    for e in entries {
        out.extend(&e.bytes);
        out.resize(out.len().next_multiple_of(32), 0);
    }
    out
}
fn f32_storage(bytes: &[u8]) -> Vec<u8> {
    // One F32 mantissa bit makes storage non-BF16-exact, but still rounds to
    // the original BF16 value. A forgotten cast changes the reference boundary.
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|b| ((u32::from(u16::from_le_bytes([b[0], b[1]])) << 16) + 1).to_le_bytes())
        .collect()
}
async fn native_entries(path: &Path) -> Result<Vec<Entry>> {
    let source = SourceArchive::open(path).await?;
    let state = source.inspect_state()?;
    let bytes = std::fs::read(path)?;
    let file = SafeTensors::deserialize(&bytes)?;
    state
        .state
        .into_iter()
        .map(|s| {
            let view = file.tensor(&s.name)?;
            Ok(Entry {
                name: s.name.to_string(),
                shape: s.shape,
                kind: if s.encoding.is_some() {
                    8
                } else {
                    ensure!(s.dtype == DType::BF16, "expected fixture BF16");
                    30
                },
                bytes: view.data().to_vec(),
            })
        })
        .collect()
}
fn encoder_name(name: &str) -> Result<String> {
    let local = name
        .strip_prefix("model.language_model.")
        .context("expected fixture text prefix")?;
    if local == "embed_tokens.weight" {
        return Ok("token_embd.weight".into());
    }
    let (layer, suffix) = local
        .strip_prefix("layers.")
        .context("expected decoder layer")?
        .split_once('.')
        .context("expected layer index")?;
    let stored = match suffix {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        _ => anyhow::bail!("unexpected fixture weight {local}"),
    };
    Ok(format!("blk.{layer}.{stored}"))
}
struct Prepared {
    directory: Directory,
    encoder: Config,
    dit: clumsy_transformer::qwen::image2_1::dit::Config,
}
async fn prepare_encoder(root: &Path, extra: Option<Entry>) -> Result<Config> {
    let dense = TextEncoder::load(fixtures::fixture("qwen3_vl").join("text_encoder"), Device::Cpu).await?;
    let encoder = dense.config().clone();
    let native = root.join("encoder-native.safetensors");
    dense
        .placement()
        .export(
            &native,
            clumsy_nn::ExportRequest::File {
                buffer_bytes: 4096,
                metadata: &BTreeMap::new(),
                encoding: clumsy_nn::EncodingPolicy::Selected {
                    format: QuantizedFormat::Q8_0,
                    select: |name| name.ends_with("_proj.weight"),
                },
                observer: None,
            },
        )
        .await?;
    drop(dense);
    let mut expected = native_entries(&native).await?;
    let mut entries = expected.clone();
    for (actual, reference) in entries.iter_mut().zip(&mut expected) {
        actual.name = encoder_name(&actual.name)?;
        if actual.name == "token_embd.weight" {
            let dense = from_le_bytes(&actual.bytes, DType::BF16, &actual.shape, &Device::Cpu).await?;
            let packed = clumsy_tensor::quantized::quantize::<clumsy_compute::encoding::Q8_0>(&dense).await?;
            actual.kind = 8;
            actual.bytes = clumsy_tensor::quantized::encoded_bytes(&packed).await?;
            reference.bytes = to_le_bytes(&clumsy_tensor::quantized::dequantize::<BF16>(&packed).await?).await?;
        } else if actual.kind == 30 {
            actual.kind = 0;
            actual.bytes = f32_storage(&actual.bytes);
        }
    }
    // Native names, a pre-decoded embedding and BF16 norms isolate the stock
    // layout conversion without changing the arithmetic of the Q8 projections.
    std::fs::write(root.join("encoder-expected.gguf"), gguf(&expected, None))?;
    entries.extend(extra);
    std::fs::write(root.join("encoder.gguf"), gguf(&entries, Some(&encoder)))?;
    Ok(encoder)
}
async fn prepare_dit(root: &Path) -> Result<clumsy_transformer::qwen::image2_1::dit::Config> {
    let dense = Transformer::load(fixtures::fixture("qwen_image21_dit").join("transformer"), Device::Cpu).await?;
    let dit = dense.config().clone();
    let native = root.join("dit-native.safetensors");
    dense
        .placement()
        .export(
            &native,
            clumsy_nn::ExportRequest::File {
                buffer_bytes: 4096,
                metadata: &BTreeMap::new(),
                encoding: clumsy_nn::EncodingPolicy::Selected {
                    format: QuantizedFormat::Q8_0,
                    select: |name| {
                        !name.starts_with("txt_in.")
                            && name != "img_in.weight"
                            && name != "norm_out.linear.weight"
                            && !name.contains(".norm_q.")
                            && !name.contains(".norm_k.")
                    },
                },
                observer: None,
            },
        )
        .await?;
    drop(dense);
    let original = native_entries(&native).await?;
    std::fs::write(root.join("dit-expected.gguf"), gguf(&original, None))?;
    let mut entries = Vec::new();
    for value in &original {
        if value.name.ends_with("img_mlp.proj.weight") {
            continue;
        }
        let mut value = value.clone();
        if let Some(module) = value.name.strip_suffix("gate_layer.weight") {
            let up = original
                .iter()
                .find(|e| e.name == format!("{module}proj.weight"))
                .unwrap();
            assert_eq!(value.kind, 8);
            assert_eq!(up.kind, 8);
            value.name = format!("{module}gate_up.weight");
            value.shape[0] *= 2;
            value.bytes.extend(&up.bytes);
        } else if value.name.contains(".norm_q.")
            || value.name.contains(".norm_k.")
            || value.name == "norm_out.linear.weight"
        {
            value.kind = 0;
            value.bytes = f32_storage(&value.bytes);
        }
        value.name = format!("model.diffusion_model.{}", value.name);
        entries.push(value);
    }
    std::fs::write(root.join("dit.gguf"), gguf(&entries, None))?;
    Ok(dit)
}
async fn prepare() -> Result<Prepared> {
    let directory = Directory::new()?;
    let encoder = prepare_encoder(&directory.0, None).await?;
    let dit = prepare_dit(&directory.0).await?;
    for (name, source) in [
        (
            "text-config",
            fixtures::fixture("qwen3_vl").join("text_encoder/config.json"),
        ),
        (
            "dit-config",
            fixtures::fixture("qwen_image21_dit").join("transformer/config.json"),
        ),
        (
            "vae-config",
            fixtures::fixture("qwen_image21_vae").join("vae/config.json"),
        ),
    ] {
        std::fs::create_dir(directory.0.join(name))?;
        std::fs::copy(source, directory.0.join(name).join("config.json"))?;
    }
    Ok(Prepared {
        directory,
        encoder,
        dit,
    })
}
#[clumsy_compute_macros::test]
#[ignore = "requires generated Qwen3-VL text weights"]
async fn stock_gguf_lora_conditioning() -> Result<()> {
    const SCOPE: &str = "model.language_model.layers.0.self_attn.o_proj";
    let directory = Directory::new()?;
    // An exact bare tensor is not the GGUF text tower, even if native checkpoints
    // can select that scope. It cannot serve as an embedding for this model.
    let unrelated = Entry {
        name: "embed_tokens.weight".into(),
        shape: vec![1],
        kind: 0,
        bytes: 7f32.to_le_bytes().to_vec(),
    };
    let config = prepare_encoder(&directory.0, Some(unrelated)).await?;
    let weights = directory.0.join("encoder.gguf");
    let shape = vec![config.embedding.vocab_size, config.embedding.hidden_size];
    let physical = Entry {
        name: "token_embd.weight".into(),
        bytes: vec![0; shape.iter().product::<usize>() * 4],
        shape,
        kind: 0,
    };
    let shadow = Entry {
        name: "model.language_model.embed_tokens.weight".into(),
        ..physical.clone()
    };
    let bytes = gguf(&[physical, shadow], Some(&config));
    let archive = GgufArchive::from_bytes(&bytes)?;
    let header_error = config.validate_gguf(&archive).unwrap_err().to_string();
    assert!(header_error.contains("ambiguous weight"), "{header_error}");
    assert_eq!(
        archive.into_inference_weight_source().err().unwrap().to_string(),
        header_error
    );
    let ck = fixtures::fixture("qwen3_vl").join("text_encoder");
    let device = Device::from_env()?;
    let error = TextEncoder::load_for_training(&ck, Some(&weights), device.clone(), None)
        .await
        .err()
        .context("full-base GGUF training must fail")?;
    assert!(error.to_string().contains("dense BF16"), "{error:#}");
    let tokens = [1, 3, 3, 7].map(U24::new);
    let baseline = TextEncoder::from_archive(
        config,
        GgufArchive::open(&weights).await?.into_inference_weight_source()?,
        device.clone(),
        ResidentOptions::default(),
    )
    .await?
    .encode(&tokens)
    .await?;
    let model = TextEncoder::load_for_training(&ck, Some(&weights), device, Some(lora::config(SCOPE))).await?;
    lora::qualify(SCOPE, model.parameters()?, &baseline, async || {
        model.encode(&tokens).await
    })
    .await
}
async fn stock_dit_directory(root: &Path) -> Result<clumsy_transformer::qwen::image2_1::dit::Config> {
    let config = prepare_dit(root).await?;
    std::fs::rename(root.join("dit.gguf"), root.join("model.gguf"))?;
    std::fs::copy(
        fixtures::fixture("qwen_image21_dit").join("transformer/config.json"),
        root.join("config.json"),
    )?;
    Ok(config)
}

#[clumsy_compute_macros::test]
#[ignore = "requires generated Qwen Image 2.1 DiT weights and velocity inputs"]
async fn stock_gguf_qat_velocity() -> Result<()> {
    use clumsy_nn::{
        AdamW,
        AdamWConfig,
        QatExport,
        VarBuilder,
        VarStore,
        no_grad,
    };
    let directory = Directory::new()?;
    let root = &directory.0;
    let config = stock_dit_directory(root).await?;
    let device = Device::from_env()?;
    let train = |name: &str| {
        Transformer::load_for_training(root, device.clone(), TrainingWeights::GgufQat([Box::from(name)].into()))
    };
    let err = train("transformer_blocks.0.img_mlp.gate_layer")
        .await
        .err()
        .context("selected a fused slice for replacement")?;
    ensure!(err.to_string().contains("whole GGUF tensor"), "{err:#}");
    let model = train("proj_out").await?;
    let params = model.parameters()?;
    const NAME: &str = "model.diffusion_model.proj_out.weight";
    ensure!(params.len() == 1, "unexpected trainable denoiser weights");
    let master = params.get(NAME)?.variable().tensor().clone();
    ensure!(master.dtype() == DType::BF16, "expected BF16 master");
    let before = to_le_bytes(&master).await?;
    let mut optimizer = AdamW::new(
        params,
        AdamWConfig {
            learning_rate: 0.01,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    let mut inputs =
        SourceArchive::open(fixtures::fixture("qwen_image21_dit").join("reference-bf16-cpu.safetensors")).await?;
    // A fixed flow-matching pair: clean = 0, so x(0.5) = noise/2 and the target velocity is noise.
    let noise = inputs.load_tensor("rect2x4.latents", &device).await?;
    let latent = noise.mul_scalar(BF16::from_f32(0.5)).await?;
    let text = inputs.load_tensor("rect2x4.conditioning", &device).await?;
    let velocity = model.velocity(&latent, &text, &[], 0.5).await?;
    let initial = to_le_bytes(&velocity).await?;
    let residual = velocity
        .to_dtype(DType::F32)
        .await?
        .sub(&noise.to_dtype(DType::F32).await?)
        .await?;
    let loss = residual.mul(&residual).await?.mean(.., false).await?;
    ensure!(
        optimizer
            .step(&backward(&loss, None, BackwardMode::Detached).await?)
            .await?
            == 1,
        "no denoiser update"
    );
    ensure!(to_le_bytes(&master).await? != before, "unchanged master");
    let expected = to_le_bytes(&no_grad(model.velocity(&latent, &text, &[], 0.5)).await?).await?;
    ensure!(initial != expected, "unchanged post-update velocity");

    let patch = root.join("patch.safetensors");
    let full = root.join("full.safetensors");
    ensure!(
        model
            .placement()
            .export(
                &patch,
                clumsy_nn::ExportRequest::Qat {
                    mode: QatExport::TrainableOnly,
                    metadata: &BTreeMap::new()
                }
            )
            .await?
            .tensors
            == 1
    );
    model
        .placement()
        .export(
            &full,
            clumsy_nn::ExportRequest::Qat {
                mode: QatExport::Full,
                metadata: &BTreeMap::new(),
            },
        )
        .await?;
    drop(model);
    let update = SourceArchive::open(patch).await?;
    ensure!(update.inspect_state()?.state_info(NAME)?.encoding == Some(clumsy_tensor::QuantizedFormat::Q8_0));
    let base = GgufArchive::open(root.join("model.gguf"))
        .await?
        .into_inference_weight_source()?;
    for source in [
        base.with_gguf_replacements(update).await?,
        SourceArchive::open(full).await?,
    ] {
        let reloaded = Transformer::from_archive(config.clone(), source, device.clone(), Default::default()).await?;
        ensure!(
            to_le_bytes(&reloaded.velocity(&latent, &text, &[], 0.5).await?).await? == expected,
            "reloaded velocity differs"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires generated Qwen Image 2.1 DiT weights and velocity inputs"]
async fn stock_gguf_lora_velocity() -> Result<()> {
    let directory = Directory::new()?;
    let root = &directory.0;
    stock_dit_directory(root).await?;
    let device = Device::from_env()?;
    let error = Transformer::load_for_training(root, device.clone(), TrainingWeights::Dense)
        .await
        .err()
        .context("full-base GGUF training must fail")?;
    assert!(error.to_string().contains("dense BF16"), "{error:#}");
    let mut inputs =
        SourceArchive::open(fixtures::fixture("qwen_image21_dit").join("reference-bf16-cpu.safetensors")).await?;
    let latents = inputs.load_tensor("rect2x4.latents", &device).await?;
    let text = inputs.load_tensor("rect2x4.conditioning", &device).await?;
    let baseline = Transformer::load(root, device.clone())
        .await?
        .velocity(&latents, &text, &[], 0.73)
        .await?;
    // Exercise both packed regions independently and the F32 projection rounded to BF16 at use.
    for scope in [
        "transformer_blocks.0.img_mlp.gate_layer",
        "transformer_blocks.0.img_mlp.proj",
        "norm_out.linear",
    ] {
        let model =
            Transformer::load_for_training(root, device.clone(), TrainingWeights::Lora(lora::config(scope))).await?;
        lora::qualify(scope, model.parameters()?, &baseline, async || {
            model.velocity(&latents, &text, &[], 0.73).await
        })
        .await?;
    }
    // Block replay rebuilds a block from the packed projections and both regions of the fused MLP weight.
    let run = async |replayed| -> Result<Vec<Vec<u8>>> {
        let adapters = clumsy_nn::LoraConfig {
            targets: [
                "transformer_blocks.0.attn.to_q",
                "transformer_blocks.0.img_mlp.gate_layer",
                "transformer_blocks.0.img_mlp.proj",
            ]
            .map(Box::<str>::from)
            .into(),
            rank: 4,
            alpha: 8.,
        };
        let mut model = Transformer::load_for_training(root, device.clone(), TrainingWeights::Lora(adapters)).await?;
        model.set_activation_checkpointing(replayed)?;
        replay::trajectory(model.parameters()?, &device, async || {
            let velocity = model.velocity(&latents, &text, &[], 0.73).await?;
            let values = velocity.to_dtype(DType::F32).await?;
            let loss = values.mul(&values).await?.mean(.., false).await?;
            Ok((velocity, loss))
        })
        .await
    };
    replay::same(&run(false).await?, &run(true).await?)
}
async fn exact_trace(actual: BTreeMap<String, Tensor>, expected: BTreeMap<String, Tensor>) -> Result<()> {
    assert_eq!(actual.keys().collect::<Vec<_>>(), expected.keys().collect::<Vec<_>>());
    for (name, actual) in actual {
        let expected = &expected[&name];
        assert_eq!(actual.shape(), expected.shape(), "{name}");
        assert_eq!(
            to_le_bytes(&actual).await?,
            to_le_bytes(expected).await?,
            "stock/native boundary {name}"
        );
    }
    Ok(())
}
async fn check(device: Device) -> Result<()> {
    let prepared = prepare().await?;
    let root = &prepared.directory.0;
    let source = GgufArchive::open(root.join("encoder.gguf")).await?;
    prepared.encoder.validate_gguf(&source)?;
    let mut wrong = prepared.encoder.clone();
    wrong.rope.rope_theta *= 2.;
    assert!(wrong.validate_gguf(&source).is_err());
    // Only config files exist at these locations; no original weight discovery
    // may run before using the explicit independently selected files.
    let sources = Sources::open_components(
        fixtures::fixture("qwen3_vl").join("processor"),
        ComponentSource {
            config: &root.join("text-config"),
            weights: Some(&root.join("encoder.gguf")),
        },
        ComponentSource {
            config: &root.join("dit-config"),
            weights: Some(&root.join("dit.gguf")),
        },
        ComponentSource {
            config: &root.join("vae-config"),
            weights: Some(&fixtures::fixture("qwen_image21_vae").join("vae/diffusion_pytorch_model.safetensors")),
        },
        fixtures::fixture("qwen_image21_scheduler").join("scheduler"),
    )
    .await?;
    assert!(sources.text_encoder.weights.is_gguf() && sources.transformer.weights.is_gguf());
    assert_eq!(sources.text_encoder.weights.stats().payload_bytes, 0);
    assert_eq!(sources.transformer.weights.stats().payload_bytes, 0);
    let actual = TextEncoder::from_archive(
        sources.text_encoder.config.clone(),
        sources.text_encoder.weights.fork(),
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let expected = TextEncoder::from_archive(
        prepared.encoder.clone(),
        GgufArchive::open(root.join("encoder-expected.gguf"))
            .await?
            .into_inference_weight_source()?,
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    for ids in [vec![0], vec![0, 3, 3, prepared.encoder.embedding.vocab_size - 1]] {
        let ids: Vec<_> = ids.into_iter().map(|id| U24::new(id as u32)).collect();
        let (mut a, mut b) = (BTreeMap::new(), BTreeMap::new());
        actual
            .encode_observed(&ids, |n, t| {
                a.insert(n.into(), t.clone());
            })
            .await?;
        expected
            .encode_observed(&ids, |n, t| {
                b.insert(n.into(), t.clone());
            })
            .await?;
        exact_trace(a, b).await?;
    }
    let bundle = actual.placement().resource_bundle()?;
    assert_eq!(
        bundle
            .backings
            .iter()
            .flat_map(|b| &b.members)
            .filter(|m| m.encoding.is_some())
            .count(),
        1 + 7 * prepared.encoder.decoder.num_hidden_layers
    );
    drop(actual);
    drop(expected);
    let actual = Transformer::from_archive(
        prepared.dit.clone(),
        GgufArchive::open(root.join("dit.gguf"))
            .await?
            .into_inference_weight_source()?,
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let expected = Transformer::from_archive(
        prepared.dit.clone(),
        GgufArchive::open(root.join("dit-expected.gguf"))
            .await?
            .into_inference_weight_source()?,
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let mut inputs =
        SourceArchive::open(fixtures::fixture("qwen_image21_dit").join("reference-bf16-cpu.safetensors")).await?;
    let latents = inputs.load_tensor("rect2x4.latents", &device).await?;
    let text = inputs.load_tensor("rect2x4.conditioning", &device).await?;
    let (mut a, mut b) = (BTreeMap::new(), BTreeMap::new());
    actual
        .velocity_observed(&latents, &text, &[], 0.73, |n, t| {
            a.insert(n.into(), t.clone());
        })
        .await?;
    expected
        .velocity_observed(&latents, &text, &[], 0.73, |n, t| {
            b.insert(n.into(), t.clone());
        })
        .await?;
    exact_trace(a, b).await?;
    let bundle = actual.placement().resource_bundle()?;
    assert!(
        !bundle
            .backings
            .iter()
            .flat_map(|b| &b.members)
            .any(|m| m.name.contains("gate_up"))
    );
    drop(actual);
    drop(expected);
    let mut pipeline = Pipeline::new(sources, device.clone(), ResidentOptions::default())?;
    let (mut live, mut loaded) = (None, 0);
    let output = pipeline
        .generate(
            "A red cube.",
            latents,
            GenerateOptions {
                steps: 2,
                ..GenerateOptions::new(24_576)
            },
            |event| {
                match event {
                    Event::Loaded { phase, .. } => {
                        assert!(live.replace(phase).is_none());
                        loaded += 1;
                    }
                    Event::Released { phase, .. } => {
                        assert_eq!(live.take(), Some(phase));
                    }
                    _ => (),
                }
                Ok(())
            },
        )
        .await?;
    assert_eq!(output.shape(), &[4, 32, 64]);
    assert!(live.is_none());
    assert_eq!(loaded, 3);
    device.synchronize().await?;
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "requires generated Qwen Image component fixtures"]
async fn cpu_stock_gguf_matches_native_boundaries() -> Result<()> {
    check(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated Qwen Image component fixtures"]
async fn cuda_stock_gguf_matches_native_boundaries() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check(device).await
}

async fn inference_loaders(device: Device, require_mmq: bool) -> Result<()> {
    let prepared = prepare().await?;
    let root = &prepared.directory.0;
    let weights = root.join("dit.gguf");
    let discovered = root.join("dit-discovery");
    std::fs::create_dir(&discovered)?;
    std::fs::copy(root.join("dit-config/config.json"), discovered.join("config.json"))?;
    std::fs::copy(&weights, discovered.join("model.gguf"))?;
    // An explicit GGUF must win without opening the stock index. For VAE
    // discovery the Diffusers file must win over a competing standard index.
    std::fs::write(
        root.join("dit-config/diffusion_pytorch_model.safetensors.index.json"),
        b"invalid",
    )?;
    let vae = root.join("vae-config");
    let vae_weights = fixtures::fixture("qwen_image21_vae").join("vae/diffusion_pytorch_model.safetensors");
    std::fs::copy(&vae_weights, vae.join("diffusion_pytorch_model.safetensors"))?;
    std::fs::write(vae.join("model.safetensors.index.json"), b"invalid")?;
    let explicit = Transformer::from_archive(
        prepared.dit.clone(),
        GgufArchive::open(&weights).await?.into_inference_weight_source()?,
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let mut inputs =
        SourceArchive::open(fixtures::fixture("qwen_image21_dit").join("reference-bf16-cpu.safetensors")).await?;
    let latents = inputs.load_tensor("wide8x10.latents", &device).await?;
    let text = inputs.load_tensor("wide8x10.conditioning", &device).await?;
    let mut expected = BTreeMap::new();
    explicit
        .velocity_observed(&latents, &text, &[], 0.5, |name, tensor| {
            expected.insert(name.to_owned(), tensor.clone());
        })
        .await?;
    drop(explicit);
    let projection_input = &expected["transformer_blocks.0.modulated1"];
    assert_eq!(projection_input.shape(), &[85, 256]);
    assert_eq!(expected["velocity"].dtype(), DType::BF16);
    if require_mmq {
        // Compare the same multirow input so single-row timestep products cannot
        // account for the difference from the explicit BF16 reconstruction.
        let source = GgufArchive::open(&weights).await?;
        let weight = source
            .load_tensor("model.diffusion_model.transformer_blocks.0.attn.to_q.weight", &device)
            .await?
            .with_dequant_dtype(DType::BF16)?;
        let physical = clumsy_tensor::operation::Projection::prepare_weight(projection_input, &weight)?;
        assert_eq!(
            physical.dtype(),
            DType::F32,
            "CUDA loader regression requires a native multirow Q8 MMQ image"
        );
        let packed = projection_input.matmul(&physical.permute(&[1, 0])?, None).await?;
        let legacy = projection_input.matmul(&weight.permute(&[1, 0])?, None).await?;
        let observed = to_le_bytes(&expected["transformer_blocks.0.attn.to_q"]).await?;
        assert_eq!(
            observed,
            to_le_bytes(&packed).await?,
            "inference must use packed MMQ arithmetic"
        );
        assert_ne!(
            observed,
            to_le_bytes(&legacy).await?,
            "fixture must distinguish multirow policies"
        );
    }
    for (name, config, override_weights, decoder) in [
        (
            "override",
            root.join("dit-config/config.json"),
            Some(weights.as_path()),
            ComponentSource {
                config: &vae.join("config.json"),
                weights: Some(&vae_weights),
            },
        ),
        ("discovered", discovered, None, ComponentSource::new(&vae)),
    ] {
        let sources = Sources::open_components(
            fixtures::fixture("qwen3_vl").join("processor"),
            ComponentSource {
                config: &root.join("text-config"),
                weights: Some(&root.join("encoder.gguf")),
            },
            ComponentSource {
                config: &config,
                weights: override_weights,
            },
            decoder,
            fixtures::fixture("qwen_image21_scheduler").join("scheduler"),
        )
        .await?;
        assert!(sources.transformer.weights.is_gguf(), "{name}");
        assert_eq!(sources.transformer.weights.stats().payload_bytes, 0, "{name}");
        let actual = Transformer::from_archive(
            sources.transformer.config,
            sources.transformer.weights,
            device.clone(),
            ResidentOptions::default(),
        )
        .await?;
        let mut trace = BTreeMap::new();
        actual
            .velocity_observed(&latents, &text, &[], 0.5, |name, tensor| {
                trace.insert(name.to_owned(), tensor.clone());
            })
            .await?;
        exact_trace(trace, expected.clone()).await?;
    }
    device.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires generated Qwen Image component fixtures"]
async fn cpu_stock_gguf_inference_loaders_match() -> Result<()> {
    inference_loaders(Device::Cpu, false).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA MMQ and generated Qwen Image component fixtures"]
async fn cuda_stock_gguf_inference_loaders_match() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    inference_loaders(device, true).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_stock_gguf_matches_native_boundaries() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check(device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_stock_gguf_inference_loaders_match() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    inference_loaders(device, true).await
}
