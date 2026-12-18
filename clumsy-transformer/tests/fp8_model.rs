//! Encoded SmolLM3 projection arithmetic and native replay use the ordinary model.
use clumsy_compute::encoding::{
    QuantizedFormat,
    ScaledF8E4M3FN,
    ScaledF8E5M2,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_nn::BF16;
use clumsy_nn::{
    DType,
    Device,
    Fp8Scale,
    Result,
    SourceArchive,
    Tensor,
    TensorMut,
    U24,
    VarBuilder,
    VarStore,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_tensor::operation::shape;
use clumsy_transformer::decoder::KvFormat;
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_transformer::decoder::{
    DecoderConfig,
    LaneInput,
    TokenDecoder,
};
use clumsy_transformer::smollm::smollm3::{
    Config,
    Model,
};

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
fn projection(name: &str) -> bool {
    let Some((layer, suffix)) = name.strip_prefix("model.layers.").and_then(|s| s.split_once('.')) else {
        return false;
    };
    layer.parse::<usize>().is_ok()
        && matches!(
            suffix,
            "self_attn.q_proj.weight"
                | "self_attn.k_proj.weight"
                | "self_attn.v_proj.weight"
                | "self_attn.o_proj.weight"
                | "mlp.gate_proj.weight"
                | "mlp.up_proj.weight"
                | "mlp.down_proj.weight"
        )
}
mod fixtures;

async fn fixture(device: &Device, format: Format) -> Result<(Config, VarStore, Vec<(std::rc::Rc<str>, Vec<u8>)>)> {
    let config = Config::from_json(fixtures::json("smollm3/config.json")?)?;
    let mut source = fixtures::archive("smollm3/model.safetensors")?;
    let names = source.tensors().keys().cloned().collect::<Vec<_>>();
    let store = VarStore::new();
    let mut encoded = Vec::new();
    for name in names {
        let value = source.load_tensor(&name, device).await?;
        assert_eq!(value.dtype(), DType::BF16);
        if projection(&name) {
            let value = format.encode(&value).await?;
            encoded.push((name.clone(), clumsy_tensor::quantized::encoded_bytes(&value).await?));
            store.insert_quantized_parameter(&name, value)?;
        } else {
            store.insert_parameter(&name, TensorMut::copy(&value).await?)?;
        }
    }
    assert_eq!(encoded.len(), 7 * config.decoder.num_hidden_layers);
    assert!(!store.get("model.embed_tokens.weight")?.quantization().is_some());
    Ok((config, store, encoded))
}
async fn construct(config: &Config, store: &VarStore, device: &Device, kv: KvFormat) -> Result<Model> {
    let variables = VarBuilder::from_existing(store.clone(), DType::BF16, device.clone());
    Ok(Model::from_variables(config.clone(), variables)
        .await?
        .with_kv_format(kv))
}
async fn values(value: &Tensor) -> Result<Vec<f32>> {
    Ok(value
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?
        .as_slice::<f32>()?
        .to_vec())
}
async fn unchanged(store: &VarStore, encoded: &[(std::rc::Rc<str>, Vec<u8>)], format: Format) -> Result<()> {
    for (name, original) in encoded {
        let weight = store.get(name)?;
        assert_eq!(weight.dtype(), DType::BF16);
        assert_eq!(weight.quantization(), Some(format.kind()));
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&weight).await?,
            *original,
            "encoded projection changed: {name}"
        );
    }
    Ok(())
}
async fn eager(device: &Device) -> Result<()> {
    let tokens = [1, 7, 13, 4, 9, 2].map(U24::new);
    for format in [Format::E4, Format::E5] {
        let (config, store, encoded) = fixture(device, format).await?;
        for kv in [KvFormat::Bf16, KvFormat::Fp8] {
            let model = construct(&config, &store, device, kv).await?;
            let output = model.forward_sequence(&tokens).await?;
            assert_eq!(output.dtype(), DType::BF16);
            assert!(output.layout().dims().eq([tokens.len(), config.embedding.vocab_size]));
            let actual = values(&output).await?;
            assert!(actual.iter().all(|v| v.is_finite()));
            let bytes = store.to_safetensors().await?;
            let mut auto = clumsy_transformer::AutoTransformerModel::from_archive(
                config.clone().into(),
                SourceArchive::from_bytes(&bytes)?,
                device.clone(),
                clumsy_transformer::ModelLoadOptions {
                    lanes: Some(clumsy_transformer::decoder::DecoderConfig {
                        max_seq_len: tokens.len() as u32,
                        ..Default::default()
                    }),
                    kv_format: Some(kv),
                    ..Default::default()
                },
            )
            .await?
            .without_native_replay();
            assert_eq!(
                values(&auto.forward(&tokens, clumsy_transformer::Logits::All).await?).await?,
                actual
            );
            let cached = values(&auto.session(0)?.forward(&tokens).await?).await?;
            auto.reset_kv_cache(kv).await?;
            assert_eq!(values(&auto.session(0)?.forward(&tokens).await?).await?, cached);
            let mut observed = 0;
            model
                .session(tokens.len())?
                .forward_observed(&tokens, |_, value| {
                    assert_eq!(value.dtype(), DType::BF16);
                    observed += 1;
                })
                .await?;
            assert_eq!(observed, 4 * config.decoder.num_hidden_layers + 3);
            unchanged(&store, &encoded, format).await?;
        }
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn first_scale(store: &VarStore, config: &Config, format: Format, tokens: &[U24]) -> Result<f32> {
    let embedding = store.get("model.embed_tokens.weight")?;
    let rows = tokens
        .iter()
        .map(|token| embedding.narrow(0, token.get() as usize, 1))
        .collect::<Result<Vec<_>>>()?;
    let input = shape::cat(&rows.iter().collect::<Vec<_>>(), 0).await?;
    let normalized = clumsy_nn::normalization::rms_norm(
        &input,
        &store.get("model.layers.0.input_layernorm.weight")?,
        config.norm.rms_norm_eps,
    )
    .await?;
    let bytes = clumsy_tensor::quantized::encoded_bytes(&format.encode(&normalized).await?).await?;
    Ok(f32::from_le_bytes(bytes[..4].try_into().unwrap()))
}
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn compare(actual: &Tensor, eager: &mut TokenDecoder<'_, Model>, inputs: &[LaneInput<'_>]) -> Result<()> {
    let expected = eager
        .append_observed(inputs, |_, value| assert_eq!(value.dtype(), DType::BF16))
        .await?;
    assert_eq!(actual.dtype(), DType::BF16);
    let actual = values(actual).await?;
    assert!(actual.iter().all(|v| v.is_finite()));
    assert_eq!(
        actual,
        values(&expected).await?,
        "native replay must match eager FP8 arithmetic"
    );
    Ok(())
}
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn replay(device: &Device) -> Result<()> {
    let tokens = [1, 7, 13, 4, 9, 2, 17, 24].map(U24::new);
    for format in [Format::E4, Format::E5] {
        let (config, store, encoded) = fixture(device, format).await?;
        for kv in [KvFormat::Bf16, KvFormat::Fp8] {
            let model = construct(&config, &store, device, kv).await?.with_native_replay()?;
            let lanes = DecoderConfig {
                lane_count: 2,
                max_seq_len: 8,
                block_size: 4,
                ..Default::default()
            };
            let mut decoder = TokenDecoder::new(&model, lanes).await?;
            let mut eager = TokenDecoder::new(&model, lanes).await?;
            let mut scales = Vec::new();
            let inputs = [
                LaneInput {
                    lane: 0,
                    tokens: &tokens[..2],
                },
                LaneInput {
                    lane: 1,
                    tokens: &tokens[..1],
                },
            ];
            let prefill = decoder.append(&inputs).await?;
            compare(&prefill, &mut eager, &inputs).await?;
            assert_eq!(decoder.cache().replay_stats().captures, 0);

            let inputs = [
                LaneInput {
                    lane: 0,
                    tokens: &tokens[2..3],
                },
                LaneInput {
                    lane: 1,
                    tokens: &tokens[1..2],
                },
            ];
            scales.push(first_scale(&store, &config, format, &[tokens[2], tokens[1]]).await?);
            let first = decoder.append(&inputs).await?;
            compare(&first, &mut eager, &inputs).await?;
            let snapshot = values(&first).await?;
            assert_eq!(decoder.cache().replay_stats().captures, 1);
            let pages = [decoder.block_table(0)?[0], decoder.block_table(1)?[0]];

            let inputs = [
                LaneInput {
                    lane: 0,
                    tokens: &tokens[3..4],
                },
                LaneInput {
                    lane: 1,
                    tokens: &tokens[2..3],
                },
            ];
            scales.push(first_scale(&store, &config, format, &[tokens[3], tokens[2]]).await?);
            let second = decoder.append(&inputs).await?;
            compare(&second, &mut eager, &inputs).await?;
            assert_eq!(decoder.cache().replay_stats().replays, 1);
            assert!(!first.shares_storage(&second));
            assert_eq!(values(&first).await?, snapshot);
            if kv == KvFormat::Fp8 {
                for lane in 0..2 {
                    assert_ne!(
                        decoder.block_table(lane)?[0],
                        pages[lane as usize],
                        "partial FP8 page must remap"
                    );
                }
            }

            let inputs = [
                LaneInput {
                    lane: 0,
                    tokens: &tokens[4..5],
                },
                LaneInput {
                    lane: 1,
                    tokens: &tokens[3..4],
                },
            ];
            let observed = decoder
                .append_observed(&inputs, |_, value| assert_eq!(value.dtype(), DType::BF16))
                .await?;
            compare(&observed, &mut eager, &inputs).await?;
            assert_eq!(decoder.cache().replay_stats().captures, 1);
            assert_eq!(decoder.cache().replay_stats().replays, 1);

            let inputs = [
                LaneInput {
                    lane: 0,
                    tokens: &tokens[5..6],
                },
                LaneInput {
                    lane: 1,
                    tokens: &tokens[4..5],
                },
            ];
            scales.push(first_scale(&store, &config, format, &[tokens[5], tokens[4]]).await?);
            let grown = decoder.append(&inputs).await?;
            compare(&grown, &mut eager, &inputs).await?;
            assert_eq!(decoder.cache().replay_stats().captures, 1);
            assert_eq!(decoder.cache().replay_stats().replays, 2);
            decoder.reset(0)?;
            eager.reset(0)?;
            assert_eq!(decoder.reuse_prefix(0, &tokens[..4])?, 4);
            assert_eq!(eager.reuse_prefix(0, &tokens[..4])?, 4);
            assert_eq!(decoder.block_table(0)?[0], decoder.block_table(1)?[0]);
            let inputs = [
                LaneInput {
                    lane: 0,
                    tokens: &tokens[4..5],
                },
                LaneInput {
                    lane: 1,
                    tokens: &tokens[5..6],
                },
            ];
            let reused = decoder.append(&inputs).await?;
            compare(&reused, &mut eager, &inputs).await?;
            assert_eq!(decoder.cache().replay_stats().replays, 3);

            // This isolated mutable fixture poisons an activation after graph
            // capture. The checked encoder must fail before decoder publication.
            let inputs = [
                LaneInput {
                    lane: 0,
                    tokens: &tokens[6..7],
                },
                LaneInput {
                    lane: 1,
                    tokens: &tokens[7..8],
                },
            ];
            scales.push(first_scale(&store, &config, format, &[tokens[6], tokens[7]]).await?);
            let information = [decoder.info(0)?, decoder.info(1)?];
            let tables = [decoder.block_table(0)?.to_vec(), decoder.block_table(1)?.to_vec()];
            let stats = decoder.cache().replay_stats();
            let row = tokens[6].get() as usize;
            let mut embedding = store.get_mutable("model.embed_tokens.weight")?;
            let saved_row = embedding.narrow(0, row, 1)?.copy().await?;
            let invalid = Tensor::from_slice_on(
                &vec![BF16::from_f32(f32::NAN); config.decoder.hidden_size],
                &[1, config.decoder.hidden_size],
                device,
            )
            .await?;
            embedding.set_region(&[row, 0], &invalid).await?;
            let failed = decoder.append(&inputs).await;
            embedding.set_region(&[row, 0], &saved_row).await?;
            assert!(
                failed.is_err(),
                "captured FP8 preparation must reject nonfinite activations"
            );
            assert_eq!(decoder.cache().replay_stats(), stats);
            for lane in 0..2 {
                assert_eq!(decoder.info(lane)?, information[lane as usize]);
                assert_eq!(decoder.block_table(lane)?, tables[lane as usize].as_slice());
            }
            let recovered = decoder.append(&inputs).await?;
            compare(&recovered, &mut eager, &inputs).await?;
            assert_eq!(decoder.cache().replay_stats().replays, stats.replays + 1);
            assert_eq!(
                values(&first).await?,
                snapshot,
                "later or failed replay overwrote a public result"
            );
            assert!(scales.iter().all(|scale| scale.is_finite() && *scale > 0.));
            assert!(
                scales.windows(2).any(|pair| pair[0] != pair[1]),
                "fixture must change activation AbsMax headers"
            );
            assert_eq!(eager.cache().replay_stats().captures, 0);
            unchanged(&store, &encoded, format).await?;
            println!(
                "FP8_MODEL_REPLAY_PASS {device:?} {format:?} {kv:?}: changing inputs/scales, remapped pages, capacity growth, snapshots, failed-step recovery"
            );
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn cpu_fp8_model() -> Result<()> {
    eager(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=cuda and current CLUMSY_KERNEL_IMAGES; native replay must be enabled"]
async fn cuda_fp8_model_replay() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Cuda(_)));
    replay(&device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=hip and current CLUMSY_KERNEL_IMAGES; native replay must be enabled"]
async fn hip_fp8_model_replay() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Hip(_)));
    replay(&device).await
}
