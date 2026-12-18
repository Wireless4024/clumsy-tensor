#![cfg(feature = "ggml")]
use clumsy_compute::encoding::{
    IQ4_XS,
    Q4_K,
    Q8_0,
    QuantizedFormat,
};
use clumsy_nn::{
    BF16,
    Bf16PagedKv,
    DType,
    Device,
    KvSequence,
    LoadMode,
    Module,
    Result,
    Tensor,
    VarBuilder,
    VarStore,
    linear_b,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::spatial;

#[clumsy_compute_macros::test]
async fn pointwise_conv1d_q8_0_uses_whole_channel_rows() -> Result<()> {
    let device = Device::from_env()?;
    let shape = [2, 96, 1];
    let data = (0..192)
        .map(|i| BF16::from_f32((i % 29) as f32 * 0.17 - 2.))
        .collect::<Vec<_>>();
    let master = Tensor::from_slice_on(&data, &shape, &device).await?.with_grad()?;
    let format = QuantizedFormat::Q8_0;
    let packed = clumsy_tensor::quantized::quantize_weight_training(&master, format).await?;
    let matrix = clumsy_tensor::quantized::quantize::<Q8_0>(&master.detach().reshape(&[2, 96])?).await?;
    assert_eq!(packed.shape().as_slice(), &shape);
    let bytes = clumsy_tensor::quantized::encoded_bytes(&packed).await?;
    assert_eq!(bytes, clumsy_tensor::quantized::encoded_bytes(&matrix).await?);
    let imported = clumsy_tensor::quantized::from_encoded::<Q8_0>(&bytes, &device)
        .await?
        .with_dequant_dtype(DType::BF16)?
        .reshape(&shape)?;
    assert_eq!(
        clumsy_nn::Weight::from(imported.clone()).bind_pointwise_weight("fc")?,
        Some(format)
    );
    let trained = clumsy_tensor::quantized::pointwise_weight(&master, format).await?;
    let frozen = clumsy_tensor::quantized::pointwise_weight(&imported, format).await?;
    assert_eq!(trained.to_le_bytes().await?, frozen.to_le_bytes().await?);
    assert_ne!(trained.to_le_bytes().await?, master.to_le_bytes().await?);

    // Two frames per channel and a different upstream seed per output row
    // make the expected gradient sensitive to the OIW orientation.
    let inputs = (0..192).map(|i| BF16::from_f32((i % 7) as f32)).collect::<Vec<_>>();
    let x = Tensor::from_slice_on(&inputs, &[1, 96, 2], &device).await?;
    let y = spatial::conv1d(&x, &trained, Default::default()).await?;
    let seed = Tensor::from_slice_on(&[1f32, 0., 0., 2.], &[1, 2, 2], &device).await?;
    let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    let dw = grads.get(&master)?.expect("pointwise master gradient");
    assert_eq!(dw.shape().as_slice(), &shape);
    let expected = (0..96)
        .map(|c| inputs[2 * c].to_f32())
        .chain((0..96).map(|c| 2. * inputs[2 * c + 1].to_f32()))
        .collect::<Vec<_>>();
    assert_eq!(
        dw.to_device(&Device::Cpu)
            .await?
            .to_dtype(DType::F32)
            .await?
            .as_slice::<f32>()?,
        expected
    );

    assert!(
        clumsy_tensor::quantized::pointwise_weight(&master.reshape(&[2, 3, 32])?, format)
            .await
            .is_err()
    );
    assert!(
        format.bytes_for_shape(&[4, 48, 1]).is_err(),
        "blocks cannot straddle output channels"
    );
    assert!(
        clumsy_tensor::quantized::pointwise_weight(&imported.reshape(&[4, 48, 1])?, format)
            .await
            .is_err()
    );

    let flat = imported.reshape(&[192])?;
    let shape = [2, 32, 1];
    let aligned = flat.narrow(0, 32, 64)?.reshape(&shape)?;
    assert_eq!(
        clumsy_nn::Weight::from(aligned.clone()).bind_pointwise_weight("fc")?,
        Some(format)
    );
    assert_eq!(
        clumsy_tensor::quantized::pointwise_weight(&aligned, format)
            .await?
            .to_le_bytes()
            .await?,
        frozen.reshape(&[192])?.narrow(0, 32, 64)?.to_le_bytes().await?
    );
    let unaligned = flat.narrow(0, 1, 64)?.reshape(&shape)?;
    let strided = flat.narrow(0, 0, 64)?.reshape(&[32, 2, 1])?.permute(&[1, 0, 2])?;
    for view in [unaligned, strided] {
        assert!(
            clumsy_nn::Weight::from(view.clone())
                .bind_pointwise_weight("fc")
                .is_err()
        );
        assert!(clumsy_tensor::quantized::pointwise_weight(&view, format).await.is_err());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn pointwise_weight_uses_the_stored_codec_not_its_encoder() -> Result<()> {
    let device = Device::from_env()?;
    let shape = [2, 256, 1];
    let data = (0..512)
        .map(|i| BF16::from_f32((i % 37) as f32 * 0.13 - 1.))
        .collect::<Vec<_>>();
    let dense = Tensor::from_slice_on(&data, &shape, &device).await?;
    let format = QuantizedFormat::Q4_K;
    let trained = clumsy_tensor::quantized::pointwise_weight(&dense, format).await?;
    let packed = clumsy_tensor::quantized::quantize::<Q4_K>(&dense.reshape(&[2, 256])?)
        .await?
        .reshape(&shape)?;
    assert_eq!(
        clumsy_nn::Weight::from(packed.clone()).bind_pointwise_weight("fc")?,
        Some(format)
    );
    assert_eq!(
        trained.to_le_bytes().await?,
        clumsy_tensor::quantized::pointwise_weight(&packed, format)
            .await?
            .to_le_bytes()
            .await?
    );
    let err = clumsy_tensor::quantized::pointwise_weight(&dense.reshape(&[4, 128, 1])?, format)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("256 weights per row; got 128"), "{err:#}");

    let read_only = QuantizedFormat::Q2_K;
    let bytes = vec![0; read_only.bytes_for_shape(&shape)?];
    let frozen = clumsy_tensor::quantized::from_encoded_format(read_only, &bytes, &device)
        .await?
        .with_dequant_dtype(DType::BF16)?
        .reshape(&shape)?;
    assert_eq!(
        clumsy_nn::Weight::from(frozen.clone()).bind_pointwise_weight("fc")?,
        Some(read_only)
    );
    assert_eq!(
        clumsy_tensor::quantized::pointwise_weight(&frozen, read_only)
            .await?
            .to_le_bytes()
            .await?,
        vec![0; data.len() * 2]
    );
    assert!(
        clumsy_tensor::quantized::pointwise_weight(&dense, read_only)
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn fp8_grid_weight_admission_and_pointwise_row_views() -> Result<()> {
    use clumsy_compute::encoding::{
        Fp8BlockLayout,
        Fp8Grid,
    };
    let device = Device::from_env()?;
    for grid in [Fp8Grid::Row32, Fp8Grid::Row128] {
        let layout = Fp8BlockLayout::new(4, 64, grid)?;
        let format = QuantizedFormat::BlockScaledF8E4M3FN(layout);
        let mut bytes = layout.header()?.to_vec();
        bytes.extend([0x38; 256]); // E4M3FN 1.0
        bytes.resize(layout.scale_offset()?, 0);
        for i in 0..layout.scale_count()? {
            bytes.extend((1. + i as f32).to_le_bytes());
        }
        let matrix = clumsy_tensor::quantized::from_encoded_format(format, &bytes, &device)
            .await?
            .with_dequant_dtype(DType::BF16)?
            .reshape(&[4, 64])?;
        let store = VarStore::new();
        store.insert_quantized_parameter("weight", matrix.clone())?;
        let linear = linear_b(64, 4, false, VarBuilder::from_store(store, DType::BF16, device.clone())).await;
        if grid == Fp8Grid::Row128 {
            assert!(linear.unwrap_err().to_string().contains("activation grid"));
        } else {
            let mut input = [BF16::from_f32(0.); 64];
            input[0] = BF16::from_f32(1.);
            let x = Tensor::from_slice_on(&input, &[1, 64], &device).await?;
            assert_eq!(
                linear?
                    .forward_single(&x)
                    .await?
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<BF16>()?,
                [1., 3., 5., 7.].map(BF16::from_f32)
            );
        }
        // Both grids can decode a row view without being usable as Linear weights.
        let rows = matrix.narrow(0, 2, 2)?.reshape(&[2, 64, 1])?;
        assert_eq!(
            clumsy_nn::Weight::from(rows.clone()).bind_pointwise_weight("fc")?,
            Some(format)
        );
        assert_eq!(
            clumsy_tensor::quantized::pointwise_weight(&rows, format)
                .await?
                .to_le_bytes()
                .await?,
            clumsy_tensor::quantized::dequantize::<BF16>(&matrix)
                .await?
                .narrow(0, 2, 2)?
                .to_le_bytes()
                .await?
        );
        assert!(
            clumsy_tensor::quantized::pointwise_weight(
                &matrix.reshape(&[256])?.narrow(0, 1, 128)?.reshape(&[2, 64, 1])?,
                format
            )
            .await
            .is_err()
        );
        assert!(
            format.bytes_for_shape(&[2, 64, 1]).is_err(),
            "a view is not a complete grid archive"
        );
    }
    Ok(())
}

/// Exercise the actual per-tensor encodings, without importing an entire 9B model.
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_MIXED_GGUF to the Qwen3.5-9B Q4_K_M GGUF"]
async fn mixed_gguf_projection_blocks_reencode_in_their_source_format() -> Result<()> {
    use clumsy_nn::GgufArchive;
    let mut archive = GgufArchive::open(std::env::var("CLUMSY_MIXED_GGUF")?)
        .await?
        .into_inference_weight_source()?;
    let mut counts = std::collections::BTreeMap::new();
    for weight in archive.inspect_state()?.state {
        let Some(format) = weight.encoding else { continue };
        let n = format.block_bytes();
        let count = archive.tensor(&weight.name)?.length / n;
        let mut bytes = Vec::with_capacity(3 * n);
        for index in [0, count / 2, count - 1] {
            let range = archive.byte_range(&weight.name, index * n..(index + 1) * n)?;
            let offset = bytes.len();
            bytes.resize(offset + n, 0);
            archive.read_range(&range, &mut bytes[offset..]).await?;
        }
        let decoded = clumsy_tensor::quantized::dequantize::<f32>(
            &clumsy_tensor::quantized::from_encoded_format(format, &bytes, &Device::Cpu)
                .await?
                .reshape(&[3, format.block_values()])?,
        )
        .await?;
        let packed = clumsy_tensor::quantized::quantize_weight_training(&decoded, format).await?;
        assert_eq!(packed.quantization(), Some(format));
        let actual = clumsy_tensor::quantized::dequantize::<f32>(&packed).await?;
        let (mut error, mut norm) = (0., 0.);
        for (&a, &b) in actual.as_slice::<f32>()?.iter().zip(decoded.as_slice::<f32>()?.iter()) {
            error += (f64::from(a) - f64::from(b)).powi(2);
            norm += f64::from(b).powi(2);
        }
        assert!(
            error.is_finite() && (error == 0. || error < norm),
            "reconstruction of {}",
            weight.name
        );
        *counts.entry(format.name()).or_insert(0usize) += 1;
    }
    for f in [
        QuantizedFormat::Q4_K,
        QuantizedFormat::Q5_K,
        QuantizedFormat::Q6_K,
        QuantizedFormat::Q8_0,
    ] {
        assert!(counts.contains_key(f.name()), "fixture has no {f:?} tensor");
    }
    println!("Sampled first, middle and last blocks: {counts:?}");
    Ok(())
}

/// Train just the key/value projections of one stock attention layer, keeping
/// each projection's source format through the optimizer updates and packed reload.
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_MIXED_GGUF to the Qwen3.5-9B Q4_K_M GGUF"]
async fn mixed_gguf_layer_qat_updates_and_reloads() -> Result<()> {
    use clumsy_nn::{
        AdamW,
        AdamWConfig,
        GgufArchive,
        TensorMut,
    };
    use clumsy_tensor::no_grad;

    let archive = GgufArchive::open(std::env::var("CLUMSY_MIXED_GGUF")?).await?;
    let device = Device::from_env()?;
    let store = VarStore::for_training()?;
    let vb = VarBuilder::from_existing(store.clone(), DType::BF16, device.clone());
    let mut layers = Vec::new();
    for (scope, expected) in [
        ("blk.3.attn_k", QuantizedFormat::Q4_K),
        ("blk.3.attn_v", QuantizedFormat::Q6_K),
    ] {
        let name = format!("{scope}.weight");
        let packed = archive.load_tensor(&name, &device).await?;
        let fmt = packed.quantization().expect("packed source");
        assert_eq!(fmt, expected);
        let (n, k) = (packed.layout().dim(0), packed.layout().dim(1));
        let dense = clumsy_tensor::quantized::dequantize::<BF16>(&packed).await?;
        let master = store.insert_parameter(&name, TensorMut::copy(&dense).await?.with_grad_dtype(DType::F32)?)?;
        let training = linear_b(k, n, false, vb.pp(scope).with_weight_qat(fmt)?).await?;
        let before = clumsy_tensor::quantized::encoded_bytes(
            &clumsy_tensor::quantized::quantize_weight_training(&master.detach(), fmt).await?,
        )
        .await?;
        layers.push((scope, fmt, training, master, before));
    }
    drop(archive);
    let width = layers[0].3.layout().dim(1);
    let input = (0..width)
        .map(|i| BF16::from_f32(((i * 13 % 31) as f32 - 15.) / 16.))
        .collect::<Vec<_>>();
    let input = Tensor::from_slice_on(&input, &[1, width], &device).await?;
    assert_eq!(store.parameters().len(), 2);
    let mut opt = AdamW::new(
        store.parameters(),
        AdamWConfig {
            learning_rate: 2e-5,
            weight_decay: 0.,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    for (scope, _, _, _, _) in &layers {
        let moments = opt.encoded_moments(&format!("{scope}.weight"))?;
        assert_eq!(moments.first.dtype(), DType::U8);
        assert_eq!(moments.second.dtype(), DType::U8);
    }

    // A fixed activation and a joint mean-square loss isolate the training path
    // from tokenizer, attention and language-model quality.
    let mut initial = Vec::new();
    for step in 0..2 {
        let mut terms = Vec::new();
        for (_, _, training, _, _) in &layers {
            let y = training.forward_single(&input).await?;
            if step == 0 {
                initial.push(y.detach().to_le_bytes().await?);
            }
            let y = y.to_dtype(DType::F32).await?;
            terms.push(y.mul_same_shape(&y).await?.mean(.., false).await?);
        }
        let loss = terms[0].add(&terms[1]).await?;
        let value = loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
        assert!(value.is_finite());
        let gradients = backward(&loss, None, BackwardMode::Detached).await?;
        for (_, _, _, master, _) in &layers {
            let grad = gradients
                .get(master)?
                .expect("selected weight has a gradient")
                .to_device(&Device::Cpu)
                .await?;
            let values = grad.as_slice::<f32>()?;
            assert!(values.iter().all(|v| v.is_finite()) && values.iter().any(|v| *v != 0.));
        }
        assert_eq!(opt.step(&gradients).await?, 2);
        println!("mixed QAT update {}: joint projection loss {value:.7}", step + 1);
    }
    let saved = VarStore::new();
    let mut expected = Vec::new();
    for (i, (scope, fmt, layer, master, before)) in layers.iter().enumerate() {
        let packed = clumsy_tensor::quantized::quantize_weight_training(&master.detach(), *fmt).await?;
        let changed = clumsy_tensor::quantized::encoded_bytes(&packed)
            .await?
            .iter()
            .zip(before)
            .filter(|(a, b)| a != b)
            .count();
        assert!(changed > 0);
        let output = no_grad(layer.forward_single(&input)).await?.to_le_bytes().await?;
        assert_ne!(output, initial[i], "{scope}");
        println!("{scope}: {fmt:?}, {changed}/{} packed bytes changed", before.len());
        expected.push(output);
        saved.insert_quantized_parameter(&format!("{scope}.weight"), packed)?;
    }
    let bytes = saved.to_safetensors().await?;
    let loaded = VarStore::from_safetensors(&bytes, device.clone(), LoadMode::Inference).await?;
    let vb = VarBuilder::from_existing(loaded.clone(), DType::BF16, device.clone());
    for ((scope, fmt, _, master, _), output) in layers.iter().zip(expected) {
        let name = format!("{scope}.weight");
        assert_eq!(loaded.get(&name)?.quantization(), Some(*fmt));
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&loaded.get(&name)?).await?,
            clumsy_tensor::quantized::encoded_bytes(&saved.get(&name)?).await?
        );
        let layer = linear_b(width, master.layout().dim(0), false, vb.pp(scope)).await?;
        assert_eq!(layer.forward_single(&input).await?.to_le_bytes().await?, output);
    }
    println!(
        "MIXED_LAYER_QAT_PASS {device:?}: two BNB8 updates, packed reload {} bytes",
        bytes.len()
    );
    Ok(())
}

// `CLUMSY_QAT_GGUF` exercises the same projection check on a stock checkpoint.
#[clumsy_compute_macros::test]
async fn weight_qat_updates_the_dense_master() -> Result<()> {
    use clumsy_nn::{
        GgufArchive,
        Sgd,
        SgdConfig,
        TensorMut,
    };
    let device = Device::from_env()?;
    let base = if let Some(path) = std::env::var_os("CLUMSY_QAT_GGUF") {
        let source = GgufArchive::open(path).await?;
        let weight = source.load_tensor("blk.0.ffn_up.weight", &device).await?;
        assert_eq!(weight.quantization(), Some(QuantizedFormat::Q8_0));
        clumsy_tensor::quantized::dequantize::<BF16>(&weight).await?
    } else {
        let values = (0..4 * 256)
            .map(|i| BF16::from_f32((i % 73) as f32 / 128.0 - 0.25))
            .collect::<Vec<_>>();
        Tensor::from_slice_on(&values, &[4, 256], &device).await?
    };
    let (n, k) = (base.layout().dim(0), base.layout().dim(1));
    let input = Tensor::from_slice_on(&vec![BF16::from_f32(1.0); k], &[1, k], &device).await?;
    let seed = Tensor::from_slice_on(&vec![1.0f32; n], &[1, n], &device).await?;
    for format in [QuantizedFormat::IQ4_XS, QuantizedFormat::Q8_0] {
        let store = VarStore::for_training()?;
        let master = store.insert_parameter("weight", TensorMut::copy(&base).await?.with_grad_dtype(DType::F32)?)?;
        let vars = VarBuilder::from_existing(store.clone(), DType::BF16, device.clone());
        let layer = linear_b(k, n, false, vars.with_weight_qat(format)?).await?;
        let pack = |value: Tensor| async move {
            match format {
                QuantizedFormat::IQ4_XS => clumsy_tensor::quantized::quantize::<IQ4_XS>(&value).await,
                QuantizedFormat::Q8_0 => clumsy_tensor::quantized::quantize::<Q8_0>(&value).await,
                _ => unreachable!(),
            }
        };
        let before = pack(master.detach()).await?;
        let output = layer.forward_single(&input).await?;
        let expected = input.matmul(&before.permute(&[1, 0])?, None).await?;
        assert_eq!(output.to_le_bytes().await?, expected.to_le_bytes().await?);
        let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
        let dw = gradients.get(&master)?.expect("dense weight gradient");
        assert!(
            dw.to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?
                .iter()
                .all(|&x| x == 1.0)
        );
        let mut opt = Sgd::new(
            store.parameters(),
            SgdConfig {
                learning_rate: 0.125,
                momentum: 0.,
                weight_decay: 0.,
            },
            VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
        )
        .await?;
        assert_eq!(opt.step(&gradients).await?, 1);
        let after = pack(master.detach()).await?;
        assert!(
            clumsy_tensor::quantized::encoded_bytes(&before).await?
                != clumsy_tensor::quantized::encoded_bytes(&after).await?
        );
        let updated = layer.forward_single(&input).await?;
        let expected = input.matmul(&after.permute(&[1, 0])?, None).await?;
        assert_eq!(updated.to_le_bytes().await?, expected.to_le_bytes().await?);
        assert_ne!(output.to_le_bytes().await?, updated.to_le_bytes().await?);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn native_state_linear_and_bf16_paged_attention() -> Result<()> {
    let device = Device::from_env()?;
    for format in [QuantizedFormat::Q8_0, QuantizedFormat::Q4_K, QuantizedFormat::IQ4_XS] {
        let store = VarStore::new();
        let mut expected = Vec::new();
        let mut packed_bytes = Vec::new();
        for (projection, (name, heads)) in [("q", 2), ("k", 1), ("v", 1)].into_iter().enumerate() {
            let values = (0..heads * 64 * 256)
                .map(|i| BF16::from_f32(((i * 7 + projection * 3) % 37) as f32 / 64. - 0.25))
                .collect::<Vec<_>>();
            let source = Tensor::from_slice_on(&values, &[heads * 64, 256], &Device::Cpu).await?;
            let packed = match format {
                QuantizedFormat::Q8_0 => clumsy_tensor::quantized::quantize::<Q8_0>(&source).await?,
                QuantizedFormat::Q4_K => clumsy_tensor::quantized::quantize::<Q4_K>(&source).await?,
                QuantizedFormat::IQ4_XS => clumsy_tensor::quantized::quantize::<IQ4_XS>(&source).await?,
                _ => unreachable!(),
            };
            let decoded = clumsy_tensor::quantized::dequantize::<BF16>(&packed).await?;
            let values = decoded.as_slice::<BF16>()?;
            // One-hot rows isolate exact reconstructed weight bits, separating
            // packed projection correctness from BF16 accumulation tolerances.
            let mut projection = Vec::new();
            for column in [7, 23, 41, 89] {
                for row in 0..heads * 64 {
                    projection.push(values[row * 256 + column]);
                }
            }
            expected.push(Tensor::from_slice_on(&projection, &[4, heads, 64], &device).await?);
            packed_bytes.push(clumsy_tensor::quantized::encoded_bytes(&packed).await?);
            store.insert_quantized_parameter(&format!("{name}.weight"), packed)?;
        }
        let state = store.to_safetensors().await?;
        let store = VarStore::from_safetensors(&state, device.clone(), LoadMode::Inference).await?;
        let vb = VarBuilder::from_existing(store.clone(), DType::BF16, device.clone());
        let mut input = vec![BF16::from_f32(0.); 4 * 256];
        for (row, column) in [7, 23, 41, 89].into_iter().enumerate() {
            input[row * 256 + column] = BF16::from_f32(1.);
        }
        let input = Tensor::from_slice_on(&input, &[4, 256], &device).await?;
        let mut actual = Vec::new();
        for (i, (name, heads)) in [("q", 2), ("k", 1), ("v", 1)].into_iter().enumerate() {
            let weight = store.get(&format!("{name}.weight"))?;
            assert_eq!(weight.quantization(), Some(format));
            assert_eq!(weight.dtype(), DType::BF16);
            assert_eq!(clumsy_tensor::quantized::encoded_bytes(&weight).await?, packed_bytes[i]);
            let layer = linear_b(256, heads * 64, false, vb.pp(name)).await?;
            let projection = layer.forward_single(&input).await?.reshape(&[4, heads, 64])?;
            assert_eq!(projection.dtype(), DType::BF16);
            assert!(projection.quantization().is_none());
            assert_eq!(projection.to_le_bytes().await?, expected[i].to_le_bytes().await?);
            assert!(weight.shares_storage(layer.weight().as_tensor()?));
            actual.push(projection);
        }
        let mut cache = Bf16PagedKv::new(1, 2, 2, 1, 64, &device).await?;
        let mut baseline = Bf16PagedKv::new(1, 2, 2, 1, 64, &device).await?;
        let storage = cache.storage();
        assert_eq!(storage.dtype(), DType::BF16);
        let blocks = [1, 0];
        for (start, count) in [(0, 3), (3, 1)] {
            let batch = cache
                .prepare(&[KvSequence {
                    position: start,
                    count,
                    blocks: &blocks,
                }])
                .await?;
            let start = start as usize;
            let q = actual[0].narrow(0, start, count)?;
            let k = actual[1].narrow(0, start, count)?;
            let v = actual[2].narrow(0, start, count)?;
            let output = cache.append_attention(0, &batch, &q, &k, &v, 0.125).await?;
            let q = expected[0].narrow(0, start, count)?;
            let k = expected[1].narrow(0, start, count)?;
            let v = expected[2].narrow(0, start, count)?;
            let reference = baseline.append_attention(0, &batch, &q, &k, &v, 0.125).await?;
            assert_eq!(output.dtype(), DType::BF16);
            assert_eq!(output.to_le_bytes().await?, reference.to_le_bytes().await?);
            let output = output.to_device(&Device::Cpu).await?;
            assert!(output.as_slice::<BF16>()?.iter().all(|x| x.to_f32().is_finite()));
        }
        assert!(storage.shares_storage(&cache.storage()));
        assert_eq!(storage.to_le_bytes().await?, baseline.storage().to_le_bytes().await?);
        println!(
            "GGML_PAGED_WEIGHT_PASS {device:?} {}: packed state/Linear, BF16 QKV/cache, prefill and append",
            format.name()
        );
    }
    Ok(())
}
