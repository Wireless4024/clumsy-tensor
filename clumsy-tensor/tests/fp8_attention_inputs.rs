//! Attention admission compared with explicit, independently prepared E4 operands.
use clumsy_compute::encoding::{
    ScaledF8E4M3FN,
    ScaledF8E5M2,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    Fp8Scale,
    QuantizedFormat,
    Result,
    Tensor,
    paged::{
        sdpa,
        sdpa_fp8,
    },
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Encoding {
    Dense,
    E4,
    E5,
}
struct Operand {
    owner: Tensor,
    value: Tensor,
}
fn sample(part: usize, token: usize, head: usize, column: usize) -> f32 {
    match part {
        0 => ((token * 13 + head * 7 + column * 3) % 29) as f32 / 8. - 1.75,
        1 => ((token * 5 + head * 11 + column * 7) % 31) as f32 / 16. - 0.9375,
        _ => 0.5 + (token % 7) as f32 * 0.25 + (column % 5) as f32 * 0.0625 + head as f32 * 0.125,
    }
}
async fn operand(device: &Device, shape: [usize; 3], part: usize, encoding: Encoding, dtype: DType) -> Result<Operand> {
    let [tokens, heads, dim] = shape;
    let physical_shape = [tokens + 2, dim + 2, heads + 1];
    // The padding peak must not participate in conversion of the logical view.
    let mut physical = vec![64f32; physical_shape.iter().product()];
    for token in 0..tokens {
        for head in 0..heads {
            for column in 0..dim {
                let at = ((token + 1) * (dim + 2) + column + 1) * (heads + 1) + head;
                physical[at] = sample(part, token, head, column);
            }
        }
    }
    let source = Tensor::from_slice_on(&physical, &physical_shape, device).await?;
    let scale = [0.25, 0.5, 257. / 256.][part];
    let owner = match encoding {
        Encoding::Dense => source.to_dtype(dtype).await?,
        Encoding::E4 => clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&source, Fp8Scale::Value(scale))
            .await?
            .with_dequant_dtype(dtype)?,
        Encoding::E5 => clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(&source, Fp8Scale::Value(scale))
            .await?
            .with_dequant_dtype(dtype)?,
    };
    let value = owner
        .narrow(0, 1, tokens)?
        .narrow(1, 1, dim)?
        .narrow(2, 0, heads)?
        .permute(&[0, 2, 1])?;
    assert!(value.start_offset() > 0 && !value.layout().is_contiguous());
    Ok(Operand { owner, value })
}
async fn host(value: &Tensor) -> Result<Vec<f32>> {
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
async fn bytes(value: &Tensor) -> Result<Vec<u8>> {
    if value.quantization().is_some() {
        clumsy_tensor::quantized::encoded_bytes(value).await
    } else {
        to_le_bytes(value).await
    }
}
async fn reference_input(input: &Tensor) -> Result<Tensor> {
    async fn prepare(input: &Tensor) -> Result<Tensor> {
        let input = input.detach();
        match input.quantization() {
            Some(QuantizedFormat::ScaledF8E4M3FN) => Ok(input),
            Some(QuantizedFormat::ScaledF8E5M2) => clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
                &clumsy_tensor::quantized::dequantize::<f32>(&input).await?,
                Fp8Scale::AbsMax,
            )
            .await?
            .with_dequant_dtype(input.dtype()),
            None => clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&input, Fp8Scale::AbsMax).await,
            _ => anyhow::bail!("unexpected attention fixture encoding"),
        }
    }
    clumsy_tensor::autograd::no_grad(prepare(input)).await
}
async fn admission(device: &Device) -> Result<()> {
    let (tokens, length, heads, kv_heads, dim) = (3usize, 37usize, 4usize, 2usize, 33usize);
    let position = (length - tokens) as u32;
    let scale = 1. / (dim as f32).sqrt();
    for query_dtype in [DType::BF16, DType::F32] {
        for kinds in [
            [Encoding::E5, Encoding::E4, Encoding::E4],
            [Encoding::Dense, Encoding::E5, Encoding::Dense],
            [Encoding::E4, Encoding::Dense, Encoding::E5],
            [Encoding::E5, Encoding::E5, Encoding::E5],
            [Encoding::Dense, Encoding::Dense, Encoding::Dense],
            [Encoding::E4, Encoding::E4, Encoding::E4],
        ] {
            let query = operand(device, [tokens, heads, dim], 0, kinds[0], query_dtype).await?;
            let key_dtype = if kinds[1] == Encoding::Dense {
                DType::BF16
            } else {
                DType::F16
            };
            let value_dtype = if kinds[2] == Encoding::Dense {
                DType::F32
            } else {
                DType::BF16
            };
            let key = operand(device, [length, kv_heads, dim], 1, kinds[1], key_dtype).await?;
            let value = operand(device, [length, kv_heads, dim], 2, kinds[2], value_dtype).await?;
            let before = [
                bytes(&query.owner).await?,
                bytes(&key.owner).await?,
                bytes(&value.owner).await?,
            ];
            let q = reference_input(&query.value).await?;
            let k = reference_input(&key.value).await?;
            let v = reference_input(&value.value).await?;
            for window in [None, Some(11)] {
                let expected = sdpa(&q, &k, &v, position, scale, window).await?;
                let actual = sdpa_fp8(&query.value, &key.value, &value.value, position, scale, window).await?;
                assert_eq!(actual.dtype(), query_dtype);
                let actual = host(&actual).await?;
                assert!(actual.iter().all(|v| v.is_finite()));
                assert_eq!(
                    actual,
                    host(&expected).await?,
                    "{device:?} {query_dtype:?} {kinds:?} {window:?}"
                );
                if kinds.iter().any(|kind| *kind != Encoding::Dense) {
                    let automatic = sdpa(&query.value, &key.value, &value.value, position, scale, window).await?;
                    assert_eq!(host(&automatic).await?, actual, "automatic mixed FP8 admission");
                } else {
                    // F32 dense V is accepted by explicit FP8 admission, while
                    // the existing dense SDPA contract still requires BF16 V.
                    assert!(
                        sdpa(&query.value, &key.value, &value.value, position, scale, window)
                            .await
                            .is_err()
                    );
                }
                if window.is_none() {
                    let zero = Tensor::from_slice_on(&vec![0f32; tokens * heads * dim], &[tokens, heads, dim], device)
                        .await?
                        .to_dtype(query_dtype)
                        .await?;
                    let uniform = sdpa_fp8(&zero, &key.value, &value.value, position, scale, window).await?;
                    assert!(
                        actual
                            .iter()
                            .zip(host(&uniform).await?)
                            .any(|(a, b)| (a - b).abs() > 1e-3),
                        "query must affect this nonconstant fixture"
                    );
                }
            }
            for (owner, original) in [&query.owner, &key.owner, &value.owner].into_iter().zip(before) {
                assert_eq!(bytes(owner).await?, original, "attention changed an input allocation");
            }
        }
    }
    decode_interpretation(device).await?;
    Ok(())
}
async fn decode_interpretation(device: &Device) -> Result<()> {
    let (tokens, length, dim) = (2usize, 5usize, 17usize);
    let query = operand(device, [tokens, 2, dim], 0, Encoding::Dense, DType::F32).await?;
    let key = operand(device, [length, 1, dim], 1, Encoding::Dense, DType::BF16).await?;
    let mut raw = (257f32 / 256.).to_le_bytes().to_vec();
    raw.resize(16, 0);
    raw.resize(16 + length * dim, 0x39);
    for token in 0..length {
        raw[16 + token * dim + 1] = 0x38 + token as u8 % 4;
    }
    raw[16 + dim - 1] = 0x7b;
    let value = clumsy_tensor::quantized::from_encoded::<ScaledF8E5M2>(&raw, device)
        .await?
        .reshape(&[length, 1, dim])?
        .with_dequant_dtype(DType::BF16)?;
    let q = reference_input(&query.value).await?;
    let k = reference_input(&key.value).await?;
    let v = reference_input(&value).await?;
    let expected = sdpa(&q, &k, &v, 3, 0.25, None).await?;
    let actual = sdpa(&query.value, &key.value, &value, 3, 0.25, None).await?;
    assert_eq!(host(&actual).await?, host(&expected).await?);
    // The full E5 range sets E4 scale 128.5. E5 0x39 then lies on an E4
    // midpoint; rounding through BF16 would select the other E4 neighbour.
    let rounded = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
        &clumsy_tensor::quantized::dequantize::<BF16>(&value)
            .await?
            .to_dtype(DType::F32)
            .await?,
        Fp8Scale::AbsMax,
    )
    .await?;
    let wrong = sdpa(&q, &k, &rounded, 3, 0.25, None).await?;
    assert!(
        host(&expected)
            .await?
            .iter()
            .zip(host(&wrong).await?)
            .any(|(a, b)| (a - b).abs() > 0.125),
        "fixture must distinguish raw scaled values from BF16 reconstruction"
    );
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&value).await?, raw);
    Ok(())
}

async fn gradients(device: &Device) -> Result<()> {
    let (tokens, length, heads, dim) = (3usize, 19usize, 2usize, 17usize);
    for query_dtype in [DType::BF16, DType::F32] {
        let query = operand(device, [tokens, heads, dim], 0, Encoding::Dense, query_dtype)
            .await?
            .value
            .with_grad_dtype(DType::F32)?;
        let key = operand(device, [length, 1, dim], 1, Encoding::Dense, DType::BF16)
            .await?
            .value
            .with_grad_dtype(DType::F32)?;
        let value = operand(device, [length, 1, dim], 2, Encoding::Dense, DType::F32)
            .await?
            .value
            .with_grad_dtype(DType::F32)?;
        let encoded_query =
            clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(&query, Fp8Scale::Value(0.37)).await?;
        let encoded_value =
            clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(&value, Fp8Scale::Value(0.7)).await?;
        let q = reference_input(&encoded_query).await?.with_grad_dtype(DType::F32)?;
        let k = reference_input(&key).await?.with_grad_dtype(DType::F32)?;
        let v = reference_input(&encoded_value).await?.with_grad_dtype(DType::F32)?;
        let actual = sdpa(&encoded_query, &key, &encoded_value, 16, 0.25, Some(11)).await?;
        let expected = sdpa(&q, &k, &v, 16, 0.25, Some(11)).await?;
        assert_eq!(host(&actual).await?, host(&expected).await?);
        let seed = (0..tokens * heads * dim)
            .map(|i| ((i * 7 % 13) as f32 - 6.) / 8.)
            .collect::<Vec<_>>();
        let seed = Tensor::from_slice_on(&seed, &[tokens, heads, dim], device).await?;
        let actual = backward(&actual, Some(&seed), BackwardMode::Detached).await?;
        let expected = backward(&expected, Some(&seed), BackwardMode::Detached).await?;
        for (name, original, prepared) in [("Q", &query, &q), ("K", &key, &k), ("V", &value, &v)] {
            let actual = host(actual.get(original)?.expect("original input gradient")).await?;
            let expected = host(expected.get(prepared)?.expect("prepared E4 gradient")).await?;
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual.iter().any(|v| v.abs() > 1e-6),
                "{name} fixture must exercise its gradient"
            );
            assert!(
                actual.iter().zip(&expected).all(|(a, e)| (a - e).abs() < 1e-5),
                "{device:?} {query_dtype:?} {name}: original producer gradient differs from E4 reference"
            );
        }
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn replay_forward(
    cache: &clumsy_tensor::paged::Fp8PagedKv,
    batch: &clumsy_tensor::paged::PagedBatch,
    query: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let encoded = clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(query, Fp8Scale::AbsMax).await?;
    let output = cache.attention(0, batch, &encoded, 0.25, Some(5)).await?;
    Ok((encoded, output))
}
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn replay(device: &Device) -> Result<()> {
    use clumsy_tensor::{
        NativeGraphCapture,
        TensorMut,
        paged::{
            Fp8PagedKv,
            KvSequence,
        },
    };
    let (tokens, length, dim) = (3usize, 9usize, 17usize);
    let pages = [0, 1, 2];
    let mut cache = Fp8PagedKv::new(1, 3, 4, 1, dim, device).await?;
    let initial = cache
        .prepare(&[KvSequence {
            position: 0,
            count: length,
            blocks: &pages,
        }])
        .await?;
    let key = operand(device, [length, 1, dim], 1, Encoding::Dense, DType::BF16).await?;
    let value = operand(device, [length, 1, dim], 2, Encoding::Dense, DType::F32).await?;
    cache.append_kv(0, &initial, &key.value, &value.value).await?;
    let batch = cache
        .prepare_capacity(
            &[KvSequence {
                position: 6,
                count: tokens,
                blocks: &pages,
            }],
            12,
        )
        .await?;
    let cache_before = bytes(&cache.storage()).await?;
    let mut query = TensorMut::full(0.25f32, &[tokens, 2, dim], device).await?;
    drop(replay_forward(&cache, &batch, &query).await?);
    let mut frame = NativeGraphCapture::record(device)?;
    drop(replay_forward(&cache, &batch, &query).await?);
    unsafe {
        frame.begin_capture()?;
    }
    let outputs = replay_forward(&cache, &batch, &query).await;
    let graph = frame.finish();
    let (encoded, output) = outputs?;
    let mut graph = graph?;
    let mut previous_scale = None;
    for (step, magnitude) in [0.25f32, 1.5, -0.75].into_iter().enumerate() {
        let mut values = Vec::new();
        for token in 0..tokens {
            for head in 0..2 {
                for column in 0..dim {
                    values.push(sample(0, token, head, column) * magnitude);
                }
            }
        }
        if step == 1 {
            let mut invalid = values.clone();
            invalid[0] = f32::NAN;
            query.set_slice(&invalid).await?;
            assert!(
                unsafe { graph.launch() }.is_err(),
                "captured E5 preparation must reject NaN"
            );
        }
        query.set_slice(&values).await?;
        unsafe {
            graph.launch()?;
        }
        let eager_query = clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(&query, Fp8Scale::AbsMax).await?;
        let reference = reference_input(&eager_query).await?;
        let expected = cache.attention(0, &batch, &reference, 0.25, Some(5)).await?;
        let actual_bytes = clumsy_tensor::quantized::encoded_bytes(&encoded).await?;
        assert_eq!(
            actual_bytes,
            clumsy_tensor::quantized::encoded_bytes(&eager_query).await?,
            "captured E5 header and payload must be current"
        );
        let scale = f32::from_le_bytes(actual_bytes[..4].try_into().unwrap());
        assert_ne!(Some(scale), previous_scale, "query header must change between replays");
        previous_scale = Some(scale);
        assert_eq!(
            host(&output).await?,
            host(&expected).await?,
            "captured E5 query conversion differs from eager E4"
        );
    }
    assert_eq!(
        bytes(&cache.storage()).await?,
        cache_before,
        "query-only replay changed KV pages"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_fp8_attention_inputs() -> Result<()> {
    admission(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_fp8_attention_input_gradients() -> Result<()> {
    gradients(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires SM89+ and current CUDA NN/DATA images built with PTX 8.4+"]
async fn cuda_sm89_fp8_attention_inputs() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::cuda_with_images(0, images)?;
    admission(&device).await?;
    gradients(&device).await?;
    replay(&device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP NN/DATA images"]
async fn hip_fp8_attention_inputs() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::hip_with_images(0, images)?;
    admission(&device).await?;
    gradients(&device).await?;
    replay(&device).await
}
