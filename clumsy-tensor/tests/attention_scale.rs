use clumsy_compute::encoding::ScaledF8E4M3FN;
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    Fp8Scale,
    Result,
    Tensor,
    paged::{
        Bf16PagedKv,
        F32PagedKv,
        Fp8PagedKv,
        KvSequence,
        TurboQuantPagedKv,
        sdpa,
        sdpa_fp8,
        sdpa_noncausal,
    },
};

async fn check_scales(name: &str, mut attention: impl AsyncFnMut(f32) -> Result<Tensor>) -> Result<()> {
    // Establish that the route, dtype and fixture are supported before checking
    // errors. One visible key gives weight one, so the stored value must be 2.
    // The smallest normal scale is the accepted boundary.
    for scale in [0.5, f32::MIN_POSITIVE] {
        let output = attention(scale)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .to_dtype(DType::F32)
            .await?;
        assert_eq!(output.as_slice::<f32>()?.to_vec(), [2.0], "{name} scale={scale}");
    }
    for scale in [
        0.0,
        -0.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN_POSITIVE.next_down(),
        1e-39,
        f32::from_bits(1),
    ] {
        let error = attention(scale).await.expect_err("invalid attention scale accepted");
        assert!(
            error.to_string().starts_with("attention scale must be"),
            "{name} scale={scale}: {error:#}"
        );
    }
    Ok(())
}

async fn operands(device: &Device) -> Result<[Tensor; 3]> {
    Ok([
        Tensor::from_slice_on(&[BF16::ZERO], &[1, 1, 1], device).await?,
        Tensor::from_slice_on(&[BF16::ZERO], &[1, 1, 1], device).await?,
        Tensor::from_slice_on(&[BF16::from_f32(2.0)], &[1, 1, 1], device).await?,
    ])
}

#[clumsy_compute_macros::test]
async fn dense_sdpa_rejects_invalid_scales_before_conversion_or_training() -> Result<()> {
    let device = Device::from_env()?;
    let [query, key, value] = operands(&device).await?;
    let encoded_key = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&key, Fp8Scale::Value(1.0)).await?;
    for query in [
        query.clone(),
        query.to_dtype(DType::F32).await?,
        query.with_grad_dtype(DType::BF16)?,
    ] {
        check_scales("dense causal", async |scale| {
            sdpa(&query, &key, &value, 0, scale, None).await
        })
        .await?;
        check_scales("dense noncausal", async |scale| {
            sdpa_noncausal(&query, &key, &value, scale).await
        })
        .await?;
        check_scales("explicit FP8", async |scale| {
            sdpa_fp8(&query, &key, &value, 0, scale, None).await
        })
        .await?;
        check_scales("encoded dispatch", async |scale| {
            sdpa(&query, &encoded_key, &value, 0, scale, None).await
        })
        .await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn dense_paged_attention_rejects_invalid_scales_including_f32_compatibility() -> Result<()> {
    let device = Device::from_env()?;
    let [query, key, value] = operands(&device).await?;
    let sequence = [KvSequence {
        position: 0,
        count: 1,
        blocks: &[0],
    }];
    let mut bf16 = Bf16PagedKv::new(1, 1, 1, 1, 1, &device).await?;
    let batch = bf16.prepare(&sequence).await?;
    bf16.append_kv(0, &batch, &key, &value).await?;
    for query in [
        query.clone(),
        query.to_dtype(DType::F32).await?,
        query.with_grad_dtype(DType::BF16)?,
    ] {
        check_scales("BF16 cache", async |scale| {
            bf16.attention(0, &batch, &query, scale, None).await
        })
        .await?;
    }
    let mut f32 = F32PagedKv::new(1, 1, 1, 1, 1, &device).await?;
    let batch = f32.prepare(&sequence).await?;
    let query = Tensor::from_slice_on(&[0.0f32], &[1, 1, 1], &device).await?;
    let key = key.to_dtype(DType::F32).await?;
    let value = value.to_dtype(DType::F32).await?;
    f32.append_kv(0, &batch, &key, &value).await?;
    check_scales("F32 cache", async |scale| {
        f32.attention(0, &batch, &query, scale, None).await
    })
    .await
}

#[clumsy_compute_macros::test]
async fn compressed_paged_attention_rejects_invalid_scales() -> Result<()> {
    let device = Device::from_env()?;
    let [query, key, value] = operands(&device).await?;
    let sequence = [KvSequence {
        position: 0,
        count: 1,
        blocks: &[0],
    }];
    let mut fp8 = Fp8PagedKv::new(1, 1, 1, 1, 1, &device).await?;
    let batch = fp8.prepare(&sequence).await?;
    fp8.append_kv(0, &batch, &key, &value).await?;
    for query in [
        query.clone(),
        query.to_dtype(DType::F32).await?,
        query.clone().with_grad_dtype(DType::BF16)?,
    ] {
        check_scales("FP8 cache", async |scale| {
            fp8.attention(0, &batch, &query, scale, None).await
        })
        .await?;
    }
    // D=1 has a sign-only rotation and centroids ±1, so this codec also preserves
    // the scalar value 2 exactly. Larger dimensions need a codec-aware oracle.
    let mut turboquant = TurboQuantPagedKv::new(1, 1, 1, 1, 1, &device).await?;
    let batch = turboquant.prepare(&sequence).await?;
    turboquant.append_kv(0, &batch, &key, &value).await?;
    check_scales("TurboQuant cache", async |scale| {
        turboquant.attention(0, &batch, &query, scale, None).await
    })
    .await?;
    #[cfg(feature = "ggml")]
    {
        let mut q8 = clumsy_tensor::paged::Q8PagedKv::new(1, 1, 1, 1, 1, &device).await?;
        let batch = q8.prepare(&sequence).await?;
        q8.append_kv(0, &batch, &key, &value).await?;
        check_scales("Q8 cache", async |scale| {
            q8.attention(0, &batch, &query, scale, None).await
        })
        .await?;
    }
    Ok(())
}
