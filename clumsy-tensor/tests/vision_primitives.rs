//! Independent ATen answers exercise the shared operations used by vision towers.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::normalization::layer_norm;
use clumsy_tensor::paged::{
    sdpa,
    sdpa_noncausal,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
};

fn values(case: &serde_json::Value, key: &str) -> Vec<f32> {
    case[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect()
}
async fn tensor(values: &[f32], shape: &[usize], device: &Device, strided: bool) -> Result<Tensor> {
    if strided {
        let data = values
            .iter()
            .flat_map(|&v| [BF16::from_f32(v), BF16::from_f32(99.)])
            .collect::<Vec<_>>();
        let strides = (0..shape.len())
            .map(|i| 2 * shape[i + 1..].iter().product::<usize>())
            .collect::<Vec<_>>();
        Tensor::from_slice_on(&data, &[data.len()], device)
            .await?
            .view(DynLayout::strided(shape, &strides)?, 0)
    } else {
        Tensor::from_slice_on(
            &values.iter().copied().map(BF16::from_f32).collect::<Vec<_>>(),
            shape,
            device,
        )
        .await
    }
}
async fn close(actual: &Tensor, expected: &[f32], round: bool, name: &str) -> Result<()> {
    let actual = actual.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    assert_eq!(actual.numel(), expected.len(), "{name}");
    for (i, (&actual, &expected)) in actual.as_slice::<f32>()?.iter().zip(expected).enumerate() {
        let expected = if round {
            BF16::from_f32(expected).to_f32()
        } else {
            expected
        };
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
            "{name}[{i}]: {actual} != {expected}"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn noncausal_rectangular_attention_and_vjp_match_aten() -> Result<()> {
    let reference: serde_json::Value = serde_json::from_str(include_str!("fixtures/vision_primitives.json"))?;
    let device = Device::from_env()?;
    for case in reference["attention"].as_array().unwrap() {
        let shape = case["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect::<Vec<_>>();
        let [queries, keys, heads, kv_heads, dim] = shape.try_into().unwrap();
        for strided in [false, true] {
            let q = tensor(&values(case, "q"), &[queries, heads, dim], &device, strided)
                .await?
                .with_grad_dtype(DType::BF16)?;
            let k = tensor(&values(case, "k"), &[keys, kv_heads, dim], &device, strided)
                .await?
                .with_grad_dtype(DType::BF16)?;
            let v = tensor(&values(case, "v"), &[keys, kv_heads, dim], &device, !strided)
                .await?
                .with_grad_dtype(DType::BF16)?;
            let seed = tensor(&values(case, "seed"), &[queries, heads, dim], &device, strided).await?;
            let output = sdpa_noncausal(&q, &k, &v, 0.5).await?;
            close(&output, &values(case, "output"), false, "attention").await?;
            let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
            for (leaf, name) in [(&q, "dq"), (&k, "dk"), (&v, "dv")] {
                close(gradients.get(leaf)?.unwrap(), &values(case, name), false, name).await?;
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn noncausal_first_query_reads_future_keys() -> Result<()> {
    let device = Device::from_env()?;
    let q = tensor(&[0.; 12], &[3, 1, 4], &device, true).await?;
    let k = tensor(&[0.; 12], &[3, 1, 4], &device, false).await?;
    let v = tensor(
        &[1., 2., 3., 4., 4., 5., 6., 7., 7., 8., 9., 10.],
        &[3, 1, 4],
        &device,
        true,
    )
    .await?;
    close(
        &sdpa_noncausal(&q, &k, &v, 1.).await?,
        &[4., 5., 6., 7.].repeat(3),
        false,
        "full mean",
    )
    .await?;
    close(
        &sdpa(&q, &k, &v, 0, 1., None).await?.narrow(0, 0, 1)?,
        &[1., 2., 3., 4.],
        false,
        "causal first",
    )
    .await?;
    assert!(sdpa_noncausal(&q, &k, &v, f32::NAN).await.is_err());
    assert!(
        sdpa_noncausal(&q, &k.narrow(0, 0, 0)?, &v.narrow(0, 0, 0)?, 1.)
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn noncausal_tiled_and_grouped_attention_read_all_keys() -> Result<()> {
    let device = Device::from_env()?;
    // Q129 crosses query tiles; Q1 uses grouped-head packing and, on native
    // CUDA, a long enough key sequence to exercise split-KV combination.
    // Power-of-two key counts make the uniform attention mean exactly
    // representable, independently of an external model or softmax reference.
    // The key/16 term gives aligned key tiles different means, so dropping a
    // tile/split cannot hide behind identical repeating value blocks.
    for (queries, keys, dim) in [(129, 256, 64), (1, 1024, 128)] {
        let (heads, kv_heads) = (4, 2);
        let q = tensor(&vec![0.; queries * heads * dim], &[queries, heads, dim], &device, false).await?;
        let k = tensor(&vec![0.; keys * kv_heads * dim], &[keys, kv_heads, dim], &device, false).await?;
        let values = (0..keys)
            .flat_map(|key| {
                (0..kv_heads).flat_map(move |head| {
                    (0..dim).map(move |channel| {
                        (key % 16) as f32 / 16.
                            + (key / 16) as f32 / 64.
                            + head as f32 / 4.
                            + (channel % 8) as f32 / 32.
                    })
                })
            })
            .collect::<Vec<_>>();
        let v = tensor(&values, &[keys, kv_heads, dim], &device, false).await?;
        let expected = (0..queries)
            .flat_map(|_| {
                (0..heads).flat_map(move |head| {
                    (0..dim).map(move |channel| {
                        15. / 32. + (keys / 16 - 1) as f32 / 128. + (head / 2) as f32 / 4. + (channel % 8) as f32 / 32.
                    })
                })
            })
            .collect::<Vec<_>>();
        close(&sdpa_noncausal(&q, &k, &v, 1.).await?, &expected, false, "tiled mean").await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_affine_layer_norm_preserves_mixed_cotangents() -> Result<()> {
    let reference: serde_json::Value = serde_json::from_str(include_str!("fixtures/vision_primitives.json"))?;
    let device = Device::from_env()?;
    for gradients in [
        [DType::BF16; 3],
        [DType::F32; 3],
        [DType::BF16, DType::F32, DType::BF16],
        [DType::F32, DType::BF16, DType::F32],
    ] {
        for needed in [
            [true; 3],
            [true, false, false],
            [false, true, false],
            [false, false, true],
            [true, true, false],
            [true, false, true],
            [false, true, true],
        ] {
            let wide = gradients
                .into_iter()
                .zip(needed)
                .any(|(dtype, needed)| needed && dtype == DType::F32);
            let case = &reference["layer_norm"][usize::from(wide)];
            let mut inputs = [
                tensor(&values(case, "input"), &[3, 4], &device, true).await?,
                tensor(&values(case, "weight"), &[4], &device, true).await?,
                tensor(&values(case, "bias"), &[4], &device, false).await?,
            ];
            for ((input, needed), dtype) in inputs.iter_mut().zip(needed).zip(gradients) {
                if needed {
                    *input = input.with_grad_dtype(dtype)?;
                }
            }
            let [x, w, b] = &inputs;
            let output = layer_norm(x, w, b, 1e-6).await?;
            close(&output, &values(case, "output"), false, "LayerNorm").await?;
            let seed = Tensor::from_slice_on(&values(case, "seed"), &[3, 4], &device)
                .await?
                .to_dtype(if wide { DType::F32 } else { DType::BF16 })
                .await?;
            let result = backward(&output, Some(&seed), BackwardMode::Detached).await?;
            for (((leaf, name), dtype), needed) in
                [x, w, b].into_iter().zip(["dx", "dw", "db"]).zip(gradients).zip(needed)
            {
                if needed {
                    let gradient = result.get(leaf)?.unwrap();
                    assert_eq!(gradient.dtype(), dtype);
                    close(gradient, &values(case, name), dtype == DType::BF16, name).await?;
                }
            }
            assert!(backward(&output, Some(&seed), BackwardMode::Recorded).await.is_err());
        }
    }
    Ok(())
}
