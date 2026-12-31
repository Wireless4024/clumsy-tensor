//! Requested-gradient contracts for the portable BF16 attention rule.
use clumsy_compute::{
    BF16,
    memory::Global,
};
use clumsy_kernels::nn::stream::{
    FinalizeArgs,
    clumsy_attention_backward_finalize,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::kernel::Kernel;
use clumsy_tensor::operation::reduction;
use clumsy_tensor::paged::{
    Bf16PagedKv,
    KvSequence,
    sdpa,
    sdpa_masked_noncausal,
    sdpa_noncausal,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    ValueSpec,
};

#[clumsy_tensor::test]
async fn fused_kv_finalization_matches_the_original_device_composition() -> Result<()> {
    let device = Device::from_env()?;
    let terms = [
        -0.0f32,
        0.0,
        1.0 + 1.0 / 256.0,
        -1.0,
        33_554_432.0,
        1.0,
        -33_554_432.0,
        1.0 / 256.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(1),
    ];
    for (slots, kv_heads, dim, group) in [
        (0usize, 2usize, 3usize, 4usize),
        (1, 1, 1, 1),
        (3, 2, 3, 1),
        (3, 2, 3, 2),
        (3, 1, 1, 3),
        (1, 3, 1, 4),
        (1, 1, 3, 8),
        (3, 2, 3, 16),
        (3, 2, 3, 32),
        (3, 2, 3, 33),
        (3, 2, 3, 65),
        (3, 2, 3, 127),
    ] {
        let elements = slots * kv_heads * dim;
        let values = (0..elements * group + 1)
            .map(|i| terms[i % terms.len()])
            .collect::<Vec<_>>();
        let source = Tensor::from_slice_on(&values, &[values.len()], &device)
            .await?
            .narrow(0, 1, elements * group)?
            .reshape(&[slots, kv_heads, group, dim])?;
        for scale in [None, Some(0.12345f32), Some(-0.0)] {
            let scaled = if let Some(scale) = scale {
                source.mul_scalar(scale).await?
            } else {
                source.clone()
            };
            let expected = reduction::sum_to_shape(
                &scaled.to_dtype(DType::BF16).await?.to_dtype(DType::F32).await?,
                &[slots, kv_heads, 1, dim],
            )
            .await?
            .to_dtype(DType::BF16)
            .await?;
            // SAFETY: the initialized source includes each dense group with an
            // offset origin; the fresh output is disjoint and the shape uses
            // the original generic row reduction (or group-one identity).
            let [actual] = unsafe {
                Kernel::new(&device, &clumsy_kernels::NN, &clumsy_attention_backward_finalize::TYPED)
                    .allocate(
                        &[&source],
                        [ValueSpec::dense::<BF16>(&[slots, kv_heads, dim], device.clone())?],
                        &[],
                        &(),
                        |input, output, _| {
                            Ok(FinalizeArgs {
                                source: Global::new(input[0].dense()?),
                                output: Global::new_mut(output[0].dense()?),
                                elements: elements as u64,
                                dim: dim as u32,
                                group: group as u32,
                                scale: scale.unwrap_or(1.0),
                                scaled: u32::from(scale.is_some()),
                            })
                        },
                    )
                    .await?
            };
            for (i, (actual, expected)) in read(&actual).await?.into_iter().zip(read(&expected).await?).enumerate() {
                assert!(
                    (actual.is_nan() && expected.is_nan()) || actual.to_bits() == expected.to_bits(),
                    "group={group} shape={slots}/{kv_heads}/{dim} scale={scale:?} i={i}: {actual} != {expected}"
                );
            }
        }
    }
    Ok(())
}

fn values(source: &serde_json::Value, name: &str) -> Vec<f32> {
    source[name]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect()
}

async fn tensor(values: &[f32], shape: [usize; 3], device: &Device, strided: bool, dtype: DType) -> Result<Tensor> {
    if !strided {
        return Tensor::from_slice_on(values, &shape, device)
            .await?
            .to_dtype(dtype)
            .await;
    }
    let mut storage = vec![991.0];
    storage.extend(values.iter().flat_map(|&v| [v, 991.0]));
    Tensor::from_slice_on(&storage, &[storage.len()], device)
        .await?
        .to_dtype(dtype)
        .await?
        .view(
            DynLayout::strided(&shape, &[shape[1] * shape[2] * 2, shape[2] * 2, 2])?,
            1,
        )
}

async fn read(tensor: &Tensor) -> Result<Vec<f32>> {
    let tensor = tensor.to_dtype(DType::F32).await?.to_device(&Device::Cpu).await?;
    Ok(tensor.as_slice::<f32>()?.to_vec())
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
            "gradient[{i}]: {actual} != {expected}"
        );
    }
}

async fn leaves(
    data: [&[f32]; 3],
    shape: [usize; 5],
    mask: u8,
    gradient: [DType; 3],
    device: &Device,
) -> Result<[Tensor; 3]> {
    let [queries, keys, heads, kv_heads, dim] = shape;
    let mut result = [
        tensor(data[0], [queries, heads, dim], device, mask & 1 != 0, DType::BF16).await?,
        tensor(data[1], [keys, kv_heads, dim], device, mask & 2 != 0, DType::BF16).await?,
        tensor(data[2], [keys, kv_heads, dim], device, mask & 4 != 0, DType::BF16).await?,
    ];
    for (i, input) in result.iter_mut().enumerate() {
        if mask & (1 << i) != 0 {
            *input = input.with_grad_dtype(gradient[i])?;
        }
    }
    Ok(result)
}

async fn check(
    output: &Tensor,
    seed: &Tensor,
    inputs: &[Tensor; 3],
    mask: u8,
    dtype: [DType; 3],
    expected: &[Vec<f32>; 3],
) -> Result<()> {
    if mask == 0 {
        assert!(!output.requires_grad());
        return Ok(());
    }
    let gradients = backward(output, Some(seed), BackwardMode::Detached).await?;
    for (i, input) in inputs.iter().enumerate() {
        let gradient = gradients.get(input)?;
        if mask & (1 << i) == 0 {
            assert!(gradient.is_none());
            continue;
        }
        let gradient = gradient.expect("requested gradient");
        assert_eq!(gradient.shape(), input.shape());
        assert_eq!(gradient.dtype(), dtype[i]);
        assert!(gradient.device().same_device(&input.device()));
        assert!(gradient.layout().is_contiguous());
        close(&read(gradient).await?, &expected[i]);
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn requested_bf16_gradients_match_flash_attention() -> Result<()> {
    let device = Device::from_env()?;
    let causal: serde_json::Value = serde_json::from_str(include_str!("fixtures/paged_backward.json"))?;
    let vision: serde_json::Value = serde_json::from_str(include_str!("fixtures/vision_primitives.json"))?;
    for (reference, causal) in
        std::iter::once((&causal, true)).chain(vision["attention"].as_array().unwrap().iter().map(|v| (v, false)))
    {
        let shape: [usize; 5] = if causal {
            [3, 3, 4, 2, 4]
        } else {
            reference["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap()
        };
        let data = [values(reference, "q"), values(reference, "k"), values(reference, "v")];
        let expected = [
            values(reference, "dq"),
            values(reference, "dk"),
            values(reference, "dv"),
        ];
        let seed = tensor(
            &values(reference, "seed"),
            [shape[0], shape[2], shape[4]],
            &device,
            true,
            DType::BF16,
        )
        .await?;
        for mask in 0..8 {
            let inputs = leaves([&data[0], &data[1], &data[2]], shape, mask, [DType::BF16; 3], &device).await?;
            let [q, k, v] = &inputs;
            let output = if causal {
                sdpa(q, k, v, 0, 0.5, None).await?
            } else {
                sdpa_noncausal(q, k, v, 0.5).await?
            };
            check(&output, &seed, &inputs, mask, [DType::BF16; 3], &expected).await?;
        }
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn requested_mixed_precision_tails_preserve_retained_values() -> Result<()> {
    let device = Device::from_env()?;
    let dtype = [DType::F32, DType::BF16, DType::F32];
    // Exercise tails on both sides of the native 128-column backward boundary.
    for (dim, masked) in [(33, false), (33, true), (129, false)] {
        let shape = [3, 7, 4, 2, dim];
        let data: [Vec<f32>; 3] = std::array::from_fn(|i| {
            let len = if i == 0 { 3 * 4 * dim } else { 7 * 2 * dim };
            (0..len)
                .map(|j| (((j * 13 + i * 19) % 127) as i32 - 63) as f32 / 128.)
                .collect()
        });
        // Non-BF16 seed values exercise the rule's incoming BF16 conversion.
        let seed_values = (0..3 * 4 * dim)
            .map(|i| ((i % 17) as f32 - 8.) * 0.000_123)
            .collect::<Vec<_>>();
        let seed = tensor(&seed_values, [3, 4, dim], &device, true, DType::F32).await?;
        let mut expected = [Vec::new(), Vec::new(), Vec::new()];
        for mask in [7, 1, 2, 3, 4, 5, 6] {
            let inputs = leaves([&data[0], &data[1], &data[2]], shape, mask, dtype, &device).await?;
            let [q, k, v] = &inputs;
            let output = if masked {
                sdpa_masked_noncausal(q, k, v, 0.125).await?
            } else {
                sdpa_noncausal(q, k, v, 0.125).await?
            };
            let seed = seed.to_dtype(output.gradient_spec().unwrap().dtype()).await?;
            if mask == 7 {
                let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
                for (i, input) in inputs.iter().enumerate() {
                    expected[i] = read(gradients.get(input)?.unwrap()).await?;
                }
                // The other masks use this result as their reference. A
                // BF16 round-trip of every dQ would otherwise pass unnoticed.
                assert!(expected[0].iter().any(|&x| BF16::from_f32(x).to_f32() != x));
            } else {
                check(&output, &seed, &inputs, mask, dtype, &expected).await?;
            }
        }
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn requested_paged_gradients_keep_saved_maps_and_inputs() -> Result<()> {
    let device = Device::from_env()?;
    let reference: serde_json::Value = serde_json::from_str(include_str!("fixtures/paged_backward.json"))?;
    let data = [
        values(&reference, "q"),
        values(&reference, "k"),
        values(&reference, "v"),
    ];
    let expected = [
        values(&reference, "dq"),
        values(&reference, "dk"),
        values(&reference, "dv"),
    ];
    let seed = tensor(&values(&reference, "seed"), [3, 4, 4], &device, true, DType::BF16).await?;
    for mask in [1, 6] {
        let inputs = leaves(
            [&data[0], &data[1], &data[2]],
            [3, 3, 4, 2, 4],
            mask,
            [DType::BF16; 3],
            &device,
        )
        .await?;
        let [q, k, v] = &inputs;
        let mut cache = Bf16PagedKv::new(1, 3, 2, 2, 4, &device).await?;
        let blocks = [2, 0];
        let mut batch = cache
            .prepare(&[KvSequence {
                position: 0,
                count: 3,
                blocks: &blocks,
            }])
            .await?;
        cache.append_kv(0, &batch, k, v).await?;
        let output = cache.attention(0, &batch, q, 0.5, None).await?;
        batch
            .update(&[KvSequence {
                position: 0,
                count: 3,
                blocks: &[0, 2],
            }])
            .await?;
        let reuse = cache
            .prepare(&[KvSequence {
                position: 0,
                count: 3,
                blocks: &blocks,
            }])
            .await?;
        let zero = tensor(&[0.; 24], [3, 2, 4], &device, false, DType::BF16).await?;
        clumsy_tensor::no_grad(cache.append_attention(0, &reuse, q, &zero, &zero, 0.5)).await?;
        drop((cache, reuse, batch));
        check(&output, &seed, &inputs, mask, [DType::BF16; 3], &expected).await?;
        assert!(backward(&output, Some(&seed), BackwardMode::Recorded).await.is_err());
    }
    Ok(())
}
