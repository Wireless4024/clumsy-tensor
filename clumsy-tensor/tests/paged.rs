use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::shape;
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    paged::{
        Bf16PagedKv,
        KvSequence,
        sdpa,
        sdpa_fp8,
        sdpa_masked_noncausal,
        sdpa_masked_window,
        sdpa_noncausal,
        sdpa_padded_prefix,
    },
};
#[path = "../examples/common/paged_reference.rs"]
mod reference;

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and the current NN artifact"]
#[allow(clippy::excessive_precision)] // Captured F32 values retain their full decimal expansions.
async fn cuda_split_combine_respects_bf16_budget() -> Result<()> {
    use clumsy_compute::memory::Global;
    use clumsy_kernels::nn::flash::{
        Combine,
        clumsy_flash_combine_bf16,
    };
    use clumsy_tensor::{
        ValueSpec,
        operation::kernel::Kernel,
    };
    // Captured Clumsy split intermediates and ATen CUDA output from Q17/K129/D128.
    // BF16 output has the same accuracy budget with built-in and vendor math.
    let device = if let Ok(directory) = std::env::var("CLUMSY_TEST_KERNEL_IMAGES") {
        Device::cuda_with_images(
            0,
            clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))?,
        )?
    } else {
        Device::cuda(0)?
    };
    let values = [vec![0.2246031016111374f32; 128], vec![0.50390625; 128]].concat();
    let partial = Tensor::from_slice_on(&values, &[2, 128], &device).await?;
    let lse = Tensor::from_slice_on(&[5.1933135986328125f32, -1.141383171081543], &[2], &device).await?;
    let [output] = unsafe {
        Kernel::new(&device, &clumsy_kernels::NN, &clumsy_flash_combine_bf16::TYPED)
            .allocate(
                &[&partial, &lse],
                [ValueSpec::dense::<BF16>(&[128], device.clone())?],
                &[],
                &(),
                |input, output, _| {
                    Ok(Combine {
                        partial: Global::new(input[0].dense()?),
                        lse: Global::new(input[1].dense()?),
                        output: Global::new_mut(output[0].dense()?),
                        final_lse: Global::new_mut(std::ptr::null_mut()),
                        rows: 1,
                        dim: 128,
                        splits: 2,
                    })
                },
            )
            .await?
    };
    let output = output.to_device(&Device::Cpu).await?;
    for value in output.as_slice::<BF16>()?.iter() {
        assert!(
            reference::matches(value.to_f32(), 0.2255859375, true),
            "actual={value:?}"
        );
    }
    Ok(())
}

fn value(sequence: usize, position: usize, head: usize, channel: usize) -> f32 {
    ((sequence * 3 + position * 7 + head * 5 + channel * 3) % 17) as f32 / 4.0 - 2.0
}
async fn projection(
    values: Vec<f32>,
    shape: [usize; 3],
    device: &Device,
    strided: bool,
    dtype: DType,
) -> Result<Tensor> {
    if !strided {
        return Tensor::from_slice_on(&values, &shape, device)
            .await?
            .to_dtype(dtype)
            .await;
    }
    let storage = values.into_iter().flat_map(|x| [x, 991.0]).collect::<Vec<_>>();
    Tensor::from_slice_on(&storage, &[storage.len()], device)
        .await?
        .to_dtype(dtype)
        .await?
        .view(
            DynLayout::strided(&shape, &[shape[1] * shape[2] * 2, shape[2] * 2, 2])?,
            0,
        )
}
async fn step(
    cache: &mut Bf16PagedKv,
    batch: &clumsy_tensor::paged::PagedBatch,
    positions: &[(usize, usize, usize)],
    dim: usize,
    device: &Device,
    dtype: DType,
) -> Result<()> {
    let mut q = Vec::new();
    let mut k = Vec::new();
    let mut v = Vec::new();
    let mut expected = Vec::new();
    for &(sequence, start, count) in positions {
        for position in start..start + count {
            for head in 0..4 {
                let channel = (position + head * 3) % dim;
                let kv = head / 2;
                for d in 0..dim {
                    q.push(if d == channel { 64.0 } else { 0.0 });
                }
                let selected = (0..=position)
                    .filter(|p| (p + kv * 5) % dim == channel)
                    .collect::<Vec<_>>();
                let selected = if selected.is_empty() {
                    (0..=position).collect()
                } else {
                    selected
                };
                for d in 0..dim {
                    let sum = selected.iter().map(|&p| value(sequence, p, kv, d)).sum::<f32>();
                    expected.push(BF16::from_f32(sum / selected.len() as f32).to_f32());
                }
            }
            for head in 0..2 {
                for d in 0..dim {
                    k.push(if d == (position + head * 5) % dim { 1.0 } else { -1.0 });
                    v.push(value(sequence, position, head, d));
                }
            }
        }
    }
    let tokens = batch.token_count();
    let q = projection(q, [tokens, 4, dim], device, true, dtype).await?;
    let k = projection(k, [tokens, 2, dim], device, true, dtype).await?;
    let v = projection(v, [tokens, 2, dim], device, false, dtype).await?;
    let actual = cache
        .append_attention(1, batch, &q, &k, &v, 1.0)
        .await?
        .to_device(&Device::Cpu)
        .await?;
    assert_eq!(actual.dtype(), dtype);
    let actual = actual.to_dtype(DType::F32).await?;
    for (i, (&actual, &expected)) in actual.as_slice::<f32>()?.iter().zip(&expected).enumerate() {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
            "{device:?} D={dim} index={i}: {actual} != {expected}"
        );
    }
    Ok(())
}
async fn paged(device: &Device) -> Result<()> {
    for dtype in [DType::F32, DType::BF16] {
        for dim in [32, 128] {
            let mut cache = Bf16PagedKv::new(2, 64, 7, 2, dim, device).await?;
            let storage = cache.storage();
            assert_eq!(storage.dtype(), DType::BF16);
            let a = (0..20).map(|i| (i * 7) % 32).collect::<Vec<u32>>();
            let b = (0..20).map(|i| 32 + (i * 7) % 32).collect::<Vec<u32>>();
            let prefill = [
                KvSequence {
                    position: 0,
                    count: 129,
                    blocks: &a,
                },
                KvSequence {
                    position: 0,
                    count: 3,
                    blocks: &b,
                },
            ];
            let batch = cache.prepare(&prefill).await?;
            step(&mut cache, &batch, &[(0, 0, 129), (1, 0, 3)], dim, device, dtype).await?;
            let decode = [
                KvSequence {
                    position: 129,
                    count: 1,
                    blocks: &a,
                },
                KvSequence {
                    position: 3,
                    count: 1,
                    blocks: &b,
                },
            ];
            let mut batch = cache.prepare_capacity(&decode, 140).await?;
            step(&mut cache, &batch, &[(0, 129, 1), (1, 3, 1)], dim, device, dtype).await?;
            batch
                .update(&[
                    KvSequence {
                        position: 130,
                        count: 1,
                        blocks: &a,
                    },
                    KvSequence {
                        position: 4,
                        count: 1,
                        blocks: &b,
                    },
                ])
                .await?;
            step(&mut cache, &batch, &[(0, 130, 1), (1, 4, 1)], dim, device, dtype).await?;
            assert!(storage.shares_storage(&cache.storage()));
            let stored = storage.to_device(&Device::Cpu).await?;
            let stored = stored.as_slice::<BF16>()?;
            let region = 64 * 7 * 2 * dim;
            assert!(stored[..2 * region].iter().all(|x| x.to_bits() == 0));
            for (sequence, blocks, len) in [(0, &a, 131), (1, &b, 5)] {
                for position in 0..len {
                    for head in 0..2 {
                        for d in 0..dim {
                            let slot = blocks[position / 7] as usize * 7 + position % 7;
                            let index = (slot * 2 + head) * dim + d;
                            assert_eq!(
                                stored[2 * region + index].to_f32(),
                                if d == (position + head * 5) % dim { 1.0 } else { -1.0 }
                            );
                            assert_eq!(stored[3 * region + index].to_f32(), value(sequence, position, head, d));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn dense_and_read_only_paged_windows_share_attention() -> Result<()> {
    let device = Device::from_env()?;
    let dense_heads = match &device {
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => device.gpu().compute_unit_count as usize,
        #[cfg(feature = "hip")]
        Device::Hip(device) => device.gpu().compute_unit_count as usize,
        _ => 2,
    }
    .max(2);
    for dim in [64, 128, 512] {
        // D64 supplies enough head work to select M128 on native devices and
        // crosses its second fragment and a later tile's tail. Paged metadata
        // retains M64, so both traversal geometries share the window oracle.
        let length = if dim == 64 { 147 } else { 49 };
        let blocks = if dim == 64 {
            (0..21).map(|i| (i * 8 + 6) % 21).collect::<Vec<u32>>()
        } else {
            vec![6, 2, 4, 0, 5, 1, 3]
        };
        let key = projection(vec![0.; length * dim], [length, 1, dim], &device, true, DType::BF16).await?;
        let values = (0..dim)
            .flat_map(|d| (0..length).map(move |p| BF16::from_f32((p % 13 + d % 3) as f32)))
            .collect::<Vec<_>>();
        let value = Tensor::from_slice_on(&values, &[dim, length, 1], &device)
            .await?
            .permute(&[1, 2, 0])?;
        let mut cache = Bf16PagedKv::new(1, blocks.len() as u32, 7, 1, dim, &device).await?;
        let all = cache
            .prepare(&[KvSequence {
                position: 0,
                count: length,
                blocks: &blocks,
            }])
            .await?;
        cache.append_kv(0, &all, &key, &value).await?;
        // Earlier positions need not retain valid data for a windowed consumer.
        let poison = Tensor::from_slice_on(&vec![BF16::from_f32(f32::NAN); 2 * dim], &[2, 1, dim], &device).await?;
        cache.write_history(0, &blocks, 0, [&poison, &poison]).await?;
        let cases = if dim == 64 {
            [(137, dense_heads, 8), (1, 70, 144)]
        } else {
            [(37, 2, 8), (1, 70, 44)]
        };
        for (count, heads, position) in cases {
            let query = projection(
                vec![0.; count * heads * dim],
                [count, heads, dim],
                &device,
                true,
                DType::BF16,
            )
            .await?;
            let batch = cache
                .prepare_capacity(
                    &[KvSequence {
                        position,
                        count,
                        blocks: &blocks,
                    }],
                    length as u32,
                )
                .await?;
            let dense = sdpa(&query, &key, &value, position, 0.5, Some(7)).await?;
            let paged = cache.attention(0, &batch, &query, 0.5, Some(7)).await?;
            for (name, output) in [("dense", dense), ("paged", paged)] {
                let output = output.to_device(&Device::Cpu).await?;
                for (index, actual) in output.as_slice::<BF16>()?.iter().enumerate() {
                    let q = position as usize + index / (heads * dim);
                    let d = index % dim;
                    let expected =
                        BF16::from_f32((q - 6..=q).map(|p| (p % 13 + d % 3) as f32).sum::<f32>() / 7.).to_f32();
                    assert!(
                        (actual.to_f32() - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
                        "{name} D={dim} index={index}: {actual:?} != {expected}"
                    );
                }
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn attention_shares_query_tiles_across_head_widths() -> Result<()> {
    let device = Device::from_env()?;
    let blocks = [0u32, 1];
    // Rows 32..40 must also be written by the wide-head worker.
    let narrow = Bf16PagedKv::new(1, 2, 32, 1, 128, &device).await?;
    let mut wide = Bf16PagedKv::new(1, 2, 32, 1, 512, &device).await?;
    let foreign = narrow
        .prepare(&[KvSequence {
            position: 0,
            count: 40,
            blocks: &blocks,
        }])
        .await?;
    let query = projection(vec![0.; 40 * 512], [40, 1, 512], &device, true, DType::BF16).await?;
    let values = projection(vec![1.; 40 * 512], [40, 1, 512], &device, false, DType::BF16).await?;
    wide.append_kv(0, &foreign, &query, &values).await?;
    let result = wide.attention(0, &foreign, &query, 0.5, None).await?;
    assert_eq!(
        result.to_device(&Device::Cpu).await?.as_slice::<BF16>()?,
        vec![BF16::from_f32(1.); 40 * 512].as_slice()
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn history_storage_roundtrip_is_independent_of_attention_width() -> Result<()> {
    let device = Device::from_env()?;
    let mut cache = Bf16PagedKv::new(2, 3, 3, 2, 512, &device).await?;
    let storage = cache.storage();
    let values = (0..4 * 2 * 512)
        .map(|i| BF16::from_f32((i % 63) as f32 / 8.))
        .collect::<Vec<_>>();
    let key = Tensor::from_slice_on(&values, &[4, 2, 512], &device).await?;
    let value = key.neg().await?;
    cache.write_history(1, &[2, 0], 1, [&key, &value]).await?;
    let [actual_key, actual_value] = cache.read_history(1, &[2, 0], 1, 4).await?;
    for (actual, expected) in [(&actual_key, &key), (&actual_value, &value)] {
        let actual = actual.to_device(&Device::Cpu).await?;
        let expected = expected.to_device(&Device::Cpu).await?;
        assert_eq!(
            actual
                .as_slice::<BF16>()?
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            expected
                .as_slice::<BF16>()?
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
    }
    assert!(cache.storage().shares_storage(&storage));
    let [untouched, _] = cache.read_history(0, &[2, 0], 1, 4).await?;
    assert!(
        untouched
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<BF16>()?
            .iter()
            .all(|x| x.to_bits() == 0)
    );
    assert!(
        cache
            .write_history(1, &[2, 0], 0, [&key.reshape(&[key.numel()])?, &value])
            .await
            .is_err()
    );
    assert!(cache.read_history(1, &[3], 0, 1).await.is_err());
    let batch = cache
        .prepare(&[KvSequence {
            position: 0,
            count: 1,
            blocks: &[1],
        }])
        .await?;
    let q = key.narrow(0, 0, 1)?;
    let v = value.narrow(0, 0, 1)?;
    let attended = cache
        .append_attention(1, &batch, &q, &q, &v, 1.)
        .await?
        .to_device(&Device::Cpu)
        .await?;
    let expected = v.to_device(&Device::Cpu).await?;
    assert_eq!(attended.as_slice::<BF16>()?, expected.as_slice::<BF16>()?);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_bf16_paged_fa2() -> Result<()> {
    paged(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA images"]
async fn cuda_bf16_paged_fa2() -> Result<()> {
    let device = if let Ok(directory) = std::env::var("CLUMSY_TEST_KERNEL_IMAGES") {
        Device::cuda_with_images(
            0,
            clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))?,
        )?
    } else {
        Device::cuda(0)?
    };
    paged(&device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_bf16_paged_fa2() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    paged(&Device::hip_with_images(0, images)?).await
}

/// Every element is finite and within the native gradient tolerance of `expected`.
async fn close(tensor: &Tensor, expected: &[f32], name: &str) -> Result<()> {
    let actual = tensor.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    assert_eq!(actual.numel(), expected.len(), "{name}");
    for (i, (&actual, &expected)) in actual.as_slice::<f32>()?.iter().zip(expected).enumerate() {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
            "{name}[{i}]: {actual} != {expected}"
        );
    }
    Ok(())
}

/// `fp8` adds the FP8 empty row, which a CUDA image below sm_89 does not export.
async fn paged_gradients(device: &Device, fp8: bool) -> Result<()> {
    let reference: serde_json::Value = serde_json::from_str(include_str!("fixtures/paged_backward.json"))?;
    let values = |source: &serde_json::Value, name: &str| {
        source[name]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect::<Vec<_>>()
    };
    for mode in 0..3 {
        let chunked = mode == 1;
        let q = projection(values(&reference, "q"), [3, 4, 4], device, !chunked, DType::BF16)
            .await?
            .with_grad_dtype(DType::BF16)?;
        let k = projection(values(&reference, "k"), [3, 2, 4], device, !chunked, DType::BF16)
            .await?
            .with_grad_dtype(DType::BF16)?;
        let v = projection(values(&reference, "v"), [3, 2, 4], device, false, DType::BF16)
            .await?
            .with_grad_dtype(DType::BF16)?;
        let seed = projection(values(&reference, "seed"), [3, 4, 4], device, false, DType::BF16).await?;
        let mut cache = Bf16PagedKv::new(1, 3, 2, 2, 4, device).await?;
        let blocks = [2, 0];
        let count = if chunked { 2 } else { 3 };
        let mut batch = cache
            .prepare(&[KvSequence {
                position: 0,
                count,
                blocks: &blocks,
            }])
            .await?;
        let first = if mode == 2 {
            sdpa(&q, &k, &v, 0, 0.5, None).await?
        } else {
            cache
                .append_kv(0, &batch, &k.narrow(0, 0, count)?, &v.narrow(0, 0, count)?)
                .await?;
            cache.attention(0, &batch, &q.narrow(0, 0, count)?, 0.5, None).await?
        };
        let output = if chunked {
            let batch = cache
                .prepare(&[KvSequence {
                    position: 2,
                    count: 1,
                    blocks: &blocks,
                }])
                .await?;
            let last = cache
                .append_attention(
                    0,
                    &batch,
                    &q.narrow(0, 2, 1)?,
                    &k.narrow(0, 2, 1)?,
                    &v.narrow(0, 2, 1)?,
                    0.5,
                )
                .await?;
            shape::cat(&[&first, &last], 0).await?
        } else {
            first
        };
        // Reusing both physical pages and mutable metadata must not change the
        // retained graph. Dropping the cache must not detach the cached prefix.
        batch
            .update(&[KvSequence {
                position: 0,
                count,
                blocks: &[0, 2],
            }])
            .await?;
        let mut reuse = cache
            .prepare_capacity(
                &[KvSequence {
                    position: 0,
                    count: 3,
                    blocks: &blocks,
                }],
                3,
            )
            .await?;
        let zero = Tensor::from_slice_on(&[BF16::from_f32(0.); 24], &[3, 2, 4], device).await?;
        let newer = cache.append_attention(0, &reuse, &q, &zero, &zero, 0.5).await?;
        reuse
            .update(&[KvSequence {
                position: 0,
                count: 3,
                blocks: &[0, 2],
            }])
            .await?;
        clumsy_tensor::no_grad(cache.append_attention(0, &reuse, &q, &zero, &zero, 0.5)).await?;
        drop((newer, cache, reuse, batch));
        let expected = if chunked { &reference["chunked"] } else { &reference };
        close(&output, &values(expected, "output"), "output").await?;
        let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
        for (name, input) in [("dq", &q), ("dk", &k), ("dv", &v)] {
            let gradient = gradients.get(input)?.unwrap();
            assert_eq!(gradient.dtype(), DType::BF16);
            close(gradient, &values(expected, name), name).await?;
        }
        assert!(backward(&output, Some(&seed), BackwardMode::Recorded).await.is_err());
    }
    // ATen CUDA FlashAttention (the fixture's revision): equal large scores
    // expose reassociation of the separate score/LSE log-base conversions.
    let mut q_values = vec![0f32; 8];
    q_values[0] = 1024.;
    let mut k_values = vec![0f32; 16];
    k_values[0] = 1024.;
    k_values[8] = 1024.;
    let mut v_values = vec![0f32; 16];
    v_values[0] = -1.;
    v_values[8] = 1.;
    let mut seed_values = vec![0f32; 8];
    seed_values[0] = 1.;
    let q = projection(q_values, [1, 1, 8], device, false, DType::BF16)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let k = projection(k_values, [2, 1, 8], device, false, DType::BF16)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let v = projection(v_values, [2, 1, 8], device, false, DType::BF16)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let seed = projection(seed_values, [1, 1, 8], device, false, DType::BF16).await?;
    let output = sdpa(&q, &k, &v, 1, 1. / 128f32.sqrt(), None).await?;
    let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
    let mut dk = vec![0f32; 16];
    dk[0] = -45.25;
    dk[8] = 45.25;
    let mut dv = vec![0f32; 16];
    dv[0] = 0.5;
    dv[8] = 0.5;
    close(&output, &[0f32; 8], "large-score output").await?;
    for (name, input, expected) in [
        ("large-score dq", &q, vec![0f32; 8]),
        ("large-score dk", &k, dk),
        ("large-score dv", &v, dv),
    ] {
        close(gradients.get(input)?.unwrap(), &expected, name).await?;
    }
    // D128 Fast backward exceeds CUDA's default shared-memory limit. Exercise
    // both selected entries through the actual caller and its GQA epilogue.
    let q = projection(vec![0f32; 3 * 2 * 128], [3, 2, 128], device, false, DType::BF16)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let k = projection(
        (0..2 * 128)
            .map(|i| if (i / 128 + i % 128) % 2 == 0 { 0.125 } else { -0.125 })
            .collect(),
        [2, 1, 128],
        device,
        false,
        DType::BF16,
    )
    .await?
    .with_grad_dtype(DType::BF16)?;
    let v = projection(
        [vec![0.5f32; 128], vec![-0.5f32; 128]].concat(),
        [2, 1, 128],
        device,
        false,
        DType::BF16,
    )
    .await?
    .with_grad_dtype(DType::BF16)?;
    let seed = projection(vec![1f32; 3 * 2 * 128], [3, 2, 128], device, false, DType::BF16).await?;
    for masked in [false, true] {
        let output = if masked {
            sdpa_masked_noncausal(&q, &k, &v, 0.125).await?
        } else {
            sdpa_noncausal(&q, &k, &v, 0.125).await?
        };
        close(&output, &[0f32; 3 * 2 * 128], "D128 output").await?;
        let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
        let dq = (0..3 * 2 * 128)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect::<Vec<_>>();
        for (name, input, expected) in [
            ("D128 dq", &q, dq),
            ("D128 dk", &k, vec![0f32; 2 * 128]),
            ("D128 dv", &v, vec![3f32; 2 * 128]),
        ] {
            close(gradients.get(input)?.unwrap(), &expected, name).await?;
        }
    }
    empty_rows(device, &["empty row", "masked empty row", "masked noncausal empty row"]).await?;
    if fp8 {
        empty_rows(device, &["FP8 empty row"]).await?;
    }
    Ok(())
}

/// The only score overflows to negative infinity, so the row has no
/// probability mass. Its saved LSE must rebuild a zero probability: every
/// gradient is zero, not NaN.
async fn empty_rows(device: &Device, names: &[&str]) -> Result<()> {
    let mut q_values = vec![0f32; 8];
    q_values[0] = 1e20;
    let mut k_values = vec![0f32; 8];
    k_values[0] = -1e20;
    let q = projection(q_values, [1, 1, 8], device, false, DType::BF16)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let k = projection(k_values, [1, 1, 8], device, false, DType::BF16)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let v = projection(vec![1f32; 8], [1, 1, 8], device, false, DType::BF16)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let seed = projection(vec![1f32; 8], [1, 1, 8], device, false, DType::BF16).await?;
    for &name in names {
        let output = match name {
            "empty row" => sdpa(&q, &k, &v, 0, 0.5, None).await?,
            "masked empty row" => sdpa_masked_window(&q, &k, &v, 0.5, 1).await?,
            "masked noncausal empty row" => sdpa_masked_noncausal(&q, &k, &v, 0.5).await?,
            "FP8 empty row" => sdpa_fp8(&q, &k, &v, 0, 0.5, None).await?,
            name => unreachable!("{name}"),
        };
        close(&output, &[0f32; 8], &format!("{name} output")).await?;
        // The output names its cotangent dtype: FP8 attention fixes it at F32
        // whatever dtype the output has.
        let spec = output.gradient_spec().expect("a tracked attention output");
        let seed = seed.to_dtype(spec.dtype()).await?;
        let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
        for (gradient, input) in [("dq", &q), ("dk", &k), ("dv", &v)] {
            close(
                gradients.get(input)?.unwrap(),
                &[0f32; 8],
                &format!("{name} {gradient}"),
            )
            .await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn padded_prefix_tracks_each_attention_input() -> Result<()> {
    let sample = |offset| {
        let data = (0..96).map(|i| value(offset, i / 32, 0, i % 32)).collect();
        projection(data, [3, 1, 32], &Device::Cpu, false, DType::BF16)
    };
    let inputs = [sample(0).await?, sample(1).await?, sample(2).await?];
    let [q, k, v] = &inputs;
    let inference = sdpa_padded_prefix(q, k, v, 0.125).await?;
    assert_eq!(
        inference.as_slice::<BF16>()?,
        sdpa_noncausal(q, k, v, 0.125).await?.as_slice::<BF16>()?
    );
    let seed = sample(3).await?;
    for index in 0..3 {
        let mut tracked = inputs.clone();
        tracked[index] = tracked[index].with_grad_dtype(DType::BF16)?;
        let [q, k, v] = &tracked;
        let actual = sdpa_padded_prefix(q, k, v, 0.125).await?;
        let expected = sdpa_masked_noncausal(q, k, v, 0.125).await?;
        assert_eq!(actual.as_slice::<BF16>()?, expected.as_slice::<BF16>()?);
        let a = backward(&actual, Some(&seed), BackwardMode::Detached).await?;
        let b = backward(&expected, Some(&seed), BackwardMode::Detached).await?;
        assert_eq!(
            a.get(&tracked[index])?.unwrap().as_slice::<BF16>()?,
            b.get(&tracked[index])?.unwrap().as_slice::<BF16>()?
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_bf16_paged_gradients() -> Result<()> {
    paged_gradients(&Device::Cpu, true).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA images"]
async fn cuda_bf16_paged_gradients() -> Result<()> {
    let device = if let Ok(directory) = std::env::var("CLUMSY_TEST_KERNEL_IMAGES") {
        Device::cuda_with_images(
            0,
            clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))?,
        )?
    } else {
        Device::cuda(0)?
    };
    paged_gradients(&device, false).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires SM89+ and current CUDA images built with PTX 8.4+"]
async fn cuda_sm89_fp8_empty_row_has_zero_gradients() -> Result<()> {
    let device = if let Ok(directory) = std::env::var("CLUMSY_TEST_KERNEL_IMAGES") {
        Device::cuda_with_images(
            0,
            clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))?,
        )?
    } else {
        Device::cuda(0)?
    };
    empty_rows(&device, &["FP8 empty row"]).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP images"]
async fn hip_bf16_paged_gradients() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    paged_gradients(&Device::hip_with_images(0, images)?, true).await
}
