use clumsy_compute::encoding::ScaledF8E4M3FN;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    DType,
    Device,
    Fp8Scale,
    Result,
    Tensor,
    paged::sdpa,
};

async fn host(value: &Tensor) -> Result<Vec<f32>> {
    Ok(value
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<f32>()?
        .to_vec())
}
async fn run(device: &Device) -> Result<()> {
    let (tokens, length, heads, dim) = (3usize, 137usize, 2usize, 33usize);
    let q = (0..4 * dim * heads)
        .map(|i| ((i * 7 % 17) as f32 - 8.) / 8.)
        .collect::<Vec<_>>();
    let k = (0..length * dim)
        .map(|i| ((i * 11 % 19) as f32 - 9.) / 8.)
        .collect::<Vec<_>>();
    let v = (0..length * dim)
        .map(|i| 0.5 + (i * 13 % 7) as f32 / 8.)
        .collect::<Vec<_>>();
    let q = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
        &Tensor::from_slice_on(&q, &[4, dim, heads], device).await?,
        Fp8Scale::Value(0.25),
    )
    .await?
    .permute(&[0, 2, 1])?
    .narrow(0, 1, tokens)?;
    let k = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
        &Tensor::from_slice_on(&k, &[dim, length, 1], device).await?,
        Fp8Scale::Value(0.5),
    )
    .await?
    .permute(&[1, 2, 0])?;
    let v = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
        &Tensor::from_slice_on(&v, &[length, 1, dim], device).await?,
        Fp8Scale::Value(2.),
    )
    .await?;
    let q_values = host(&clumsy_tensor::quantized::dequantize::<f32>(&q).await?).await?;
    let k_values = host(&clumsy_tensor::quantized::dequantize::<f32>(&k).await?).await?;
    let v_values = host(&clumsy_tensor::quantized::dequantize::<f32>(&v).await?).await?;
    let scale = 1. / (dim as f32).sqrt();
    let position = length - tokens;
    for window in [None, Some(11)] {
        let output = sdpa(&q, &k, &v, position as u32, scale, window).await?;
        assert_eq!(output.dtype(), DType::F32);
        let actual = host(&output).await?;
        for token in 0..tokens {
            for head in 0..heads {
                let end = position + token + 1;
                let start = window.map_or(0, |w| end.saturating_sub(w as usize));
                let logits = (start..end)
                    .map(|key| {
                        (0..dim)
                            .map(|d| {
                                f64::from(q_values[(token * heads + head) * dim + d])
                                    * f64::from(k_values[key * dim + d])
                            })
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect::<Vec<_>>();
                let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights = logits.iter().map(|v| (v - max).exp()).collect::<Vec<_>>();
                let sum = weights.iter().sum::<f64>();
                for d in 0..dim {
                    let expected = weights
                        .iter()
                        .zip(start..end)
                        .map(|(w, p)| w * f64::from(v_values[p * dim + d]))
                        .sum::<f64>()
                        / sum;
                    let got = f64::from(actual[(token * heads + head) * dim + d]);
                    assert!(
                        (got - expected).abs() <= 0.06 * expected.abs(),
                        "{device:?} window={window:?} token={token} head={head} d={d}: {got} != {expected}"
                    );
                }
            }
        }
    }
    println!(
        "FP8_ATTENTION_PASS {device:?}: tensor headers, strided Q/K, nonzero Q origin, tile crossing, causal/window, GQA"
    );
    Ok(())
}
async fn raw(value: &Tensor) -> Result<Vec<u8>> {
    Ok(value
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<u8>()?
        .to_vec())
}
fn page_scale(bytes: &[u8], page: usize) -> f32 {
    f32::from_le_bytes(bytes[page..page + 4].try_into().unwrap())
}
async fn pages(device: &Device) -> Result<()> {
    use clumsy_compute::{
        F8E4M3FN,
        encoding::ScaledF8E5M2,
    };
    use clumsy_tensor::paged::{
        Fp8PagedKv,
        KvSequence,
    };
    let (size, dim, capacity) = (4u32, 33usize, 5u32);
    let bytes = Fp8PagedKv::page_bytes(size, 1, dim)?;
    let region = capacity as usize * bytes;
    let mut cache = Fp8PagedKv::new(1, capacity, size, 1, dim, device).await?;
    let batch = cache
        .prepare(&[
            KvSequence {
                position: 0,
                count: 3,
                blocks: &[0],
            },
            KvSequence {
                position: 0,
                count: 4,
                blocks: &[1],
            },
        ])
        .await?;
    let k = (0..7 * dim)
        .map(|i| {
            if i < 3 * dim {
                ((i % 9) as f32 - 4.) * 0.25
            } else {
                ((i % 11) as f32 - 5.) * 8.
            }
        })
        .collect::<Vec<_>>();
    let v = (0..7 * dim)
        .map(|i| if i < 3 * dim { 1. + (i % 8) as f32 * 0.5 } else { 0.25 })
        .collect::<Vec<_>>();
    cache
        .append_kv(
            0,
            &batch,
            &Tensor::from_slice_on(&k, &[7, 1, dim], device).await?,
            &Tensor::from_slice_on(&v, &[7, 1, dim], device).await?,
        )
        .await?;
    let before = raw(&cache.storage()).await?;
    assert_eq!(
        page_scale(&before, 0),
        1. / 448.,
        "multi-row prefill stays tightly fitted"
    );
    assert_eq!(
        page_scale(&before, bytes),
        40. / 448.,
        "full-page initialization stays tightly fitted"
    );
    assert!(page_scale(&before, bytes) > page_scale(&before, 0));
    assert!(page_scale(&before, region + bytes) < page_scale(&before, region));
    cache.copy_page(0, 2).await?;
    let copied = raw(&cache.storage()).await?;
    assert_eq!(&copied[2 * bytes..3 * bytes], &before[..bytes], "K page copy");
    assert_eq!(
        &copied[region + 2 * bytes..region + 3 * bytes],
        &before[region..region + bytes],
        "V page copy"
    );
    let batch = cache
        .prepare(&[KvSequence {
            position: 3,
            count: 3,
            blocks: &[2, 3],
        }])
        .await?;
    let k = (0..3 * dim)
        .map(|i| if i < dim { 64f32 } else { 0.125 })
        .collect::<Vec<_>>();
    let v = vec![0.25f32; 3 * dim];
    let k = clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(
        &Tensor::from_slice_on(&k, &[3, 1, dim], device).await?,
        Fp8Scale::Value(0.125),
    )
    .await?;
    let v = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
        &Tensor::from_slice_on(&v, &[3, 1, dim], device).await?,
        Fp8Scale::Value(page_scale(&before, region)),
    )
    .await?;
    cache.append_kv(0, &batch, &k, &v).await?;
    let after = raw(&cache.storage()).await?;
    assert_eq!(
        &before[..2 * bytes],
        &after[..2 * bytes],
        "old/shared K page version changed"
    );
    assert_eq!(
        &before[region..region + 2 * bytes],
        &after[region..region + 2 * bytes],
        "old/shared V page version changed"
    );
    let new_scale = page_scale(&after, 2 * bytes);
    assert!(new_scale > page_scale(&before, 0));
    assert_eq!(page_scale(&after, region + 2 * bytes), page_scale(&before, region));
    assert_eq!(
        &after[region + 2 * bytes + 16..region + 2 * bytes + 16 + 3 * dim],
        &before[region + 16..region + 16 + 3 * dim],
        "no-growth prefix must preserve bits"
    );
    for i in 0..3 * dim {
        let expected =
            F8E4M3FN::from_f32(F8E4M3FN::from_bits(before[16 + i]).to_f32() * (page_scale(&before, 0) / new_scale))
                .to_bits();
        assert_eq!(after[2 * bytes + 16 + i], expected, "prefix rescale {i}");
    }
    assert_eq!(
        page_scale(&after, 3 * bytes),
        0.125 / 448.,
        "measure destination page values, not the source tensor scale"
    );
    for i in 0..dim {
        assert_eq!(
            after[region + 2 * bytes + 16 + 3 * dim + i],
            F8E4M3FN::from_f32(0.25 / page_scale(&before, region)).to_bits()
        );
    }
    let q = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
        &Tensor::from_slice_on(&vec![0.125f32; 3 * 2 * dim], &[3, 2, dim], device).await?,
        Fp8Scale::Value(0.25),
    )
    .await?;
    let output = host(&cache.attention(0, &batch, &q, 0.1, None).await?).await?;
    for token in 0..3 {
        for head in 0..2 {
            let logits = (0..4 + token)
                .map(|p| {
                    let page = if p < 4 { 2 } else { 3 };
                    let base = page * bytes;
                    let s = page_scale(&after, base);
                    (0..dim)
                        .map(|d| {
                            0.125 * f64::from(F8E4M3FN::from_bits(after[base + 16 + (p % 4) * dim + d]).to_f32() * s)
                        })
                        .sum::<f64>()
                        * f64::from(0.1f32)
                })
                .collect::<Vec<_>>();
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights = logits.iter().map(|v| (v - max).exp()).collect::<Vec<_>>();
            let sum = weights.iter().sum::<f64>();
            for d in 0..dim {
                let expected = weights
                    .iter()
                    .enumerate()
                    .map(|(p, w)| {
                        let page = if p < 4 { 2 } else { 3 };
                        let base = region + page * bytes;
                        w * f64::from(
                            F8E4M3FN::from_bits(after[base + 16 + (p % 4) * dim + d]).to_f32()
                                * page_scale(&after, base),
                        )
                    })
                    .sum::<f64>()
                    / sum;
                assert!(
                    (f64::from(output[(token * 2 + head) * dim + d]) - expected).abs() < 0.06 * expected.abs(),
                    "paged FP8 attention {token}/{head}/{d}"
                );
            }
        }
    }
    let batch = cache
        .prepare(&[KvSequence {
            position: 0,
            count: 1,
            blocks: &[4],
        }])
        .await?;
    let initial = Tensor::from_slice_on(&vec![1f32; dim], &[1, 1, dim], device).await?;
    cache.append_kv(0, &batch, &initial, &initial).await?;
    let reserved = raw(&cache.storage()).await?;
    let batch = cache
        .prepare(&[KvSequence {
            position: 1,
            count: 1,
            blocks: &[4],
        }])
        .await?;
    let larger = Tensor::from_slice_on(&vec![1.5f32; dim], &[1, 1, dim], device).await?;
    cache.append_kv(0, &batch, &larger, &larger).await?;
    let fitted = raw(&cache.storage()).await?;
    for base in [4 * bytes, region + 4 * bytes] {
        assert_eq!(
            page_scale(&fitted, base),
            (1. / 448.) * 3.,
            "incoming range fits initial headroom"
        );
        assert_eq!(
            &fitted[base..base + 16 + dim],
            &reserved[base..base + 16 + dim],
            "headroom avoids prefix requantization"
        );
    }
    let batch = cache
        .prepare(&[KvSequence {
            position: 0,
            count: 2,
            blocks: &[4],
        }])
        .await?;
    let zeros = Tensor::from_slice_on(&vec![0f32; 2 * dim], &[2, 1, dim], device).await?;
    cache.append_kv(0, &batch, &zeros, &zeros).await?;
    let zero = raw(&cache.storage()).await?;
    assert_eq!(page_scale(&zero, 4 * bytes), 1.);
    assert_eq!(page_scale(&zero, region + 4 * bytes), 1.);
    let batch = cache
        .prepare(&[KvSequence {
            position: 2,
            count: 1,
            blocks: &[4],
        }])
        .await?;
    let small = Tensor::from_slice_on(&vec![0.0625f32; dim], &[1, 1, dim], device).await?;
    cache.append_kv(0, &batch, &small, &small).await?;
    assert_eq!(
        page_scale(&raw(&cache.storage()).await?, 4 * bytes),
        (0.0625 / 448.) * 3.
    );
    let batch = cache
        .prepare(&[KvSequence {
            position: 0,
            count: 2,
            blocks: &[4],
        }])
        .await?;
    cache.append_kv(0, &batch, &zeros, &zeros).await?;
    let batch = cache
        .prepare(&[KvSequence {
            position: 2,
            count: 1,
            blocks: &[4],
        }])
        .await?;
    let tiny = f32::MIN_POSITIVE / 16.;
    let values = Tensor::from_slice_on(&vec![tiny; dim], &[1, 1, dim], device).await?;
    cache.append_kv(0, &batch, &values, &values).await?;
    let encoded = raw(&cache.storage()).await?;
    for base in [4 * bytes, region + 4 * bytes] {
        let scale = page_scale(&encoded, base);
        assert_eq!(scale, (tiny / 448.) * 3.);
        assert!(scale > 0.);
        assert!(
            encoded[base + 16..base + 16 + 2 * dim].iter().all(|v| *v == 0),
            "zero prefix under tiny scale"
        );
        let expected = F8E4M3FN::from_f32(tiny / scale).to_bits();
        assert_ne!(expected, 0);
        assert!(
            encoded[base + 16 + 2 * dim..base + 16 + 3 * dim]
                .iter()
                .all(|v| *v == expected),
            "tiny incoming value"
        );
    }
    assert!(
        cache
            .prepare(&[
                KvSequence {
                    position: 0,
                    count: 1,
                    blocks: &[0]
                },
                KvSequence {
                    position: 1,
                    count: 1,
                    blocks: &[0]
                }
            ])
            .await
            .is_err()
    );
    println!(
        "FP8_PAGES_PASS {device:?}: independent scales, range growth, preserved prefixes, E4/E5 direct conversion, zero initialization, mixed-page attention"
    );
    Ok(())
}
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn replay_pages(device: &Device) -> Result<()> {
    use clumsy_tensor::{
        NativeGraphCapture,
        TensorMut,
        paged::{
            Fp8PagedKv,
            KvSequence,
        },
    };
    let (size, dim, capacity) = (4u32, 33usize, 4u32);
    let bytes = Fp8PagedKv::page_bytes(size, 1, dim)?;
    let region = capacity as usize * bytes;
    let mut cache = Fp8PagedKv::new(1, capacity, size, 1, dim, device).await?;
    let mut eager = Fp8PagedKv::new(1, capacity, size, 1, dim, device).await?;
    let mut q = TensorMut::full(0.25f32, &[1, 2, dim], device).await?;
    let mut k = TensorMut::full(0.5f32, &[1, 1, dim], device).await?;
    let mut v = TensorMut::full(2f32, &[1, 1, dim], device).await?;
    for pool in [&mut cache, &mut eager] {
        let batch = pool
            .prepare(&[KvSequence {
                position: 0,
                count: 1,
                blocks: &[0],
            }])
            .await?;
        pool.append_kv(0, &batch, &k, &v).await?;
        pool.copy_page(0, 1).await?;
    }
    let mut batch = cache
        .prepare_capacity(
            &[KvSequence {
                position: 1,
                count: 1,
                blocks: &[1],
            }],
            size,
        )
        .await?;
    drop(cache.append_attention(0, &batch, &q, &k, &v, 0.1).await?);
    let mut frame = NativeGraphCapture::record(device)?;
    drop(cache.append_attention(0, &batch, &q, &k, &v, 0.1).await?);
    unsafe {
        frame.begin_capture()?;
    }
    let output = cache.append_attention(0, &batch, &q, &k, &v, 0.1).await;
    let graph = frame.finish();
    let output = output?;
    let mut graph = graph?;
    for (page, key, value, query) in [
        (1u32, 64f32, 0.25f32, 0.5f32),
        (2, 0.125, 128., 2.),
        (3, 256., 0.25, 0.125),
    ] {
        for pool in [&mut cache, &mut eager] {
            pool.copy_page(page - 1, page).await?;
        }
        let before = raw(&cache.storage()).await?;
        let physical = [page];
        let sequence = [KvSequence {
            position: page,
            count: 1,
            blocks: &physical,
        }];
        batch.update(&sequence).await?;
        q.set_slice(&vec![query; 2 * dim]).await?;
        k.set_slice(&vec![key; dim]).await?;
        v.set_slice(&vec![value; dim]).await?;
        if page == 2 {
            q.set_slice(&vec![f32::NAN; 2 * dim]).await?;
            assert!(
                unsafe { graph.launch() }.is_err(),
                "invalid query must fail after provisional writes"
            );
            let failed = raw(&cache.storage()).await?;
            let prefix = page as usize * bytes;
            assert_eq!(&before[..prefix], &failed[..prefix]);
            assert_eq!(&before[region..region + prefix], &failed[region..region + prefix]);
            cache.copy_page(page - 1, page).await?;
            q.set_slice(&vec![query; 2 * dim]).await?;
        }
        unsafe {
            graph.launch()?;
        }
        let expected_batch = eager.prepare_capacity(&sequence, size).await?;
        let expected = eager.append_attention(0, &expected_batch, &q, &k, &v, 0.1).await?;
        assert_eq!(
            host(&output).await?,
            host(&expected).await?,
            "attention must use current page IDs and scales"
        );
        let after = raw(&cache.storage()).await?;
        assert_eq!(
            after,
            raw(&eager.storage()).await?,
            "captured append differs from eager append"
        );
        let prefix = page as usize * bytes;
        assert_eq!(&before[..prefix], &after[..prefix], "committed K pages changed");
        assert_eq!(
            &before[region..region + prefix],
            &after[region..region + prefix],
            "committed V pages changed"
        );
        for (part, grows) in [(0, page != 2), (region, page == 2)] {
            let old = page_scale(&before, part + (page as usize - 1) * bytes);
            let new = page_scale(&after, part + prefix);
            if grows {
                assert!(new > old, "expected page scale growth");
            } else {
                assert_eq!(new, old, "unexpected scale change");
            }
        }
    }
    println!(
        "FP8_PAGES_REPLAY_PASS {device:?}: changing physical IDs, independent scale growth/no-growth, immutable prefixes, eager parity"
    );
    Ok(())
}
async fn training(device: &Device) -> Result<()> {
    for dim in [17usize, 63, 127, 255, 511] {
        training_dim(device, dim).await?;
    }
    println!(
        "FP8_BACKWARD_PASS {device:?}: all tile widths, staged key traversal, direct/paged QKV STE, BF16/F32 producers, scale growth, page-copy edges, immutable payloads/maps"
    );
    Ok(())
}
async fn training_dim(device: &Device, dim: usize) -> Result<()> {
    use clumsy_tensor::paged::{
        Fp8PagedKv,
        KvSequence,
    };
    let length = 73usize;
    let mut cache = Fp8PagedKv::new(1, 2, 128, 1, dim, device).await?;
    let q = (0..3 * 2 * dim)
        .map(|i| ((i % 7) as f32 - 3.) / 16.)
        .collect::<Vec<_>>();
    let k = (0..length * dim)
        .map(|i| if i % 3 == 0 { 0.4375f32 } else { 0.125 })
        .collect::<Vec<_>>();
    let v = (0..length * dim)
        .map(|i| if i % 5 == 0 { 0.875f32 } else { 0.25 })
        .collect::<Vec<_>>();
    let query = Tensor::from_slice_on(&q, &[3, 2, dim], device)
        .await?
        .with_grad_dtype(DType::F32)?;
    let key = Tensor::from_slice_on(&k, &[length, 1, dim], device)
        .await?
        .to_dtype(DType::BF16)
        .await?
        .with_grad_dtype(DType::F32)?;
    let value = Tensor::from_slice_on(&v, &[length, 1, dim], device)
        .await?
        .with_grad_dtype(DType::F32)?;
    let qe = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&query, Fp8Scale::Value(1. / 1024.)).await?;
    let ke = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&key, Fp8Scale::Value(1. / 1024.)).await?;
    let ve = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&value, Fp8Scale::Value(1. / 512.)).await?;
    let position = (length - 3) as u32;
    let window = Some(67);
    let direct = sdpa(&qe, &ke, &ve, position, 0.25, window).await?;
    let initial = cache
        .prepare(&[KvSequence {
            position: 0,
            count: length,
            blocks: &[0],
        }])
        .await?;
    cache.append_kv(0, &initial, &key, &value).await?;
    let mut batch = cache
        .prepare(&[KvSequence {
            position,
            count: 3,
            blocks: &[0],
        }])
        .await?;
    let saved = cache.attention(0, &batch, &qe, 0.25, window).await?;
    assert_eq!(host(&direct).await?, host(&saved).await?);
    let seed = (0..3 * 2 * dim).map(|i| ((i % 9) as f32 - 4.) / 8.).collect::<Vec<_>>();
    let seed = Tensor::from_slice_on(&seed, &[3, 2, dim], device).await?;
    let expected = backward(&direct, Some(&seed), BackwardMode::Detached).await?;
    cache.copy_page(0, 1).await?;
    let tail = cache
        .prepare(&[KvSequence {
            position: length as u32,
            count: 1,
            blocks: &[1],
        }])
        .await?;
    let next_key = Tensor::from_slice_on(&vec![7f32; dim], &[1, 1, dim], device)
        .await?
        .with_grad_dtype(DType::F32)?;
    let next_value = Tensor::from_slice_on(&vec![14f32; dim], &[1, 1, dim], device)
        .await?
        .with_grad_dtype(DType::F32)?;
    cache.append_kv(0, &tail, &next_key, &next_value).await?;
    let zero_query = Tensor::from_slice_on(&vec![0f32; dim], &[1, 1, dim], device)
        .await?
        .with_grad_dtype(DType::F32)?;
    let grown = cache.attention(0, &tail, &zero_query, 0.25, None).await?;
    let ones = Tensor::from_slice_on(&vec![1f32; dim], &[1, 1, dim], device).await?;
    let grown_expected = backward(&grown, Some(&ones), BackwardMode::Detached).await?;
    for input in [&value, &next_value] {
        let values = host(grown_expected.get(input)?.unwrap()).await?;
        let expected = 1. / (length + 1) as f32;
        assert!(
            values.iter().all(|v| (*v - expected).abs() < 0.01 * expected),
            "logical STE through page scale growth D={dim}: {values:?}"
        );
    }
    // Reuse both physical pages and change the caller's prepared maps. Both
    // saved forwards must still differentiate their original payload versions.
    let replacement = cache
        .prepare(&[
            KvSequence {
                position: 0,
                count: 1,
                blocks: &[0],
            },
            KvSequence {
                position: 0,
                count: 1,
                blocks: &[1],
            },
        ])
        .await?;
    let overwrite = Tensor::from_slice_on(&vec![123f32; 2 * dim], &[2, 1, dim], device).await?;
    cache.append_kv(0, &replacement, &overwrite, &overwrite).await?;
    batch
        .update(&[KvSequence {
            position: 1,
            count: 3,
            blocks: &[1],
        }])
        .await?;
    let actual = backward(&saved, Some(&seed), BackwardMode::Detached).await?;
    for input in [&query, &key, &value] {
        let a = host(actual.get(input)?.unwrap()).await?;
        let e = host(expected.get(input)?.unwrap()).await?;
        assert!(
            a.iter().zip(&e).all(|(a, e)| (a - e).abs() < 1e-5),
            "saved paged/direct gradient mismatch"
        );
    }
    let grown_actual = backward(&grown, Some(&ones), BackwardMode::Detached).await?;
    for input in [&zero_query, &key, &value, &next_key, &next_value] {
        let a = host(grown_actual.get(input)?.unwrap()).await?;
        let e = host(grown_expected.get(input)?.unwrap()).await?;
        assert!(
            a.iter().zip(&e).all(|(a, e)| (a - e).abs() < 1e-5),
            "saved grown-page gradient mismatch"
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_fp8_attention() -> Result<()> {
    run(&Device::Cpu).await?;
    pages(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_fp8_backward() -> Result<()> {
    training(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires SM89+ and current CUDA NN/DATA images built with PTX 8.4+"]
async fn cuda_sm89_fp8_attention() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::cuda_with_images(0, images)?;
    run(&device).await?;
    pages(&device).await?;
    replay_pages(&device).await?;
    training(&device).await?;
    Ok(())
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP NN/DATA images"]
async fn hip_fp8_attention() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::hip_with_images(0, images)?;
    run(&device).await?;
    pages(&device).await?;
    replay_pages(&device).await?;
    training(&device).await?;
    Ok(())
}
