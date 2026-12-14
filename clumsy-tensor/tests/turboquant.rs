use clumsy_compute::encoding::turboquant::Mse;
use clumsy_tensor::{
    BF16,
    Device,
    DynLayout,
    Result,
    Tensor,
    paged::{
        KvSequence,
        TurboQuantPagedKv,
    },
};
#[path = "../examples/common/paged_reference.rs"]
mod reference;

fn sample(part: usize, position: usize, head: usize, channel: usize) -> f32 {
    if position == 5 && head == 1 {
        return 0.;
    }
    (((position * 37 + head * 19 + channel * 11 + part * 23) % 101) as f32 - 50.) / 64.
}
async fn projection(
    part: usize,
    start: usize,
    count: usize,
    heads: usize,
    dim: usize,
    device: &Device,
) -> Result<Tensor> {
    let values = (start..start + count)
        .flat_map(|p| {
            (0..heads).flat_map(move |h| {
                (0..dim).flat_map(move |d| [BF16::from_f32(sample(part, p, h, d)), BF16::from_f32(991.)])
            })
        })
        .collect::<Vec<_>>();
    Tensor::from_slice_on(&values, &[values.len()], device).await?.view(
        DynLayout::strided(&[count, heads, dim], &[heads * dim * 2, dim * 2, 2])?,
        0,
    )
}
fn encoded(plan: &Mse, part: usize, position: usize, head: usize) -> Result<(Vec<u8>, f32, Vec<f32>)> {
    let dim = plan.dimension();
    let input = (0..dim).map(|d| sample(part, position, head, d)).collect::<Vec<_>>();
    let mut codes = vec![0; plan.codes_len()];
    let norm = plan.encode(&input, &mut codes)?;
    let basis = codes
        .iter()
        .map(|&code| {
            if norm == 0. {
                0.
            } else {
                BF16::from_f32(plan.centroids()[code as usize] * norm).to_f32()
            }
        })
        .collect();
    Ok((codes, norm, basis))
}
// Independent dense F64 attention over the codec's BF16 basis operands. It does
// not call the production page mapper, transform kernels or FA2 implementation.
fn attention(plans: &[Mse; 2], kv: &[Vec<Vec<f32>>; 2], position: usize, head: usize, window: Option<u32>) -> Vec<f32> {
    let dim = plans[0].dimension();
    let mut q = vec![0f64; dim];
    for (r, out) in q.iter_mut().enumerate() {
        let mut sum = 0f32;
        for d in 0..dim {
            sum += plans[0].rotation()[r * dim + d] * sample(2, position, head, d);
        }
        *out = BF16::from_f32(sum).to_f32() as f64;
    }
    let first = window.map_or(0, |w| (position + 1).saturating_sub(w as usize));
    let mut logits = Vec::new();
    let mut values = Vec::new();
    for p in first..=position {
        let key = &kv[0][p * 2 + head / 2];
        let value = &kv[1][p * 2 + head / 2];
        logits.push(q.iter().zip(key).map(|(&q, &k)| q * k as f64).sum::<f64>() * (1. / (dim as f32).sqrt()) as f64);
        values.push(value);
    }
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights = logits.iter().map(|&x| (x - maximum).exp()).collect::<Vec<_>>();
    let sum = weights.iter().sum::<f64>();
    let mut basis = vec![0f64; dim];
    for (weight, value) in weights.iter().zip(values) {
        for (out, &v) in basis.iter_mut().zip(value) {
            *out += weight / sum * v as f64;
        }
    }
    (0..dim)
        .map(|d| {
            BF16::from_f32(
                (0..dim)
                    .map(|r| plans[1].rotation()[r * dim + d] as f64 * basis[r])
                    .sum::<f64>() as f32,
            )
            .to_f32()
        })
        .collect()
}

#[clumsy_compute_macros::test]
async fn compact_pages_append_and_attention() -> Result<()> {
    let device = Device::from_env()?;
    // Odd dimension exercises padded FA2 channels; D128 is the real-model width.
    // Permuted pages, strided projections, two layers, GQA, prefill and updated
    // grouped-decode metadata share one cache/interface on CPU, CUDA and HIP.
    let blocks = (0..20).map(|p| (p * 7) % 20).collect::<Vec<u32>>();
    for dim in [13, 128] {
        let plans = [Mse::new(dim, 8, 123)?, Mse::new(dim, 8, 321)?];
        let mut kv = [Vec::new(), Vec::new()];
        for part in 0..2 {
            for p in 0..131 {
                for h in 0..2 {
                    kv[part].push(encoded(&plans[part], part, p, h)?.2);
                }
            }
        }
        let mut cache = TurboQuantPagedKv::new(2, 20, 7, 2, dim, &device).await?;
        let storage = cache.storage();
        let vectors = 20 * 7 * 2;
        let region = vectors * dim;
        assert_eq!(storage[0].numel(), 2 * 2 * region);
        assert_eq!(storage[1].numel(), 2 * 2 * vectors);
        assert_eq!(
            (storage[0].numel() + storage[1].numel() * 4) / 2 / (20 * 7 * 2),
            2 * (dim + 4)
        );
        let mut batch = cache
            .prepare_capacity(
                &[KvSequence {
                    position: 0,
                    count: 129,
                    blocks: &blocks,
                }],
                140,
            )
            .await?;
        for (start, count, window) in [(0, 129, None), (129, 1, None), (130, 1, Some(17))] {
            if count != batch.token_count() {
                batch = cache
                    .prepare_capacity(
                        &[KvSequence {
                            position: start as u32,
                            count,
                            blocks: &blocks,
                        }],
                        140,
                    )
                    .await?;
            } else if start != 0 {
                batch
                    .update(&[KvSequence {
                        position: start as u32,
                        count,
                        blocks: &blocks,
                    }])
                    .await?;
            }
            let key = projection(0, start, count, 2, dim, &device).await?;
            let value = projection(1, start, count, 2, dim, &device).await?;
            let query = projection(2, start, count, 4, dim, &device).await?;
            cache.append_kv(1, &batch, &key, &value).await?;
            let output = cache
                .attention(1, &batch, &query, 1. / (dim as f32).sqrt(), window)
                .await?
                .to_device(&Device::Cpu)
                .await?;
            for p in start..start + count {
                for h in 0..4 {
                    let expected = attention(&plans, &kv, p, h, window);
                    for (d, expected) in expected.into_iter().enumerate() {
                        let actual = output.as_slice::<BF16>()?[((p - start) * 4 + h) * dim + d].to_f32();
                        assert!(
                            reference::matches(actual, expected, true),
                            "{device:?} D={dim} p={p} h={h} d={d}: {actual} != {expected}"
                        );
                    }
                }
            }
        }
        for (before, after) in storage.iter().zip(cache.storage()) {
            assert!(before.shares_storage(&after));
        }
        let codes = storage[0].to_device(&Device::Cpu).await?;
        let codes = codes.as_slice::<u8>()?;
        let norms = storage[1].to_device(&Device::Cpu).await?;
        let norms = norms.as_slice::<f32>()?;
        assert!(codes[..2 * region].iter().all(|&v| v == 0));
        assert!(norms[..2 * vectors].iter().all(|&v| v == 0.));
        for part in 0..2 {
            for p in 0..131 {
                for h in 0..2 {
                    let (expected, norm, _) = encoded(&plans[part], part, p, h)?;
                    let vector = (blocks[p / 7] as usize * 7 + p % 7) * 2 + h;
                    let offset = (2 + part) * region + vector * dim;
                    assert_eq!(
                        &codes[offset..offset + dim],
                        expected,
                        "D={dim} part={part} p={p} h={h}"
                    );
                    assert_eq!(norms[(2 + part) * vectors + vector], norm);
                }
            }
        }
        let query = projection(2, 130, 1, 4, dim, &device).await?;
        assert!(cache.attention(2, &batch, &query, 1., None).await.is_err());
        assert!(cache.attention(1, &batch, &query, 1., Some(0)).await.is_err());
    }
    Ok(())
}
