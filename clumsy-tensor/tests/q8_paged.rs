#![cfg(feature = "ggml")]
use clumsy_compute::encoding::{
    Decode,
    Encode,
    Q8_0,
    empty,
};
use clumsy_tensor::{
    BF16,
    Device,
    DynLayout,
    Result,
    Tensor,
    paged::{
        Bf16PagedKv,
        KvSequence,
        Q8PagedKv,
    },
};
#[path = "../examples/common/paged_reference.rs"]
mod reference;

fn sample(part: usize, position: usize, head: usize, channel: usize) -> BF16 {
    BF16::from_f32(if position == 5 && head == 1 {
        0.
    } else {
        (((position * 37 + head * 19 + channel * 11 + part * 23) % 101) as f32 - 50.) / 64.
    })
}
fn encoded(part: usize, position: usize, head: usize, dim: usize) -> Result<(Vec<u8>, Vec<BF16>)> {
    let mut bytes = Vec::new();
    let mut values = Vec::new();
    for start in (0..dim).step_by(32) {
        let input = std::array::from_fn::<_, 32, _>(|i| {
            if start + i < dim {
                sample(part, position, head, start + i)
            } else {
                BF16::from_bits(0)
            }
        });
        let mut block = Q8_0::default();
        unsafe {
            <Q8_0 as Encode<BF16>>::encode_into(&empty(), &input.as_ptr(), &(&mut block as *mut Q8_0))?;
        }
        bytes.extend(block.scale.to_bits().to_le_bytes());
        bytes.extend(block.codes.map(|x| x as u8));
        let source = &raw const block;
        let scale = unsafe { <Q8_0 as Decode<BF16>>::prepare_group(&source, &empty(), 0) };
        for i in 0..(dim - start).min(32) {
            values.push(unsafe { <Q8_0 as Decode<BF16>>::read_memory(&source, &empty(), &scale, i) });
        }
    }
    Ok((bytes, values))
}
async fn projection(
    part: usize,
    start: usize,
    count: usize,
    heads: usize,
    dim: usize,
    device: &Device,
) -> Result<Tensor> {
    // Pair gapped K with contiguous V. D256 also exercises contiguous Q and four-channel V strips.
    if part == 1 || (part == 2 && dim == 256) {
        let values = (start..start + count)
            .flat_map(|p| (0..heads).flat_map(move |h| (0..dim).map(move |d| sample(part, p, h, d))))
            .collect::<Vec<_>>();
        return Tensor::from_slice_on(&values, &[count, heads, dim], device).await;
    }
    let values = (start..start + count)
        .flat_map(|p| {
            (0..heads).flat_map(move |h| (0..dim).flat_map(move |d| [sample(part, p, h, d), BF16::from_f32(991.)]))
        })
        .collect::<Vec<_>>();
    Tensor::from_slice_on(&values, &[values.len()], device).await?.view(
        DynLayout::strided(&[count, heads, dim], &[heads * dim * 2, dim * 2, 2])?,
        0,
    )
}

#[clumsy_compute_macros::test]
async fn packed_history_survives_cache_destruction_without_requantization() -> Result<()> {
    let device = Device::from_env()?;
    let source_pages = [3, 0, 2, 1];
    let target_pages = [1, 3, 0, 2];
    for dim in [13, 33] {
        let count = 10;
        let packed = {
            let mut cache = Q8PagedKv::new(2, 4, 3, 2, dim, &device).await?;
            let batch = cache
                .prepare(&[KvSequence {
                    position: 0,
                    count,
                    blocks: &source_pages,
                }])
                .await?;
            let key = projection(0, 0, count, 2, dim, &device).await?;
            let value = projection(1, 0, count, 2, dim, &device).await?;
            cache.append_kv(1, &batch, &key, &value).await?;
            let [key, value] = cache.read_packed_history(1, &source_pages, 1, 8).await?;
            [key.to_device(&Device::Cpu).await?, value.to_device(&Device::Cpu).await?]
        };
        device.synchronize().await?;
        for (part, value) in packed.iter().enumerate() {
            let expected = (1..9)
                .flat_map(|position| (0..2).map(move |head| (position, head)))
                .map(|(position, head)| encoded(part, position, head, dim).map(|(bytes, _)| bytes))
                .collect::<Result<Vec<_>>>()?
                .concat();
            assert_eq!(value.as_slice::<u8>()?, expected);
        }
        let mut cache = Q8PagedKv::new(2, 4, 3, 2, dim, &device).await?;
        let key = packed[0].to_device(&device).await?;
        let value = packed[1].to_device(&device).await?;
        cache.write_packed_history(0, &target_pages, 1, [&key, &value]).await?;
        let restored = cache.read_packed_history(0, &target_pages, 1, 8).await?;
        for (actual, expected) in restored.iter().zip(&packed) {
            assert_eq!(
                actual.to_device(&Device::Cpu).await?.as_slice::<u8>()?,
                expected.as_slice::<u8>()?
            );
        }
        assert!(cache.read_packed_history(0, &[4], 0, 1).await.is_err());
        assert!(
            cache
                .write_packed_history(2, &target_pages, 1, [&key, &value])
                .await
                .is_err()
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn q8_pages_match_codec_and_decoded_attention() -> Result<()> {
    let device = Device::from_env()?;
    let blocks = (0..20).map(|p| (p * 7) % 20).collect::<Vec<u32>>();
    // A partial codec block and the models' D128 and D256 widths; permuted pages, strided
    // projections, GQA, untouched layers, prefill, decode and a sliding window.
    for dim in [13, 128, 256] {
        let mut cache = Q8PagedKv::new(2, 20, 7, 2, dim, &device).await?;
        let mut dense = Bf16PagedKv::new(2, 20, 7, 2, dim, &device).await?;
        let row_bytes = dim.div_ceil(32) * 34;
        let region = 20 * 7 * 2 * row_bytes;
        let storage = cache.storage();
        assert_eq!(storage.numel(), 4 * region);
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
            let mut decoded = Vec::new();
            for part in 0..2 {
                let mut values = Vec::new();
                for p in start..start + count {
                    for h in 0..2 {
                        values.extend(encoded(part, p, h, dim)?.1);
                    }
                }
                decoded.push(Tensor::from_slice_on(&values, &[count, 2, dim], &device).await?);
            }
            cache.append_kv(1, &batch, &key, &value).await?;
            dense.append_kv(1, &batch, &decoded[0], &decoded[1]).await?;
            let scale = 1. / (dim as f32).sqrt();
            let actual = cache.attention(1, &batch, &query, scale, window).await?;
            assert!(actual.device().same_device(&device.as_ref()));
            let actual = actual.to_device(&Device::Cpu).await?;
            let expected = dense
                .attention(1, &batch, &query, scale, window)
                .await?
                .to_device(&Device::Cpu)
                .await?;
            for (a, b) in actual
                .as_slice::<BF16>()?
                .iter()
                .zip(expected.as_slice::<BF16>()?.iter())
            {
                assert!(
                    reference::matches(a.to_f32(), b.to_f32(), true),
                    "D={dim} start={start}: {a:?} != {b:?}"
                );
            }
        }
        assert!(storage.shares_storage(&cache.storage()));
        let stored = storage.to_device(&Device::Cpu).await?;
        let bytes = stored.as_slice::<u8>()?;
        assert!(bytes[..2 * region].iter().all(|&x| x == 0));
        for part in 0..2 {
            for p in 0..131 {
                for h in 0..2 {
                    let slot = blocks[p / 7] as usize * 7 + p % 7;
                    let offset = (2 + part) * region + (slot * 2 + h) * row_bytes;
                    assert_eq!(
                        &bytes[offset..offset + row_bytes],
                        encoded(part, p, h, dim)?.0,
                        "D={dim} part={part} p={p} h={h}"
                    );
                }
            }
        }
    }
    Ok(())
}
