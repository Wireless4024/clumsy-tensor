use super::*;

#[clumsy_compute_macros::test]
async fn metadata_shape_rejection_preserves_ready_batch() -> Result<()> {
    let sequence = [KvSequence {
        position: 0,
        count: 1,
        blocks: &[0],
    }];
    let mut batch = PagedBatch::new(&sequence, 2, 4, 4, 64, &Device::Cpu).await?;
    assert!(
        batch
            .update(&[KvSequence {
                position: 0,
                count: 2,
                blocks: &[1]
            }])
            .await
            .is_err()
    );
    assert!(batch.ready);
    let snapshot = batch.snapshot().await?;
    assert_eq!(snapshot.slots_host, [0]);
    assert_eq!(snapshot.tables_host, [0]);
    assert_eq!(snapshot.slots.as_slice::<u32>()?, [0]);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native DATA/NN images and explicit completion fixture"]
async fn native_cancelled_metadata_update_requires_complete_retry() -> Result<()> {
    use std::task::{
        Context,
        Waker,
    };
    let device = Device::from_env()?;
    const LANES: usize = 4097;
    let blocks = (0..(2 * LANES) as u32).collect::<Box<[_]>>();
    fn sequences(pages: &[u32]) -> Vec<KvSequence<'_>> {
        pages
            .as_chunks::<1>()
            .0
            .iter()
            .map(|blocks| KvSequence {
                position: 0,
                count: 1,
                blocks,
            })
            .collect()
    }
    let first = sequences(&blocks[..LANES]);
    let second = sequences(&blocks[LANES..]);
    // Padded tables provide enough copy work to observe a Pending poll even
    // when temporary host registration synchronizes preceding device work.
    let mut batch = PagedBatch::new(&first, blocks.len() as u32, 1, 513, 64, &device).await?;
    batch.update(&first).await?; // warm the entry and ordinary staging path
    let old_slots = batch.slots_host.clone();
    let old_tables = batch.tables_host.clone();
    let mut cache = Bf16PagedKv::new(1, blocks.len() as u32, 1, 1, 32, &device).await?;
    let query = Tensor::from_slice_on(&vec![BF16::from_f32(0.0); LANES * 32], &[LANES, 1, 32], &device).await?;
    let work = crate::upload::delay(&device)?;
    let mut updating = Box::pin(batch.update(&second));
    assert!(
        updating
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending(),
        "qualify cancellation after native submission"
    );
    drop(updating);
    work.complete().await?;
    assert!(!batch.ready);
    assert_eq!(batch.slots_host, old_slots);
    assert_eq!(batch.tables_host, old_tables);
    // Cancellation drains the native write, but cannot run the async body's
    // host-mirror publication. This is the state the readiness gate protects.
    assert_eq!(
        batch.slots.to_device(&Device::Cpu).await?.as_slice::<u32>()?,
        &blocks[LANES..]
    );
    assert!(
        batch
            .snapshot()
            .await
            .err()
            .unwrap()
            .to_string()
            .contains("update did not complete")
    );
    assert!(
        cache
            .append_kv(0, &batch, &query, &query)
            .await
            .unwrap_err()
            .to_string()
            .contains("update did not complete")
    );
    assert!(
        cache
            .attention(0, &batch, &query, 0.125, None)
            .await
            .unwrap_err()
            .to_string()
            .contains("update did not complete")
    );
    batch.update(&second).await?;
    assert!(batch.ready);
    assert_eq!(batch.slots_host, blocks[LANES..]);
    let expected = BatchMetadata::new(&second, blocks.len() as u32, 1, 513, 64)?;
    assert_eq!(batch.tables_host, expected.tables);
    assert_eq!(
        batch.tables.to_device(&Device::Cpu).await?.as_slice::<u32>()?,
        expected.tables
    );
    let snapshot = batch.snapshot().await?;
    assert_eq!(snapshot.slots_host, batch.slots_host);
    Ok(())
}

#[test]
fn dense_selection_preserves_the_original_split_decision() -> Result<()> {
    let selected = select_flash_limits(64, true, false, 32, 2048, false, false, 32, 65536)?;
    let dense = selected.dense(64, false, 98304, 65536, 16, 16);
    assert_eq!(
        dense,
        FlashSelection {
            rows: 128,
            columns: 128,
            splits: 1
        }
    );
    assert_eq!(
        flash::num_splits(16, 32, 16),
        2,
        "selecting again after changing rows would change the algorithm"
    );
    let inference = select_flash_limits(128, true, false, 8, 129, false, false, 32, 131072)?;
    let tracked = select_flash_limits(128, true, true, 8, 129, false, false, 32, 131072)?;
    assert_eq!(inference.splits, 3);
    assert_eq!(tracked.splits, 2);
    assert_eq!(tracked.dense(128, false, 98304, 65536, 16, 16), tracked);
    assert_eq!(selected.dense(64, false, 98304, 32768, 16, 16), selected);
    let d128 = select_flash_limits(128, true, false, 32, 2048, false, false, 32, 65536)?;
    assert_eq!(
        d128.dense(128, true, 98304, 65536, 16, 16),
        FlashSelection {
            rows: 64,
            columns: 64,
            splits: 1
        }
    );
    assert_eq!(
        d128.dense(128, false, 98304, 65536, 16, 16),
        FlashSelection {
            rows: 128,
            columns: 32,
            splits: 1
        }
    );
    for shared_per_processor in [65536, 131072, usize::MAX] {
        assert_eq!(
            d128.dense(128, false, shared_per_processor, 65536, 16, 16),
            FlashSelection {
                rows: 128,
                columns: 64,
                splits: 1
            }
        );
    }
    Ok(())
}

#[test]
fn dense_selection_keeps_parallelism_when_keys_cannot_split() -> Result<()> {
    for (dim, keys) in [(64, 128), (128, 64)] {
        let selected = select_flash_limits(dim, true, false, 64, keys, false, false, 152, 65536)?;
        assert_eq!(selected.splits, 1);
        assert_eq!(selected.dense(dim, false, 98304, 65536, 32, 76), selected);
        assert_eq!(selected.dense(dim, false, 98304, 65536, 75, 76), selected);
        let full_wave = selected.dense(dim, false, 98304, 65536, 76, 76);
        assert_eq!((full_wave.rows, full_wave.splits), (128, 1));
        assert_eq!(selected.dense(dim, false, usize::MAX, 65536, 1, 0).rows, 128);
    }
    // Longer keys can already use split-KV; row selection preserves that choice.
    let split = select_flash_limits(64, true, false, 64, 512, false, false, 152, 65536)?;
    assert!(split.splits > 1);
    assert_eq!(split.dense(64, false, 98304, 65536, 32, 76), split);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn dense_selection_survives_saved_metadata() -> Result<()> {
    let mut batch = PagedBatch::noncausal(97, 128, 128, &Device::Cpu).await?;
    let selection = FlashSelection {
        rows: 128,
        columns: 32,
        splits: 1,
    };
    batch.flash.as_mut().unwrap().selection = Some(selection);
    let saved = batch.snapshot().await?;
    let flash = saved.flash.as_ref().unwrap();
    assert_eq!(flash.selection, Some(selection));
    assert_eq!(flash.rows, 128);
    assert_eq!(flash.tiles.as_slice::<u32>()?, &[0, 97, 0, 0, 0, 128]);
    assert_eq!(flash.groups.as_slice::<u32>()?, &[0, 1]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn saved_flash_groups_survive_query_count_redistribution() -> Result<()> {
    let device = Device::from_env()?;
    let first = (0..65).collect::<Vec<u32>>();
    let second = (65..130).collect::<Vec<u32>>();
    let mut batch = PagedBatch::new(
        &[
            KvSequence {
                position: 0,
                count: 65,
                blocks: &first,
            },
            KvSequence {
                position: 0,
                count: 1,
                blocks: &second,
            },
        ],
        130,
        1,
        65,
        64,
        &device,
    )
    .await?;
    let owner = batch.metadata.to_tensor();
    let flash = batch.flash.as_ref().unwrap();
    let views = [&batch.tables, &batch.queries, &batch.slots, &flash.tiles, &flash.groups];
    let offsets = views.map(|view| view.start_offset());
    for view in views {
        assert!(view.shares_storage(&owner));
        assert!((view.start_offset() * size_of::<u32>()).is_multiple_of(16));
    }
    let saved = batch.snapshot().await?;
    assert!(!saved.metadata.shares_storage(&owner));
    assert!(saved.flash.as_ref().unwrap().groups.shares_storage(&saved.metadata));
    assert_eq!(
        batch
            .flash
            .as_ref()
            .unwrap()
            .groups
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u32>()?,
        &[0, 2, 2, 3]
    );
    batch
        .update(&[
            KvSequence {
                position: 0,
                count: 1,
                blocks: &first,
            },
            KvSequence {
                position: 0,
                count: 65,
                blocks: &second,
            },
        ])
        .await?;
    let flash = batch.flash.as_ref().unwrap();
    assert!(batch.metadata.shares_storage(&owner));
    assert_eq!(
        [&batch.tables, &batch.queries, &batch.slots, &flash.tiles, &flash.groups].map(|view| view.start_offset()),
        offsets
    );
    assert_eq!(
        flash.groups.to_device(&Device::Cpu).await?.as_slice::<u32>()?,
        &[0, 1, 1, 3]
    );
    assert_eq!(
        saved
            .flash
            .as_ref()
            .unwrap()
            .groups
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u32>()?,
        &[0, 2, 2, 3]
    );
    assert_eq!(batch.token_count(), saved.token_count());
    Ok(())
}

#[cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA or HIP and the current compressed attention image"]
async fn native_compressed_capacity_replay_remaps_pages() -> Result<()> {
    use crate::NativeGraphCapture;

    let device = Device::from_env()?;
    let (split_slots, shared_limit) = flash_device_limits(&device)?;
    ensure!(
        split_slots >= 4,
        "qualification requires a native GPU with at least two compute units"
    );
    let (dim, heads, query_heads, block_size) = (128usize, 2usize, 4usize, 7u32);
    let columns = flash_columns(dim, true, false, shared_limit)?;
    let boundary = u32::try_from(columns)?;
    let length = boundary + 2;
    let pages = length.div_ceil(block_size);
    let block_count = 3 * pages;
    let values = |count, salt| {
        (0..count)
            .map(|i| BF16::from_f32(((i * 17 + salt * 13) % 71) as f32 / 32. - 1.))
            .collect::<Vec<_>>()
    };
    let shape = &[length as usize, heads, dim];
    let keys = Tensor::from_slice_on(&values(length as usize * heads * dim, 1), shape, &device).await?;
    let values_full = Tensor::from_slice_on(&values(length as usize * heads * dim, 2), shape, &device).await?;
    let poison_keys =
        Tensor::from_slice_on(&vec![BF16::from_f32(5.); length as usize * heads * dim], shape, &device).await?;
    let poison_values = Tensor::from_slice_on(
        &vec![BF16::from_f32(-7.); length as usize * heads * dim],
        shape,
        &device,
    )
    .await?;

    macro_rules! check {
        ($create:expr) => {{
            let mut captured = ($create).await?;
            let mut eager = ($create).await?;
            let layout = captured.encoded_layout();
            assert_eq!(attention_capacity_limit(&device, layout, 1)?, boundary);
            assert_eq!(attention_capacity_limit(&device, layout, boundary + 1)?, 2 * boundary);
            let mut blocks = (0..pages).rev().collect::<Vec<_>>();
            for cache in [&mut captured, &mut eager] {
                let batch = cache
                    .prepare(&[KvSequence {
                        position: 0,
                        count: length as usize,
                        blocks: &blocks,
                    }])
                    .await?;
                cache.append_kv(0, &batch, &keys, &values_full).await?;
            }
            let mut q = TensorMut::full(BF16::from_f32(0.), &[1, query_heads, dim], &device).await?;
            let mut k = TensorMut::full(BF16::from_f32(0.), &[1, heads, dim], &device).await?;
            let mut v = TensorMut::full(BF16::from_f32(0.), &[1, heads, dim], &device).await?;
            for (group, expected_splits) in [1usize, 2].into_iter().enumerate() {
                let first_end = boundary - 1 + 2 * group as u32;
                let capacity = attention_capacity_limit(&device, layout, first_end)?.min(length);
                let mut batch = captured
                    .prepare_capacity(
                        &[KvSequence {
                            position: first_end - 1,
                            count: 1,
                            blocks: &blocks,
                        }],
                        capacity,
                    )
                    .await?;
                let flash = batch.flash.as_ref().unwrap();
                assert!(flash.grouped);
                assert_eq!(flash.tiles.layout().dim(0), 1);
                // One grouped tile per KV head: this crosses a real 1 -> 2
                // split transition, including the partial/LSE/combine path.
                let splits = flash::num_splits(heads, split_slots, (capacity as usize).div_ceil(columns));
                assert_eq!(splits, expected_splits);
                q.set_slice(&values(query_heads * dim, first_end as usize)).await?;
                k.set_slice(&values(heads * dim, first_end as usize + 1)).await?;
                v.set_slice(&values(heads * dim, first_end as usize + 2)).await?;
                drop(captured.append_attention(0, &batch, &q, &k, &v, 0.125).await?);
                let mut frame = NativeGraphCapture::record(&device)?;
                drop(captured.append_attention(0, &batch, &q, &k, &v, 0.125).await?);
                // SAFETY: preparation is complete and all inputs, metadata and
                // encoded pools keep stable addresses on this native owner.
                unsafe {
                    frame.begin_capture()?;
                }
                let output = captured.append_attention(0, &batch, &q, &k, &v, 0.125).await;
                let graph = frame.finish();
                let output = output?;
                let mut graph = graph?;
                for end in first_end..=first_end + 1 {
                    if end != first_end {
                        let remapped = (0..pages)
                            .rev()
                            .map(|page| page + (group as u32 + 1) * pages)
                            .collect::<Vec<_>>();
                        assert!(remapped.iter().all(|page| !blocks.contains(page)));
                        for cache in [&mut captured, &mut eager] {
                            for (&source, &destination) in blocks.iter().zip(&remapped) {
                                cache.copy_page(source, destination).await?;
                            }
                            // Reuse old slots for different valid data. A stale
                            // read map must not pass because the copies match.
                            let old = cache
                                .prepare(&[KvSequence {
                                    position: 0,
                                    count: (end - 1) as usize,
                                    blocks: &blocks,
                                }])
                                .await?;
                            cache
                                .append_kv(
                                    0,
                                    &old,
                                    &poison_keys.narrow(0, 0, (end - 1) as usize)?,
                                    &poison_values.narrow(0, 0, (end - 1) as usize)?,
                                )
                                .await?;
                        }
                        blocks = remapped;
                    }
                    let sequence = [KvSequence {
                        position: end - 1,
                        count: 1,
                        blocks: &blocks,
                    }];
                    batch.update(&sequence).await?;
                    q.set_slice(&values(query_heads * dim, end as usize)).await?;
                    k.set_slice(&values(heads * dim, end as usize + 1)).await?;
                    v.set_slice(&values(heads * dim, end as usize + 2)).await?;
                    assert_eq!(
                        flash::num_splits(heads, split_slots, (end as usize).div_ceil(columns)),
                        splits
                    );
                    assert_eq!((end as usize).div_ceil(columns), (capacity as usize).div_ceil(columns));
                    // SAFETY: current bindings were refreshed on the graph's
                    // owner; its input and cache allocations remain live.
                    unsafe {
                        graph.launch()?;
                    }
                    let exact = eager.prepare(&sequence).await?;
                    let expected = eager.append_attention(0, &exact, &q, &k, &v, 0.125).await?;
                    assert_eq!(
                        crate::bytes::to_le_bytes(&output).await?,
                        crate::bytes::to_le_bytes(&expected).await?,
                        "{:?} end={end} capacity={capacity}",
                        layout.codec
                    );
                    let actual_planes = captured.encoded_planes(0)?;
                    let expected_planes = eager.encoded_planes(0)?;
                    assert_eq!(actual_planes.len(), expected_planes.len());
                    for (actual, expected) in actual_planes.iter().zip(&expected_planes) {
                        assert_eq!(
                            crate::bytes::to_le_bytes(&actual).await?,
                            crate::bytes::to_le_bytes(&expected).await?,
                            "{:?} encoded state at end={end}",
                            layout.codec
                        );
                    }
                    println!(
                        "COMPRESSED_CAPACITY_REPLAY {:?} end={end} capacity={capacity} splits={splits} remapped={}",
                        layout.codec,
                        end != first_end
                    );
                }
            }
        }};
    }
    check!(Q8PagedKv::new(1, block_count, block_size, heads, dim, &device));
    check!(TurboQuantPagedKv::with_bits(
        1,
        block_count,
        block_size,
        heads,
        dim,
        [6, 4],
        &device
    ));
    Ok(())
}

#[test]
fn attention_scale_accepts_normal_extremes_with_finite_base_two_conversion() -> Result<()> {
    let upper = f32::MAX / std::f32::consts::LOG2_E;
    for scale in [f32::MIN_POSITIVE, 0.5, 1.0, upper.next_down()] {
        validate_attention_scale(scale)?;
    }
    for scale in [f32::from_bits(1), f32::MIN_POSITIVE.next_down(), upper.next_up()] {
        assert!(validate_attention_scale(scale).is_err(), "{scale}");
    }
    Ok(())
}

#[test]
fn capacity_preserves_query_variants_and_short_key_boundary() -> Result<()> {
    let layout = |codec, dim| EncodedLayout::new(codec, 7, 2, dim);
    for codec in [
        EncodedCodec::Bf16,
        EncodedCodec::Q8,
        EncodedCodec::TurboQuant { bits: [4, 3] },
    ] {
        // The padded dimension, not the unpadded head width, selects this branch.
        assert_eq!(attention_capacity_limit(&Device::Cpu, layout(codec, 48), 1)?, 64);
        assert_eq!(attention_capacity_limit(&Device::Cpu, layout(codec, 48), 64)?, 64);
        assert_eq!(attention_capacity_limit(&Device::Cpu, layout(codec, 48), 65)?, 256);
    }
    // BF16 histories accept two query types. The smaller inference tile bounds
    // reuse even when the F32-query path alone could prepare through token256.
    assert_eq!(
        attention_capacity_limit(&Device::Cpu, layout(EncodedCodec::Bf16, 128), 129)?,
        192
    );
    assert_eq!(flash_columns(128, true, false, usize::MAX)?, 64);
    assert_eq!(flash_columns(128, false, false, usize::MAX)?, 128);
    assert_eq!(
        attention_capacity_limit(&Device::Cpu, layout(EncodedCodec::Fp8, 64), 1)?,
        128
    );
    assert_eq!(
        attention_capacity_limit(&Device::Cpu, layout(EncodedCodec::Fp8, 128), 129)?,
        192
    );
    Ok(())
}

#[test]
fn capacity_handles_context_extremes_without_page_rounding() -> Result<()> {
    let layout = EncodedLayout::new(EncodedCodec::Bf16, 7, 1, 128);
    assert_eq!(attention_capacity_limit(&Device::Cpu, layout, 63)?, 64);
    assert_eq!(attention_capacity_limit(&Device::Cpu, layout, 64)?, 64);
    assert_eq!(attention_capacity_limit(&Device::Cpu, layout, 65)?, 128);
    assert_eq!(attention_capacity_limit(&Device::Cpu, layout, u32::MAX)?, u32::MAX);
    assert!(attention_capacity_limit(&Device::Cpu, layout, 0).is_err());
    // The F32 compatibility path has no FA2 capacity promise or head-size limit.
    let reference = EncodedLayout::new(EncodedCodec::F32, 7, 1, usize::MAX);
    assert_eq!(attention_capacity_limit(&Device::Cpu, reference, 65)?, 65);
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA with FP8 support and the current NN artifact"]
async fn cuda_capacity_preserves_split_attention() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected CUDA");
    let dim = 128;
    let mut cache = Bf16PagedKv::new(1, 37, 7, 1, dim, &device).await?;
    let blocks = (0..37).collect::<Vec<u32>>();
    let values = (0..256 * dim)
        .map(|i| BF16::from_f32(((i * 17 + i / dim * 3) % 71) as f32 / 32. - 1.))
        .collect::<Vec<_>>();
    let key = Tensor::from_slice_on(&values, &[256, 1, dim], &device).await?;
    let values = values.into_iter().rev().collect::<Vec<_>>();
    let value = Tensor::from_slice_on(&values, &[256, 1, dim], &device).await?;
    let all = cache
        .prepare(&[KvSequence {
            position: 0,
            count: 256,
            blocks: &blocks,
        }])
        .await?;
    cache.append_kv(0, &all, &key, &value).await?;
    let mut fp8 = Fp8PagedKv::new(1, 37, 7, 1, dim, &device).await?;
    let all = fp8
        .prepare(&[KvSequence {
            position: 0,
            count: 256,
            blocks: &blocks,
        }])
        .await?;
    fp8.append_kv(0, &all, &key, &value).await?;
    let (split_slots, shared_limit) = flash_device_limits(&device)?;
    for dtype in [DType::BF16, DType::F32] {
        let values = (0..4 * dim).map(|i| (i % 23) as f32 / 16. - 0.5).collect::<Vec<_>>();
        let query = Tensor::from_slice_on(&values, &[1, 4, dim], &device)
            .await?
            .to_dtype(dtype)
            .await?;
        let columns = flash_columns(dim, dtype == DType::BF16, false, shared_limit)?;
        for end in [129, 191, 192, 193] {
            let capacity = attention_capacity_limit(&device, cache.encoded_layout(), end)?;
            let splits = flash::num_splits(1, split_slots, (end as usize).div_ceil(columns));
            assert!(splits > 1, "test must exercise a split reduction");
            assert_eq!(
                splits,
                flash::num_splits(1, split_slots, (capacity as usize).div_ceil(columns))
            );
            assert_eq!(
                (end as usize).div_ceil(columns).div_ceil(splits),
                (capacity as usize).div_ceil(columns).div_ceil(splits)
            );
            let sequence = [KvSequence {
                position: end - 1,
                count: 1,
                blocks: &blocks,
            }];
            let eager = cache.prepare(&sequence).await?;
            let padded = cache.prepare_capacity(&sequence, capacity).await?;
            let actual = cache.attention(0, &padded, &query, 0.125, None).await?;
            let expected = cache.attention(0, &eager, &query, 0.125, None).await?;
            assert_eq!(
                crate::bytes::to_le_bytes(&actual).await?,
                crate::bytes::to_le_bytes(&expected).await?,
                "{dtype:?} end={end}"
            );
            let capacity = attention_capacity_limit(&device, fp8.encoded_layout(), end)?;
            let columns = flash::fp8::columns(dim);
            let splits = flash::num_splits(1, split_slots, (end as usize).div_ceil(columns));
            assert!(splits > 1, "FP8 test must exercise a split reduction");
            assert_eq!(
                splits,
                flash::num_splits(1, split_slots, (capacity as usize).div_ceil(columns))
            );
            assert_eq!(
                (end as usize).div_ceil(columns).div_ceil(splits),
                (capacity as usize).div_ceil(columns).div_ceil(splits)
            );
            let eager = fp8.prepare(&sequence).await?;
            let padded = fp8.prepare_capacity(&sequence, capacity).await?;
            let actual = fp8.attention(0, &padded, &query, 0.125, None).await?;
            let expected = fp8.attention(0, &eager, &query, 0.125, None).await?;
            assert_eq!(
                crate::bytes::to_le_bytes(&actual).await?,
                crate::bytes::to_le_bytes(&expected).await?,
                "FP8 {dtype:?} end={end}"
            );
        }
    }
    Ok(())
}
