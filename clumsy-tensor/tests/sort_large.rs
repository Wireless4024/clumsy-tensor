//! Large-row contracts and opt-in completion timing through the public owner API.
use clumsy_tensor::operation::sorting;
use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Sort,
    SortOrder,
    SortStability,
    Tensor,
    TensorPool,
};
use std::time::Instant;

fn bits(index: usize) -> u64 {
    let mut x = (index as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    match index % 19 {
        0 => 0,
        1 => 1 << 63,
        2 => u64::MAX,
        3 => 0x7FF8_0000_0000_1234,
        4 => 0xFFF0_0000_0000_0001,
        5 => 1,
        _ => x ^ (x >> 31),
    }
}

async fn scoped_scratch(device: &Device) -> Result<()> {
    // Two runs write scratch first, three write the final buffer first. A
    // previous user's U32 indices must never leak into the next user's keys.
    for cols in [4097, 8193] {
        let values = (0..cols).map(|i| (i * 73 % 157) as f32).collect::<Vec<_>>();
        let input = Tensor::from_slice_on(&values, &[cols], device).await?;
        let bytes = cols * size_of::<u32>();
        let pool = TensorPool::new(bytes);
        let indices = pool.scope(sorting::argsort(&input, -1, Sort::default())).await?;
        // No readback or synchronization between scopes. Both results stay live.
        let keys = pool.scope(sorting::sort_values(&input, -1, Sort::default())).await?;
        let warm = pool.stats();
        assert_eq!((warm.misses, warm.hits), (1, 1));
        assert_eq!((warm.cached_blocks, warm.cached_bytes), (1, bytes));
        let mut expected = (0..cols as u32).collect::<Vec<_>>();
        expected.sort_by(|&a, &b| values[a as usize].total_cmp(&values[b as usize]));
        assert_eq!(indices.to_device(&Device::Cpu).await?.as_slice::<u32>()?, expected);
        let sorted = expected.iter().map(|&i| values[i as usize]).collect::<Vec<_>>();
        assert_eq!(keys.to_device(&Device::Cpu).await?.as_slice::<f32>()?, sorted);

        drop(sorting::argsort(&input, -1, Sort::default()).await?);
        assert_eq!(pool.stats(), warm);
        pool.set_limit(bytes - 1);
        drop(pool.scope(sorting::argsort(&input, -1, Sort::default())).await?);
        assert_eq!(pool.stats().misses, 2);
        assert_eq!(pool.stats().cached_bytes, 0);
    }
    Ok(())
}

async fn contract(device: &Device) -> Result<()> {
    scoped_scratch(device).await?;
    macro_rules! check {
        ($ty:ty, $convert:expr) => {{
            for (rows, cols) in [(3, 4097), (1, 8191), (3, 8192), (3, 8193), (1, 16385), (1, 65537)] {
                let values: Vec<$ty> = (0..rows * cols).map(|i| ($convert)(bits(i))).collect();
                let mut padded = vec![($convert)(0x1234)];
                padded.extend_from_slice(&values);
                padded.push(($convert)(0x5678));
                let owner = Tensor::from_slice_on(&padded, &[padded.len()], device).await?;
                let input = owner.narrow(0, 1, values.len())?.reshape(&[rows, cols])?;
                for order in [SortOrder::Asc, SortOrder::Desc] {
                    let sort = Sort {
                        order,
                        stability: SortStability::Stable,
                    };
                    let mut expected = Vec::with_capacity(values.len());
                    for row in values.chunks(cols) {
                        let mut indices: Vec<_> = (0..cols as u32).collect();
                        indices.sort_by(|&a, &b| {
                            let cmp = row[a as usize].total_cmp(&row[b as usize]);
                            if order == SortOrder::Asc { cmp } else { cmp.reverse() }
                        });
                        expected.extend(indices);
                    }
                    let indices = sorting::argsort(&input, -1, sort).await?;
                    let keys = sorting::sort_values(&input, -1, sort).await?;
                    assert!(!indices.shares_storage(&input) && !keys.shares_storage(&input));
                    assert_eq!(indices.to_device(&Device::Cpu).await?.as_slice::<u32>()?, expected);
                    let actual = keys.to_device(&Device::Cpu).await?;
                    let actual = actual.as_slice::<$ty>()?;
                    for (at, &column) in expected.iter().enumerate() {
                        assert_eq!(
                            actual[at].to_bits(),
                            values[(at / cols) * cols + column as usize].to_bits()
                        );
                    }
                }
                let unchanged = owner.to_device(&Device::Cpu).await?;
                assert_eq!(
                    unchanged
                        .as_slice::<$ty>()?
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    padded.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        }};
    }
    check!(f32, |x: u64| f32::from_bits((x ^ (x >> 32)) as u32));
    check!(f64, f64::from_bits);
    // Real keys can equal the seed's padding key. The last run has one real
    // element here; stable ties must not expose a padding index during merging.
    macro_rules! padding_collision {
        ($ty:ty, $ascending:expr, $descending:expr) => {
            for (order, bits) in [(SortOrder::Asc, $ascending), (SortOrder::Desc, $descending)] {
                let values = vec![<$ty>::from_bits(bits); 8193];
                let input = Tensor::from_slice_on(&values, &[1, 8193], device).await?;
                let sort = Sort {
                    order,
                    stability: SortStability::Stable,
                };
                let indices = sorting::argsort(&input, -1, sort)
                    .await?
                    .to_device(&Device::Cpu)
                    .await?;
                assert_eq!(indices.as_slice::<u32>()?, (0..8193).collect::<Vec<_>>());
                let keys = sorting::sort_values(&input, -1, sort)
                    .await?
                    .to_device(&Device::Cpu)
                    .await?;
                assert!(
                    keys.as_slice::<$ty>()?
                        .iter()
                        .all(|value| value.to_bits() == bits)
                );
            }
            let empty = Tensor::from_slice_on(&[] as &[$ty], &[0, 4097], device).await?;
            for output in [
                sorting::argsort(&empty, -1, Sort::default()).await?,
                sorting::sort_values(&empty, -1, Sort::default()).await?,
            ] {
                assert_eq!(output.numel(), 0);
                assert!(output.layout().dims().eq([0, 4097]));
            }
        };
    }
    padding_collision!(f32, 0x7fff_ffff, u32::MAX);
    padding_collision!(f64, 0x7fff_ffff_ffff_ffff, u64::MAX);
    // A narrow key and its index require different scratch extents. Moving
    // this axis also forces a packed copy before the two runs can be merged.
    let bytes = (0..4097 * 2).map(|i| (i * 73) as u8).collect::<Vec<_>>();
    let input = Tensor::from_slice_on(&bytes, &[4097, 2], device).await?;
    let indices = sorting::argsort(&input, 0, Sort::default()).await?;
    let keys = sorting::sort_values(&input, 0, Sort::default()).await?;
    let indices = indices.contiguous().await?.to_device(&Device::Cpu).await?;
    let keys = keys.contiguous().await?.to_device(&Device::Cpu).await?;
    let indices = indices.as_slice::<u32>()?;
    let keys = keys.as_slice::<u8>()?;
    for col in 0..2 {
        let mut expected = (0..4097).collect::<Vec<_>>();
        expected.sort_by_key(|&row| bytes[2 * row + col]);
        for (rank, row) in expected.into_iter().enumerate() {
            assert_eq!(indices[2 * rank + col], row as u32);
            assert_eq!(keys[2 * rank + col], bytes[2 * row + col]);
        }
    }
    // The caller must still materialize a strided source before the pipeline.
    let values: Vec<f32> = (0..8196).map(|i| ((i * 73) % 157) as f32).collect();
    let owner = Tensor::from_slice_on(&values, &[values.len()], device).await?;
    let view = owner.view(DynLayout::strided(&[1, 4097], &[8194, 2])?, 1)?;
    let mut expected: Vec<_> = values.iter().skip(1).step_by(2).take(4097).copied().collect();
    expected.sort_by(f32::total_cmp);
    assert_eq!(
        sorting::sort_values(&view, -1, Sort::default())
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        expected
    );
    device.synchronize().await
}

#[clumsy_tensor::test]
async fn cpu_large_rows_preserve_total_order() -> Result<()> {
    contract(&Device::Cpu).await
}

#[clumsy_tensor::test]
#[ignore = "requires the selected native owner and current supplied DATA images"]
async fn native_large_rows_preserve_total_order() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    contract(&device).await
}

#[clumsy_tensor::test]
#[ignore = "opt-in complete sort latency; set CLUMSY_DEVICE and supplied DATA images"]
async fn large_row_completion_timings() -> Result<()> {
    let device = Device::from_env()?;
    println!(
        "SORT_COMPLETION_DEVICE {device:?} completion={:?}",
        device.completion_mode()
    );
    macro_rules! measure {
        ($ty:ty) => {{
            for (rows, cols) in [(1, 4096), (1, 4097), (64, 4097), (8, 16385)] {
                let values: Vec<$ty> = (0..rows * cols).map(|i| ((i * 73) % 104729) as $ty - 50000.0).collect();
                let input = Tensor::from_slice_on(&values, &[rows, cols], &device).await?;
                let mut expected = Vec::with_capacity(values.len());
                for row in values.chunks(cols) {
                    let mut indices: Vec<_> = (0..cols as u32).collect();
                    indices.sort_by(|&a, &b| row[a as usize].total_cmp(&row[b as usize]));
                    expected.extend(indices);
                }
                for indices in [true, false] {
                    let mut samples = Vec::new();
                    for round in 0..9 {
                        device.synchronize().await?;
                        let start = Instant::now();
                        let output = if indices { sorting::argsort(&input, -1, Sort::default()).await? } else { sorting::sort_values(&input, -1, Sort::default()).await? };
                        device.synchronize().await?;
                        let us = start.elapsed().as_secs_f64() * 1e6;
                        // Readback and checking follow the measured allocation,
                        // all dispatches and completion. The result is still live.
                        let cpu = output.to_device(&Device::Cpu).await?;
                        if indices {
                            assert_eq!(cpu.as_slice::<u32>()?, expected);
                        } else {
                            let actual = cpu.as_slice::<$ty>()?;
                            for (at, &column) in expected.iter().enumerate() {
                                assert_eq!(actual[at].to_bits(), values[(at / cols) * cols + column as usize].to_bits());
                            }
                        }
                        if round >= 2 { samples.push(us); }
                    }
                    samples.sort_by(f64::total_cmp);
                    println!("SORT_COMPLETION dtype={} rows={rows} cols={cols} indices={indices} median_us={:.3} samples_us={samples:?}", stringify!($ty), samples[samples.len()/2]);
                }
            }
        }};
    }
    measure!(f32);
    measure!(f64);
    Ok(())
}
