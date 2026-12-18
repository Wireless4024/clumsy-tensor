use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::sorting;
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    F16,
    Result,
    Sort,
    SortOrder,
    SortStability,
    Tensor,
};

async fn ids(t: &Tensor) -> Result<Vec<u32>> {
    Ok(t.to_device(&Device::Cpu).await?.as_slice::<u32>()?.to_vec())
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_row_sort_phase(phase: u32) {
    std::hint::black_box(phase);
}
async fn contract(device: &Device) -> Result<()> {
    let values = [3f32, 1., 3., -2., 1., 0., 4., 4., 1., 4.];
    let input = Tensor::from_slice_on(&values, &[2, 5], device).await?;
    let before = input.to_le_bytes().await?;
    clumsy_row_sort_phase(1);
    let a = sorting::argsort(&input, -1, Sort::default()).await?;
    let keys = sorting::sort_values(&input, -1, Sort::default()).await?;
    clumsy_row_sort_phase(2);
    assert_eq!(ids(&a).await?, [3, 1, 4, 0, 2, 0, 3, 1, 2, 4]);
    assert_eq!(
        keys.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [-2., 1., 1., 3., 3., 0., 1., 4., 4., 4.]
    );
    assert!(!a.shares_storage(&input) && !keys.shares_storage(&input));
    assert!(keys.device().same_device(&device.as_ref()) && a.dtype() == DType::U32);
    assert_eq!(input.to_le_bytes().await?, before);
    for order in [SortOrder::Asc, SortOrder::Desc] {
        for stability in [SortStability::Stable, SortStability::Unstable] {
            let options = Sort { order, stability };
            let (sorted, index) = sorting::sort(&input, -1, options).await?;
            let actual = ids(&index).await?;
            let expected = input.gather(&index, 1).await?;
            assert_eq!(sorted.to_le_bytes().await?, expected.to_le_bytes().await?);
            assert_eq!(
                sorted.to_le_bytes().await?,
                sorting::sort_values(&input, -1, options).await?.to_le_bytes().await?
            );
            for (row, columns) in actual.as_chunks::<5>().0.iter().enumerate() {
                let mut permutation = columns.to_vec();
                permutation.sort();
                assert_eq!(permutation, [0, 1, 2, 3, 4]);
                for pair in columns.windows(2) {
                    let (a, b) = (values[row * 5 + pair[0] as usize], values[row * 5 + pair[1] as usize]);
                    assert!(if order == SortOrder::Asc { a <= b } else { a >= b });
                    if stability == SortStability::Stable && a == b {
                        assert!(pair[0] < pair[1]);
                    }
                }
            }
        }
    }
    // Nonzero origin, transpose/padding, broadcasting, rank seven, and no power-of-two row restriction.
    let data = Tensor::from_slice_on(&(0..40).map(|n| (n % 13) as i64 - 6).collect::<Vec<_>>(), &[40], device).await?;
    for layout in [
        DynLayout::strided(&[2, 5], &[1, 4])?,
        DynLayout::strided(&[3, 5], &[0, 2])?,
        DynLayout::strided(&[2, 4], &[3, 0])?,
    ] {
        let x = data.view(layout, 2)?;
        let sorted = sorting::sort_values(&x, -1, Sort::default()).await?;
        let cpu = x.to_device(&Device::Cpu).await?.contiguous().await?;
        let row = x.layout().dim(x.layout().rank() - 1);
        let mut expected = cpu.as_slice::<i64>()?.to_vec();
        for values in expected.chunks_mut(row) {
            values.sort();
        }
        assert_eq!(sorted.to_device(&Device::Cpu).await?.as_slice::<i64>()?, expected);
        assert_eq!(
            x.gather(&sorting::argsort(&x, -1, Sort::default()).await?, x.layout().rank() - 1)
                .await?
                .to_le_bytes()
                .await?,
            sorted.to_le_bytes().await?
        );
    }
    let x = input.reshape(&[1, 1, 2, 1, 1, 1, 5])?;
    assert_eq!(
        sorting::sort_values(&x, -1, Sort::default())
            .await?
            .to_le_bytes()
            .await?,
        keys.to_le_bytes().await?
    );
    let x = Tensor::from_slice_on(&(0..257).rev().map(|i| i as u32).collect::<Vec<_>>(), &[1, 257], device).await?;
    assert_eq!(
        ids(&sorting::sort_values(&x, -1, Sort::default()).await?).await?,
        (0..257).collect::<Vec<_>>()
    );
    let wide = [i64::MAX, i64::MIN, 9_007_199_254_740_993, 9_007_199_254_740_992, -1, 0];
    let x = Tensor::from_slice_on(&wide, &[6], device).await?;
    let mut expected = wide;
    expected.sort();
    assert_eq!(
        sorting::sort_values(&x, -1, Sort::default())
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<i64>()?,
        expected
    );
    macro_rules! small {
        ($ty:ty,$values:expr) => {{
            let values: $ty = $values;
            let x = Tensor::from_slice_on(&values, &[values.len()], device).await?;
            let mut expected = values;
            expected.sort();
            assert_eq!(
                sorting::sort_values(&x, -1, Sort::default())
                    .await?
                    .to_le_bytes()
                    .await?,
                Tensor::from_slice(&expected, &[expected.len()])?.to_le_bytes().await?
            );
        }};
    }
    small!([u8; 5], [255, 1, 0, 128, 1]);
    small!([u16; 5], [u16::MAX, 1, 0, 32768, 1]);
    // Total order and exact payload movement, including both signs of NaNs and zero.
    let bits = [
        0x7fc12345u32,
        0x80000000,
        0,
        0xff800000,
        0x7f800000,
        0xffc12345,
        0x7f800001,
        0xff800001,
        1,
        0x80000001,
        0,
    ];
    let mut values = bits.map(f32::from_bits);
    let x = Tensor::from_slice_on(&values, &[values.len()], device).await?;
    values.sort_by(f32::total_cmp);
    assert_eq!(
        sorting::sort_values(&x, -1, Sort::default())
            .await?
            .to_le_bytes()
            .await?,
        values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()
    );
    let mut values = [
        -0f64,
        0.,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::from_bits(0xfff8000000001234),
        f64::from_bits(0x7ff0000000000001),
        f64::from_bits(1),
    ];
    let x = Tensor::from_slice_on(&values, &[values.len()], device).await?;
    values.sort_by(f64::total_cmp);
    assert_eq!(
        sorting::sort_values(&x, -1, Sort::default())
            .await?
            .to_le_bytes()
            .await?,
        values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()
    );
    for half in [true, false] {
        let ordered = if half {
            [0xfe11u16, 0xfc00, 0xc280, 0x8001, 0x8000, 0, 1, 0x4280, 0x7c00, 0x7e11]
        } else {
            [0xffd1u16, 0xff80, 0xc050, 0x8001, 0x8000, 0, 1, 0x4050, 0x7f80, 0x7fd1]
        };
        let mut values = ordered;
        values.reverse();
        let x = if half {
            Tensor::from_slice_on(&values.map(F16::from_bits), &[10], device).await?
        } else {
            Tensor::from_slice_on(&values.map(BF16::from_bits), &[10], device).await?
        };
        assert_eq!(
            sorting::sort_values(&x, -1, Sort::default())
                .await?
                .to_le_bytes()
                .await?,
            ordered.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()
        );
    }
    device.synchronize().await
}
#[clumsy_compute_macros::test]
async fn cpu_row_sorting() -> Result<()> {
    contract(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA data/indexing images"]
async fn cuda_row_sorting() -> Result<()> {
    contract(&clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt CUDA data images"]
async fn cuda_float_row_sorting() -> Result<()> {
    float_row_sorting(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP data image in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_float_row_sorting() -> Result<()> {
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(
        &std::env::var("CLUMSY_TEST_KERNEL_IMAGES").unwrap(),
    ))?;
    float_row_sorting(Device::hip_with_images(0, images)?).await
}
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn float_row_sorting(device: Device) -> Result<()> {
    macro_rules! dtype {
        ($ty:ty,$bits:expr) => {{
            let pattern = $bits.map(<$ty>::from_bits);
            for cols in [1, 2, 17, 128, 255, 512, 1024, 1025, 4095, 4096, 4097] {
                let rows = 3;
                let values = (0..rows * cols)
                    .map(|i| pattern[(i * 7 + i / cols) % pattern.len()])
                    .collect::<Vec<_>>();
                let mut backing = vec![pattern[0]; 2];
                backing.extend_from_slice(&values);
                backing.push(pattern[0]);
                let input = Tensor::from_slice_on(&backing, &[backing.len()], &device)
                    .await?
                    .view(DynLayout::contiguous(&[rows, cols])?, 2)?;
                let before = input.to_le_bytes().await?;
                for order in [SortOrder::Asc, SortOrder::Desc] {
                    for stability in [SortStability::Stable, SortStability::Unstable] {
                        let options = Sort { order, stability };
                        let mut expected = Vec::new();
                        let mut sorted = Vec::new();
                        for row in values.chunks(cols) {
                            let mut indices = (0..cols as u32).collect::<Vec<_>>();
                            indices.sort_by(|&a, &b| {
                                if order == SortOrder::Asc {
                                    row[a as usize].total_cmp(&row[b as usize])
                                } else {
                                    row[b as usize].total_cmp(&row[a as usize])
                                }
                            });
                            sorted.extend(indices.iter().flat_map(|&i| row[i as usize].to_le_bytes()));
                            expected.extend(indices);
                        }
                        let actual = ids(&sorting::argsort(&input, -1, options).await?).await?;
                        if stability == SortStability::Stable {
                            assert_eq!(actual, expected, "indices {cols} {options:?}");
                        }
                        for (row, got) in values.chunks(cols).zip(actual.chunks(cols)) {
                            let mut permutation = got.to_vec();
                            permutation.sort_unstable();
                            assert_eq!(permutation, (0..cols as u32).collect::<Vec<_>>());
                            for pair in got.windows(2) {
                                let cmp = row[pair[0] as usize].total_cmp(&row[pair[1] as usize]);
                                assert!(if order == SortOrder::Asc {
                                    cmp.is_le()
                                } else {
                                    cmp.is_ge()
                                });
                            }
                        }
                        assert_eq!(
                            sorting::sort_values(&input, -1, options).await?.to_le_bytes().await?,
                            sorted,
                            "keys {cols} {options:?}"
                        );
                    }
                }
                assert_eq!(input.to_le_bytes().await?, before);
            }
        }};
    }
    // Include both padding extrema, NaN signs/payloads, subnormals, zeros and ties.
    dtype!(
        f32,
        [
            u32::MAX,
            0x7fffffff,
            0x7fc12345,
            0x80000000,
            0,
            0xff800000,
            0x7f800000,
            0xffc12345,
            0x7f800001,
            0xff800001,
            1,
            0x80000001,
            0,
            0x7fc12345
        ]
    );
    dtype!(
        f64,
        [
            u64::MAX,
            0x7fffffffffffffff,
            0x7ff8000000001234,
            1 << 63,
            0,
            0xfff0000000000000,
            0x7ff0000000000000,
            0xfff8000000001234,
            0x7ff0000000000001,
            0xfff0000000000001,
            1,
            (1 << 63) | 1,
            0
        ]
    );
    empty(&device).await?;
    device.synchronize().await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt HIP data/indexing images"]
async fn hip_row_sorting() -> Result<()> {
    contract(&clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?).await
}

async fn empty(device: &Device) -> Result<()> {
    for (shape, strides) in [
        (vec![2, 0], vec![usize::MAX, 1]),
        (vec![0, 7], vec![usize::MAX, usize::MAX]),
        (vec![0, 4097], vec![usize::MAX, usize::MAX]),
        (vec![0], vec![usize::MAX]),
    ] {
        let x = Tensor::from_slice_on::<f32>(&[], &shape, device)
            .await?
            .view(DynLayout::strided(&shape, &strides)?, 0)?;
        for options in [
            Sort::default(),
            Sort {
                order: SortOrder::Desc,
                stability: SortStability::Unstable,
            },
        ] {
            let (keys, index) = sorting::sort(&x, -1, options).await?;
            assert_eq!(keys.numel(), 0);
            assert_eq!(index.numel(), 0);
            assert_eq!(index.dtype(), DType::U32);
            assert_eq!(
                sorting::sort_values(&x, -1, options)
                    .await?
                    .layout()
                    .dims()
                    .collect::<Vec<_>>(),
                shape
            );
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn invalid_requests_and_empty_sorting() -> Result<()> {
    empty(&Device::Cpu).await?;
    let scalar = Tensor::from_slice(&[1f32], &[])?;
    assert!(sorting::argsort(&scalar, -1, Sort::default()).await.is_err());
    assert!(sorting::sort(&scalar, -1, Sort::default()).await.is_err());
    let x = Tensor::from_slice(&[1u64, 2], &[2])?;
    assert!(sorting::sort_values(&x, -1, Sort::default()).await.is_err());
    let zero = Tensor::from_slice::<u64>(&[], &[0])?;
    assert!(sorting::argsort(&zero, -1, Sort::default()).await.is_err());
    let value = Tensor::from_slice(&[1f32], &[1])?;
    let huge = value.view(DynLayout::strided(&[u32::MAX as usize + 1], &[0])?, 0)?;
    assert!(sorting::argsort(&huge, -1, Sort::default()).await.is_err());
    assert!(sorting::sort_values(&huge, -1, Sort::default()).await.is_err());
    let encoded =
        clumsy_tensor::quantized::with_fp8_scale(&Tensor::from_slice(&[clumsy_tensor::F8E4M3FN::ONE; 32], &[32])?, 1.)
            .await?;
    assert!(sorting::sort_values(&encoded, -1, Sort::default()).await.is_err());
    {
        let tracked = value.with_grad()?;
        assert!(!sorting::argsort(&tracked, -1, Sort::default()).await?.requires_grad());
        assert!(
            backward(
                &sorting::sort_values(&tracked, -1, Sort::default()).await?,
                None,
                BackwardMode::Detached
            )
            .await?
            .get(&tracked)
            .unwrap()
            .is_some()
        );
        assert!(
            backward(
                &sorting::sort(&tracked, -1, Sort::default()).await?.0,
                None,
                BackwardMode::Detached
            )
            .await?
            .get(&tracked)
            .unwrap()
            .is_some()
        );
        assert!(
            !clumsy_tensor::no_grad(async { sorting::sort_values(&tracked, -1, Sort::default()).await })
                .await?
                .requires_grad()
        );
    }
    assert!(
        clumsy_tensor::capture::with_capture(async { sorting::sort_values(&value, -1, Sort::default()).await })
            .await
            .is_err()
    );
    Ok(())
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native owners, deliberately without kernel images"]
async fn empty_row_sorting_needs_no_images() -> Result<()> {
    for device in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        empty(&device).await?;
    }
    Ok(())
}
