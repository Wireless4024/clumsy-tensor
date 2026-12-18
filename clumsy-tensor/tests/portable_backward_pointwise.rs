use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    GradStore,
    Result,
    Tensor,
    TensorError,
};

async fn tensor(values: &[f64], dtype: DType, device: &Device) -> Result<Tensor> {
    match dtype {
        DType::BF16 => {
            Tensor::from_slice_on(
                &values.iter().map(|&v| BF16::from_f32(v as f32)).collect::<Vec<_>>(),
                &[values.len()],
                device,
            )
            .await
        }
        DType::F32 => {
            Tensor::from_slice_on(
                &values.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[values.len()],
                device,
            )
            .await
        }
        DType::F64 => Tensor::from_slice_on(values, &[values.len()], device).await,
        _ => unreachable!(),
    }
}

async fn transposed_view(
    values: &[f64],
    rows: usize,
    cols: usize,
    pitch: usize,
    origin: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let mut backing = vec![7.; origin + (cols - 1) * pitch + rows + 1];
    for r in 0..rows {
        for c in 0..cols {
            backing[origin + r + c * pitch] = values[r * cols + c];
        }
    }
    tensor(&backing, dtype, device)
        .await?
        .view(DynLayout::strided(&[rows, cols], &[1, pitch])?, origin)
}

async fn external_view(values: &[f64], dtype: DType, role: usize, device: &Device) -> Result<Tensor> {
    let strides = core::array::from_fn::<_, 7, _>(|axis| (role + 1) * 3usize.pow((6 - axis) as u32));
    let origin = role + 1;
    let mut backing = vec![19.; origin + strides.iter().sum::<usize>() + 2];
    for (index, &value) in values.iter().enumerate() {
        let offset = (0..7)
            .map(|axis| ((index >> (6 - axis)) & 1) * strides[axis])
            .sum::<usize>();
        backing[origin + offset] = value;
    }
    tensor(&backing, dtype, device)
        .await?
        .view(DynLayout::strided(&[2; 7], &strides)?, origin)
}

#[clumsy_compute_macros::test]
async fn multiplication_external_metadata_keeps_independent_views_and_destination_rounding() -> Result<()> {
    let device = Device::from_env()?;
    for (primal, left, right) in [
        (DType::F32, DType::F32, DType::F32),
        (DType::F64, DType::F64, DType::F64),
        (DType::BF16, DType::BF16, DType::BF16),
        (DType::BF16, DType::F32, DType::F32),
        (DType::BF16, DType::BF16, DType::F32),
    ] {
        let gtype = if primal == DType::BF16 && (left == DType::F32 || right == DType::F32) {
            DType::F32
        } else {
            primal
        };
        let xs = (0..128).map(|i| 0.5 + (i % 7) as f64 / 32.).collect::<Vec<_>>();
        let ys = (0..128).map(|i| 1. + (i % 11) as f64 / 128.).collect::<Vec<_>>();
        let seeds = (0..128)
            .map(|i| if i % 2 == 0 { 257. / 256. } else { -0.5 })
            .collect::<Vec<_>>();
        let x = external_view(&xs, primal, 0, &device).await?.with_grad_dtype(left)?;
        let y = external_view(&ys, primal, 1, &device).await?.with_grad_dtype(right)?;
        let seed = external_view(&seeds, gtype, 2, &device).await?;
        for other in [&x, &y] {
            let prepared = clumsy_kernels::binary::prepare(seed.layout(), other.layout())?;
            let descriptor =
                prepared.bind::<f32, f32, f32>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
            assert!(matches!(
                descriptor.entry(),
                clumsy_kernels::binary::BinaryEntry::Strided
            ));
        }
        let root = x.mul(&y).await?;
        let mut store = GradStore::new();
        let nan = external_view(&[f64::NAN; 128], gtype, 2, &device).await?;
        store.accumulate(&root, Some(&nan)).await?;
        store.reset();
        let mut expected = [vec![0.; 128], vec![0.; 128]];
        for pass in 0..2 {
            store.accumulate(&root, Some(&seed)).await?;
            for (which, leaf, other, dtype) in [(0, &x, &ys, left), (1, &y, &xs, right)] {
                for i in 0..128 {
                    let product = rounded(rounded(seeds[i], gtype) * rounded(other[i], primal), gtype);
                    let contribution = rounded(product, dtype);
                    expected[which][i] = if pass == 0 {
                        contribution
                    } else {
                        rounded(expected[which][i] + contribution, dtype)
                    };
                }
                assert_eq!(values(store.get(leaf)?.unwrap()).await?, expected[which]);
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn multiplication_transposed_tiles_keep_independent_origins_and_pitches() -> Result<()> {
    let device = Device::from_env()?;
    let compute_units = match device.as_ref() {
        clumsy_tensor::DeviceRef::Cpu => 1,
        #[cfg(feature = "cuda")]
        clumsy_tensor::DeviceRef::Cuda(device) => device.gpu().compute_unit_count as usize,
        #[cfg(feature = "hip")]
        clumsy_tensor::DeviceRef::Hip(device) => device.gpu().compute_unit_count as usize,
        _ => unreachable!("native multiplication fixture"),
    };
    let tile_cols = 32 * (4 * compute_units + 1) + 1;
    for (primal, left, right) in [
        (DType::F32, DType::F32, DType::F32),
        (DType::F64, DType::F64, DType::F64),
        (DType::BF16, DType::BF16, DType::BF16),
        (DType::BF16, DType::F32, DType::F32),
        (DType::BF16, DType::BF16, DType::F32),
        (DType::BF16, DType::F32, DType::BF16),
    ] {
        let gtype = if primal == DType::BF16 && (left == DType::F32 || right == DType::F32) {
            DType::F32
        } else {
            primal
        };
        for (rows, cols) in [(31, 65), (32, 32), (33, 65), (65, 33), (33, tile_cols)] {
            let n = rows * cols;
            let xs = (0..n).map(|i| 0.5 + (i % 7) as f64 / 32.).collect::<Vec<_>>();
            let ys = (0..n).map(|i| 1. + (i % 11) as f64 / 128.).collect::<Vec<_>>();
            let seeds = (0..n)
                .map(|i| {
                    if i % 2 == 0 {
                        257. / 256.
                    } else {
                        ((i % 13) as f64 - 6.) / 16.
                    }
                })
                .collect::<Vec<_>>();
            let x = transposed_view(&xs, rows, cols, rows + 3, rows + 4, primal, &device)
                .await?
                .with_grad_dtype(left)?;
            let y = transposed_view(&ys, rows, cols, rows + 7, 2 * rows + 17, primal, &device)
                .await?
                .with_grad_dtype(right)?;
            let seed = transposed_view(&seeds, rows, cols, rows + 11, 3 * rows + 38, gtype, &device).await?;
            let root = x.mul(&y).await?;
            let mut store = GradStore::new();
            let nan = transposed_view(&vec![f64::NAN; n], rows, cols, rows + 11, rows + 12, gtype, &device).await?;
            store.accumulate(&root, Some(&nan)).await?;
            let retained = [store.get(&x)?.unwrap().clone(), store.get(&y)?.unwrap().clone()];
            assert!(values(&retained[0]).await?.iter().all(|v| v.is_nan()));
            store.reset();
            let mut expected = [vec![0.; n], vec![0.; n]];
            for pass in 0..2 {
                store.accumulate(&root, Some(&seed)).await?;
                for (which, other, dtype) in [(0, &ys, left), (1, &xs, right)] {
                    for i in 0..n {
                        let product = rounded(rounded(seeds[i], gtype) * rounded(other[i], primal), gtype);
                        let contribution = rounded(product, dtype);
                        expected[which][i] = if pass == 0 {
                            contribution
                        } else {
                            rounded(expected[which][i] + contribution, dtype)
                        };
                    }
                    assert_eq!(
                        values(&retained[which]).await?,
                        expected[which],
                        "{primal:?}/{left:?}/{right:?}/{rows}/{cols}/{which}"
                    );
                }
            }
        }
    }
    Ok(())
}
async fn values(value: &Tensor) -> Result<Vec<f64>> {
    Ok(value
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
fn rounded(value: f64, dtype: DType) -> f64 {
    match dtype {
        DType::BF16 => f64::from(BF16::from_f32(value as f32).to_f32()),
        DType::F32 => f64::from(value as f32),
        _ => value,
    }
}

#[clumsy_compute_macros::test]
async fn multiplication_rounds_product_and_destination_before_add() -> Result<()> {
    let device = Device::from_env()?;
    // These cancellations distinguish separately rounded products from FMA,
    // contribution narrowing from final-only narrowing, and seed narrowing.
    for (primal, seed_type, destination, seed, other, old) in [
        (DType::F32, DType::F32, DType::F32, 4097., 4097., -16_785_408.),
        (
            DType::F64,
            DType::F64,
            DType::F64,
            134_217_729.,
            134_217_729.,
            -18_014_398_777_917_440.,
        ),
        (DType::BF16, DType::F32, DType::F32, 131_073., 129., -16_908_416.),
        (DType::BF16, DType::F32, DType::BF16, 131_073., 129., -16_908_288.),
        (
            DType::BF16,
            DType::F32,
            DType::BF16,
            257. / 256.,
            129. / 128.,
            -130. / 128.,
        ),
        (
            DType::BF16,
            DType::BF16,
            DType::BF16,
            129. / 128.,
            129. / 128.,
            -130. / 128.,
        ),
    ] {
        let x = tensor(&[1.; 17], primal, &device).await?.with_grad_dtype(destination)?;
        let y = tensor(&[other; 17], primal, &device)
            .await?
            .with_grad_dtype(seed_type)?;
        let root = x.mul(&y).await?;
        let mut store = GradStore::new();
        store
            .accumulate(&x, Some(&tensor(&[old; 17], destination, &device).await?))
            .await?;
        let retained = store.get(&x)?.unwrap().clone();
        store
            .accumulate(&root, Some(&tensor(&[seed; 17], seed_type, &device).await?))
            .await?;
        assert_eq!(
            values(&retained).await?,
            [0.; 17],
            "{primal:?}/{seed_type:?}/{destination:?}"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn multiplication_views_requested_edges_and_repeated_leaf_keep_order() -> Result<()> {
    let device = Device::from_env()?;
    for (primal, left, right) in [
        (DType::F32, DType::F32, DType::F32),
        (DType::F64, DType::F64, DType::F64),
        (DType::BF16, DType::BF16, DType::BF16),
        (DType::BF16, DType::F32, DType::F32),
        (DType::BF16, DType::BF16, DType::F32),
        (DType::BF16, DType::F32, DType::BF16),
    ] {
        for n in [0, 1, 17, 257] {
            let seed_type = if primal == DType::BF16 && (left == DType::F32 || right == DType::F32) {
                DType::F32
            } else {
                primal
            };
            let a = rounded(1.007_812_5, primal);
            let b = rounded(0.503_906_25, primal);
            let make = async |v: f64, dtype| {
                tensor(&vec![v; (n + 1) * 3], dtype, &device)
                    .await?
                    .reshape(&[n + 1, 3])?
                    .narrow(0, 1, n)?
                    .permute(&[1, 0])
            };
            let x0 = make(a, primal).await?;
            let y0 = make(b, primal).await?;
            for requested in 1..=3 {
                let x = if requested & 1 != 0 {
                    x0.with_grad_dtype(left)?
                } else {
                    x0.clone()
                };
                let y = if requested & 2 != 0 {
                    y0.with_grad_dtype(right)?
                } else {
                    y0.clone()
                };
                let root = x.mul(&y).await?;
                // Only requested parents contribute to the incoming dtype.
                let gtype = if primal == DType::BF16
                    && ((requested & 1 != 0 && left == DType::F32) || (requested & 2 != 0 && right == DType::F32))
                {
                    DType::F32
                } else {
                    primal
                };
                let mut store = GradStore::new();
                let mut expected = [0.; 2];
                for g in [-1., 1.000_013_6, -0.007_812_5] {
                    store.accumulate(&root, Some(&make(g, gtype).await?)).await?;
                    for (i, leaf, other, dtype) in [(0, &x, b, left), (1, &y, a, right)] {
                        if !leaf.requires_grad() {
                            assert!(store.get(leaf)?.is_none());
                            continue;
                        }
                        let contribution = rounded(rounded(rounded(g, gtype) * other, gtype), dtype);
                        expected[i] = rounded(expected[i] + contribution, dtype);
                        assert_eq!(values(store.get(leaf)?.unwrap()).await?, vec![expected[i]; 3 * n]);
                    }
                }
            }
            let x = x0.with_grad_dtype(seed_type)?;
            let root = x.mul(&x).await?;
            let mut store = GradStore::new();
            store.accumulate(&x, Some(&make(-1., seed_type).await?)).await?;
            let g = rounded(0.503_906_25, seed_type);
            store.accumulate(&root, Some(&make(g, seed_type).await?)).await?;
            let contribution = rounded(g * a, seed_type);
            let expected = rounded(rounded(-1. + contribution, seed_type) + contribution, seed_type);
            assert_eq!(values(store.get(&x)?.unwrap()).await?, vec![expected; 3 * n]);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn multiplication_reuse_keeps_alias_and_overwrite_contracts() -> Result<()> {
    let device = Device::from_env()?;
    for dtype in [DType::BF16, DType::F32, DType::F64] {
        let x = tensor(&[1.; 17], dtype, &device).await?.with_grad_dtype(dtype)?;
        let y = tensor(&[2.; 17], dtype, &device).await?;
        let root = x.mul(&y).await?;
        let mut store = backward(&root, None, BackwardMode::Detached).await?;
        let alias = store.get(&x)?.unwrap().clone();
        store.reset();
        store.accumulate(&root, Some(&alias)).await?;
        assert_eq!(values(&alias).await?, [4.; 17]);
        store.accumulate(&root, Some(&alias)).await?;
        assert_eq!(values(&alias).await?, [12.; 17]);
        let saved_view = alias.reshape(&[17])?;
        let aliased = x.mul(&saved_view).await?;
        let error = store.accumulate(&aliased, None).await.unwrap_err();
        assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::AliasedMutation));
        assert_eq!(values(&alias).await?, [12.; 17]);
        store.reset();
        store
            .accumulate(&root, Some(&tensor(&[f64::NAN; 17], dtype, &device).await?))
            .await?;
        assert!(values(&alias).await?.iter().all(|v| v.is_nan()));
        store.reset();
        store
            .accumulate(&root, Some(&tensor(&[-0.; 17], dtype, &device).await?))
            .await?;
        assert!(values(&alias).await?.iter().all(|v| v.to_bits() == (-0f64).to_bits()));
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn multiplication_recorded_and_broadcast_paths_keep_dependencies() -> Result<()> {
    let device = Device::from_env()?;
    for dtype in [DType::F32, DType::F64] {
        let x = tensor(&[3.; 17], dtype, &device).await?.with_grad()?;
        let seed = tensor(&[1.; 17], dtype, &device).await?;
        let first = backward(&x.mul(&x).await?, Some(&seed), BackwardMode::Recorded).await?;
        let dx = first.get(&x)?.unwrap();
        assert_eq!(values(dx).await?, [6.; 17]);
        let second = backward(dx, Some(&seed), BackwardMode::Detached).await?;
        assert_eq!(values(second.get(&x)?.unwrap()).await?, [2.; 17]);
        let a = tensor(&[2.; 3], dtype, &device).await?.reshape(&[3, 1])?.with_grad()?;
        let b = tensor(&[0.5, 1., 1.5, 2., 2.5], dtype, &device)
            .await?
            .reshape(&[1, 5])?
            .with_grad()?;
        let gradients = backward(&a.mul(&b).await?, None, BackwardMode::Detached).await?;
        assert_eq!(values(gradients.get(&a)?.unwrap()).await?, [7.5; 3]);
        assert_eq!(values(gradients.get(&b)?.unwrap()).await?, [6.; 5]);
    }
    Ok(())
}
