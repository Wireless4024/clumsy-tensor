use clumsy_compute::ops::Policy;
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
                &values.iter().map(|&x| BF16::from_f32(x as f32)).collect::<Vec<_>>(),
                &[values.len()],
                device,
            )
            .await
        }
        DType::F32 => {
            Tensor::from_slice_on(
                &values.iter().map(|&x| x as f32).collect::<Vec<_>>(),
                &[values.len()],
                device,
            )
            .await
        }
        DType::F64 => Tensor::from_slice_on(values, &[values.len()], device).await,
        _ => unreachable!(),
    }
}
async fn view(value: f64, dtype: DType, step: usize, origin: usize, device: &Device) -> Result<Tensor> {
    let mut backing = vec![13.; origin + 17 * step];
    for i in 0..17 {
        backing[origin + i * step] = value;
    }
    tensor(&backing, dtype, device)
        .await?
        .view(DynLayout::strided(&[17], &[step])?, origin)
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
async fn division_external_metadata_keeps_three_independent_views() -> Result<()> {
    let device = Device::from_env()?;
    for (primal, seed_type, destination) in [
        (DType::F32, DType::F32, DType::F32),
        (DType::F64, DType::F64, DType::F64),
        (DType::BF16, DType::BF16, DType::BF16),
        (DType::BF16, DType::F32, DType::F32),
        (DType::BF16, DType::F32, DType::BF16),
    ] {
        let xs = (0..128).map(|i| (1 + i % 7) as f64 / 2.).collect::<Vec<_>>();
        let ys = (0..128).map(|i| 2f64.powi(i % 5 - 2)).collect::<Vec<_>>();
        let seeds = (0..128).map(|i| (1 + i % 3) as f64 / 4.).collect::<Vec<_>>();
        let lhs = external_view(&xs, primal, 0, &device)
            .await?
            .with_grad_dtype(seed_type)?;
        let rhs = external_view(&ys, primal, 1, &device)
            .await?
            .with_grad_dtype(destination)?;
        let seed = external_view(&seeds, seed_type, 2, &device).await?;
        let mut words = vec![2u64; 7];
        for input in [&seed, &lhs, &rhs] {
            words.extend((0..7).map(|axis| input.layout().stride(axis) as u64));
        }
        assert!(clumsy_compute::element::packet::Axes::<6>::try_prepared::<3>(&words, 7, 128).is_none());
        let root = lhs.div(&rhs).await?;
        let mut store = GradStore::new();
        store
            .accumulate(
                &root,
                Some(&external_view(&[f64::NAN; 128], seed_type, 2, &device).await?),
            )
            .await?;
        store.reset();
        for count in [1., 2.] {
            store.accumulate(&root, Some(&seed)).await?;
            // Dyadic values make this independent squared-denominator oracle
            // exact; the separate range witnesses prohibit that worker rewrite.
            let expected = (0..128)
                .map(|i| -count * xs[i] * seeds[i] / (ys[i] * ys[i]))
                .collect::<Vec<_>>();
            assert_eq!(values(store.get(&rhs)?.unwrap()).await?, expected);
        }
    }
    Ok(())
}
fn round(value: f64, dtype: DType) -> f64 {
    match dtype {
        DType::BF16 => f64::from(BF16::from_f32(value as f32).to_f32()),
        DType::F32 => f64::from(value as f32),
        DType::F64 => value,
        _ => unreachable!(),
    }
}
fn exact(actual: &[f64], expected: f64) {
    assert_eq!(actual.len(), 17);
    for &a in actual {
        assert!(
            a.is_nan() && expected.is_nan() || a.to_bits() == expected.to_bits(),
            "{a:?} != {expected:?}"
        );
    }
}

#[clumsy_compute_macros::test]
async fn division_requested_destinations_keep_origins_reuse_and_zero_signs() -> Result<()> {
    let device = Device::from_env()?;
    for (primal, left, right) in [
        (DType::F32, DType::F32, DType::F32),
        (DType::F64, DType::F64, DType::F64),
        (DType::BF16, DType::F32, DType::F32),
        (DType::BF16, DType::BF16, DType::F32),
        (DType::BF16, DType::F32, DType::BF16),
        (DType::BF16, DType::BF16, DType::BF16),
    ] {
        for requested in 1..=3 {
            let a = view(4., primal, 2, 1, &device).await?;
            let b = view(2., primal, 3, 2, &device).await?;
            let a = if requested & 1 != 0 {
                a.with_grad_dtype(left)?
            } else {
                a
            };
            let b = if requested & 2 != 0 {
                b.with_grad_dtype(right)?
            } else {
                b
            };
            let gtype = if primal == DType::BF16
                && ((requested & 1 != 0 && left == DType::F32) || (requested & 2 != 0 && right == DType::F32))
            {
                DType::F32
            } else {
                primal
            };
            let root = a.div(&b).await?;
            let mut store = GradStore::new();
            store
                .accumulate(&root, Some(&view(f64::NAN, gtype, 4, 3, &device).await?))
                .await?;
            let aliases = [store.get(&a)?.cloned(), store.get(&b)?.cloned()];
            for seed in [-0., 1.75] {
                store.reset();
                let grad = view(seed, gtype, 4, 3, &device).await?;
                for pass in 0..2 {
                    store.accumulate(&root, Some(&grad)).await?;
                    for (i, leaf, dtype) in [(0, &a, left), (1, &b, right)] {
                        if !leaf.requires_grad() {
                            assert!(store.get(leaf)?.is_none());
                            continue;
                        }
                        // With a=4, b=2, the ordered quotients are 2 then 1.
                        // A first contribution is copied, never added to zero.
                        let contribution = round(if i == 0 { seed / 2. } else { -seed }, dtype);
                        let expected = if pass == 0 {
                            contribution
                        } else {
                            round(contribution + contribution, dtype)
                        };
                        assert_eq!(store.get(leaf)?.unwrap().dtype(), dtype);
                        exact(&values(store.get(leaf)?.unwrap()).await?, expected);
                        exact(&values(aliases[i].as_ref().unwrap()).await?, expected);
                    }
                }
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn division_repeated_leaf_keeps_ordered_publication() -> Result<()> {
    let device = Device::from_env()?;
    for (primal, grad, precision) in [
        (DType::F32, DType::F32, 24),
        (DType::F64, DType::F64, 53),
        (DType::BF16, DType::F32, 24),
        (DType::BF16, DType::BF16, 8),
    ] {
        let x = view(1., primal, 3, 2, &device).await?.with_grad_dtype(grad)?;
        let root = x.div(&x).await?;
        let mut store = GradStore::new();
        store
            .accumulate(&x, Some(&tensor(&[1.; 17], grad, &device).await?))
            .await?;
        store
            .accumulate(&root, Some(&view(2f64.powi(precision), grad, 2, 1, &device).await?))
            .await?;
        // (1 + 2^p) - 2^p rounds to 0; reversed or precombined publication gives 1.
        exact(&values(store.get(&x)?.unwrap()).await?, 0.);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn division_seed_snapshots_saved_aliases_and_fallbacks_remain_valid() -> Result<()> {
    let device = Device::from_env()?;
    for dtype in [DType::F32, DType::F64] {
        let x = tensor(&[4.; 17], dtype, &device).await?.with_grad()?;
        let y = tensor(&[2.; 17], dtype, &device).await?;
        let root = x.div(&y).await?;
        let mut store = backward(&root, None, BackwardMode::Detached).await?;
        let alias = store.get(&x)?.unwrap().clone();
        store.reset();
        store.accumulate(&root, Some(&alias)).await?;
        exact(&values(&alias).await?, 0.25);
        store.accumulate(&root, Some(&alias)).await?;
        exact(&values(&alias).await?, 0.375);
        let saved = alias.reshape(&[17])?;
        let error = store.accumulate(&x.div(&saved).await?, None).await.unwrap_err();
        assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::AliasedMutation));
        exact(&values(&alias).await?, 0.375);

        let y = y.with_grad()?;
        let seed = tensor(&[3.; 17], dtype, &device).await?.with_grad()?;
        let first = backward(&x.div(&y).await?, Some(&seed), BackwardMode::Recorded).await?;
        let dx = first.get(&x)?.unwrap();
        exact(&values(dx).await?, 1.5);
        let second = backward(dx, None, BackwardMode::Detached).await?;
        exact(&values(second.get(&y)?.unwrap()).await?, -0.75);
        exact(&values(second.get(&seed)?.unwrap()).await?, 0.5);

        let a = tensor(&[2.; 3], dtype, &device).await?.reshape(&[3, 1])?.with_grad()?;
        let b = tensor(&[0.5, 1., 2., 4., 8.], dtype, &device)
            .await?
            .reshape(&[1, 5])?
            .with_grad()?;
        let gradients = backward(&a.div(&b).await?, None, BackwardMode::Detached).await?;
        assert_eq!(values(gradients.get(&a)?.unwrap()).await?, [3.875; 3]);
        assert_eq!(
            values(gradients.get(&b)?.unwrap()).await?,
            [-24., -6., -1.5, -0.375, -0.09375]
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn division_approximate_forward_keeps_full_destination_derivatives() -> Result<()> {
    let device = Device::from_env()?;
    let a = tensor(&[f64::from(f32::MAX); 17], DType::F32, &device)
        .await?
        .with_grad()?;
    let b = tensor(&[f64::from(f32::MAX); 17], DType::F32, &device)
        .await?
        .with_grad()?;
    let root = a.div_custom(&b, Policy::Approx).await?;
    let mut store = GradStore::new();
    store
        .accumulate(&root, Some(&tensor(&[f64::NAN; 17], DType::F32, &device).await?))
        .await?;
    store.reset();
    store
        .accumulate(&root, Some(&tensor(&[1.; 17], DType::F32, &device).await?))
        .await?;
    exact(&values(store.get(&a)?.unwrap()).await?, f64::from(1f32 / f32::MAX));
    exact(&values(store.get(&b)?.unwrap()).await?, f64::from(-(1f32 / f32::MAX)));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn division_rhs_preserves_quotient_range_product_rounding_and_narrow_boundary() -> Result<()> {
    let device = Device::from_env()?;
    // Each witness separates a former materialization boundary from a tempting
    // rewrite: denominator square, moved seed, fused subtraction, or late cast.
    for (primal, seed_type, destination, a, b, seed, contribution, old, accumulated) in [
        (
            DType::F32,
            DType::F32,
            DType::F32,
            2f64.powi(64),
            2f64.powi(64),
            1.,
            -2f64.powi(-64),
            0.,
            -2f64.powi(-64),
        ),
        (
            DType::F64,
            DType::F64,
            DType::F64,
            2f64.powi(512),
            2f64.powi(512),
            1.,
            -2f64.powi(-512),
            0.,
            -2f64.powi(-512),
        ),
        (
            DType::F32,
            DType::F32,
            DType::F32,
            2f64.powi(-60),
            2f64.powi(60),
            2f64.powi(120),
            -0.,
            0.,
            0.,
        ),
        (
            DType::F64,
            DType::F64,
            DType::F64,
            2f64.powi(-500),
            2f64.powi(500),
            2f64.powi(1000),
            -0.,
            0.,
            0.,
        ),
        (
            DType::F32,
            DType::F32,
            DType::F32,
            2f64.powi(120),
            2f64.powi(-20),
            2f64.powi(-120),
            f64::NEG_INFINITY,
            0.,
            f64::NEG_INFINITY,
        ),
        (
            DType::F64,
            DType::F64,
            DType::F64,
            2f64.powi(1000),
            2f64.powi(-100),
            2f64.powi(-1000),
            f64::NEG_INFINITY,
            0.,
            f64::NEG_INFINITY,
        ),
        (
            DType::BF16,
            DType::BF16,
            DType::BF16,
            1.,
            3.,
            129.,
            -14.3125,
            0.,
            -14.3125,
        ),
        (
            DType::F32,
            DType::F32,
            DType::F32,
            4097.,
            1.,
            4097.,
            -16785408.,
            16785408.,
            0.,
        ),
        (
            DType::F64,
            DType::F64,
            DType::F64,
            134217729.,
            1.,
            134217729.,
            -18014398777917440.,
            18014398777917440.,
            0.,
        ),
        (
            DType::BF16,
            DType::F32,
            DType::F32,
            129.,
            1.,
            131073.,
            -16908416.,
            16908416.,
            0.,
        ),
        (
            DType::BF16,
            DType::F32,
            DType::BF16,
            129.,
            1.,
            131073.,
            -16908288.,
            16908288.,
            0.,
        ),
    ] {
        let lhs = view(a, primal, 2, 1, &device).await?.with_grad_dtype(seed_type)?;
        let rhs = view(b, primal, 3, 2, &device).await?.with_grad_dtype(destination)?;
        let grad = view(seed, seed_type, 4, 3, &device).await?;
        let root = lhs.div(&rhs).await?;
        let mut store = GradStore::new();
        store.accumulate(&root, Some(&grad)).await?;
        exact(&values(store.get(&rhs)?.unwrap()).await?, contribution);
        store.reset();
        store.accumulate(&root, Some(&grad)).await?;
        exact(&values(store.get(&rhs)?.unwrap()).await?, contribution);
        store.reset();
        store
            .accumulate(&rhs, Some(&tensor(&[old; 17], destination, &device).await?))
            .await?;
        store.accumulate(&root, Some(&grad)).await?;
        exact(&values(store.get(&rhs)?.unwrap()).await?, accumulated);
    }
    Ok(())
}
