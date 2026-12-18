//! Public native indexing, validation and cross-family integration.
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::autograd::{backward, BackwardMode};
use super::*;
use clumsy_tensor::operation::{
    creation,
    shape,
};
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};

async fn strided(dtype: DType, data: &[f64], shape: &[usize], device: &Device) -> Result<Tensor> {
    let mut backing = vec![99.; data.len() * 2 + 1];
    for (i, &value) in data.iter().enumerate() {
        backing[1 + 2 * i] = value;
    }
    let strides = DynLayout::contiguous(shape)?
        .strides()
        .map(|s| 2 * s)
        .collect::<Vec<_>>();
    make(dtype, &backing, &[backing.len()], device)
        .await?
        .view(DynLayout::strided(shape, &strides)?, 1)
}
pub(super) async fn forward_terminal(device: &Device, dtype: DType) -> Result<()> {
    for idtype in [DType::U8, DType::U16, DType::U32, DType::I64] {
        let max = match idtype {
            DType::U8 => u8::MAX as i64,
            DType::U16 => u16::MAX as i64,
            DType::U32 => u32::MAX as i64,
            _ => i64::MAX,
        };
        let vector = index_values(idtype, &[2, 0, 2, max], &[4], device).await?;
        let matrix = index_values(idtype, &[2, 0, 2, max, 1, 1, max, 0], &[2, 4], device).await?;
        let x = strided(dtype, &[1., 2., 3., 4., 5., 6.], &[2, 3], device)
            .await?
            .with_grad()?;
        let source = strided(dtype, &[10., 20., 30., 40., 50., 60., 70., 80.], &[2, 4], device)
            .await?
            .with_grad()?;
        let before = [
            to_le_bytes(&x).await?,
            to_le_bytes(&source).await?,
            to_le_bytes(&vector).await?,
            to_le_bytes(&matrix).await?,
        ];
        let read_seed = strided(dtype, &[1., 2., 3., 4., 5., 6., 7., 8.], &[2, 4], device).await?;
        for (y, want, gradient) in [
            (
                x.index_select(&vector, 1).await?,
                vec![3., 1., 3., 0., 6., 4., 6., 0.],
                vec![2., 0., 4., 6., 0., 12.],
            ),
            (
                x.gather(&matrix, 1).await?,
                vec![3., 1., 3., 0., 5., 5., 0., 4.],
                vec![2., 0., 4., 8., 11., 0.],
            ),
        ] {
            close(&values(&y).await?, &want, 0.);
            assert!(!y.shares_storage(&x));
            close(
                &values(backward(&y, Some(&read_seed), BackwardMode::Detached).await?.get(&x)?.unwrap()).await?,
                &gradient,
                0.,
            );
            parity(
                backward(&y, Some(&read_seed), BackwardMode::Recorded).await?.get(&x)?.unwrap(),
                backward(&y, Some(&read_seed), BackwardMode::Detached).await?.get(&x)?.unwrap(),
            )
            .await?;
        }
        let seed = strided(dtype, &[1., 2., 3., 4., 5., 6.], &[2, 3], device).await?;
        for (y, want, ds, db) in [
            (
                x.scatter(&matrix, &source, 1).await?,
                vec![20., 2., 30., 80., 60., 6.],
                vec![0., 1., 3., 0., 0., 5., 0., 4.],
                vec![0., 2., 0., 0., 0., 6.],
            ),
            (
                x.scatter_add(&matrix, &source, 1).await?,
                vec![21., 2., 43., 84., 115., 6.],
                vec![3., 1., 3., 0., 5., 5., 0., 4.],
                vec![1., 2., 3., 4., 5., 6.],
            ),
            (
                x.index_add(&vector, &source, 1).await?,
                vec![21., 2., 43., 64., 5., 126.],
                vec![3., 1., 3., 0., 6., 4., 6., 0.],
                vec![1., 2., 3., 4., 5., 6.],
            ),
        ] {
            close(&values(&y).await?, &want, 0.);
            assert!(!y.shares_storage(&x));
            metadata(&y, &x);
            let gradients = backward(&y, Some(&seed), BackwardMode::Detached).await?;
            close(&values(gradients.get(&source)?.unwrap()).await?, &ds, 0.);
            close(&values(gradients.get(&x)?.unwrap()).await?, &db, 0.);
            let g = backward(&y, Some(&seed), BackwardMode::Recorded).await?;
            parity(g.get(&source)?.unwrap(), gradients.get(&source)?.unwrap()).await?;
            parity(g.get(&x)?.unwrap(), gradients.get(&x)?.unwrap()).await?;
        }
        assert_eq!(
            [
                to_le_bytes(&x).await?,
                to_le_bytes(&source).await?,
                to_le_bytes(&vector).await?,
                to_le_bytes(&matrix).await?
            ],
            before
        );
    }
    Ok(())
}
pub(super) async fn layouts_validation(device: &Device, dtype: DType) -> Result<()> {
    let shape = [2, 3, 4];
    let strides = [1, 8, 2];
    let backing = (0..25).map(|i| i as f64 - 7.).collect::<Vec<_>>();
    let logical = (0..24)
        .map(|i| {
            let c = coordinates(i, &shape);
            backing[1 + c.iter().zip(strides).map(|(a, b)| a * b).sum::<usize>()]
        })
        .collect::<Vec<_>>();
    for axis in 0..3 {
        let x = make(dtype, &backing, &[25], device)
            .await?
            .view(DynLayout::strided(&shape, &strides)?, 1)?
            .with_grad()?;
        let ids = Tensor::from_slice_on(
            &[
                99i64,
                shape[axis] as i64 - 1,
                99,
                0,
                99,
                shape[axis] as i64 - 1,
                99,
                i64::MAX,
                99,
            ],
            &[9],
            device,
        )
        .await?
        .view(DynLayout::strided(&[4], &[2])?, 1)?;
        let mut outshape = shape;
        outshape[axis] = 4;
        let count = outshape.iter().product::<usize>();
        let map = (0..count)
            .map(|i| {
                let mut c = coordinates(i, &outshape);
                let j = c[axis];
                if j == 3 {
                    return None;
                }
                c[axis] = if j == 1 { 0 } else { shape[axis] - 1 };
                Some((c[0] * 3 + c[1]) * 4 + c[2])
            })
            .collect::<Vec<_>>();
        let y = x.index_select(&ids, axis).await?;
        close(
            &values(&y).await?,
            &map.iter().map(|p| p.map_or(0., |i| logical[i])).collect::<Vec<_>>(),
            0.,
        );
        let updates = (0..count).map(|i| i as f64 + 1.).collect::<Vec<_>>();
        let source = strided(dtype, &updates, &outshape, device).await?.with_grad()?;
        let mut wanted = logical.clone();
        for (slot, value) in map.iter().zip(&updates) {
            if let Some(i) = slot {
                wanted[*i] += value;
            }
        }
        let y = x.index_add(&ids, &source, axis).await?;
        close(&values(&y).await?, &wanted, 0.);
        let seed = strided(dtype, &logical, &shape, device).await?;
        let gradients = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        close(
            &values(gradients.get(&source)?.unwrap()).await?,
            &map.iter().map(|p| p.map_or(0., |i| logical[i])).collect::<Vec<_>>(),
            0.,
        );
        parity(gradients.get(&x)?.unwrap(), &seed).await?;
    }
    let x = make(dtype, &[1., 2., 3., 4., 5., 6.], &[3, 2], device)
        .await?
        .with_grad()?;
    let ids = Tensor::from_slice_on(&[1u32, 0, 1, u32::MAX], &[2, 2], device).await?;
    let y = x.gather(&ids, 1).await?;
    let seed = make(dtype, &[f64::INFINITY, 1., 2., f64::NAN], &[2, 2], device).await?;
    let g = values(backward(&y, Some(&seed), BackwardMode::Detached).await?.get(&x)?.unwrap()).await?;
    assert_eq!(g[0], 1.);
    assert_eq!(g[1], f64::INFINITY);
    assert_eq!(g[3], 2.);
    for i in [2, 4, 5] {
        assert_eq!(g[i].to_bits(), 0);
    }
    for bad in [-1i64, 1i64 << 32] {
        let ids = Tensor::from_slice_on(&[bad], &[1], device).await?;
        invalid_index(x.index_select(&ids, 0).await.unwrap_err());
    }
    let bad = Tensor::from_slice_on(&[99i64, 1, 99, 3, 99, 0], &[6], device)
        .await?
        .view(DynLayout::strided(&[3], &[2])?, 1)?;
    let error = x.index_select(&bad, 0).await.unwrap_err();
    assert!(format!("{error:#}").contains("logical position 1"), "{error:#}");
    let ids = Tensor::from_slice_on(&[1u16], &[1], device).await?.broadcast_as(&[4])?;
    close(
        &values(&x.index_select(&ids, 0).await?).await?,
        &[3., 4., 3., 4., 3., 4., 3., 4.],
        0.,
    );
    let empty = make(dtype, &[], &[2, 0], device).await?.with_grad()?;
    let source = make(dtype, &[f64::NAN; 4], &[2, 2], device).await?.with_grad()?;
    let vector = Tensor::from_slice_on(&[u32::MAX; 2], &[2], device).await?;
    let matrix = Tensor::from_slice_on(&[u32::MAX; 4], &[2, 2], device).await?;
    for y in [
        empty.index_add(&vector, &source, 1).await?,
        empty.scatter_add(&matrix, &source, 1).await?,
        empty.scatter(&matrix, &source, 1).await?,
    ] {
        assert_eq!(y.numel(), 0);
        let g = backward(&y, None, BackwardMode::Detached).await?;
        assert_eq!(g.get(&empty)?.unwrap().numel(), 0);
        for v in values(g.get(&source)?.unwrap()).await? {
            assert_eq!(v.to_bits(), 0);
        }
    }
    let invalid = Tensor::from_slice_on(&[0u32, u32::MAX], &[2], device).await?;
    invalid_index(empty.index_add(&invalid, &source, 1).await.unwrap_err());
    let base = make(dtype, &[1., 2., 3., 4., 5., 6.], &[2, 3], device).await?;
    let ids = Tensor::from_slice_on::<u32>(&[], &[0], device).await?;
    parity(&base.index_add(&ids, &empty.detach(), 1).await?, &base).await?;
    let empty_ids = Tensor::from_slice_on::<u32>(&[], &[2, 0], device).await?;
    parity(&base.scatter(&empty_ids, &empty.detach(), 1).await?, &base).await?;
    parity(&base.scatter_add(&empty_ids, &empty.detach(), 1).await?, &base).await?;
    let oversized = make(dtype, &[], &[0, 2], device)
        .await?
        .view(DynLayout::contiguous(&[0, u32::MAX as usize + 1])?, 0)?;
    assert!(oversized.index_select(&ids, 0).await.is_err());
    assert!(x.index_select(&Tensor::from_slice(&[0u32], &[1])?, 0).await.is_err());
    Ok(())
}
pub(super) async fn admission(device: &Device, dtype: DType) -> Result<()> {
    macro_rules! rejected {
        ($T:ty,$value:expr) => {
            for n in [0, 2] {
                let x = Tensor::from_slice_on(&vec![$value as $T; n], &[n], device).await?;
                let ids = Tensor::from_slice_on(&vec![0u32; n], &[n], device).await?;
                assert!(x.index_select(&ids, 0).await.is_err());
                assert!(x.gather(&ids, 0).await.is_err());
                assert!(x.index_add(&ids, &x, 0).await.is_err());
                assert!(x.scatter(&ids, &x, 0).await.is_err());
                assert!(x.scatter_add(&ids, &x, 0).await.is_err());
            }
        };
    }
    rejected!(u8, 1);
    rejected!(u16, 1);
    rejected!(u32, 1);
    rejected!(i64, 1);
    for narrow in [DType::F16, DType::BF16] {
        for n in [0, 2] {
            let x = make(DType::F32, &vec![1.; n * 2], &[n, 2], device)
                .await?
                .to_dtype(narrow)
                .await?;
            let ids = Tensor::from_slice_on(&vec![0u32; n], &[n], device).await?;
            assert!(x.index_select(&ids, 0).await.is_err());
            assert!(x.index_add(&ids, &x, 0).await.is_err());
            assert_eq!(
                shape::gather_rows(&x, if n == 0 { &[] } else { &[1, 0, 1] }).await?.numel(),
                if n == 0 { 0 } else { 6 }
            );
            assert_eq!(shape::cat(&[&x, &x], 0).await?.numel(), n * 4);
            let tracked = x.with_grad()?;
            assert!(tracked.narrow(0, 0, n).is_err());
            assert!(shape::gather_rows(&tracked, &[]).await.is_err());
            assert!(shape::cat(&[&tracked, &tracked], 0).await.is_err());
        }
    }
    {
        for n in [0, 2] {
            let x = make(DType::F64, &vec![1.; n * 2], &[n, 2], device).await?;
            let ids = Tensor::from_slice_on(&vec![0u32; n], &[n], device).await?;
            assert!(x.index_select(&ids, 0).await.is_err());
            assert!(x.index_add(&ids, &x, 0).await.is_err());
            assert!(shape::cat(&[&x, &x], 0).await.is_err());
            assert!(shape::gather_rows(&x, &[]).await.is_err());
            assert!(x.narrow(0, 0, n)?.shares_storage(&x));
        }
    } else {
        let other = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
        let x = make(dtype, &[1., 2., 3., 4., 5., 6.], &[3, 2], device)
            .await?
            .with_grad()?;
        let mixed = x.detach().with_grad_dtype(other)?;
        for kind in 0..5 {
            assert!(mapped(kind, &mixed).await.is_err());
            let y = mapped(kind, &x).await?;
            let seed = make(
                dtype,
                &vec![1.; y.numel()],
                &y.layout().dims().collect::<Vec<_>>(),
                device,
            )
            .await?
            .with_grad_dtype(other)?;
            backward(&y, Some(&seed), BackwardMode::Detached).await?;
            unsupported_seed(
                clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await })
                    .await
                    .unwrap_err(),
            );
        }
        for y in [x.narrow(0, 3, 0)?, shape::gather_rows(&x, &[]).await?] {
            let seed = make(dtype, &[], &y.layout().dims().collect::<Vec<_>>(), device)
                .await?
                .with_grad_dtype(other)?;
            unsupported_seed(backward(&y, Some(&seed), BackwardMode::Recorded).await.unwrap_err());
        }
    }
    Ok(())
}
pub(super) async fn training_loss(device: &Device, dtype: DType) -> Result<()> {
    let x = make(dtype, &[0.; 3], &[3, 1], device).await?.with_grad()?;
    let v = make(dtype, &[0.5, -1.25, 2.], &[3, 1], device).await?.with_grad()?;
    let u = make(dtype, &[1.5, 0.25, -1.], &[3, 1], device).await?;
    let ids = Tensor::from_slice_on(&[1u32, 0, 1], &[3], device).await?;
    let selected = x.index_select(&ids, 0).await?;
    let weights = make(dtype, &[1., -1.], &[1, 2], device).await?;
    let logits = selected.matmul(&weights, None).await?;
    let normalized = clumsy_tensor::operation::normalization::layer_norm(
        &logits,
        &make(dtype, &[1., 1.], &[2], device).await?,
        &make(dtype, &[0., 0.], &[2], device).await?,
        1.,
    )
    .await?;
    // The accepted zero-key Philox vector starts with both discarded and kept lanes.
    let rng = clumsy_tensor::Rng::new(0);
    let (dropped, replay) = rng.dropout(&normalized, 0.5).await?;
    let c = (0..6)
        .map(|i| {
            if clumsy_compute::rng::block(replay.seed(), replay.stream(), i as u64 / 4)[i % 4] >= 1u32 << 31 {
                2.
            } else {
                0.
            }
        })
        .collect::<Vec<_>>();
    assert!(c.contains(&0.) && c.contains(&2.));
    close(
        &values(&replay.apply(&creation::ones_like(&normalized).await?).await?).await?,
        &c,
        0.,
    );
    let s = [c[0] + c[1], c[2] + c[3], c[4] + c[5]];
    let labels = Tensor::from_slice_on(&[1u32; 3], &[3], device).await?;
    let loss = cross_entropy(&dropped, &labels, -1, Reduction::Sum).await?;
    let expected_g = [s[1] / 2., (s[0] + s[2]) / 2., 0.];
    let diagonal = [s[1] * s[1] / 4., (s[0] * s[0] + s[2] * s[2]) / 4., 0.];
    let cubic = [-3. * s[1] / 2., -3. * (s[0] + s[2]) / 2., 0.];
    let g = grad_graph(&loss, &[&x]).await?.remove(0);
    let h = hvp_graph(&loss, &[&x], &[&v]).await?.remove(0);
    let third = vjp_graph(&[(&h, &u)], &[&x], ConstantOutputs::Allow).await?.remove(0);
    let history = vjp(&[(&h, &u)], &[&v], ConstantOutputs::Allow).await?.remove(0);
    let tol = if dtype == DType::F32 { 8e-5 } else { 2e-11 };
    close(&values(&loss).await?, &[3. * 2f64.ln()], tol);
    close(&values(&g).await?, &expected_g, tol);
    close(
        &values(backward(&loss, None, BackwardMode::Detached).await?.get(&x)?.unwrap()).await?,
        &expected_g,
        tol,
    );
    close(
        &values(&h).await?,
        &(0..3).map(|i| diagonal[i] * [0.5, -1.25, 2.][i]).collect::<Vec<_>>(),
        tol,
    );
    close(
        &values(&third).await?,
        &(0..3)
            .map(|i| cubic[i] * [0.5, -1.25, 2.][i] * [1.5, 0.25, -1.][i])
            .collect::<Vec<_>>(),
        tol,
    );
    close(
        &values(&history).await?,
        &(0..3).map(|i| diagonal[i] * [1.5, 0.25, -1.][i]).collect::<Vec<_>>(),
        tol,
    );
    assert_eq!(rng.position(), 1);
    metadata(&g, &x);
    metadata(&h, &x);
    metadata(&third, &x);
    metadata(&history, &v);
    println!(
        "INDEXING_TRAINING {dtype:?}: mask {c:?}, gradient {:?}, HVP {:?}, third {:?}, direction history {:?}",
        values(&g).await?,
        values(&h).await?,
        values(&third).await?,
        values(&history).await?
    );
    Ok(())
}
