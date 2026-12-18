use super::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::reduction;
use clumsy_tensor::{
    DType,
    DynLayout,
};

async fn reference(device: Device) -> Result<()> {
    let data = [-2.3f64, -0.4, 0.2, 1.7];
    for kind in 0..4 {
        finite_difference(&device, &[(&data, &[2, 2])], async |v| match kind {
            0 => v[0].erf().await,
            1 => v[0].normcdf().await,
            2 => v[0].elu(1.7f64).await,
            _ => v[0].affine(-2.3f64, 0.4f64).await,
        })
        .await?;
    }
    let a = [-2f64, 1., 4., 3., -1., 0.5];
    let b = [-0.4f64, 2., 1.5];
    for maximum in [false, true] {
        finite_difference(&device, &[(&a, &[2, 3]), (&b, &[3])], async |v| {
            if maximum {
                v[0].maximum(&v[1]).await
            } else {
                v[0].minimum(&v[1]).await
            }
        })
        .await?;
    }
    let mask = Tensor::from_slice(&[0u16, 256, 1, 0, 0, 2], &[2, 3])?;
    finite_difference(&device, &[(&a, &[2, 3]), (&b, &[3])], async |v| {
        mask.to_device(&v[0].device().to_owned())
            .await?
            .where_cond(&v[0], &v[1])
            .await
    })
    .await?;
    for maximum in [false, true] {
        finite_difference(&device, &[(&a, &[2, 3])], async |v| {
            if maximum {
                reduction::max_to_shape(&v[0], &[3]).await
            } else {
                reduction::min_to_shape(&v[0], &[3]).await
            }
        })
        .await?;
    }
    // Equal maxima/minima split across Tensor arguments regardless of tracking.
    // ATen masks only ordered losers; unordered operands receive the full gradient.
    let a = Tensor::from_slice_on(&[2f64, -0., f64::NAN, 3., f64::NAN, f64::INFINITY], &[6], &device)
        .await?
        .with_grad()?;
    let b = Tensor::from_slice_on(&[2f64, 0., 4., f64::NAN, f64::NAN, f64::INFINITY], &[6], &device)
        .await?
        .with_grad()?;
    for out in [a.maximum(&b).await?, a.minimum(&b).await?] {
        let g = backward(&out, None, BackwardMode::Detached).await?;
        close(
            &host(g.get(&a).unwrap().unwrap()).await?,
            &[0.5, 0.5, 1., 1., 1., 0.5],
            0.,
        );
        close(
            &host(g.get(&b).unwrap().unwrap()).await?,
            &[0.5, 0.5, 1., 1., 1., 0.5],
            0.,
        );
        let graph = backward(&out, None, BackwardMode::Recorded).await?;
        close(
            &host(graph.get(&a).unwrap().unwrap()).await?,
            &[0.5, 0.5, 1., 1., 1., 0.5],
            0.,
        );
        close(
            &host(graph.get(&b).unwrap().unwrap()).await?,
            &[0.5, 0.5, 1., 1., 1., 0.5],
            0.,
        );
    }
    let x = Tensor::from_slice_on(&[1f64, 3., 3., f64::NAN, f64::NAN, f64::NAN], &[2, 3], &device)
        .await?
        .with_grad()?;
    let g = backward(
        &reduction::max_to_shape(&x, &[2, 1]).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    close(
        &host(g.get(&x).unwrap().unwrap()).await?,
        &[0., 0.5, 0.5, f64::NAN, f64::NAN, f64::NAN],
        0.,
    );
    let x = Tensor::from_slice_on(&[1f64, 2., 3.], &[3], &device)
        .await?
        .with_grad()?;
    close(
        &host(
            backward(&x.maximum(&x).await?, None, BackwardMode::Detached)
                .await?
                .get(&x)
                .unwrap()
                .unwrap(),
        )
        .await?,
        &[1.; 3],
        0.,
    );
    // A masked nonfinite cotangent must not contaminate the inactive branch.
    let mask = Tensor::from_slice_on(&[1u32, 0, 1], &[3], &device).await?;
    let a = x.clone();
    let b = Tensor::from_slice_on(&[4f64, 5., 6.], &[3], &device)
        .await?
        .with_grad()?;
    let seed = Tensor::from_slice_on(&[f64::NAN, 2., 3.], &[3], &device).await?;
    let g = backward(&mask.where_cond(&a, &b).await?, Some(&seed), BackwardMode::Detached).await?;
    close(&host(g.get(&a).unwrap().unwrap()).await?, &[f64::NAN, 0., 3.], 0.);
    close(&host(g.get(&b).unwrap().unwrap()).await?, &[0., 2., 0.], 0.);
    // Both real cast directions preserve incoming cotangents in the leaf dtype.
    let edge = Tensor::from_slice_on(&[0f64, f64::NEG_INFINITY, f64::INFINITY, f64::NAN], &[4], &device)
        .await?
        .with_grad()?;
    close(
        &host(
            backward(&edge.elu(2f64).await?, None, BackwardMode::Detached)
                .await?
                .get(&edge)
                .unwrap()
                .unwrap(),
        )
        .await?,
        &[1., 0., 1., f64::NAN],
        0.,
    );
    close(
        &host(
            backward(&edge.erf().await?, None, BackwardMode::Detached)
                .await?
                .get(&edge)
                .unwrap()
                .unwrap(),
        )
        .await?,
        &[2. / core::f64::consts::PI.sqrt(), 0., 0., f64::NAN],
        1e-14,
    );
    close(
        &host(
            backward(&edge.normcdf().await?, None, BackwardMode::Detached)
                .await?
                .get(&edge)
                .unwrap()
                .unwrap(),
        )
        .await?,
        &[1. / (2. * core::f64::consts::PI).sqrt(), 0., 0., f64::NAN],
        1e-14,
    );
    for (from, to) in [(DType::F32, DType::F64), (DType::F64, DType::F32)] {
        let x = Tensor::from_slice_on(&[1f64, 2., 3., 4.], &[2, 2], &device)
            .await?
            .to_dtype(from)
            .await?
            .permute(&[1, 0])?
            .with_grad()?;
        let y = x.to_dtype(to).await?;
        let seed = Tensor::from_slice_on(&[0.5f64, 1., 1.5, 2.], &[2, 2], &device)
            .await?
            .to_dtype(to)
            .await?;
        let g = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        assert_eq!(g.get(&x).unwrap().unwrap().dtype(), from);
        close(&host(g.get(&x).unwrap().unwrap()).await?, &[0.5, 1., 1.5, 2.], 0.);
        assert_eq!(x.to_dtype(DType::BF16).await.is_err(), from == DType::F64);
        assert!(x.to_dtype(DType::U32).await.is_err());
    }
    // The eight new unary backward exports run in both accumulation modes and
    // with input/output/seed layouts that differ, including real F32 arithmetic.
    for dtype in [DType::F32, DType::F64] {
        let data = Tensor::from_slice_on(&[-1f64, 7., -0.5, 7., 0., 7., 0.5, 7., 1.], &[9], &device)
            .await?
            .to_dtype(dtype)
            .await?;
        let x = data.view(DynLayout::strided(&[5], &[2])?, 0)?.with_grad()?;
        let seed = Tensor::from_slice_on(&[1f64, 2., 3., 4., 5.], &[5], &device)
            .await?
            .to_dtype(dtype)
            .await?;
        let mut outputs = vec![x.erf().await?, x.normcdf().await?];
        if dtype == DType::F32 {
            outputs.extend([x.elu(2f32).await?, x.affine(-3f32, 1f32).await?]);
        } else {
            outputs.extend([x.elu(2f64).await?, x.affine(-3f64, 1f64).await?]);
        }
        for y in outputs {
            let expected = host(
                backward(&y, Some(&seed), BackwardMode::Detached)
                    .await?
                    .get(&x)
                    .unwrap()
                    .unwrap(),
            )
            .await?;
            let mut store = GradStore::new();
            store.accumulate(&y, Some(&seed)).await?;
            store.accumulate(&y, Some(&seed)).await?;
            close(
                &host(store.get(&x).unwrap().unwrap()).await?,
                &expected.iter().map(|x| 2. * x).collect::<Vec<_>>(),
                if dtype == DType::F32 { 1e-6 } else { 1e-14 },
            );
        }
        assert!(!x.gt(&x).await?.requires_grad());
        assert!(!x.argmin(0).await?.requires_grad());
    }
    device.synchronize().await
}
#[clumsy_compute_macros::test]
async fn cpu_expanded_elementwise_gradients() -> Result<()> {
    reference(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt CUDA arity, data and reduction families"]
async fn cuda_expanded_elementwise_gradients() -> Result<()> {
    reference(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt HIP arity, data and reduction families"]
async fn hip_expanded_elementwise_gradients() -> Result<()> {
    reference(Device::hip(0)?).await
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "uses native owners deliberately without kernel images"]
async fn empty_expanded_elementwise_gradients_need_no_images() -> Result<()> {
    for device in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 3], &device).await?.with_grad()?;
        let mask = Tensor::from_slice_on::<u8>(&[], &[0, 3], &device).await?;
        for y in [
            x.erf().await?,
            x.normcdf().await?,
            x.elu(2f32).await?,
            x.affine(2f32, 1f32).await?,
            x.maximum(&x).await?,
            x.minimum(&x).await?,
            mask.where_cond(&x, &x).await?,
            x.to_dtype(DType::F64).await?,
        ] {
            assert_eq!(
                backward(&y, None, BackwardMode::Detached)
                    .await?
                    .get(&x)
                    .unwrap()
                    .unwrap()
                    .numel(),
                0
            );
        }
    }
    Ok(())
}
