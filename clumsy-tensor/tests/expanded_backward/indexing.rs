use super::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::sorting;
use clumsy_tensor::{
    DType,
    DynLayout,
    Sort,
    SortOrder,
    SortStability,
    TensorMut,
};

async fn reference(device: Device) -> Result<()> {
    let base = [1f64, 2., 3., 4., 5., 6.];
    let source = [0.2f64, 0.4, 0.6, 0.8, 1., 1.2, 1.4, 1.6];
    let values = [(&base[..], &[2, 3][..]), (&source[..], &[2, 4][..])];
    for kind in 0..5 {
        finite_difference(&device, &values[..if kind < 2 { 1 } else { 2 }], async |v| {
            let owner = v[0].device().to_owned();
            let ids = Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX], &[4], &owner).await?;
            let matrix = ids.broadcast_as(&[2, 4])?;
            match kind {
                0 => v[0].index_select(&ids, 1).await,
                1 => v[0].gather(&matrix, 1).await,
                2 => v[0].scatter(&matrix, &v[1], 1).await,
                3 => v[0].scatter_add(&matrix, &v[1], 1).await,
                _ => v[0].index_add(&ids, &v[1], 1).await,
            }
        })
        .await?;
    }
    // Gather's off-axis dimensions may be smaller than its source, unlike
    // scatter-add's forward contract. The remaining source rows get zero.
    finite_difference(&device, &[(&base, &[2, 3])], async |v| {
        v[0].gather(
            &Tensor::from_slice_on(&[2i64, 0], &[1, 2], &v[0].device().to_owned()).await?,
            1,
        )
        .await
    })
    .await?;
    let data = [-2.4f64, 0.8, 3.1, 1.2, -0.9, 2.2];
    for order in [SortOrder::Asc, SortOrder::Desc] {
        for stability in [SortStability::Stable, SortStability::Unstable] {
            finite_difference(&device, &[(&data, &[2, 3])], async |v| {
                sorting::sort_values(&v[0], -1, Sort { order, stability }).await
            })
            .await?;
        }
    }
    // Exercise all four index widths and both value-gradient dtypes, with
    // duplicate overwrites and nonzero logical origins in saved index storage.
    for dtype in [DType::F32, DType::F64] {
        for idtype in [DType::U8, DType::U16, DType::U32, DType::I64] {
            let max = match idtype {
                DType::U8 => u8::MAX as i64,
                DType::U16 => u16::MAX as i64,
                DType::U32 => u32::MAX as i64,
                _ => i64::MAX,
            };
            let ids = Tensor::from_slice_on(&[99i64, 2, 99, 0, 99, 2, 99, max, 99], &[9], &device)
                .await?
                .to_dtype(idtype)
                .await?
                .view(DynLayout::strided(&[1, 4], &[8, 2])?, 1)?;
            let base = Tensor::from_slice_on(&[10f64, 20., 30.], &[1, 3], &device)
                .await?
                .to_dtype(dtype)
                .await?
                .with_grad()?;
            let x = Tensor::from_slice_on(&[1f64, 2., 3., 4.], &[1, 4], &device)
                .await?
                .to_dtype(dtype)
                .await?
                .with_grad()?;
            let seed = Tensor::from_slice_on(&[10f64, 20., 30.], &[1, 3], &device)
                .await?
                .to_dtype(dtype)
                .await?;
            let g = backward(&base.scatter(&ids, &x, 1).await?, Some(&seed), BackwardMode::Detached).await?;
            close(&host(g.get(&x).unwrap().unwrap()).await?, &[0., 10., 30., 0.], 0.);
            close(&host(g.get(&base).unwrap().unwrap()).await?, &[0., 20., 0.], 0.);
            let g = backward(
                &base.scatter_add(&ids, &x, 1).await?,
                Some(&seed),
                BackwardMode::Detached,
            )
            .await?;
            close(&host(g.get(&x).unwrap().unwrap()).await?, &[30., 10., 30., 0.], 0.);
            close(&host(g.get(&base).unwrap().unwrap()).await?, &[10., 20., 30.], 0.);
            let g = backward(&base.gather(&ids, 1).await?, None, BackwardMode::Detached).await?;
            close(&host(g.get(&base).unwrap().unwrap()).await?, &[1., 0., 2.], 0.);
        }
    }
    let x = Tensor::from_slice_on(&base, &[2, 3], &device)
        .await?
        .permute(&[1, 0])?
        .with_grad()?;
    let ids = Tensor::from_slice_on(&[1u32, 0, 1], &[3], &device).await?;
    let g = backward(&x.index_select(&ids, 1).await?, None, BackwardMode::Detached).await?;
    close(&host(g.get(&x).unwrap().unwrap()).await?, &[1., 2., 1., 2., 1., 2.], 0.);
    let a = Tensor::from_slice_on(&[2f64], &[1], &device).await?.with_grad()?;
    let repeated = a.broadcast_as(&[3])?;
    let ids = Tensor::from_slice_on(&[0u32, 0, 0], &[3], &device).await?;
    close(
        &host(
            backward(&a.index_add(&ids, &repeated, 0).await?, None, BackwardMode::Detached)
                .await?
                .get(&a)
                .unwrap()
                .unwrap(),
        )
        .await?,
        &[4.],
        0.,
    );
    // Stable ties use the saved permutation; indices themselves are untracked.
    let x = Tensor::from_slice_on(&[2f64, 1., 2.], &[3], &device)
        .await?
        .with_grad()?;
    let (y, ids) = sorting::sort(
        &x,
        -1,
        Sort {
            order: SortOrder::Desc,
            stability: SortStability::Stable,
        },
    )
    .await?;
    assert!(!ids.requires_grad());
    let g = backward(
        &y,
        Some(&Tensor::from_slice_on(&[1f64, 2., 3.], &[3], &device).await?),
        BackwardMode::Detached,
    )
    .await?;
    close(&host(g.get(&x).unwrap().unwrap()).await?, &[1., 3., 2.], 0.);
    // Safe mutation of a saved index alias must fail bounds validation rather
    // than dereferencing an invalid cotangent or source address in backward.
    let mut ids = TensorMut::from_slice_on(&[1u32], &[1], &device).await?;
    let y = x.index_select(ids.as_tensor(), 0).await?;
    ids.fill(99u32).await?;
    assert!(backward(&y, None, BackwardMode::Detached).await.is_err());
    let empty = Tensor::from_slice_on::<u32>(&[], &[0], &device).await?;
    close(
        &host(
            backward(&x.index_select(&empty, 0).await?, None, BackwardMode::Detached)
                .await?
                .get(&x)
                .unwrap()
                .unwrap(),
        )
        .await?,
        &[0.; 3],
        0.,
    );
    device.synchronize().await
}
#[clumsy_compute_macros::test]
async fn cpu_indexed_value_gradients() -> Result<()> {
    reference(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt native indexing family"]
async fn cuda_indexed_value_gradients() -> Result<()> {
    reference(clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt native indexing family"]
async fn hip_indexed_value_gradients() -> Result<()> {
    reference(clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?).await
}
#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "uses native owners deliberately without images"]
async fn empty_index_gradients_need_no_images() -> Result<()> {
    for device in [
        Device::cuda_with_images(0, Vec::new())?,
        Device::hip_with_images(0, Vec::new())?,
    ] {
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 3], &device).await?.with_grad()?;
        let ids = Tensor::from_slice_on::<u32>(&[], &[0, 3], &device).await?;
        for y in [
            x.gather(&ids, 1).await?,
            x.scatter(&ids, &x, 1).await?,
            x.scatter_add(&ids, &x, 1).await?,
            sorting::sort_values(&x, -1, Sort::default()).await?,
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
