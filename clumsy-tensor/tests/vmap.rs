use clumsy_tensor::{
    BatchedTensor,
    DType,
    Device,
    DynLayout,
    Gemm,
    Result,
    Tensor,
    Vmap,
    vmap,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    future::{
        Future,
        poll_fn,
    },
    panic::{
        AssertUnwindSafe,
        catch_unwind,
    },
    rc::Rc,
    task::{
        Context,
        Poll,
        Waker,
    },
};

async fn make(data: &[f64], shape: &[usize], device: &Device) -> Result<Tensor> {
    Tensor::from_slice_on(data, shape, device).await
}
async fn host(value: &Tensor) -> Result<Vec<f64>> {
    let value = value.detach().contiguous().await?.to_device(&Device::Cpu).await?;
    Ok(value.as_slice::<f64>()?.to_vec())
}
async fn exact(value: &Tensor, shape: &[usize], expected: &[f64], device: &Device) -> Result<()> {
    assert_eq!(value.layout().dims().collect::<Vec<_>>(), shape);
    assert!(value.device().same_device(&device.as_ref()));
    assert_eq!(host(value).await?, expected);
    Ok(())
}
async fn yield_once() {
    let mut yielded = false;
    poll_fn(|cx| {
        if yielded {
            Poll::Ready(())
        } else {
            yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await
}
async fn forward(device: Device) -> Result<()> {
    let x = make(&[1., 10., 100., 1000.], &[2, 2], &device).await?;
    let b = make(&[2., 3.], &[2], &device).await?;
    let vector = make(&[10., 20.], &[2], &device).await?;
    let mask = Tensor::from_slice_on(&[1u8, 0], &[2], &device).await?;
    let calls = Cell::new(0);
    let [y, z, selected, ones] = vmap(
        [&x, &b, &vector, &mask],
        [Some(0), Some(-1), None, Some(0)],
        [Some(0), Some(1), Some(0), Some(0)],
        async |[x, b, w, m]| {
            calls.set(calls.get() + 1);
            assert_eq!(x.layout().dims().collect::<Vec<_>>(), [2]);
            assert_eq!(b.layout().rank(), 0);
            Ok([
                x.add(&b).await?,
                b.add(&w).await?,
                m.where_cond(&x, &w).await?,
                b.ones_like().await?,
            ])
        },
    )
    .await?;
    assert_eq!(calls.get(), 1);
    exact(&y, &[2, 2], &[3., 12., 103., 1003.], &device).await?;
    exact(&z, &[2, 2], &[12., 13., 22., 23.], &device).await?;
    exact(&selected, &[2, 2], &[1., 10., 10., 20.], &device).await?;
    exact(&ones, &[2], &[1., 1.], &device).await?;

    let mut backing = vec![99.; 25];
    for i in 0..12 {
        backing[1 + 2 * i] = (i + 1) as f64;
    }
    let source = make(&backing, &[25], &device)
        .await?
        .view(DynLayout::strided(&[2, 3, 2], &[12, 4, 2])?, 1)?;
    let [transpose, flat, sum, mean, columns, joined] = vmap(
        [&source],
        [Some(1)],
        [Some(2), Some(1), Some(0), Some(0), Some(-1), Some(1)],
        async |[x]| {
            assert_eq!(x.layout().dims().collect::<Vec<_>>(), [2, 2]);
            let first = x.narrow(1, 0, 1)?;
            Ok([
                x.permute(&[1, 0])?,
                x.reshape(&[4]).await?,
                x.sum_all().await?,
                x.mean_all().await?,
                x.sum_to_shape(&[2]).await?,
                BatchedTensor::cat(&[&first, &x], 1).await?,
            ])
        },
    )
    .await?;
    exact(
        &transpose,
        &[2, 2, 3],
        &[1., 3., 5., 7., 9., 11., 2., 4., 6., 8., 10., 12.],
        &device,
    )
    .await?;
    exact(
        &flat,
        &[4, 3],
        &[1., 3., 5., 2., 4., 6., 7., 9., 11., 8., 10., 12.],
        &device,
    )
    .await?;
    exact(&sum, &[3], &[18., 26., 34.], &device).await?;
    exact(&mean, &[3], &[4.5, 6.5, 8.5], &device).await?;
    exact(&columns, &[2, 3], &[8., 12., 16., 10., 14., 18.], &device).await?;
    exact(
        &joined,
        &[2, 3, 3],
        &[
            1., 1., 2., 3., 3., 4., 5., 5., 6., 7., 7., 8., 9., 9., 10., 11., 11., 12.,
        ],
        &device,
    )
    .await?;

    for logical_batch in [2, 3] {
        let mut a = Vec::new();
        for lane in 0..2 {
            for inner in 0..logical_batch {
                a.extend([(10 * lane + 2 * inner + 1) as f64, (10 * lane + 2 * inner + 2) as f64]);
            }
        }
        let a = make(&a, &[2, logical_batch, 1, 2], &device).await?;
        let w = make(&[2., 3., 3., 5.], &[2, 2, 1], &device).await?;
        let [ordinary, configured] = vmap([&a, &w], [Some(0), Some(0)], [Some(1), Some(1)], async |[a, w]| {
            Ok([a.matmul(&w).await?, a.matmul_with(&w, Gemm::default()).await?])
        })
        .await?;
        let mut expected = Vec::new();
        for inner in 0..logical_batch {
            for lane in 0..2 {
                let a = (10 * lane + 2 * inner + 1) as f64;
                let b = a + 1.;
                expected.push(a * (2 + lane) as f64 + b * (3 + 2 * lane) as f64);
            }
        }
        for value in [&ordinary, &configured] {
            exact(value, &[logical_batch, 2, 1, 1], &expected, &device).await?;
        }
    }

    let empty = make(&[], &[0, 2], &device).await?;
    let [x, sum, mean] = vmap([&empty], [Some(0)], [Some(1), Some(0), Some(0)], async |[x]| {
        assert_eq!(x.numel(), 2);
        Ok([x.exp().await?, x.sum_all().await?, x.mean_all().await?])
    })
    .await?;
    exact(&x, &[2, 0], &[], &device).await?;
    exact(&sum, &[0], &[], &device).await?;
    exact(&mean, &[0], &[], &device).await?;
    let empty_sample = make(&[], &[2, 0], &device).await?;
    let [sum, reshaped] = vmap([&empty_sample], [Some(0)], [Some(0), Some(0)], async |[x]| {
        Ok([x.sum_all().await?, x.reshape(&[0, 1]).await?])
    })
    .await?;
    exact(&sum, &[2], &[0., 0.], &device).await?;
    exact(&reshaped, &[2, 0, 1], &[], &device).await?;

    for value in [
        Tensor::from_slice_on(&[] as &[clumsy_compute::BigDecimal<3>], &[0, 4], &device).await?,
        Tensor::from_slice_on(&[] as &[clumsy_compute::BigDecimal<15>], &[0, 4], &device).await?,
    ] {
        let [mean] = vmap([&value], [Some(0)], [Some(0)], async |[x]| Ok([x.mean_all().await?])).await?;
        assert_eq!(mean.layout().dims().collect::<Vec<_>>(), [0]);
        assert_eq!(mean.dtype(), value.dtype());
        assert!(mean.device().same_device(&device.as_ref()));
        let nonleading = value.reshape(&[4, 0])?;
        let [mean] = vmap([&nonleading], [Some(1)], [Some(0)], async |[x]| {
            Ok([x.mean_all().await?])
        })
        .await?;
        assert_eq!(mean.layout().dims().collect::<Vec<_>>(), [0]);
        assert_eq!(mean.dtype(), value.dtype());
    }
    let constant = make(&[7.], &[], &device).await?;
    let calls = Cell::new(0);
    let [mapped, shared] = Vmap::new([], [Some(-1), None])
        .with_axis_size(3)
        .run([], async |[]| {
            calls.set(calls.get() + 1);
            Ok([
                BatchedTensor::unmapped(constant.clone()),
                BatchedTensor::unmapped(constant.clone()),
            ])
        })
        .await?;
    assert_eq!(calls.get(), 1);
    exact(&mapped, &[3], &[7.; 3], &device).await?;
    exact(&shared, &[], &[7.], &device).await?;
    let [mapped] = Vmap::new([], [Some(0)])
        .with_axis_size(0)
        .run([], async |[]| {
            calls.set(calls.get() + 1);
            Ok([BatchedTensor::unmapped(constant.clone())])
        })
        .await?;
    assert_eq!(calls.get(), 2);
    exact(&mapped, &[0], &[], &device).await?;
    let [cast] = vmap([&y], [Some(0)], [Some(0)], async |[x]| {
        Ok([x.to_dtype(DType::F32).await?.to_dtype(DType::F64).await?])
    })
    .await?;
    exact(&cast, &[2, 2], &[3., 12., 103., 1003.], &device).await?;
    println!("VMAP_FORWARD_PASS device={device:?}");
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_forward() -> Result<()> {
    forward(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA kernels"]
async fn cuda_forward() -> Result<()> {
    forward(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP kernels"]
async fn hip_forward() -> Result<()> {
    forward(Device::hip(0)?).await
}

#[clumsy_compute_macros::test]
async fn metadata_rejections_and_unmapped_outputs() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2.], &[2])?;
    let one = Tensor::from_slice(&[3f64], &[1])?;
    let scalar = Tensor::from_slice(&[4f64], &[])?;
    let calls = Cell::new(0);
    for axes in [[Some(0), Some(0)], [Some(1), None], [Some(-2), None], [None, None]] {
        let result = vmap([&x, &one], axes, [Some(0)], async |[x, _]| {
            calls.set(calls.get() + 1);
            Ok([x])
        })
        .await;
        assert!(result.is_err());
        assert_eq!(calls.get(), 0);
    }
    assert!(
        vmap([&scalar], [Some(0)], [Some(0)], async |[x]| Ok([x]))
            .await
            .is_err()
    );
    assert!(
        Vmap::new([Some(0)], [Some(0)])
            .with_axis_size(3)
            .run([&x], async |[x]| Ok([x]))
            .await
            .is_err()
    );
    for out_axes in [None, Some(1), Some(-2)] {
        assert!(
            vmap([&x], [Some(0)], [out_axes], async |[x]| {
                calls.set(calls.get() + 1);
                Ok([x])
            })
            .await
            .is_err()
        );
    }
    assert_eq!(calls.get(), 3);
    let [broadcast, shared] = vmap(
        [&x, &scalar],
        [Some(0), None],
        [Some(0), None],
        async |[_, constant]| Ok([constant.clone(), constant]),
    )
    .await?;
    exact(&broadcast, &[2], &[4., 4.], &Device::Cpu).await?;
    exact(&shared, &[], &[4.], &Device::Cpu).await?;
    let matrix = Tensor::from_slice(&[1f64; 4], &[2, 2])?;
    assert!(
        vmap([&matrix, &matrix], [Some(0), None], [Some(0)], async |[x, w]| Ok([x
            .matmul(&w)
            .await?]))
        .await
        .is_err()
    );
    assert!(
        vmap([&matrix], [Some(0)], [Some(0)], async |[x]| Ok([x
            .reshape(&[3])
            .await?]))
        .await
        .is_err()
    );
    assert!(
        vmap([&matrix], [Some(0)], [Some(0)], async |[x]| Ok([x.permute(&[1])?]))
            .await
            .is_err()
    );
    assert!(
        vmap([&matrix], [Some(0)], [Some(0)], async |[x]| Ok([x.narrow(1, 0, 1)?]))
            .await
            .is_err()
    );
    let empty = Tensor::from_slice(&[] as &[clumsy_compute::BigDecimal<15>], &[2, 0])?;
    assert!(
        vmap([&empty], [Some(0)], [Some(0)], async |[x]| Ok([x.mean_all().await?]))
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn scoped_views_cancel_unwind_and_interleave() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2.], &[2])?;
    let saved = Rc::new(RefCell::new(None::<BatchedTensor>));
    let [output] = vmap([&x], [Some(0)], [Some(0)], async |[x]| {
        saved.replace(Some(x.clone()));
        Ok([x.sqr().await?])
    })
    .await?;
    exact(&output, &[2], &[1., 4.], &Device::Cpu).await?;
    let expired = {
        let guard = saved.borrow();
        guard.as_ref().unwrap().clone()
    };
    assert!(expired.neg().await.is_err());
    let mut pending = Box::pin(vmap([&x], [Some(0)], [Some(0)], async |[x]| {
        saved.replace(Some(x.clone()));
        std::future::pending::<()>().await;
        Ok([x])
    }));
    assert!(
        pending
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending()
    );
    drop(pending);
    let expired = {
        let guard = saved.borrow();
        guard.as_ref().unwrap().clone()
    };
    assert!(expired.neg().await.is_err());
    let mut panicking = Box::pin(vmap(
        [&x],
        [Some(0)],
        [Some(0)],
        async |[x]| -> Result<[BatchedTensor; 1]> {
            saved.replace(Some(x));
            panic!("deliberate vmap callback unwind")
        },
    ));
    assert!(
        catch_unwind(AssertUnwindSafe(|| panicking
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))))
        .is_err()
    );
    drop(panicking);
    let expired = {
        let guard = saved.borrow();
        guard.as_ref().unwrap().clone()
    };
    assert!(expired.neg().await.is_err());

    let calls = Cell::new(0);
    let mut a = Box::pin(vmap([&x], [Some(0)], [Some(0)], async |[x]| {
        calls.set(calls.get() + 1);
        yield_once().await;
        Ok([x.sqr().await?])
    }));
    let mut b = Box::pin(vmap([&x], [Some(0)], [Some(0)], async |[x]| {
        calls.set(calls.get() + 1);
        yield_once().await;
        Ok([x.cube().await?])
    }));
    assert_eq!(calls.get(), 0);
    let mut context = Context::from_waker(Waker::noop());
    assert!(a.as_mut().poll(&mut context).is_pending());
    assert!(b.as_mut().poll(&mut context).is_pending());
    let [a] = a.await?;
    let [b] = b.await?;
    assert_eq!(calls.get(), 2);
    exact(&a, &[2], &[1., 4.], &Device::Cpu).await?;
    exact(&b, &[2], &[1., 8.], &Device::Cpu).await?;
    let [y] = vmap([&x], [Some(0)], [Some(0)], async |[outer]| {
        let error = vmap([&x], [Some(0)], [Some(0)], async |[inner]| {
            Ok([inner.add(&outer).await?])
        })
        .await;
        assert!(error.is_err());
        Ok([outer.sqr().await?])
    })
    .await?;
    exact(&y, &[2], &[1., 4.], &Device::Cpu).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn captured_work_is_batched_once() -> Result<()> {
    use clumsy_compute::ops::{
        Tanh,
        TanhVariant,
    };
    use clumsy_tensor::capture;
    for batch in [2, 5] {
        let x = Tensor::from_slice(&vec![0.25f64; batch * 4], &[batch, 2, 2])?;
        let w = Tensor::from_slice(&[0.5f64, 0.25, -0.125, 0.75], &[2, 2])?;
        let calls = Cell::new(0);
        let captured = capture::with_capture(async {
            capture::input("x", &x)?;
            capture::state("w", &w)?;
            vmap([&x, &w], [Some(0), None], [Some(0), Some(0)], async |[x, w]| {
                calls.set(calls.get() + 1);
                let y = x
                    .matmul(&w)
                    .await?
                    .apply(Tanh::new(TanhVariant::Accurate))
                    .await?
                    .matmul(&w)
                    .await?;
                let loss = y.sqr().await?.sum_all().await?;
                Ok([y, loss])
            })
            .await
        })
        .await?;
        assert_eq!(calls.get(), 1);
        let matrix = captured
            .trace
            .nodes
            .iter()
            .filter(|node| node.operation.kind == "clumsy.nn.matmul")
            .collect::<Vec<_>>();
        assert_eq!(matrix.len(), 2);
        for node in matrix {
            assert_eq!(captured.trace.values[node.outputs[0]].shape, [batch, 2, 2]);
        }
        let sum = captured
            .trace
            .nodes
            .iter()
            .filter(|node| node.operation.kind == "clumsy.view.sum_to")
            .collect::<Vec<_>>();
        assert_eq!(sum.len(), 1);
        assert_eq!(captured.trace.values[sum[0].outputs[0]].shape, [batch, 1, 1]);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn caught_vmap_failure_invalidates_capture() -> Result<()> {
    use clumsy_tensor::capture;
    let x = Tensor::from_slice(&[1f64, 2.], &[2])?;
    let result = capture::with_capture(async {
        capture::input("x", &x)?;
        let invalid = vmap([&x], [Some(0)], [None], async |[x]| Ok([x.sqr().await?])).await;
        assert!(invalid.is_err());
        Ok(x.clone())
    })
    .await;
    assert!(result.is_err(), "caught failed transform must invalidate capture");
    Ok(())
}
