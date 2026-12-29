use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::normalization::{
    layer_norm,
    rms_norm,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_tensor::operation::reduction;
use clumsy_tensor::*;

fn close(got: &[f64], want: &[f64], tolerance: f64) {
    assert_eq!(got.len(), want.len());
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * b.abs().max(1.),
            "element {i}: {a} versus {b}"
        );
    }
}
async fn host(t: &Tensor) -> Result<Vec<f64>> {
    Ok(t.detach()
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
fn reference(x: &[f64], w: &[f64], b: &[f64], kind: usize) -> Vec<f64> {
    x.chunks(w.len())
        .flat_map(|row| {
            if kind == 0 {
                let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let v = row.iter().map(|v| (v - m).exp()).collect::<Vec<_>>();
                let sum = v.iter().sum::<f64>();
                return v.iter().map(|v| v / sum).collect::<Vec<_>>();
            }
            let mean = if kind == 1 {
                row.iter().sum::<f64>() / row.len() as f64
            } else {
                0.
            };
            let d = (row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / row.len() as f64 + 0.03).sqrt();
            row.iter()
                .enumerate()
                .map(|(j, v)| (v - mean) / d * w[j] + if kind == 1 { b[j] } else { 0. })
                .collect()
        })
        .collect()
}
fn finite_difference(values: &[f64], f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    (0..values.len())
        .map(|i| {
            let mut a = values.to_vec();
            let mut b = a.clone();
            a[i] += 1e-5;
            b[i] -= 1e-5;
            (f(&a) - f(&b)) / 2e-5
        })
        .collect()
}
async fn norm_contract(device: Device) -> Result<()> {
    let leaf = Tensor::from_slice_on(&[0.2f64, 1.1, -0.7, 2., 0.8, -1.3], &[3, 2], &device)
        .await?
        .permute(&[1, 0])?
        .with_grad()?;
    let weight = Tensor::from_slice_on(&[0.5f64, 91., -1.1, 91., 2., 91.], &[6], &device)
        .await?
        .view(DynLayout::strided(&[3], &[2])?, 0)?
        .with_grad()?;
    let bias = Tensor::from_slice_on(&[0.1f64, -0.3, 0.7], &[3], &device)
        .await?
        .with_grad()?;
    let seed = Tensor::from_slice_on(&[0.5f64, -0.7, 0.9, -1.2, 0.2, 1.5], &[2, 3], &device).await?;
    let x = host(&leaf).await?;
    let w = host(&weight).await?;
    let b = host(&bias).await?;
    let g = host(&seed).await?;
    let dot = |values: Vec<f64>| values.iter().zip(&g).map(|(a, b)| a * b).sum::<f64>();
    for kind in 0..3 {
        let output = match kind {
            0 => leaf.softmax(-1).await?,
            1 => layer_norm(&leaf, &weight, &bias, 0.03).await?,
            _ => rms_norm(&leaf, &weight, 0.03).await?,
        };
        close(&host(&output).await?, &reference(&x, &w, &b, kind), 1e-12);
        let grads = backward(&output, Some(&seed), BackwardMode::Detached).await?;
        close(
            &host(grads.get(&leaf).unwrap().unwrap()).await?,
            &finite_difference(&x, |x| dot(reference(x, &w, &b, kind))),
            2e-7,
        );
        if kind != 0 {
            close(
                &host(grads.get(&weight).unwrap().unwrap()).await?,
                &finite_difference(&w, |w| dot(reference(&x, w, &b, kind))),
                2e-7,
            );
        }
        if kind == 1 {
            close(
                &host(grads.get(&bias).unwrap().unwrap()).await?,
                &finite_difference(&b, |b| dot(reference(&x, &w, b, kind))),
                2e-7,
            );
        }
        let graph = backward(&output, Some(&seed), BackwardMode::Recorded).await?;
        close(
            &host(graph.get(&leaf)?.unwrap()).await?,
            &host(grads.get(&leaf)?.unwrap()).await?,
            1e-12,
        );
        if kind != 0 {
            close(
                &host(graph.get(&weight)?.unwrap()).await?,
                &host(grads.get(&weight)?.unwrap()).await?,
                1e-12,
            );
        }
        if kind == 1 {
            close(
                &host(graph.get(&bias)?.unwrap()).await?,
                &host(grads.get(&bias)?.unwrap()).await?,
                1e-12,
            );
        }
        // Persistent destinations overwrite after reset, and otherwise accumulate.
        let mut reused = GradStore::new();
        reused.accumulate(&output, Some(&seed)).await?;
        let allocation = reused.get(&leaf).unwrap().unwrap().clone();
        let once = host(&allocation).await?;
        reused.accumulate(&output, Some(&seed)).await?;
        close(
            &host(reused.get(&leaf).unwrap().unwrap()).await?,
            &once.iter().map(|v| v * 2.).collect::<Vec<_>>(),
            1e-12,
        );
        reused.reset();
        reused.accumulate(&output, Some(&seed)).await?;
        assert!(allocation.shares_storage(reused.get(&leaf).unwrap().unwrap()));
        close(&host(reused.get(&leaf).unwrap().unwrap()).await?, &once, 1e-12);
    }
    assert_eq!(host(&leaf).await?, x);
    assert_eq!(host(&weight).await?, w);
    assert_eq!(host(&bias).await?, b);
    // Repeated tracked identity in distinct operand positions contributes twice.
    let shared = Tensor::from_slice_on(&[0.3f64, -0.8, 1.4], &[3], &device)
        .await?
        .with_grad()?;
    let y = layer_norm(&shared, &shared, &shared, 0.03).await?;
    let gs = backward(&y, None, BackwardMode::Detached).await?;
    let v = host(&shared).await?;
    close(
        &host(gs.get(&shared).unwrap().unwrap()).await?,
        &finite_difference(&v, |v| reference(v, v, v, 1).iter().sum()),
        2e-7,
    );
    // A broadcast input must reduce its adjoint to the original tracked leaf.
    let broadcast = backward(
        &rms_norm(&shared.broadcast_as(&[2, 3])?, &weight, 0.03)
            .await?
            .sum(.., false)
            .await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    close(
        &host(broadcast.get(&shared).unwrap().unwrap()).await?,
        &finite_difference(&v, |v| reference(v, &w, &b, 2).iter().sum::<f64>() * 2.),
        2e-7,
    );
    for shape in [&[0, 3][..], &[2, 0]] {
        let cols = shape[1];
        let x = Tensor::from_slice_on::<f64>(&[], shape, &device).await?.with_grad()?;
        let w = Tensor::from_slice_on(&vec![1f64; cols], &[cols], &device)
            .await?
            .with_grad()?;
        let b = Tensor::from_slice_on(&vec![0f64; cols], &[cols], &device)
            .await?
            .with_grad()?;
        for y in [
            x.softmax(-1).await?,
            layer_norm(&x, &w, &b, 0.03).await?,
            rms_norm(&x, &w, 0.03).await?,
        ] {
            let grads = backward(&y, None, BackwardMode::Detached).await?;
            assert_eq!(grads.get(&x).unwrap().unwrap().numel(), 0);
            if let Some(g) = grads.get(&w).unwrap() {
                assert_eq!(host(g).await?, vec![0.; cols]);
            }
            if let Some(g) = grads.get(&b).unwrap() {
                assert_eq!(host(g).await?, vec![0.; cols]);
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_normalization_gradients() -> Result<()> {
    norm_contract(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt CUDA reduction and data images"]
async fn cuda_normalization_gradients() -> Result<()> {
    norm_contract(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt HIP reduction and data images"]
async fn hip_normalization_gradients() -> Result<()> {
    norm_contract(Device::hip(0)?).await
}

fn losses(x: &[f64], ids: &[usize], cols: usize) -> Vec<f64> {
    x.chunks(cols)
        .zip(ids)
        .map(|(row, &id)| {
            let maximum = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (maximum - row[id]) + row.iter().map(|x| (x - maximum).exp()).sum::<f64>().ln()
        })
        .collect()
}
async fn loss_contract(device: Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[1.2f64, -1., 0.3, 0.8, -0.7, 2.], &[3, 2], &device)
        .await?
        .permute(&[1, 0])?
        .with_grad()?;
    let data = host(&x).await?;
    let seed = Tensor::from_slice_on(&[0.7f64, -1.1], &[2], &device).await?;
    let wanted = losses(&data, &[2, 0], 3);
    let gradient = finite_difference(&data, |v| {
        let l = losses(v, &[2, 0], 3);
        l[0] * 0.7 - l[1] * 1.1
    });
    let ids = [
        Tensor::from_slice_on(&[2u8, 0], &[2], &device).await?,
        Tensor::from_slice_on(&[2u16, 0], &[2], &device).await?,
        Tensor::from_slice_on(&[2u32, 99, 0, 99], &[4], &device)
            .await?
            .view(DynLayout::strided(&[2], &[2])?, 0)?,
        Tensor::from_slice_on(&[2i64, 0], &[2], &device).await?,
        Tensor::from_slice_on(&[clumsy_tensor::U24::new(2), clumsy_tensor::U24::new(0)], &[2], &device).await?,
    ];
    for target in &ids {
        let output = cross_entropy(&x, target, -1, Reduction::None).await?;
        close(&host(&output).await?, &wanted, 1e-12);
        let grads = backward(&output, Some(&seed), BackwardMode::Detached).await?;
        close(&host(grads.get(&x).unwrap().unwrap()).await?, &gradient, 2e-7);
        let mean = cross_entropy(&x, target, -1, Reduction::Mean).await?;
        close(&host(&mean).await?, &[wanted.iter().sum::<f64>() / 2.], 1e-12);
        let grad = backward(&mean, None, BackwardMode::Detached).await?;
        close(
            &host(grad.get(&x).unwrap().unwrap()).await?,
            &finite_difference(&data, |v| losses(v, &[2, 0], 3).iter().sum::<f64>() / 2.),
            2e-7,
        );
        let graph = backward(&output, Some(&seed), BackwardMode::Recorded).await?;
        close(
            &host(graph.get(&x)?.unwrap()).await?,
            &host(grads.get(&x)?.unwrap()).await?,
            1e-12,
        );
    }
    for bad in [
        Tensor::from_slice_on(&[3u32, 0], &[2], &device).await?,
        Tensor::from_slice_on(&[-1i64, 0], &[2], &device).await?,
    ] {
        assert!(cross_entropy(&x, &bad, -1, Reduction::Mean).await.is_err());
    }
    for labels in [
        Tensor::from_slice_on(&[2u32, u32::MAX], &[2], &device).await?,
        Tensor::from_slice_on(
            &[
                clumsy_tensor::U24::new(2),
                clumsy_tensor::U24::new(clumsy_tensor::U24::MAX),
            ],
            &[2],
            &device,
        )
        .await?,
    ] {
        close(
            &host(&cross_entropy(&x, &labels, -1, Reduction::None).await?).await?,
            &[wanted[0], 0.],
            1e-12,
        );
        let mean = cross_entropy(&x, &labels, -1, Reduction::Mean).await?;
        close(&host(&mean).await?, &[wanted[0]], 1e-12);
        let expected = finite_difference(&data, |v| losses(v, &[2, 0], 3)[0]);
        let first = backward(&mean, None, BackwardMode::Recorded)
            .await?
            .get(&x)?
            .unwrap()
            .clone();
        close(&host(&first).await?, &expected, 2e-7);
        let second = backward(
            &first
                .mul(&Tensor::from_slice_on(&[1f64, 0., 0., 1., 0., 0.], &[2, 3], &device).await?)
                .await?
                .sum(.., false)
                .await?,
            None,
            BackwardMode::Detached,
        )
        .await?;
        assert_eq!(&host(second.get(&x)?.unwrap()).await?[3..], &[0., 0., 0.]);
    }
    // The maximum is ignored even if it would fit in the class axis. Neither
    // masked logits nor an undefined all-masked mean can leak NaNs into gradients.
    let many = Tensor::from_slice_on(&[f64::NAN; 256], &[1, 256], &device)
        .await?
        .with_grad()?;
    let ignored = Tensor::from_slice_on(&[255u8], &[1], &device).await?;
    close(
        &host(&cross_entropy(&many, &ignored, -1, Reduction::None).await?).await?,
        &[0.],
        0.,
    );
    let sum = cross_entropy(&many, &ignored, -1, Reduction::Sum).await?;
    assert_eq!(host(&sum).await?, [0.]);
    assert_eq!(
        host(backward(&sum, None, BackwardMode::Detached).await?.get(&many)?.unwrap()).await?,
        [0.; 256]
    );
    let mean = cross_entropy(&many, &ignored, -1, Reduction::Mean).await?;
    assert!(host(&mean).await?[0].is_nan());
    assert!(
        host(
            backward(&mean, None, BackwardMode::Detached)
                .await?
                .get(&many)?
                .unwrap()
        )
        .await?
        .iter()
        .all(|&value| value == 0.)
    );
    let huge = Tensor::from_slice_on(&[1e30f64; 3], &[1, 3], &device).await?;
    close(
        &host(
            &cross_entropy(
                &huge,
                &Tensor::from_slice_on(&[1u32], &[1], &device).await?,
                -1,
                Reduction::Mean,
            )
            .await?,
        )
        .await?,
        &[3f64.ln()],
        1e-12,
    );
    let empty = Tensor::from_slice_on::<f64>(&[], &[0, 3], &device).await?.with_grad()?;
    let labels = Tensor::from_slice_on::<u32>(&[], &[0], &device).await?;
    let sum = cross_entropy(&empty, &labels, -1, Reduction::Sum).await?;
    assert_eq!(host(&sum).await?, [0.]);
    assert_eq!(
        backward(&sum, None, BackwardMode::Detached)
            .await?
            .get(&empty)?
            .unwrap()
            .numel(),
        0
    );
    let mean = cross_entropy(&empty, &labels, -1, Reduction::Mean).await?;
    assert!(host(&mean).await?[0].is_nan());
    assert_eq!(
        backward(&mean, None, BackwardMode::Detached)
            .await?
            .get(&empty)
            .unwrap()
            .unwrap()
            .numel(),
        0
    );
    let no_classes = Tensor::from_slice_on::<f64>(&[], &[1, 0], &device).await?;
    assert!(
        cross_entropy(
            &no_classes,
            &Tensor::from_slice_on(&[0u32], &[1], &device).await?,
            -1,
            Reduction::Mean
        )
        .await
        .is_err()
    );
    assert!(
        cross_entropy(
            &x,
            &Tensor::from_slice_on(&[0f32, 1.], &[2], &device).await?,
            -1,
            Reduction::Mean
        )
        .await
        .is_err()
    );
    assert_eq!(host(&x).await?, data);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_cross_entropy_gradients_and_bounds() -> Result<()> {
    loss_contract(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt CUDA reduction and data images"]
async fn cuda_cross_entropy_gradients_and_bounds() -> Result<()> {
    loss_contract(DeviceSelector::Cuda(0).open_with_env_images()?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt HIP reduction and data images"]
async fn hip_cross_entropy_gradients_and_bounds() -> Result<()> {
    loss_contract(DeviceSelector::Hip(0).open_with_env_images()?).await
}

async fn dropout_contract(device: Device) -> Result<()> {
    let x = Tensor::from_slice_on(
        &(1..=259).map(|i| i as f64 / 32.).collect::<Vec<_>>(),
        &[37, 7],
        &device,
    )
    .await?
    .permute(&[1, 0])?
    .with_grad()?;
    let data = host(&x).await?;
    let rng = Rng::new(123);
    let (y, replay) = rng.dropout(&x, 0.3).await?;
    assert_eq!(rng.position(), 1);
    assert_eq!(replay.seed(), 123);
    assert_eq!(replay.stream(), 0);
    let keep = (0..data.len())
        .map(|i| {
            let word = clumsy_compute::rng::block(123, 0, i as u64 / 4)[i % 4];
            word as f64 / 4_294_967_296. >= 0.3
        })
        .collect::<Vec<_>>();
    assert!(keep.iter().any(|&v| v) && keep.iter().any(|&v| !v));
    let expected = data
        .iter()
        .zip(&keep)
        .map(|(x, k)| if *k { x / (1. - 0.3) } else { 0. })
        .collect::<Vec<_>>();
    close(&host(&y).await?, &expected, 1e-14);
    assert_eq!(
        to_le_bytes(&replay.apply(&x).await?.detach()).await?,
        to_le_bytes(&y.detach()).await?
    );
    assert_eq!(rng.position(), 1);
    let seed = Tensor::from_slice_on(&vec![0.25f64; 259], &[7, 37], &device).await?;
    let mut grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    let first = host(grads.get(&x)?.unwrap()).await?;
    close(
        &first,
        &keep
            .iter()
            .map(|k| if *k { 0.25 / (1. - 0.3) } else { 0. })
            .collect::<Vec<_>>(),
        1e-14,
    );
    let graph = backward(&y, Some(&seed), BackwardMode::Recorded).await?;
    assert_eq!(
        to_le_bytes(graph.get(&x)?.unwrap()).await?,
        to_le_bytes(grads.get(&x)?.unwrap()).await?
    );
    // The transposed input as cotangent must add exactly the forward value.
    grads.accumulate(&y, Some(&x.detach())).await?;
    let sum = first
        .into_iter()
        .zip(host(&y).await?)
        .map(|(a, b)| a + b)
        .collect::<Vec<_>>();
    assert_eq!(host(grads.get(&x)?.unwrap()).await?, sum);
    assert_eq!(rng.position(), 1);
    let (_, next) = rng.clone().dropout(&x, 0.3).await?;
    assert_eq!(next.stream(), 1);
    assert_eq!(rng.position(), 2);
    assert!(
        replay
            .apply(&Tensor::from_slice_on(&[1f64], &[1], &device).await?)
            .await
            .is_err()
    );
    for p in [-1., 1.01, f64::NAN, f64::INFINITY] {
        assert!(rng.dropout(&x, p).await.is_err());
    }
    assert_eq!(rng.position(), 2);
    assert!(
        rng.dropout(&Tensor::from_slice_on(&[1u32], &[1], &device).await?, 0.3)
            .await
            .is_err()
    );
    assert_eq!(rng.position(), 2);
    let (identity, _) = rng.dropout(&x, 0.).await?;
    assert!(identity.shares_storage(&x));
    let special = Tensor::from_slice_on(&[f64::INFINITY, f64::NAN, -0.], &[3], &device)
        .await?
        .with_grad()?;
    let (zero, all) = rng.dropout(&special, 1.).await?;
    assert_eq!(to_le_bytes(&zero.detach()).await?, vec![0; 24]);
    assert_eq!(to_le_bytes(&all.apply(&special).await?.detach()).await?, vec![0; 24]);
    assert_eq!(
        host(
            backward(&zero, None, BackwardMode::Detached)
                .await?
                .get(&special)
                .unwrap()
                .unwrap()
        )
        .await?,
        vec![0.; 3]
    );
    assert_eq!(rng.position(), 2);
    let empty = Tensor::from_slice_on::<f64>(&[], &[0, 3], &device).await?.with_grad()?;
    let (empty, token) = rng.dropout(&empty, 0.3).await?;
    assert!(token.is_empty());
    assert_eq!(empty.numel(), 0);
    assert_eq!(rng.position(), 2);
    let pairs = Tensor::from_slice_on(
        &[f32::NAN, 3., -3., 5., -5., 7., -7., 9., -9., 11., -11.],
        &[11],
        &device,
    )
    .await?;
    let seed = pairs.view(DynLayout::strided(&[5], &[2])?, 1)?;
    let opposite = pairs.view(DynLayout::strided(&[5], &[2])?, 2)?;
    for dtype in [DType::F16, DType::BF16] {
        // Both the view origin and step matter. An ignored one reads a guard.
        let input = Tensor::from_slice_on(&[99f32, 0.2, 99., 0.4, 99., 0.6, 99., 0.8, 99., 1.], &[10], &device)
            .await?
            .to_dtype(dtype)
            .await?
            .view(DynLayout::strided(&[5], &[2])?, 1)?
            .with_grad()?;
        let narrow_rng = Rng::new(31);
        let (actual, token) = narrow_rng.dropout(&input, 0.3).await?;
        assert!(actual.layout().is_contiguous());
        let expected = token
            .apply(&input.detach().contiguous().await?.to_dtype(DType::F32).await?)
            .await?
            .to_dtype(dtype)
            .await?;
        assert_eq!(to_le_bytes(&actual).await?, to_le_bytes(&expected).await?);

        let expected = to_le_bytes(&token.apply(&seed.contiguous().await?).await?).await?;
        let mut store = GradStore::new();
        store.accumulate(&actual, Some(&opposite)).await?;
        let held = store.get(&input)?.unwrap().clone();
        assert_eq!(held.dtype(), DType::F32);
        assert_eq!(
            to_le_bytes(&held).await?,
            to_le_bytes(&token.apply(&opposite).await?).await?
        );
        assert_ne!(expected, [0; 20]);
        store.reset();
        store.accumulate(&actual, Some(&seed)).await?;
        assert!(held.shares_storage(store.get(&input)?.unwrap()));
        assert_eq!(to_le_bytes(&held).await?, expected);
        // Only separately rounded products cancel exactly; a fused add leaves a residual.
        store.accumulate(&actual, Some(&opposite)).await?;
        assert_eq!(to_le_bytes(&held).await?, [0; 20]);
        assert_eq!(narrow_rng.position(), 1);
    }
    // Seven unmergeable axes exceed the inline packet: pack before replay.
    let wide = Tensor::from_slice_on(&(1..=128).map(f64::from).collect::<Vec<_>>(), &[2; 7], &device).await?;
    let seed = wide.permute(&[6, 5, 4, 3, 2, 1, 0])?;
    let wide = wide.with_grad()?;
    let (out, token) = Rng::new(31).dropout(&wide, 0.3).await?;
    let grads = backward(&out, Some(&seed), BackwardMode::Detached).await?;
    assert_eq!(
        to_le_bytes(grads.get(&wide)?.unwrap()).await?,
        to_le_bytes(&token.apply(&seed).await?).await?
    );
    assert!(
        clumsy_tensor::capture::with_capture(async { rng.dropout(&x, 0.3).await.map(|(y, _)| y) })
            .await
            .is_err()
    );
    assert_eq!(rng.position(), 2);
    assert_eq!(host(&x).await?, data);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_dropout_replay_and_gradients() -> Result<()> {
    dropout_contract(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt CUDA data image in CLUMSY_KERNEL_IMAGES"]
async fn cuda_dropout_replay_and_gradients() -> Result<()> {
    dropout_contract(DeviceSelector::Cuda(0).open_with_env_images()?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt HIP data image in CLUMSY_KERNEL_IMAGES"]
async fn hip_dropout_replay_and_gradients() -> Result<()> {
    dropout_contract(DeviceSelector::Hip(0).open_with_env_images()?).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native owners deliberately constructed without images"]
async fn empty_training_outputs_need_no_kernel_images() -> Result<()> {
    let mut owners = vec![Device::Cpu];
    #[cfg(feature = "cuda")]
    owners.push(Device::cuda_with_images(0, Vec::new())?);
    #[cfg(feature = "hip")]
    owners.push(Device::hip_with_images(0, Vec::new())?);
    for device in owners {
        let control = Tensor::from_slice_on::<f32>(&[], &[2, 0], &device).await?;
        assert_eq!(
            reduction::sum_to_shape(&control, &[0])
                .await
                .map_err(|e| e.context("empty bias reduction control"))?
                .numel(),
            0
        );
        #[cfg(not(feature = "built-in"))]
        if !matches!(device, Device::Cpu) {
            assert!(
                control.sum(.., false).await.is_err(),
                "nonempty zero-sum output still requires an image"
            );
        }
        let filled = TensorMut::full(0f32, &[2, 0], &device).await;
        let copied = control.copy().await;
        assert!(
            filled.is_ok() && copied.is_ok(),
            "empty fill: {:?}; empty copy: {:?}",
            filled.as_ref().err(),
            copied.as_ref().err()
        );
        let mut zero = filled?;
        zero.set(&control)
            .await
            .map_err(|e| e.context("empty gradient copy control"))?;
        let x = Tensor::from_slice_on::<f32>(&[], &[2, 0], &device).await?.with_grad()?;
        let p = Tensor::from_slice_on::<f32>(&[], &[0], &device).await?.with_grad()?;
        let rng = Rng::new(3);
        for y in [
            x.softmax(-1).await?,
            layer_norm(&x, &p, &p, 0.03).await?,
            rms_norm(&x, &p, 0.03).await?,
            rng.dropout(&x, 0.3).await?.0,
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
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 3], &device).await?.with_grad()?;
        let labels = Tensor::from_slice_on::<u32>(&[], &[0], &device).await?;
        assert_eq!(
            backward(
                &cross_entropy(&x, &labels, -1, Reduction::None).await?,
                None,
                BackwardMode::Detached
            )
            .await?
            .get(&x)
            .unwrap()
            .unwrap()
            .numel(),
            0
        );
        assert_eq!(rng.position(), 0);
    }
    Ok(())
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_training_phase(phase: u32) {
    std::hint::black_box(phase);
}

async fn f32_composition(device: Device, trace: bool) -> Result<Vec<Vec<f32>>> {
    let x = Tensor::from_slice_on(
        &[1f32, 2., -1., -1., -2., 1., 2., 1., -1., -2., -1., 1.],
        &[4, 3],
        &device,
    )
    .await?
    .with_grad()?;
    let gamma = Tensor::from_slice_on(&[0.7f32, 1.2, 0.9], &[3], &device)
        .await?
        .with_grad()?;
    let beta = Tensor::from_slice_on(&[0.1f32, -0.2, 0.3], &[3], &device)
        .await?
        .with_grad()?;
    let weight = Tensor::from_slice_on(&[0.1f32, -0.1, 0.2, -0.2, -0.1, 0.1], &[3, 2], &device)
        .await?
        .with_grad()?;
    let labels = Tensor::from_slice_on(&[0u32, 1, 0, 1], &[4], &device).await?;
    let seed = Tensor::from_slice_on(
        &[0.7f32, -0.2, 0.5, -0.8, 1.1, -0.4, 0.3, -0.9, 0.2, 1., -0.7, 0.6],
        &[4, 3],
        &device,
    )
    .await?;
    if trace {
        clumsy_training_phase(1);
    }
    let normalized = rms_norm(&layer_norm(&x, &gamma, &beta, 0.03).await?, &gamma, 0.03)
        .await?
        .softmax(-1)
        .await?;
    let norm_grads = backward(&normalized, Some(&seed), BackwardMode::Detached).await?;
    if trace {
        clumsy_training_phase(2);
    }
    let (dropped, replay) = Rng::new(42).dropout(&normalized, 0.25).await?;
    let logits = dropped.matmul(&weight, None).await?;
    if trace {
        clumsy_training_phase(3);
    }
    let loss = cross_entropy(&logits, &labels, -1, Reduction::Mean).await?;
    let grads = backward(&loss, None, BackwardMode::Detached).await?;
    if trace {
        clumsy_training_phase(4);
    }
    assert_eq!(replay.stream(), 0);
    let mut output = vec![loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec()];
    for t in [&x, &gamma, &beta, &weight] {
        output.push(
            grads
                .get(t)
                .unwrap()
                .unwrap()
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?
                .to_vec(),
        );
    }
    for t in [&x, &gamma, &beta] {
        output.push(
            norm_grads
                .get(t)
                .unwrap()
                .unwrap()
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?
                .to_vec(),
        );
    }
    assert!(output.iter().flatten().all(|v| v.is_finite()));
    Ok(output)
}
#[clumsy_compute_macros::test]
async fn cpu_composed_f32_training_and_optional_gradients() -> Result<()> {
    f32_composition(Device::Cpu, false).await?;
    let x = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[2, 3])?;
    let weight = Tensor::from_slice(&[1f32; 3], &[3])?;
    let bias = Tensor::from_slice(&[0f32; 3], &[3])?.with_grad()?;
    let grad = backward(
        &layer_norm(&x, &weight, &bias, 0.03).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    assert_eq!(grad.len().unwrap(), 1);
    assert_eq!(grad.get(&bias).unwrap().unwrap().as_slice::<f32>()?, [2.; 3]);
    let gamma = weight.with_grad()?;
    let grad = backward(&rms_norm(&x, &gamma, 0.03).await?, None, BackwardMode::Detached).await?;
    assert_eq!(grad.len().unwrap(), 1);
    assert!(grad.get(&gamma).unwrap().is_some());
    let nan = Tensor::from_slice(&[f32::NEG_INFINITY; 3], &[1, 3])?;
    assert!(nan.softmax(-1).await?.as_slice::<f32>()?.iter().all(|x| x.is_nan()));
    {
        clumsy_tensor::capture::with_capture(async {
            clumsy_tensor::capture::input("input", &x)?;
            clumsy_tensor::capture::input("weight", &weight)?;
            clumsy_tensor::capture::input("bias", &bias)?;
            layer_norm(&x, &weight, &bias, 0.03).await
        })
        .await?;
        assert!(
            clumsy_tensor::capture::with_capture(async {
                cross_entropy(&x, &Tensor::from_slice(&[0u32, 1], &[2])?, -1, Reduction::Mean).await
            })
            .await
            .is_err()
        );
    }
    Ok(())
}
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn native_composition(device: Device) -> Result<()> {
    let expected = f32_composition(Device::Cpu, false).await?;
    let output = f32_composition(device, true).await?;
    for (a, b) in output.iter().zip(expected) {
        close(
            &a.iter().map(|v| *v as f64).collect::<Vec<_>>(),
            &b.iter().map(|v| *v as f64).collect::<Vec<_>>(),
            2e-5,
        );
    }
    Ok(())
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA training families; native transfer audit markers"]
async fn cuda_composed_f32_training() -> Result<()> {
    native_composition(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP training families; native transfer audit markers"]
async fn hip_composed_f32_training() -> Result<()> {
    native_composition(Device::hip(0)?).await
}
