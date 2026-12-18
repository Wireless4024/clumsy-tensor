#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    GradStore,
    Result,
    Tensor,
    transfer,
};

fn owners() -> Result<Vec<Device>> {
    let mut owners = vec![Device::Cpu];
    #[cfg(feature = "cuda")]
    {
        owners.push(Device::cuda(0)?);
        owners.push(Device::cuda(0)?);
    }
    #[cfg(feature = "hip")]
    {
        owners.push(Device::hip(0)?);
        owners.push(Device::hip(0)?);
    }
    Ok(owners)
}
async fn f64_values(value: &Tensor) -> Result<Vec<f64>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
async fn gradient(store: &GradStore, leaf: &Tensor, want: &[f64]) -> Result<()> {
    let value = store.get(leaf)?.expect("original leaf gradient");
    assert!(value.device().same_device(&leaf.device()));
    assert_eq!(value.start_offset(), 0);
    assert!(value.layout().is_contiguous());
    assert_eq!(value.storage().num_bytes(), want.len() * 8);
    assert_eq!(f64_values(value).await?, want);
    Ok(())
}
struct Triple;
impl clumsy_tensor::operation::Operation for Triple {
    const KEY: &'static str = "test.transfer.triple";
    const INPUTS: &'static [&'static str] = &["input"];
}
impl clumsy_tensor::operation::TensorOperation<1, 1> for Triple {
    type Output = Tensor;
    type Backward = Self;
    fn resolve(
        &self,
        [x]: &[clumsy_tensor::ValueSpec; 1],
        g: &[Option<clumsy_tensor::GradientSpec>; 1],
    ) -> Result<[clumsy_tensor::OutputSpec; 1]> {
        Ok([clumsy_tensor::OutputSpec {
            value: clumsy_tensor::ValueSpec::dense::<f64>(&x.layout.dims().collect::<Vec<_>>(), x.owner.clone())?,
            cotangent: g[0].clone(),
        }])
    }
    async fn forward(
        self,
        [x]: &[Tensor; 1],
        context: clumsy_tensor::operation::ForwardContext<'_>,
    ) -> Result<clumsy_tensor::operation::Forward<Tensor, Self>> {
        context.finish(x.add(x).await?.add(x).await?, |_| Ok(self))
    }
}
impl clumsy_tensor::operation::Vjp<1, 1> for Triple {
    async fn gradients(
        &self,
        _: &clumsy_tensor::operation::BackwardContext<'_>,
        [g]: &[Option<&Tensor>; 1],
        [needed]: [bool; 1],
    ) -> Result<[clumsy_tensor::operation::Contribution; 1]> {
        use clumsy_tensor::operation::Contribution;
        Ok([if !needed {
            Contribution::Unrequested
        } else if let Some(g) = g {
            Contribution::Value(g.add(g).await?.add(g).await?)
        } else {
            Contribution::Zero
        }])
    }
    fn supports_graph(&self) -> bool {
        true
    }
}
async fn explicit(origin: &Device, target: &Device) -> Result<()> {
    let parent = Tensor::from_slice_on(&[99f32, 1., 2., 3., 4., 88.], &[6], origin).await?;
    let x = parent
        .view(DynLayout::strided(&[2, 2], &[1, 2])?, 1)?
        .with_grad_dtype(DType::F64)?;
    let same = x.to_device(origin).await?;
    assert_eq!(same.id(), x.id());
    assert!(same.shares_storage(&x));
    let y = x.to_device(target).await?;
    assert_ne!(y.id(), x.id());
    assert!(y.requires_grad());
    assert_eq!(y.layout(), x.layout());
    assert_eq!(y.start_offset(), 1);
    assert_eq!(y.storage().num_bytes(), 24);
    assert!(y.device().same_device(&target.as_ref()));
    assert!(!y.shares_storage(&x));
    assert_eq!(y.gradient_spec().unwrap().dtype(), DType::F64);
    let y = y.to_dtype(DType::F64).await?;
    let loss = y.mul(&y).await?.sum(.., false).await?;
    let mut store = backward(&loss, None, BackwardMode::Detached).await?;
    gradient(&store, &x, &[2., 6., 4., 8.]).await?;
    let held = store.get(&x)?.unwrap().clone();
    store.reset();
    store.accumulate(&loss, None).await?;
    store.accumulate(&loss, None).await?;
    gradient(&store, &x, &[4., 12., 8., 16.]).await?;
    assert!(held.shares_storage(store.get(&x)?.unwrap()));
    assert_eq!(
        parent.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [99., 1., 2., 3., 4., 88.]
    );
    // Reverse transfer packs a seed view's LOGICAL values, not its unrelated backing.
    let seed = Tensor::from_slice_on(&[99f64, 1., 2., 3., 4., 88.], &[6], target)
        .await?
        .view(DynLayout::strided(&[2, 2], &[1, 2])?, 1)?;
    let moved = x.to_device(target).await?;
    gradient(
        &backward(&moved, Some(&seed), BackwardMode::Detached).await?,
        &x,
        &[1., 3., 2., 4.],
    )
    .await?;
    // The same reverse edge participates in graph-producing backward. Seed and
    // original-input dependencies must survive without consulting auto-transfer.
    let x = Tensor::from_slice_on(&[2f64, 3.], &[2], origin).await?.with_grad()?;
    let y = x.to_device(target).await?;
    let seed = Tensor::from_slice_on(&[3f64, 4.], &[2], target).await?.with_grad()?;
    let first = backward(&y.mul(&y).await?, Some(&seed), BackwardMode::Recorded).await?;
    gradient(&first, &x, &[12., 24.]).await?;
    let second = backward(first.get(&x)?.unwrap(), None, BackwardMode::Detached).await?;
    gradient(&second, &x, &[6., 8.]).await?;
    gradient(&second, &seed, &[4., 6.]).await?;
    Ok(())
}
async fn implicit(origin: &Device, target: &Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[1f64, 2., 3., 4., 5., 6.], &[2, 3], target)
        .await?
        .with_grad()?;
    let b = Tensor::from_slice_on(&[2f64, 3., 4.], &[3], origin)
        .await?
        .with_grad()?;
    assert!(x.mul(&b).await.is_err());
    transfer::set_auto_transfer(true);
    let y = x.mul(&b).await?.add(&x.mul(&b).await?).await?;
    transfer::set_auto_transfer(false);
    assert!(y.device().same_device(&target.as_ref()));
    let first = backward(&y, None, BackwardMode::Detached).await?;
    gradient(&first, &x, &[4., 6., 8., 4., 6., 8.]).await?;
    gradient(&first, &b, &[10., 14., 18.]).await?;
    let w = Tensor::from_slice_on(&[1f64, 2., 3., 4., 5., 6.], &[3, 2], origin)
        .await?
        .with_grad()?;
    transfer::set_auto_transfer(true);
    let y = x.matmul(&w, None).await?;
    transfer::set_auto_transfer(false);
    let g = backward(&y, None, BackwardMode::Detached).await?;
    gradient(&g, &x, &[3., 7., 11., 3., 7., 11.]).await?;
    gradient(&g, &w, &[5., 5., 7., 7., 9., 9.]).await?;
    // Explicit group/custom-op preparation works with permission OFF and records
    // its own edges. An opaque forward must not be the place to hide preparation.
    let prepared = transfer::prepare_inputs(std::slice::from_ref(&b), target).await?;
    assert_eq!(prepared.transferred_bytes(), 24);
    let g = backward(&x.mul(&prepared.as_ref()[0]).await?, None, BackwardMode::Detached).await?;
    gradient(&g, &b, &[5., 7., 9.]).await?;
    let custom = clumsy_tensor::operation::invoke(Triple, &[prepared.as_ref()[0].clone()]).await?;
    gradient(
        &backward(&x.mul(&custom).await?, None, BackwardMode::Detached).await?,
        &b,
        &[15., 21., 27.],
    )
    .await?;
    Ok(())
}
async fn close(actual: &Tensor, expected: &Tensor) -> Result<()> {
    let a = f64_values(actual).await?;
    let e = f64_values(expected).await?;
    assert_eq!(a.len(), e.len());
    for (a, e) in a.into_iter().zip(e) {
        assert!((a - e).abs() <= 2e-11 * (1. + e.abs()), "{a} != {e}");
    }
    Ok(())
}
async fn families(origin: &Device, target: &Device) -> Result<()> {
    use clumsy_tensor::{
        Conv1dConfig,
        Conv2dConfig,
        ConvTranspose1dConfig,
        ConvTranspose2dConfig,
    };
    let x = Tensor::from_slice_on(&[1f64, 2., 3., 4.], &[1, 1, 2, 2], target)
        .await?
        .with_grad()?;
    let w = Tensor::from_slice_on(&[2f64], &[1, 1, 1, 1], origin)
        .await?
        .with_grad()?;
    assert!(spatial::conv2d(&x, &w, Conv2dConfig::default()).await.is_err());
    transfer::set_auto_transfer(true);
    let a = spatial::conv2d(&x, &w, Conv2dConfig::default()).await?;
    let b = spatial::conv_transpose2d(&x, &w, ConvTranspose2dConfig::default()).await?;
    let c = spatial::conv1d(
        &x.reshape(&[1, 1, 4])?,
        &w.reshape(&[1, 1, 1])?,
        Conv1dConfig::default(),
    )
    .await?;
    let d = spatial::conv_transpose1d(
        &x.reshape(&[1, 1, 4])?,
        &w.reshape(&[1, 1, 1])?,
        ConvTranspose1dConfig::default(),
    )
    .await?;
    transfer::set_auto_transfer(false);
    for value in [a, b, c, d] {
        assert!(value.device().same_device(&target.as_ref()));
        let g = backward(&value, None, BackwardMode::Detached).await?;
        gradient(&g, &x, &[2.; 4]).await?;
        gradient(&g, &w, &[10.]).await?;
    }
    let x = Tensor::from_slice_on(&[1f64, 2., 3., 4., 5., 6.], &[2, 3], target)
        .await?
        .with_grad()?;
    let other = Tensor::from_slice_on(&[10f64, 20., 30.], &[3], origin)
        .await?
        .with_grad()?;
    let mask = Tensor::from_slice_on(&[1u8, 0, 1], &[3], origin).await?;
    let indices = Tensor::from_slice_on(&[2u32, 0, 2], &[3], origin).await?;
    transfer::set_auto_transfer(true);
    let selected = mask.where_cond(&x, &other).await?;
    let indexed = x.index_select(&indices, 1).await?;
    let gathered = x.gather(&indices.reshape(&[1, 3])?, 1).await?;
    transfer::set_auto_transfer(false);
    assert!(selected.device().same_device(&target.as_ref()));
    let g = backward(&selected, None, BackwardMode::Detached).await?;
    gradient(&g, &x, &[1., 0., 1., 1., 0., 1.]).await?;
    gradient(&g, &other, &[0., 2., 0.]).await?;
    gradient(
        &backward(&indexed, None, BackwardMode::Detached).await?,
        &x,
        &[1., 0., 2., 1., 0., 2.],
    )
    .await?;
    gradient(
        &backward(&gathered, None, BackwardMode::Detached).await?,
        &x,
        &[1., 0., 2., 0., 0., 0.],
    )
    .await?;
    let base = Tensor::from_slice_on(&[10f64, 20., 30.], &[1, 3], target)
        .await?
        .with_grad()?;
    let source = Tensor::from_slice_on(&[1f64, 2., 3.], &[1, 3], origin)
        .await?
        .with_grad()?;
    transfer::set_auto_transfer(true);
    let a = base.scatter(&indices.reshape(&[1, 3])?, &source, 1).await?;
    let b = base.scatter_add(&indices.reshape(&[1, 3])?, &source, 1).await?;
    let c = base.index_add(&indices, &source, 1).await?;
    transfer::set_auto_transfer(false);
    assert!(a.device().same_device(&target.as_ref()));
    let g = backward(&a, None, BackwardMode::Detached).await?;
    gradient(&g, &base, &[0., 1., 0.]).await?;
    gradient(&g, &source, &[0., 1., 1.]).await?;
    for y in [b, c] {
        let g = backward(&y, None, BackwardMode::Detached).await?;
        gradient(&g, &base, &[1.; 3]).await?;
        gradient(&g, &source, &[1.; 3]).await?;
    }
    let weight = Tensor::from_slice_on(&[1f64, 2., 3.], &[3], origin)
        .await?
        .with_grad()?;
    let bias = Tensor::from_slice_on(&[0.5f64; 3], &[3], origin).await?.with_grad()?;
    let labels = Tensor::from_slice_on(&[0u32, 2], &[2], origin).await?;
    let reference_x = Tensor::from_slice(&[1f64, 2., 3., 4., 5., 6.], &[2, 3])?.with_grad()?;
    let reference_w = Tensor::from_slice(&[1f64, 2., 3.], &[3])?.with_grad()?;
    let reference_b = Tensor::from_slice(&[0.5f64; 3], &[3])?.with_grad()?;
    use clumsy_tensor::operation::normalization::{
        layer_norm,
        rms_norm,
    };
    for layer in [false, true] {
        transfer::set_auto_transfer(true);
        let y = if layer {
            layer_norm(&x, &weight, &bias, 1e-5).await?
        } else {
            rms_norm(&x, &weight, 1e-5).await?
        };
        transfer::set_auto_transfer(false);
        let r = if layer {
            layer_norm(&reference_x, &reference_w, &reference_b, 1e-5).await?
        } else {
            rms_norm(&reference_x, &reference_w, 1e-5).await?
        };
        close(&y, &r).await?;
        let g = backward(&y, None, BackwardMode::Detached).await?;
        let expected = backward(&r, None, BackwardMode::Detached).await?;
        for (actual, reference) in [(&x, &reference_x), (&weight, &reference_w)] {
            let actual_g = g.get(actual)?.unwrap();
            assert!(actual_g.device().same_device(&actual.device()));
            close(actual_g, expected.get(reference)?.unwrap()).await?;
        }
        if layer {
            close(g.get(&bias)?.unwrap(), expected.get(&reference_b)?.unwrap()).await?;
        }
    }
    transfer::set_auto_transfer(true);
    let y = cross_entropy(&x, &labels, -1, Reduction::None).await?;
    transfer::set_auto_transfer(false);
    let r = cross_entropy(
        &reference_x,
        &Tensor::from_slice(&[0u32, 2], &[2])?,
        -1,
        Reduction::None,
    )
    .await?;
    close(&y, &r).await?;
    close(
        backward(&y, None, BackwardMode::Detached).await?.get(&x)?.unwrap(),
        backward(&r, None, BackwardMode::Detached)
            .await?
            .get(&reference_x)?
            .unwrap(),
    )
    .await?;
    Ok(())
}
async fn empty_and_preflight() -> Result<()> {
    let devices = [
        #[cfg(feature = "cuda")]
        Device::cuda_with_images(0, Vec::new())?,
        #[cfg(feature = "hip")]
        Device::hip_with_images(0, Vec::new())?,
    ];
    for device in &devices {
        let x = Tensor::from_slice::<f32>(&[], &[2, 0, 3])?.with_grad_dtype(DType::F64)?;
        let y = x.to_device(device).await?;
        let seed = Tensor::from_slice_on::<f64>(&[], &[2, 0, 3], device).await?;
        gradient(&backward(&y, Some(&seed), BackwardMode::Detached).await?, &x, &[]).await?;
        #[cfg(not(feature = "built-in"))]
        {
            let input = Tensor::from_slice_on(&[1f64, 2.], &[1, 1, 2], device).await?;
            let weight = Tensor::from_slice(&[1f64], &[1, 1, 1])?.with_grad()?;
            transfer::set_auto_transfer(true);
            let result = spatial::conv1d(&input, &weight, clumsy_tensor::Conv1dConfig::default()).await;
            transfer::set_auto_transfer(false);
            assert!(
                result.is_err(),
                "missing target image must not fall back to CPU numerical execution"
            );
        }
        let x = Tensor::from_slice_on::<f32>(&[], &[2, 0, 3], device)
            .await?
            .with_grad_dtype(DType::F64)?;
        let y = x.to_device(&Device::Cpu).await?;
        let seed = Tensor::from_slice::<f64>(&[], &[2, 0, 3])?;
        gradient(&backward(&y, Some(&seed), BackwardMode::Detached).await?, &x, &[]).await?;
        {
            let result = clumsy_tensor::capture::with_capture(async {
                clumsy_tensor::capture::input("x", &x)?;
                assert!(x.to_device(&Device::Cpu).await.is_err());
                Ok(x.clone())
            })
            .await;
            assert!(result.is_err());
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires native owners; run without built-in images"]
async fn empty_transfers_need_no_numerical_images() -> Result<()> {
    empty_and_preflight().await
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn clumsy_transfer_phase(phase: u32, metadata_bytes: usize) {
    std::hint::black_box((phase, metadata_bytes));
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "bounded driver-level copy audit on both vendors, no timing claim"]
async fn transfer_copy_observation() -> Result<()> {
    let cuda = Device::cuda(0)?;
    let hip = Device::hip(0)?;
    let (origin, target) = if std::env::var("CLUMSY_TRANSFER_AUDIT").as_deref() == Ok("hip-to-cuda") {
        (&hip, &cuda)
    } else {
        (&cuda, &hip)
    };
    let x = Tensor::from_slice_on(&[1f32; 85], &[17, 5], target).await?;
    let b = Tensor::from_slice_on(&[99f32, 1., 2., 3., 4., 5., 88.], &[7], origin)
        .await?
        .view(DynLayout::contiguous(&[5])?, 1)?
        .with_grad()?;
    let seed = Tensor::from_slice_on(&[1f32; 85], &[17, 5], target).await?;
    let forward_metadata = clumsy_kernels::binary::prepare(x.layout(), b.layout())?
        .metadata()
        .len()
        * 8;
    let backward_metadata = clumsy_kernels::reduce::PreparedReduce::new(seed.layout(), &[5])?
        .metadata()
        .len()
        * 8;
    transfer::set_auto_transfer(true);
    clumsy_transfer_phase(1, forward_metadata);
    let y = x.add(&b).await?;
    clumsy_transfer_phase(0, 0);
    transfer::set_auto_transfer(false);
    clumsy_transfer_phase(2, backward_metadata);
    let gradients = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    clumsy_transfer_phase(0, 0);
    assert_eq!(
        gradients
            .get(&b)?
            .unwrap()
            .detach()
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [17.; 5]
    );
    let bad_weight = Tensor::from_slice_on(&[1u32], &[1, 1, 1], origin).await?;
    let input = x.reshape(&[1, 1, 85])?;
    transfer::set_auto_transfer(true);
    clumsy_transfer_phase(3, 0);
    assert!(
        spatial::conv1d(&input, &bad_weight, clumsy_tensor::Conv1dConfig::default())
            .await
            .is_err()
    );
    clumsy_transfer_phase(0, 0);
    transfer::set_auto_transfer(false);
    clumsy_transfer_phase(4, 0);
    assert_eq!(y.to_device(target).await?.id(), y.id());
    clumsy_transfer_phase(0, 0);
    let moved = b.to_device(target).await?;
    let seed = seed.view(DynLayout::contiguous(&[5])?, 3)?;
    clumsy_transfer_phase(5, 0);
    let gradients = backward(&moved, Some(&seed), BackwardMode::Detached).await?;
    clumsy_transfer_phase(0, 0);
    assert_eq!(
        gradients
            .get(&b)?
            .unwrap()
            .detach()
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [1.; 5]
    );
    println!(
        "TRANSFER_COPY_CONTROL: forward backing=28 bytes; reduced/packed reverse domain=20 bytes; full output=340 bytes"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires available CPU/CUDA/HIP owners and matching data/arity/reduce/NN images"]
async fn directed_transfer_vjps_preserve_logical_contracts_and_original_owners() -> Result<()> {
    transfer::set_auto_transfer(false);
    let owners = owners()?;
    let mut pairs = 0;
    for origin in &owners {
        for target in &owners {
            if !origin.same_device(target) {
                explicit(origin, target).await?;
                implicit(origin, target).await?;
                families(origin, target).await?;
                pairs += 1;
            }
        }
    }
    assert_eq!(pairs, owners.len() * (owners.len() - 1));
    empty_and_preflight().await?;
    println!(
        "TRANSFER_BACKWARD_PASS directed_owner_pairs={pairs}; explicit, implicit, families, views, precision, reuse and higher derivatives"
    );
    Ok(())
}
