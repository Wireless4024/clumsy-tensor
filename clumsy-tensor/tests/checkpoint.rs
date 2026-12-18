use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::{
    self as op,
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    Operation,
    TensorOperation,
    Vjp,
    checkpoint::{
        inferred_region,
        region,
    },
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    GradStore,
    GradientSpec,
    OutputSpec,
    Result,
    Tensor,
    ValueSpec,
};
use std::{
    cell::Cell,
    rc::Rc,
};

fn spec(shape: &[usize], owner: &Device) -> Result<OutputSpec> {
    Ok(OutputSpec {
        value: ValueSpec::dense::<f64>(shape, owner.clone())?,
        cotangent: Some(GradientSpec::dense::<f64>(shape, owner.clone())?),
    })
}
async fn read(t: &Tensor) -> Result<Vec<f64>> {
    Ok(t.detach()
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
async fn grad(g: &GradStore, x: &Tensor, want: &[f64]) -> Result<()> {
    let value = g.get(x)?.expect("original input gradient");
    assert!(value.device().same_device(&x.device()));
    assert_eq!(read(value).await?, want);
    Ok(())
}
struct Pair {
    calls: Rc<Cell<usize>>,
}
impl Operation for Pair {
    const KEY: &'static str = "test.checkpoint.pair";
    const INPUTS: &'static [&'static str] = &["x"];
    const OUTPUTS: &'static [&'static str] = &["double", "triple"];
}
impl TensorOperation<1, 2> for Pair {
    type Output = [Tensor; 2];
    type Backward = Self;
    fn resolve(&self, [x]: &[ValueSpec; 1], [g]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 2]> {
        let s = OutputSpec {
            value: ValueSpec::dense::<f64>(&x.layout.dims().collect::<Vec<_>>(), x.owner.clone())?,
            cotangent: g.clone(),
        };
        Ok([s.clone(), s])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Self::Output, Self>> {
        cx.finish([x.add(x).await?, x.add(x).await?.add(x).await?], |_| Ok(self))
    }
}
impl Vjp<1, 2> for Pair {
    async fn gradients(
        &self,
        _: &BackwardContext<'_>,
        g: &[Option<&Tensor>; 2],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        self.calls.set(self.calls.get() + 1);
        if !needed {
            return Ok([Contribution::Unrequested]);
        }
        let a = if let Some(g) = g[0] {
            Some(g.add(g).await?)
        } else {
            None
        };
        let b = if let Some(g) = g[1] {
            Some(g.add(g).await?.add(g).await?)
        } else {
            None
        };
        Ok([match (a, b) {
            (Some(a), Some(b)) => Contribution::Value(a.add(&b).await?),
            (Some(a), None) | (None, Some(a)) => Contribution::Value(a),
            _ => Contribution::Zero,
        }])
    }
}
async fn composed(device: Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[2f64, 3.], &[2], &device).await?.with_grad()?;
    let calls = Rc::new(Cell::new(0));
    let forwards = Rc::new(Cell::new(0));
    let c = calls.clone();
    let f = forwards.clone();
    let specifications = [spec(&[2], &device)?, spec(&[2], &device)?];
    let [a, b] = region(std::array::from_ref(&x), specifications.clone(), async move |x| {
        f.set(f.get() + 1);
        op::invoke(Pair { calls: c.clone() }, x).await
    })
    .await?;
    assert_eq!(forwards.get(), 1);
    assert_eq!(calls.get(), 0);
    let seed = Tensor::from_slice_on(&[2f64, -1.], &[2], &device).await?;
    let loss = a.mul(&seed).await?.add(&b).await?.sum(.., false).await?;
    let mut store = backward(&loss, None, BackwardMode::Detached).await?;
    grad(&store, &x, &[7., 1.]).await?;
    assert_eq!(forwards.get(), 2);
    assert_eq!(calls.get(), 1, "one shared inner VJP for both roots");
    store.reset();
    store.accumulate(&loss, None).await?;
    store.accumulate(&loss, None).await?;
    grad(&store, &x, &[14., 2.]).await?;
    assert_eq!(calls.get(), 3);
    assert!(backward(&loss, None, BackwardMode::Recorded).await.is_err());
    assert_eq!(
        forwards.get(),
        5,
        "Graph preflight replays once to discover the unsupported inner VJP"
    );
    drop(loss);
    drop(b);
    grad(&backward(&a, None, BackwardMode::Detached).await?, &x, &[2., 2.]).await?;
    assert_eq!(calls.get(), 4);
    // Repeated output handles and dependent roots accumulate before their common
    // producer runs, including a root that is itself an ancestor of another.
    let [a, b] = region(std::array::from_ref(&x), specifications.clone(), async |[x]| {
        let y = x.mul(x).await?;
        Ok([y.clone(), y])
    })
    .await?;
    grad(
        &backward(&a.add(&b).await?, None, BackwardMode::Detached).await?,
        &x,
        &[8., 12.],
    )
    .await?;
    let [a, b] = region(std::array::from_ref(&x), specifications, async |[x]| {
        let a = x.mul(x).await?;
        let b = a.mul(x).await?;
        Ok([a, b])
    })
    .await?;
    grad(
        &backward(&a.add(&b).await?, None, BackwardMode::Detached).await?,
        &x,
        &[16., 33.],
    )
    .await?;
    // Independent per-port leaves prevent f(x,x) counting the accumulated local
    // gradient once for each original input position.
    let [y] = region(&[x.clone(), x.clone()], [spec(&[2], &device)?], async |[a, b]| {
        Ok([a.mul(b).await?])
    })
    .await?;
    grad(&backward(&y, None, BackwardMode::Detached).await?, &x, &[4., 6.]).await?;
    let frozen = x.detach();
    let [y] = region(&[x.clone(), frozen], [spec(&[2], &device)?], async |[a, b]| {
        Ok([a.mul(b).await?])
    })
    .await?;
    grad(&backward(&y, None, BackwardMode::Detached).await?, &x, &[2., 3.]).await?;
    let unused = Tensor::from_slice_on(&[9f64], &[], &device).await?.with_grad()?;
    let [y] = region(&[x.clone(), unused.clone()], [spec(&[2], &device)?], async |[a, _]| {
        Ok([a.mul(a).await?])
    })
    .await?;
    let g = backward(&y, None, BackwardMode::Detached).await?;
    grad(&g, &x, &[4., 6.]).await?;
    grad(&g, &unused, &[0.]).await?;
    let [y] = region(std::array::from_ref(&x), [spec(&[2], &device)?], async |[x]| {
        Ok([x.detach()])
    })
    .await?;
    grad(&backward(&y, None, BackwardMode::Detached).await?, &x, &[0., 0.]).await?;
    // Nested boundaries use the same replay/traversal, not a separate scheduler.
    let inner = spec(&[2], &device)?;
    let [y] = region(std::array::from_ref(&x), [inner.clone()], async move |x| {
        let [y] = region(x, [inner.clone()], async |[x]| Ok([x.mul(x).await?])).await?;
        Ok([y.mul(&x[0]).await?])
    })
    .await?;
    grad(&backward(&y, None, BackwardMode::Detached).await?, &x, &[12., 27.]).await?;
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_replay_preserves_multi_output_and_boundary_gradients() -> Result<()> {
    composed(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA arithmetic images"]
async fn cuda_replay_preserves_multi_output_and_boundary_gradients() -> Result<()> {
    composed(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP arithmetic images"]
async fn hip_replay_preserves_multi_output_and_boundary_gradients() -> Result<()> {
    composed(Device::hip(0)?).await
}

#[clumsy_compute_macros::test]
async fn output_contracts_preserve_views_and_independent_cotangent_precision() -> Result<()> {
    let x = Tensor::from_slice(&[9f32, 2., 3., 4., 5., 9.], &[6])?
        .view(DynLayout::strided(&[2, 2], &[1, 2])?, 1)?
        .with_grad_dtype(DType::F64)?;
    let [y] = region(std::array::from_ref(&x), [spec(&[2, 2], &Device::Cpu)?], async |[x]| {
        let y = x.to_dtype(DType::F64).await?;
        Ok([y.mul(&y).await?])
    })
    .await?;
    grad(
        &backward(&y, None, BackwardMode::Detached).await?,
        &x,
        &[4., 8., 6., 10.],
    )
    .await?;
    let x = Tensor::from_slice::<f64>(&[], &[2, 0, 3])?.with_grad()?;
    let [y] = region(
        std::array::from_ref(&x),
        [spec(&[2, 0, 3], &Device::Cpu)?],
        async |[x]| Ok([x.mul(x).await?]),
    )
    .await?;
    grad(&backward(&y, None, BackwardMode::Detached).await?, &x, &[]).await?;
    let x = Tensor::from_slice(&[2f64, 3.], &[2])?.with_grad()?;
    let mask = Tensor::from_slice(&[1u8, 0], &[2])?;
    let descriptions = [
        OutputSpec {
            value: ValueSpec::of(&mask),
            cotangent: None,
        },
        spec(&[2], &Device::Cpu)?,
    ];
    let [discrete, y] = region(&[x.clone(), mask], descriptions, async |[x, mask]| {
        Ok([mask.clone(), x.mul(x).await?])
    })
    .await?;
    assert!(!discrete.requires_grad());
    grad(&backward(&y, None, BackwardMode::Detached).await?, &x, &[4., 6.]).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn inferred_region_takes_output_contracts_from_its_forward() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 3.], &[2])?.with_grad()?;
    let frozen = Tensor::from_slice(&[5f64, 7.], &[2])?;
    let forwards = Rc::new(Cell::new(0));
    let f = forwards.clone();
    // A slice of ports and no declarations: the recorded forward supplies both contracts.
    let [square, scaled] = inferred_region(&[x.clone(), frozen], async move |ports| {
        f.set(f.get() + 1);
        Ok([ports[0].mul(&ports[0]).await?, ports[0].mul(&ports[1]).await?])
    })
    .await?;
    assert_eq!(forwards.get(), 1);
    assert_eq!(read(&square).await?, [4., 9.]);
    assert_eq!(scaled.gradient_spec().map(|g| g.dtype()), Some(DType::F64));
    grad(
        &backward(&square.add(&scaled).await?, None, BackwardMode::Detached).await?,
        &x,
        &[9., 13.],
    )
    .await?;
    assert_eq!(forwards.get(), 2);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "native empty domains without numerical images"]
async fn empty_checkpoint_domains_need_no_images() -> Result<()> {
    let owners = [
        #[cfg(feature = "cuda")]
        Device::cuda_with_images(0, Vec::new())?,
        #[cfg(feature = "hip")]
        Device::hip_with_images(0, Vec::new())?,
    ];
    for owner in owners {
        let x = Tensor::from_slice_on::<f32>(&[], &[2, 0, 3], &owner)
            .await?
            .with_grad_dtype(DType::F64)?;
        let description = OutputSpec {
            value: ValueSpec::of(&x),
            cotangent: x.gradient_spec(),
        };
        let [y] = region(std::array::from_ref(&x), [description], async |[x]| Ok([x.clone()])).await?;
        let seed = Tensor::from_slice_on::<f64>(&[], &[2, 0, 3], &owner).await?;
        grad(&backward(&y, Some(&seed), BackwardMode::Detached).await?, &x, &[]).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn replay_errors_unwinds_and_hidden_inputs_do_not_publish_partial_windows() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 3.], &[2])?.with_grad()?;
    let mode = Rc::new(Cell::new(0));
    let m = mode.clone();
    let [y] = region(
        std::array::from_ref(&x),
        [spec(&[2], &Device::Cpu)?],
        async move |[x]| match m.get() {
            1 => anyhow::bail!("intentional replay error"),
            2 => panic!("intentional replay unwind"),
            3 => Ok([x.sum(.., false).await?]),
            _ => Ok([x.mul(x).await?]),
        },
    )
    .await?;
    let mut store = backward(&x.mul(&x).await?, None, BackwardMode::Detached).await?;
    mode.set(1);
    assert!(store.accumulate(&y, None).await.is_err());
    grad(&store, &x, &[4., 6.]).await?;
    // Add contributes to x before replay, so a subsequent replay failure makes
    // the entire accumulation window invalid, not just the local recomputation.
    let loss = y.add(&x).await?;
    assert!(store.accumulate(&loss, None).await.is_err());
    assert!(store.check_valid().is_err());
    store.reset();
    mode.set(2);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| clumsy_runtime::block_on(
            store.accumulate(&loss, None)
        )))
        .is_err()
    );
    assert!(store.check_valid().is_err());
    store.reset();
    mode.set(3);
    assert!(store.accumulate(&loss, None).await.is_err());
    assert!(store.check_valid().is_err());
    store.reset();
    mode.set(0);
    store.accumulate(&loss, None).await?;
    grad(&store, &x, &[5., 7.]).await?;
    let hidden = x.mul(&x).await?;
    let [bad] = region(
        std::array::from_ref(&x),
        [spec(&[2], &Device::Cpu)?],
        async move |[x]| Ok([x.mul(&hidden).await?]),
    )
    .await?;
    assert!(
        format!("{:#}", backward(&bad, None, BackwardMode::Detached).await.unwrap_err())
            .contains("hidden tracked value")
    );
    // The original save inventory sees all boundary values before writes.
    let alias = store.get(&x)?.unwrap().clone();
    let [bad] = region(&[x.clone(), alias], [spec(&[2], &Device::Cpu)?], async |[a, b]| {
        Ok([a.mul(b).await?])
    })
    .await?;
    store.reset();
    assert!(store.accumulate(&bad, None).await.is_err());
    assert!(store.check_valid().is_ok());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn inactive_recording_and_capture_have_explicit_boundaries() -> Result<()> {
    let x = Tensor::from_slice(&[2f64], &[])?.with_grad()?;
    let count = Rc::new(Cell::new(0));
    let c = count.clone();
    let [y] = clumsy_tensor::no_grad(async {
        region(
            std::array::from_ref(&x),
            [spec(&[], &Device::Cpu)?],
            async move |[x]| {
                c.set(c.get() + 1);
                Ok([x.clone()])
            },
        )
        .await
    })
    .await?;
    assert!(!y.requires_grad());
    assert_eq!(count.get(), 1);
    assert_eq!(Rc::strong_count(&count), 1);
    {
        let c = count.clone();
        let result = clumsy_tensor::capture::with_capture(async {
            clumsy_tensor::capture::input("x", &x)?;
            assert!(
                region(
                    std::array::from_ref(&x),
                    [spec(&[], &Device::Cpu)?],
                    async move |[x]| {
                        c.set(c.get() + 1);
                        Ok([x.clone()])
                    }
                )
                .await
                .is_err()
            );
            Ok(x.clone())
        })
        .await;
        assert!(result.is_err());
        assert_eq!(count.get(), 1);
    }
    Ok(())
}
