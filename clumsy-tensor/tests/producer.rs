use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::reduction;
use clumsy_tensor::operation::{
    self as api,
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    GradientSink,
    Operation,
    Saved,
    TensorOperation,
    Vjp,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    GradientSpec,
    OutputSpec,
    Result,
    Tensor,
    TensorError,
    ValueSpec,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    rc::Rc,
};

fn description(x: &ValueSpec) -> Result<OutputSpec> {
    let dims = x.layout.dims().collect::<Vec<_>>();
    let mut value = x.clone();
    value.layout = DynLayout::contiguous(&dims)?;
    value.offset = 0;
    let cotangent = match value.dtype {
        DType::F32 => GradientSpec::dense::<f32>(&dims, value.owner.clone())?,
        DType::F64 => GradientSpec::dense::<f64>(&dims, value.owner.clone())?,
        _ => anyhow::bail!("test operation supports F32/F64"),
    };
    Ok(OutputSpec {
        value,
        cotangent: Some(cotangent),
    })
}
fn same_gradient(x: &ValueSpec, g: &Option<GradientSpec>) -> Result<()> {
    anyhow::ensure!(
        g.as_ref().is_none_or(|g| g.dtype() == x.dtype),
        "test VJP needs same-type cotangents"
    );
    Ok(())
}
async fn host(t: &Tensor) -> Result<Vec<f64>> {
    let t = t.to_device(&Device::Cpu).await?;
    match t.dtype() {
        DType::F32 => Ok(t.as_slice::<f32>()?.iter().map(|v| f64::from(*v)).collect()),
        DType::F64 => Ok(t.as_slice::<f64>()?.to_vec()),
        _ => anyhow::bail!("unexpected test dtype"),
    }
}

struct Pair {
    calls: Rc<Cell<usize>>,
    drops: Rc<Cell<usize>>,
    handle: Rc<RefCell<Option<Saved>>>,
}
struct PairRule {
    x: Saved,
    square: Saved,
    calls: Rc<Cell<usize>>,
    drops: Rc<Cell<usize>>,
    _owned: Box<str>,
}
impl Drop for PairRule {
    fn drop(&mut self) {
        self.drops.set(self.drops.get() + 1);
    }
}
impl Operation for Pair {
    const KEY: &'static str = "test.square-cube";
    const INPUTS: &'static [&'static str] = &["x"];
    const OUTPUTS: &'static [&'static str] = &["square", "cube"];
}
impl TensorOperation<1, 2> for Pair {
    type Output = (Tensor, Tensor);
    type Backward = PairRule;
    fn resolve(&self, [x]: &[ValueSpec; 1], [g]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 2]> {
        same_gradient(x, g)?;
        Ok([description(x)?, description(x)?])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Self::Output, PairRule>> {
        let square = x.mul(x).await?;
        let cube = x.mul(&square).await?;
        cx.finish((square, cube), |save| {
            let square = save.output(0)?;
            *self.handle.borrow_mut() = Some(square.clone());
            Ok(PairRule {
                x: save.input(0)?,
                square,
                calls: self.calls,
                drops: self.drops,
                _owned: "non-Copy invocation".into(),
            })
        })
    }
}
impl Vjp<1, 2> for PairRule {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [ga, gb]: &[Option<&Tensor>; 2],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        self.calls.set(self.calls.get() + 1);
        if !needed {
            return Ok([Contribution::Unrequested]);
        }
        let a = if let Some(g) = ga {
            let value = g.mul(&cx.value(&self.x)?).await?;
            Some(value.add(&value).await?)
        } else {
            None
        };
        let b = if let Some(g) = gb {
            let value = g.mul(&cx.value(&self.square)?).await?;
            Some(value.add(&value).await?.add(&value).await?)
        } else {
            None
        };
        Ok([match (a, b) {
            (Some(a), Some(b)) => Contribution::Value(a.add(&b).await?),
            (Some(value), None) | (None, Some(value)) => Contribution::Value(value),
            (None, None) => Contribution::Zero,
        }])
    }
}
fn pair() -> Pair {
    Pair {
        calls: Rc::new(Cell::new(0)),
        drops: Rc::new(Cell::new(0)),
        handle: Rc::new(RefCell::new(None)),
    }
}

async fn composed(device: Device) -> Result<()> {
    let x = Tensor::from_slice_on(&[1f32, 2., 3.], &[3], &device)
        .await?
        .with_grad()?;
    let before = x.add(&x).await?;
    let op = pair();
    let calls = op.calls.clone();
    let drops = op.drops.clone();
    let (square, cube) = api::invoke(op, std::array::from_ref(&before)).await?;
    assert!(square.requires_grad() && cube.requires_grad());
    assert_ne!(square.id(), cube.id());
    let unused_consumer = square.exp().await?;
    let root = square.add(&cube).await?;
    let seed = Tensor::from_slice_on(&[2f32, 3., 4.], &[3], &device).await?;
    let mut store = backward(&root, Some(&seed), BackwardMode::Detached).await?;
    assert_eq!(calls.get(), 1);
    assert_eq!(host(store.get(&x)?.unwrap()).await?, [64., 336., 960.]);
    let held = store.get(&x)?.unwrap().clone();
    store.reset();
    store.accumulate(&root, Some(&seed)).await?;
    store.accumulate(&root, Some(&seed)).await?;
    assert_eq!(calls.get(), 3);
    assert_eq!(host(store.get(&x)?.unwrap()).await?, [128., 672., 1920.]);
    assert!(held.shares_storage(store.get(&x)?.unwrap()));
    drop(root);
    drop(square);
    drop(unused_consumer);
    assert_eq!(drops.get(), 0);
    let from_sibling = backward(&cube, None, BackwardMode::Detached).await?;
    assert_eq!(calls.get(), 4);
    assert_eq!(host(from_sibling.get(&x)?.unwrap()).await?, [24., 96., 216.]);
    drop(cube);
    assert_eq!(drops.get(), 1, "no producer/output-save cycle");
    device.synchronize().await
}
#[clumsy_compute_macros::test]
async fn cpu_producers_compose_once_and_retain_dropped_outputs() -> Result<()> {
    composed(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires existing CUDA arithmetic images, no new native custom kernel"]
async fn cuda_producers() -> Result<()> {
    composed(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires existing HIP arithmetic images, no new native custom kernel"]
async fn hip_producers() -> Result<()> {
    composed(Device::hip(0)?).await
}

#[clumsy_compute_macros::test]
async fn saved_output_provenance_supports_higher_derivatives_and_seed_dependencies() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3.], &[3])?.with_grad()?;
    let seed = Tensor::from_slice(&[2f64, 3., 4.], &[3])?.with_grad()?;
    let op = pair();
    let drops = op.drops.clone();
    let (a, b) = api::invoke(op, std::array::from_ref(&x)).await?;
    let first =
        clumsy_tensor::no_grad(async { backward(&a.add(&b).await?, Some(&seed), BackwardMode::Recorded).await }).await;
    // Build the loss before no_grad: graph mode cannot restore an unrecorded loss.
    assert!(first.is_err());
    let loss = a.add(&b).await?;
    let first = clumsy_tensor::no_grad(async { backward(&loss, Some(&seed), BackwardMode::Recorded).await }).await?;
    assert_eq!(host(first.get(&x)?.unwrap()).await?, [10., 48., 132.]);
    drop(loss);
    drop(a);
    drop(b);
    let second = backward(first.get(&x)?.unwrap(), None, BackwardMode::Recorded).await?;
    assert_eq!(host(second.get(&x)?.unwrap()).await?, [16., 42., 80.]);
    assert_eq!(host(second.get(&seed)?.unwrap()).await?, [5., 16., 33.]);
    let third = backward(second.get(&x)?.unwrap(), None, BackwardMode::Detached).await?;
    assert_eq!(host(third.get(&x)?.unwrap()).await?, [12., 18., 24.]);
    assert_eq!(host(third.get(&seed)?.unwrap()).await?, [8., 14., 20.]);
    assert_eq!(drops.get(), 0);
    drop(first);
    drop(second);
    assert_eq!(drops.get(), 1);
    Ok(())
}

struct Aliases {
    calls: Rc<Cell<usize>>,
}
impl Operation for Aliases {
    const KEY: &'static str = "test.alias-pair";
    const INPUTS: &'static [&'static str] = &["x"];
    const OUTPUTS: &'static [&'static str] = &["first", "second"];
}
impl TensorOperation<1, 2> for Aliases {
    type Output = (Tensor, Tensor);
    type Backward = Self;
    fn resolve(&self, [x]: &[ValueSpec; 1], [g]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 2]> {
        same_gradient(x, g)?;
        let spec = OutputSpec {
            value: x.clone(),
            cotangent: g.clone(),
        };
        Ok([spec.clone(), spec])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Self::Output, Self>> {
        cx.finish((x.clone(), x.clone()), |_| Ok(self))
    }
}
impl Vjp<1, 2> for Aliases {
    async fn gradients(
        &self,
        _: &BackwardContext<'_>,
        [a, b]: &[Option<&Tensor>; 2],
        _: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        self.calls.set(self.calls.get() + 1);
        Ok([match (a, b) {
            (Some(a), Some(b)) => Contribution::Value(a.add(b).await?),
            (Some(v), None) | (None, Some(v)) => Contribution::Value((*v).clone()),
            _ => Contribution::Zero,
        }])
    }
    fn supports_graph(&self) -> bool {
        true
    }
}
#[clumsy_compute_macros::test]
async fn repeated_output_positions_keep_distinct_ids_and_original_input_history() -> Result<()> {
    let leaf = Tensor::from_slice(&[1f64, 2., 3.], &[3])?.with_grad()?;
    let x = leaf.mul(&leaf).await?;
    let id = x.id();
    let calls = Rc::new(Cell::new(0));
    let (a, b) = api::invoke(Aliases { calls: calls.clone() }, std::array::from_ref(&x)).await?;
    assert!(a.shares_storage(&b) && a.shares_storage(&x));
    assert_ne!(a.id(), b.id());
    assert_eq!(x.id(), id);
    assert_ne!(a.id(), id);
    assert_ne!(b.id(), id);
    assert_eq!(
        host(
            backward(&a.add(&b).await?, None, BackwardMode::Detached)
                .await?
                .get(&leaf)?
                .unwrap()
        )
        .await?,
        [4., 8., 12.]
    );
    assert_eq!(calls.get(), 1);
    drop(a);
    assert_eq!(
        host(backward(&b, None, BackwardMode::Detached).await?.get(&leaf)?.unwrap()).await?,
        [2., 4., 6.]
    );
    assert_eq!(calls.get(), 2);
    Ok(())
}

struct Multiply {
    calls: Rc<Cell<usize>>,
}
struct MultiplyRule {
    a: Saved,
    b: Saved,
    calls: Rc<Cell<usize>>,
}
impl Operation for Multiply {
    const KEY: &'static str = "test.multiply";
    const INPUTS: &'static [&'static str] = &["lhs", "rhs"];
}
impl TensorOperation<2, 1> for Multiply {
    type Output = Tensor;
    type Backward = MultiplyRule;
    fn resolve(&self, [a, b]: &[ValueSpec; 2], g: &[Option<GradientSpec>; 2]) -> Result<[OutputSpec; 1]> {
        same_gradient(a, &g[0])?;
        same_gradient(b, &g[1])?;
        anyhow::ensure!(
            a.dtype == b.dtype && (a.layout.dims().eq(b.layout.dims()) || b.layout.rank() == 0),
            "test broadcast signature"
        );
        Ok([description(a)?])
    }
    async fn forward(self, [a, b]: &[Tensor; 2], cx: ForwardContext<'_>) -> Result<Forward<Tensor, MultiplyRule>> {
        cx.finish(a.mul(b).await?, |s| {
            Ok(MultiplyRule {
                a: s.input(0)?,
                b: s.input(1)?,
                calls: self.calls,
            })
        })
    }
}
impl Vjp<2, 1> for MultiplyRule {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [g]: &[Option<&Tensor>; 1],
        needed: [bool; 2],
    ) -> Result<[Contribution; 2]> {
        self.calls.set(self.calls.get() + 1);
        let a = cx.value(&self.a)?;
        let b = cx.value(&self.b)?;
        let mut result = [Contribution::Unrequested, Contribution::Unrequested];
        for (i, (input, other)) in [(&a, &b), (&b, &a)].into_iter().enumerate() {
            if needed[i] {
                result[i] = if let Some(g) = g {
                    Contribution::Value(
                        reduction::sum_to_shape(&g.mul(other).await?, &input.layout().dims().collect::<Vec<_>>())
                            .await?,
                    )
                } else {
                    Contribution::Zero
                };
            }
        }
        Ok(result)
    }
}
#[clumsy_compute_macros::test]
async fn custom_binary_preserves_repeated_inputs_broadcasts_and_frozen_roles() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3.], &[3])?.with_grad()?;
    let calls = Rc::new(Cell::new(0));
    let y = api::invoke(Multiply { calls: calls.clone() }, &[x.clone(), x.clone()]).await?;
    assert_eq!(
        host(backward(&y, None, BackwardMode::Detached).await?.get(&x)?.unwrap()).await?,
        [2., 4., 6.]
    );
    assert_eq!(calls.get(), 1);
    let weight = Tensor::from_slice(&[4f64], &[])?;
    let y = api::invoke(Multiply { calls: calls.clone() }, &[x.clone(), weight.clone()]).await?;
    let grads = backward(&y, None, BackwardMode::Detached).await?;
    assert_eq!(host(grads.get(&x)?.unwrap()).await?, [4.; 3]);
    assert!(grads.get(&weight)?.is_none());
    let weight = weight.with_grad()?;
    let y = api::invoke(Multiply { calls }, &[x.clone(), weight.clone()]).await?;
    assert_eq!(
        host(backward(&y, None, BackwardMode::Detached).await?.get(&weight)?.unwrap()).await?,
        [6.]
    );
    Ok(())
}

enum Fault {
    Missing,
    Foreign(Saved),
    Partial,
    Caught,
    Replace,
    ReplaceSame,
    ReplaceError,
    ReplacePanic,
    Auxiliary(Tensor),
}
struct Probe {
    fault: Fault,
    calls: Rc<Cell<usize>>,
}
struct ProbeRule {
    saved: Option<Saved>,
    fault: Fault,
    calls: Rc<Cell<usize>>,
}
impl Operation for Probe {
    const KEY: &'static str = "test.producer-failure";
    const INPUTS: &'static [&'static str] = &["x"];
}
impl TensorOperation<1, 1> for Probe {
    type Output = Tensor;
    type Backward = ProbeRule;
    fn resolve(&self, [x]: &[ValueSpec; 1], _: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        Ok([description(x)?])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Tensor, ProbeRule>> {
        cx.finish(x.copy().await?, |s| {
            let saved = Some(if let Fault::Auxiliary(ref value) = self.fault {
                s.auxiliary(value)
            } else {
                s.input(0)?
            });
            Ok(ProbeRule {
                saved,
                fault: self.fault,
                calls: self.calls,
            })
        })
    }
}
impl Vjp<1, 1> for ProbeRule {
    async fn write_gradients(
        &self,
        cx: &BackwardContext<'_>,
        _: &[Option<&Tensor>; 1],
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        match &self.fault {
            Fault::Missing => Ok(()),
            Fault::Foreign(saved) => {
                cx.value(saved)?;
                Ok(())
            }
            Fault::Partial => {
                sink.write(0, async |target, _| {
                    target.fill(7f64).await?;
                    anyhow::bail!("partial producer write")
                })
                .await
            }
            Fault::Caught => {
                let _ = sink
                    .write(0, async |target, _| {
                        target.fill(9f64).await?;
                        anyhow::bail!("caught producer write")
                    })
                    .await;
                Ok(())
            }
            Fault::Replace => {
                sink.write(0, async |target, _| {
                    *target = clumsy_tensor::TensorMut::from_slice(&[7f32], &[1])?;
                    Ok(())
                })
                .await
            }
            Fault::ReplaceSame => {
                sink.write(0, async |target, _| {
                    *target = clumsy_tensor::TensorMut::from_slice(&[7f64; 2], &[2])?;
                    Ok(())
                })
                .await
            }
            Fault::ReplaceError => {
                sink.write(0, async |target, _| {
                    *target = clumsy_tensor::TensorMut::from_slice(&[7f32], &[1])?;
                    anyhow::bail!("replacement then error")
                })
                .await
            }
            Fault::ReplacePanic => {
                sink.write(0, async |target, _| {
                    *target = clumsy_tensor::TensorMut::from_slice(&[7f32], &[1])?;
                    panic!("replacement then unwind")
                })
                .await
            }
            Fault::Auxiliary(_) => {
                cx.value(self.saved.as_ref().unwrap())?;
                sink.contribute(0, Contribution::Zero).await
            }
        }
    }
}
#[clumsy_compute_macros::test]
async fn saved_aliases_foreign_handles_and_failed_writes_obey_the_existing_store() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 3.], &[2])?.with_grad()?;
    let good = x.mul(&x).await?;
    let op = pair();
    let handle = op.handle.clone();
    let outputs = api::invoke(op, std::array::from_ref(&x)).await?;
    let saved = handle.borrow().as_ref().unwrap().clone();
    drop(outputs);
    let mut store = backward(&good, None, BackwardMode::Detached).await?;
    for fault in [Fault::Missing, Fault::Foreign(saved)] {
        let before = host(store.get(&x)?.unwrap()).await?;
        let bad = api::invoke(
            Probe {
                fault,
                calls: Rc::new(Cell::new(0)),
            },
            std::array::from_ref(&x),
        )
        .await?;
        assert!(store.accumulate(&bad, None).await.is_err());
        store.check_valid()?;
        assert_eq!(host(store.get(&x)?.unwrap()).await?, before);
    }
    let calls = Rc::new(Cell::new(0));
    let alias = store.get(&x)?.unwrap().clone();
    let bad = api::invoke(
        Probe {
            fault: Fault::Auxiliary(alias),
            calls: calls.clone(),
        },
        std::array::from_ref(&x),
    )
    .await?;
    let err = store.accumulate(&bad, None).await.unwrap_err();
    assert_eq!(err.downcast_ref::<TensorError>(), Some(&TensorError::AliasedMutation));
    assert_eq!(calls.get(), 0);
    store.check_valid()?;
    drop(bad);
    for fault in [
        Fault::Partial,
        Fault::Caught,
        Fault::Replace,
        Fault::ReplaceSame,
        Fault::ReplaceError,
        Fault::ReplacePanic,
    ] {
        let bad = api::invoke(
            Probe {
                fault,
                calls: Rc::new(Cell::new(0)),
            },
            std::array::from_ref(&x),
        )
        .await?;
        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            clumsy_runtime::block_on(store.accumulate(&bad, None))
        }));
        assert!(failure.is_err() || failure.unwrap().is_err());
        assert!(store.get(&x).is_err());
        assert!(store.accumulate(&good, None).await.is_err());
        store.reset();
        store.accumulate(&good, None).await?;
        assert_eq!(host(store.get(&x)?.unwrap()).await?, [4., 6.]);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn custom_capture_is_rejected_before_forward_and_inference_keeps_no_vjp() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 3.], &[2])?.with_grad()?;
    let op = pair();
    let drops = op.drops.clone();
    let handle = op.handle.clone();
    let output = clumsy_tensor::no_grad(async { api::invoke(op, std::array::from_ref(&x)).await }).await?;
    assert!(!output.0.requires_grad() && !output.1.requires_grad());
    assert!(handle.borrow().is_none());
    assert_eq!(drops.get(), 0);
    {
        let op = pair();
        let handle = op.handle.clone();
        let captured = clumsy_tensor::capture::with_capture(async {
            clumsy_tensor::capture::input("x", &x)?;
            assert!(api::invoke(op, std::array::from_ref(&x)).await.is_err());
            Ok(x.clone())
        })
        .await;
        assert!(captured.is_err());
        assert!(handle.borrow().is_none());
    }
    Ok(())
}

struct Tagged {
    reverse: bool,
}
struct TaggedOutput {
    tag: Tensor,
    square: Tensor,
    reverse: bool,
}
impl clumsy_tensor::TensorOutputs for TaggedOutput {
    fn visit(&self, visit: &mut dyn FnMut(&Tensor)) {
        visit(&self.tag);
        visit(&self.square);
    }
    fn visit_mut(&mut self, visit: &mut dyn FnMut(&mut Tensor)) {
        if self.reverse {
            visit(&mut self.square);
            visit(&mut self.tag);
        } else {
            visit(&mut self.tag);
            visit(&mut self.square);
        }
    }
}
struct TaggedRule(Saved);
impl Operation for Tagged {
    const KEY: &'static str = "test.tagged-square";
    const INPUTS: &'static [&'static str] = &["x"];
    const OUTPUTS: &'static [&'static str] = &["tag", "square"];
}
impl TensorOperation<1, 2> for Tagged {
    type Output = TaggedOutput;
    type Backward = TaggedRule;
    fn resolve(&self, [x]: &[ValueSpec; 1], [g]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 2]> {
        same_gradient(x, g)?;
        Ok([
            OutputSpec {
                value: ValueSpec::dense::<u8>(&[], x.owner.clone())?,
                cotangent: None,
            },
            description(x)?,
        ])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Self::Output, TaggedRule>> {
        let output = TaggedOutput {
            tag: Tensor::from_slice_on(&[1u8], &[], &x.device().to_owned()).await?,
            square: x.mul(x).await?,
            reverse: self.reverse,
        };
        cx.finish(output, |s| Ok(TaggedRule(s.input(0)?)))
    }
}
impl Vjp<1, 2> for TaggedRule {
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [tag, g]: &[Option<&Tensor>; 2],
        _: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        assert!(tag.is_none());
        Ok([if let Some(g) = g {
            let value = g.mul(&cx.value(&self.0)?).await?;
            Contribution::Value(value.add(&value).await?)
        } else {
            Contribution::Zero
        }])
    }
}
#[clumsy_compute_macros::test]
async fn nondifferentiable_first_output_and_custom_container_order_are_checked() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 3.], &[2])?.with_grad()?;
    let id = x.id();
    let output = api::invoke(Tagged { reverse: false }, std::array::from_ref(&x)).await?;
    assert!(!output.tag.requires_grad());
    assert!(output.square.requires_grad());
    assert_eq!(
        host(
            backward(&output.square, None, BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap()
        )
        .await?,
        [4., 6.]
    );
    let error = api::invoke(Tagged { reverse: true }, std::array::from_ref(&x))
        .await
        .err()
        .expect("bad visitor order");
    assert!(format!("{error:#}").contains("visitation order"));
    assert_eq!(x.id(), id);
    assert_eq!(host(&x).await?, [2., 3.]);
    Ok(())
}
