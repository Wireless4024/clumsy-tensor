//! Batch prevalidation, shared producers, consumed checkpoint plans and recovery.
use super::*;
use clumsy_tensor::operation::checkpoint::region;
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::{
    self as api,
    BackwardContext,
    Contribution,
    DerivativeContext,
    Forward,
    ForwardContext,
    Jvp,
    Operation,
    TensorOperation,
    Vjp,
};
use clumsy_tensor::{
    GradientSpec,
    OutputSpec,
    ValueSpec,
};
use std::{
    cell::Cell,
    rc::Rc,
};

#[derive(Default)]
struct Calls {
    forward: Cell<usize>,
    reverse: Cell<usize>,
    fail_at: Cell<usize>,
    replay_at: Cell<usize>,
    fault: Cell<u8>,
}
impl Calls {
    fn fail(&self) -> Result<()> {
        match self.fault.get() {
            1 => anyhow::bail!("batch fixture error"),
            2 => panic!("batch fixture unwind"),
            _ => Ok(()),
        }
    }
}
struct Pair<const MODE: u8> {
    calls: Rc<Calls>,
}
impl<const MODE: u8> Operation for Pair<MODE> {
    const KEY: &'static str = "test.jvp-many-pair";
    const INPUTS: &'static [&'static str] = &["x"];
    const OUTPUTS: &'static [&'static str] = &["double", "triple"];
}
impl<const MODE: u8> TensorOperation<1, 2> for Pair<MODE> {
    type Output = [Tensor; 2];
    type Backward = Self;
    fn resolve(&self, [x]: &[ValueSpec; 1], [g]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 2]> {
        let s = OutputSpec {
            value: x.clone(),
            cotangent: g.clone(),
        };
        Ok([s.clone(), s])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Self::Output, Self>> {
        cx.finish([x.add(x).await?, x.add(x).await?.add(x).await?], |_| Ok(self))
    }
}
impl<const MODE: u8> Vjp<1, 2> for Pair<MODE> {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn gradients(
        &self,
        _: &BackwardContext<'_>,
        g: &[Option<&Tensor>; 2],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        self.calls.reverse.set(self.calls.reverse.get() + 1);
        if !needed {
            return Ok([Contribution::Unrequested]);
        }
        let a = match g[0] {
            Some(g) => Some(g.add(g).await?),
            None => None,
        };
        let b = match g[1] {
            Some(g) => Some(g.add(g).await?.add(g).await?),
            None => None,
        };
        Ok([match (a, b) {
            (Some(a), Some(b)) => Contribution::Value(a.add(&b).await?),
            (Some(a), None) | (None, Some(a)) => Contribution::Value(a),
            _ => Contribution::Zero,
        }])
    }
}
impl<const MODE: u8> Jvp<1, 2> for Pair<MODE> {
    fn supports_graph(&self) -> bool {
        MODE != 1
    }
    async fn tangents(&self, _: &DerivativeContext<'_>, [t]: &[Option<&Tensor>; 1]) -> Result<[Option<Tensor>; 2]> {
        self.calls.forward.set(self.calls.forward.get() + 1);
        if self.calls.forward.get() == self.calls.fail_at.get() {
            self.calls.fail()?;
        }
        Ok(match t {
            Some(t) => [Some(t.add(t).await?), Some(t.add(t).await?.add(t).await?)],
            None => [None, None],
        })
    }
}
fn spec(dtype: DType, device: &Device) -> Result<OutputSpec> {
    Ok(match dtype {
        DType::F32 => OutputSpec {
            value: ValueSpec::dense::<f32>(&[], device.clone())?,
            cotangent: Some(GradientSpec::dense::<f32>(&[], device.clone())?),
        },
        DType::F64 => OutputSpec {
            value: ValueSpec::dense::<f64>(&[], device.clone())?,
            cotangent: Some(GradientSpec::dense::<f64>(&[], device.clone())?),
        },
        _ => unreachable!(),
    })
}
struct Fixture {
    x: Tensor,
    z: Tensor,
    outputs: [Tensor; 2],
    loss: Tensor,
    calls: Rc<Calls>,
    outer: Rc<Cell<usize>>,
    inner: Rc<Cell<usize>>,
}
impl Fixture {
    fn counts(&self, want: (usize, usize, usize, usize)) {
        assert_eq!(
            (
                self.outer.get(),
                self.inner.get(),
                self.calls.forward.get(),
                self.calls.reverse.get()
            ),
            want
        );
    }
}
async fn fixture<const MODE: u8>(dtype: DType, device: &Device, nested: bool) -> Result<Fixture> {
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let z = make(dtype, device, &[3.], &[]).await?.with_grad()?;
    let q = x.mul(&z).await?;
    let calls = Rc::new(Calls::default());
    let outer = Rc::new(Cell::new(0));
    let inner = Rc::new(Cell::new(0));
    let outputs = if nested {
        let c = calls.clone();
        let a = outer.clone();
        let b = inner.clone();
        let description = spec(dtype, device)?;
        region(&[q], [description.clone(), description.clone()], async move |q| {
            a.set(a.get() + 1);
            if a.get() == c.replay_at.get() {
                c.fail()?;
            }
            let c = c.clone();
            let b = b.clone();
            region(q, [description.clone(), description.clone()], async move |q| {
                b.set(b.get() + 1);
                api::invoke(Pair::<MODE> { calls: c.clone() }, q).await
            })
            .await
        })
        .await?
    } else {
        api::invoke(Pair::<MODE> { calls: calls.clone() }, &[q]).await?
    };
    let loss = outputs[0].add(&outputs[1]).await?.sqr().await?;
    Ok(Fixture {
        x,
        z,
        outputs,
        loss,
        calls,
        outer,
        inner,
    })
}
async fn request(f: &Fixture, graph: bool, hessian: bool, one: &Tensor, zero: &Tensor) -> Result<Vec<Vec<Tensor>>> {
    let inputs = [&f.x, &f.z];
    let directions: [&[&Tensor]; 3] = [&[one, zero], &[zero, one], &[zero, zero]];
    if hessian {
        products(graph, &f.loss, &inputs, &directions).await
    } else {
        batch(
            graph,
            &[&f.outputs[0], &f.outputs[1], &f.outputs[0]],
            &inputs,
            &directions,
            REJECT,
        )
        .await
    }
}
pub(super) async fn shared(dtype: DType, device: &Device) -> Result<()> {
    for nested in [false, true] {
        for graph in [false, true] {
            for kind in 0..3 {
                let f = fixture::<0>(dtype, device, nested).await?;
                let one = creation::ones_like(&f.x).await?.with_grad()?;
                let zero = make(dtype, device, &[0.], &[]).await?.with_grad()?;
                let result = if kind == 2 {
                    let x = f.x.detach().with_grad()?;
                    let z = f.z.detach().with_grad()?;
                    batch(
                        graph,
                        &[&f.outputs[0], &f.outputs[1], &f.outputs[0]],
                        &[&x, &z],
                        &[&[&one, &zero], &[&zero, &one], &[&zero, &zero]],
                        REJECT,
                    )
                    .await?
                } else {
                    request(&f, graph, kind == 1, &one, &zero).await?
                };
                f.counts((
                    if nested { if kind == 1 { 5 } else { 4 } } else { 0 },
                    if nested { if kind == 1 { 9 } else { 7 } } else { 0 },
                    if kind == 2 { 0 } else { 3 },
                    usize::from(kind == 1),
                ));
                let expected = if kind == 1 {
                    vec![vec![450., 600.], vec![600., 200.], vec![0., 0.]]
                } else if kind == 0 {
                    vec![vec![6., 9., 6.], vec![4., 6., 4.], vec![0., 0., 0.]]
                } else {
                    vec![vec![0.; 3]; 3]
                };
                assert_eq!(result.len(), 3);
                for (row, want) in result.iter().zip(expected) {
                    assert_eq!(row.len(), want.len());
                    for (value, want) in row.iter().zip(want) {
                        check(value, &[want]).await?;
                        if !graph {
                            assert!(!value.requires_grad());
                        }
                    }
                }
                if graph && kind == 1 {
                    check(&grad(&result[2][0], &[&zero]).await?[0], &[1050.]).await?;
                    check(&grad(&result[0][0], &[&one]).await?[0], &[450.]).await?;
                }
            }
        }
    }
    Ok(())
}

pub(super) async fn prevalidation(dtype: DType, device: &Device) -> Result<()> {
    let f = fixture::<0>(dtype, device, true).await?;
    let one = creation::ones_like(&f.x).await?;
    let shape = one.reshape(&[1])?;
    let wrong = make(
        if dtype == DType::F32 { DType::F64 } else { DType::F32 },
        &Device::Cpu,
        &[1.],
        &[],
    )
    .await?;
    let inputs = [&f.x, &f.z];
    let loss = f.loss.clone();
    let output = &f.outputs[0];
    let bads: [&[&Tensor]; 3] = [&[], &[&shape, &one], &[&wrong, &one]];
    for graph in [false, true] {
        for bad in bads {
            let directions: [&[&Tensor]; 3] = [&[&one, &one], &[&one, &one], bad];
            assert!(batch(graph, &[output], &inputs, &directions, REJECT).await.is_err());
            assert!(products(graph, &loss, &inputs, &directions).await.is_err());
            f.counts((1, 1, 0, 0));
        }
        for result in [
            batch(graph, &[output], &inputs, &[], REJECT).await,
            products(graph, &loss, &inputs, &[]).await,
            batch(graph, &[], &inputs, &[&[&one, &one]], REJECT).await,
            batch(graph, &[output], &[], &[&[]], REJECT).await,
            batch(graph, &[output], &[&f.x, &f.x], &[&[&one, &one]], REJECT).await,
            batch(graph, &[&output.detach()], &inputs, &[&[&one, &one]], REJECT).await,
            batch(graph, &[&output.detach()], &inputs, &[], ALLOW).await,
            products(graph, &loss.reshape(&[1])?, &inputs, &[&[&one, &one]]).await,
            products(graph, &loss.detach(), &inputs, &[&[&one, &one]]).await,
        ] {
            assert!(result.is_err());
            f.counts((1, 1, 0, 0));
        }
        {
            assert!(
                clumsy_tensor::capture::with_capture(async {
                    batch(graph, &[output], &inputs, &[&[&one, &one]], REJECT).await
                })
                .await
                .is_err()
            );
            assert!(
                clumsy_tensor::capture::with_capture(async { products(graph, &loss, &inputs, &[&[&one, &one]]).await })
                    .await
                    .is_err()
            );
            f.counts((1, 1, 0, 0));
        }
    }
    if dtype == DType::F32 && matches!(device, Device::Cpu) {
        let mixed = one.with_grad_dtype(DType::F64)?;
        for graph in [false, true] {
            let directions: [&[&Tensor]; 2] = [&[&one, &one], &[&mixed, &one]];
            assert!(batch(graph, &[output], &inputs, &directions, REJECT).await.is_err());
            assert!(products(graph, &loss, &inputs, &directions).await.is_err());
            f.counts((1, 1, 0, 0));
        }
    }
    Ok(())
}

pub(super) async fn capabilities(dtype: DType, device: &Device) -> Result<()> {
    let f = fixture::<1>(dtype, device, false).await?;
    let one = creation::ones_like(&f.x).await?;
    let zero = make(dtype, device, &[0.], &[]).await?;
    request(&f, false, false, &one, &zero).await?;
    assert_eq!(f.calls.forward.get(), 3);
    f.calls.forward.set(0);
    assert!(matches!(
        request(&f, true, false, &one, &zero)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::JvpNotSupported { graph: true, .. })
    ));
    f.counts((0, 0, 0, 0));
    // A supported derivative DAG need not retain its terminal-only primal producer.
    let linear = f.outputs[0].add(&f.outputs[1]).await?;
    for graph in [false, true] {
        f.calls.reverse.set(0);
        let result = products(graph, &linear, &[&f.x, &f.z], &[&[&one, &zero], &[&zero, &one]]).await?;
        check(&result[0][0], &[0.]).await?;
        check(&result[0][1], &[5.]).await?;
        check(&result[1][0], &[5.]).await?;
        check(&result[1][1], &[0.]).await?;
        f.counts((0, 0, 0, 1));
    }
    f.calls.reverse.set(0);
    assert!(matches!(
        request(&f, true, true, &one, &zero)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::JvpNotSupported { graph: true, .. })
    ));
    f.counts((0, 0, 0, 1));
    let x = f.x.detach().with_grad()?;
    let calls = Rc::new(Calls::default());
    let [good, _] = api::invoke(Pair::<0> { calls: calls.clone() }, std::array::from_ref(&x)).await?;
    let count = Rc::new(Cell::new(0));
    let c = count.clone();
    let [bad, _] = region(
        std::array::from_ref(&f.x),
        [spec(dtype, device)?, spec(dtype, device)?],
        async move |[x]| {
            c.set(c.get() + 1);
            Ok([x.sqr().await?, super::unsupported::terminal_only(x).await?])
        },
    )
    .await?;
    for graph in [false, true] {
        assert!(
            batch(graph, &[&good, &bad], &[&x], &[&[&one], &[&zero]], REJECT)
                .await
                .is_err()
        );
        assert_eq!(calls.forward.get(), 0);
    }
    assert_eq!(
        count.get(),
        3,
        "first lane preflight checks even an unused differentiable checkpoint slot"
    );
    Ok(())
}

async fn failures(dtype: DType, device: &Device) -> Result<()> {
    for graph in [false, true] {
        for hessian in [false, true] {
            for replay in [false, true] {
                for fault in [1, 2] {
                    let f = fixture::<0>(dtype, device, true).await?;
                    let one = creation::ones_like(&f.x).await?;
                    let zero = make(dtype, device, &[0.], &[]).await?;
                    f.calls.fault.set(fault);
                    if replay {
                        f.calls.replay_at.set(if hessian { 4 } else { 3 });
                    } else {
                        f.calls.fail_at.set(2);
                    }
                    clumsy_tensor::no_grad(async {
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            clumsy_runtime::block_on(async { request(&f, graph, hessian, &one, &zero).await })
                        }));
                        if fault == 2 {
                            assert!(result.is_err());
                        } else {
                            assert!(result.unwrap().is_err());
                        }
                        assert!(!f.x.sqr().await?.requires_grad());
                        Ok::<_, clumsy_tensor::Error>(())
                    })
                    .await?;
                    f.counts((
                        if hessian { 4 } else { 3 },
                        if replay {
                            if hessian { 5 } else { 3 }
                        } else if hessian {
                            7
                        } else {
                            5
                        },
                        if replay { 1 } else { 2 },
                        usize::from(hessian),
                    ));
                    assert!(f.x.sqr().await?.requires_grad());
                    f.calls.fault.set(0);
                    f.calls.fail_at.set(0);
                    f.calls.replay_at.set(0);
                    f.calls.forward.set(0);
                    f.calls.reverse.set(0);
                    let before = (f.outer.get(), f.inner.get());
                    let result = request(&f, graph, hessian, &one, &zero).await?;
                    assert_eq!(result.len(), 3);
                    check(&result[0][0], &[if hessian { 450. } else { 6. }]).await?;
                    check(&result[2][0], &[0.]).await?;
                    f.counts((
                        before.0 + if hessian { 4 } else { 3 },
                        before.1 + if hessian { 8 } else { 6 },
                        3,
                        usize::from(hessian),
                    ));
                }
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_all_direction_metadata_precedes_replay_and_callbacks() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        prevalidation(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_shared_outputs_nested_checkpoints_and_one_joint_gradient() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        shared(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_primal_and_derivative_capabilities_remain_distinct() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        capabilities(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_later_lane_errors_panics_restore_recording_and_retry() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        failures(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
