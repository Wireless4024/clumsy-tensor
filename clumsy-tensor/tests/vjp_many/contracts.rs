//! Prevalidation, fresh reverse stores, consumed replay state and higher-order orientation.
use super::*;
use clumsy_tensor::operation::checkpoint::region;
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::{
    self as api,
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    Operation,
    Saved,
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
    reverse: Cell<usize>,
    fail_at: Cell<usize>,
    replay_at: Cell<usize>,
    fault: Cell<u8>,
}
impl Calls {
    fn fail(&self) -> Result<()> {
        match self.fault.get() {
            1 => anyhow::bail!("reverse batch fixture error"),
            2 => panic!("reverse batch fixture unwind"),
            _ => Ok(()),
        }
    }
}
// Deliberately no Jvp implementation: both reverse modes must remain admitted.
struct Pair {
    calls: Rc<Calls>,
}
impl Operation for Pair {
    const KEY: &'static str = "test.vjp-many-pair";
    const INPUTS: &'static [&'static str] = &["x"];
    const OUTPUTS: &'static [&'static str] = &["double", "triple"];
}
impl TensorOperation<1, 2> for Pair {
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
impl Vjp<1, 2> for Pair {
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
        if self.calls.reverse.get() == self.calls.fail_at.get() {
            self.calls.fail()?;
        }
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
    fn counts(&self, want: (usize, usize, usize)) {
        assert_eq!((self.outer.get(), self.inner.get(), self.calls.reverse.get()), want);
    }
}
async fn fixture(dtype: DType, device: &Device, nested: bool) -> Result<Fixture> {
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
                api::invoke(Pair { calls: c.clone() }, q).await
            })
            .await
        })
        .await?
    } else {
        api::invoke(Pair { calls: calls.clone() }, &[q]).await?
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
    if hessian {
        products(graph, &f.loss, &inputs, &[&[one, zero], &[zero, one], &[zero, zero]]).await
    } else {
        batch(
            graph,
            &[&f.outputs[0], &f.outputs[1], &f.outputs[0]],
            &inputs,
            &[&[one, zero, one], &[zero, one, zero], &[zero, zero, zero]],
            REJECT,
        )
        .await
    }
}
pub(super) async fn shared(dtype: DType, device: &Device) -> Result<()> {
    for nested in [false, true] {
        for graph in [false, true] {
            for kind in 0..3 {
                let f = fixture(dtype, device, nested).await?;
                let one = creation::ones_like(&f.x).await?.with_grad()?;
                let zero = make(dtype, device, &[0.], &[]).await?.with_grad()?;
                let result = if kind == 2 {
                    let x = f.x.detach().with_grad()?;
                    let z = f.z.detach().with_grad()?;
                    batch(
                        graph,
                        &[&f.outputs[0], &f.outputs[1], &f.outputs[0]],
                        &[&x, &z],
                        &[&[&one, &zero, &one], &[&zero, &one, &zero], &[&zero, &zero, &zero]],
                        REJECT,
                    )
                    .await?
                } else {
                    request(&f, graph, kind == 1, &one, &zero).await?
                };
                // Reverse selection extracts coordinates; disconnected leaves do not prune the output walk.
                f.counts((
                    if nested { if kind == 1 { 5 } else { 4 } } else { 0 },
                    if nested { if kind == 1 { 9 } else { 7 } } else { 0 },
                    if kind == 1 { 4 } else { 3 },
                ));
                let expected = if kind == 1 {
                    [[450., 600.], [600., 200.], [0., 0.]]
                } else if kind == 0 {
                    [[12., 8.], [9., 6.], [0., 0.]]
                } else {
                    [[0.; 2]; 3]
                };
                assert_eq!(result.len(), 3);
                for (row, want) in result.iter().zip(expected) {
                    assert_eq!(row.len(), 2);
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

struct Stop {
    calls: Rc<Cell<usize>>,
}
impl Operation for Stop {
    const KEY: &'static str = "test.vjp-many-stop";
    const INPUTS: &'static [&'static str] = &["x"];
}
impl TensorOperation<1, 1> for Stop {
    type Output = Tensor;
    type Backward = Self;
    fn resolve(&self, [x]: &[ValueSpec; 1], [g]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        Ok([OutputSpec {
            value: x.clone(),
            cotangent: g.clone(),
        }])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Tensor, Self>> {
        cx.finish(x.clone(), |_| Ok(self))
    }
}
impl Vjp<1, 1> for Stop {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn gradients(
        &self,
        _: &BackwardContext<'_>,
        _: &[Option<&Tensor>; 1],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        self.calls.set(self.calls.get() + 1);
        Ok([if needed {
            Contribution::Zero
        } else {
            Contribution::Unrequested
        }])
    }
}
pub(super) async fn structural_replays(dtype: DType, device: &Device) -> Result<()> {
    for graph in [false, true] {
        let f = fixture(dtype, device, true).await?;
        let calls = Rc::new(Cell::new(0));
        let stop = api::invoke(Stop { calls: calls.clone() }, &[f.outputs[0].clone()]).await?;
        let one = creation::ones_like(&f.x).await?;
        let rows = batch(graph, &[&stop], &[&f.x, &f.z], &[&[&one], &[&one], &[&one]], REJECT).await?;
        f.counts((if graph { 4 } else { 1 }, if graph { 7 } else { 1 }, 0));
        assert_eq!(calls.get(), 3);
        for row in rows {
            for value in row {
                check(&value, &[0.]).await?;
                assert!(!value.requires_grad());
            }
        }
    }
    Ok(())
}

pub(super) async fn prevalidation(dtype: DType, device: &Device) -> Result<()> {
    let f = fixture(dtype, device, true).await?;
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
    let constant = output.detach();
    let bads: [(&[&Tensor], &[&Tensor]); 3] = [(&[], &[]), (&[&shape], &[&shape, &one]), (&[&wrong], &[&wrong, &one])];
    for graph in [false, true] {
        for (bad_seed, bad_direction) in bads {
            assert!(
                batch(graph, &[output], &inputs, &[&[&one], &[&one], bad_seed], REJECT)
                    .await
                    .is_err()
            );
            assert!(
                products(graph, &loss, &inputs, &[&[&one, &one], &[&one, &one], bad_direction])
                    .await
                    .is_err()
            );
            f.counts((1, 1, 0));
        }
        for bad in [&shape, &wrong] {
            assert!(
                batch(
                    graph,
                    &[output, &constant],
                    &inputs,
                    &[&[&one, &one], &[&one, bad]],
                    ALLOW
                )
                .await
                .is_err()
            );
            f.counts((1, 1, 0));
        }
        for result in [
            batch(graph, &[output], &inputs, &[], REJECT).await,
            products(graph, &loss, &inputs, &[]).await,
            batch(graph, &[], &inputs, &[&[]], REJECT).await,
            batch(graph, &[output], &[], &[&[&one]], REJECT).await,
            batch(graph, &[output], &[&f.x, &f.x], &[&[&one]], REJECT).await,
            batch(graph, &[&constant], &inputs, &[&[&one]], REJECT).await,
            batch(graph, &[&constant], &inputs, &[], ALLOW).await,
            products(graph, &loss.reshape(&[1])?, &inputs, &[&[&one, &one]]).await,
            products(graph, &loss.detach(), &inputs, &[&[&one, &one]]).await,
        ] {
            assert!(result.is_err());
            f.counts((1, 1, 0));
        }
        {
            assert!(
                clumsy_tensor::capture::with_capture(async {
                    batch(graph, &[output], &inputs, &[&[&one]], REJECT).await
                })
                .await
                .is_err()
            );
            assert!(
                clumsy_tensor::capture::with_capture(async { products(graph, &loss, &inputs, &[&[&one, &one]]).await })
                    .await
                    .is_err()
            );
            f.counts((1, 1, 0));
        }
    }
    if dtype == DType::F32 && matches!(device, Device::Cpu) {
        let mixed = one.with_grad_dtype(DType::F64)?;
        for graph in [false, true] {
            assert!(
                batch(graph, &[output], &inputs, &[&[&one], &[&mixed]], REJECT)
                    .await
                    .is_err()
            );
            assert!(
                batch(
                    graph,
                    &[output, &constant],
                    &inputs,
                    &[&[&one, &one], &[&one, &mixed]],
                    ALLOW
                )
                .await
                .is_err()
            );
            assert!(
                products(graph, &loss, &inputs, &[&[&one, &one], &[&mixed, &one]])
                    .await
                    .is_err()
            );
            f.counts((1, 1, 0));
        }
    }
    Ok(())
}

pub(super) async fn capabilities(dtype: DType, device: &Device) -> Result<()> {
    let f = fixture(dtype, device, false).await?;
    let one = creation::ones_like(&f.x).await?;
    for graph in [false, true] {
        let result = if graph {
            clumsy_tensor::autograd::jvp_many_graph(&[&f.outputs[0]], &[&f.x, &f.z], &[&[&one, &one]], REJECT).await
        } else {
            jvp_many(&[&f.outputs[0]], &[&f.x, &f.z], &[&[&one, &one]], REJECT).await
        };
        assert!(matches!(
            result.unwrap_err().downcast_ref::<TensorError>(),
            Some(TensorError::JvpNotSupported { .. })
        ));
        f.counts((0, 0, 0));
    }
    let unsupported = super::unsupported::terminal_only(&f.outputs[0]).await?;
    let terminal = batch(false, &[&unsupported], &[&f.x, &f.z], &[&[&one]], REJECT).await?;
    check(&terminal[0][0], &[6.]).await?;
    check(&terminal[0][1], &[4.]).await?;
    f.calls.reverse.set(0);
    for constants in [REJECT, ALLOW] {
        assert!(matches!(
            batch(
                true,
                &[&f.outputs[1], &unsupported],
                &[&f.x, &f.z],
                &[&[&one, &one]],
                constants
            )
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
            Some(TensorError::HigherOrderNotSupported { .. })
        ));
        f.counts((0, 0, 0));
    }
    for graph in [false, true] {
        assert!(
            products(graph, &unsupported, &[&f.x, &f.z], &[&[&one, &one]])
                .await
                .is_err()
        );
        f.counts((0, 0, 0));
    }
    Ok(())
}

// A nonconservative declared gradient distinguishes transform orientation.
// This is a custom-gradient strategy witness, not an asymmetric smooth Hessian.
struct Declared;
struct DeclaredBackward {
    inputs: [Saved; 2],
}
impl Operation for Declared {
    const KEY: &'static str = "test.vjp-many-declared-gradient";
    const INPUTS: &'static [&'static str] = &["a", "b"];
}
impl TensorOperation<2, 1> for Declared {
    type Output = Tensor;
    type Backward = DeclaredBackward;
    fn resolve(&self, [a, _]: &[ValueSpec; 2], [g, _]: &[Option<GradientSpec>; 2]) -> Result<[OutputSpec; 1]> {
        Ok([OutputSpec {
            value: a.clone(),
            cotangent: g.clone(),
        }])
    }
    async fn forward(self, [a, b]: &[Tensor; 2], cx: ForwardContext<'_>) -> Result<Forward<Tensor, DeclaredBackward>> {
        cx.finish(a.add(b).await?, |save| {
            Ok(DeclaredBackward {
                inputs: [save.input(0)?, save.input(1)?],
            })
        })
    }
}
impl Vjp<2, 1> for DeclaredBackward {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [seed]: &[Option<&Tensor>; 1],
        needed: [bool; 2],
    ) -> Result<[Contribution; 2]> {
        let a = cx.value(&self.inputs[0])?;
        let b = cx.value(&self.inputs[1])?;
        let rows = [
            a.add(&b.add(&b).await?).await?,
            a.add(&a)
                .await?
                .add(&a)
                .await?
                .add(&b.add(&b).await?.add(&b).await?.add(&b).await?)
                .await?,
        ];
        let mut result = [Contribution::Unrequested, Contribution::Unrequested];
        for i in 0..2 {
            if needed[i] {
                result[i] = if let Some(seed) = seed {
                    Contribution::Value(rows[i].mul(seed).await?)
                } else {
                    Contribution::Zero
                };
            }
        }
        Ok(result)
    }
}
pub(super) async fn orientation(dtype: DType, device: &Device) -> Result<()> {
    let a = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let b = make(dtype, device, &[3.], &[]).await?.with_grad()?;
    let loss = api::invoke(Declared, &[a.clone(), b.clone()]).await?;
    let u = make(dtype, device, &[5.], &[]).await?.with_grad()?;
    let w = make(dtype, device, &[7.], &[]).await?.with_grad()?;
    let one = creation::ones_like(&a).await?;
    let zero = make(dtype, device, &[0.], &[]).await?;
    let directions: [&[&Tensor]; 3] = [&[&one, &zero], &[&zero, &one], &[&u, &w]];
    for graph in [false, true] {
        let rows = products(graph, &loss, &[&a, &b], &directions).await?;
        for (row, want) in rows.iter().zip([[1., 2.], [3., 4.], [26., 38.]]) {
            for (v, n) in row.iter().zip(want) {
                check(v, &[n]).await?;
            }
        }
        if graph {
            let next = grad(&rows[2][0], &[&u, &w]).await?;
            check(&next[0], &[1.]).await?;
            check(&next[1], &[3.]).await?;
        }
    }
    let forward = hvp_forward_many(&loss, &[&a, &b], &directions).await?;
    for (row, want) in forward.iter().zip([[1., 3.], [2., 4.], [19., 43.]]) {
        for (v, n) in row.iter().zip(want) {
            check(v, &[n]).await?;
        }
    }
    Ok(())
}

async fn failures(dtype: DType, device: &Device) -> Result<()> {
    for graph in [false, true] {
        for hessian in [false, true] {
            for replay in [false, true] {
                for fault in [1, 2] {
                    let f = fixture(dtype, device, true).await?;
                    let one = creation::ones_like(&f.x).await?;
                    let zero = make(dtype, device, &[0.], &[]).await?;
                    f.calls.fault.set(fault);
                    if replay {
                        f.calls.replay_at.set(if hessian { 4 } else { 3 });
                    } else {
                        f.calls.fail_at.set(if hessian { 3 } else { 2 });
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
                        if replay {
                            if hessian { 2 } else { 1 }
                        } else if hessian {
                            3
                        } else {
                            2
                        },
                    ));
                    assert!(f.x.sqr().await?.requires_grad());
                    f.calls.fault.set(0);
                    f.calls.fail_at.set(0);
                    f.calls.replay_at.set(0);
                    f.calls.reverse.set(0);
                    let before = (f.outer.get(), f.inner.get());
                    let result = request(&f, graph, hessian, &one, &zero).await?;
                    assert_eq!(result.len(), 3);
                    check(&result[0][0], &[if hessian { 450. } else { 12. }]).await?;
                    check(&result[2][0], &[0.]).await?;
                    f.counts((
                        before.0 + if hessian { 4 } else { 3 },
                        before.1 + if hessian { 8 } else { 6 },
                        if hessian { 4 } else { 3 },
                    ));
                }
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_all_seed_metadata_precedes_replay_and_callbacks() -> Result<()> {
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
async fn cpu_structural_zero_and_numeric_zero_have_distinct_replay_contracts() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        structural_replays(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_reverse_capability_does_not_require_jvp() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        capabilities(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_declared_gradient_reverse_and_forward_orientation() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        orientation(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_later_row_errors_panics_restore_recording_and_retry() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        failures(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
