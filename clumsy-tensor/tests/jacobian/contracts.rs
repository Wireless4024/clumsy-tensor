//! Complete metadata checks, capability separation, replay counts and unwind recovery.
use super::*;
use clumsy_tensor::operation::checkpoint::region;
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
            1 => anyhow::bail!("Jacobian fixture error"),
            2 => panic!("Jacobian fixture unwind"),
            _ => Ok(()),
        }
    }
}
struct Pair<const MODE: u8> {
    calls: Rc<Calls>,
}
impl<const MODE: u8> Operation for Pair<MODE> {
    const KEY: &'static str = "test.jacobian-pair";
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
        MODE != 3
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
async fn tangent(calls: &Calls, [t]: &[Option<&Tensor>; 1]) -> Result<[Option<Tensor>; 2]> {
    calls.forward.set(calls.forward.get() + 1);
    if calls.forward.get() == calls.fail_at.get() {
        calls.fail()?;
    }
    Ok(match t {
        Some(t) => [Some(t.add(t).await?), Some(t.add(t).await?.add(t).await?)],
        None => [None, None],
    })
}
impl Jvp<1, 2> for Pair<0> {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn tangents(&self, _: &DerivativeContext<'_>, t: &[Option<&Tensor>; 1]) -> Result<[Option<Tensor>; 2]> {
        tangent(&self.calls, t).await
    }
}
impl Jvp<1, 2> for Pair<1> {
    async fn tangents(&self, _: &DerivativeContext<'_>, t: &[Option<&Tensor>; 1]) -> Result<[Option<Tensor>; 2]> {
        tangent(&self.calls, t).await
    }
}
// Pair<2> and Pair<3> deliberately have no JVP implementation.
fn spec(dtype: DType, device: &Device, dims: &[usize]) -> Result<OutputSpec> {
    Ok(match dtype {
        DType::F32 => OutputSpec {
            value: ValueSpec::dense::<f32>(dims, device.clone())?,
            cotangent: Some(GradientSpec::dense::<f32>(dims, device.clone())?),
        },
        DType::F64 => OutputSpec {
            value: ValueSpec::dense::<f64>(dims, device.clone())?,
            cotangent: Some(GradientSpec::dense::<f64>(dims, device.clone())?),
        },
        _ => unreachable!(),
    })
}
struct Fixture {
    x: Tensor,
    z: Tensor,
    outputs: [Tensor; 2],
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
    async fn request(&self, forward: bool, graph: bool) -> Result<Vec<Vec<Tensor>>> {
        jac(
            forward,
            graph,
            &[&self.outputs[0], &self.outputs[1], &self.outputs[0]],
            &[&self.x, &self.z],
            REJECT,
        )
        .await
    }
    fn sweeps(&self, forward: bool) -> usize {
        if forward {
            self.x.numel() + self.z.numel()
        } else {
            3 * self.outputs[0].numel()
        }
        .max(1)
    }
}
async fn fixture<const MODE: u8>(dtype: DType, device: &Device, nested: bool, domain: u8) -> Result<Fixture> {
    let empty = domain == 1 || domain == 2;
    let dims = if domain == 0 {
        &[][..]
    } else if empty {
        &[0][..]
    } else {
        &[1][..]
    };
    let x = make(dtype, device, if empty { &[] } else { &[2.] }, dims)
        .await?
        .with_grad()?;
    let z = make(dtype, device, if empty { &[] } else { &[3.] }, dims)
        .await?
        .with_grad()?;
    // Pair declares dense outputs; canonicalize the empty slice's layout first.
    let q = x.mul(&z).await?;
    let q = if domain == 2 {
        q.sum(.., false).await?
    } else if domain == 3 {
        q.narrow(0, 0, 0)?.reshape(&[0])?
    } else {
        q
    };
    let calls = Rc::new(Calls::default());
    let outer = Rc::new(Cell::new(0));
    let inner = Rc::new(Cell::new(0));
    let outputs = if nested {
        let c = calls.clone();
        let a = outer.clone();
        let b = inner.clone();
        let description = spec(dtype, device, &q.layout().dims().collect::<Vec<_>>())?;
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
    Ok(Fixture {
        x,
        z,
        outputs,
        calls,
        outer,
        inner,
    })
}
pub(super) async fn shared(dtype: DType, device: &Device) -> Result<()> {
    for domain in 0..4 {
        for forward in [true, false] {
            for graph in [false, true] {
                let f = fixture::<0>(dtype, device, true, domain).await?;
                let k = f.sweeps(forward);
                let result = f.request(forward, graph).await?;
                f.counts((
                    1 + k,
                    1 + 2 * k,
                    if forward { k } else { 0 },
                    if forward { 0 } else { k },
                ));
                if domain == 0 {
                    for (row, wants) in result.iter().zip([[6., 4.], [9., 6.], [6., 4.]]) {
                        for (v, w) in row.iter().zip(wants) {
                            check(v, &[], &[w]).await?;
                        }
                    }
                } else {
                    assert!(result.iter().flatten().all(Tensor::is_empty));
                }
            }
        }
    }
    for forward in [true, false] {
        for graph in [false, true] {
            let f = fixture::<0>(dtype, device, true, 0).await?;
            let constant = f.x.detach();
            let k = if forward { 2 } else { 4 };
            let result = jac(
                forward,
                graph,
                &[&f.outputs[0], &f.outputs[1], &f.outputs[0], &constant],
                &[&f.x, &f.z],
                ALLOW,
            )
            .await?;
            f.counts((
                1 + k,
                1 + 2 * k,
                if forward { k } else { 0 },
                if forward { 0 } else { k },
            ));
            for value in &result[3] {
                check(value, &[], &[0.]).await?;
            }
        }
    }
    Ok(())
}
pub(super) async fn prevalidation(dtype: DType, device: &Device) -> Result<()> {
    let f = fixture::<0>(dtype, device, true, 0).await?;
    let output = &f.outputs[0];
    let constant = output.detach();
    let wrong = make(
        if dtype == DType::F32 { DType::F64 } else { DType::F32 },
        &Device::Cpu,
        &[1.],
        &[],
    )
    .await?;
    let wrong_leaf = wrong.with_grad()?;
    let integer = Tensor::from_slice_on(&[1i64], &[], device).await?;
    for forward in [true, false] {
        for graph in [false, true] {
            for result in [
                jac(forward, graph, &[], &[&f.x], REJECT).await,
                jac(forward, graph, &[output], &[], REJECT).await,
                jac(forward, graph, &[output], &[&f.x, &f.x], REJECT).await,
                jac(forward, graph, &[output, &constant], &[&f.x], REJECT).await,
                jac(forward, graph, &[output, &wrong], &[&f.x], ALLOW).await,
                jac(forward, graph, &[output, &integer], &[&f.x], ALLOW).await,
                jac(forward, graph, &[output], &[&f.x, &wrong_leaf], REJECT).await,
            ] {
                assert!(result.is_err());
                f.counts((1, 1, 0, 0));
            }
            {
                assert!(
                    clumsy_tensor::capture::with_capture(async { f.request(forward, graph).await })
                        .await
                        .is_err()
                );
                f.counts((1, 1, 0, 0));
            }
            if dtype == DType::F32 && matches!(device, Device::Cpu) {
                let mixed = constant.with_grad_dtype(DType::F64)?;
                assert!(jac(forward, graph, &[output, &mixed], &[&f.x], REJECT).await.is_err());
                assert!(jac(forward, graph, &[output], &[&f.x, &mixed], REJECT).await.is_err());
                f.counts((1, 1, 0, 0));
            }
            // Broadcast views make huge logical domains without allocating their payload.
            for shift in [usize::BITS / 2, (usize::BITS - 2) / 2] {
                let n = 1usize << shift;
                let large = f.x.detach().broadcast_as(&[n])?.with_grad()?;
                let huge = output.broadcast_as(&[n])?;
                assert!(
                    jac(forward, graph, &[output, &huge], &[&f.x, &large], REJECT)
                        .await
                        .is_err()
                );
                f.counts((1, 1, 0, 0));
            }
        }
    }
    Ok(())
}
pub(super) async fn capabilities(dtype: DType, device: &Device) -> Result<()> {
    for domain in [0, 1] {
        for nested in [false, true] {
            let f = fixture::<2>(dtype, device, nested, domain).await?;
            for graph in [false, true] {
                f.request(false, graph).await?;
                let before = f.calls.reverse.get();
                let error = f.request(true, graph).await.unwrap_err();
                assert!(matches!(
                    error.downcast_ref::<TensorError>(),
                    Some(TensorError::JvpNotSupported { .. })
                ));
                assert_eq!(f.calls.forward.get(), 0);
                assert_eq!(f.calls.reverse.get(), before);
            }
            let f = fixture::<1>(dtype, device, nested, domain).await?;
            f.request(true, false).await?;
            let before = f.calls.forward.get();
            assert!(matches!(
                f.request(true, true).await.unwrap_err().downcast_ref::<TensorError>(),
                Some(TensorError::JvpNotSupported { graph: true, .. })
            ));
            assert_eq!(f.calls.forward.get(), before);
            let f = fixture::<3>(dtype, device, nested, domain).await?;
            f.request(false, false).await?;
            let before = f.calls.reverse.get();
            assert!(matches!(
                f.request(false, true).await.unwrap_err().downcast_ref::<TensorError>(),
                Some(TensorError::HigherOrderNotSupported { .. })
            ));
            assert_eq!(f.calls.reverse.get(), before);
        }
    }
    // Forward preflight includes an unused differentiable checkpoint output slot.
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let [good, _] = region(
        std::array::from_ref(&x),
        [spec(dtype, device, &[])?, spec(dtype, device, &[])?],
        async |[x]| Ok([x.sqr().await?, super::unsupported::terminal_only(x).await?]),
    )
    .await?;
    for graph in [false, true] {
        assert!(jac(true, graph, &[&good], &[&x], REJECT).await.is_err());
    }
    Ok(())
}
struct Stop {
    calls: Rc<Cell<usize>>,
}
impl Operation for Stop {
    const KEY: &'static str = "test.jacobian-stop";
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
    for domain in [0, 1] {
        for graph in [false, true] {
            let f = fixture::<0>(dtype, device, true, domain).await?;
            let calls = Rc::new(Cell::new(0));
            let stop = api::invoke(Stop { calls: calls.clone() }, &[f.outputs[0].clone()]).await?;
            let result = jac(false, graph, &[&stop], &[&f.x, &f.z], REJECT).await?;
            f.counts((if graph { 2 } else { 1 }, if graph { 3 } else { 1 }, 0, 0));
            assert_eq!(calls.get(), 1);
            for value in result.iter().flatten() {
                assert!(values(value).await?.iter().all(|&x| x == 0.));
                assert!(!value.requires_grad());
            }
        }
    }
    Ok(())
}
async fn failures(dtype: DType, device: &Device) -> Result<()> {
    for domain in [0, 1] {
        for forward in [true, false] {
            for graph in [false, true] {
                for replay in [false, true] {
                    for fault in [1, 2] {
                        let f = fixture::<0>(dtype, device, true, domain).await?;
                        let failed = if domain == 0 { 2 } else { 1 };
                        f.calls.fault.set(fault);
                        if replay {
                            f.calls.replay_at.set(1 + failed);
                        } else {
                            f.calls.fail_at.set(failed);
                        }
                        clumsy_tensor::no_grad(async {
                            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                clumsy_runtime::block_on(async { f.request(forward, graph).await })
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
                        let callbacks = if replay { failed - 1 } else { failed };
                        f.counts((
                            1 + failed,
                            1 + 2 * callbacks,
                            if forward { callbacks } else { 0 },
                            if forward { 0 } else { callbacks },
                        ));
                        assert!(f.x.sqr().await?.requires_grad());
                        f.calls.fault.set(0);
                        f.calls.fail_at.set(0);
                        f.calls.replay_at.set(0);
                        f.calls.forward.set(0);
                        f.calls.reverse.set(0);
                        let before = (f.outer.get(), f.inner.get());
                        let k = f.sweeps(forward);
                        let result = f.request(forward, graph).await?;
                        f.counts((
                            before.0 + k,
                            before.1 + 2 * k,
                            if forward { k } else { 0 },
                            if forward { 0 } else { k },
                        ));
                        if domain == 0 {
                            check(&result[0][0], &[], &[6.]).await?;
                        } else {
                            assert!(result.iter().flatten().all(Tensor::is_empty));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_all_metadata_and_size_limits_precede_callbacks() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        prevalidation(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_joint_sweeps_repeated_roots_and_empty_witness_counts() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        shared(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_forward_reverse_and_graph_capabilities_are_independent() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        capabilities(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_terminal_structural_zeros_preserve_lazy_replay() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        structural_replays(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_later_basis_and_zero_witness_errors_panics_restore_and_retry() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        failures(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
