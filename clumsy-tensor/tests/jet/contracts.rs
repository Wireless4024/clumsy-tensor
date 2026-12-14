//! Input contracts, capability boundaries and checkpoint replay.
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
    callback: Cell<usize>,
    outer: Cell<usize>,
    inner: Cell<usize>,
    jvp: Cell<usize>,
    vjp: Cell<usize>,
    fail_at: Cell<usize>,
    replay_at: Cell<usize>,
    fault: Cell<u8>,
}
impl Calls {
    fn fail(&self) -> Result<()> {
        match self.fault.get() {
            1 => anyhow::bail!("jet fixture error"),
            2 => panic!("jet fixture unwind"),
            _ => Ok(()),
        }
    }
    fn counts(&self) -> [usize; 5] {
        [
            self.callback.get(),
            self.outer.get(),
            self.inner.get(),
            self.jvp.get(),
            self.vjp.get(),
        ]
    }
}
struct Pair<const MODE: u8> {
    calls: Rc<Calls>,
}
impl<const MODE: u8> Operation for Pair<MODE> {
    const KEY: &'static str = "test.jet-pair";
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
        self.calls.vjp.set(self.calls.vjp.get() + 1);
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
async fn tangent(calls: &Calls, [t]: &[Option<&Tensor>; 1], poison: bool) -> Result<[Option<Tensor>; 2]> {
    calls.jvp.set(calls.jvp.get() + 1);
    if calls.jvp.get() == calls.fail_at.get() {
        calls.fail()?;
    }
    let mut result = match t {
        Some(t) => [Some(t.add(t).await?), Some(t.add(t).await?.add(t).await?)],
        None => [None, None],
    };
    if poison {
        for t in result.iter_mut().flatten() {
            *t = unsupported::terminal_only(t).await?;
        }
    }
    Ok(result)
}
impl Jvp<1, 2> for Pair<0> {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn tangents(&self, _: &DerivativeContext<'_>, t: &[Option<&Tensor>; 1]) -> Result<[Option<Tensor>; 2]> {
        tangent(&self.calls, t, false).await
    }
}
impl Jvp<1, 2> for Pair<1> {
    async fn tangents(&self, _: &DerivativeContext<'_>, t: &[Option<&Tensor>; 1]) -> Result<[Option<Tensor>; 2]> {
        tangent(&self.calls, t, false).await
    }
}
// Pair<2> has no JVP. Pair<3>'s first derivative contains a producer without JVP.
impl Jvp<1, 2> for Pair<3> {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn tangents(&self, _: &DerivativeContext<'_>, t: &[Option<&Tensor>; 1]) -> Result<[Option<Tensor>; 2]> {
        tangent(&self.calls, t, true).await
    }
}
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
async fn produce<const MODE: u8>(x: &Tensor, nested: bool, calls: Rc<Calls>) -> Result<[Tensor; 2]> {
    if !nested {
        return api::invoke(Pair::<MODE> { calls }, std::array::from_ref(x)).await;
    }
    let description = spec(
        x.dtype(),
        &x.device().to_owned(),
        &x.layout().dims().collect::<Vec<_>>(),
    )?;
    region(
        std::array::from_ref(x),
        [description.clone(), description.clone()],
        async move |inputs| {
            calls.outer.set(calls.outer.get() + 1);
            if calls.outer.get() == calls.replay_at.get() {
                calls.fail()?;
            }
            let calls = calls.clone();
            region(
                inputs,
                [description.clone(), description.clone()],
                async move |inputs| {
                    calls.inner.set(calls.inner.get() + 1);
                    api::invoke(Pair::<MODE> { calls: calls.clone() }, inputs).await
                },
            )
            .await
        },
    )
    .await
}
async fn fixture<const MODE: u8>(
    x: &Tensor,
    coefficients: &[&Tensor],
    nested: bool,
    nonlinear: bool,
    graph: bool,
    calls: Rc<Calls>,
) -> Result<Vec<Vec<Tensor>>> {
    request(graph, &[x], &[coefficients], REJECT, async move |p| {
        calls.callback.set(calls.callback.get() + 1);
        let [a, b] = produce::<MODE>(&p[0], nested, calls).await?;
        if nonlinear {
            let q = a.add(&b).await?.sqr().await?;
            Ok(vec![q.clone(), q])
        } else {
            Ok(vec![a.clone(), b, a])
        }
    })
    .await
}
pub(super) async fn checkpoint(dtype: DType, device: &Device) -> Result<()> {
    for empty in [false, true] {
        for nested in [false, true] {
            for nonlinear in [false, true] {
                for graph in [false, true] {
                    let dims = if empty { &[0][..] } else { &[][..] };
                    let x = make(dtype, device, if empty { &[] } else { &[2.] }, dims)
                        .await?
                        .with_grad()?;
                    let mut coefficients = Vec::new();
                    for v in [3., 5., 7., 11.] {
                        coefficients
                            .push(make(dtype, device, if empty { &[] } else { std::slice::from_ref(&v) }, dims).await?);
                    }
                    let calls = Rc::new(Calls::default());
                    let result = clumsy_tensor::no_grad(async {
                        fixture::<0>(
                            &x,
                            &coefficients.iter().collect::<Vec<_>>(),
                            nested,
                            nonlinear,
                            graph,
                            calls.clone(),
                        )
                        .await
                    })
                    .await?;
                    let sweeps = if nonlinear { 4 } else { 1 };
                    assert_eq!(
                        calls.counts(),
                        [
                            1,
                            if nested { 1 + sweeps } else { 0 },
                            if nested { 1 + 2 * sweeps } else { 0 },
                            sweeps,
                            0
                        ]
                    );
                    assert_eq!(result.len(), 5);
                    for (k, row) in result.iter().enumerate() {
                        assert_eq!(row.len(), if nonlinear { 2 } else { 3 });
                        let expected = if nonlinear {
                            vec![[100., 300., 725., 1450., 2775.][k]; 2]
                        } else {
                            let p = [2., 3., 5., 7., 11.][k];
                            vec![2. * p, 3. * p, 2. * p]
                        };
                        for (v, want) in row.iter().zip(expected) {
                            check(v, dims, if empty { &[] } else { std::slice::from_ref(&want) }).await?;
                            if !graph {
                                assert!(!v.requires_grad());
                            }
                        }
                        if graph && !empty {
                            let want = if nonlinear {
                                [100., 150., 250., 350., 550.][k]
                            } else if k == 0 {
                                2.
                            } else {
                                0.
                            };
                            check(&later(&row[0], &[&x]).await?[0], dims, &[want]).await?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

pub(super) async fn validation(dtype: DType, device: &Device) -> Result<()> {
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let one = make(dtype, device, &[1.], &[]).await?;
    let wrong_shape = one.reshape(&[1])?;
    let wrong_type = make(
        if dtype == DType::F32 { DType::F64 } else { DType::F32 },
        &Device::Cpu,
        &[1.],
        &[],
    )
    .await?;
    let integer = Tensor::from_slice(&[1i64], &[])?;
    let called = Cell::new(0);
    for graph in [false, true] {
        let call = async |p: &[&Tensor], c: &[&[&Tensor]]| {
            request(graph, p, c, REJECT, async |p| {
                called.set(called.get() + 1);
                Ok(vec![p[0].sqr().await?])
            })
            .await
        };
        for result in [
            call(&[], &[]).await,
            call(&[&x], &[]).await,
            call(&[&x, &x], &[&[&one], &[]]).await,
            call(&[&x], &[&[&one, &wrong_shape]]).await,
            call(&[&x], &[&[&one, &wrong_type]]).await,
            call(&[&x], &[&[&one, &integer]]).await,
            call(&[&x, &wrong_type], &[&[], &[]]).await,
            call(&[&integer], &[&[]]).await,
        ] {
            assert!(result.is_err());
            assert_eq!(called.get(), 0);
        }
        {
            assert!(
                clumsy_tensor::capture::with_capture(async { call(&[&x], &[&[&one]]).await })
                    .await
                    .is_err()
            );
            assert_eq!(called.get(), 0);
        }
        if matches!(device, Device::Cpu) {
            let huge = one.broadcast_as(&[1usize << (usize::BITS - 3)])?;
            assert!(call(&[&huge], &[&[]]).await.is_err());
            assert_eq!(called.get(), 0);
            if dtype == DType::F32 {
                let mixed = one.with_grad_dtype(DType::F64)?;
                assert!(call(&[&mixed], &[&[]]).await.is_err());
                assert!(call(&[&x], &[&[&one, &mixed]]).await.is_err());
                assert_eq!(called.get(), 0);
            }
        }
        for bad in [0, 1, 2] {
            let calls = Rc::new(Calls::default());
            let result = request(
                graph,
                &[&x],
                &[&[&one]],
                if bad == 2 { ALLOW } else { REJECT },
                async |p| {
                    calls.callback.set(calls.callback.get() + 1);
                    let [a, _] = produce::<0>(&p[0], false, calls.clone()).await?;
                    Ok(match bad {
                        0 => vec![],
                        1 => vec![a, one.clone()],
                        _ => vec![a, wrong_type.clone()],
                    })
                },
            )
            .await;
            assert!(result.is_err());
            assert_eq!(calls.counts(), [1, 0, 0, 0, 0]);
        }
        // Unseeded histories are still preflighted; coefficients are never silently detached.
        let bad = unsupported::terminal_only(&x).await?;
        for result in [call(&[&bad], &[&[&one]]).await, call(&[&x], &[&[&bad]]).await] {
            assert!(matches!(
                result.unwrap_err().downcast_ref::<TensorError>(),
                Some(TensorError::JvpNotSupported { .. })
            ));
        }
        called.set(0);
    }
    Ok(())
}
pub(super) async fn capabilities(dtype: DType, device: &Device) -> Result<()> {
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let a = make(dtype, device, &[3.], &[]).await?;
    let b = make(dtype, device, &[5.], &[]).await?;
    for nested in [false, true] {
        for graph in [false, true] {
            let calls = Rc::new(Calls::default());
            fixture::<2>(&x, &[], nested, false, graph, calls.clone()).await?;
            assert_eq!(calls.counts(), [1, usize::from(nested), usize::from(nested), 0, 0]);
            let calls = Rc::new(Calls::default());
            let error = fixture::<2>(&x, &[&a], nested, false, graph, calls.clone())
                .await
                .unwrap_err();
            assert!(matches!(
                error.downcast_ref::<TensorError>(),
                Some(TensorError::JvpNotSupported { .. })
            ));
            assert_eq!(calls.jvp.get(), 0);
            let calls = Rc::new(Calls::default());
            let result = fixture::<1>(&x, &[&a], nested, false, graph, calls.clone()).await;
            if graph {
                assert!(matches!(
                    result.unwrap_err().downcast_ref::<TensorError>(),
                    Some(TensorError::JvpNotSupported { graph: true, .. })
                ));
                assert_eq!(calls.jvp.get(), 0);
            } else {
                check(&result?[1][0], &[], &[6.]).await?;
                assert_eq!(calls.jvp.get(), 1);
            }
            let calls = Rc::new(Calls::default());
            let error = fixture::<1>(&x, &[&a, &b], nested, false, graph, calls.clone())
                .await
                .unwrap_err();
            assert!(matches!(
                error.downcast_ref::<TensorError>(),
                Some(TensorError::JvpNotSupported { graph: true, .. })
            ));
            assert_eq!(calls.jvp.get(), 0);
            let calls = Rc::new(Calls::default());
            let error = fixture::<3>(&x, &[&a, &b], nested, false, graph, calls.clone())
                .await
                .unwrap_err();
            assert!(format!("{error:#}").contains("jet coefficient 2"));
            assert_eq!(calls.jvp.get(), 1);
            assert_eq!(calls.vjp.get(), 0);
        }
    }
    Ok(())
}
async fn failures(dtype: DType, device: &Device) -> Result<()> {
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let a = make(dtype, device, &[3.], &[]).await?;
    let b = make(dtype, device, &[5.], &[]).await?;
    for graph in [false, true] {
        for fault in [1, 2] {
            for at in 0..3 {
                let calls = Rc::new(Calls::default());
                calls.fault.set(fault);
                if at == 1 {
                    calls.fail_at.set(2);
                }
                if at == 2 {
                    calls.replay_at.set(3);
                }
                clumsy_tensor::no_grad(async {
                    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        clumsy_runtime::block_on(async {
                            if at == 0 {
                                request(graph, &[&x], &[&[&a, &b]], REJECT, async |_| {
                                    calls.callback.set(calls.callback.get() + 1);
                                    calls.fail()?;
                                    unreachable!()
                                })
                                .await
                            } else {
                                fixture::<0>(&x, &[&a, &b], true, true, graph, calls.clone()).await
                            }
                        })
                    }));
                    if fault == 2 {
                        assert!(failed.is_err());
                    } else {
                        assert!(failed.unwrap().is_err());
                    }
                    assert!(!x.sqr().await?.requires_grad());
                    Ok::<_, clumsy_tensor::Error>(())
                })
                .await?;
                let expected = match at {
                    0 => [1, 0, 0, 0, 0],
                    1 => [1, 3, 5, 2, 0],
                    _ => [1, 3, 3, 1, 0],
                };
                assert_eq!(calls.counts(), expected);
                assert!(x.sqr().await?.requires_grad());
                let fresh = Rc::new(Calls::default());
                let result = fixture::<0>(&x, &[&a, &b], true, true, graph, fresh.clone()).await?;
                assert_eq!(fresh.counts(), [1, 3, 5, 2, 0]);
                check(&result[2][0], &[], &[725.]).await?;
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_complete_metadata_precedes_callback_and_derivatives() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        validation(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_terminal_graph_and_later_stage_capability_boundaries() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        capabilities(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_linear_elimination_and_nonlinear_checkpoint_replay() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        checkpoint(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_callback_and_later_stage_errors_panics_restore_recording() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        failures(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
