//! Shared replay, strict preflight, domains and request-local failure recovery.
use super::*;
use clumsy_tensor::TensorError;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::{
    self as op,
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
use std::{
    cell::Cell,
    rc::Rc,
};

#[derive(Default)]
struct Calls {
    reverse: Cell<usize>,
    forward: Cell<usize>,
}
struct Pair<const MODE: u8> {
    calls: Rc<Calls>,
}
impl<const MODE: u8> Operation for Pair<MODE> {
    const KEY: &'static str = "test.checkpoint.graph-pair";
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
        Ok(match t {
            Some(t) => [Some(t.add(t).await?), Some(t.add(t).await?.add(t).await?)],
            None => [None, None],
        })
    }
}
struct Stop {
    calls: Rc<Cell<usize>>,
}
impl Operation for Stop {
    const KEY: &'static str = "test.checkpoint.stop";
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

pub(super) async fn shared(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
        let d = make(dtype, device, &[3.], &[]).await?;
        let calls = Rc::new(Calls::default());
        let count = Rc::new(Cell::new(0));
        let c = calls.clone();
        let f = count.clone();
        let [a, b] = region(
            std::array::from_ref(&x),
            [spec(dtype, device, &[])?, spec(dtype, device, &[])?],
            async move |x: &[Tensor; 1]| {
                f.set(f.get() + 1);
                op::invoke(Pair::<0> { calls: c.clone() }, x).await
            },
        )
        .await?;
        assert_eq!(count.get(), 1);
        let result = jvp_graph(&[&a, &b, &a], &[&x], &[&d], REJECT).await?;
        for (value, want) in result.iter().zip([6., 9., 6.]) {
            assert_eq!(values(value).await?, [want]);
        }
        assert_eq!(count.get(), 2);
        assert_eq!(calls.forward.get(), 1);
        let five = make(dtype, device, &[5.], &[]).await?;
        let seven = make(dtype, device, &[7.], &[]).await?;
        assert_eq!(
            values(&vjp_graph(&[(&a, &five), (&b, &seven)], &[&x], REJECT).await?[0]).await?,
            [31.]
        );
        assert_eq!(count.get(), 3);
        assert_eq!(calls.reverse.get(), 1);
        // A reachable but inactive region is prepared, then skips its tangent rule.
        let other = x.detach().with_grad()?;
        assert_eq!(values(&jvp(&[&a], &[&other], &[&d], REJECT).await?[0]).await?, [0.]);
        assert_eq!(count.get(), 4);
        assert_eq!(calls.forward.get(), 1);
        drop(b);
        assert_eq!(values(&grad_graph(&a, &[&x]).await?[0]).await?, [2.]);
        assert_eq!(count.get(), 5);
        assert_eq!(calls.reverse.get(), 2);
        let [a, b] = region(
            std::array::from_ref(&x),
            [spec(dtype, device, &[])?, spec(dtype, device, &[])?],
            async |[x]: &[Tensor; 1]| {
                let a = x.sqr().await?;
                Ok([a.clone(), a.mul(x).await?])
            },
        )
        .await?;
        let g = vjp_graph(&[(&a, &five), (&b, &seven)], &[&x], REJECT).await?.remove(0);
        assert_eq!(values(&g).await?, [104.]);
        assert_eq!(values(&grad(&g, &[&x]).await?[0]).await?, [94.]);
        let result = jvp_graph(&[&a, &b], &[&x], &[&d], REJECT).await?;
        assert_eq!(values(&result[0]).await?, [12.]);
        assert_eq!(values(&result[1]).await?, [36.]);
    }
    Ok(())
}

pub(super) async fn nested(device: &Device, dtype: DType) -> Result<()> {
    for mode in 0..3 {
        let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
        let one = creation::ones_like(&x).await?;
        let outer = Rc::new(Cell::new(0));
        let inner = Rc::new(Cell::new(0));
        let a = outer.clone();
        let b = inner.clone();
        let description = spec(dtype, device, &[])?;
        let [y] = region(
            std::array::from_ref(&x),
            [spec(dtype, device, &[])?],
            async move |x: &[Tensor; 1]| {
                a.set(a.get() + 1);
                let b = b.clone();
                let [z] = region(x, [description.clone()], async move |[x]: &[Tensor; 1]| {
                    b.set(b.get() + 1);
                    Ok([x.sqr().await?])
                })
                .await?;
                Ok([z.mul(&x[0]).await?])
            },
        )
        .await?;
        assert_eq!((outer.get(), inner.get()), (1, 1));
        let result = match mode {
            0 => grad_graph(&y, &[&x]).await,
            1 => jvp(&[&y], &[&x], &[&one], REJECT).await,
            _ => jvp_graph(&[&y], &[&x], &[&one], REJECT).await,
        }?;
        assert_eq!(values(&result[0]).await?, [12.]);
        assert_eq!((outer.get(), inner.get()), (2, 3));
        if mode != 1 {
            assert_eq!(values(&grad(&result[0], &[&x]).await?[0]).await?, [12.]);
        }
    }
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let count = Rc::new(Cell::new(0));
    let f = count.clone();
    let [y] = region(
        std::array::from_ref(&x),
        [spec(dtype, device, &[])?],
        async move |[x]: &[Tensor; 1]| {
            f.set(f.get() + 1);
            Ok([x.sqr().await?])
        },
    )
    .await?;
    let stop_calls = Rc::new(Cell::new(0));
    let stopped = op::invoke(Stop { calls: stop_calls }, std::array::from_ref(&y)).await?;
    assert_eq!(
        values(
            backward(&stopped, None, BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap()
        )
        .await?,
        [0.]
    );
    assert_eq!(count.get(), 1);
    assert_eq!(
        values(
            backward(&stopped, None, BackwardMode::Recorded)
                .await?
                .get(&x)?
                .unwrap()
        )
        .await?,
        [0.]
    );
    assert_eq!(count.get(), 2);
    let zero = make(dtype, device, &[0.], &[]).await?;
    backward(&y, Some(&zero), BackwardMode::Detached).await?;
    assert_eq!(count.get(), 3, "numeric zero still replays");
    Ok(())
}

pub(super) async fn unsupported(device: &Device, dtype: DType) -> Result<()> {
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let z = x.detach().with_grad()?;
    let one = creation::ones_like(&x).await?;
    let calls = Rc::new(Calls::default());
    let [good, _] = op::invoke(Pair::<0> { calls: calls.clone() }, std::array::from_ref(&z)).await?;
    let count = Rc::new(Cell::new(0));
    let f = count.clone();
    let [bad] = region(
        std::array::from_ref(&x),
        [spec(dtype, device, &[])?],
        async move |[x]: &[Tensor; 1]| {
            f.set(f.get() + 1);
            Ok([crate::unsupported::terminal_only(x).await?])
        },
    )
    .await?;
    for graph in [false, true] {
        let result = if graph {
            jvp_graph(&[&good, &bad], &[&z], &[&one], REJECT).await
        } else {
            jvp(&[&good, &bad], &[&z], &[&one], REJECT).await
        };
        assert!(matches!(
            result.unwrap_err().downcast_ref::<TensorError>(),
            Some(TensorError::JvpNotSupported { .. })
        ));
        assert_eq!(calls.forward.get(), 0);
    }
    assert_eq!(count.get(), 3);
    let stop_calls = Rc::new(Cell::new(0));
    let stopped = op::invoke(
        Stop {
            calls: stop_calls.clone(),
        },
        &[bad],
    )
    .await?;
    assert!(
        vjp_graph(&[(&good, &one), (&stopped, &one)], &[&x, &z], REJECT)
            .await
            .is_err()
    );
    assert_eq!(stop_calls.get(), 0);
    assert_eq!(calls.reverse.get(), 0);
    assert_eq!(count.get(), 4);
    let f = count.clone();
    let description = spec(dtype, device, &[])?;
    let [nested] = region(
        std::array::from_ref(&x),
        [spec(dtype, device, &[])?],
        async move |x: &[Tensor; 1]| {
            let f = f.clone();
            region(x, [description.clone()], async move |[x]: &[Tensor; 1]| {
                f.set(f.get() + 1);
                Ok([crate::unsupported::terminal_only(x).await?])
            })
            .await
        },
    )
    .await?;
    assert!(jvp(&[&nested], &[&z], &[&one], REJECT).await.is_err());
    let stopped = op::invoke(
        Stop {
            calls: stop_calls.clone(),
        },
        &[nested],
    )
    .await?;
    assert!(backward(&stopped, None, BackwardMode::Recorded).await.is_err());
    assert_eq!(stop_calls.get(), 0);
    let [kept, _] = region(
        std::array::from_ref(&x),
        [spec(dtype, device, &[])?, spec(dtype, device, &[])?],
        async |[x]: &[Tensor; 1]| Ok([x.sqr().await?, crate::unsupported::terminal_only(x).await?]),
    )
    .await?;
    for graph in [false, true] {
        let result = if graph {
            jvp_graph(&[&good, &kept], &[&z], &[&one], REJECT).await
        } else {
            jvp(&[&good, &kept], &[&z], &[&one], REJECT).await
        };
        assert!(result.is_err());
        assert_eq!(calls.forward.get(), 0);
    }
    assert!(
        vjp_graph(&[(&good, &one), (&kept, &one)], &[&x, &z], REJECT)
            .await
            .is_err()
    );
    assert_eq!(calls.reverse.get(), 0);
    // Terminal-only JVP authors remain valid inside a checkpoint.
    let c = calls.clone();
    let [direct, _] = region(
        std::array::from_ref(&x),
        [spec(dtype, device, &[])?, spec(dtype, device, &[])?],
        async move |x: &[Tensor; 1]| op::invoke(Pair::<1> { calls: c.clone() }, x).await,
    )
    .await?;
    assert_eq!(values(&jvp(&[&direct], &[&x], &[&one], REJECT).await?[0]).await?, [2.]);
    assert!(jvp_graph(&[&direct], &[&x], &[&one], REJECT).await.is_err());
    Ok(())
}

pub(super) async fn failures(device: &Device, dtype: DType) -> Result<()> {
    let x = make(dtype, device, &[2., 3.], &[2]).await?.with_grad()?;
    let one = creation::ones_like(&x).await?;
    let mode = Rc::new(Cell::new(0));
    let count = Rc::new(Cell::new(0));
    let m = mode.clone();
    let f = count.clone();
    let [y] = region(
        std::array::from_ref(&x),
        [spec(dtype, device, &[2])?],
        async move |[x]: &[Tensor; 1]| {
            f.set(f.get() + 1);
            match m.get() {
                1 => anyhow::bail!("replay error"),
                2 => panic!("replay unwind"),
                3 => Ok([x.sum(.., false).await?]),
                _ => Ok([x.sqr().await?]),
            }
        },
    )
    .await?;
    for failure in [1, 2, 3] {
        mode.set(failure);
        for reverse in [false, true] {
            clumsy_tensor::no_grad(async {
                use std::future::Future;
                let mut work = std::pin::pin!(async {
                    if reverse {
                        vjp_graph(&[(&y, &one)], &[&x], REJECT).await
                    } else {
                        jvp_graph(&[&y], &[&x], &[&one], REJECT).await
                    }
                });
                let result = std::future::poll_fn(|cx| {
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work.as_mut().poll(cx))) {
                        Ok(poll) => poll.map(Ok),
                        Err(error) => std::task::Poll::Ready(Err(error)),
                    }
                })
                .await;
                if failure == 2 {
                    assert!(result.is_err());
                } else {
                    assert!(result.unwrap().is_err());
                }
                assert!(!x.sqr().await?.requires_grad());
                Ok::<_, clumsy_tensor::Error>(())
            })
            .await?;
            assert!(x.sqr().await?.requires_grad());
        }
    }
    mode.set(0);
    let before = count.get();
    modes(&y, &[&x], &[&one], &[4., 6.]).await?;
    assert_eq!(count.get(), before + 2);
    let [a, _] = region(
        std::array::from_ref(&x),
        [spec(dtype, device, &[2])?, spec(dtype, device, &[2])?],
        {
            let m = mode.clone();
            async move |[x]: &[Tensor; 1]| {
                Ok([
                    x.sqr().await?,
                    if m.get() == 3 {
                        x.sum(.., false).await?
                    } else {
                        x.sqr().await?
                    },
                ])
            }
        },
    )
    .await?;
    mode.set(3);
    assert!(jvp(&[&a], &[&x], &[&one], REJECT).await.is_err());
    assert!(backward(&a, None, BackwardMode::Recorded).await.is_err());
    mode.set(0);
    for hidden in [x.clone(), x.sqr().await?] {
        let [bad] = region(
            std::array::from_ref(&x),
            [spec(dtype, device, &[2])?],
            async move |[x]: &[Tensor; 1]| Ok([x.mul(&hidden).await?]),
        )
        .await?;
        for result in [
            jvp(&[&bad], &[&x], &[&one], REJECT).await,
            jvp_graph(&[&bad], &[&x], &[&one], REJECT).await,
            vjp_graph(&[(&bad, &one)], &[&x], REJECT).await,
        ] {
            assert!(format!("{:#}", result.unwrap_err()).contains("hidden tracked value"));
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn matching_graph_domains_validate_actual_constant_output_seeds() -> Result<()> {
    let x = make(DType::F32, &Device::Cpu, &[2.], &[]).await?.with_grad()?;
    let seed = make(DType::F32, &Device::Cpu, &[1.], &[])
        .await?
        .with_grad_dtype(DType::F64)?;
    for constant in [false, true] {
        let [y] = region(
            std::array::from_ref(&x),
            [spec(DType::F32, &Device::Cpu, &[])?],
            async move |[x]: &[Tensor; 1]| Ok([if constant { x.detach() } else { x.sqr().await? }]),
        )
        .await?;
        assert_eq!(
            values(
                backward(&y, Some(&seed), BackwardMode::Detached)
                    .await?
                    .get(&x)?
                    .unwrap()
            )
            .await?,
            [if constant { 0. } else { 4. }]
        );
        assert!(
            format!(
                "{:#}",
                backward(&y, Some(&seed), BackwardMode::Recorded).await.unwrap_err()
            )
            .contains("matching primal and cotangent")
        );
    }
    let mixed = x.detach().with_grad_dtype(DType::F64)?;
    let [y] = region(
        std::array::from_ref(&mixed),
        [spec(DType::F64, &Device::Cpu, &[])?],
        async |[x]: &[Tensor; 1]| Ok([x.to_dtype(DType::F64).await?.sqr().await?]),
    )
    .await?;
    assert_eq!(
        values(backward(&y, None, BackwardMode::Detached).await?.get(&mixed)?.unwrap()).await?,
        [4.]
    );
    assert!(backward(&y, None, BackwardMode::Recorded).await.is_err());
    assert!(jvp(&[&y], &[&mixed], &[&seed], REJECT).await.is_err());
    let count = Rc::new(Cell::new(0));
    let f = count.clone();
    let [y] = region(
        std::array::from_ref(&x),
        [spec(DType::F32, &Device::Cpu, &[])?],
        async move |[x]: &[Tensor; 1]| {
            f.set(f.get() + 1);
            Ok([x.sqr().await?])
        },
    )
    .await?;
    for d in [
        creation::ones_like(&x).await?.reshape(&[1])?,
        make(DType::F64, &Device::Cpu, &[1.], &[]).await?,
    ] {
        assert!(jvp(&[&y], &[&x], &[&d], REJECT).await.is_err());
        assert!(backward(&y, Some(&d), BackwardMode::Recorded).await.is_err());
    }
    assert_eq!(count.get(), 1, "invalid external seeds reject before replay");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn shared_outputs_replay_once_and_combine_dependent_roots() -> Result<()> {
    shared(&Device::Cpu, &[DType::F32, DType::F64]).await
}
#[clumsy_compute_macros::test]
async fn nested_preparation_is_reused_and_zero_reverse_stays_lazy() -> Result<()> {
    nested(&Device::Cpu, DType::F64).await
}
#[clumsy_compute_macros::test]
async fn inactive_unsupported_interiors_reject_before_derivative_callbacks() -> Result<()> {
    unsupported(&Device::Cpu, DType::F64).await
}
#[clumsy_compute_macros::test]
async fn replay_failures_unwind_retry_and_hidden_captures() -> Result<()> {
    failures(&Device::Cpu, DType::F64).await
}
