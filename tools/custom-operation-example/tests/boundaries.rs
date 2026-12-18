//! Forwarded aliases through production invoke.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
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
    Result,
    Tensor,
    ValueSpec,
};
use std::{
    cell::Cell,
    rc::Rc,
};

struct Echo {
    forwards: Rc<Cell<usize>>,
    saves: Rc<Cell<usize>>,
    vjps: Rc<Cell<usize>>,
}
struct EchoBackward {
    input: Saved,
    output: Saved,
    calls: Rc<Cell<usize>>,
}
impl Operation for Echo {
    const KEY: &'static str = "example.forwarded-aliases";
    const INPUTS: &'static [&'static str] = &["input"];
    const OUTPUTS: &'static [&'static str] = &["first", "second"];
}
impl TensorOperation<1, 2> for Echo {
    type Output = (Tensor, Tensor);
    type Backward = EchoBackward;
    fn resolve(&self, [x]: &[ValueSpec; 1], g: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 2]> {
        Ok(core::array::from_fn(|_| OutputSpec {
            value: x.clone(),
            cotangent: g[0].clone(),
        }))
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Self::Output, Self::Backward>> {
        self.forwards.set(self.forwards.get() + 1);
        cx.finish((x.clone(), x.clone()), |saves| {
            self.saves.set(self.saves.get() + 1);
            Ok(EchoBackward {
                input: saves.input(0)?,
                output: saves.output(0)?,
                calls: self.vjps,
            })
        })
    }
}
impl Vjp<1, 2> for EchoBackward {
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [a, b]: &[Option<&Tensor>; 2],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        self.calls.set(self.calls.get() + 1);
        assert_eq!(
            to_le_bytes(&cx.value(&self.input)?).await?,
            to_le_bytes(&cx.value(&self.output)?).await?
        );
        Ok([if !needed {
            Contribution::Unrequested
        } else {
            match (a, b) {
                (Some(a), Some(b)) => Contribution::Value(a.add(b).await?),
                (Some(g), None) | (None, Some(g)) => Contribution::Value((*g).clone()),
                (None, None) => Contribution::Zero,
            }
        }])
    }
}
fn echo() -> Echo {
    Echo {
        forwards: Rc::new(Cell::new(0)),
        saves: Rc::new(Cell::new(0)),
        vjps: Rc::new(Cell::new(0)),
    }
}
fn input() -> Result<Tensor> {
    Tensor::from_slice(&[2f64, 3.], &[2])
}

struct WrongShape {
    output: bool,
    calls: Rc<Cell<usize>>,
}
impl Operation for WrongShape {
    const KEY: &'static str = "example.wrong-shape";
    const INPUTS: &'static [&'static str] = &["input"];
}
impl TensorOperation<1, 1> for WrongShape {
    type Output = Tensor;
    type Backward = Self;
    fn resolve(&self, [x]: &[ValueSpec; 1], g: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        Ok([OutputSpec {
            value: x.clone(),
            cotangent: g[0].clone(),
        }])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Tensor, Self>> {
        self.calls.set(self.calls.get() + 1);
        let output = if self.output {
            Tensor::from_slice(&[2f64], &[1])?
        } else {
            x.clone()
        };
        cx.finish(output, |_| Ok(self))
    }
}
impl Vjp<1, 1> for WrongShape {
    async fn gradients(
        &self,
        _: &BackwardContext<'_>,
        _: &[Option<&Tensor>; 1],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        self.calls.set(self.calls.get() + 1);
        Ok([if needed {
            Contribution::Value(Tensor::from_slice(&[1f64], &[1])?)
        } else {
            Contribution::Unrequested
        }])
    }
}

#[clumsy_compute_macros::test]
async fn actual_forward_shape_must_match_its_declaration() -> Result<()> {
    let x = input()?;
    let calls = Rc::new(Cell::new(0));
    let error = api::invoke(
        WrongShape {
            output: true,
            calls: calls.clone(),
        },
        std::array::from_ref(&x),
    )
    .await
    .unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("example.wrong-shape") && message.contains("output output"),
        "{message}"
    );
    assert_eq!(calls.get(), 1, "the mismatch must be detected after the actual forward");
    assert_eq!(x.as_slice::<f64>()?, [2., 3.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn returned_cotangent_shape_is_checked_before_destination_update() -> Result<()> {
    let x = input()?.with_grad()?;
    let good = x.mul(&x).await?;
    let mut store = backward(&good, None, BackwardMode::Detached).await?;
    let held = store.get(&x)?.unwrap().clone();
    let calls = Rc::new(Cell::new(0));
    let y = api::invoke(
        WrongShape {
            output: false,
            calls: calls.clone(),
        },
        std::array::from_ref(&x),
    )
    .await?;
    let error = store.accumulate(&y, None).await.unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("example.wrong-shape") && message.contains("input input"),
        "{message}"
    );
    assert_eq!(calls.get(), 2, "one forward and one VJP must execute");
    assert_eq!(
        held.as_slice::<f64>()?,
        [4., 6.],
        "malformed contribution must not change the existing payload"
    );
    store.reset();
    store.accumulate(&good, None).await?;
    assert_eq!(store.get(&x)?.unwrap().as_slice::<f64>()?, [4., 6.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn inference_aliases_keep_values_without_recording() -> Result<()> {
    let x = input()?;
    let op = echo();
    let calls = op.forwards.clone();
    let saves = op.saves.clone();
    let result = api::invoke(op, std::array::from_ref(&x)).await?;
    for value in [&result.0, &result.1] {
        assert!(!value.requires_grad());
        assert!(value.shares_storage(&x));
        assert_eq!(to_le_bytes(value).await?, to_le_bytes(&x).await?);
    }
    assert_eq!(calls.get(), 1);
    assert_eq!(saves.get(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn recorded_aliases_keep_slots_and_original_history_but_no_grad_detaches() -> Result<()> {
    let leaf = input()?.with_grad()?;
    let x = leaf.mul(&leaf).await?;
    let id = x.id();
    for record in [false, true] {
        let op = echo();
        let saves = op.saves.clone();
        let calls = op.vjps.clone();
        let work = async { api::invoke(op, std::array::from_ref(&x)).await };
        let result = if record {
            work.await?
        } else {
            clumsy_tensor::no_grad(work).await?
        };
        for value in [&result.0, &result.1] {
            assert_eq!(value.requires_grad(), record);
            assert!(value.shares_storage(&x));
            assert_eq!(to_le_bytes(value).await?, to_le_bytes(&x).await?);
        }
        assert_eq!(x.id(), id);
        assert_eq!(saves.get(), usize::from(record));
        if record {
            assert_ne!(result.0.id(), id);
            assert_ne!(result.1.id(), id);
            assert_ne!(result.0.id(), result.1.id());
            let loss = result.0.add(&result.1).await?;
            drop(result);
            let gradients = backward(&loss, None, BackwardMode::Detached).await?;
            assert_eq!(gradients.get(&leaf)?.unwrap().as_slice::<f64>()?, [8., 12.]);
            assert_eq!(calls.get(), 1);
        } else {
            assert_eq!(calls.get(), 0);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn dependency_capture_rejects_before_forward_and_keeps_caught_failure() -> Result<()> {
    let x = input()?;
    let op = echo();
    let calls = op.forwards.clone();
    let rejected = Cell::new(false);
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("input", &x)?;
        let result = api::invoke(op, std::array::from_ref(&x)).await;
        rejected.set(result.is_err());
        if let Err(error) = result {
            assert!(format!("{error:#}").contains("example.forwarded-aliases"));
        }
        Ok(x.clone())
    })
    .await;
    assert!(rejected.get());
    assert_eq!(calls.get(), 0);
    assert!(
        captured.is_err(),
        "catching rejection must not validate an incomplete capture"
    );
    assert!(api::invoke(echo(), std::array::from_ref(&x)).await.is_ok());
    Ok(())
}
