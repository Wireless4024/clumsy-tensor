//! External authoring surface: one shared producer, saved outputs and failures.
use super::*;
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

struct Pair<const MODE: u8> {
    calls: Rc<Cell<usize>>,
}
struct State<const MODE: u8> {
    output: Saved,
    calls: Rc<Cell<usize>>,
}
impl<const MODE: u8> Operation for Pair<MODE> {
    const KEY: &'static str = "test.jvp-pair";
    const INPUTS: &'static [&'static str] = &["input"];
    const OUTPUTS: &'static [&'static str] = &["exp", "identity"];
}
impl<const MODE: u8> TensorOperation<1, 2> for Pair<MODE> {
    type Output = (Tensor, Tensor);
    type Backward = State<MODE>;
    fn resolve(&self, [input]: &[ValueSpec; 1], [gradient]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 2]> {
        anyhow::ensure!(
            input.layout.is_contiguous() && input.offset == 0,
            "fixture needs packed input"
        );
        let first = OutputSpec {
            value: input.clone(),
            cotangent: gradient.clone(),
        };
        let mut second = first.clone();
        if MODE == 2 {
            second.cotangent = None;
        }
        Ok([first, second])
    }
    async fn forward(
        self,
        [input]: &[Tensor; 1],
        cx: ForwardContext<'_>,
    ) -> Result<Forward<Self::Output, Self::Backward>> {
        let output = (input.apply(Exp).await?, input.clone());
        let auxiliary = output.0.clone();
        cx.finish(output, |s| {
            Ok(State {
                output: if MODE == 5 {
                    s.auxiliary(&auxiliary)
                } else {
                    s.output(0)?
                },
                calls: self.calls,
            })
        })
    }
}
impl<const MODE: u8> Vjp<1, 2> for State<MODE> {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [exp, identity]: &[Option<&Tensor>; 2],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        if !needed {
            return Ok([Contribution::Unrequested]);
        }
        let exp = match exp {
            Some(g) => Some(g.mul(&cx.value(&self.output)?).await?),
            None => None,
        };
        Ok([match (exp, identity) {
            (Some(a), Some(b)) => Contribution::Value(a.add(b).await?),
            (Some(a), None) => Contribution::Value(a),
            (None, Some(b)) => Contribution::Value((*b).clone()),
            (None, None) => Contribution::Zero,
        }])
    }
}
impl<const MODE: u8> Jvp<1, 2> for State<MODE> {
    fn supports_graph(&self) -> bool {
        MODE != 3
    }
    async fn tangents(
        &self,
        cx: &DerivativeContext<'_>,
        [tangent]: &[Option<&Tensor>; 1],
    ) -> Result<[Option<Tensor>; 2]> {
        self.calls.set(self.calls.get() + 1);
        let Some(tangent) = tangent else {
            return Ok([None, None]);
        };
        let value = tangent.mul(&cx.value(&self.output)?).await?;
        let value = match MODE {
            1 => value.sum(.., false).await?,
            4 => value.to_dtype(DType::F32).await?,
            6 => value.detach().to_device(&Device::Cpu).await?,
            _ => value,
        };
        Ok([Some(value), Some((*tangent).clone())])
    }
}

pub(super) async fn author_case(dtype: DType, device: &Device) -> Result<()> {
    let x = make(dtype, device, &[-0.5, 0., 0.5], &[3]).await?.with_grad()?;
    let v = make(dtype, device, &[0.5, -1., 2.], &[3]).await?.with_grad()?;
    let calls = Rc::new(Cell::new(0));
    let outputs = api::invoke(Pair::<0> { calls: calls.clone() }, std::array::from_ref(&x)).await?;
    assert!(outputs.1.shares_storage(&x));
    assert_ne!(outputs.1.id(), x.id());
    let combined = outputs.0.add(&outputs.1).await?;
    let zero = x.detach().with_grad()?;
    let disconnected = jvp_graph(&[&outputs.0, &combined], &[&zero], &[&v], REJECT).await?;
    assert_eq!(calls.get(), 0);
    for value in disconnected {
        close(&values(&value).await?, &[0.; 3], 0.);
    }
    let result = jvp_graph(&[&outputs.1, &combined, &outputs.0, &outputs.0], &[&x], &[&v], REJECT).await?;
    assert_eq!(calls.get(), 1, "one tangent evaluation for all shared producer slots");
    let expected = [(-0.5f64).exp() * 0.5, -1., 0.5f64.exp() * 2.];
    close(&values(&result[0]).await?, &[0.5, -1., 2.], 0.);
    close(&values(&result[2]).await?, &expected, tolerance(dtype));
    close(&values(&result[3]).await?, &expected, tolerance(dtype));
    close(
        &values(&result[1]).await?,
        &[expected[0] + 0.5, -2., expected[2] + 2.],
        tolerance(dtype),
    );
    drop(outputs);
    drop(combined);
    let next = grad_graph(&result[2].sum(.., false).await?, &[&x, &v]).await?;
    close(&values(&next[0]).await?, &expected, tolerance(dtype));
    close(
        &values(&next[1]).await?,
        &[(-0.5f64).exp(), 1., 0.5f64.exp()],
        tolerance(dtype),
    );
    let next = jvp(&[&result[2]], &[&x], &[&creation::ones_like(&x).await?], REJECT).await?;
    close(&values(&next[0]).await?, &expected, tolerance(dtype));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn custom_shared_outputs_keep_saved_provenance() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        author_case(dtype, &Device::Cpu).await?;
    }
    Ok(())
}

async fn pair<const MODE: u8>(x: &Tensor) -> Result<(Tensor, Tensor)> {
    api::invoke(
        Pair::<MODE> {
            calls: Rc::new(Cell::new(0)),
        },
        std::array::from_ref(x),
    )
    .await
}
#[clumsy_compute_macros::test]
async fn custom_tangents_validate_domains_and_graph_capability() -> Result<()> {
    let x = make(DType::F64, &Device::Cpu, &[0., 1.], &[2]).await?.with_grad()?;
    let v = creation::ones_like(&x).await?;
    for y in [pair::<1>(&x).await?.0, pair::<2>(&x).await?.0, pair::<4>(&x).await?.0] {
        assert!(jvp(&[&y], &[&x], &[&v], REJECT).await.is_err());
        assert!(jvp_graph(&[&y.sqr().await?], &[&x], &[&v], REJECT).await.is_err());
    }
    let direct_only = pair::<3>(&x).await?.0;
    assert!(jvp(&[&direct_only], &[&x], &[&v], REJECT).await.is_ok());
    assert!(jvp_graph(&[&direct_only], &[&x], &[&v], REJECT).await.is_err());
    let auxiliary = pair::<5>(&x).await?.0;
    assert!(jvp(&[&auxiliary], &[&x], &[&v], REJECT).await.is_ok());
    assert!(jvp_graph(&[&auxiliary], &[&x], &[&v], REJECT).await.is_err());
    assert!(x.sqr().await?.requires_grad());
    Ok(())
}

struct Legacy;
impl Operation for Legacy {
    const KEY: &'static str = "test.legacy-vjp";
    const INPUTS: &'static [&'static str] = &["x"];
}
impl Vjp<1, 1> for Legacy {
    async fn gradients(
        &self,
        _: &BackwardContext<'_>,
        [g]: &[Option<&Tensor>; 1],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        Ok([if !needed {
            Contribution::Unrequested
        } else if let Some(g) = g {
            Contribution::Value((*g).clone())
        } else {
            Contribution::Zero
        }])
    }
}
impl TensorOperation<1, 1> for Legacy {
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
#[clumsy_compute_macros::test]
async fn existing_vjp_authors_need_no_jvp_implementation() -> Result<()> {
    let x = make(DType::F64, &Device::Cpu, &[2.], &[]).await?.with_grad()?;
    let v = creation::ones_like(&x).await?;
    let y = api::invoke(Legacy, std::array::from_ref(&x)).await?;
    close(&values(&vjp(&[(&y, &v)], &[&x], REJECT).await?[0]).await?, &[1.], 0.);
    assert!(jvp(&[&y], &[&x], &[&v], REJECT).await.is_err());
    Ok(())
}
