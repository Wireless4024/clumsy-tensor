//! Independent two-output operation using only the public production interface.
//! Ordinary Tensor backward reaches the callback and preserves further derivatives.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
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
    TensorOutputs,
    ValueSpec,
};
use std::{
    cell::Cell,
    rc::Rc,
};

struct SquareAndIdentity {
    calls: Rc<Cell<usize>>,
    label: Box<str>,
}
struct Backward {
    input: Saved,
    calls: Rc<Cell<usize>>,
    _label: Box<str>,
}
impl Operation for SquareAndIdentity {
    const KEY: &'static str = "example.square-and-identity";
    const INPUTS: &'static [&'static str] = &["input"];
    const OUTPUTS: &'static [&'static str] = &["square", "identity"];
}
impl TensorOperation<1, 2> for SquareAndIdentity {
    type Output = (Tensor, Tensor);
    type Backward = Backward;
    fn resolve(&self, [input]: &[ValueSpec; 1], [gradient]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 2]> {
        anyhow::ensure!(
            input.dtype == clumsy_tensor::DType::F64 && input.layout.is_contiguous(),
            "example uses contiguous F64"
        );
        anyhow::ensure!(
            gradient.as_ref().is_none_or(|g| g.dtype() == input.dtype),
            "example requires F64 cotangents"
        );
        let spec = OutputSpec {
            value: input.clone(),
            cotangent: gradient.clone(),
        };
        Ok([spec.clone(), spec])
    }
    async fn forward(self, [input]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Self::Output, Backward>> {
        let outputs = (input.mul(input).await?, input.clone());
        cx.finish(outputs, |save| {
            Ok(Backward {
                input: save.input(0)?,
                calls: self.calls,
                _label: self.label,
            })
        })
    }
}
impl Vjp<1, 2> for Backward {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [square, identity]: &[Option<&Tensor>; 2],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        self.calls.set(self.calls.get() + 1);
        if !needed {
            return Ok([Contribution::Unrequested]);
        }
        let square = if let Some(g) = square {
            let v = g.mul(&cx.value(&self.input)?).await?;
            Some(v.add(&v).await?)
        } else {
            None
        };
        Ok([match (square, identity) {
            (Some(a), Some(b)) => Contribution::Value(a.add(b).await?),
            (Some(a), None) => Contribution::Value(a),
            (None, Some(b)) => Contribution::Value((*b).clone()),
            (None, None) => Contribution::Zero,
        }])
    }
}
#[clumsy_compute_macros::main]
async fn main() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2., 3.], &[3])?;
    let x = x.with_grad()?;
    let calls = Rc::new(Cell::new(0));
    let output = api::invoke(
        SquareAndIdentity {
            calls: calls.clone(),
            label: "owned, non-Copy context".into(),
        },
        std::array::from_ref(&x),
    )
    .await?;
    assert_eq!(output.0.as_slice::<f64>()?, [1., 4., 9.]);
    assert_eq!(output.1.as_slice::<f64>()?, [1., 2., 3.]);
    {
        let loss = output.0.add(&output.1).await?;
        let first = backward(&loss, None, BackwardMode::Recorded).await?;
        assert_eq!(calls.get(), 1);
        assert_eq!(first.get(&x)?.unwrap().as_slice::<f64>()?, [3., 5., 7.]);
        let second = backward(first.get(&x)?.unwrap(), None, BackwardMode::Detached).await?;
        assert_eq!(second.get(&x)?.unwrap().as_slice::<f64>()?, [2.; 3]);
        let mut store = backward(&loss, None, BackwardMode::Detached).await?;
        store.reset();
        store.accumulate(&loss, None).await?;
        assert_eq!(store.get(&x)?.unwrap().as_slice::<f64>()?, [3., 5., 7.]);
        println!(
            "PASS production downstream graph: one shared producer, ordinary backward, second derivative and reset"
        );
    }
    // The visitor is available whether or not inputs are tracked or captured.
    let mut outputs = 0;
    output.visit(&mut |_| outputs += 1);
    assert_eq!(outputs, 2);
    Ok(())
}
