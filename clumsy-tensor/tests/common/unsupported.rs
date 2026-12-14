//! Deliberately terminal-only producer: capability rejection must not depend on a missing builtin.
use clumsy_tensor::operation::{
    self as api,
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    Operation,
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
struct TerminalOnly;
impl Operation for TerminalOnly {
    const KEY: &'static str = "test.terminal-only";
    const INPUTS: &'static [&'static str] = &["x"];
}
impl TensorOperation<1, 1> for TerminalOnly {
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
impl Vjp<1, 1> for TerminalOnly {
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
pub async fn terminal_only(x: &Tensor) -> Result<Tensor> {
    api::invoke(TerminalOnly, std::array::from_ref(x)).await
}
