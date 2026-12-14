//! Reuse the SAME custom MLP forward and VJP after activation recomputation.
use crate::{
    Calls,
    Mlp,
};
use clumsy_tensor::operation::{
    self,
    TensorOperation,
};
use clumsy_tensor::{
    Result,
    Tensor,
    ValueSpec,
};
use std::rc::Rc;

pub async fn mlp(inputs: &[Tensor; 5], calls: Rc<Calls>) -> Result<Tensor> {
    let values = inputs.each_ref().map(ValueSpec::of);
    let gradients = inputs.each_ref().map(Tensor::gradient_spec);
    let outputs = Mlp { calls: calls.clone() }.resolve(&values, &gradients)?;
    let [output] = operation::checkpoint::region(inputs, outputs, async move |inputs| {
        Ok([operation::invoke(Mlp { calls: calls.clone() }, inputs).await?])
    })
    .await?;
    Ok(output)
}
