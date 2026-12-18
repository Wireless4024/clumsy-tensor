//! Typed authoring; only the erased executor needs an output vector.
use crate::{
    Module,
    Result,
    Signature,
    Tensor,
    VarStore,
};
use anyhow::ensure;

/// Borrow a fixed Tensor array from the executor's slice, without cloning values.
/// The standard TryFrom conversion checks length; no pointer cast is needed.
/// <https://doc.rust-lang.org/std/primitive.slice.html>
pub trait ModuleParameters: Sized + AsRef<[Tensor]> {
    const LEN: usize;
    fn from_slice(inputs: &[Tensor]) -> Option<&Self>;
}
impl<const N: usize> ModuleParameters for [Tensor; N] {
    const LEN: usize = N;
    fn from_slice(inputs: &[Tensor]) -> Option<&Self> {
        inputs.try_into().ok()
    }
}

/// Owned forward results. Erasure moves handles into an existing output vector.
/// Tensor and fixed arrays never allocate a temporary Vec. Dynamic graph modules
/// can use Vec and override Module::forward_into to reuse their own workspace.
pub trait ModuleOutput: Sized + clumsy_tensor::TensorOutputs {
    fn as_tensors(&self) -> &[Tensor];
    fn append_to(self, outputs: &mut Vec<Tensor>);
    fn from_vec(outputs: Vec<Tensor>) -> Result<Self>;
}
impl ModuleOutput for Tensor {
    fn as_tensors(&self) -> &[Tensor] {
        std::slice::from_ref(self)
    }
    fn append_to(self, outputs: &mut Vec<Tensor>) {
        outputs.push(self);
    }
    fn from_vec(mut outputs: Vec<Tensor>) -> Result<Self> {
        ensure!(outputs.len() == 1, "expected one Tensor result, got {}", outputs.len());
        Ok(outputs.pop().expect("validated one output"))
    }
}
impl<const N: usize> ModuleOutput for [Tensor; N] {
    fn as_tensors(&self) -> &[Tensor] {
        self
    }
    fn append_to(self, outputs: &mut Vec<Tensor>) {
        outputs.extend(self);
    }
    fn from_vec(outputs: Vec<Tensor>) -> Result<Self> {
        outputs
            .try_into()
            .map_err(|outputs: Vec<Tensor>| anyhow::anyhow!("expected {N} Tensor results, got {}", outputs.len()))
    }
}
impl ModuleOutput for Vec<Tensor> {
    fn as_tensors(&self) -> &[Tensor] {
        self
    }
    fn append_to(mut self, outputs: &mut Vec<Tensor>) {
        outputs.append(&mut self);
    }
    fn from_vec(outputs: Vec<Tensor>) -> Result<Self> {
        Ok(outputs)
    }
}

/// Implement the numerical method, or let `#[module]` infer this metadata from its
/// destructured array parameter and return type. Call Module::forward normally;
/// forward_impl_t is the primary implementation, not the capture entry point.
///
/// ```compile_fail
/// use clumsy_nn::*;
/// struct Bad;
/// #[module]
/// impl ModuleImpl for Bad {
///     async fn forward_impl(&self, [xs]: &[Tensor]) -> Result<Tensor> { Ok(xs.clone()) }
/// }
/// ```
/// ```compile_fail
/// use clumsy_nn::*;
/// struct Bad;
/// #[module(outputs("one", "two"))]
/// impl ModuleImpl for Bad {
///     async fn forward_impl(&self, [xs]: &[Tensor; 1]) -> Result<Tensor> { Ok(xs.clone()) }
/// }
/// ```
/// ```compile_fail
/// use clumsy_nn::*;
/// struct Bad;
/// #[module]
/// impl ModuleImpl for Bad {
///     fn forward_impl(&self, [xs]: &[Tensor; 1]) -> Result<Tensor> { Ok(xs.clone()) }
/// }
/// ```
/// ```compile_fail
/// use clumsy_nn::*;
/// struct Bad;
/// #[module]
/// impl ModuleImpl for Bad {
///     async fn forward_impl(&self, [xs, arg]: &[Tensor; 1]) -> Result<Tensor> { xs.add(arg).await }
/// }
/// ```
pub trait ModuleImpl {
    type Parameters: ModuleParameters;
    type Output: ModuleOutput;
    fn parameter_names() -> &'static [&'static str];
    fn output_names() -> &'static [&'static str] {
        &["output"]
    }
    fn parameter_count() -> usize {
        Self::Parameters::LEN
    }
    fn module_name() -> &'static str {
        core::any::type_name::<Self>()
    }
    /// Optional legacy state source. Builder-created weights already carry their
    /// canonical names; new models need not retain or enumerate a VarStore.
    fn var_store(&self) -> Option<&VarStore> {
        None
    }
    /// A grouped custom module retains its constructor's bound handle here.
    /// Typed and erased calls use the same preparation/completion boundary.
    fn execution_group(&self) -> Option<&crate::ExecutionGroup> {
        None
    }
    /// Optional construction-time context. The ordinary forward boundary enters
    /// it around the complete body, including direct Tensor operations between
    /// child modules. Modules without a context inherit an enclosing scope.
    fn tuning_context(&self) -> Option<&crate::tuning::ProfileContext> {
        None
    }
    /// Metadata-only input checks before any avoidable group loading or transfer.
    fn validate_placement_inputs(&self, _: &Self::Parameters) -> Result<()> {
        Ok(())
    }
    /// Evaluation convenience. Training-aware implementations override only forward_impl_t.
    async fn forward_impl(&self, parameters: &Self::Parameters) -> Result<Self::Output> {
        self.forward_impl_t(parameters, false).await
    }
    /// Primary numerical method. Composite modules pass train to each child's forward_t.
    async fn forward_impl_t(&self, parameters: &Self::Parameters, train: bool) -> Result<Self::Output>;
}

pub(crate) fn parameters<M: ModuleImpl>(inputs: &[Tensor]) -> Result<&M::Parameters> {
    let parameters = M::Parameters::from_slice(inputs).ok_or_else(|| {
        anyhow::anyhow!(
            "{} expects {} inputs {:?}, got {}",
            M::module_name(),
            M::parameter_count(),
            M::parameter_names(),
            inputs.len()
        )
    })?;
    ensure!(
        M::parameter_names().len() == M::parameter_count(),
        "{} has inconsistent parameter names",
        M::module_name()
    );
    Ok(parameters)
}

pub(crate) fn checked_output<M: ModuleImpl>(output: M::Output) -> Result<M::Output> {
    ensure!(
        output.as_tensors().len() == M::output_names().len(),
        "{} expects outputs {:?}, returned {}",
        M::module_name(),
        M::output_names(),
        output.as_tensors().len()
    );
    Ok(output)
}
impl<M: ModuleImpl> Module for M {
    type Output = M::Output;
    fn placement_group(&self, inputs: &[Tensor]) -> Result<Option<crate::ExecutionGroup>> {
        let parameters =
            M::Parameters::from_slice(inputs).ok_or_else(|| anyhow::anyhow!("module input count mismatch"))?;
        self.validate_placement_inputs(parameters)?;
        Ok(self.execution_group().cloned())
    }
    fn signature(&self) -> Signature {
        Signature::named(M::parameter_names(), M::output_names())
    }
    // This implementation owns forward_t. Calling it only constructs the
    // future; user-provided ModuleImpl methods still run on the first poll.
    fn forward(&self, inputs: &[Tensor]) -> impl Future<Output = Result<M::Output>> {
        self.forward_t(inputs, false)
    }
    fn forward_single_t(&self, input: &Tensor, train: bool) -> impl Future<Output = Result<M::Output>> {
        self.forward_t(std::slice::from_ref(input), train)
    }
    #[inline]
    async fn forward_t(&self, inputs: &[Tensor], train: bool) -> Result<M::Output> {
        let forward = async {
            if crate::capture::is_active() {
                return crate::capture::typed_forward(self, inputs, train).await;
            }
            let params = parameters::<M>(inputs)?;
            if let Some(group) = self.execution_group() {
                self.validate_placement_inputs(params)?;
                group
                    .execute(inputs, train, async |prepared| {
                        let params = M::Parameters::from_slice(prepared)
                            .ok_or_else(|| anyhow::anyhow!("module rejected prepared parameters"))?;
                        checked_output::<M>(self.forward_impl_t(params, train).await?)
                    })
                    .await
            } else {
                checked_output::<M>(self.forward_impl_t(params, train).await?)
            }
        };
        match self.tuning_context() {
            Some(context) => context.scope(|| forward).await,
            None => forward.await,
        }
    }
    async fn forward_into(&self, inputs: &[Tensor], outputs: &mut Vec<Tensor>, train: bool) -> Result<()> {
        outputs.clear();
        self.forward_t(inputs, train).await?.append_to(outputs);
        Ok(())
    }
}
