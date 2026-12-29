//! Typed authoring; only the erased executor needs an output vector.
use crate::{
    Module,
    Result,
    Signature,
    Tensor,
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

fn parameters<'a, M: ModuleImpl>(signature: &Signature, inputs: &'a [Tensor]) -> Result<&'a M::Parameters> {
    ensure!(
        signature.inputs.len() == M::parameter_count(),
        "{} has inconsistent parameter names",
        M::module_name()
    );
    signature.check_inputs(inputs.len())?;
    M::Parameters::from_slice(inputs).ok_or_else(|| anyhow::anyhow!("{} rejected parameters", M::module_name()))
}

fn checked<O: ModuleOutput>(signature: &Signature, output: O) -> Result<O> {
    signature.check_outputs(output.as_tensors().len())?;
    Ok(output)
}

/// How much of its surroundings a typed forward has settled on entry to [`run`].
#[derive(Clone, Copy)]
pub(crate) enum Settled {
    /// Nothing yet: the call comes from `forward_t`.
    Nothing,
    /// The module's tuning scope.
    Tuning,
    /// The capture scope as well, and whether this module is the capture's root.
    Capture { root: bool },
}

// The forward boundary. Each future awaited on the way to forward_impl_t is
// one more level in the layout of every caller's future, and modules nest, so
// forward_t returns this function's future and nothing here wraps the forward.
// The tuning scope and capture erase their own futures and re-enter with what
// they settled; a group's scope is entered and finished beside the forward
// instead of around it.
pub(crate) async fn run<M: ModuleImpl>(
    module: &M,
    inputs: &[Tensor],
    train: bool,
    settled: Settled,
) -> Result<M::Output> {
    if matches!(settled, Settled::Nothing)
        && let Some(context) = module.tuning_context()
    {
        return context.scope(|| run(module, inputs, train, Settled::Tuning)).await;
    }
    let capture_root = match settled {
        Settled::Capture { root } => root,
        _ if crate::capture::is_active() => {
            return crate::capture::typed_forward(module, inputs, train).await;
        }
        _ => false,
    };
    let signature = module.signature();
    let params = parameters::<M>(&signature, inputs)?;
    if let Some(group) = module.execution_group() {
        module.validate_placement_inputs(params)?;
        // Group admission rejects capture before loading weights or recording a boundary.
        return crate::placement::execution_span(async {
            let scope = group.enter(inputs, train).await?;
            let output = match M::Parameters::from_slice(scope.inputs()) {
                Some(params) => module
                    .forward_impl_t(params, train)
                    .await
                    .and_then(|output| checked(&signature, output)),
                None => Err(anyhow::anyhow!("module rejected prepared parameters")),
            };
            scope.finish(output).await
        })
        .await;
    }
    if capture_root {
        for (name, value) in signature.inputs.iter().zip(inputs) {
            crate::capture::input(name, value)?;
        }
    }
    let output = checked(&signature, module.forward_impl_t(params, train).await?)?;
    if capture_root {
        for (name, tensor) in signature.outputs.iter().zip(output.as_tensors()) {
            crate::capture::output(name, tensor)?;
        }
    }
    Ok(output)
}
impl<M: ModuleImpl> Module for M {
    type Output = M::Output;
    fn placement_group(&self, inputs: &[Tensor]) -> Result<Option<crate::ExecutionGroup>> {
        let parameters = parameters::<M>(&self.signature(), inputs)?;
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
    fn forward_t(&self, inputs: &[Tensor], train: bool) -> impl Future<Output = Result<M::Output>> {
        run(self, inputs, train, Settled::Nothing)
    }
    async fn forward_into(&self, inputs: &[Tensor], outputs: &mut Vec<Tensor>, train: bool) -> Result<()> {
        outputs.clear();
        self.forward_t(inputs, train).await?.append_to(outputs);
        Ok(())
    }
}
