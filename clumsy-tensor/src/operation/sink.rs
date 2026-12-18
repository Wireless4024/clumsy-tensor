use crate::{
    Result,
    Tensor,
    TensorMut,
};
use anyhow::{
    Context,
    ensure,
};
pub use clumsy_kernels::unary::backward::WriteMode;
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;

/// An input-aligned VJP result. Unrequested is valid only for an unneeded input;
/// Zero is a requested structural zero, not an omitted gradient or a numerical
/// zero scan. Value must match the input's declared logical cotangent contract.
pub enum Contribution {
    Unrequested,
    Zero,
    Value(Tensor),
}

/// The engine supplies a request-local adapter to its one GradStore. This trait
/// is internal: authors cannot route another operation's gradient destinations.
pub(crate) trait Targets {
    fn needed(&self, input: usize) -> bool;
    fn contribute(&mut self, input: usize, value: Contribution) -> LocalBoxFuture<'_, Result<()>>;
    fn write<'a>(&'a mut self, input: usize, writer: &'a mut dyn DestinationWriter) -> LocalBoxFuture<'a, Result<()>>;
}
pub(crate) trait DestinationWriter {
    fn write<'a>(&'a mut self, target: &'a mut TensorMut, mode: WriteMode) -> LocalBoxFuture<'a, Result<()>>;
}
struct Writer<F>(Option<F>);
impl<F: AsyncFnOnce(&mut TensorMut, WriteMode) -> Result<()>> DestinationWriter for Writer<F> {
    fn write<'a>(&'a mut self, target: &'a mut TensorMut, mode: WriteMode) -> LocalBoxFuture<'a, Result<()>> {
        let writer = self.0.take().expect("one destination callback");
        async move { writer(target, mode).await }.boxed_local()
    }
}

/// Input-aligned contributions to canonical logical gradients. Direct writers
/// receive initialized, disjoint destinations. Repeated inputs are sequential
/// writes to one store slot; the author must not create aliased mutable targets.
/// Write the supplied payload; replacing its TensorMut handle is rejected and
/// invalidates that accumulation window. Return a Value contribution instead.
pub struct GradientSink<'a> {
    pub(crate) key: &'static str,
    pub(crate) names: &'static [&'static str],
    pub(crate) targets: &'a mut dyn Targets,
    pub(crate) finalized: &'a mut [bool],
    pub(crate) failed: bool,
}
impl GradientSink<'_> {
    /// The fixed input-role request mask. An unrequested input may still be saved
    /// for another derivative, but must not receive a destination or contribution.
    pub fn needed<const N: usize>(&self) -> Result<[bool; N]> {
        ensure!(self.finalized.len() == N, "typed input arity mismatch");
        Ok(core::array::from_fn(|i| self.targets.needed(i)))
    }
    fn slot(&self, input: usize) -> Result<()> {
        ensure!(
            !self.failed,
            "operation gradient callback is invalid after a failed contribution"
        );
        ensure!(input < self.finalized.len(), "input slot outside invocation");
        ensure!(!self.finalized[input], "input {} already finalized", self.names[input]);
        Ok(())
    }
    /// Finalize one requested slot using its initialized destination. Obey the
    /// overwrite/add mode; read old contents only when the selected mode needs it.
    /// Errors after possible writes invalidate the window without numerical rollback.
    pub async fn write(
        &mut self,
        input: usize,
        writer: impl AsyncFnOnce(&mut TensorMut, WriteMode) -> Result<()>,
    ) -> Result<()> {
        self.slot(input)?;
        ensure!(self.targets.needed(input), "input {} is unrequested", self.names[input]);
        self.failed = true;
        self.targets
            .write(input, &mut Writer(Some(writer)))
            .await
            .with_context(|| format!("{} input {}", self.key, self.names[input]))?;
        self.finalized[input] = true;
        self.failed = false;
        Ok(())
    }
    /// Finalize one slot exactly once. Structural zero preserves earlier active
    /// contributions and materializes a present zero for an inactive requested leaf.
    pub async fn contribute(&mut self, input: usize, value: Contribution) -> Result<()> {
        self.slot(input)?;
        self.failed = true;
        ensure!(
            matches!(value, Contribution::Unrequested) != self.targets.needed(input),
            "{} missing or unrequested gradient for input {}",
            self.key,
            self.names[input]
        );
        self.targets
            .contribute(input, value)
            .await
            .with_context(|| format!("{} input {}", self.key, self.names[input]))?;
        self.finalized[input] = true;
        self.failed = false;
        Ok(())
    }
    pub(crate) fn finish(&self) -> Result<()> {
        ensure!(
            !self.failed,
            "operation gradient callback failed after destination access"
        );
        for (i, done) in self.finalized.iter().enumerate() {
            ensure!(
                !self.targets.needed(i) || *done,
                "{} missing gradient for input {}",
                self.key,
                self.names[i]
            );
        }
        Ok(())
    }
}
