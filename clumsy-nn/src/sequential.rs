//! Single-input composition over the existing module execution boundary.
use crate::{
    DynModule,
    ModuleImpl,
    Result,
    Tensor,
};
use anyhow::Context;

/// A chain of modules, each consuming and returning one Tensor.
///
/// Layers retain their own named weights. Construct them with scoped
/// [`crate::VarBuilder`] values and keep the [`crate::VarStore`] for optimizer
/// selection and checkpoints. The chain forwards training mode to every layer;
/// autograd recording remains independent of that mode.
///
/// Heterogeneous layers use [`DynModule`]'s boxed local futures. They need no
/// `Send` or `Sync` bound. One output vector is reused within each forward call;
/// calls do not share a borrowed workspace. Typed custom modules remain available
/// when fully static dispatch is preferred.
///
/// ```
/// use clumsy_nn::{builtin::Tanh, *};
/// # clumsy_runtime::block_on(async {
/// let store = VarStore::for_training()?;
/// let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
/// let model = seq()
///     .add(linear(4, 32, vb.pp("hidden")).await?)
///     .add(Tanh::default())
///     .add(linear(32, 2, vb.pp("output")).await?);
/// let observations = Tensor::from_slice(&[0f32; 8], &[2, 4])?;
/// let predictions = model.forward_single_t(&observations, true).await?;
/// assert!(predictions.layout().dims().eq([2, 2]));
/// assert_eq!(store.parameters().len(), 4);
/// # Ok::<(), clumsy_nn::Error>(())
/// # })?;
/// # Ok::<(), clumsy_nn::Error>(())
/// ```
#[derive(Debug, Default)]
pub struct Sequential {
    layers: Vec<DynModule>,
}

/// Start an empty [`Sequential`]. An empty chain returns the input handle.
pub fn seq() -> Sequential {
    Sequential::default()
}

impl Sequential {
    /// Append a typed module with exactly one input and one Tensor output.
    ///
    /// The chain owns the layer; execution futures may still borrow their inputs.
    /// Use a custom composite module or [`crate::Graph`] for branches or multiple
    /// inputs/outputs.
    ///
    /// ```compile_fail
    /// use clumsy_nn::{builtin, seq};
    /// let model = seq().add(builtin::Add::default()); // Requires two inputs.
    /// ```
    #[allow(clippy::should_implement_trait)] // Appending a layer is not arithmetic addition.
    pub fn add<M>(mut self, layer: M) -> Self
    where
        M: ModuleImpl<Parameters = [Tensor; 1], Output = Tensor> + 'static,
    {
        self.layers.push(DynModule::new(layer));
        self
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl ModuleImpl for Sequential {
    type Parameters = [Tensor; 1];
    type Output = Tensor;

    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }

    async fn forward_impl_t(&self, [input]: &Self::Parameters, train: bool) -> Result<Tensor> {
        let mut current = input.clone();
        if self.is_empty() {
            return Ok(current);
        }
        let mut outputs = Vec::with_capacity(1);
        for (index, layer) in self.layers.iter().enumerate() {
            layer
                .forward_into(std::slice::from_ref(&current), &mut outputs, train)
                .await
                .with_context(|| format!("sequential layer {index}"))?;
            current = outputs.pop().context("sequential layer returned no Tensor")?;
        }
        Ok(current)
    }
}
