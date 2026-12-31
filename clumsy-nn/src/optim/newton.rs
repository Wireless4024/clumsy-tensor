//! Named model binding for the functional CPU solvers.
use super::{
    NewtonCgConfig,
    NewtonCgReport,
    NewtonCgStatus,
};
use crate::{
    ModuleConfiguration,
    Parameters,
    Result,
    Tensor,
    VarBuilder,
};
use anyhow::ensure;
use clumsy_tensor::optim::{
    OptimizerElement,
    newton_cg::{
        NewtonCgStep,
        gauss_newton_step,
        newton_cg_step,
    },
};

/// Matrix-free Newton–CG over named, resident CPU parameters.
///
/// Construct the live module once with a training store. Pass the same
/// [`ModuleConfiguration`] to each step: its `load` must bind all weights
/// through the supplied builder, without other mutable state. Each objective
/// evaluation gets a module bound to the solver's tensors, never a snapshot
/// copied into the live model. Use a deterministic objective and fixed data.
///
/// The selection controls membership and reduction order. Include fixed
/// parameters as excluded entries. Weight decay and other penalties belong
/// in the objective. No optimizer moments or checkpoint state are needed.
/// Release live parameter read guards before stepping: as with other in-place
/// updates, a failure during the final writes can leave a partial update.
pub struct NewtonCg<T = f64> {
    parameters: Parameters,
    values: Box<[Tensor]>,
    config: NewtonCgConfig<T>,
}

impl<T: OptimizerElement> NewtonCg<T> {
    pub fn new(parameters: Parameters, config: NewtonCgConfig<T>) -> Result<Self> {
        config.validate()?;
        parameters.validate()?;
        let mut values = Vec::with_capacity(parameters.active_len());
        for variable in parameters.active() {
            let value = variable.tensor();
            ensure!(
                value.dtype() == T::DTYPE && matches!(value.device(), clumsy_tensor::DeviceRef::Cpu),
                "Newton-CG needs CPU parameters of the working dtype: {}",
                variable.name()
            );
            ensure!(
                !variable.held().is_some_and(crate::Held::is_cut),
                "Newton-CG requires whole parameters"
            );
            values.push(value.clone());
        }
        ensure!(!values.is_empty(), "Newton-CG needs active parameters");
        Ok(Self {
            parameters,
            values: values.into_boxed_slice(),
            config,
        })
    }

    /// Differentiate a scalar loss and use exact Hessian-vector products.
    /// Only an accepted step writes to the original parameter handles.
    pub async fn step<C: ModuleConfiguration + Clone>(
        &mut self,
        model: &C,
        mut objective: impl AsyncFnMut(&C::Module) -> Result<Tensor>,
    ) -> Result<NewtonCgReport<T>> {
        let step = newton_cg_step(&self.values, &self.config, async |values| {
            let variables = VarBuilder::from_parameters(&self.parameters, values)?;
            let trial = model.clone().load(variables).await?;
            objective(&trial).await
        })
        .await?;
        self.apply(step).await
    }

    /// Gauss–Newton for `0.5 * sum(r²)` over the returned residual blocks.
    /// Uses the same trial binding and accepted-step policy as [`Self::step`].
    pub async fn step_residuals<C: ModuleConfiguration + Clone>(
        &mut self,
        model: &C,
        mut residuals: impl AsyncFnMut(&C::Module) -> Result<Vec<Tensor>>,
    ) -> Result<NewtonCgReport<T>> {
        let step = gauss_newton_step(&self.values, &self.config, async |values| {
            let variables = VarBuilder::from_parameters(&self.parameters, values)?;
            let trial = model.clone().load(variables).await?;
            residuals(&trial).await
        })
        .await?;
        self.apply(step).await
    }

    async fn apply(&self, step: NewtonCgStep<T>) -> Result<NewtonCgReport<T>> {
        if step.report.status == NewtonCgStatus::Accepted {
            for (variable, value) in self.parameters.active().zip(&step.parameters) {
                variable.mutable().set(value).await?;
            }
        }
        Ok(step.report)
    }
}
