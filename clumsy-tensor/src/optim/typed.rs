//! Shared typed updates and storage/working-precision adaptation.
use super::{
    AdamWConfig,
    AdamWUpdate,
    OptimizerScalar,
    SgdConfig,
};
use crate::{
    DTypeCapabilities,
    Result,
    Tensor,
    TensorElement,
    TensorError,
    TensorMut,
};
use clumsy_kernels::optim::TypedAdamWCoefficients;

pub trait OptimizerElement: OptimizerScalar + TensorElement {}
impl<T: OptimizerScalar + TensorElement> OptimizerElement for T {}

/// Common dense-update shape, precision, alias, owner and borrow preflight.
/// Input gradients may use a different admitted cotangent dtype; state uses T.
pub fn validate_dense_state<T: OptimizerElement>(
    parameter: &TensorMut,
    state: &[&TensorMut],
    gradient: &Tensor,
) -> Result<()> {
    validate_dense_buffers::<T>(parameter, state, gradient, parameter.as_tensor())
}

// A partitioned update keeps the parameter whole until commit. Its gradient
// can match either the parameter (ZeRO-1) or the moment pair (ZeRO-2).
fn validate_dense_buffers<T: OptimizerElement>(
    parameter: &TensorMut,
    state: &[&TensorMut],
    gradient: &Tensor,
    state_shape: &Tensor,
) -> Result<()> {
    crate::capture::reject("optimizer mutation")?;
    anyhow::ensure!(
        parameter.format().supports_optimizer_dtype(T::DTYPE),
        "unsupported optimizer parameter/working dtype pair {:?}/{:?}",
        parameter.dtype(),
        T::DTYPE
    );
    anyhow::ensure!(
        parameter.format().supports_gradient_dtype(gradient.dtype()),
        "unsupported optimizer gradient dtype {:?}",
        gradient.dtype()
    );
    if !gradient.layout().dims().eq(parameter.layout().dims())
        && !gradient.layout().dims().eq(state_shape.layout().dims())
    {
        return Err(TensorError::ShapeMismatch.into());
    }
    let mut values = vec![parameter.as_tensor()];
    values.extend(state.iter().map(|s| s.as_tensor()));
    values.push(gradient);
    for (i, value) in values.iter().enumerate() {
        value.storage().require_dense("optimizer update")?;
        if i != 0 && i <= state.len() {
            if value.dtype() != T::DTYPE {
                return Err(TensorError::DType {
                    expected: T::DTYPE,
                    actual: value.dtype(),
                }
                .into());
            }
            if !value.layout().dims().eq(state_shape.layout().dims()) {
                return Err(TensorError::ShapeMismatch.into());
            }
        }
        if !value.device().same_device(&parameter.device()) {
            return Err(TensorError::BackendMismatch.into());
        }
        if !value.layout().is_contiguous() {
            return Err(TensorError::NonContiguous.into());
        }
        if values[..i].iter().any(|old| old.shares_storage(value)) {
            return Err(TensorError::AliasedMutation.into());
        }
    }
    anyhow::ensure!(
        state.iter().all(|s| !s.requires_grad()),
        "optimizer state must be untracked"
    );
    let _parameter = parameter.storage().write()?;
    let _state = state
        .iter()
        .map(|value| value.storage().write())
        .collect::<Result<Vec<_>>>()?;
    let _gradient = gradient.storage().read()?;
    Ok(())
}
/// Prepare logical gradients in working precision without changing their leaf
/// contract. Conversion depends on the logical dtype; it does not admit the
/// parameter for mutation. Callers must reject aliases with every writable
/// state component before conversion; a cast must not conceal an alias.
pub async fn prepare_gradient<T: OptimizerElement>(parameter: &Tensor, gradient: &Tensor) -> Result<Tensor> {
    anyhow::ensure!(
        parameter.dtype().supports_optimizer_dtype(T::DTYPE),
        "unsupported optimizer working dtype"
    );
    anyhow::ensure!(
        parameter.format().supports_gradient_dtype(gradient.dtype()),
        "unsupported optimizer gradient dtype {:?}",
        gradient.dtype()
    );
    gradient.storage().require_dense("optimizer gradient")?;
    if !gradient.device().same_device(&parameter.device()) {
        return Err(TensorError::BackendMismatch.into());
    }
    if !gradient.layout().dims().eq(parameter.layout().dims()) {
        return Err(TensorError::ShapeMismatch.into());
    }
    if gradient.shares_storage(parameter) {
        return Err(TensorError::AliasedMutation.into());
    }
    crate::no_grad(async { gradient.detach().to_dtype(T::DTYPE).await?.contiguous().await }).await
}
#[derive(Clone, Copy, Debug)]
enum AdamPrepared<T> {
    Fused {
        update: AdamWUpdate,
        config: AdamWConfig<T>,
        count: u64,
    },
    Typed(TypedAdamWCoefficients<T>),
}
/// AdamW in the selected working precision. Same-dtype F32 uses a fused
/// kernel to avoid intermediate allocations; other paths use Tensor operations.
#[derive(Clone, Copy, Debug)]
pub struct TypedAdamWUpdate<T: OptimizerElement> {
    prepared: AdamPrepared<T>,
}
impl<T: OptimizerElement> TypedAdamWUpdate<T> {
    pub fn new(config: &AdamWConfig<T>, count: u64) -> Result<Self> {
        let prepared = if let Some(coefficients) = T::fused_adamw(config, count) {
            AdamPrepared::Fused {
                update: AdamWUpdate {
                    coefficients: coefficients?,
                },
                config: *config,
                count,
            }
        } else {
            AdamPrepared::Typed(config.prepare_typed(count)?)
        };
        Ok(Self { prepared })
    }
    fn coefficients(&self) -> Result<TypedAdamWCoefficients<T>> {
        Ok(match self.prepared {
            AdamPrepared::Fused { config, count, .. } => config.prepare_typed(count)?,
            AdamPrepared::Typed(value) => value,
        })
    }
    pub fn validate(
        &self,
        parameter: &TensorMut,
        first: &TensorMut,
        second: &TensorMut,
        gradient: &Tensor,
    ) -> Result<()> {
        if parameter.dtype() == crate::DType::F32
            && gradient.dtype() == crate::DType::F32
            && let AdamPrepared::Fused { update, .. } = self.prepared
        {
            return update.validate(parameter, first, second, gradient);
        }
        self.coefficients()?;
        validate_dense_state::<T>(parameter, &[first, second], gradient)
    }

    /// Prepare a replicated or sharded gradient without packing the weight
    /// before commit. The caller checks the gradient against the selected
    /// placement. `apply` requires matching packed weight and gradient.
    pub async fn prepare_shard(
        &self,
        parameter: &TensorMut,
        first: &TensorMut,
        second: &TensorMut,
        gradient: &Tensor,
    ) -> Result<Tensor> {
        self.coefficients()?;
        validate_dense_buffers::<T>(parameter, &[first, second], gradient, first.as_tensor())?;
        crate::no_grad(async { gradient.detach().to_dtype(T::DTYPE).await?.contiguous().await }).await
    }

    pub async fn apply(
        &self,
        parameter: &mut TensorMut,
        first: &mut TensorMut,
        second: &mut TensorMut,
        gradient: &Tensor,
    ) -> Result<()> {
        self.validate(parameter, first, second, gradient)?;
        let prepared = prepare_gradient::<T>(parameter, gradient).await?;
        let gradient = &prepared;
        if parameter.dtype() == crate::DType::F32
            && let AdamPrepared::Fused { update, .. } = self.prepared
        {
            return update.apply(parameter, first, second, gradient).await;
        }
        let c = self.coefficients()?;
        crate::no_grad(async {
            let next_first = first
                .mul_scalar(c.beta1)
                .await?
                .add(&gradient.mul_scalar(c.weight1).await?)
                .await?;
            let next_second = second
                .mul_scalar(c.beta2)
                .await?
                .add(&gradient.mul_scalar(c.weight2).await?.mul(gradient).await?)
                .await?;
            let denominator = next_second
                .sqrt()
                .await?
                .div_scalar(c.correction2_sqrt)
                .await?
                .add_scalar(c.epsilon)
                .await?;
            let direction = if c.nesterov {
                next_first
                    .mul_scalar(c.momentum_scale)
                    .await?
                    .add(&gradient.mul_scalar(c.weight1).await?)
                    .await?
            } else {
                next_first.clone()
            };
            let next_parameter = parameter
                .to_dtype(T::DTYPE)
                .await?
                .mul_scalar(c.decay)
                .await?
                .sub(&direction.mul_scalar(c.step_size).await?.div(&denominator).await?)
                .await?
                .to_dtype(parameter.dtype())
                .await?;
            // Prepare all values before copying. Copies preserve owners/IDs but
            // backend failures do not make a multi-buffer update transactional.
            first.set(&next_first).await?;
            second.set(&next_second).await?;
            parameter.set(&next_parameter).await
        })
        .await
    }
}
/// Ordinary momentum SGD with coupled weight decay: g'=g+lambda*p,
/// v=momentum*v+g', p=p-lr*v. Zero momentum is plain SGD.
#[derive(Clone, Copy, Debug)]
pub struct SgdUpdate<T: OptimizerElement = f32> {
    config: SgdConfig<T>,
}
impl<T: OptimizerElement> SgdUpdate<T> {
    pub fn new(config: &SgdConfig<T>) -> Result<Self> {
        config.validate()?;
        Ok(Self { config: *config })
    }
    pub fn validate(&self, parameter: &TensorMut, velocity: &TensorMut, gradient: &Tensor) -> Result<()> {
        validate_dense_state::<T>(parameter, &[velocity], gradient)
    }
    pub async fn apply(&self, parameter: &mut TensorMut, velocity: &mut TensorMut, gradient: &Tensor) -> Result<()> {
        self.validate(parameter, velocity, gradient)?;
        let c = self.config;
        let prepared = prepare_gradient::<T>(parameter, gradient).await?;
        let gradient = &prepared;
        crate::no_grad(async {
            let value = parameter.to_dtype(T::DTYPE).await?;
            let effective = if c.weight_decay == T::ZERO {
                gradient.detach()
            } else {
                gradient.add(&value.mul_scalar(c.weight_decay).await?).await?
            };
            let next_velocity = if c.momentum == T::ZERO {
                effective
            } else {
                velocity.mul_scalar(c.momentum).await?.add(&effective).await?
            };
            let next_parameter = value
                .sub(&next_velocity.mul_scalar(c.learning_rate).await?)
                .await?
                .to_dtype(parameter.dtype())
                .await?;
            velocity.set(&next_velocity).await?;
            parameter.set(&next_parameter).await
        })
        .await
    }
}
