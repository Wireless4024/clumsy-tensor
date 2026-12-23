//! Read-only global norm clipping over a canonical parameter selection.
use crate::{
    BF16,
    DType,
    Device,
    DeviceRef,
    NamedVar,
    Parameters,
    Result,
    Tensor,
    no_grad,
};
use anyhow::ensure;
use clumsy_tensor::operation::reduction;
use clumsy_tensor::{
    GradStore,
    TensorId,
};
use std::collections::HashMap;

/// Prepared gradients for one optimizer step, with the norm before clipping.
///
/// The source accumulation window stays borrowed until this value is dropped.
/// Unscaled gradients can share its backing; scaled gradients own new values.
/// Neither case modifies the source or records an autograd graph. Complete the
/// optimizer step before resetting the source window or changing its aliases.
pub struct ClippedGradients<'a> {
    source: &'a GradStore,
    values: HashMap<TensorId, Tensor>,
    norm: f64,
}

impl ClippedGradients<'_> {
    /// Global L2 norm of present gradients for active canonical parameters,
    /// before clipping. An empty selection or all-missing window has norm zero.
    pub fn norm(&self) -> f64 {
        self.norm
    }

    /// Look up a prepared gradient by the parameter's actual tracked identity.
    /// Missing, excluded, untracked and unrelated parameters return `None`.
    pub fn get(&self, parameter: &NamedVar) -> Result<Option<Tensor>> {
        self.source.check_valid()?;
        Ok(parameter.tensor().id().and_then(|id| self.values.get(&id).cloned()))
    }
}

/// Clip selected gradients to a positive, finite global L2 norm bound.
///
/// F32, F64 and BF16 gradients are supported. CPU values accumulate directly in
/// F64. Native gradients reduce on their execution owner in F64, transferring
/// only scalar statistics to the host. Contiguous F32/BF16 gradients produce
/// widened squares inside the existing F64 sum tree. F64 norms avoid squaring overflow and
/// underflow with CPU `hypot` or a device maximum-magnitude scale. Native use
/// requires the owner's F64 reduction, cast and unary kernels and synchronizes
/// for the scalar statistics. Scaling remains on the original owner; BF16 scales
/// in F32 before rounding back to BF16. Output shape, dtype and owner are retained.
///
/// Missing gradients stay missing, present zeros stay present, and excluded
/// parameters and aliases do not contribute to the norm. Nonfinite values,
/// unsupported gradient dtypes, invalid windows, a nonfinite resulting norm and an
/// enabled parameter that [holds a part](crate::Held::is_cut) of a larger value
/// fail before any optimizer or source-gradient mutation. The returned tensors
/// are read-only inputs for `AdamW::step_with`, `Sgd::step_with` or `Muon::step_with`.
/// Scaling is rounded to the gradient's working precision; the bound is subject
/// to ordinary floating-point rounding.
///
/// ```
/// use clumsy_nn::{optim::clip_grad_norm, *};
/// use clumsy_tensor::autograd::{backward, BackwardMode};
/// # clumsy_runtime::block_on(async {
/// let model = VarStore::for_training()?;
/// let weight = model.insert_parameter("weight", TensorMut::from_slice(&[2f32], &[1])?)?;
/// let state = VarStore::new();
/// let mut optimizer = Sgd::new(model.parameters(), SgdConfig::default(),
///     VarBuilder::from_store(state, DType::F32, Device::Cpu).pp("optimizer")).await?;
/// let loss = weight.mul_scalar(3f32).await?.sum(.., false).await?;
/// let gradients = backward(&loss, None, BackwardMode::Detached).await?;
/// let clipped = clip_grad_norm(optimizer.parameters(), &gradients, 1.0).await?;
/// assert_eq!(clipped.norm(), 3.0);
/// optimizer.step_with(async |parameter| clipped.get(parameter)).await?;
/// # Ok::<(), clumsy_nn::Error>(())
/// # })?;
/// # Ok::<(), clumsy_nn::Error>(())
/// ```
pub async fn clip_grad_norm<'a>(
    parameters: &Parameters,
    gradients: &'a GradStore,
    max_norm: f64,
) -> Result<ClippedGradients<'a>> {
    ensure!(
        max_norm.is_finite() && max_norm > 0.0,
        "gradient norm bound must be positive and finite"
    );
    gradients.check_valid()?;
    parameters.validate()?;
    let mut values = HashMap::new();
    let mut squared_norm = 0.0f64;
    let mut wide_norm = 0.0f64;
    for parameter in parameters.iter().filter(|p| p.options().enabled) {
        // The norm is of whole values. A holder of a part has its part of the sum only, and
        // would scale by another factor than the holders of the other parts.
        ensure!(
            !parameter.variable().held().is_some_and(crate::Held::is_cut),
            "gradient norm clipping is not offered for {}, which holds a part of a larger value",
            parameter.name()
        );
        let tensor = parameter.variable().tensor();
        let Some(gradient) = gradients.get(tensor)? else {
            continue;
        };
        ensure!(
            matches!(gradient.dtype(), DType::F32 | DType::F64 | DType::BF16),
            "gradient norm clipping does not support {:?} gradients for {}",
            gradient.dtype(),
            parameter.name()
        );
        let gradient = gradient.detach();
        accumulate_norm(&gradient, parameter.name(), &mut squared_norm, &mut wide_norm).await?;
        // GradStore only returns a gradient for a tracked identity.
        values.insert(tensor.id().expect("gradient has a tracked parameter"), gradient);
    }
    let norm = if wide_norm == 0.0 {
        squared_norm.sqrt()
    } else {
        squared_norm.sqrt().hypot(wide_norm)
    };
    ensure!(norm.is_finite(), "nonfinite global gradient norm");
    if norm > max_norm {
        let factor = max_norm / norm;
        no_grad(async {
            for gradient in values.values_mut() {
                *gradient = match gradient.dtype() {
                    DType::F32 => gradient.mul_scalar(factor as f32).await?,
                    DType::F64 => gradient.mul_scalar(factor).await?,
                    DType::BF16 => {
                        gradient
                            .to_dtype(DType::F32)
                            .await?
                            .mul_scalar(factor as f32)
                            .await?
                            .to_dtype(DType::BF16)
                            .await?
                    }
                    _ => unreachable!(),
                };
            }
            Ok::<(), crate::Error>(())
        })
        .await?;
    }
    Ok(ClippedGradients {
        source: gradients,
        values,
        norm,
    })
}

async fn scalar(value: &Tensor) -> Result<f64> {
    debug_assert_eq!(value.numel(), 1);
    let value = value.to_device(&Device::Cpu).await?;
    Ok(value.as_slice::<f64>()?[0])
}

/// Whether every element of `value`, an F32, F64 or BF16 tensor, is finite. A value on a card
/// is reduced there, and scalars alone are read back.
pub(crate) async fn all_finite(value: &Tensor) -> Result<bool> {
    ensure!(
        matches!(value.dtype(), DType::F32 | DType::F64 | DType::BF16),
        "a {:?} value has no finite check",
        value.dtype()
    );
    let value = value.detach();
    if matches!(value.device(), DeviceRef::Cpu) {
        let dense = value.contiguous().await?;
        return Ok(match dense.dtype() {
            DType::F32 => dense.as_slice::<f32>()?.iter().all(|value| value.is_finite()),
            DType::BF16 => dense.as_slice::<BF16>()?.iter().all(|value| value.to_f32().is_finite()),
            _ => dense.as_slice::<f64>()?.iter().all(|value| value.is_finite()),
        });
    }
    if value.numel() == 0 {
        return Ok(true);
    }
    if value.dtype() != DType::F64 {
        // Every finite F32 or BF16 square, and their sum, fits F64.
        return Ok(scalar(&reduction::sum_squares_f64(&value).await?).await?.is_finite());
    }
    let scale_tensor = value.abs().await?.max(.., false).await?;
    let scale = scalar(&scale_tensor).await?;
    if !scale.is_finite() {
        return Ok(false);
    }
    // A maximum may pass over a NaN. A sum of the values, scaled so that their squares cannot
    // overflow, does not.
    let scaled = if scale == 0.0 {
        value.clone()
    } else {
        value.div(&scale_tensor).await?
    };
    Ok(scalar(&scaled.sqr().await?.sum(.., false).await?).await?.is_finite())
}

async fn accumulate_norm(gradient: &Tensor, name: &str, squared_norm: &mut f64, wide_norm: &mut f64) -> Result<()> {
    if matches!(gradient.device(), DeviceRef::Cpu) {
        let dense = gradient.contiguous().await?;
        match dense.dtype() {
            DType::F32 => {
                for &value in dense.as_slice::<f32>()?.iter() {
                    ensure!(value.is_finite(), "nonfinite gradient for {name}");
                    *squared_norm += f64::from(value).powi(2);
                }
            }
            DType::BF16 => {
                for &value in dense.as_slice::<BF16>()?.iter() {
                    let value = value.to_f32();
                    ensure!(value.is_finite(), "nonfinite gradient for {name}");
                    *squared_norm += f64::from(value).powi(2);
                }
            }
            DType::F64 => {
                for &value in dense.as_slice::<f64>()?.iter() {
                    ensure!(value.is_finite(), "nonfinite gradient for {name}");
                    *wide_norm = wide_norm.hypot(value);
                }
            }
            _ => unreachable!("validated gradient dtype"),
        }
    } else if gradient.numel() != 0 {
        if gradient.dtype() == DType::F64 {
            let scale_tensor = gradient.abs().await?.max(.., false).await?;
            let scale = scalar(&scale_tensor).await?;
            ensure!(scale.is_finite(), "nonfinite gradient for {name}");
            // Even an implementation of max that ignores NaNs must not let a
            // [0, NaN] gradient pass through the zero-norm case.
            let normalized = if scale == 0.0 {
                gradient.clone()
            } else {
                // Full tensor division avoids a rounded scalar reciprocal,
                // which can overflow for a finite subnormal scale.
                gradient.div(&scale_tensor).await?
            };
            let sum = scalar(&normalized.sqr().await?.sum(.., false).await?).await?;
            ensure!(sum.is_finite(), "nonfinite gradient for {name}");
            *wide_norm = wide_norm.hypot(scale * sum.sqrt());
        } else {
            // Every finite F32/BF16 square and its possible tensor-wide sum
            // fits F64, so only the final scalar needs host inspection.
            let sum = scalar(&reduction::sum_squares_f64(gradient).await?).await?;
            ensure!(sum.is_finite(), "nonfinite gradient for {name}");
            *squared_norm += sum;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[clumsy_compute_macros::test]
    async fn a_value_is_finite_when_every_element_is() {
        let strays = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        for stray in strays {
            let single = Tensor::from_vec(vec![1f32, stray, -2.], &[3]).unwrap();
            assert!(!all_finite(&single).await.unwrap(), "F32 {stray}");
            let double = Tensor::from_vec(vec![1f64, f64::from(stray), -2.], &[3]).unwrap();
            assert!(!all_finite(&double).await.unwrap(), "F64 {stray}");
            let brain = [BF16::ONE, BF16::from_f32(stray), BF16::from_f32(-2.)];
            let brain = Tensor::from_vec(brain.to_vec(), &[3]).unwrap();
            assert!(!all_finite(&brain).await.unwrap(), "BF16 {stray}");
        }
        let single = Tensor::from_vec(vec![1f32, f32::MAX, -2.], &[3]).unwrap();
        let double = Tensor::from_vec(vec![1f64, f64::MAX, f64::MIN], &[3]).unwrap();
        let brain = Tensor::from_vec(vec![BF16::ONE, BF16::from_f32(-2.)], &[2]).unwrap();
        let nothing = Tensor::from_vec(Vec::<f32>::new(), &[0]).unwrap();
        for finite in [single, double, brain, nothing] {
            assert!(all_finite(&finite).await.unwrap(), "{:?}", finite.dtype());
        }
        // An element type with no finite check is an error, not a value taken for finite.
        let whole = Tensor::from_vec(vec![1i32, 2], &[2]).unwrap();
        assert!(all_finite(&whole).await.is_err());
    }
}
