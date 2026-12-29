//! Typed absolute-value controls indexed by completed optimizer updates.
use super::*;
use clumsy_tensor::optim::OptimizerScalar;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepControls<T = f32> {
    pub learning_rate: T,
    pub weight_decay: T,
}
impl<T: OptimizerScalar> StepControls<T> {
    pub fn validate(&self) -> Result<()> {
        rate(self.learning_rate)?;
        rate(self.weight_decay)?;
        self.learning_rate.try_mul(self.weight_decay)?;
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulePoint<T> {
    pub step: u64,
    pub value: T,
}
/// Values are absolute rates, not multipliers of the previous update's rate.
/// Linear/cosine `transition_steps` counts intervals: zero selects `end`
/// immediately; one uses `start` at `start_step` and `end` on the next update.
/// Values before the transition hold `start`; after it they hold `end`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "parameters", rename_all = "snake_case", deny_unknown_fields)]
pub enum Schedule<T> {
    Constant(T),
    Linear {
        start: T,
        end: T,
        start_step: u64,
        transition_steps: u64,
    },
    Cosine {
        start: T,
        end: T,
        start_step: u64,
        transition_steps: u64,
    },
    Piecewise {
        initial: T,
        points: Vec<SchedulePoint<T>>,
    },
}
fn rate<T: OptimizerScalar>(value: T) -> Result<()> {
    ensure!(
        value.finite() && value >= T::ZERO,
        "scheduled rates must be finite and nonnegative"
    );
    Ok(())
}
impl<T: OptimizerElement> Schedule<T> {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Constant(value) => rate(*value),
            Self::Linear { start, end, .. } | Self::Cosine { start, end, .. } => {
                rate(*start)?;
                rate(*end)
            }
            Self::Piecewise { initial, points } => {
                rate(*initial)?;
                let mut previous = None;
                for point in points {
                    ensure!(
                        previous.is_none_or(|step| step < point.step),
                        "schedule points must have strictly increasing integer steps"
                    );
                    rate(point.value)?;
                    previous = Some(point.step);
                }
                Ok(())
            }
        }
    }
    /// Pure evaluation: this does not advance a clock or publish metadata.
    /// Cosine uses the registered scalar's CPU Tensor operation and typed pi;
    /// decimal values never pass through binary floating point.
    pub async fn value_at(&self, completed_updates: u64) -> Result<T> {
        self.validate()?;
        match self {
            Self::Constant(value) => Ok(*value),
            Self::Piecewise { initial, points } => Ok(points
                .iter()
                .rev()
                .find(|point| point.step <= completed_updates)
                .map_or(*initial, |point| point.value)),
            Self::Linear {
                start,
                end,
                start_step,
                transition_steps,
            }
            | Self::Cosine {
                start,
                end,
                start_step,
                transition_steps,
            } => {
                if completed_updates < *start_step {
                    return Ok(*start);
                }
                let elapsed = completed_updates - *start_step;
                if elapsed >= *transition_steps {
                    return Ok(*end);
                }
                if elapsed == 0 {
                    return Ok(*start);
                }
                let fraction = T::from_u64(elapsed)?.try_div(T::from_u64(*transition_steps)?)?;
                let fraction = if matches!(self, Self::Cosine { .. }) {
                    let angle = fraction.try_mul(T::pi()?)?;
                    let cosine =
                        clumsy_tensor::no_grad(async { Tensor::from_slice(&[angle], &[])?.cos().await }).await?;
                    T::ONE
                        .try_sub(cosine.as_slice::<T>()?[0])?
                        .try_div(T::ONE.try_add(T::ONE)?)?
                } else {
                    fraction
                };
                let value = start.try_add(end.try_sub(*start)?.try_mul(fraction)?)?;
                rate(value)?;
                Ok(value)
            }
        }
    }
}
/// Independent overrides. An absent schedule returns the exact stored base
/// value without identity arithmetic or premature decimal normalization.
///
/// Optimizers evaluate these curves using the number of completed updates with
/// at least one present gradient, starting at zero. All-missing calls do not
/// advance that clock; present-zero gradients do. A compute-only mesh seat
/// follows the owners' clock on each committed window. Each parameter's Adam bias
/// correction has its own present-gradient count. Local decay policies apply
/// after the global scheduled decay is selected.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepSchedules<T = f32> {
    pub learning_rate: Option<Schedule<T>>,
    pub weight_decay: Option<Schedule<T>>,
}
impl<T> Default for StepSchedules<T> {
    fn default() -> Self {
        Self {
            learning_rate: None,
            weight_decay: None,
        }
    }
}
impl<T: OptimizerElement> StepSchedules<T> {
    pub fn validate(&self) -> Result<()> {
        if let Some(value) = &self.learning_rate {
            value.validate()?;
        }
        if let Some(value) = &self.weight_decay {
            value.validate()?;
        }
        Ok(())
    }
    pub async fn value_at(&self, base: StepControls<T>, completed_updates: u64) -> Result<StepControls<T>> {
        let value = StepControls {
            learning_rate: match &self.learning_rate {
                Some(value) => value.value_at(completed_updates).await?,
                None => base.learning_rate,
            },
            weight_decay: match &self.weight_decay {
                Some(value) => value.value_at(completed_updates).await?,
                None => base.weight_decay,
            },
        };
        value.validate()?;
        Ok(value)
    }
}
