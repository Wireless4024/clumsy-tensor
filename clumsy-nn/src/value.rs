//! Initialization binds compute-owned scalar configuration to Tensor storage.
use crate::{
    DType,
    Device,
    Literal,
    Result,
    Rng,
    TensorMut,
};
use anyhow::{
    bail,
    ensure,
};
use clumsy_compute::{
    LiteralValue,
    LiteralVisitor,
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;
use serde::{
    Deserialize,
    Serialize,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fan {
    In,
    Out,
}

/// Seed-free recipes. The request's shared RNG is used only on a store miss.
/// Fan-based shapes are [out, in, spatial...]; an empty fan initializes zeros.
/// Working arithmetic is F32 for F32/BF16 and F64 for F64.
///
/// # What to use
/// Choose by activation and architectural role, not total parameter count.
/// These are starting points, not convergence guarantees.
///
/// | Layer / use | Starting recipe |
/// |---|---|
/// | ReLU hidden layer | `KaimingNormal` or `KaimingUniform`, `Fan::In`, gain `sqrt(2)` |
/// | Leaky ReLU with negative slope `a` | Kaiming, `Fan::In`, gain `sqrt(2 / (1 + a*a))` |
/// | Plain linear projection | Kaiming fan-in with gain `1`, or Xavier gain `1` to balance both fans |
/// | Tanh network | Xavier with activation-appropriate gain; `5/3` is PyTorch's convention |
/// | Deep residual / Transformer block | Follow its model recipe; selected residual-output projections may need depth scaling |
/// | LoRA | Preserve base weights, randomize A, zero B; do not initialize both factors to zero |
/// | Checkpoint resume | Reuse saved values; no fallback initialization for missing weights |
///
/// Kaiming variance is `gain^2 / fan`; Xavier variance is
/// `2 * gain^2 / (fan_in + fan_out)`. Uniform bounds are `sqrt(3)` times
/// that standard deviation. Matched variance does not make normal and uniform
/// distributions identical. Width changes the fans; residual depth is a separate
/// model-level decision. Sampling throughput does not establish training quality.
///
/// Gain/initializer reference: <https://docs.pytorch.org/docs/2.14/nn.init.html>.
/// Residual-scaling example (architecture-specific, not a universal rule):
/// <https://huggingface.co/transformers/v4.12.5/_modules/transformers/models/gpt2/modeling_gpt2.html>.
/// LoRA reference: <https://huggingface.co/docs/peft/package_reference/lora>.
///
/// [`crate::linear`] defaults to Kaiming normal, fan-in, ReLU gain, with a
/// separate uniform bias. [`crate::with_linear_init`] changes weights only;
/// a fan-based matrix recipe must not be applied to a one-dimensional bias.
/// `Init::default()` remains `Zeros` for generic state, not the Linear default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case", deny_unknown_fields)]
pub enum Init {
    #[default]
    Zeros,
    Const(Literal),
    Uniform {
        min: f64,
        max: f64,
    },
    Normal {
        mean: f64,
        std: f64,
    },
    KaimingUniform {
        fan: Fan,
        gain: f64,
    },
    KaimingNormal {
        fan: Fan,
        gain: f64,
    },
    XavierUniform {
        gain: f64,
    },
    XavierNormal {
        gain: f64,
    },
}
impl Init {
    pub async fn tensor(self, shape: &[usize], dtype: DType, device: &Device, rng: &Rng) -> Result<TensorMut> {
        let recipe = match self {
            Self::KaimingUniform { fan, gain } | Self::KaimingNormal { fan, gain } => {
                let (fan_in, fan_out) = fans(shape)?;
                let size = match fan {
                    Fan::In => fan_in,
                    Fan::Out => fan_out,
                };
                scaled(self, gain, size as f64)?
            }
            Self::XavierUniform { gain } | Self::XavierNormal { gain } => {
                let (fan_in, fan_out) = fans(shape)?;
                scaled(self, gain, (fan_in as f64 + fan_out as f64) / 2.)?
            }
            recipe => recipe,
        };
        let literal = match recipe {
            Self::Uniform { min, max } => return rng.uniform(shape, dtype, device, min, max).await,
            Self::Normal { mean, std } => return rng.normal(shape, dtype, device, mean, std).await,
            Self::Zeros => {
                if matches!(dtype, DType::BigDecimal { .. }) {
                    return clumsy_tensor::optim::zero_state(dtype, shape, device).await;
                }
                if dtype == DType::F8E8M0FNU {
                    bail!("E8M0 has no numerical zero; supply an explicit scale");
                }
                Literal::new(dtype, 0)?
            }
            Self::Const(value) => {
                ensure!(
                    value.dtype == dtype,
                    "initializer dtype differs from requested {dtype:?}"
                );
                value
            }
            _ => unreachable!("fan recipe is resolved before execution"),
        };
        struct Fill<'a> {
            shape: &'a [usize],
            device: &'a Device,
        }
        impl<'a> LiteralVisitor for Fill<'a> {
            type Output = LocalBoxFuture<'a, Result<TensorMut>>;
            fn visit<T: LiteralValue>(self, value: T) -> Self::Output {
                TensorMut::full(value, self.shape, self.device).boxed_local()
            }
        }
        literal.visit(Fill { shape, device })?.await
    }
}

fn fans(shape: &[usize]) -> Result<(usize, usize)> {
    ensure!(
        shape.len() >= 2,
        "fan initialization requires [out, in, spatial...] dimensions"
    );
    let spatial = shape[2..]
        .iter()
        .try_fold(1usize, |size, &dim| size.checked_mul(dim))
        .ok_or_else(|| anyhow::anyhow!("fan size overflow"))?;
    let fan_in = shape[1]
        .checked_mul(spatial)
        .ok_or_else(|| anyhow::anyhow!("fan-in overflow"))?;
    let fan_out = shape[0]
        .checked_mul(spatial)
        .ok_or_else(|| anyhow::anyhow!("fan-out overflow"))?;
    Ok((fan_in, fan_out))
}
fn scaled(init: Init, gain: f64, fan: f64) -> Result<Init> {
    ensure!(
        gain.is_finite() && gain >= 0.,
        "initializer gain must be finite and nonnegative"
    );
    if fan == 0. || gain == 0. {
        return Ok(Init::Zeros);
    }
    let std = gain / fan.sqrt();
    ensure!(
        std.is_finite() && std > 0.,
        "positive initializer gain must produce a positive finite standard deviation"
    );
    match init {
        Init::KaimingUniform { .. } | Init::XavierUniform { .. } => {
            let bound = 3f64.sqrt() * std;
            Ok(Init::Uniform {
                min: -bound,
                max: bound,
            })
        }
        _ => Ok(Init::Normal { mean: 0., std }),
    }
}
