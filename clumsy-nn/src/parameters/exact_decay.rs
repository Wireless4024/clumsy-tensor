use crate::{
    DType,
    Result,
};
use anyhow::{
    bail,
    ensure,
};
use clumsy_tensor::optim::OptimizerScalar;
use serde::{
    Deserialize,
    Serialize,
    de::DeserializeOwned,
};
use std::rc::Rc;

/// Exact typed multiplier, independent of optimizer and decimal limb count.
/// The private payload preserves scalar representation, including decimal scale.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Wire")]
pub struct ExactDecayMultiplier {
    dtype: DType,
    value: Rc<str>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    dtype: DType,
    value: Rc<str>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DecimalWords {
    coefficient: Vec<u32>,
    scale: i32,
}
impl TryFrom<Wire> for ExactDecayMultiplier {
    type Error = anyhow::Error;
    fn try_from(wire: Wire) -> Result<Self> {
        let value = match wire.dtype {
            DType::F32 => {
                let value: f32 = serde_json::from_str(&wire.value)?;
                valid(value)?;
                serde_json::to_string(&value)?
            }
            DType::F64 => {
                let value: f64 = serde_json::from_str(&wire.value)?;
                valid(value)?;
                serde_json::to_string(&value)?
            }
            DType::BigDecimal { limbs } => {
                ensure!(
                    wire.dtype.storage_bytes(1).is_some(),
                    "invalid decimal multiplier dtype"
                );
                let value: DecimalWords = serde_json::from_str(&wire.value)?;
                ensure!(
                    value.coefficient.len() == limbs.get() as usize,
                    "decimal multiplier coefficient width mismatch"
                );
                ensure!(
                    value.coefficient.last().is_some_and(|word| word & 0x8000_0000 == 0),
                    "decay multiplier must be nonnegative"
                );
                serde_json::to_string(&value)?
            }
            _ => bail!("unsupported exact multiplier dtype {:?}", wire.dtype),
        };
        Ok(Self {
            dtype: wire.dtype,
            value: value.into(),
        })
    }
}
fn valid<T: OptimizerScalar>(value: T) -> Result<()> {
    ensure!(
        value.finite() && value >= T::ZERO,
        "decay multiplier must be finite and nonnegative"
    );
    Ok(())
}
impl ExactDecayMultiplier {
    pub fn new<T: clumsy_compute::Scalar + Serialize>(value: T) -> Result<Self> {
        Wire {
            dtype: T::DTYPE,
            value: serde_json::to_string(&value)?.into(),
        }
        .try_into()
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub(super) fn value<T: OptimizerScalar + DeserializeOwned>(&self) -> Result<T> {
        ensure!(
            self.dtype == T::DTYPE,
            "decay multiplier dtype differs from optimizer working dtype"
        );
        let value = serde_json::from_str(&self.value)?;
        valid(value)?;
        Ok(value)
    }
}
