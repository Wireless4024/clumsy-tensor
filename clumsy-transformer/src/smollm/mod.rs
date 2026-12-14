//! SmolLM model family.

pub mod smollm3;

use crate::model::Architecture;

pub(crate) const ARCHITECTURES: &[&Architecture] = &[&smollm3::ARCHITECTURE];
