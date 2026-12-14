//! Gemma model family.

pub mod gemma4;

use crate::model::Architecture;

pub(crate) const ARCHITECTURES: &[&Architecture] = &[&gemma4::ARCHITECTURE];
