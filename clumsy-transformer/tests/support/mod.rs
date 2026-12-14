pub mod metrics;
pub mod numerics;

use clumsy_transformer::U24;
use serde::{
    Deserialize,
    Deserializer,
    de::Error,
};

/// Preserve saved fixture IDs and translate their u32 ignored-label sentinel.
#[allow(
    dead_code,
    reason = "Shared support is also included by reference tests without token inputs"
)]
pub fn tokens<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<U24>, D::Error> {
    Vec::<u32>::deserialize(deserializer)?
        .into_iter()
        .map(|id| {
            if id == u32::MAX {
                Ok(U24::new(U24::MAX))
            } else {
                U24::checked(id).ok_or_else(|| D::Error::custom("fixture token exceeds U24 capacity"))
            }
        })
        .collect()
}
