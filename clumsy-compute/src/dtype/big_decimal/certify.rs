use super::{
    DecimalError,
    MathContext,
};

/// `None` asks for another rung; an error from the attempt is terminal, even
/// `RoundingUncertain`. Only the evaluator knows which failures more digits can fix.
pub(super) fn retry<T>(
    first: usize,
    capacity: usize,
    guard: usize,
    mut attempt: impl FnMut(usize) -> Result<Option<T>, DecimalError>,
) -> Result<T, DecimalError> {
    let mut rung = first.min(capacity);
    #[rustc_unroll(never)]
    loop {
        if let Some(value) = attempt(rung)? {
            return Ok(value);
        }
        if rung == capacity {
            return Err(DecimalError::RoundingUncertain);
        }
        rung = rung.saturating_add(guard.max(rung / 2)).min(capacity);
    }
}

/// Elementary and special enclosures count significant digits. Constants
/// instead pass a cache-aware first rung in decimal places directly to `retry`.
pub(super) fn with_precision<T>(
    context: &MathContext,
    capacity: u32,
    guard: u32,
    mut attempt: impl FnMut(u32) -> Result<Option<T>, DecimalError>,
) -> Result<T, DecimalError> {
    retry(
        context.precision().saturating_add(guard) as usize,
        capacity as usize,
        guard as usize,
        |rung| {
            // The rung never exceeds the supplied u32 capacity.
            attempt(rung as u32)
        },
    )
}
