//! Paired device-event measurements for Clumsy and upstream GGML kernels.
use std::time::Duration;

/// One A–B–B–A bracket. Each interval covers the same number of launches.
#[derive(Debug)]
pub struct Bracket {
    pub clumsy: [Duration; 2],
    pub ggml: [Duration; 2],
}

impl Bracket {
    /// Clumsy time / upstream time, or `None` when the reference interval is zero.
    pub fn ratio(&self) -> Option<f64> {
        let reference = self.ggml.iter().map(Duration::as_secs_f64).sum::<f64>();
        (reference > 0.0).then(|| self.clumsy.iter().map(Duration::as_secs_f64).sum::<f64>() / reference)
    }
}

/// Take device intervals from two warmed, output-checked cases. Each callback
/// must time only its agreed stage on the same stream, not allocation or readback.
pub fn abba<E>(
    mut clumsy: impl FnMut() -> Result<Duration, E>,
    mut ggml: impl FnMut() -> Result<Duration, E>,
) -> Result<Bracket, E> {
    let a1 = clumsy()?;
    let b1 = ggml()?;
    let b2 = ggml()?;
    let a2 = clumsy()?;
    Ok(Bracket {
        clumsy: [a1, a2],
        ggml: [b1, b2],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn pairs_outer_and_inner_intervals_in_launch_order() {
        let order = RefCell::new(String::new());
        let sample = |label| {
            let mut order = order.borrow_mut();
            order.push(label);
            Ok::<_, ()>(Duration::from_micros([2, 1, 3, 6][order.len() - 1]))
        };
        let bracket = abba(|| sample('A'), || sample('B')).unwrap();
        assert_eq!(order.into_inner(), "ABBA");
        assert_eq!(bracket.ratio(), Some(2.0));
    }
}
