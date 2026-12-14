use std::{
    ffi::OsStr,
    io,
};

/// Search effort on a cache miss or upgrade. Lower requests can reuse deeper searches.
#[cfg_attr(feature = "autotune", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[repr(u8)]
pub enum TuningLevel {
    /// Level 0: take the first eligible heuristic choice without timing.
    Heuristic = 0,
    /// Level 1: compare eligible kernel plans at representative settings.
    Plans = 1,
    /// Level 2: also compare supported parameter variations.
    Parameters = 2,
    /// Level 9: includes the full parameter search, with no additional trials.
    AbsoluteCinema = 9,
}

/// Whether an operation uses tuning records at all. Bypass selects and prepares
/// the family's ordinary heuristic before registry, key, disk or timer setup.
/// Enabled level zero still reuses compatible live or persisted configurations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TuningPolicy {
    Bypass,
    Enabled(TuningLevel),
}

/// Why an enrolled operation selected its recipe. An exact hit describes prior
/// search effort, not a new timing. A profile ranking remains a prediction even
/// at its sampled extent unless an exact record was selected; `measured_at`
/// identifies the original sample's declared coordinate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProfileProvenance {
    Heuristic,
    ExactCache { searched_level: TuningLevel },
    Prediction { measured_at: u64 },
    Measured { searched_level: TuningLevel },
}

impl TuningLevel {
    /// Actual search effort; level 9 adds no trials beyond Parameters.
    #[cfg(feature = "autotune")]
    pub(crate) fn search_level(self) -> Self {
        self.min(Self::Parameters)
    }

    /// Read `CLUMSY_KERNEL_AUTOTUNE_EFFORT`: `0` = heuristic, `1` = plans,
    /// `2` = parameters, `9` = absolute cinema. Unset returns `Ok(None)` so the caller chooses its
    /// default. Any other value, including an empty value, is invalid.
    pub fn from_env() -> io::Result<Option<Self>> {
        Self::from_env_value(std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_EFFORT").as_deref())
    }

    fn from_env_value(value: Option<&OsStr>) -> io::Result<Option<Self>> {
        let Some(value) = value else { return Ok(None) };
        match value.to_str() {
            Some("0") => Ok(Some(Self::Heuristic)),
            Some("1") => Ok(Some(Self::Plans)),
            Some("2") => Ok(Some(Self::Parameters)),
            Some("9") => Ok(Some(Self::AbsoluteCinema)),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "CLUMSY_KERNEL_AUTOTUNE_EFFORT must be 0, 1, 2, or 9",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_absence_delegates_the_default() {
        assert_eq!(TuningLevel::from_env_value(None).unwrap(), None);
        for (value, level) in [
            ("0", TuningLevel::Heuristic),
            ("1", TuningLevel::Plans),
            ("2", TuningLevel::Parameters),
            ("9", TuningLevel::AbsoluteCinema),
        ] {
            assert_eq!(
                TuningLevel::from_env_value(Some(OsStr::new(value))).unwrap(),
                Some(level)
            );
        }
        for value in ["", "3", "99", "unknown"] {
            assert_eq!(
                TuningLevel::from_env_value(Some(OsStr::new(value))).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }
    }
}
