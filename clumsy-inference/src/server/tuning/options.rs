//! Persisted tuning intent. Traffic history and measured recipes have separate
//! ownership; these options choose collection and explicit load-time preparation.
use anyhow::{
    Result,
    ensure,
};
use clumsy_tensor::{
    TuningLevel,
    U24,
};
use clumsy_transformer::decoder::{
    PreparationCase,
    workload::MAX_LANES,
};
use serde::{
    Deserialize,
    Serialize,
};

const MAX_CASES: usize = isize::MAX as usize / size_of::<PreparationCase>();
const MAX_TOKENS: u64 = isize::MAX as u64 / size_of::<U24>() as u64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(in crate::server) enum Mode {
    /// Serve at heuristic effort without traffic collection or a model profile.
    #[default]
    Off,
    /// Collect traffic and retain a model profile without measured preparation.
    Observe,
    /// Prepare retained history before admission; empty history performs no work.
    /// Reloading refreshes sparse profiles, while compatible exact recipes may
    /// still be reused. This is not a forced search of every operation family.
    Prepare,
    /// Collect traffic while bypassing tuning records, prediction and measurement.
    Bypass,
}
impl Mode {
    pub(in crate::server) fn active(self) -> bool {
        self != Self::Off
    }
    pub(in crate::server) fn bypassed(self) -> bool {
        self == Self::Bypass
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(in crate::server) enum Effort {
    #[default]
    Plans,
    Parameters,
}
impl Effort {
    pub(in crate::server) fn level(self) -> TuningLevel {
        match self {
            Self::Plans => TuningLevel::Plans,
            Self::Parameters => TuningLevel::Parameters,
        }
    }
}

/// One replaceable setting: omitted fields inside an explicit object use these
/// defaults. Request-level null resets the complete object to its default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, schemars::JsonSchema)]
#[schemars(default, deny_unknown_fields)]
pub(in crate::server) struct Options {
    pub mode: Mode,
    pub effort: Effort,
    #[schemars(range(min = 1, max = MAX_CASES))]
    pub max_cases: usize,
    #[schemars(range(min = 1, max = MAX_TOKENS))]
    pub max_tokens: u64,
    #[schemars(range(min = 1, max = MAX_LANES))]
    pub max_lanes: usize,
}
impl<'de> Deserialize<'de> for Options {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(default, deny_unknown_fields)]
        struct Fields {
            mode: Mode,
            effort: Effort,
            max_cases: usize,
            max_tokens: u64,
            max_lanes: usize,
        }
        impl Default for Fields {
            fn default() -> Self {
                let options = Options::default();
                Self {
                    mode: options.mode,
                    effort: options.effort,
                    max_cases: options.max_cases,
                    max_tokens: options.max_tokens,
                    max_lanes: options.max_lanes,
                }
            }
        }
        struct Object;
        impl<'de> serde::de::Visitor<'de> for Object {
            type Value = Options;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a workload tuning object")
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                let fields = Fields::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                Ok(Options {
                    mode: fields.mode,
                    effort: fields.effort,
                    max_cases: fields.max_cases,
                    max_tokens: fields.max_tokens,
                    max_lanes: fields.max_lanes,
                })
            }
        }
        deserializer.deserialize_map(Object)
    }
}
impl Default for Options {
    fn default() -> Self {
        Self {
            mode: Mode::Off,
            effort: Effort::Plans,
            max_cases: 8,
            max_tokens: 8192,
            max_lanes: 8,
        }
    }
}
impl Options {
    pub(in crate::server) fn parse(value: &str) -> Result<Self, String> {
        let options: Self = serde_json::from_str(value).map_err(|error| error.to_string())?;
        options.validate().map_err(|error| error.to_string())?;
        Ok(options)
    }
    pub(in crate::server) fn validate(self) -> Result<()> {
        ensure!(
            (1..=MAX_CASES).contains(&self.max_cases),
            "tuning case budget must be positive and addressable"
        );
        ensure!(
            (1..=MAX_TOKENS).contains(&self.max_tokens),
            "tuning token budget must be positive and addressable"
        );
        ensure!(
            (1..=MAX_LANES).contains(&self.max_lanes),
            "tuning lane budget must be in 1..=64"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_tuning_object_rejects_invalid_budgets_and_unknown_policy() -> Result<()> {
        assert_eq!(Options::parse("{}").unwrap(), Options::default());
        for value in [
            serde_json::json!([]),
            serde_json::json!(["observe"]),
            serde_json::json!({"mode":"unknown"}),
            serde_json::json!({"effort":"heuristic"}),
            serde_json::json!({"effort":2}),
            serde_json::json!({"max_cases":0}),
            serde_json::json!({"max_cases":usize::MAX}),
            serde_json::json!({"max_tokens":0}),
            serde_json::json!({"max_tokens":u64::MAX}),
            serde_json::json!({"max_lanes":0}),
            serde_json::json!({"max_lanes":65}),
            serde_json::json!({"max_tokens":null}),
            serde_json::json!({"retune":true}),
            serde_json::Value::Null,
        ] {
            assert!(Options::parse(&value.to_string()).is_err(), "{value}");
        }
        let maximum = Options {
            max_cases: MAX_CASES,
            max_tokens: MAX_TOKENS,
            max_lanes: MAX_LANES,
            ..Options::default()
        };
        maximum.validate()?;
        assert_eq!(Options::parse(&serde_json::to_string(&maximum)?).unwrap(), maximum);
        Ok(())
    }
}
