//! Host rotary rules and frequencies. A model builds its table from a
//! standardized rule with [`Frequencies::from_config`] or selects its rotated
//! width itself; each chooses its positions and builds its device tables.
//! Neither activation dtype nor KV format selects the scaling rule.
// YaRN and the rotary-document standardization adapted from Transformers 5.20.1
// `modeling_rope_utils.py` (`_compute_yarn_parameters`, `convert_rope_params_to_dict`,
// `standardize_rope_params`); see THIRD_PARTY_NOTICES.md.
// Copyright 2024 The HuggingFace Team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: host-side Rust frequency blending, attention scaling and validation;
// a key-moving reader of config objects in place of the config mixin.
use anyhow::{
    Context,
    Result,
    ensure,
};
use serde::{
    Deserialize,
    Serialize,
};

/// Transformers' `rope_type` spellings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum RopeType {
    #[default]
    Default,
    Linear,
    Dynamic,
    Yarn,
    Longrope,
    Llama3,
    Proportional,
    Axial,
}

/// One rotary rule as Transformers 5.20.1 saves it under `rope_parameters`.
/// Members no kind here reads are ignored on input. Plain data: nothing is
/// range-checked until [`Frequencies::from_config`].
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Rope {
    #[serde(default)]
    pub rope_type: RopeType,
    pub rope_theta: f32,
    /// Fraction of the head that rotates; unset, the whole head. A double, as
    /// Transformers multiplies it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partial_rotary_factor: Option<f64>,
    /// Channel pairs a multimodal table gives to the temporal, height and width axes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mrope_section: Option<[usize; 3]>,
    #[serde(flatten)]
    pub scaling: RopeScaling,
}

/// What one Transformers config class declares to `RotaryEmbeddingConfigMixin`,
/// and the kinds its Clumsy model runs.
#[derive(Clone, Copy, Debug)]
pub struct RopeClass {
    /// `default_theta`: the base when neither the rule nor its object states one.
    /// `None` for a format with no Transformers class to take one from.
    pub theta: Option<f32>,
    /// `default_rope_type`: what `default` is renamed to; `axial` for vision towers.
    pub kind: RopeType,
    /// The fraction the class supplies when its object states none. Only such
    /// a class rotates part of the head under `default`.
    pub partial_rotary_factor: Option<f64>,
    /// Kinds the model's rotary runs. [`standardize`] never reads this.
    pub kinds: &'static [RopeType],
}

impl RopeClass {
    /// Refuses a kind the model's rotary does not run. A family's config-only
    /// refusals call this, so a pretrained load stops before it acquires
    /// weights; [`Frequencies::from_config`] calls it again as the owner.
    pub fn runs(&self, kind: RopeType) -> Result<()> {
        ensure!(
            self.kinds.contains(&kind),
            "rope_type {kind:?} is not implemented for this model"
        );
        Ok(())
    }
    /// The mixin's own declarations, with unscaled rotation only.
    pub const TEXT: Self = Self {
        theta: Some(10_000.),
        kind: RopeType::Default,
        partial_rotary_factor: None,
        kinds: &[RopeType::Default],
    };
}

type Members = serde_json::Map<String, serde_json::Value>;

/// Rewrite the rotary members of one Transformers config object (a root,
/// `text_config` or `vision_config`) into the one spelling Transformers saves:
/// afterwards `rope_parameters` holds the rule, and `rope_scaling`, a root
/// `rope_theta` and a root `partial_rotary_factor` are gone. A filled
/// `rope_scaling` replaces `rope_parameters` whole. The base is the rule's,
/// else the object's, else the class's. Moves keys and checks no number: a
/// stated null stays, for the typed rule to refuse. Refuses a `rope_scaling`
/// or `rope_parameters` that is neither null nor an object, and a rule with
/// an object-valued member, which is how Transformers spells one rule per
/// layer type.
pub fn standardize(object: &mut Members, class: &RopeClass) -> Result<()> {
    let scaling = filled(object, "rope_scaling")?;
    let parameters = filled(object, "rope_parameters")?;
    let mut rule = scaling.or(parameters).unwrap_or_default();
    ensure!(
        !rule.values().any(serde_json::Value::is_object),
        "this model takes one rotary rule, not one per layer type"
    );
    if let Some(theta) = object.remove("rope_theta").or_else(|| class.theta.map(Into::into)) {
        rule.entry("rope_theta").or_insert(theta);
    }
    let partial = object
        .remove("partial_rotary_factor")
        .or_else(|| class.partial_rotary_factor.map(Into::into));
    if let Some(partial) = partial.filter(|partial| !partial.is_null()) {
        rule.entry("partial_rotary_factor").or_insert(partial);
    }
    name_kind(&mut rule, class.kind)?;
    // A kind that stretches trained positions takes the object's trained
    // context, else its own, else the position limit.
    if matches!(rule["rope_type"].as_str(), Some("yarn" | "llama3" | "longrope")) {
        if let Some(trained) = object.remove("original_max_position_embeddings") {
            rule.insert("original_max_position_embeddings".into(), trained);
        } else if let Some(limit) = object.get("max_position_embeddings") {
            rule.entry("original_max_position_embeddings")
                .or_insert_with(|| limit.clone());
        }
    }
    object.insert("rope_parameters".into(), rule.into());
    Ok(())
}

/// Remove `key` and return it when it is a filled rule: a non-empty object.
/// Absent, null and `{}` are not filled; any other JSON type is refused.
pub(crate) fn filled(object: &mut Members, key: &str) -> Result<Option<Members>> {
    match object.remove(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Object(rule)) => Ok((!rule.is_empty()).then_some(rule)),
        Some(_) => anyhow::bail!("{key} must be an object"),
    }
}

/// Give `rule` a `rope_type`: its own, else the older `type` spelling, else
/// `default`, which the class renames to `kind`. Removes `type`.
pub(crate) fn name_kind(rule: &mut Members, kind: RopeType) -> Result<()> {
    let older = rule.remove("type");
    let named = rule
        .entry("rope_type")
        .or_insert_with(|| older.unwrap_or_else(|| "default".into()));
    if named.as_str() == Some("default") {
        *named = serde_json::to_value(kind)?;
    }
    Ok(())
}

/// Inverse frequencies of the rotated channel pairs and the multiplier of
/// their cosines and sines.
#[derive(Clone, Debug, PartialEq)]
pub struct Frequencies {
    pub inverse: Box<[f32]>,
    pub attention: f32,
}

impl Frequencies {
    /// The rotary constructor. Refuses a kind outside `class.kinds` or one
    /// this constructor has no table for, a base
    /// that is not finite and positive, an empty or odd rotated width, and the
    /// YaRN members YaRN cannot compute with.
    ///
    /// `axial` rotates each half of the head by one image axis and ignores a
    /// stated fraction. So does `default` in a class that declares none: it
    /// rotates the whole head. Every other case rotates Transformers'
    /// `int(head_dim * partial_rotary_factor)` channels, refusing a fraction
    /// outside `(0, 1]` and, in a class that declares no fraction, a YaRN
    /// table narrower than the head.
    pub fn from_config(class: &RopeClass, rope: &Rope, head_dim: usize) -> Result<Self> {
        class.runs(rope.rope_type)?;
        ensure!(
            rope.rope_theta.is_finite() && rope.rope_theta > 0.,
            "rotary base {} must be finite and positive",
            rope.rope_theta
        );
        let scaling = match rope.rope_type {
            RopeType::Default | RopeType::Axial => RotaryScaling::Default,
            RopeType::Yarn => RotaryScaling::Yarn(&rope.scaling),
            kind => anyhow::bail!("rope_type {kind:?} has no frequency table here"),
        };
        let width = match rope.rope_type {
            RopeType::Axial => head_dim / 2,
            RopeType::Default if class.partial_rotary_factor.is_none() => head_dim,
            _ => {
                let fraction = rope.partial_rotary_factor.unwrap_or(1.);
                ensure!(
                    fraction > 0. && fraction <= 1.,
                    "partial_rotary_factor {fraction} is outside (0, 1]"
                );
                (head_dim as f64 * fraction) as usize
            }
        };
        ensure!(
            width == head_dim || rope.rope_type == RopeType::Axial || class.partial_rotary_factor.is_some(),
            "this model rotates the whole head; partial_rotary_factor selects {width} of {head_dim} channels"
        );
        ensure!(
            width != 0 && width.is_multiple_of(2),
            "rotated width {width} must be positive and even"
        );
        let (inverse, attention) = scaling.frequencies(rope.rope_theta, width)?;
        Ok(Self {
            inverse: inverse.into_boxed_slice(),
            attention,
        })
    }
}

/// Position axis (0 temporal, 1 height, 2 width) of channel pair `pair` in a
/// multimodal table. Height and width take every third pair below three times
/// their section, so a section past the last pair clamps there; the temporal
/// entry is never read.
pub fn mrope_axis(sections: [usize; 3], pair: usize) -> usize {
    match pair % 3 {
        axis @ (1 | 2) if pair / 3 < sections[axis] => axis,
        _ => 0,
    }
}

/// What `rope_type` `yarn` reads beside the base parameters. The other types
/// ignore its values. YaRN changes the rotations only: the longest sequence
/// stays `max_position_embeddings`, which a checkpoint raises itself.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct RopeScaling {
    /// How far positions stretch past the trained ones. YaRN requires it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub factor: Option<f32>,
    /// Positions the checkpoint was trained on. YaRN requires it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_max_position_embeddings: Option<usize>,
    /// Scale of every cosine and sine; unset, derived from `factor`, or from
    /// `mscale` and `mscale_all_dim` when both are set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_factor: Option<f32>,
    /// Turns within the trained positions above which a rotary pair keeps its
    /// trained frequency; unset, 32.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta_fast: Option<f32>,
    /// Turns below which a pair takes the stretched frequency; unset, 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta_slow: Option<f32>,
    /// Weight of the factor's logarithm in the numerator of the derived scale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mscale: Option<f32>,
    /// The same weight in its denominator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mscale_all_dim: Option<f32>,
    /// Whether the range of blended pairs is rounded outward to whole pairs;
    /// unset, it is.
    #[serde(default, deserialize_with = "truncate", skip_serializing_if = "Option::is_none")]
    pub truncate: Option<bool>,
}
/// Transformers rounds for a missing `truncate` and not for a null one.
fn truncate<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<bool>, D::Error> {
    Ok(Some(Option::<bool>::deserialize(deserializer)?.unwrap_or(false)))
}

pub(crate) enum RotaryScaling<'a> {
    Default,
    /// Keep fast pairs at their trained frequencies, stretch slow pairs, and
    /// blend across the range specified by the two rotation counts.
    Yarn(&'a RopeScaling),
}

impl RotaryScaling<'_> {
    /// Inverse frequencies for the `d / 2` channel pairs and the multiplier for
    /// their cosine and sine. The caller supplies a positive, even rotated width.
    pub(crate) fn frequencies(self, theta: f32, d: usize) -> Result<(Vec<f32>, f32)> {
        let trained = (0..d / 2).map(|i| theta.powf((2 * i) as f32 / d as f32));
        match self {
            Self::Default => Ok((trained.map(|frequency| 1. / frequency).collect(), 1.)),
            Self::Yarn(scaling) => {
                let original = scaling
                    .original_max_position_embeddings
                    .filter(|&positions| positions > 0)
                    .context("YaRN needs original_max_position_embeddings")?;
                let factor = scaling.factor.context("YaRN needs a factor")?;
                // The blended range divides by the base's logarithm.
                ensure!(theta != 1., "YaRN cannot place its blend with a rotary base of 1");
                let (fast, slow) = (
                    scaling.beta_fast.filter(|&beta| beta != 0.).unwrap_or(32.),
                    scaling.beta_slow.filter(|&beta| beta != 0.).unwrap_or(1.),
                );
                ensure!(
                    factor.is_finite()
                        && factor >= 1.
                        && fast.is_finite()
                        && fast > 0.
                        && slow.is_finite()
                        && slow > 0.,
                    "unsupported YaRN factor or rotation bounds"
                );
                let strength = |weight: f32| {
                    if factor <= 1. {
                        1.
                    } else {
                        0.1 * f64::from(weight) * f64::from(factor).ln() + 1.
                    }
                };
                let attention = match (scaling.attention_factor, scaling.mscale, scaling.mscale_all_dim) {
                    (Some(attention), ..) => f64::from(attention),
                    (None, Some(some), Some(all)) if some != 0. && all != 0. => strength(some) / strength(all),
                    _ => strength(1.),
                } as f32;
                // The pair that turns `count` times within the trained positions.
                let pair = |count: f32| {
                    d as f64 * (original as f64 / (f64::from(count) * 2. * std::f64::consts::PI)).ln()
                        / (2. * f64::from(theta).ln())
                };
                let (mut low, mut high) = (pair(fast), pair(slow));
                if scaling.truncate.unwrap_or(true) {
                    (low, high) = (low.floor(), high.ceil());
                }
                let (low, mut high) = (low.max(0.), high.min((d - 1) as f64));
                if low == high {
                    high += 0.001;
                }
                let frequencies = trained
                    .enumerate()
                    .map(|(i, frequency)| {
                        let ramp = ((i as f32 - low as f32) / (high - low) as f32).clamp(0., 1.);
                        let kept = 1. - ramp;
                        1. / (factor * frequency) * (1. - kept) + 1. / frequency * kept
                    })
                    .collect::<Vec<_>>();
                ensure!(
                    attention.is_finite() && attention > 0. && frequencies.iter().all(|f| f.is_finite()),
                    "unsupported YaRN attention factor or frequencies"
                );
                Ok((frequencies, attention))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    const YARN: &[RopeType] = &[RopeType::Default, RopeType::Yarn];
    const AXIAL: RopeClass = RopeClass {
        kind: RopeType::Axial,
        kinds: &[RopeType::Axial],
        ..RopeClass::TEXT
    };

    /// The declarations of each Transformers class the reference probes, with
    /// the kinds its Clumsy model runs.
    fn class(family: &str) -> RopeClass {
        match family {
            "smollm3" => crate::smollm::smollm3::ROPE,
            "qwen3_5_text" => RopeClass {
                partial_rotary_factor: Some(0.25),
                kinds: YARN,
                ..RopeClass::TEXT
            },
            "qwen3_vl_text" => RopeClass {
                theta: Some(500_000.),
                ..RopeClass::TEXT
            },
            "qwen3" | "qwen3_asr" => RopeClass::TEXT,
            "qwen3_vl_vision" | "qwen3_5_vision" => AXIAL,
            "gemma4_vision" => RopeClass {
                theta: Some(100.),
                ..AXIAL
            },
            other => panic!("no single-rule class {other}"),
        }
    }

    /// Documents Transformers builds a table from and this reader refuses: a
    /// falsy `rope_scaling` that is not an object, a YaRN factor that is null
    /// or below one, a YaRN table narrower than a head whose class rotates it
    /// whole, an odd rotated width, and kinds the model does not run.
    const REFUSED: &[(&str, &str)] = &[
        ("smollm3", "false_scaling"),
        ("smollm3", "yarn_null_factor"),
        ("smollm3", "yarn_small_factor"),
        ("smollm3", "yarn_partial"),
        ("smollm3", "linear"),
        ("smollm3", "llama3"),
        ("qwen3_5_text", "odd_rotated_width"),
        ("qwen3_vl_text", "scaling_replaces_with_yarn"),
    ];

    fn close(ours: f32, theirs: f32) -> bool {
        (ours - theirs).abs() <= theirs.abs() * 1e-5
    }

    /// `tests/fixtures/rope_oracle.json` records what Transformers 5.20.1 makes
    /// of each document; `tests/fixture.py rope-oracle` regenerates it.
    #[test]
    fn the_reader_and_the_constructor_match_transformers() -> Result<()> {
        let reference: Value = serde_json::from_str(include_str!("../tests/fixtures/rope_oracle.json"))?;
        let mut compared = 0;
        for (family, probes) in reference["probes"].as_object().context("probes")? {
            // Gemma text keeps one rule per layer type, which its own reader handles.
            if family == "gemma4_text" {
                continue;
            }
            let class = class(family);
            for (name, probe) in probes.as_object().context("family")? {
                let label = format!("{family}/{name}");
                let mut object = reference["geometry"][family].as_object().context("geometry")?.clone();
                object.extend(probe["members"].as_object().context("members")?.clone());
                let width = |key: &str| object.get(key).and_then(Value::as_u64).map(|width| width as usize);
                let head_dim = width("head_dim")
                    .or_else(|| Some(width("hidden_size")? / width("num_attention_heads")?))
                    .context("head width")?;
                let built = (|| {
                    standardize(&mut object, &class)?;
                    let rope: Rope = serde_json::from_value(object["rope_parameters"].clone())?;
                    Frequencies::from_config(&class, &rope, head_dim).map(|frequencies| (frequencies, rope))
                })();
                if probe["build"] != "ok" || REFUSED.contains(&(family.as_str(), name.as_str())) {
                    assert!(built.is_err(), "{label} must be refused");
                    continue;
                }
                let (frequencies, rope) = built.with_context(|| label.clone())?;
                let mut saved = probe["built_rope_parameters"].clone();
                saved.as_object_mut().context("rule")?.remove("type");
                assert_eq!(object["rope_parameters"], saved, "{label}");
                let inverse = probe["inv_freq"].as_array().context("inv_freq")?;
                assert_eq!(frequencies.inverse.len(), inverse.len(), "{label}");
                for (ours, theirs) in frequencies.inverse.iter().zip(inverse) {
                    let theirs = f32::from_bits(theirs.as_u64().context("bits")? as u32);
                    assert!(close(*ours, theirs), "{label}: {ours} != {theirs}");
                }
                let attention = probe["attention_scaling"].as_f64().context("attention")? as f32;
                assert!(close(frequencies.attention, attention), "{label}");
                if let Some(axes) = probe["axes"].as_array() {
                    let sections: [usize; 3] = serde_json::from_value(probe["mrope_section"].clone())?;
                    assert!(rope.mrope_section.is_none_or(|stated| stated == sections), "{label}");
                    for (pair, axis) in axes.iter().enumerate() {
                        assert_eq!(
                            Some(mrope_axis(sections, pair) as u64),
                            axis.as_u64(),
                            "{label} pair {pair}"
                        );
                    }
                }
                compared += 1;
            }
        }
        assert!(compared > 50, "{compared} probes compared");
        Ok(())
    }

    /// Transformers truncates the double product: `int(100 * 0.29)` is 28
    /// there, and 29 when the fraction and the product are single precision.
    #[test]
    fn the_rotated_width_truncates_the_double_product() -> Result<()> {
        let class = RopeClass {
            partial_rotary_factor: Some(0.25),
            ..RopeClass::TEXT
        };
        let rope: Rope = serde_json::from_value(serde_json::json!({
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.29,
        }))?;
        assert_eq!(Frequencies::from_config(&class, &rope, 100)?.inverse.len(), 14);
        Ok(())
    }
}
