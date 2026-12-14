//! Typed readings of Hugging Face `generation_config.json`. Text decoders read stop
//! tokens, profiles read sampling hints, and greedy speech transcribers read `GreedyControls`.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    Result,
    SamplingHints,
};
use serde::{
    Deserialize,
    Deserializer,
    de::IgnoredAny,
};

/// HF's `int | list[int]` token-ID spelling.
pub(crate) fn one_or_many<'de, D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Box<[u32]>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Ids {
        One(u32),
        Many(Box<[u32]>),
    }
    Ok(match Ids::deserialize(deserializer)? {
        Ids::One(id) => Box::new([id]),
        Ids::Many(ids) => ids,
    })
}

/// Saved stop tokens. Through `Option`, `null` reads as absent.
#[derive(Deserialize)]
#[serde(transparent)]
pub(crate) struct EosTokens(#[serde(deserialize_with = "one_or_many")] Box<[u32]>);
impl EosTokens {
    pub(crate) fn ids(&self) -> &[u32] {
        &self.0
    }
    /// Decoding stops on membership, so order and repeats do not change a stop set.
    pub(crate) fn same_set(&self, other: &[u32]) -> bool {
        self.0.iter().all(|id| other.contains(id)) && other.iter().all(|id| self.0.contains(id))
    }
}

/// Stop tokens control decoding. Sampling hints travel with the checkpoint,
/// but only the caller decides whether to use them.
#[derive(Deserialize)]
pub(crate) struct GenerationConfig {
    pub(crate) eos_token_id: Option<EosTokens>,
    #[serde(flatten)]
    pub(crate) sampling: SamplingHints,
}

pub(super) fn hints(value: SamplingHints) -> Option<SamplingHints> {
    (value != SamplingHints::default()).then_some(value)
}

impl super::PretrainedSource {
    /// Read optional sampling hints without loading weights. HF sources use their
    /// generation config; a self-describing archive never borrows a neighboring file.
    pub async fn load_sampling_hints(&self) -> Result<Option<SamplingHints>> {
        if let super::Location::Native { generation, .. } = &self.location {
            return Ok(generation.sampling);
        }
        Ok(self.hf_generation_config::<SamplingHints>().await?.and_then(hints))
    }
}

/// Saved generation controls that move Transformers 5.20.1 off plain greedy argmax for every model family and input
/// shape. Transcribers refuse an active control instead of ignoring it. HF acts on them in four places:
/// - `GenerationConfig.get_generation_mode` leaves greedy search when `num_beams` is not 1. It also selects a decoding
///   method hosted on the Hub when `constraints`, `force_words_ids` or `dola_layers` is not null, or when
///   `penalty_alpha` is positive and `top_k`, 50 when unset, exceeds 1. `generate` runs those methods only with
///   `trust_remote_code` and raises otherwise.
/// - `GenerationMixin._get_logits_processor` (`generation/utils.py`) builds a score-changing processor for each other
///   logits control that is not neutral.
/// - `GenerationMixin._get_stopping_criteria` adds a wall-clock limit for `max_time` and a text match for
///   `stop_strings`.
/// - `token_healing: true` re-tokenizes the end of the prompt before decoding.
///
/// The check reads values, not spellings or prompts:
/// - `null` equals absence, because HF fills both from neutral defaults.
/// - Float controls compare by value, so a penalty or guidance scale of `1` equals `1.0`.
/// - Integer controls must be non-negative JSON integers and `token_healing` a JSON boolean. `1.0`, `-1` and
///   `token_healing: 0` are refused as malformed, although HF would treat them as neutral.
/// - A non-neutral value is refused even where it would be inert for a given prompt, stop set or `top_k`, such as a
///   forced BOS after a multi-token prefix, a minimum length without EOS, or a positive `penalty_alpha` beside a saved
///   `top_k` of at most 1.
/// - An empty list is judged by what its processor or stopping criterion would do. An empty `bad_words_ids` bans
///   nothing and an empty `stop_strings` stops nothing, so both are accepted, although HF raises on either. Any
///   forced-token value, including an empty list, forces a token or masks every score, and any `constraints`,
///   `force_words_ids` or `dola_layers` value, including an empty list, selects another decoding method, so these are
///   refused.
///
/// Keys whose effect depends on the family's HF generator are left to each transcriber's own reader, which states which
/// of them its generator acts on: `do_sample`, suppression lists, forced decoder IDs, stop and pad tokens, the
/// encoder-input penalties and Whisper's segment thresholds. `remove_invalid_values` changes only non-finite scores,
/// which both transcribers reject. `renormalize_logits` applies a monotone `log_softmax`, which can change the argmax
/// only through rounding ties.
#[derive(Deserialize)]
pub(crate) struct GreedyControls {
    num_beams: Option<u32>,
    repetition_penalty: Option<f64>,
    no_repeat_ngram_size: Option<u32>,
    min_length: Option<u32>,
    min_new_tokens: Option<u32>,
    bad_words_ids: Option<Box<[Box<[u32]>]>>,
    guidance_scale: Option<f64>,
    forced_bos_token_id: Option<IgnoredAny>,
    forced_eos_token_id: Option<IgnoredAny>,
    sequence_bias: Option<IgnoredAny>,
    exponential_decay_length_penalty: Option<IgnoredAny>,
    watermarking_config: Option<IgnoredAny>,
    constraints: Option<IgnoredAny>,
    force_words_ids: Option<IgnoredAny>,
    dola_layers: Option<IgnoredAny>,
    penalty_alpha: Option<f64>,
    max_time: Option<IgnoredAny>,
    /// HF accepts one string or a list of strings; only an empty list stops nothing.
    stop_strings: Option<serde_json::Value>,
    token_healing: Option<bool>,
}
impl GreedyControls {
    /// Refuses the first active control in a whole generation configuration.
    pub(crate) fn require(generation: &serde_json::Value, family: &str) -> Result<()> {
        // A derived struct would also read a JSON array positionally; HF reads only objects.
        ensure!(
            generation.is_object(),
            "{family} generation configuration must be an object"
        );
        let controls = Self::deserialize(generation).with_context(|| format!("reading {family} greedy controls"))?;
        for (field, neutral) in [
            ("num_beams", controls.num_beams.is_none_or(|beams| beams == 1)),
            (
                "repetition_penalty",
                controls.repetition_penalty.is_none_or(|penalty| penalty == 1.),
            ),
            (
                "no_repeat_ngram_size",
                controls.no_repeat_ngram_size.is_none_or(|size| size == 0),
            ),
            ("min_length", controls.min_length.is_none_or(|length| length == 0)),
            (
                "min_new_tokens",
                controls.min_new_tokens.is_none_or(|tokens| tokens == 0),
            ),
            (
                "bad_words_ids",
                controls.bad_words_ids.as_deref().is_none_or(<[_]>::is_empty),
            ),
            (
                "guidance_scale",
                controls.guidance_scale.is_none_or(|scale| scale == 1.),
            ),
            ("forced_bos_token_id", controls.forced_bos_token_id.is_none()),
            ("forced_eos_token_id", controls.forced_eos_token_id.is_none()),
            ("sequence_bias", controls.sequence_bias.is_none()),
            (
                "exponential_decay_length_penalty",
                controls.exponential_decay_length_penalty.is_none(),
            ),
            ("watermarking_config", controls.watermarking_config.is_none()),
            ("constraints", controls.constraints.is_none()),
            ("force_words_ids", controls.force_words_ids.is_none()),
            ("dola_layers", controls.dola_layers.is_none()),
            ("penalty_alpha", controls.penalty_alpha.is_none_or(|alpha| alpha <= 0.)),
            ("max_time", controls.max_time.is_none()),
            (
                "stop_strings",
                controls
                    .stop_strings
                    .as_ref()
                    .is_none_or(|strings| strings.as_array().is_some_and(Vec::is_empty)),
            ),
            ("token_healing", controls.token_healing != Some(true)),
        ] {
            ensure!(
                neutral,
                "unsupported {family} generation field {field}: only plain greedy decoding is implemented"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{
        Value,
        json,
    };

    #[test]
    fn greedy_controls_compare_values_not_spellings() -> Result<()> {
        for neutral in [
            json!({}),
            json!({"repetition_penalty":1,"num_beams":1,"no_repeat_ngram_size":0,"min_length":0,"min_new_tokens":0}),
            json!({"repetition_penalty":1.0,"num_beams":null,"forced_bos_token_id":null,"forced_eos_token_id":null,
                "bad_words_ids":[],"guidance_scale":1,"sequence_bias":null}),
            json!({"constraints":null,"force_words_ids":null,"dola_layers":null,"penalty_alpha":0,"max_time":null,
                "stop_strings":[],"token_healing":false}),
            json!({"penalty_alpha":-0.5,"stop_strings":null,"token_healing":null}),
            // Family keys are not read here.
            json!({"max_length":448,"alignment_heads":[[1,0]],"do_sample":true,"temperature":0.7,
                "encoder_repetition_penalty":1.3,"suppress_tokens":[1],"no_speech_threshold":0.6}),
        ] {
            GreedyControls::require(&neutral, "test").with_context(|| neutral.to_string())?;
        }
        for (field, value) in [
            ("num_beams", json!(5)),
            ("num_beams", json!(0)),
            ("repetition_penalty", json!(1.3)),
            ("no_repeat_ngram_size", json!(3)),
            ("min_length", json!(4)),
            ("min_new_tokens", json!(1)),
            ("forced_bos_token_id", json!(0)),
            ("forced_bos_token_id", json!([])),
            ("forced_eos_token_id", json!(2)),
            ("forced_eos_token_id", json!([])),
            ("bad_words_ids", json!([[3]])),
            ("guidance_scale", json!(1.5)),
            ("sequence_bias", json!([[[1], -1.0]])),
            ("exponential_decay_length_penalty", json!([5, 1.1])),
            ("watermarking_config", json!({})),
            ("constraints", json!([])),
            ("force_words_ids", json!([[5]])),
            ("force_words_ids", json!([])),
            ("dola_layers", json!("high")),
            ("dola_layers", json!([])),
            ("penalty_alpha", json!(0.6)),
            ("max_time", json!(30.0)),
            ("max_time", json!(0)),
            ("stop_strings", json!(["\n"])),
            ("stop_strings", json!("")),
            ("token_healing", json!(true)),
        ] {
            let mut active = json!({});
            active[field] = value;
            let error = GreedyControls::require(&active, "test")
                .err()
                .with_context(|| format!("accepted {active}"))?;
            assert!(format!("{error:#}").contains(field), "{active}: {error:#}");
        }
        // Stricter than Transformers on purpose: these spellings are refused as malformed.
        for malformed in [
            json!({"num_beams":1.0}),
            json!({"min_length":-1}),
            json!({"token_healing":0}),
        ] {
            assert!(GreedyControls::require(&malformed, "test").is_err(), "{malformed}");
        }
        // The last case has one element per field, which a derived struct would read positionally.
        for not_an_object in [Value::Null, json!([]), Value::Array(vec![Value::Null; 19])] {
            assert!(
                GreedyControls::require(&not_an_object, "test").is_err(),
                "{not_an_object}"
            );
        }
        Ok(())
    }

    #[test]
    fn eos_tokens_are_one_or_many_stop_sets() -> Result<()> {
        let eos = |value: Value| serde_json::from_value::<GenerationConfig>(value).map(|config| config.eos_token_id);
        assert_eq!(eos(json!({"eos_token_id":2}))?.context("one")?.ids(), [2]);
        let many = eos(json!({"eos_token_id":[2,1,2]}))?.context("many")?;
        assert!(many.same_set(&[1, 2]) && !many.same_set(&[1]) && !many.same_set(&[1, 2, 3]));
        assert!(eos(json!({"eos_token_id":null}))?.is_none() && eos(json!({}))?.is_none());
        assert!(eos(json!({"eos_token_id":[]}))?.context("empty")?.ids().is_empty());
        for malformed in [json!(-1), json!("1"), json!([1.5])] {
            assert!(eos(json!({"eos_token_id": malformed})).is_err());
        }
        Ok(())
    }
}
