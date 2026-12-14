//! Base-to-CustomVoice packages pair talker LoRA factors with replacement codec embedding rows.
use super::generator::{
    Config,
    Dialect,
    ModelKind,
};
use crate::pretrained::read_bounded_json;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Result,
    SourceArchive,
    peft,
};
use serde::Deserialize;
use std::{
    collections::{
        BTreeMap,
        BTreeSet,
    },
    path::Path,
    rc::Rc,
};

pub(super) type PresetRows = Rc<BTreeMap<u32, Vec<f32>>>;
pub(super) struct PresetAdapter {
    pub factors: peft::AdapterFile,
    pub rows: PresetRows,
    pub host_bytes: u64,
    pub read_scratch: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    tts_model_type: ModelKind,
    #[serde(rename = "talker_config.spk_id")]
    speakers: BTreeMap<String, u32>,
    #[serde(rename = "talker_config.spk_is_dialect")]
    dialects: BTreeMap<String, Dialect>,
}

impl PresetAdapter {
    pub async fn open(dir: &Path, config: &mut Config, source: &SourceArchive<'_>) -> Result<Self> {
        ensure!(
            config.tts_model_type == ModelKind::Base,
            "preset adapter requires a Qwen3-TTS Base model"
        );
        let mut json = read_bounded_json(&dir.join(peft::CONFIG), 1024 * 1024)?;
        let fields = json.as_object_mut().context("expected PEFT config object")?;
        let target: Target = serde_json::from_value(
            fields
                .remove("_target_config")
                .context("missing preset adapter target config")?,
        )?;
        ensure!(
            target.tts_model_type == ModelKind::CustomVoice,
            "adapter must declare custom_voice presets"
        );
        // Publisher provenance, not PEFT options. Unknown behavioral extensions remain errors.
        for key in ["_recovered_by", "_recovered_note"] {
            fields.remove(key);
        }
        let factors = peft::AdapterFile::from_peft_config(&json, dir.join(peft::WEIGHTS)).await?;
        let mut host_bytes = 0u64;
        let mut read_scratch = 0;
        factors.validate_linear_shapes(|scope| {
            let (layer, projection) = scope
                .strip_prefix("talker.model.layers.")
                .and_then(|s| s.split_once('.'))
                .context("adapter must target talker layers only")?;
            ensure!(
                layer.parse::<usize>()? < config.talker_config.stack.backbone.num_hidden_layers
                    && matches!(
                        projection,
                        "self_attn.q_proj"
                            | "self_attn.k_proj"
                            | "self_attn.v_proj"
                            | "self_attn.o_proj"
                            | "mlp.up_proj"
                            | "mlp.gate_proj"
                            | "mlp.down_proj"
                    ),
                "unsupported talker adapter projection {scope}"
            );
            let weight = source.tensor(&format!("{scope}.weight"))?;
            let [output, input] = weight.shape[..] else {
                anyhow::bail!("expected a matrix for {scope}");
            };
            // AdapterFile widens one pair to F32 before snapshotting it into the host factor set.
            let bytes = input
                .checked_add(output)
                .and_then(|n| n.checked_mul(factors.rank()))
                .and_then(|n| n.checked_mul(4))
                .context("TTS adapter factor extent overflow")? as u64;
            host_bytes = host_bytes.checked_add(bytes).context("TTS adapter payload overflow")?;
            read_scratch = read_scratch.max(bytes);
            Ok((input, output))
        })?;
        config.tts_model_type = target.tts_model_type;
        config.talker_config.spk_id = target.speakers;
        config.talker_config.spk_is_dialect = target.dialects;
        config.check_prompt_controls()?;
        let c = &config.talker_config;
        let expected = c.spk_id.values().copied().collect::<BTreeSet<_>>();
        // Only the preset lookup may see these overrides; language/control/semantic lookups keep base rows.
        ensure!(
            expected.is_disjoint(
                &c.codec_language_id
                    .values()
                    .copied()
                    .chain([
                        c.codec_bos_id,
                        c.codec_eos_token_id,
                        c.codec_pad_id,
                        c.codec_think_id,
                        c.codec_nothink_id,
                        c.codec_think_bos_id,
                        c.codec_think_eos_id
                    ])
                    .collect()
            ),
            "preset row collides with codec metadata"
        );
        let mut extra = SourceArchive::open_files([dir.join("extra_tensors.safetensors")]).await?;
        const IDS: &str = "talker.model.codec_embedding.weight::rows";
        const VALUES: &str = "talker.model.codec_embedding.weight::values";
        let ids = extra.tensor(IDS)?;
        let values = extra.tensor(VALUES)?;
        let width = c.stack.backbone.hidden_size;
        ensure!(
            extra.tensors().len() == 2
                && ids.tensor_dtype()? == DType::I32
                && ids.shape == [expected.len()]
                && values.tensor_dtype()? == DType::F32
                && values.shape == [expected.len(), width],
            "invalid preset row tensors"
        );
        let ids = extra.load_tensor(IDS, &Device::Cpu).await?;
        let values = extra.load_tensor(VALUES, &Device::Cpu).await?;
        host_bytes = host_bytes
            .checked_add((values.numel() * 4) as u64)
            .context("TTS adapter row extent overflow")?;
        let mut rows = BTreeMap::new();
        for (&id, row) in ids
            .as_slice::<i32>()?
            .iter()
            .zip(values.as_slice::<f32>()?.chunks_exact(width))
        {
            let id = u32::try_from(id)?;
            ensure!(
                expected.contains(&id) && row.iter().all(|v| v.is_finite()) && rows.insert(id, row.to_vec()).is_none(),
                "unexpected, duplicate or nonfinite preset row {id}"
            );
        }
        Ok(Self {
            factors,
            rows: Rc::new(rows),
            host_bytes,
            read_scratch,
        })
    }
}
