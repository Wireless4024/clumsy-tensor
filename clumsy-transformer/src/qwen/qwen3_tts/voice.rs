//! Host-owned voice selection and the portable, model-bound speaker prompt.
use anyhow::ensure;
use clumsy_nn::Result;
use serde::{
    Deserialize,
    Serialize,
};

/// Immutable Hub revision, or the canonical local source and its opened file
/// generation. Local length/mtime checks detect replacements, not malicious edits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelIdentity {
    pub source: String,
    pub revision: String,
}
impl ModelIdentity {
    /// Saved voices bind to both the Base source and its resolved generation.
    pub fn check_base(&self, expected: &Self) -> Result<()> {
        ensure!(
            self == expected,
            "saved voice belongs to a different Base source or revision"
        );
        Ok(())
    }
}

/// The executed x-vector-only prompt. F32 storage preserves every native BF16
/// speaker value exactly and is narrowed to the talker's BF16 at conditioning.
/// No transcript or reference codec codes are required by this mode.
#[derive(Clone, Debug)]
pub struct PreparedSpeaker {
    model: ModelIdentity,
    values: Box<[f32]>,
}
impl PreparedSpeaker {
    pub const MAX_DIMENSION: usize = 8192;
    pub const MAX_FILE_BYTES: usize = 64 * 1024;

    pub fn new(model: ModelIdentity, values: Vec<f32>) -> Result<Self> {
        ensure!(
            !model.source.is_empty() && !model.revision.is_empty(),
            "speaker prompt needs a model identity"
        );
        ensure!(
            !values.is_empty() && values.len() <= Self::MAX_DIMENSION,
            "invalid speaker prompt width"
        );
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "speaker prompt contains nonfinite values"
        );
        Ok(Self {
            model,
            values: values.into_boxed_slice(),
        })
    }
    pub fn model(&self) -> &ModelIdentity {
        &self.model
    }
    pub fn values(&self) -> &[f32] {
        &self.values
    }
    pub fn validate_width(&self, width: usize) -> Result<()> {
        ensure!(
            self.values.len() == width,
            "speaker prompt width disagrees with Base model"
        );
        Ok(())
    }
    pub fn to_safetensors(&self) -> Result<Vec<u8>> {
        let bytes = self.values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![self.values.len()], &bytes)?;
        Ok(safetensors::serialize([("speaker_embedding", view)], None)?)
    }
    pub fn from_safetensors(bytes: &[u8], model: ModelIdentity, width: usize) -> Result<Self> {
        ensure!(bytes.len() <= Self::MAX_FILE_BYTES, "speaker prompt file exceeds limit");
        let archive = clumsy_nn::SourceArchive::from_bytes(bytes)?;
        ensure!(
            archive.tensors().len() == 1,
            "speaker prompt must contain exactly one tensor"
        );
        let tensor = archive.tensor("speaker_embedding")?;
        ensure!(
            tensor.dtype == safetensors::Dtype::F32 && tensor.shape.as_ref() == [width],
            "invalid speaker prompt dtype or shape"
        );
        let start = tensor.offset as usize;
        let values = bytes[start..start + tensor.length]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect();
        Self::new(model, values)
    }
}

/// Select the conditioning supported by the configured checkpoint family.
/// The synthesizer takes a description; the generator takes its wrapped token IDs.
#[derive(Clone, Copy, Debug)]
pub enum Voice<'a, Design = &'a str> {
    Preset(&'a str),
    Design(Design),
    Speaker(&'a PreparedSpeaker),
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn portable_prompt_is_bounded_and_model_bound() -> Result<()> {
        let identity = ModelIdentity {
            source: "Qwen/Base".into(),
            revision: "revision-a".into(),
        };
        let voice = PreparedSpeaker::new(identity.clone(), vec![0.5, -0.25])?;
        let bytes = voice.to_safetensors()?;
        let loaded = PreparedSpeaker::from_safetensors(&bytes, identity.clone(), 2)?;
        assert_eq!(loaded.values(), voice.values());
        loaded.model().check_base(&identity)?;
        let other = ModelIdentity {
            revision: "revision-b".into(),
            ..identity.clone()
        };
        assert!(loaded.model().check_base(&other).is_err());
        assert!(PreparedSpeaker::from_safetensors(&bytes, identity.clone(), 3).is_err());
        let header = br#"{"speaker_embedding":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"__metadata__":{},"__metadata__":{}}"#;
        let mut duplicate = (header.len() as u64).to_le_bytes().to_vec();
        duplicate.extend_from_slice(header);
        duplicate.extend_from_slice(&[0; 8]);
        assert!(PreparedSpeaker::from_safetensors(&duplicate, identity.clone(), 2).is_err());
        assert!(PreparedSpeaker::new(identity, vec![f32::NAN]).is_err());
        Ok(())
    }
}
