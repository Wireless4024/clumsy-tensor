//! Searchable descriptions beside the model owners and the Auto registry.
//!
//! Discovery does not resolve a checkpoint, acquire weights or admit execution.
//! Each model's configuration checks remain authoritative for a particular source.
use crate::ModelCapabilities;

/// One source role in a model's task-specific setup.
#[derive(Debug, serde::Serialize)]
pub struct Role {
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub source_field: &'static str,
    pub requires: &'static [&'static str],
    pub examples: &'static [&'static str],
}

/// Human-facing guidance owned by the implementation it describes.
#[derive(Debug)]
pub struct Description {
    pub id: &'static str,
    pub label: &'static str,
    pub tasks: &'static [&'static str],
    pub roles: &'static [Role],
    pub requirements: &'static [&'static str],
    pub examples: &'static [&'static str],
}

/// Model metadata without a loaded model or a claim about available hardware.
#[derive(Debug)]
pub struct Family {
    pub description: &'static Description,
    pub architectures: Box<[&'static str]>,
    /// HF model_type when the owner's source uses one; Diffusers components may not.
    pub model_type: Option<&'static str>,
    /// Auto loading capabilities. Task-specific owners do not use the Auto path.
    pub capabilities: Option<ModelCapabilities>,
}

pub(crate) struct TaskFamily {
    pub description: Description,
    pub architectures: &'static [&'static str],
    pub model_type: Option<&'static str>,
}

/// Enumerate Auto registrations and task-specific families from their owners.
pub fn families() -> impl Iterator<Item = Family> {
    let text = crate::model::registered_architectures().map(|registration| Family {
        description: &registration.discovery,
        architectures: std::iter::once(registration.name)
            .chain(registration.aliases.iter().copied())
            .collect(),
        model_type: Some(registration.model_type),
        capabilities: Some(registration.capabilities),
    });
    let tasks = [
        &crate::qwen::image2_1::DISCOVERY,
        &crate::qwen::qwen3_tts::DISCOVERY,
        &crate::qwen::qwen3_asr::DISCOVERY,
        &crate::whisper::DISCOVERY,
        &crate::qwen::qwen3_embedding::DISCOVERY,
        &crate::qwen::qwen3_vl::DISCOVERY,
    ]
    .into_iter()
    .map(|registration| Family {
        description: &registration.description,
        architectures: registration.architectures.into(),
        model_type: registration.model_type,
        capabilities: None,
    });
    text.chain(tasks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_keeps_auto_registration_identity_and_capabilities() {
        let families: Vec<_> = families().collect();
        for registration in crate::model::registered_architectures() {
            let family = families
                .iter()
                .find(|family| std::ptr::eq(family.description, &registration.discovery))
                .unwrap();
            assert_eq!(family.architectures.first(), Some(&registration.name));
            assert_eq!(&family.architectures[1..], registration.aliases);
            assert_eq!(family.model_type, Some(registration.model_type));
            assert_eq!(family.capabilities, Some(registration.capabilities));
        }
        let mut ids = std::collections::BTreeSet::new();
        for family in &families {
            assert!(ids.insert(family.description.id));
            assert!(!family.description.tasks.is_empty());
            let roles: std::collections::BTreeSet<_> = family.description.roles.iter().map(|role| role.id).collect();
            assert_eq!(roles.len(), family.description.roles.len());
            for role in family.description.roles {
                assert!(role.requires.iter().all(|required| roles.contains(required)));
            }
        }
    }
}
