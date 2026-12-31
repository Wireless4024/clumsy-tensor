//! Startup-owned hardware facts and model-owner discovery metadata.
use super::*;
use clumsy_tensor::{
    DType,
    Device,
    DeviceInfo,
    DeviceListing,
    QuantizedFormat,
    QuantizedType,
};

pub(super) struct Snapshot {
    selectors: Box<[DeviceSelector]>,
    default_device: DeviceSelector,
    value: Value,
}

impl Snapshot {
    /// Driver discovery is synchronous and belongs before listener/model startup.
    /// It creates no execution contexts, streams, kernels or device reservations.
    pub(super) fn new() -> Self {
        Self::from_listing(Device::list())
    }

    fn from_listing(mut listing: DeviceListing) -> Self {
        listing.devices.sort_by_key(|device| match device.selector {
            DeviceSelector::Cuda(ordinal) => (0, ordinal),
            DeviceSelector::Hip(ordinal) => (1, ordinal),
            DeviceSelector::Cpu => (2, 0),
        });
        let default_device = listing
            .devices
            .first()
            .map_or(DeviceSelector::Cpu, |device| device.selector);
        let selectors = listing.devices.iter().map(|d| d.selector).collect();
        let devices: Vec<_> = listing.devices.into_iter().map(device_value).collect();
        let errors: Vec<_> = listing
            .unavailable
            .into_iter()
            .map(|(backend, message)| json!({"backend":backend,"message":message}))
            .collect();
        let families: Vec<_> =
            clumsy_transformer::catalog::families()
                .map(|family| {
                    let description = family.description;
                    let available = description.tasks.iter().any(|task| {
                        matches!(*task, "text" | "embedding")
                            || cfg!(feature = "image-io") && *task == "image"
                            || cfg!(feature = "audio-io") && matches!(*task, "speech" | "transcription")
                    });
                    let unavailable_reason = (!available).then(|| {
                        if description.tasks.contains(&"image") {
                            "Image execution requires the image-io server feature."
                        } else if description
                            .tasks
                            .iter()
                            .any(|task| matches!(*task, "speech" | "transcription"))
                        {
                            "Audio execution requires the audio-io server feature."
                        } else {
                            "This family is a component without a standalone server execution endpoint."
                        }
                    });
                    let capabilities = family.capabilities.map(|capabilities| json!({
                "training":capabilities.training, "generation":capabilities.generation,
                "resident_placement":capabilities.resident_placement,
                "packed_weights":capabilities.packed_weights, "streamed_weights":capabilities.streamed_weights,
                "pretrained":capabilities.pretrained, "adapters":capabilities.inference_adapters,
                "default_kv_format":capabilities.default_kv_format.to_string()
            }));
                    json!({"id":description.id,"label":description.label,"architectures":family.architectures,
                "model_type":family.model_type,"tasks":description.tasks,"roles":description.roles,
                "requirements":description.requirements,"examples":description.examples,
                "available":available,"unavailable_reason":unavailable_reason,"capabilities":capabilities})
                })
                .collect();
        Self {
            selectors,
            default_device,
            value: json!({"default_device":default_device.to_string(),"devices":devices,
                "device_errors":errors,"families":families,"quantization_formats":quantization_values()}),
        }
    }

    pub(super) fn selectors(&self) -> &[DeviceSelector] {
        &self.selectors
    }
    pub(super) fn default_device(&self) -> DeviceSelector {
        self.default_device
    }

    pub(super) fn response(&self) -> Response<ResponseBody> {
        json_response(StatusCode::OK, self.value.clone())
    }
}

fn quantization_values() -> Vec<Value> {
    QuantizedFormat::ALL
        .iter()
        .map(|descriptor| {
            let fixed = descriptor.fixed_format();
            let grid_policy = descriptor.grid_policy().map(|grid| format!("{grid:?}"));
            let id = grid_policy.as_ref().map_or_else(
                || descriptor.name.to_owned(),
                |grid| format!("{}:{grid}", descriptor.name),
            );
            let label = fixed.map_or_else(
                || format!("Block-scaled FP8 — {}", grid_policy.as_deref().unwrap_or_default()),
                |format| format!("{format:?}"),
            );
            // Catalog queries do not fabricate a matrix for an unbound grid.
            // A compiled BF16 decoder is not a shape, model or device promise.
            let decoder_available = QuantizedType::has_descriptor_decoder(descriptor, DType::BF16);
            #[cfg(feature = "ggml")]
            let gguf_type = fixed.and_then(clumsy_nn::GgufArchive::quantization_type);
            #[cfg(not(feature = "ggml"))]
            let gguf_type: Option<u32> = None;
            json!({
                "id":id,"name":descriptor.name,"label":label,"grid_policy":grid_policy,
                "block_values":descriptor.block_values,"block_bytes":descriptor.block_bytes,
                "header_bytes":descriptor.header_bytes,"codec_encode":descriptor.supports_encode(),
                "decoder_available":decoder_available,"gguf_type":gguf_type,
                "gguf_import":gguf_type.is_some() && decoder_available,
                "required_feature":descriptor.is_ggml().then_some("ggml")
            })
        })
        .collect()
}

fn device_value(device: DeviceInfo) -> Value {
    let backend = match device.selector {
        DeviceSelector::Cpu => "cpu",
        DeviceSelector::Cuda(_) => "cuda",
        DeviceSelector::Hip(_) => "hip",
    };
    let mut details = Vec::new();
    if let Some(bytes) = device.total_memory_bytes {
        details.push(format!("{:.1} GiB total memory", bytes as f64 / (1u64 << 30) as f64));
    }
    if let Some(target) = &device.target {
        details.push(target.clone());
    }
    if device.integrated {
        details.push("Integrated GPU".into());
    }
    if matches!(device.selector, DeviceSelector::Cpu) {
        details.push("CPU execution".into());
    }
    json!({"value":device.selector.to_string(),"label":format!("{} — {}",device.selector,device.name),
        "name":device.name,"backend":backend,"target":device.target,
        "total_memory_bytes":device.total_memory_bytes,"description":details.join(" · ")})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(selector: DeviceSelector, memory: Option<u64>) -> DeviceInfo {
        DeviceInfo {
            selector,
            name: selector.to_string(),
            target: None,
            integrated: false,
            total_memory_bytes: memory,
        }
    }

    #[test]
    fn default_uses_discovered_cuda_then_hip_then_cpu() {
        for (devices, expected) in [
            (
                vec![
                    device(DeviceSelector::Cpu, None),
                    device(DeviceSelector::Hip(0), Some(8 << 30)),
                    device(DeviceSelector::Cuda(1), Some(16 << 30)),
                    device(DeviceSelector::Cuda(0), Some(12 << 30)),
                ],
                DeviceSelector::Cuda(0),
            ),
            (
                vec![
                    device(DeviceSelector::Cpu, None),
                    device(DeviceSelector::Hip(0), Some(8 << 30)),
                ],
                DeviceSelector::Hip(0),
            ),
            (vec![device(DeviceSelector::Cpu, None)], DeviceSelector::Cpu),
        ] {
            let snapshot = Snapshot::from_listing(DeviceListing {
                devices,
                unavailable: vec![("test", "unavailable".into())],
            });
            assert_eq!(snapshot.default_device(), expected);
            assert_eq!(snapshot.value["devices"][0]["value"], expected.to_string());
            assert_eq!(snapshot.value["device_errors"][0]["message"], "unavailable");
            assert!(snapshot.value["devices"][0].get("free_memory_bytes").is_none());
        }
    }

    #[test]
    fn catalog_keeps_speech_roles_and_component_scope() {
        let snapshot = Snapshot::from_listing(DeviceListing {
            devices: vec![device(DeviceSelector::Cpu, None)],
            unavailable: vec![],
        });
        let families = snapshot.value["families"].as_array().unwrap();
        let speech = families.iter().find(|family| family["id"] == "qwen3-tts").unwrap();
        let design = speech["roles"]
            .as_array()
            .unwrap()
            .iter()
            .find(|role| role["id"] == "voice_design")
            .unwrap();
        assert_eq!(design["source_field"], "designer_source");
        assert_eq!(design["requires"], json!(["base"]));
        assert_eq!(speech["available"], cfg!(feature = "audio-io"));
        let component = families
            .iter()
            .find(|family| family["id"] == "qwen3-vl-conditioner")
            .unwrap();
        assert!(component["tasks"].as_array().unwrap().contains(&json!("component")));
        assert!(component["capabilities"].is_null());
    }

    #[test]
    fn quantization_catalog_preserves_codec_container_and_build_distinctions() {
        let snapshot = Snapshot::from_listing(DeviceListing {
            devices: vec![device(DeviceSelector::Cpu, None)],
            unavailable: vec![],
        });
        let formats = snapshot.value["quantization_formats"].as_array().unwrap();
        assert_eq!(formats.len(), QuantizedFormat::ALL.len());
        let ids: std::collections::BTreeSet<_> = formats.iter().map(|format| format["id"].as_str().unwrap()).collect();
        assert_eq!(ids.len(), formats.len());
        let q8 = formats
            .iter()
            .find(|format| format["name"] == QuantizedFormat::Q8_0.name())
            .unwrap();
        assert_eq!(q8["label"], "Q8_0");
        assert_eq!(q8["block_values"], 32);
        assert_eq!(q8["block_bytes"], 34);
        assert_eq!(q8["header_bytes"], 0);
        assert_eq!(q8["required_feature"], "ggml");
        assert_eq!(q8["codec_encode"], true);
        assert_eq!(
            q8["decoder_available"],
            QuantizedType::has_decoder(QuantizedFormat::Q8_0, DType::BF16)
        );
        assert_eq!(q8["gguf_import"], cfg!(feature = "ggml"));
        assert_eq!(
            q8["gguf_type"],
            if cfg!(feature = "ggml") { json!(8) } else { Value::Null }
        );
        let row32 = formats.iter().find(|format| format["grid_policy"] == "Row32").unwrap();
        assert_eq!(row32["codec_encode"], false);
        assert_eq!(row32["decoder_available"], true);
        assert_eq!(row32["gguf_import"], false);
        assert!(row32["gguf_type"].is_null());
        assert!(row32["required_feature"].is_null());
    }
}
