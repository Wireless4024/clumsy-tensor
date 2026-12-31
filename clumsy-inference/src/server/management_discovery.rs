//! Startup discovery metadata and live samples tied to that same device listing.
use super::*;
use clumsy_tensor::{
    DType,
    Device,
    DeviceInfo,
    DeviceListing,
    QuantizedFormat,
    QuantizedType,
};
use std::sync::{
    Arc,
    Mutex,
};

pub(super) struct Snapshot {
    hardware: Arc<Hardware>,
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
        let devices: Vec<_> = listing.devices.iter().map(device_value).collect();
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
            hardware: Arc::new(Hardware {
                devices: listing.devices.into(),
                previous: Mutex::new(None),
            }),
            default_device,
            value: json!({"default_device":default_device.to_string(),"devices":devices,
                "device_errors":errors,"families":families,"quantization_formats":quantization_values()}),
        }
    }

    pub(super) fn selectors(&self) -> impl Iterator<Item = DeviceSelector> + '_ {
        self.hardware.devices.iter().map(|d| d.selector)
    }
    pub(super) async fn activity(&self) -> Result<Response<ResponseBody>, ApiError> {
        let hardware = self.hardware.clone();
        let devices = clumsy_runtime::run_blocking(move || hardware.sample())
            .await
            .map_err(|error| ApiError::internal(format!("sample hardware: {error}")))?;
        Ok(json_response(StatusCode::OK, json!({"devices":devices})))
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

fn device_value(device: &DeviceInfo) -> Value {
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

struct Hardware {
    devices: Box<[DeviceInfo]>,
    previous: Mutex<Option<CpuTicks>>,
}

impl Hardware {
    fn sample(&self) -> Value {
        self.devices.iter().map(|device| {
            let reading = if device.selector == DeviceSelector::Cpu {
                let busy = self.cpu_busy();
                let memory = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
                let (used, total) = ram(&memory);
                json!({"utilization_percent":busy,"used_bytes":used,"total_bytes":total})
            } else {
                let gpu = device.sensor.as_ref().map(|s| s.sample()).unwrap_or_default();
                json!({"utilization_percent":gpu.utilization_percent,"used_bytes":gpu.used_bytes,"total_bytes":gpu.total_bytes})
            };
            (device.selector.to_string(), reading)
        }).collect()
    }

    fn cpu_busy(&self) -> Option<f64> {
        // Serialize only the counter read and baseline update across clients.
        let mut previous = self.previous.lock().ok()?;
        let current = std::fs::read_to_string("/proc/stat")
            .ok()
            .and_then(|stat| CpuTicks::parse(&stat));
        let before = std::mem::replace(&mut *previous, current);
        current?.busy_since(before?)
    }
}

#[derive(Clone, Copy)]
struct CpuTicks([u64; 8]);
impl CpuTicks {
    fn parse(stat: &str) -> Option<Self> {
        let mut fields = stat.lines().next()?.split_ascii_whitespace();
        if fields.next()? != "cpu" {
            return None;
        }
        // Ignore guest and guest_nice: already included in user and nice.
        let mut ticks = [0; 8];
        for tick in &mut ticks {
            *tick = fields.next()?.parse().ok()?;
        }
        Some(Self(ticks))
    }
    fn busy_since(self, previous: Self) -> Option<f64> {
        let mut total = 0u64;
        let mut busy = 0u64;
        for (i, (new, old)) in self.0.into_iter().zip(previous.0).enumerate() {
            let delta = new.checked_sub(old)?;
            total = total.checked_add(delta)?;
            // Exclude idle and iowait from busy time.
            if !matches!(i, 3 | 4) {
                busy += delta;
            }
        }
        if total == 0 {
            return None;
        }
        Some(100.0 * busy as f64 / total as f64)
    }
}

fn ram(meminfo: &str) -> (Option<u64>, Option<u64>) {
    let read = |key: &str| {
        let mut fields = meminfo
            .lines()
            .find_map(|line| line.strip_prefix(key))?
            .split_ascii_whitespace();
        let kib = fields.next()?.parse::<u64>().ok()?;
        (fields.next()? == "kB").then_some(kib)?.checked_mul(1024)
    };
    let total = read("MemTotal:");
    let used = total.and_then(|bytes| bytes.checked_sub(read("MemAvailable:")?));
    (used, total)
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
            sensor: None,
        }
    }

    #[test]
    fn host_activity_needs_a_valid_interval_and_available_memory() {
        let baseline = CpuTicks::parse("cpu 10 1 2 30 5 0 0 1 2 1").unwrap();
        let next = CpuTicks::parse("cpu 11 1 3 35 6 0 0 1 3 1\ncpu0 5 0 0 0 0 0 0 0").unwrap();
        assert_eq!(next.busy_since(baseline), Some(25.0));
        assert_eq!(next.busy_since(next), None);
        assert_eq!(baseline.busy_since(next), None);
        assert!(CpuTicks::parse("cpu 1 2 3").is_none());
        assert_eq!(ram("MemTotal: 8 kB\nMemFree: 1 kB"), (None, Some(8192)));
        assert_eq!(ram("MemTotal: 8 kB\nMemAvailable: 5 kB"), (Some(3072), Some(8192)));
    }

    #[test]
    fn missing_gpu_sensor_preserves_device_without_making_up_activity() {
        let snapshot = Snapshot::from_listing(DeviceListing {
            devices: vec![device(DeviceSelector::Hip(2), Some(16 << 30))],
            unavailable: vec![],
        });
        assert_eq!(
            snapshot.hardware.sample(),
            json!({"hip(2)":{
                "utilization_percent":null,"used_bytes":null,"total_bytes":null
            }})
        );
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
