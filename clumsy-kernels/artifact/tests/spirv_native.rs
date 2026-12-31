//! Hardware qualification of prebuilt, linked-LLVM shader artifacts.
//!
//! Build the `spirv-kernel-example` entries with their source-declared workgroups,
//! set CLUMSY_SPIRV_ARTIFACT_DIR to their output directory, then run this
//! ignored test target with the `spirv-tests` feature. No compiler runs here.
#![cfg(feature = "spirv-tests")]

use clumsy_compute::{
    element::packet::{
        Axes,
        Dividers,
    },
    ops::{
        Add,
        Sigmoid,
        SigmoidVariant,
        Silu,
        SiluVariant,
        Tanh,
        TanhVariant,
    },
    shader_arg::ShaderArg,
};
use clumsy_kernels_binary::BinaryArgs;
use clumsy_kernels_data::arguments::{
    CopyArgs,
    FillArgs,
};
use clumsy_kernels_unary::UnaryArgs;
use std::{
    borrow::Cow,
    path::PathBuf,
    sync::{
        Mutex,
        MutexGuard,
        OnceLock,
        mpsc,
    },
    time::Duration,
};
use wgpu::util::DeviceExt;

#[allow(dead_code)]
#[path = "../../../clumsy-compute/tests/common/narrow_reference.rs"]
mod narrow_reference;

#[path = "spirv_native/integration.rs"]
mod integration;
#[path = "spirv_native/math_policy.rs"]
mod math_policy;

// Qualify the real inline-stride kernel's singleton branch as well as its loops.
const LENGTHS: [u32; 5] = [0, 1, 17, 73, 257];
const GROUP_COUNTS: [u32; 2] = [1, 2];
const OUTPUT_GUARD: u32 = 0xa7c3_5e91;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

struct Shader {
    name: String,
    source: String,
    pipeline: wgpu::ComputePipeline,
    bindings: Vec<u32>,
    writable: Vec<u32>,
    workgroup_x: u32,
}

struct BoundBuffer {
    binding: u32,
    buffer: wgpu::Buffer,
    initial: Vec<u8>,
}

fn gpu() -> MutexGuard<'static, Gpu> {
    static GPU: OnceLock<Mutex<Gpu>> = OnceLock::new();
    GPU.get_or_init(|| {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(descriptor);
        let adapter = clumsy_runtime::block_on_bare(instance.enumerate_adapters(wgpu::Backends::VULKAN))
            .into_iter()
            .filter(|adapter| {
                matches!(
                    adapter.get_info().device_type,
                    wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
                )
            })
            .min_by_key(|adapter| match adapter.get_info().device_type {
                wgpu::DeviceType::DiscreteGpu => 0,
                _ => 1,
            })
            .expect("a Vulkan hardware adapter is required; software adapters are not a native qualification");
        eprintln!("SPIRV_NATIVE_ADAPTER {:?}", adapter.get_info());
        let (device, queue) = clumsy_runtime::block_on_bare(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::empty(),
            ..Default::default()
        }))
        .expect("request a Vulkan device without optional features");
        assert!(
            device.features().is_empty(),
            "qualification must use baseline device features"
        );
        Mutex::new(Gpu { device, queue })
    })
    .lock()
    .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The device features behind SPIR-V's `Float16` and `Int16` capabilities.
const HALF_FEATURES: wgpu::Features = wgpu::Features::SHADER_F16.union(wgpu::Features::SHADER_I16);

/// A device that takes SPIR-V as built, with its adapter's description: the
/// hardware Vulkan adapter `CLUMSY_SPIRV_ADAPTER` numbers or, unset, the one
/// [`gpu`] chooses. A module reaches the driver unchecked, and only a provider
/// asks a driver what it honors, so a test that runs a record with
/// requirements names what its adapter must have.
fn passthrough() -> (wgpu::AdapterInfo, Gpu) {
    passthrough_with_limits(wgpu::Limits::default())
}

fn passthrough_with_limits(required_limits: wgpu::Limits) -> (wgpu::AdapterInfo, Gpu) {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::VULKAN;
    let ordinal = std::env::var("CLUMSY_SPIRV_ADAPTER")
        .ok()
        .map(|text| text.parse::<usize>().expect("an adapter ordinal"));
    let mut adapters =
        clumsy_runtime::block_on_bare(wgpu::Instance::new(descriptor).enumerate_adapters(wgpu::Backends::VULKAN))
            .into_iter()
            .filter(|adapter| {
                matches!(
                    adapter.get_info().device_type,
                    wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
                )
            });
    let adapter = match ordinal {
        Some(ordinal) => adapters.nth(ordinal),
        // The first discrete adapter, as `gpu` chooses.
        None => adapters.min_by_key(|adapter| match adapter.get_info().device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            _ => 1,
        }),
    }
    .expect("a Vulkan hardware adapter, at CLUMSY_SPIRV_ADAPTER when it is set");
    let info = adapter.get_info();
    // Native records may retain half/double arithmetic, full-width integers and
    // subgroup operations. Request those only when the adapter supplies them;
    // callers separately qualify float controls and subgroup lane ordering.
    let (device, queue) = clumsy_runtime::block_on_bare(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits,
        required_features: wgpu::Features::PASSTHROUGH_SHADERS
            | (adapter.features()
                & (HALF_FEATURES
                    | wgpu::Features::SHADER_F64
                    | wgpu::Features::SHADER_INT64
                    | wgpu::Features::SUBGROUP)),
        ..Default::default()
    }))
    .expect("a device that takes SPIR-V as built");
    (info, Gpu { device, queue })
}

/// A file of a prebuilt example entry.
fn built(entry: &str, extension: &str) -> Vec<u8> {
    let directory = PathBuf::from(
        std::env::var_os("CLUMSY_SPIRV_ARTIFACT_DIR")
            .expect("set CLUMSY_SPIRV_ARTIFACT_DIR to the prebuilt example shader directory"),
    );
    let path = directory.join(format!("{entry}.{extension}"));
    std::fs::read(&path).unwrap_or_else(|error| panic!("read prebuilt shader file {}: {error}", path.display()))
}

/// A prebuilt entry's receipt.
fn receipt(entry: &str) -> serde_json::Value {
    serde_json::from_slice(&built(entry, "json"))
        .unwrap_or_else(|error| panic!("parse the receipt of {entry}: {error}"))
}

/// The SPIR-V capabilities and the execution modes each record of a receipt declares.
fn requirements(receipt: &serde_json::Value) -> Vec<[serde_json::Value; 2]> {
    receipt["records"]
        .as_array()
        .expect("a receipt lists its records")
        .iter()
        .map(|record| ["capabilities", "modes"].map(|kind| record["requirements"][kind].clone()))
        .collect()
}

impl Gpu {
    fn artifact(&self, entry: &str) -> Shader {
        let source = String::from_utf8(built(entry, "wgsl")).expect("a WGSL translation is text");
        self.shader(entry, source)
    }

    /// Record `index` of a prebuilt entry as a driver takes it, with the
    /// bindings and workgroup its receipt names.
    ///
    /// The module keeps the binding numbers it was built with, while WGPU
    /// numbers a layout's entries densely in Vulkan. So the layout names
    /// every binding up to the entry's last, read-only where the entry has
    /// none, and a dispatch binds a buffer to each to keep the two in step.
    ///
    /// # Safety
    /// The device's driver has everything the record's requirements declare.
    unsafe fn record(&self, entry: &str, index: usize) -> Shader {
        let receipt = receipt(entry);
        let storage = receipt["records"][index]["requirements"]["workgroup_bytes"]
            .as_u64()
            .expect("reflected workgroup storage");
        assert!(
            storage <= u64::from(self.device.limits().max_compute_workgroup_storage_size),
            "{entry} record {index} needs {storage} bytes of workgroup storage"
        );
        let workgroup_x = receipt["workgroup_size"][0].as_u64().expect("a workgroup size") as u32;
        let declared: Vec<(u32, bool)> = receipt["bindings"]
            .as_array()
            .expect("a receipt lists its bindings")
            .iter()
            .map(|binding| {
                (
                    binding["binding"].as_u64().expect("a binding number") as u32,
                    binding["access"] == "read_write",
                )
            })
            .collect();
        let last = declared
            .iter()
            .map(|&(binding, _)| binding)
            .max()
            .expect("an entry binds its storage");
        let writable: Vec<u32> = declared
            .iter()
            .filter(|&&(_, written)| written)
            .map(|&(binding, _)| binding)
            .collect();
        // The first record is `<entry>.spv` and each later one `<entry>.<index>.spv`.
        let file = if index == 0 {
            "spv".to_owned()
        } else {
            format!("{index}.spv")
        };
        let spirv: Vec<u32> = built(entry, &file)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        // SAFETY: the builder validated the module, and the caller answers
        // for what it asks of the driver.
        let module = unsafe {
            self.device
                .create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                    label: Some(entry),
                    entry_points: Cow::Borrowed(&[wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed("main"),
                        workgroup_size: (workgroup_x, 1, 1),
                    }]),
                    spirv: Some(Cow::Borrowed(&spirv)),
                    ..Default::default()
                })
        };
        let entries: Vec<_> = (0..=last)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: !writable.contains(&binding),
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let group = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(entry),
            entries: &entries,
        });
        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(entry),
            bind_group_layouts: &[Some(&group)],
            immediate_size: 0,
        });
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Shader {
            name: entry.to_owned(),
            source: String::new(),
            pipeline,
            bindings: (0..=last).collect(),
            writable,
            workgroup_x,
        }
    }

    fn shader(&self, name: &str, source: String) -> Shader {
        let parsed = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("parse {name}: {}", error.emit_to_string(&source)));
        let entry = parsed
            .entry_points
            .iter()
            .find(|entry| entry.name == "main" && entry.stage == naga::ShaderStage::Compute)
            .unwrap_or_else(|| panic!("{name} has no compute entry named main"));
        let [workgroup_x, y, z] = entry.workgroup_size;
        assert_eq!(
            [y, z],
            [1, 1],
            "{name}: the original kernel traversal is one-dimensional"
        );
        assert!(
            (2..=128).contains(&workgroup_x),
            "{name}: build with 2..=128 lanes (normally 64) so length 257 and two groups exercise repeated work"
        );
        let mut bindings = Vec::new();
        let mut writable = Vec::new();
        for (_, variable) in parsed.global_variables.iter() {
            let Some(binding) = &variable.binding else { continue };
            assert_eq!(binding.group, 0, "{name}: example resources belong to group zero");
            let naga::AddressSpace::Storage { access } = variable.space else {
                panic!("{name}: binding {} is not storage", binding.binding);
            };
            if access.contains(naga::StorageAccess::STORE) {
                writable.push(binding.binding);
            }
            bindings.push(binding.binding);
        }
        bindings.sort_unstable();
        // Readback follows binding numbers, not WGSL declaration order.
        writable.sort_unstable();
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(&source)),
        });
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Shader {
            name: name.to_owned(),
            source,
            pipeline,
            bindings,
            writable,
            workgroup_x,
        }
    }

    fn buffer(&self, binding: u32, initial: &[u8]) -> BoundBuffer {
        assert!(!initial.is_empty() && initial.len().is_multiple_of(4));
        BoundBuffer {
            binding,
            buffer: self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: initial,
                // Immutable bindings remain read-only in the shader-derived
                // layout; every input is also read back to check its contents.
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            }),
            initial: initial.to_vec(),
        }
    }

    /// A hand-written entry: output at binding 2, the U32 packet at binding 3.
    fn dispatch(
        &self,
        shader: &Shader,
        inputs: &[(u32, &[u8])],
        initial_output: &[u8],
        metadata: [u32; 5],
        groups: u32,
    ) -> Vec<u8> {
        let mut buffers = inputs
            .iter()
            .map(|&(binding, bytes)| self.buffer(binding, bytes))
            .collect::<Vec<_>>();
        buffers.push(self.buffer(2, initial_output));
        buffers.push(self.buffer(3, &words(&metadata)));
        self.submit(shader, buffers, 2, groups, &format!("packet={metadata:?}"))
    }

    /// A family entry: `buffers` take the packet's bindings in field order and
    /// its argument bytes the next one. `output` is the writable buffer's index.
    fn dispatch_packet<P: ShaderArg>(
        &self,
        shader: &Shader,
        packet: &P,
        buffers: &[&[u8]],
        output: usize,
        groups: u32,
    ) -> Vec<u8> {
        self.dispatch_packet_outputs(shader, packet, buffers, &[output as u32], groups)
            .pop()
            .expect("one output binding")
    }

    /// Several output bindings, in the same order as the reflected writable set.
    fn dispatch_packet_outputs<P: ShaderArg>(
        &self,
        shader: &Shader,
        packet: &P,
        buffers: &[&[u8]],
        outputs: &[u32],
        groups: u32,
    ) -> Vec<Vec<u8>> {
        assert_eq!(
            buffers.len(),
            P::BINDINGS as usize,
            "{}: one buffer per binding",
            shader.name
        );
        let mut metadata = vec![0; size_of::<P>().div_ceil(4) * 4];
        packet.encode(metadata.as_mut_slice(), 0);
        let mut bound = (0..)
            .zip(buffers)
            .map(|(binding, bytes)| self.buffer(binding, bytes))
            .collect::<Vec<_>>();
        bound.push(self.buffer(P::BINDINGS, &metadata));
        self.submit_outputs(shader, bound, outputs, groups, &format!("packet bytes={metadata:?}"))
    }

    /// Run with every reflected resource bound; `output` is the only writable
    /// one. Returns its contents and checks that the others did not change.
    fn submit(&self, shader: &Shader, buffers: Vec<BoundBuffer>, output: u32, groups: u32, packet: &str) -> Vec<u8> {
        self.submit_outputs(shader, buffers, &[output], groups, packet)
            .pop()
            .expect("one output binding")
    }

    /// Read all outputs and prove that every other binding stayed immutable.
    fn submit_outputs(
        &self,
        shader: &Shader,
        mut buffers: Vec<BoundBuffer>,
        outputs: &[u32],
        groups: u32,
        packet: &str,
    ) -> Vec<Vec<u8>> {
        buffers.sort_by_key(|buffer| buffer.binding);
        let bindings = buffers.iter().map(|buffer| buffer.binding).collect::<Vec<_>>();
        assert_eq!(
            bindings, shader.bindings,
            "{}: bind exactly the reflected resources",
            shader.name
        );
        assert_eq!(
            shader.writable, outputs,
            "{}: exactly the outputs are writable; inputs and metadata are read-only",
            shader.name
        );
        let entries = buffers
            .iter()
            .map(|buffer| wgpu::BindGroupEntry {
                binding: buffer.binding,
                resource: buffer.buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&shader.name),
            layout: &shader.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let total = buffers.iter().map(|buffer| buffer.initial.len()).sum::<usize>();
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("complete output and immutable source readback"),
            size: total as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&shader.name),
                timestamp_writes: None,
            });
            pass.set_pipeline(&shader.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        let mut offset = 0u64;
        for buffer in &buffers {
            let length = buffer.initial.len() as u64;
            encoder.copy_buffer_to_buffer(&buffer.buffer, 0, &readback, offset, length);
            offset += length;
        }
        self.queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        let (sender, receiver) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("complete native shader dispatch");
        receiver
            .recv_timeout(Duration::from_secs(30))
            .expect("readback completion callback")
            .expect("map native shader readback");
        let mut result = Vec::with_capacity(outputs.len());
        {
            let data = slice.get_mapped_range().expect("mapped readback bytes");
            let mut offset = 0;
            for buffer in &buffers {
                let next = offset + buffer.initial.len();
                let actual = &data[offset..next];
                if outputs.contains(&buffer.binding) {
                    result.push(actual.to_vec());
                } else {
                    assert_eq!(
                        actual,
                        buffer.initial.as_slice(),
                        "{} changed input/metadata binding {}: {packet}, groups={groups}",
                        shader.name,
                        buffer.binding
                    );
                }
                offset = next;
            }
        }
        readback.unmap();
        assert_eq!(result.len(), outputs.len(), "all output bindings were read back");
        result
    }
}

/// A packet's view `offset` bytes into its binding.
fn at<T>(offset: usize) -> *const T {
    std::ptr::without_provenance(offset)
}

fn at_mut<T>(offset: usize) -> *mut T {
    std::ptr::without_provenance_mut(offset)
}

/// A copy entry's dispatch. The family entries take `CopyArgs`, contiguous or
/// every `stride`-th element through inline axes; the hand-written ones take
/// the U32 packet.
fn copy_dispatch<T>(
    gpu: &Gpu,
    shader: &Shader,
    stride: usize,
    origins: [usize; 2],
    len: u32,
    input: &[u8],
    initial: &[u8],
    groups: u32,
) -> Vec<u8> {
    if shader.name.starts_with("clumsy_spirv_") {
        let packet = [len, origins[0] as u32, 0, origins[1] as u32, 0];
        return gpu.dispatch(shader, &[(0, input)], initial, packet, groups);
    }
    let copy = CopyArgs::<T>::new(at(origins[0]), at_mut(origins[1]), len as usize);
    if stride == 1 {
        gpu.dispatch_packet(shader, &copy, &[input, initial], 1, groups)
    } else {
        let strided = copy.with_inline(Axes::<2, 4>::inline(&[len], [&[stride as u32]], Dividers::None));
        gpu.dispatch_packet(shader, &strided, &[input, initial], 1, groups)
    }
}

/// A unary family entry from byte 4 of `input` into byte 12 of `initial`.
fn unary_dispatch<P: Copy>(
    gpu: &Gpu,
    shader: &Shader,
    parameter: P,
    len: u32,
    input: &[u8],
    initial: &[u8],
    groups: u32,
) -> Vec<u8>
where
    UnaryArgs<f32, P>: ShaderArg,
{
    let unary = UnaryArgs::<f32, P>::new(at(4), at_mut(12), len as usize, parameter);
    gpu.dispatch_packet(shader, &unary, &[input, initial], 1, groups)
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn f32_boundary_bits() -> Vec<u32> {
    let mut values = Vec::new();
    for high in 0..512u32 {
        values.extend([high << 23, high << 23 | 0x007f_ffff]);
        for position in 0..23 {
            let bit = 1u32 << position;
            for fraction in [
                bit,
                bit - 1,
                bit + 1,
                bit | bit >> 1,
                0x007f_ffff ^ bit,
                bit << 1 | bit >> 1,
            ] {
                values.push(high << 23 | (fraction & 0x007f_ffff));
            }
        }
    }
    values.extend((0..=u32::MAX).step_by(65_521));
    values
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn signed_i64_shifts_preserve_all_bits_in_each_retained_record() {
    let (info, gpu) = passthrough();
    let values: Vec<i64> = [0, 1, -1, i64::MIN, i64::MAX, 1 << 32, -(1 << 32), 0x1234_5678_9abc_def0]
        .into_iter()
        .flat_map(|value| [value; 64])
        .collect();
    let mut input = vec![0x5c; 8];
    input.extend(values.iter().flat_map(|value| value.to_le_bytes()));
    input.extend([0x5c; 8]);
    let initial = vec![0xa7; 16 + 8 * values.len() + 8];
    let mut expected = initial.clone();
    for (index, value) in values.iter().enumerate() {
        expected[16 + index * 8..24 + index * 8].copy_from_slice(&(value >> (index & 63)).to_le_bytes());
    }
    for shader in arithmetic_records(&gpu, &info, "clumsy_spirv_shift_right_i64") {
        let got = gpu.dispatch(
            &shader,
            &[(0, &input), (1, &[0; 4])],
            &initial,
            [values.len() as u32, 8, 0, 16, 0],
            3,
        );
        assert_eq!(got, expected, "{}", shader.name);
    }
}

/// Integer records can be native-only before every software operation exists.
/// The caller also prequalifies F32 signed-zero/NaN preservation for casts.
fn integer_records(gpu: &Gpu, entry: &str) -> Vec<Shader> {
    let records = requirements(&receipt(entry));
    assert!(!records.is_empty());
    records
        .iter()
        .enumerate()
        .map(|(index, [capabilities, modes])| {
            for capability in capabilities.as_array().unwrap() {
                match capability.as_u64().unwrap() {
                    11 => assert!(gpu.device.features().contains(wgpu::Features::SHADER_INT64)),
                    4466 => {}
                    other => panic!("{entry}: unqualified capability {other}"),
                }
            }
            for mode in modes.as_array().unwrap() {
                assert_eq!(*mode, serde_json::json!([4461, 32]), "{entry}");
            }
            eprintln!("SPIRV_RECORD {entry} record={index} capabilities={capabilities} modes={modes}");
            // SAFETY: all declared requirements were qualified above.
            unsafe { gpu.record(entry, index) }
        })
        .collect()
}

/// Conversion tests prequalify SZN32/SZN64/RTE64 on the selected adapter.
/// Integer bit rounding does not require RTE32 or F64 denormal preservation.
fn numeric_conversion_records(gpu: &Gpu, entry: &str) -> Vec<Shader> {
    let receipt = receipt(entry);
    let float64_only = receipt["qualification"]["native"] == "float64";
    let records = requirements(&receipt);
    assert!(!records.is_empty());
    if entry.contains("f32") {
        assert!(
            records
                .iter()
                .any(|[caps, _]| !caps.as_array().unwrap().contains(&serde_json::json!(11)))
        );
    }
    records
        .iter()
        .enumerate()
        .map(|(index, [capabilities, modes])| {
            for capability in capabilities.as_array().unwrap() {
                match capability.as_u64().unwrap() {
                    10 => assert!(gpu.device.features().contains(wgpu::Features::SHADER_F64)),
                    11 => {
                        assert!(!float64_only, "{entry}: software integers required");
                        assert!(gpu.device.features().contains(wgpu::Features::SHADER_INT64));
                    }
                    4466 | 4467 => {}
                    other => panic!("{entry}: unqualified conversion capability {other}"),
                }
            }
            for mode in modes.as_array().unwrap() {
                assert!(
                    [[4461, 32], [4461, 64], [4462, 64]]
                        .iter()
                        .any(|allowed| *mode == serde_json::json!(allowed)),
                    "{entry}: unqualified mode {mode}"
                );
            }
            eprintln!("SPIRV_RECORD {entry} record={index} capabilities={capabilities} modes={modes}");
            // SAFETY: the caller prequalifies float controls, all other declared
            // requirements are checked above, and every retained record executes.
            unsafe { gpu.record(entry, index) }
        })
        .collect()
}

macro_rules! check_numeric_conversion {
    ($gpu:expr, $from:ty, $to:ty, $values:expr) => {{
        use clumsy_kernels_data::cast::CastArgs;
        let entry = concat!("clumsy_cast_", stringify!($from), "_", stringify!($to));
        let values: &[$from] = &$values;
        let mut input = vec![0x5c; 8];
        input.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        input.extend([0x5c; 8]);
        let width = size_of::<$to>();
        let initial = vec![0xa7; 16 + values.len() * width + 8];
        let mut expected = initial.clone();
        for (index, &value) in values.iter().enumerate() {
            expected[16 + index * width..16 + (index + 1) * width].copy_from_slice(&(value as $to).to_le_bytes());
        }
        let packet = CastArgs::<$from, $to, _>::new(at(8), at_mut(16), values.len());
        for shader in numeric_conversion_records($gpu, entry) {
            let actual = $gpu.dispatch_packet(
                &shader,
                &packet,
                &[&input, &initial],
                1,
                (values.len() as u32).div_ceil(64),
            );
            assert_eq!(actual, expected, "{}", shader.name);
        }
    }};
}

fn numeric_conversion_integer_cases() -> Vec<u64> {
    let mut values = vec![
        0,
        1,
        u64::MAX,
        i64::MIN as u64,
        i64::MAX as u64,
        (1 << 63) + (1 << 39) + 1,
    ];
    for bit in 0..64 {
        let power = 1u64 << bit;
        values.extend([power - 1, power, power + 1]);
        for fraction in [23, 52] {
            if bit > fraction {
                let half = 1 << (bit - fraction - 1);
                for midpoint in [power + half, power + 3 * half] {
                    values.extend([midpoint - 1, midpoint, midpoint + 1]);
                }
            }
        }
    }
    values
}

fn numeric_conversion_float_cases(double: bool) -> Vec<u64> {
    let (fraction, bias, sign) = if double {
        (52, 1023, 1u64 << 63)
    } else {
        (23, 127, 1u64 << 31)
    };
    let infinity = (2 * bias + 1) << fraction;
    let mut values = vec![
        0,
        1,
        (1 << fraction) - 1,
        infinity,
        infinity + 1,
        infinity + (1 << (fraction - 1)),
    ];
    for exponent in [0, 24, 32, 53, 63, 64] {
        let power = (bias + exponent) << fraction;
        values.extend([power - 1, power, power + 1]);
    }
    values.push(if double {
        4294967297.75f64.to_bits()
    } else {
        1.75f32.to_bits() as u64
    });
    values.extend(values.clone().into_iter().map(|value| value | sign));
    values
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and ordinary wide/F32 cast artifacts"]
fn ordinary_wide_f32_conversions_match_direct_host_casts() {
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    let unsigned = numeric_conversion_integer_cases();
    let signed: Vec<_> = unsigned.iter().map(|&value| value as i64).collect();
    let floats: Vec<_> = numeric_conversion_float_cases(false)
        .into_iter()
        .map(|bits| f32::from_bits(bits as u32))
        .collect();
    assert_eq!(((1u64 << 63) + (1 << 39) + 1) as f32, f32::from_bits(0x5f00_0001));
    check_numeric_conversion!(&gpu, u64, f32, unsigned);
    check_numeric_conversion!(&gpu, i64, f32, signed);
    check_numeric_conversion!(&gpu, f32, u64, floats);
    check_numeric_conversion!(&gpu, f32, i64, floats);
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and ordinary wide/F64 cast artifacts"]
fn ordinary_wide_f64_conversions_match_direct_host_casts() {
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    let unsigned = numeric_conversion_integer_cases();
    let signed: Vec<_> = unsigned.iter().map(|&value| value as i64).collect();
    let floats: Vec<_> = numeric_conversion_float_cases(true)
        .into_iter()
        .map(f64::from_bits)
        .collect();
    check_numeric_conversion!(&gpu, u64, f64, unsigned);
    check_numeric_conversion!(&gpu, i64, f64, signed);
    check_numeric_conversion!(&gpu, f64, u64, floats);
    check_numeric_conversion!(&gpu, f64, i64, floats);
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and F64/narrow-integer cast artifacts"]
fn ordinary_double_narrow_integer_casts_preserve_direct_boundaries() {
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    let mut values: Vec<_> = numeric_conversion_float_cases(true)
        .into_iter()
        .map(f64::from_bits)
        .collect();
    values.extend([0.5, -0.5, 1.9, -1.9]);
    for bound in [-32768.0_f64, -128.0, 1.0, 127.0, 255.0, 32767.0, 65535.0] {
        values.extend([
            bound - 1.0,
            bound - 0.5,
            bound.next_down(),
            bound,
            bound.next_up(),
            bound + 0.5,
            bound + 1.0,
        ]);
    }
    values.resize(values.len().next_multiple_of(4), f64::NAN);
    for entry in [
        "clumsy_cast_f64_i8",
        "clumsy_cast_f64_u8",
        "clumsy_cast_f64_i16",
        "clumsy_cast_f64_u16",
    ] {
        let receipt = receipt(entry);
        assert_eq!(receipt["int64"], "software");
        assert!(
            requirements(&receipt)
                .iter()
                .all(|[caps, _]| { !caps.as_array().unwrap().contains(&serde_json::json!(11)) })
        );
    }
    check_numeric_conversion!(&gpu, f64, i8, values);
    check_numeric_conversion!(&gpu, f64, u8, values);
    check_numeric_conversion!(&gpu, f64, i16, values);
    check_numeric_conversion!(&gpu, f64, u16, values);
    eprintln!(
        "SPIRV_F64_NARROW inputs={} destinations=4 exact_with_guards",
        values.len()
    );
}

#[test]
#[ignore = "requires ordinary sign-extension cast artifacts and a Vulkan adapter"]
fn ordinary_sign_extensions_preserve_each_output_word() {
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    let values = [i32::MIN, i32::MIN + 1, -(1 << 24), -1, 0, 1, (1 << 24) + 1, i32::MAX];
    check_numeric_conversion!(&gpu, i32, i64, values);
    check_numeric_conversion!(&gpu, i32, u64, values);
}

#[test]
#[ignore = "requires a Vulkan adapter and ordinary software-I64 sign artifacts"]
fn ordinary_i64_sign_preserves_both_words_and_strided_inputs() {
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    let values = [
        i64::MIN,
        i64::MIN + 1,
        -1,
        0,
        1,
        i64::MAX,
        -(1 << 32),
        1 << 32,
        (1 << 32) - 1,
    ];
    for (entry, stride) in [("clumsy_sign_i64_contiguous", 1), ("clumsy_sign_i64_strided", 3)] {
        assert!(
            requirements(&receipt(entry))
                .iter()
                .all(|[caps, _]| caps.as_array().unwrap().is_empty())
        );
        for shader in integer_records(&gpu, entry) {
            for len in LENGTHS.map(|v| v as usize) {
                let mut input = vec![0x5c; 8 + len * stride * 8 + 8];
                let initial = vec![0xa7; 24 + len * 8 + 8];
                let mut expected = initial.clone();
                for i in 0..len {
                    let value = values[i % values.len()];
                    input[8 + i * stride * 8..16 + i * stride * 8].copy_from_slice(&value.to_le_bytes());
                    expected[24 + i * 8..32 + i * 8].copy_from_slice(&value.signum().to_le_bytes());
                }
                let mut packet = UnaryArgs::<i64>::new(at(8), at_mut(24), len, ());
                if stride != 1 {
                    packet = packet.with_inline(Axes::<4>::inline(&[len as u32], [&[stride as u32]], Dividers::None));
                }
                for groups in GROUP_COUNTS {
                    let actual = gpu.dispatch_packet(&shader, &packet, &[&input, &initial], 1, groups);
                    assert_eq!(actual, expected, "{entry} len={len} groups={groups}");
                }
            }
        }
    }
}

#[test]
#[ignore = "requires prequalified Vulkan F32 controls and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn ordinary_signed_i64_operations_use_native_opcode_semantics() {
    use clumsy_compute::ops::Minimum;
    use clumsy_kernels_data::cast::CastArgs;
    let (_, gpu) = passthrough();
    let values = [
        i64::MIN,
        i64::MIN + 1,
        i64::MAX,
        -1,
        0,
        1,
        -(1 << 40) - 3,
        (1 << 40) + 3,
        -(1 << 32),
        (1 << 32) + 1,
        -(1 << 24) - 3,
        -(1 << 24) - 1,
        (1 << 24) + 1,
        (1 << 24) + 3,
    ];
    let rhs: Vec<i64> = values.iter().rev().copied().collect();
    let mut input = vec![0x5c; 8];
    input.extend(values.iter().flat_map(|x| x.to_le_bytes()));
    input.extend([0x5c; 8]);
    let mut right = vec![0x36; 16];
    right.extend(rhs.iter().flat_map(|x| x.to_le_bytes()));
    right.extend([0x36; 8]);
    let initial = vec![0xa7; 24 + 8 * values.len() + 8];
    let mut absolute = initial.clone();
    let mut minimum = initial.clone();
    for (i, &x) in values.iter().enumerate() {
        absolute[24 + 8 * i..32 + 8 * i].copy_from_slice(&x.wrapping_abs().to_le_bytes());
        minimum[24 + 8 * i..32 + 8 * i].copy_from_slice(&x.min(rhs[i]).to_le_bytes());
    }
    for shader in integer_records(&gpu, "clumsy_abs_i64_contiguous") {
        let packet = UnaryArgs::<i64>::new(at(8), at_mut(24), values.len(), ());
        assert_eq!(
            gpu.dispatch_packet(&shader, &packet, &[&input, &initial], 1, 2),
            absolute,
            "{}",
            shader.name
        );
    }
    for shader in integer_records(&gpu, "clumsy_minimum_i64_contiguous") {
        let packet = BinaryArgs::<i64>::new(at(8), at(16), at_mut(24), values.len()).with_parameter(Minimum);
        assert_eq!(
            gpu.dispatch_packet(&shader, &packet, &[&input, &right, &initial], 2, 2),
            minimum,
            "{}",
            shader.name
        );
    }
    let initial = vec![0xa7; 12 + 4 * values.len() + 8];
    let mut expected = initial.clone();
    for (i, &x) in values.iter().enumerate() {
        expected[12 + 4 * i..16 + 4 * i].copy_from_slice(&(x as f32).to_le_bytes());
    }
    for shader in integer_records(&gpu, "clumsy_cast_i64_f32") {
        let packet = CastArgs::<i64, f32, _>::new(at(8), at_mut(12), values.len());
        assert_eq!(
            gpu.dispatch_packet(&shader, &packet, &[&input, &initial], 1, 2),
            expected,
            "{}",
            shader.name
        );
    }
}

#[test]
#[ignore = "requires Vulkan Int64 and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn ordinary_wide_integer_extrema_match_each_retained_record() {
    use clumsy_compute::ops::{
        Maximum,
        Minimum,
    };
    let (_, gpu) = passthrough();
    let values = [
        i64::MIN,
        i64::MIN + 1,
        i64::MAX,
        -1,
        0,
        1,
        -(1 << 32) - 1,
        -(1 << 32),
        -(1 << 32) + 1,
        (1 << 32) - 1,
        (1 << 32) + 1,
        0x1234_5678_0000_0001,
        0x1234_5678_ffff_ffff,
    ];
    let pairs: Box<[_]> = values
        .into_iter()
        .flat_map(|a| values.into_iter().map(move |b| (a, b)))
        .collect();
    let mut lhs = vec![0x5c; 8];
    let mut rhs = vec![0x36; 16];
    lhs.extend(pairs.iter().flat_map(|(a, _)| a.to_le_bytes()));
    rhs.extend(pairs.iter().flat_map(|(_, b)| b.to_le_bytes()));
    lhs.extend([0x5c; 8]);
    rhs.extend([0x36; 8]);
    let initial = vec![0xa7; 24 + 8 * pairs.len() + 8];
    let mut expected = initial.clone();
    for (index, &(a, _)) in pairs.iter().enumerate() {
        expected[24 + 8 * index..32 + 8 * index].copy_from_slice(&a.wrapping_abs().to_le_bytes());
    }
    let entries = [
        "clumsy_abs_i64_contiguous",
        "clumsy_minimum_i64_contiguous",
        "clumsy_maximum_i64_contiguous",
    ];
    for entry in entries {
        assert!(
            requirements(&receipt(entry))
                .iter()
                .any(|[caps, modes]| { *caps == serde_json::json!([]) && *modes == serde_json::json!([]) }),
            "missing software record for {entry}"
        );
    }
    for shader in integer_records(&gpu, entries[0]) {
        let packet = UnaryArgs::<i64>::new(at(8), at_mut(24), pairs.len(), ());
        assert_eq!(
            gpu.dispatch_packet(&shader, &packet, &[&lhs, &initial], 1, 3),
            expected,
            "{}",
            shader.name
        );
    }
    macro_rules! extrema {
        ($op:ident, $entry:literal, $method:ident) => {{
            for (index, &(a, b)) in pairs.iter().enumerate() {
                expected[24 + 8 * index..32 + 8 * index].copy_from_slice(&a.$method(b).to_le_bytes());
            }
            for shader in integer_records(&gpu, $entry) {
                let packet = BinaryArgs::<i64>::new(at(8), at(16), at_mut(24), pairs.len()).with_parameter($op);
                assert_eq!(
                    gpu.dispatch_packet(&shader, &packet, &[&lhs, &rhs, &initial], 2, 3),
                    expected,
                    "{}",
                    shader.name
                );
            }
        }};
    }
    extrema!(Minimum, "clumsy_minimum_i64_contiguous", min);
    extrema!(Maximum, "clumsy_maximum_i64_contiguous", max);
}

#[test]
#[ignore = "requires Vulkan Int64 and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn wide_integer_bf16_casts_keep_direct_rounding_at_midpoints() {
    use clumsy_compute::BF16;
    use clumsy_kernels_data::cast::CastArgs;
    let (_, gpu) = passthrough();
    let tie = (1u64 << 40) + (1 << 32);
    // Fixed IEEE BF16 encodings keep the oracle independent of the codec
    // compiled into the device; the +1 cases expose lost low integer bits.
    let unsigned: &[(u64, u16)] = &[
        (0, 0),
        (1, 0x3f80),
        (tie, 0x5380),
        (tie + 1, 0x5381),
        (tie + (1 << 33), 0x5382),
        ((1 << 62) + (1 << 54), 0x5e80),
        ((1 << 62) + (1 << 54) + 1, 0x5e81),
        (u64::MAX, 0x5f80),
    ];
    let signed: &[(i64, u16)] = &[
        (0, 0),
        (1, 0x3f80),
        (-1, 0xbf80),
        (tie as i64 + 1, 0x5381),
        (-(tie as i64), 0xd380),
        (-(tie as i64) - 1, 0xd381),
        ((1 << 62) + (1 << 54) + 1, 0x5e81),
        (-(1 << 62) - (1 << 54) - 1, 0xde81),
        (i64::MAX, 0x5f00),
        (i64::MIN, 0xdf00),
    ];
    macro_rules! check {
        ($ty:ty, $cases:expr, $entry:literal) => {{
            let cases = $cases;
            let mut input = vec![0x5c; 8];
            input.extend(cases.iter().flat_map(|(value, _)| value.to_le_bytes()));
            input.extend([0x5c; 8]);
            let initial = padded(vec![0xa7; 2 + 2 * cases.len() + 4], 0xa7);
            let mut expected = initial.clone();
            for (index, &(_, bits)) in cases.iter().enumerate() {
                expected[2 + 2 * index..4 + 2 * index].copy_from_slice(&bits.to_le_bytes());
            }
            assert!(
                requirements(&receipt($entry))
                    .iter()
                    .any(|[caps, modes]| { *caps == serde_json::json!([]) && *modes == serde_json::json!([]) })
            );
            for shader in integer_records(&gpu, $entry) {
                let packet = CastArgs::<$ty, BF16, _>::new(at(8), at_mut(2), cases.len());
                assert_eq!(
                    gpu.dispatch_packet(&shader, &packet, &[&input, &initial], 1, 3),
                    expected,
                    "{}",
                    shader.name
                );
            }
        }};
    }
    check!(u64, unsigned, "clumsy_cast_u64_bf16");
    check!(i64, signed, "clumsy_cast_i64_bf16");
}

#[test]
#[ignore = "requires Vulkan Int64 and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn native_remainder_and_signed_atomics_keep_negative_values() {
    let (_, gpu) = passthrough();
    let values = [i64::MIN, i64::MAX, -(1 << 40) - 3, -7, -1, 0, 1, 7, (1 << 40) + 3];
    let pairs: Vec<_> = values
        .into_iter()
        .flat_map(|x| values.into_iter().map(move |y| (x, y)))
        .collect();
    let mut lhs = vec![0x5c; 8];
    let mut rhs = vec![0x36; 16];
    let initial = vec![0xa7; 24 + pairs.len() * 8 + 8];
    let mut expected = initial.clone();
    for (index, (x, y)) in pairs.iter().enumerate() {
        lhs.extend(x.to_le_bytes());
        rhs.extend(y.to_le_bytes());
        expected[24 + index * 8..32 + index * 8].copy_from_slice(&x.checked_rem(*y).unwrap_or(0).to_le_bytes());
    }
    for shader in integer_records(&gpu, "clumsy_spirv_remainder_i64") {
        assert_eq!(
            gpu.dispatch(
                &shader,
                &[(0, &lhs), (1, &rhs)],
                &initial,
                [pairs.len() as u32, 8, 16, 24, 0],
                3
            ),
            expected,
            "{}",
            shader.name
        );
    }
    let signed = [i32::MIN, i32::MAX, -1, 0, 1, -100, 100];
    let input = words(
        &[0x5c5c5c5c]
            .into_iter()
            .chain(signed.map(|x| x as u32))
            .collect::<Vec<_>>(),
    );
    let initial = words(&[
        OUTPUT_GUARD,
        OUTPUT_GUARD,
        OUTPUT_GUARD,
        i32::MAX as u32,
        i32::MIN as u32,
        OUTPUT_GUARD,
    ]);
    let expected = words(&[
        OUTPUT_GUARD,
        OUTPUT_GUARD,
        OUTPUT_GUARD,
        i32::MIN as u32,
        i32::MAX as u32,
        OUTPUT_GUARD,
    ]);
    for shader in integer_records(&gpu, "clumsy_spirv_extrema_atomic_i32") {
        assert_eq!(
            gpu.dispatch(
                &shader,
                &[(0, &input), (1, &[0; 4])],
                &initial,
                [signed.len() as u32, 4, 0, 12, 0],
                3
            ),
            expected,
            "{}",
            shader.name
        );
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn full_width_division_matches_checked_integer_oracles_in_each_record() {
    let (_, gpu) = passthrough();
    let values = [
        0u64,
        1,
        2,
        3,
        31,
        32,
        (1 << 32) - 1,
        1 << 32,
        (1 << 32) + 1,
        (1 << 63) - 1,
        1 << 63,
        (1 << 63) + 1,
        u64::MAX,
    ];
    let mut pairs: Vec<_> = values
        .into_iter()
        .flat_map(|a| values.into_iter().map(move |b| (a, b)))
        .collect();
    let mut state = 0x1234_5678_9abc_def0u64;
    for _ in 0..64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let a = state;
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        pairs.push((a, state));
    }
    let mut lhs = vec![0x5c; 8];
    let mut rhs = vec![0x36; 16];
    let initial = vec![0xa7; 24 + pairs.len() * 32 + 16];
    let mut expected = initial.clone();
    for (index, &(a, b)) in pairs.iter().enumerate() {
        lhs.extend(a.to_le_bytes());
        rhs.extend(b.to_le_bytes());
        let results = [
            a.checked_div(b).unwrap_or(0),
            a.checked_rem(b).unwrap_or(0),
            (a as i64).checked_div(b as i64).unwrap_or(0) as u64,
            (a as i64).checked_rem(b as i64).unwrap_or(0) as u64,
        ];
        for (lane, result) in results.into_iter().enumerate() {
            let at = 24 + 32 * index + 8 * lane;
            expected[at..at + 8].copy_from_slice(&result.to_le_bytes());
        }
    }
    let records = integer_records(&gpu, "clumsy_spirv_divrem_i64_u64");
    assert!(
        requirements(&receipt("clumsy_spirv_divrem_i64_u64"))
            .iter()
            .any(|[caps, modes]| *caps == serde_json::json!([]) && *modes == serde_json::json!([]))
    );
    for shader in records {
        assert_eq!(
            gpu.dispatch(
                &shader,
                &[(0, &lhs), (1, &rhs)],
                &initial,
                [pairs.len() as u32, 8, 16, 24, 0],
                3
            ),
            expected,
            "{}",
            shader.name
        );
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn ordinary_half_casts_match_native_reference_in_both_records() {
    use clumsy_compute::{
        BF16,
        F16,
    };
    use clumsy_kernels_data::cast::CastArgs;
    let (info, gpu) = passthrough();
    let bits = f32_boundary_bits();
    macro_rules! check {
        ($ty:ty, $encode:literal, $decode:literal) => {{
            let mut input = words(&[OUTPUT_GUARD]);
            input.extend(words(&bits));
            input.extend(words(&[OUTPUT_GUARD]));
            // A half-word origin forces neighboring output invocations to
            // preserve each other's bytes. Both ends retain initialized guards.
            let initial = padded(vec![0xa7; 2 + 2 * bits.len() + 4], 0xa7);
            for shader in arithmetic_records(&gpu, &info, $encode) {
                let packet = CastArgs::<f32, $ty, _>::new(at(4), at_mut(2), bits.len());
                let got = gpu.dispatch_packet(&shader, &packet, &[&input, &initial], 1, 97);
                assert_eq!(&got[..2], &initial[..2]);
                assert_eq!(&got[2 + 2 * bits.len()..], &initial[2 + 2 * bits.len()..]);
                for (index, value) in bits.iter().copied().enumerate() {
                    let stored = u16::from_le_bytes(got[2 + index * 2..4 + index * 2].try_into().unwrap());
                    let expected = <$ty>::from_f32(f32::from_bits(value));
                    if expected.is_nan() {
                        assert!(<$ty>::from_bits(stored).is_nan(), "{}: {value:#010x}", shader.name);
                    } else {
                        assert_eq!(stored, expected.to_bits(), "{}: {value:#010x}", shader.name);
                    }
                }
            }
            let mut input = vec![0x5c; 2];
            for code in 0..=u16::MAX {
                input.extend(code.to_le_bytes());
            }
            input.extend([0x5c; 2]);
            let len = usize::from(u16::MAX) + 1;
            let initial = words(&vec![OUTPUT_GUARD; len + 2]);
            for shader in arithmetic_records(&gpu, &info, $decode) {
                let packet = CastArgs::<$ty, f32, _>::new(at(2), at_mut(4), len);
                let got = gpu.dispatch_packet(&shader, &packet, &[&input, &initial], 1, 97);
                assert_eq!(&got[..4], &initial[..4]);
                assert_eq!(&got[4 + 4 * len..], &initial[4 + 4 * len..]);
                for code in 0..=u16::MAX {
                    let offset = 4 + 4 * usize::from(code);
                    let value = f32::from_le_bytes(got[offset..offset + 4].try_into().unwrap());
                    let expected = <$ty>::from_bits(code).to_f32();
                    if expected.is_nan() {
                        assert!(value.is_nan(), "{}: {code:#06x}", shader.name);
                    } else {
                        assert_eq!(value.to_bits(), expected.to_bits(), "{}: {code:#06x}", shader.name);
                    }
                }
            }
        }};
    }
    check!(F16, "clumsy_cast_f32_f16", "clumsy_cast_f16_f32");
    check!(BF16, "clumsy_cast_f32_bf16", "clumsy_cast_bf16_f32");
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn ordinary_double_casts_work_without_int64() {
    use clumsy_compute::F16;
    use clumsy_kernels_data::cast::CastArgs;
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    assert!(gpu.device.features().contains(wgpu::Features::SHADER_F64));
    let shader = |entry: &str| {
        let receipt = receipt(entry);
        assert_eq!(receipt["qualification"]["native"], "float64");
        let requirements = requirements(&receipt);
        assert_eq!(requirements.len(), 1);
        let [capabilities, modes] = &requirements[0];
        for capability in capabilities.as_array().unwrap() {
            assert!(matches!(capability.as_u64().unwrap(), 10 | 4466 | 4467));
        }
        for mode in modes.as_array().unwrap() {
            assert!(
                [[4461, 32], [4461, 64], [4462, 64]]
                    .iter()
                    .any(|allowed| *mode == serde_json::json!(allowed))
            );
        }
        if entry != "clumsy_cast_f64_f16" {
            assert!(capabilities.as_array().unwrap().contains(&serde_json::json!(10)));
        }
        eprintln!("SPIRV_RECORD {entry} capabilities={capabilities} modes={modes}");
        // SAFETY: these separately qualified records require only Float64 and
        // the caller-qualified SZN/RTE controls. They do not require Int64.
        unsafe { gpu.record(entry, 0) }
    };
    // Native conversions follow device subnormal policy. These inputs make
    // the stored words and normal rounding boundaries observable without
    // imposing a new F64 subnormal arithmetic guarantee.
    let singles = [
        0u32,
        0x8000_0000,
        0x0080_0000,
        0x0080_0001,
        0x3f80_0001,
        0xbf7f_ffff,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc1_2345,
    ];
    let mut input = words(&[OUTPUT_GUARD]);
    input.extend(words(&singles));
    input.extend(words(&[OUTPUT_GUARD]));
    let initial = vec![0x71; 8 + singles.len() * 8 + 8];
    let packet = CastArgs::<f32, f64, _>::new(at(4), at_mut(8), singles.len());
    let got = gpu.dispatch_packet(&shader("clumsy_cast_f32_f64"), &packet, &[&input, &initial], 1, 2);
    assert_eq!(&got[..8], &initial[..8]);
    assert_eq!(&got[8 + singles.len() * 8..], &initial[8 + singles.len() * 8..]);
    for (index, bits) in singles.into_iter().enumerate() {
        let offset = 8 + index * 8;
        let stored = f64::from_le_bytes(got[offset..offset + 8].try_into().unwrap());
        let expected = f32::from_bits(bits) as f64;
        if expected.is_nan() {
            assert!(stored.is_nan());
        } else {
            assert_eq!(stored.to_bits(), expected.to_bits(), "F32 bits {bits:#x}");
        }
    }

    let mut doubles = vec![0.0, -0.0, 1.0, -1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    for bits in [0x0080_0001u32, 0x3f80_0000, 0x3f80_0001, 0x477f_e000, 0x7f7f_fffe] {
        let midpoint = (f32::from_bits(bits) as f64 + f32::from_bits(bits + 1) as f64) * 0.5;
        for delta in [-1i64, 0, 1] {
            let value = f64::from_bits(midpoint.to_bits().wrapping_add_signed(delta));
            doubles.extend([value, -value]);
        }
    }
    // An F16 midpoint differs in its low U32 by one on either side.
    for delta in [-1i64, 0, 1] {
        doubles.push(f64::from_bits(
            (1.0f64 + 2.0f64.powi(-11)).to_bits().wrapping_add_signed(delta),
        ));
    }
    let mut input = vec![0x63; 8];
    input.extend(doubles.iter().flat_map(|value| value.to_le_bytes()));
    input.extend([0x63; 8]);
    macro_rules! narrow {
        ($ty:ty, $entry:literal, $width:literal, $encode:expr, $decode:expr) => {{
            let initial = padded(vec![0xa7; $width + doubles.len() * $width + 8], 0xa7);
            let packet = CastArgs::<f64, $ty, _>::new(at(8), at_mut($width), doubles.len());
            let got = gpu.dispatch_packet(&shader($entry), &packet, &[&input, &initial], 1, 2);
            assert_eq!(&got[..$width], &initial[..$width]);
            assert_eq!(
                &got[$width + doubles.len() * $width..],
                &initial[$width + doubles.len() * $width..]
            );
            for (index, value) in doubles.iter().copied().enumerate() {
                let offset = $width + index * $width;
                let stored: $ty = ($decode)(&got[offset..offset + $width]);
                let expected: $ty = ($encode)(value);
                if expected.is_nan() {
                    assert!(stored.is_nan());
                } else {
                    assert_eq!(stored.to_bits(), expected.to_bits(), "{}: {value:?}", $entry);
                }
            }
        }};
    }
    narrow!(f32, "clumsy_cast_f64_f32", 4, |value| value as f32, |bytes: &[u8]| {
        f32::from_le_bytes(bytes.try_into().unwrap())
    });
    narrow!(F16, "clumsy_cast_f64_f16", 2, F16::from_f64, |bytes: &[u8]| {
        F16::from_bits(u16::from_le_bytes(bytes.try_into().unwrap()))
    });
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn rmsnorm_packets_preserve_independent_view_origins_and_row_tails() {
    use clumsy_compute::{
        BF16,
        memory::Global,
    };
    use clumsy_kernels_reduce::arguments::RmsNormArgs;
    let (info, gpu) = passthrough();
    macro_rules! check {
        ($ty:ty, $entry:literal, $encode:expr) => {
            for shader in arithmetic_records(&gpu, &info, $entry) {
                assert_eq!(shader.workgroup_x, 256);
                for cols in [128usize, 132, 131, 2051] {
                    let rows = 3usize;
                    let input: Vec<f32> = (0..rows * cols)
                        .map(|i| if i % 3 == 0 { -1. } else { 1. })
                        .collect();
                    let weights: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 7) as f32 * 0.25).collect();
                    let expected: Vec<f32> = input
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| v * weights[i % cols])
                        .collect();
                    for [source, weight, output] in [[0usize, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [3, 2, 1]] {
                        let origins = [source, weight, output].map(|phase| (4 + phase) * size_of::<$ty>());
                        let encode = |values: &[f32], front: usize| {
                            let mut bytes = vec![0x5a; front];
                            bytes.extend(values.iter().flat_map(|&value| ($encode)(value)));
                            bytes.extend([0x5a; 8]);
                            padded(bytes, 0x5a)
                        };
                        let expected = encode(&expected, origins[2]);
                        let initial = vec![0x5a; expected.len()];
                        let packet = RmsNormArgs::<$ty, f32> {
                            source: Global::new(at(origins[0])),
                            weight: Global::new(at(origins[1])),
                            output: Global::new_mut(at_mut(origins[2])),
                            rows: rows as u64,
                            cols: cols as u64,
                            eps: 0.,
                        };
                        let actual = gpu.dispatch_packet(
                            &shader,
                            &packet,
                            &[
                                &encode(&input, origins[0]),
                                &encode(&weights, origins[1]),
                                &initial,
                            ],
                            2,
                            1,
                        );
                        assert_eq!(
                            actual, expected,
                            "{} cols={cols} origins={origins:?}",
                            shader.name
                        );
                    }
                }
            }
        };
    }
    check!(f32, "clumsy_rmsnorm_f32_workgroup", |value: f32| value.to_le_bytes());
    check!(BF16, "clumsy_rmsnorm_bf16_workgroup", |value: f32| BF16::from_f32(
        value
    )
    .to_bits()
    .to_le_bytes());
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn full_sum_packets_match_cpu_partition_and_rounding_at_every_phase() {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_reduce::arguments::{
        FullSumArgs,
        InlineAxes,
        ReduceKernel,
    };
    #[repr(align(16))]
    struct Input([f32; 8200]);
    let mut input = Input([0.; 8200]);
    for (i, value) in input.0.iter_mut().enumerate() {
        *value = [1e20, 1., -1e20, 3., 0.125, -0.25, 8., -2.][i % 8];
    }
    let (info, gpu) = passthrough();
    for shader in arithmetic_records(&gpu, &info, "clumsy_sum_all_f32_inline") {
        // The entry declares 512 invocations; the packet selects the active prefix.
        assert_eq!(shader.workgroup_x, 512);
        for len in [128usize, 129, 131, 4097] {
            for phase in 0..4usize {
                for (parts, work_items) in [(1usize, 32u32), (3, 4), (3, 64), (1, 512)] {
                    let origin = 4 + phase;
                    let mut reference = vec![f32::from_bits(OUTPUT_GUARD); parts + 5];
                    let host = FullSumArgs {
                        source: Global::new(unsafe { input.0.as_ptr().add(origin) }),
                        output: Global::new_mut(unsafe { reference.as_mut_ptr().add(2) }),
                        axes: InlineAxes::flat(),
                        len: len as u64,
                        rank: 0,
                        parts: parts as u64,
                        work_items,
                        vectorize: 1,
                        final_pass: 0,
                        reserved: 0,
                    };
                    clumsy_kernels_reduce::full_sum::admit_inline(&host).unwrap();
                    unsafe { <f32 as ReduceKernel>::FULL_SUM_INLINE.dispatch(host) };
                    let packet = FullSumArgs {
                        source: Global::new(at(origin * 4)),
                        output: Global::new_mut(at_mut(8)),
                        ..host
                    };
                    let data = words(&input.0[..origin + len].iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                    let initial = words(&vec![OUTPUT_GUARD; parts + 5]);
                    let actual = gpu.dispatch_packet(&shader, &packet, &[&data, &initial], 1, 1);
                    let expected = words(&reference.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                    assert_eq!(
                        actual, expected,
                        "{} len={len} phase={phase} parts={parts} work_items={work_items}",
                        shader.name
                    );
                    // The unchanged scalar final pass folds the same partials.
                    let mut final_reference = [f32::from_bits(OUTPUT_GUARD); 5];
                    let final_host = FullSumArgs {
                        source: Global::new(unsafe { reference.as_ptr().add(2) }),
                        output: Global::new_mut(unsafe { final_reference.as_mut_ptr().add(2) }),
                        len: parts as u64,
                        parts: 1,
                        vectorize: 0,
                        final_pass: 1,
                        ..host
                    };
                    unsafe { <f32 as ReduceKernel>::FULL_SUM_INLINE.dispatch(final_host) };
                    let final_packet = FullSumArgs {
                        source: Global::new(at(8)),
                        output: Global::new_mut(at_mut(8)),
                        ..final_host
                    };
                    let final_actual =
                        gpu.dispatch_packet(&shader, &final_packet, &[&actual, &words(&[OUTPUT_GUARD; 5])], 1, 1);
                    assert_eq!(
                        final_actual,
                        words(&final_reference.map(f32::to_bits)),
                        "{} final pass",
                        shader.name
                    );
                }
            }
        }
    }
}

fn padded(mut bytes: Vec<u8>, padding: u8) -> Vec<u8> {
    bytes.resize(bytes.len().div_ceil(4) * 4, padding);
    bytes
}

/// Every retained arithmetic record, including a capability-free portable form.
/// The caller qualifies native float controls and subgroup ordering on the
/// selected adapter, just as the existing passthrough arithmetic/subgroup tests do.
fn arithmetic_records(gpu: &Gpu, info: &wgpu::AdapterInfo, entry: &str) -> Vec<Shader> {
    let requirements = requirements(&receipt(entry));
    assert!(
        requirements
            .iter()
            .any(|[capabilities, modes]| *capabilities == serde_json::json!([]) && *modes == serde_json::json!([])),
        "{entry}: missing a capability-free record"
    );
    requirements
        .iter()
        .enumerate()
        .filter_map(|(index, [capabilities, modes])| {
            let mut features = wgpu::Features::empty();
            for capability in capabilities.as_array().expect("capability list") {
                features |= match capability.as_u64().expect("capability number") {
                    9 => wgpu::Features::SHADER_F16,
                    11 => wgpu::Features::SHADER_INT64,
                    22 => wgpu::Features::SHADER_I16,
                    61 | 65 => wgpu::Features::SUBGROUP, // Basic subgroup operations and shuffle.
                    // DenormPreserve, SignedZeroInfNanPreserve and RoundingModeRTE.
                    4464 | 4466 | 4467 => wgpu::Features::empty(),
                    other => panic!("{entry}: unqualified arithmetic capability {other}"),
                };
            }
            for mode in modes.as_array().expect("execution-mode list") {
                assert!(
                    [[4459, 16], [4461, 16], [4461, 32], [4462, 16]]
                        .iter()
                        .any(|allowed| *mode == serde_json::json!(allowed)),
                    "{entry}: unqualified arithmetic mode {mode}"
                );
            }
            if !gpu.device.features().contains(features) {
                eprintln!("SPIRV_RECORD {entry} record={index} skipped: device lacks {features:?}");
                return None;
            }
            if features.contains(wgpu::Features::SUBGROUP)
                && !info.subgroup_min_size.is_multiple_of(LOGICAL_SUBGROUP_SIZE as u32)
            {
                eprintln!(
                    "SPIRV_RECORD {entry} record={index} skipped: hardware width {} cannot fit whole logical subgroups",
                    info.subgroup_min_size
                );
                return None;
            }
            eprintln!("SPIRV_RECORD {entry} record={index} capabilities={capabilities} modes={modes}");
            // SAFETY: requested widths/subgroups are enabled above, and the
            // hardware subgroups fit whole logical groups. The caller established the exact
            // native float controls and subgroup ordering.
            Some(unsafe { gpu.record(entry, index) })
        })
        .collect()
}

#[test]
#[ignore = "requires prequalified Vulkan float controls and prebuilt backward shaders"]
fn backward_flat_saved_values_and_gradient_rounding_match_cpu_in_each_record() {
    use clumsy_compute::{
        BF16,
        Cast,
        memory::Global,
        ops::{
            Clamp,
            Exp,
            Relu,
        },
    };
    use clumsy_kernels_unary::{
        UnaryKernel,
        backward::{
            BackwardArgs,
            BackwardKernel,
            WriteMode,
        },
    };

    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    macro_rules! check {
        ($input:ty, $gradient:ty, $operation:ty, $op:expr) => {{
            let kernel = <$operation as BackwardKernel<$input, $gradient>>::BACKWARD;
            let parameter = <$operation as UnaryKernel<$input>>::parameter(&$op);
            let bytes = |values: &[$gradient]| {
                padded(values.iter().flat_map(|value| value.to_bits().to_le_bytes()).collect(), 0x97)
            };
            for shader in arithmetic_records(&gpu, &info, kernel.name()) {
                for len in [0usize, 17, 257] {
                    let input: Vec<$input> = (0..5 + len + 7)
                        .map(|i| ((i % 17) as f32 * 0.25 - 2.0).conv())
                        .collect();
                    // These saved outputs deliberately differ from forward(input).
                    let output: Vec<$input> = (0..7 + len + 7)
                        .map(|i| (0.125 + (i % 9) as f32 * 0.0625).conv())
                        .collect();
                    let gradient: Vec<$gradient> = (0..9 + len + 7)
                        .map(|i| ((i % 13) as f32 * 0.375 - 2.0).conv())
                        .collect();
                    let input_bytes = padded(
                        input.iter().flat_map(|value| value.to_bits().to_le_bytes()).collect(),
                        0x59,
                    );
                    let output_bytes = padded(
                        output.iter().flat_map(|value| value.to_bits().to_le_bytes()).collect(),
                        0x83,
                    );
                    let gradient_bytes = bytes(&gradient);
                    for mode in [WriteMode::Overwrite, WriteMode::Add] {
                        let mut initial = vec![91.0f32.conv::<$gradient>(); 11 + len + 7];
                        for (i, value) in initial[11..11 + len].iter_mut().enumerate() {
                            *value = match mode {
                                WriteMode::Overwrite => f32::NAN.conv(),
                                WriteMode::Add => (0.3125 + (i % 7) as f32 * 0.0625).conv(),
                            };
                        }
                        let mut expected = initial.clone();
                        let cpu = BackwardArgs {
                            input: Global::new(input.as_ptr().wrapping_add(5)),
                            output: Global::new(output.as_ptr().wrapping_add(7)),
                            gradient: Global::new(gradient.as_ptr().wrapping_add(9)),
                            destination: Global::new_mut(expected.as_mut_ptr().wrapping_add(11)),
                            axes: Axes::flat(),
                            len: len as u64,
                            parameter,
                            mode,
                        };
                        // SAFETY: the flat views own len initialized values and a
                        // disjoint destination. One CPU caller owns the full share.
                        unsafe { kernel.dispatch(cpu) };
                        let packet = BackwardArgs {
                            input: Global::new(at::<$input>(5 * size_of::<$input>())),
                            output: Global::new(at::<$input>(7 * size_of::<$input>())),
                            gradient: Global::new(at::<$gradient>(9 * size_of::<$gradient>())),
                            destination: Global::new_mut(at_mut::<$gradient>(11 * size_of::<$gradient>())),
                            ..cpu
                        };
                        let initial_bytes = bytes(&initial);
                        for groups in GROUP_COUNTS {
                            let actual = gpu.dispatch_packet(
                                &shader,
                                &packet,
                                &[&input_bytes, &output_bytes, &gradient_bytes, &initial_bytes],
                                3,
                                groups,
                            );
                            assert_eq!(
                                actual,
                                bytes(&expected),
                                "{}: saved values, gradient storage and guards, len={len}, mode={mode:?}, groups={groups}",
                                shader.name,
                            );
                        }
                    }
                }
            }
        }};
    }
    check!(f32, f32, Relu, Relu);
    check!(f32, f32, Exp, Exp);
    check!(BF16, BF16, Relu, Relu);
    check!(BF16, f32, Relu, Relu);
    // The input sweep contains both inclusive endpoints and values outside.
    let clamp = Clamp::new(BF16::from_f32(-0.5), BF16::from_f32(0.75)).unwrap();
    check!(BF16, BF16, Clamp<BF16>, clamp);
    check!(BF16, f32, Clamp<BF16>, clamp);
    // Dyadic saved values keep F32 evaluation exact. BF16 stores still round
    // the derivative before Add, matching the existing unary VJP contract.
    check!(BF16, BF16, Sigmoid, Sigmoid::new(SigmoidVariant::Native));
    check!(BF16, f32, Sigmoid, Sigmoid::new(SigmoidVariant::Native));
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and prebuilt packet mapping shaders"]
fn grouped_identity_and_packet128_add_preserve_packet_schedule_and_guards() {
    use clumsy_compute::{
        Contiguous,
        DynLayout,
        RawTensor,
    };

    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    for entry in ["clumsy_identity_f32_grouped", "clumsy_add_f32_packet128"] {
        for shader in arithmetic_records(&gpu, &info, entry) {
            assert_eq!(
                shader.workgroup_x, 64,
                "{entry}: the packet fixture qualifies 64-worker groups"
            );
            // Four F32 values per packet, a scalar tail, and more total jobs
            // than either 64- or 128-worker grid. Inline rows stay packet aligned.
            for (len, inline) in [(0usize, false), (17, false), (257, false), (513, false), (36, true)] {
                let source_len = if inline { 48 } else { len };
                let lhs = (0..4 + source_len + 8)
                    .map(|i| (i as f32 * 0.5 - 64.0).to_bits())
                    .collect::<Vec<_>>();
                let rhs = (0..8 + source_len + 8)
                    .map(|i| (128.0 - i as f32 * 0.25).to_bits())
                    .collect::<Vec<_>>();
                let initial = vec![OUTPUT_GUARD; 12 + len + 9];
                let mut expected = initial.clone();
                let input_layout = if inline {
                    DynLayout::strided(&[3, 12], &[16, 1]).unwrap()
                } else {
                    DynLayout::contiguous(&[len]).unwrap()
                };
                let rhs_layout = if inline {
                    DynLayout::strided(&[3, 12], &[1, 0]).unwrap()
                } else {
                    DynLayout::contiguous(&[len]).unwrap()
                };
                let mut unary = UnaryArgs::<f32>::new(at(16), at_mut(48), len, ());
                let mut binary = BinaryArgs::<f32>::new(at(16), at(32), at_mut(48), len).with_parameter(Add);
                if inline {
                    unary = unary.with_inline(Axes::<4>::inline(&[3, 12], [&[16, 1]], Dividers::Count));
                    binary = binary.with_inline(Axes::<5>::inline(&[3, 12], [&[16, 1], &[1, 0]], Dividers::Count));
                }
                // Descriptor-only proofs use the exact effective shader byte
                // addresses; no host access through these handles occurs.
                let lhs_view = RawTensor::new(binary.lhs, &input_layout);
                let rhs_view = RawTensor::new(binary.rhs, &rhs_layout);
                let output_view = RawTensor::new(binary.output, Contiguous::new(len));
                let work = if entry == "clumsy_identity_f32_grouped" {
                    lhs_view
                        .map_work(&output_view)
                        .unwrap()
                        .for_memories::<f32, f32>(&[&unary.input], &unary.output)
                        .unwrap()
                } else {
                    lhs_view
                        .map2_work(&rhs_view, &output_view)
                        .unwrap()
                        .for_memories::<f32, f32>(&[&binary.lhs, &binary.rhs], &binary.output)
                        .unwrap()
                };
                assert_eq!(work.packet_jobs(), (len / 4) as u64, "{entry}: actual packet IO proof");
                assert_eq!(work.tail_jobs(), (len % 4) as u64, "{entry}: scalar packet tail");
                for i in 0..len {
                    let left = f32::from_bits(lhs[4 + if inline { i / 12 * 16 + i % 12 } else { i }]);
                    let right = f32::from_bits(rhs[8 + if inline { i / 12 } else { i }]);
                    expected[12 + i] = if entry == "clumsy_identity_f32_grouped" {
                        left
                    } else {
                        left + right
                    }
                    .to_bits();
                }
                let lhs = words(&lhs);
                let rhs = words(&rhs);
                let initial = words(&initial);
                for groups in GROUP_COUNTS {
                    let actual = if entry == "clumsy_identity_f32_grouped" {
                        gpu.dispatch_packet(&shader, &unary, &[&lhs, &initial], 1, groups)
                    } else {
                        gpu.dispatch_packet(&shader, &binary, &[&lhs, &rhs, &initial], 2, groups)
                    };
                    assert_eq!(
                        actual,
                        words(&expected),
                        "{}: packet outputs and guards, len={len}, inline={inline}, groups={groups}",
                        shader.name,
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and prebuilt grouped sigmoid shaders"]
fn grouped_sigmoid_preserves_rolled_packet_lanes_and_guards() {
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    for shader in arithmetic_records(&gpu, &info, "clumsy_sigmoid_f32_grouped") {
        assert_eq!(shader.workgroup_x, 64);
        for (len, inline) in [(0usize, false), (17, false), (513, false), (36, true)] {
            let span = if inline { 48 } else { len };
            let mut input = vec![0x7fcd_baad; 4 + span + 8];
            for i in 0..span {
                input[4 + i] = (((i * 29 % 129) as f32) * 0.125 - 8.0).to_bits();
            }
            let mut packet = UnaryArgs::<f32, _>::new(at(16), at_mut(48), len, Sigmoid::new(SigmoidVariant::Native));
            if inline {
                packet = packet.with_inline(Axes::<4>::inline(&[3, 12], [&[16, 1]], Dividers::Count));
            }
            let initial = words(&vec![OUTPUT_GUARD; 12 + len + 9]);
            let source = words(&input);
            for groups in GROUP_COUNTS {
                let actual = gpu.dispatch_packet(&shader, &packet, &[&source, &initial], 1, groups);
                let end = 48 + len * 4;
                assert_eq!(&actual[..48], &initial[..48], "{} prefix guard", shader.name);
                assert_eq!(&actual[end..], &initial[end..], "{} suffix guard", shader.name);
                for i in 0..len {
                    let offset = if inline { i / 12 * 16 + i % 12 } else { i };
                    let x = f32::from_bits(input[4 + offset]);
                    let expected = sigmoid_reference(x);
                    let got = f32::from_le_bytes(actual[48 + i * 4..52 + i * 4].try_into().unwrap());
                    // The established Native sigmoid contract uses an absolute
                    // 2^-10 budget; these finite inputs avoid its denormal limits.
                    assert!(
                        got.is_finite() && (got - expected).abs() <= 2f32.powi(-10),
                        "{}: lane={i}, len={len}, inline={inline}, groups={groups}, x={x}, got={got}, expected={expected}",
                        shader.name,
                    );
                }
            }
        }
    }
}

fn packet128<T, P>(
    entry: &str,
    op: P,
    guard: T,
    value: impl Fn(usize, bool) -> T,
    bytes: impl Fn(&[T]) -> Vec<u8>,
    records: fn(&Gpu, &wgpu::AdapterInfo, &str) -> Vec<Shader>,
) where
    T: clumsy_compute::PacketElement,
    P: clumsy_compute::ops::BinaryOp<T, Output = T> + Copy,
    BinaryArgs<T, T, P>: ShaderArg,
{
    use clumsy_compute::{
        Contiguous,
        DynLayout,
        RawTensor,
    };

    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    let width = 16 / size_of::<T>();
    let origins = [width, width * 2, width * 3];
    let encode = |values: &[T]| padded(bytes(values), 0x95);
    for shader in records(&gpu, &info, entry) {
        assert_eq!(shader.workgroup_x, 64, "{entry}: qualify 64-worker packet groups");
        for (len, inline) in [
            (0usize, false),
            (width + 1, false),
            (width * 129 + 1, false),
            (width * 6, true),
        ] {
            let columns = width * 2;
            let row_stride = width * 3;
            let source_len = if inline { 3 * row_stride } else { len };
            let mut lhs = vec![guard; origins[0] + source_len + 7];
            let mut rhs = vec![guard; origins[1] + source_len + 7];
            for i in 0..source_len {
                lhs[origins[0] + i] = value(i, false);
                rhs[origins[1] + i] = value(i, true);
            }
            let initial = vec![guard; origins[2] + len + 9];
            let mut expected = initial.clone();
            let lhs_layout = if inline {
                DynLayout::strided(&[3, columns], &[row_stride, 1]).unwrap()
            } else {
                DynLayout::contiguous(&[len]).unwrap()
            };
            let rhs_layout = if inline {
                DynLayout::strided(&[3, columns], &[1, 0]).unwrap()
            } else {
                DynLayout::contiguous(&[len]).unwrap()
            };
            let mut packet = BinaryArgs::<T>::new(at(16), at(32), at_mut(48), len).with_parameter(op);
            if inline {
                packet = packet.with_inline(Axes::<5>::inline(
                    &[3, columns as u32],
                    [&[row_stride as u32, 1], &[1, 0]],
                    Dividers::Count,
                ));
            }
            let left = RawTensor::new(packet.lhs, &lhs_layout);
            let right = RawTensor::new(packet.rhs, &rhs_layout);
            let output = RawTensor::new(packet.output, Contiguous::new(len));
            let work = left
                .map2_work(&right, &output)
                .unwrap()
                .for_memories::<T, T>(&[&packet.lhs, &packet.rhs], &packet.output)
                .unwrap();
            assert_eq!(work.packet_jobs(), (len / width) as u64, "{entry}: exact packet proof");
            assert_eq!(work.tail_jobs(), (len % width) as u64, "{entry}: exact tail proof");
            for i in 0..len {
                let a = lhs[origins[0]
                    + if inline {
                        i / columns * row_stride + i % columns
                    } else {
                        i
                    }];
                let b = rhs[origins[1] + if inline { i / columns } else { i }];
                // Reuse the operation's CPU scalar contract at its storage dtype.
                expected[origins[2] + i] = op.scalar(a, b);
            }
            let lhs = encode(&lhs);
            let rhs = encode(&rhs);
            let initial = encode(&initial);
            for groups in GROUP_COUNTS {
                let actual = gpu.dispatch_packet(&shader, &packet, &[&lhs, &rhs, &initial], 2, groups);
                assert_eq!(
                    actual,
                    encode(&expected),
                    "{entry}: packed payload/guards, len={len}, inline={inline}, groups={groups}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and prebuilt BF16 packet128 add shaders"]
fn packet128_bf16_add_preserves_narrow_io_and_tails() {
    use clumsy_compute::BF16;
    packet128(
        "clumsy_add_bf16_packet128",
        Add,
        BF16::from_bits(0x5a91),
        |i, rhs| {
            // Include ties at the BF16 rounding boundary and both signs.
            let bits = if rhs {
                [0x3b80, 0x3c00, 0xbb80, 0x3f80, 0xbf81, 0x0080]
            } else {
                [0x3f80, 0x3f81, 0xbf80, 0x3f00, 0xc140, 0x0080]
            };
            BF16::from_bits(bits[i % bits.len()])
        },
        |values| values.iter().flat_map(|value| value.to_bits().to_le_bytes()).collect(),
        arithmetic_records,
    );
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and prebuilt U8 packet128 bitand shaders"]
fn packet128_u8_bitand_preserves_narrow_io_and_tails() {
    packet128(
        "clumsy_bitand_u8_packet128",
        clumsy_compute::ops::BitAnd,
        0xa7u8,
        |i, rhs| {
            if rhs {
                (i as u8).rotate_left(3) ^ 0x5a
            } else {
                (i as u8).wrapping_mul(73).wrapping_add(0x81)
            }
        },
        <[u8]>::to_vec,
        arithmetic_records,
    );
}

#[test]
#[ignore = "requires Vulkan Float64 and prebuilt F64 packet128 extrema shaders"]
fn packet128_f64_extrema_preserve_scalar_tails() {
    use clumsy_compute::ops::{
        Maximum,
        Minimum,
    };
    let value = |i: usize, rhs: bool| {
        if rhs {
            -32.125 + i as f64 * 0.25
        } else {
            64.25 - i as f64 * 0.5
        }
    };
    let bytes = |values: &[f64]| values.iter().flat_map(|value| value.to_bits().to_le_bytes()).collect();
    let records = |gpu: &Gpu, _: &wgpu::AdapterInfo, entry: &str| numeric_conversion_records(gpu, entry);
    packet128("clumsy_minimum_f64_packet128", Minimum, 123.625, value, bytes, records);
    packet128("clumsy_maximum_f64_packet128", Maximum, 123.625, value, bytes, records);
}

#[test]
#[ignore = "requires a Vulkan adapter and prebuilt contiguous and inline-grid-stride ternary shaders"]
fn where_and_fma_preserve_flat_and_prepared_grid_stride_semantics() {
    check_where_and_fma(&[(false, "_contiguous"), (true, "_inline_grid_stride1")]);
}

#[test]
#[ignore = "requires a Vulkan adapter and prebuilt unsplit ternary shaders"]
fn ternary_tiles2_preserve_flat_and_prepared_semantics_on_capped_grids() {
    check_where_and_fma(&[(false, ""), (true, "")]);
}

fn check_where_and_fma(variants: &[(bool, &str)]) {
    use clumsy_compute::ops::{
        Fma,
        Policy,
    };
    use clumsy_kernels_ternary::{
        WhereArgs,
        fma::FmaArgs,
    };

    struct Case {
        len: usize,
        dims: Vec<u32>,
        strides: [Vec<u32>; 3],
    }
    let mut cases = [0, 1, 257, 4095, 4096, 4097]
        .map(|len| Case {
            len,
            dims: vec![],
            strides: std::array::from_fn(|_| vec![]),
        })
        .into_iter()
        .collect::<Vec<_>>();
    for len in [1, 127, 128, 129, 255, 256, 257, 511, 512, 513] {
        cases.push(Case {
            len,
            dims: vec![len as u32],
            strides: [vec![2], vec![3], vec![5]],
        });
    }
    // Independent sparse mask indexing, true values broadcast over the first
    // axis, and false values broadcast over the middle axis. Cross several groups.
    cases.push(Case {
        len: 3 * 5 * 37,
        dims: vec![3, 5, 37],
        strides: [vec![512, 80, 2], vec![0, 43, 1], vec![256, 0, 3]],
    });
    let origins = [4usize, 8, 12];
    let poison = 0x7fcd_baad;
    let payloads = [
        0u32,
        0x8000_0000,
        1,
        0x8000_0001,
        0x7fc1_2345,
        0x7f80_0000,
        0xff80_0000,
        0x3f80_0000,
        0xbf40_0000,
    ];
    let triples = [
        [f32::from_bits(0x3f80_0001), f32::from_bits(0x3f7f_fffe), -1.0],
        [1.5, 0.25, -0.5],
        [-3.0, 0.125, 2.0],
        [0.75, -2.0, 0.25],
    ];
    let [x, y, z] = triples[0];
    assert_ne!(
        x.mul_add(y, z).to_bits(),
        (x * y + z).to_bits(),
        "the fixture distinguishes fused rounding"
    );

    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    for entry in ["clumsy_where_u8_f32", "clumsy_where_u32_f32", "clumsy_fma_f32"] {
        let is_where = entry != "clumsy_fma_f32";
        for &(inline, suffix) in variants {
            for shader in arithmetic_records(&gpu, &info, &format!("{entry}{suffix}")) {
                for Case { len, dims, strides } in cases.iter().filter(|case| case.dims.is_empty() != inline) {
                    let mut coordinates = vec![0usize; dims.len()];
                    let mut offsets = Vec::with_capacity(*len);
                    for index in 0..*len {
                        // Forward odometer, independent of the shader's prepared
                        // quotient/remainder coordinate projection.
                        offsets.push(if dims.is_empty() {
                            [index; 3]
                        } else {
                            std::array::from_fn(|input| {
                                coordinates
                                    .iter()
                                    .zip(&strides[input])
                                    .map(|(&c, &s)| c * s as usize)
                                    .sum()
                            })
                        });
                        for axis in (0..dims.len()).rev() {
                            coordinates[axis] += 1;
                            if coordinates[axis] != dims[axis] as usize {
                                break;
                            }
                            coordinates[axis] = 0;
                        }
                    }
                    let spans: [usize; 3] = std::array::from_fn(|input| {
                        offsets
                            .iter()
                            .map(|offsets| offsets[input])
                            .max()
                            .map_or(0, |last| last + 1)
                    });
                    let mut mask = vec![0xa5u8; 5 + spans[0] + 7];
                    let mut values: [Vec<u32>; 3] =
                        std::array::from_fn(|input| vec![poison; origins[input] + spans[input] + 7]);
                    for offsets in &offsets {
                        let truth = [0u8, 1, 0x80, 0xff][(offsets[0] / 2) % 4];
                        mask[5 + offsets[0]] = truth;
                        if is_where {
                            // Leave unselected-only storage and all sparse holes
                            // poisoned. Selection copies even NaNs and signed zero
                            // without arithmetic blending of the two alternatives.
                            let input = if truth != 0 { 1 } else { 2 };
                            values[input][origins[input] + offsets[input]] =
                                payloads[(offsets[input] + input) % payloads.len()];
                        } else {
                            for input in 0..3 {
                                values[input][origins[input] + offsets[input]] =
                                    triples[offsets[input] % triples.len()][input].to_bits();
                            }
                        }
                    }
                    let initial = vec![OUTPUT_GUARD; 16 + len + 9];
                    let mut expected = initial.clone();
                    for (index, offsets) in offsets.iter().enumerate() {
                        expected[16 + index] = if is_where {
                            let input = if mask[5 + offsets[0]] != 0 { 1 } else { 2 };
                            values[input][origins[input] + offsets[input]]
                        } else {
                            let [x, y, z] = std::array::from_fn(|input| {
                                f32::from_bits(values[input][origins[input] + offsets[input]])
                            });
                            x.mul_add(y, z).to_bits()
                        };
                    }
                    let axes = if dims.is_empty() {
                        Axes::<6>::flat()
                    } else {
                        Axes::<6>::inline(dims, strides.each_ref().map(Vec::as_slice), Dividers::CountAndSpans)
                    };
                    assert!(
                        dims.is_empty() || axes.has_narrow_dividers(),
                        "fixture admits prepared inline geometry"
                    );
                    let mask = if entry == "clumsy_where_u32_f32" {
                        // Only high bytes are set: a U32 mask must not truncate to U8.
                        words(&mask.iter().map(|&value| u32::from(value) << 24).collect::<Vec<_>>())
                    } else {
                        padded(mask, 0x93)
                    };
                    let values = values.each_ref().map(|values| words(values));
                    let initial = words(&initial);
                    // A capped grid must cover every output, including tails.
                    // Empty flat dispatches still check the output guards.
                    for groups in [1, 3] {
                        let actual = if entry == "clumsy_where_u8_f32" {
                            let packet =
                                WhereArgs::<u8, f32>::new(at(5), at(32), at(48), at_mut(64), *len).with_inline(axes);
                            gpu.dispatch_packet(&shader, &packet, &[&mask, &values[1], &values[2], &initial], 3, groups)
                        } else if entry == "clumsy_where_u32_f32" {
                            let packet =
                                WhereArgs::<u32, f32>::new(at(20), at(32), at(48), at_mut(64), *len).with_inline(axes);
                            gpu.dispatch_packet(&shader, &packet, &[&mask, &values[1], &values[2], &initial], 3, groups)
                        } else {
                            let packet =
                                FmaArgs::<f32>::new(at(16), at(32), at(48), at_mut(64), *len, Fma(Policy::Full))
                                    .with_inline(axes);
                            gpu.dispatch_packet(
                                &shader,
                                &packet,
                                &[&values[0], &values[1], &values[2], &initial],
                                3,
                                groups,
                            )
                        };
                        assert_eq!(
                            actual,
                            words(&expected),
                            "{entry}{suffix}: payload/guards, len={len}, dims={dims:?}, groups={groups}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan adapter and prebuilt contiguous and inline-grid-stride FP8 FMA shaders"]
fn fp8_fma_policies_preserve_rounding_in_flat_and_prepared_grid_strides() {
    use clumsy_compute::{
        F8E4M3FN,
        F8E5M2,
        ops::{
            Fma,
            Policy,
        },
    };
    use clumsy_kernels_ternary::fma::FmaArgs;

    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    macro_rules! check {
        ($ty:ty, $entry:literal, $e4:literal, $discriminator:expr) => {{
            let discriminator: [u8; 3] = $discriminator;
            let [a, b, c] = discriminator;
            assert_ne!(
                narrow_reference::fp8_fma(a, b, c, $e4, false),
                narrow_reference::fp8_fma(a, b, c, $e4, true),
                "the fixture distinguishes F32 from intermediate half rounding",
            );
            for (prepared, suffix) in [(false, "contiguous"), (true, "inline_grid_stride1")] {
                for shader in arithmetic_records(&gpu, &info, &format!("{}_{suffix}", $entry)) {
                    for (len, inline) in [
                        (0usize, false), (1, false), (17, false), (257, false),
                        (1, true), (255, true), (256, true), (257, true), (513, true),
                    ] {
                        if inline != prepared {
                            continue;
                        }
                        let origins = [16, 32, 48];
                        let strides = if inline { [2, 3, 5] } else { [1; 3] };
                        let mut inputs: [Vec<u8>; 3] = std::array::from_fn(|input| {
                            vec![0x7f; origins[input] + len * strides[input] + 7]
                        });
                        for index in 0..len {
                            let codes = if index == 0 {
                                discriminator
                            } else {
                                [
                                    index as u8,
                                    (index as u8).wrapping_mul(73).wrapping_add(17),
                                    (index as u8).wrapping_mul(109).wrapping_add(29),
                                ]
                            };
                            for input in 0..3 {
                                inputs[input][origins[input] + index * strides[input]] = codes[input];
                            }
                        }
                        let initial = padded(vec![0xa7; 64 + len + 9], 0xa7);
                        let inputs = inputs.map(|bytes| padded(bytes, 0x91));
                        let axes = if inline {
                            Axes::<6>::inline(&[len as u32], [&[2], &[3], &[5]], Dividers::CountAndSpans)
                        } else {
                            Axes::flat()
                        };
                        for groups in [1, 3] {
                            for policy in [Policy::Full, Policy::Approx] {
                                let packet = FmaArgs::<$ty>::new(at(16), at(32), at(48), at_mut(64), len, Fma(policy))
                                    .with_inline(axes);
                                let actual = gpu.dispatch_packet(
                                    &shader, &packet, &[&inputs[0], &inputs[1], &inputs[2], &initial], 3, groups,
                                );
                                assert_eq!(actual.len(), initial.len());
                                assert_eq!(&actual[..64], &initial[..64], "{}: FP8 prefix guards", shader.name);
                                assert_eq!(
                                    &actual[64 + len..], &initial[64 + len..], "{}: FP8 suffix guards", shader.name,
                                );
                                for index in 0..len {
                                    let [a, b, c] = std::array::from_fn(|input| {
                                        inputs[input][origins[input] + index * strides[input]]
                                    });
                                    // The wasm32 shader donor has no clumsy_half_arithmetic
                                    // capability. Both explicit policies use the F32 leaf,
                                    // independently of later native Float16 legalization.
                                    let expected = narrow_reference::fp8_fma(a, b, c, $e4, false);
                                    let result = actual[64 + index];
                                    let nan = |code| narrow_reference::nan16(narrow_reference::fp8_half(code, $e4));
                                    assert!(
                                        result == expected || nan(result) && nan(expected),
                                        "{}: policy={policy:?}, len={len}, inline={inline}, index={index}, groups={groups}: {result:02x} != {expected:02x}",
                                        shader.name,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }};
    }
    // Same discriminators as clumsy-compute/tests/narrow_fma.rs: E4 yields
    // 52 versus 56 through half, and E5 yields 2.5 versus 2 through half.
    check!(F8E4M3FN, "clumsy_fma_f8e4m3fn", true, [0x49, 0x54, 0x81]);
    check!(F8E5M2, "clumsy_fma_f8e5m2", false, [0x3e, 0x3e, 0x01]);
}

#[test]
#[ignore = "requires prequalified Vulkan F64/float controls and prebuilt Full F16 affine shaders"]
fn affine_f16_full_rounding_matches_integer_oracle_in_native_records() {
    use clumsy_compute::{
        F16,
        ops::Affine,
    };

    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    // Include double-rounding, cancellation, subnormal and signed-zero cases
    // already qualified by clumsy-compute's independent integer oracle.
    let values = [
        0x3c01u16, 0xbc01, 0, 0x8000, 1, 0x8001, 0x03ff, 0x0400, 0x3bff, 0x3c00, 0x3e00, 0x7bff, 0xfbff, 0x7c00,
        0xfc00, 0x7e00, 0x7c01,
    ];
    let bytes = |values: &[u16]| padded(values.iter().flat_map(|value| value.to_le_bytes()).collect(), 0x65);
    assert_eq!(narrow_reference::exact_half(0x3c01, 0x3e00, 0x8001), 0x3e01);
    assert_eq!(narrow_reference::exact_half(0x3c01, 0x3bfe, 0xbc00), 0x8010);
    for (entry, stride) in [
        ("clumsy_affine_f16_contiguous", 1usize),
        ("clumsy_affine_f16_strided", 3),
    ] {
        let receipt = receipt(entry);
        let float64_only = receipt["qualification"]["native"] == "float64";
        let requirements = requirements(&receipt);
        assert!(
            !requirements.is_empty(),
            "{entry}: a native Full affine record is required"
        );
        for (record, [capabilities, modes]) in requirements.iter().enumerate() {
            let capabilities_list = capabilities.as_array().expect("capability list");
            let modes_list = modes.as_array().expect("execution-mode list");
            if float64_only {
                assert!(!capabilities_list.contains(&serde_json::json!(11)), "{entry}: no Int64");
            }
            assert!(
                capabilities_list.contains(&serde_json::json!(10)),
                "{entry}: Float64 is retained"
            );
            for required in [[4461, 64], [4462, 64]] {
                assert!(
                    modes_list.contains(&serde_json::json!(required)),
                    "{entry}: missing float mode {required:?}"
                );
            }
            let mut features = wgpu::Features::empty();
            for capability in capabilities_list {
                features |= match capability.as_u64().expect("capability number") {
                    9 => wgpu::Features::SHADER_F16,
                    10 => wgpu::Features::SHADER_F64,
                    11 => wgpu::Features::SHADER_INT64,
                    22 => wgpu::Features::SHADER_I16,
                    4464 | 4466 | 4467 => wgpu::Features::empty(),
                    other => panic!("{entry}: unqualified Full affine capability {other}"),
                };
            }
            for mode in modes_list {
                assert!(
                    [[4459, 16], [4461, 16], [4461, 32], [4462, 16], [4461, 64], [4462, 64]]
                        .iter()
                        .any(|allowed| *mode == serde_json::json!(allowed)),
                    "{entry}: unqualified Full affine mode {mode}",
                );
            }
            if !gpu.device.features().contains(features) {
                assert!(
                    !float64_only,
                    "{entry}: qualification must execute the Float64-only record"
                );
                eprintln!("SPIRV_RECORD {entry} record={record} skipped: device lacks {features:?}");
                continue;
            }
            eprintln!("SPIRV_RECORD {entry} record={record} capabilities={capabilities} modes={modes}");
            // SAFETY: widths are enabled above. The caller qualifies the listed
            // float controls, including SZN64 and RTE64; DenormPreserve64 is not required.
            let shader = unsafe { gpu.record(entry, record) };
            for (mul, add) in [(0x3e00, 0x8001), (0x3bfe, 0xbc00), (0x3e00, 0x0001), (0x3c00, 0x8000)] {
                for len in [0usize, 17, 257] {
                    let mut input = vec![0x3555u16; 8 + len * stride + 7];
                    for i in 0..len {
                        input[8 + i * stride] = values[i % values.len()];
                    }
                    let initial = vec![0x5a91u16; 9 + len + 7];
                    let mut expected = initial.clone();
                    for i in 0..len {
                        expected[9 + i] = narrow_reference::exact_half(input[8 + i * stride], mul, add);
                    }
                    let mut packet = UnaryArgs::<F16, _>::new(
                        at(16),
                        at_mut(18),
                        len,
                        Affine {
                            mul: F16::from_bits(mul),
                            add: F16::from_bits(add),
                        },
                    );
                    if stride != 1 {
                        packet =
                            packet.with_inline(Axes::<4>::inline(&[len as u32], [&[stride as u32]], Dividers::None));
                    }
                    let input = bytes(&input);
                    let initial = bytes(&initial);
                    for groups in GROUP_COUNTS {
                        let actual = gpu.dispatch_packet(&shader, &packet, &[&input, &initial], 1, groups);
                        assert_eq!(actual.len(), initial.len());
                        let end = 2 * (9 + len);
                        assert_eq!(&actual[..18], &initial[..18], "{entry}: prefix guards");
                        assert_eq!(&actual[end..], &initial[end..], "{entry}: suffix guards");
                        for i in 0..len {
                            let at = 2 * (9 + i);
                            let actual = u16::from_le_bytes(actual[at..at + 2].try_into().unwrap());
                            let expected = expected[9 + i];
                            assert!(
                                actual == expected
                                    || narrow_reference::nan16(actual) && narrow_reference::nan16(expected),
                                "{entry}: Full affine bits, index={i}, len={len}, mul={mul:04x}, add={add:04x}, groups={groups}: {actual:04x} != {expected:04x}",
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and prebuilt random/dropout shaders"]
fn random_and_dropout_preserve_full_width_state_in_each_shader_record() {
    use clumsy_compute::{
        BF16,
        Cast,
        F16,
        memory::Global,
        rng,
    };
    use clumsy_kernels_data::{
        arguments::{
            NormalArgs,
            UniformArgs,
        },
        dropout::DropoutArgs,
    };
    let (info, gpu) = passthrough();
    let seed = 0x1234_5678_9abc_def0;
    let stream = 0xfedc_ba98_7654_3210;
    // The fourth range carries into the high counter word; the last ends
    // exactly at u64::MAX. Length 257 repeats work in a single 64-lane group.
    let cases = [
        (0, 0usize),
        (0, 256),
        (3, 17),
        (4 * u32::MAX as u64 - 3, 257),
        (u64::MAX - 16, 17),
    ];
    macro_rules! random {
        ($ty:ty, $bits:ty, $suffix:literal, $tolerance:expr) => {{
            let width = size_of::<$ty>();
            for (normal, entry) in [
                (false, concat!("clumsy_uniform_", $suffix)),
                (true, concat!("clumsy_normal_", $suffix)),
            ] {
                for shader in arithmetic_records(&gpu, &info, entry) {
                    for (offset, len) in cases {
                        let origin = if offset == 0 { 16 } else { 16 + width };
                        let initial = padded(vec![0xa7; origin + len * width + 17], 0xa7);
                        let actual = if normal {
                            gpu.dispatch_packet(
                                &shader,
                                &NormalArgs::<$ty, f32> {
                                    output: Global::new_mut(at_mut(origin)),
                                    len: len as u64,
                                    seed,
                                    stream,
                                    offset,
                                    mean: 0.,
                                    std: 1.,
                                },
                                &[&initial],
                                0,
                                1,
                            )
                        } else {
                            gpu.dispatch_packet(
                                &shader,
                                &UniformArgs::<$ty, f32> {
                                    output: Global::new_mut(at_mut(origin)),
                                    len: len as u64,
                                    seed,
                                    stream,
                                    offset,
                                    min: 0.,
                                    max: 1.,
                                },
                                &[&initial],
                                0,
                                1,
                            )
                        };
                        assert_eq!(&actual[..origin], &initial[..origin], "{entry}: prefix");
                        assert_eq!(
                            &actual[origin + len * width..],
                            &initial[origin + len * width..],
                            "{entry}: suffix"
                        );
                        for i in 0..len {
                            let logical = offset + i as u64;
                            let words = rng::block(seed, stream, logical / 4);
                            let lane = (logical % 4) as usize;
                            let bytes = &actual[origin + i * width..][..width];
                            if normal {
                                // The existing native-family oracle and absolute
                                // budgets from tests/families/math.rs, unchanged.
                                let angle = (words[2 * (lane / 2)] as i32) as f32 * 2f32.powi(-31) + 2f32.powi(-32);
                                let radius = words[2 * (lane / 2) + 1] as f32 * 2f32.powi(-32) + 2f32.powi(-33);
                                let (sin, cos) = (std::f64::consts::PI * f64::from(angle)).sin_cos();
                                let expected =
                                    (-2. * f64::from(radius).ln()).sqrt() * if lane % 2 == 0 { sin } else { cos };
                                let got =
                                    <$ty>::from_bits(<$bits>::from_le_bytes(bytes.try_into().unwrap())).conv::<f32>();
                                assert!(
                                    (f64::from(got) - expected).abs() <= $tolerance,
                                    "{entry} offset={offset} i={i}: {got} vs {expected}"
                                );
                            } else {
                                let expected: $ty = rng::uniform_f32(words[lane]).conv();
                                assert_eq!(bytes, expected.to_bits().to_le_bytes(), "{entry} offset={offset} i={i}");
                            }
                        }
                    }
                }
            }
        }};
    }
    random!(f32, u32, "f32", 1e-5);
    random!(BF16, u16, "bf16", 0.03125);

    macro_rules! dropout {
        ($ty:ty, $entry:literal) => {{
            let width = size_of::<$ty>();
            for shader in arithmetic_records(&gpu, &info, $entry) {
                for (offset, len) in cases {
                    let origin = if offset == 0 { 16 } else { 16 + width };
                    let initial = padded(vec![0xa7; origin + len * width + 17], 0xa7);
                    let mut input = initial.clone();
                    for i in 0..len {
                        let value: $ty = ((i % 17) as f32 * 0.25 - 2.).conv();
                        input[origin + i * width..][..width].copy_from_slice(&value.to_bits().to_le_bytes());
                    }
                    for cutoff in [0, 1u64 << 31, 1u64 << 32] {
                        let mut expected = initial.clone();
                        for i in 0..len {
                            let logical = offset + i as u64;
                            let word = rng::block(seed, stream, logical / 4)[(logical % 4) as usize];
                            let value: $ty = if word as u64 >= cutoff {
                                (((i % 17) as f32 * 0.25 - 2.) * 1.75).conv()
                            } else {
                                0f32.conv()
                            };
                            expected[origin + i * width..][..width].copy_from_slice(&value.to_bits().to_le_bytes());
                        }
                        let actual = gpu.dispatch_packet(
                            &shader,
                            &DropoutArgs::<$ty, f32> {
                                source: Global::new(at(origin)),
                                output: Global::new_mut(at_mut(origin)),
                                len: len as u64,
                                seed,
                                stream,
                                offset,
                                cutoff,
                                scale: 1.75,
                            },
                            &[&input, &initial],
                            1,
                            1,
                        );
                        assert_eq!(actual, expected, "{} offset={offset} len={len} cutoff={cutoff}", $entry);
                    }
                }
            }
        }};
    }
    dropout!(f32, "clumsy_dropout_f32");
    dropout!(F16, "clumsy_dropout_f16");
    dropout!(BF16, "clumsy_dropout_bf16");
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and prebuilt FP8 codec shaders"]
fn fp8_grid_decoders_keep_physical_cells_and_empty_views() {
    use clumsy_compute::{
        BF16,
        Cast,
        F8E4M3FN,
        F16,
        element::packet::Dividers,
        encoding::{
            BlockScaledF8E4M3FN,
            Fp8BlockLayout,
            Fp8Grid,
            QuantizedFormat,
            codec::{
                DecodeArgs,
                DecodeAxes,
            },
        },
    };

    let (info, gpu) = passthrough();
    let grids = [
        (129, 133, Fp8Grid::Cell128),
        (3, 32, Fp8Grid::Row32),
        (2, 37, Fp8Grid::Row32),
        (2, 128, Fp8Grid::Row128),
        (2, 133, Fp8Grid::Row128),
        (2, 37, Fp8Grid::FullRow),
        (0, 37, Fp8Grid::Cell128),
        (2, 0, Fp8Grid::FullRow),
    ];
    macro_rules! decode_type {
        ($ty:ty, $entry:literal) => {{
            let width = size_of::<$ty>();
            for shader in arithmetic_records(&gpu, &info, $entry) {
                for (rows, columns, grid) in grids {
                    let layout = Fp8BlockLayout::new(rows, columns, grid).unwrap();
                    let count = layout.values().unwrap();
                    let codes = [0x00, 0x80, 0x38, 0xb8, 0x7e, 0xfe, 0x01, 0x81, 0x40, 0xc0];
                    let scales = (0..layout.scale_count().unwrap())
                        .map(|cell| 2f32.powi((cell % 5) as i32 - 2))
                        .collect::<Vec<_>>();
                    let mut encoded = vec![0; layout.byte_len().unwrap()];
                    encoded[..32].copy_from_slice(&layout.header().unwrap());
                    for index in 0..count {
                        encoded[32 + index] = codes[index % codes.len()];
                    }
                    for (cell, scale) in scales.iter().enumerate() {
                        encoded[layout.scale_offset().unwrap() + cell * 4..][..4].copy_from_slice(&scale.to_le_bytes());
                    }
                    assert_eq!(
                        QuantizedFormat::BlockScaledF8E4M3FN(layout).validate_bytes(&encoded),
                        Ok(count)
                    );
                    let mut input = vec![0xa7; 16];
                    input.extend(encoded);
                    input.extend([0xa7; 17]);
                    let input = padded(input, 0xa7);
                    let mut cases = vec![(0, count, 1)];
                    if count > 2 {
                        cases.extend([(1, count - 2, 1), (1, (count - 1).div_ceil(2), 2)]);
                    }
                    for (origin, len, stride) in cases {
                        let initial = padded(vec![0xa5; 16 + len * width + 17], 0xa5);
                        let mut expected = initial.clone();
                        for index in 0..len {
                            let physical = origin + index * stride;
                            let row = physical / columns;
                            let column = physical % columns;
                            let (row_group, column_group) = grid.groups();
                            let column_group = if column_group == 0 {
                                columns
                            } else {
                                column_group as usize
                            };
                            let cell =
                                row / row_group as usize * columns.div_ceil(column_group) + column / column_group;
                            let value: $ty = (F8E4M3FN::from_bits(codes[physical % codes.len()]).conv::<f32>()
                                * scales[cell])
                                .conv();
                            expected[16 + index * width..][..width].copy_from_slice(&value.to_bits().to_le_bytes());
                        }
                        // Empty packets deliberately have no readable header at
                        // their source origin. The decoder must never prepare a block.
                        let mut packet = DecodeArgs::<$ty, BlockScaledF8E4M3FN>::new(
                            at(if len == 0 { 0x3fff_ff00 } else { 16 }),
                            at_mut(16),
                            origin,
                            len,
                        );
                        if stride != 1 {
                            packet = packet.with_layout(DecodeAxes::inline(
                                &[len as u32],
                                [&[stride as u32]],
                                Dividers::None,
                            ));
                        }
                        let actual = gpu.dispatch_packet(&shader, &packet, &[&input, &initial], 1, 2);
                        assert_eq!(
                            actual, expected,
                            "{} {layout:?} origin={origin} len={len} stride={stride}",
                            $entry
                        );
                    }
                }
            }
        }};
    }
    decode_type!(f32, "clumsy_dequantize_block_scaled_f8e4m3fn_f32");
    decode_type!(BF16, "clumsy_dequantize_block_scaled_f8e4m3fn_bf16");
    decode_type!(F16, "clumsy_dequantize_block_scaled_f8e4m3fn_f16");
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and prebuilt FP8 codec shaders"]
fn fp8_codecs_preserve_payload_scales_status_and_strided_sources() {
    use clumsy_compute::{
        BF16,
        Cast,
        F8E4M3FN,
        F8E5M2,
        F16,
        encoding::{
            BlockScaledF8E4M3FN,
            E5M2Source,
            FP8_TRANSCODE_CHUNK,
            Fp8BlockHeader,
            Fp8BlockLayout,
            Fp8Grid,
            Fp8Header,
            ScaledF8E4M3FN,
            e5m2_absmax,
            e5m2_to_e4,
            encode_grid,
        },
        memory::Global,
    };
    use clumsy_kernels_data::block_codec::{
        E5M2PeakArgs,
        E5M2TranscodeArgs,
        Fp8BlockEncodeArgs,
        Fp8HeaderArgs,
    };
    let (info, gpu) = passthrough();

    fn grid<X: clumsy_compute::memory::MemoryValue + clumsy_compute::CastImpl<f32>>(
        gpu: &Gpu,
        shader: &Shader,
        layout: Fp8BlockLayout,
        source: &[X],
        source_bytes: &[u8],
    ) {
        let count = layout.values().unwrap();
        let groups = layout.scale_count().unwrap();
        assert_eq!(source.len(), count);
        assert_eq!(source_bytes.len(), count * size_of::<X>());
        assert_eq!(shader.workgroup_x, 32);
        let header = Fp8BlockHeader {
            rows: layout.rows,
            columns: layout.columns,
            row_group: layout.grid.groups().0,
            column_group: layout.grid.groups().1,
            scale_offset: layout.scale_offset().unwrap() as u64,
            reserved: [0; 2],
        };
        let mut input = vec![0xa7; 16];
        input.extend_from_slice(source_bytes);
        input.extend([0xa7; 17]);
        let input = padded(input, 0xa7);
        let mut parameters = vec![0xa7; 16];
        parameters.extend(layout.header().unwrap());
        parameters.extend([0xa7; 16]);
        let initial_codes = padded(vec![0xa5; 17 + count + 17], 0xa5);
        let mut codes = vec![BlockScaledF8E4M3FN(F8E4M3FN::from_bits(0xa5)); initial_codes.len()];
        let mut scales = vec![-123.5f32; groups + 2];
        let initial_scales = words(&scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        let mut status = [OUTPUT_GUARD, 8, OUTPUT_GUARD];
        let initial_status = words(&status);
        // Same CPU encoder and exact fixtures as block_traversal.rs; only the
        // guarded interiors may change, including on rejection/status errors.
        unsafe {
            encode_grid(
                &Global::from(source),
                &Global::new(&header),
                &Global::new_mut(codes.as_mut_ptr().add(17)),
                &Global::new_mut(scales.as_mut_ptr().add(1)),
                &Global::new_mut(status.as_mut_ptr().add(1)),
                groups,
            );
        }
        let expected = vec![
            codes.iter().map(|v| v.0.to_bits()).collect::<Vec<_>>(),
            words(&scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
            words(&status),
        ];
        let packet = Fp8BlockEncodeArgs::<X> {
            source: Global::new(at(16)),
            parameters: Global::new(at(16)),
            output: Global::new_mut(at_mut(17)),
            scales: Global::new_mut(at_mut(4)),
            status: Global::new_mut(at_mut(4)),
            groups: groups as u64,
        };
        let actual = gpu.dispatch_packet_outputs(
            shader,
            &packet,
            &[&input, &parameters, &initial_codes, &initial_scales, &initial_status],
            &[2, 3, 4],
            1,
        );
        assert_eq!(actual, expected, "{} {layout:?}", shader.name);
    }

    // Existing exact grid fixture: neighboring cells have distinct power-of-two
    // scales; both bottom/right edges and row tails retain signed zero codes.
    let mut grids = Vec::new();
    for (rows, columns, kind) in [
        (129usize, 133usize, Fp8Grid::Cell128),
        (2, 133, Fp8Grid::Row128),
        (2, 37, Fp8Grid::FullRow),
    ] {
        let layout = Fp8BlockLayout::new(rows, columns, kind).unwrap();
        let row_group = kind.groups().0 as usize;
        let column_group = if kind == Fp8Grid::FullRow { columns } else { 128 };
        let grid_columns = columns.div_ceil(column_group);
        let values = [448f32, -448., 224., -224., 1., -1., 0., -0.];
        let source = (0..rows * columns)
            .map(|i| {
                let (row, column) = (i / columns, i % columns);
                let cell = row / row_group * grid_columns + column / column_group;
                let item = ((row % row_group) * column_group + column % column_group) % values.len();
                values[item] * 2f32.powi((cell % 5) as i32 - 2)
            })
            .collect::<Vec<_>>();
        grids.push((layout, source));
    }
    for (kind, source) in [
        (Fp8Grid::FullRow, vec![0., -0., 0., -0.]),
        (Fp8Grid::Row128, vec![f32::NAN, 1., -1., 0.]),
        (Fp8Grid::Row32, vec![f32::NAN; 4]),
        (
            Fp8Grid::FullRow,
            vec![448., 1.0624, 1.0625, 1.0626, -1.0624, -1.0625, -1.0626, 0., -0.],
        ),
    ] {
        grids.push((Fp8BlockLayout::new(1, source.len(), kind).unwrap(), source));
    }
    grids.push((Fp8BlockLayout::new(0, 4, Fp8Grid::Row128).unwrap(), Vec::new()));
    macro_rules! grid_type {
        ($ty:ty, $entry:literal) => {
            for shader in arithmetic_records(&gpu, &info, $entry) {
                for (layout, values) in &grids {
                    let source = values.iter().map(|&v| v.conv::<$ty>()).collect::<Vec<_>>();
                    let bytes = source
                        .iter()
                        .flat_map(|v| v.to_bits().to_le_bytes())
                        .collect::<Vec<_>>();
                    grid(&gpu, &shader, *layout, &source, &bytes);
                }
            }
        };
    }
    grid_type!(f32, "clumsy_fp8_block_encode_f32");
    grid_type!(F16, "clumsy_fp8_block_encode_f16");
    grid_type!(BF16, "clumsy_fp8_block_encode_bf16");

    for shader in arithmetic_records(&gpu, &info, "clumsy_fp8_header") {
        assert_eq!(shader.workgroup_x, 64);
        for peak in [0f32, -0., 896., f32::INFINITY, f32::NAN] {
            let input = words(&[OUTPUT_GUARD, peak.to_bits(), OUTPUT_GUARD]);
            let initial = vec![0xa5; 40];
            let header = Fp8Header::from_abs_max(peak, 448.);
            let mut expected = initial.clone();
            expected[16..20].copy_from_slice(&header.scale.to_bits().to_le_bytes());
            expected[20..32].copy_from_slice(&header.reserved);
            let actual = gpu.dispatch_packet(
                &shader,
                &Fp8HeaderArgs {
                    peak: Global::new(at(4)),
                    output: Global::new_mut(at_mut(16)),
                    maximum: 448.,
                },
                &[&input, &initial],
                1,
                1,
            );
            assert_eq!(actual, expected, "FP8 header peak={peak}");
        }
    }

    let peak_shaders = arithmetic_records(&gpu, &info, "clumsy_fp8_e5m2_peak");
    let transcode_shaders = arithmetic_records(&gpu, &info, "clumsy_fp8_e5m2_to_e4");
    // A contiguous partial chunk, transposed/strided axes crossing a chunk,
    // invalid values/scales with established error precedence, and empty work.
    for (len, strided, invalid, source_scale, target_scale) in [
        (257usize, false, false, 2f32, 1f32),
        (289, true, false, 0.5, 2.),
        (5, false, true, 1., 1.),
        (1, false, true, 0., 0.),
        (1, false, false, 1., 0.),
        (0, false, false, 1., 1.),
    ] {
        let origin = 3u64;
        let axes = if strided { vec![17u64, 17, 1, 20] } else { vec![1u64] };
        let pattern = [0u8, 0x80, 0x3c, 0xbc, 0x40, 0xc0, 0x60, 0xe0];
        let mut payload = (0..400)
            .map(|i| F8E5M2::from_bits(pattern[i % pattern.len()]))
            .collect::<Vec<_>>();
        if invalid {
            payload[origin as usize] = F8E5M2::from_f32(f32::NAN);
        }
        let source = E5M2Source {
            payload: Global::from(&payload[..]),
            scale: Global::new(&source_scale),
            axes: Global::from(&axes[..]),
            len: len as u64,
            origin,
            rank: if strided { 2 } else { 0 },
        };
        let mut input = vec![0xa7; 16];
        input.extend(payload.iter().map(|v| v.to_bits()));
        input.extend([0xa7; 16]);
        let source_scale_bytes = words(&[OUTPUT_GUARD, source_scale.to_bits(), OUTPUT_GUARD]);
        let mut axis_bytes = vec![0xa7; 8];
        axis_bytes.extend(axes.iter().flat_map(|v| v.to_le_bytes()));
        axis_bytes.extend([0xa7; 8]);
        let shader_source = E5M2Source {
            payload: Global::new(at(16)),
            scale: Global::new(at(4)),
            axes: Global::new(at(8)),
            len: source.len,
            origin,
            rank: source.rank,
        };
        let chunks = len.div_ceil(FP8_TRANSCODE_CHUNK);
        let mut peaks = vec![-123.5f32; chunks + 2];
        let initial_peaks = words(&peaks.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        unsafe {
            e5m2_absmax(source, &Global::new_mut(peaks.as_mut_ptr().add(1)));
        }
        let expected_peaks = words(&peaks.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        for shader in &peak_shaders {
            assert_eq!(shader.workgroup_x, 32);
            let actual = gpu.dispatch_packet(
                shader,
                &E5M2PeakArgs {
                    source: shader_source,
                    output: Global::new_mut(at_mut(4)),
                },
                &[&input, &source_scale_bytes, &axis_bytes, &initial_peaks],
                3,
                1,
            );
            assert_eq!(
                actual, expected_peaks,
                "E5M2 peak len={len} strided={strided} invalid={invalid}"
            );
        }
        let header = Fp8Header {
            scale: target_scale,
            reserved: [0; 12],
        };
        let mut parameters = vec![0xa7; 48];
        parameters[16..20].copy_from_slice(&target_scale.to_bits().to_le_bytes());
        parameters[20..32].copy_from_slice(&header.reserved);
        let initial_codes = padded(vec![0xa5; 17 + len + 17], 0xa5);
        let mut codes = vec![ScaledF8E4M3FN(F8E4M3FN::from_bits(0xa5)); initial_codes.len()];
        let mut status = [OUTPUT_GUARD, 8, OUTPUT_GUARD];
        let initial_status = words(&status);
        unsafe {
            e5m2_to_e4(
                source,
                &Global::new(&header),
                &Global::new_mut(codes.as_mut_ptr().add(17)),
                &Global::new_mut(status.as_mut_ptr().add(1)),
            );
        }
        let expected = vec![codes.iter().map(|v| v.0.to_bits()).collect::<Vec<_>>(), words(&status)];
        for shader in &transcode_shaders {
            assert_eq!(shader.workgroup_x, 64);
            let packet = E5M2TranscodeArgs {
                source: shader_source,
                parameters: Global::new(at(16)),
                output: Global::new_mut(at_mut(17)),
                status: Global::new_mut(at_mut(4)),
            };
            let actual = gpu.dispatch_packet_outputs(
                shader,
                &packet,
                &[
                    &input,
                    &source_scale_bytes,
                    &axis_bytes,
                    &parameters,
                    &initial_codes,
                    &initial_status,
                ],
                &[4, 5],
                1,
            );
            assert_eq!(
                actual, expected,
                "E5M2 transcode len={len} strided={strided} invalid={invalid} scales={source_scale}/{target_scale}"
            );
        }
    }
}

fn check_u32_copy(entry: &str, stride: usize) {
    let gpu = gpu();
    let shader = gpu.artifact(entry);
    for len in LENGTHS {
        let input = (0..1 + stride * len as usize + 8)
            .map(|at| (at as u32).wrapping_mul(0x9e37_79b9) ^ 0xa53c_1e07)
            .collect::<Vec<_>>();
        let initial = vec![OUTPUT_GUARD; 3 + len as usize + 9];
        let mut expected = initial.clone();
        for at in 0..len as usize {
            expected[3 + at] = input[1 + stride * at];
        }
        let input = words(&input);
        for groups in GROUP_COUNTS {
            let actual = copy_dispatch::<u32>(&gpu, &shader, stride, [4, 12], len, &input, &words(&initial), groups);
            assert_eq!(
                actual,
                words(&expected),
                "{entry}: all output/guard bytes, len={len}, groups={groups}"
            );
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn existing_copy_u32_uses_baseline_gpu_features() {
    check_u32_copy("clumsy_copy_u32", 1);
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn existing_copy_u32_inline_uses_runtime_lengths() {
    check_u32_copy("clumsy_copy_u32_inline", 2);
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn inline_axis_packets_reject_ranks_outside_their_storage() {
    use clumsy_compute::{
        memory::Global,
        shader_arg::ShaderForm,
    };
    type Packet = CopyArgs<u32, Axes<2, 4>>;
    let (_, gpu) = passthrough();
    let input = (0..43u32).map(|at| at.wrapping_mul(0x9e37_79b9)).collect::<Vec<_>>();
    let initial = words(&[OUTPUT_GUARD; 29]);
    let mut expected = initial.clone();
    for at in 0..17 {
        expected[(3 + at) * 4..(4 + at) * 4].copy_from_slice(&input[1 + 2 * at].to_le_bytes());
    }
    let input = words(&input);
    let packet = Packet {
        source: Global::new(core::ptr::without_provenance(4)),
        output: Global::new_mut(core::ptr::without_provenance_mut(12)),
        len: 17,
        layout: Axes::inline(&[1, 1, 1, 17], [&[0, 0, 0, 2]], Dividers::None),
    };
    for shader in integer_records(&gpu, "clumsy_copy_u32_inline") {
        for tag in [4u64, 5, 1 << 32, (1 << 63) | 1, (1 << 61) | 5] {
            let mut metadata = vec![0; size_of::<Packet>()];
            packet.encode(metadata.as_mut_slice(), 0);
            let tag_byte = core::mem::offset_of!(Packet, layout);
            metadata[tag_byte..tag_byte + 8].copy_from_slice(&tag.to_le_bytes());
            assert_eq!(ShaderForm::<Packet>::of().decodes(&metadata), tag == 4);
            let actual = gpu.submit(
                &shader,
                vec![gpu.buffer(0, &input), gpu.buffer(1, &initial), gpu.buffer(2, &metadata)],
                1,
                2,
                &format!("inline axis tag={tag:#x}"),
            );
            assert_eq!(actual, if tag == 4 { &expected } else { &initial }.as_slice());
        }
    }
}

fn check_u8_copy(entry: &str, stride: usize) {
    let gpu = gpu();
    let shader = gpu.artifact(entry);
    for len in LENGTHS {
        for input_residue in 0..4usize {
            for output_residue in 0..4usize {
                let input_origin = 8 + input_residue;
                let output_origin = 12 + output_residue;
                let input = padded(
                    (0..input_origin + stride * len as usize + 8)
                        .map(|at| (at as u8).wrapping_mul(73).wrapping_add(19))
                        .collect(),
                    0xce,
                );
                let initial = padded(vec![0xa5u8; output_origin + len as usize + 8], 0xa5);
                let mut expected = initial.clone();
                for at in 0..len as usize {
                    expected[output_origin + at] = input[input_origin + stride * at];
                }
                for groups in GROUP_COUNTS {
                    let origins = [input_origin, output_origin];
                    let actual = copy_dispatch::<u8>(&gpu, &shader, stride, origins, len, &input, &initial, groups);
                    assert_eq!(
                        actual, expected,
                        "{entry}: all byte-copy output/guards: len={len}, origins={origins:?}, groups={groups}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn signed_right_shifts_keep_the_sign() {
    let gpu = gpu();
    let shader = gpu.artifact("clumsy_spirv_shift_right_i32");
    for len in LENGTHS {
        let input = (0..len as usize + 1)
            .map(|at| ((at as u32).wrapping_mul(0x9e37_79b9) ^ 0xa53c_1e07) as i32)
            .collect::<Vec<_>>();
        assert!(len < 17 || input[1..].iter().any(|&value| value < 0));
        let initial = vec![OUTPUT_GUARD; 3 + len as usize + 9];
        let mut expected = initial.clone();
        for at in 0..len as usize {
            expected[3 + at] = (input[1 + at] >> (at & 31)) as u32;
        }
        let input = words(&input.iter().map(|&value| value as u32).collect::<Vec<_>>());
        for groups in GROUP_COUNTS {
            let actual = gpu.dispatch(&shader, &[(0, &input)], &words(&initial), [len, 4, 0, 12, 0], groups);
            assert_eq!(actual, words(&expected), "len={len}, groups={groups}");
        }
    }
}

/// The example entry's eight results for one input/RHS pair.
fn signed_results(a: i32, b: i32) -> [i32; 8] {
    let real = f32::from_bits(b as u32);
    [
        a.checked_div(b).unwrap_or(0),
        b.checked_rem(a).unwrap_or(0),
        a.min(b),
        a.max(b),
        a.wrapping_abs(),
        ((a & !0xff) as f32).to_bits() as i32,
        real as i32,
        if real.abs() < 1e9 { real.trunc() as i32 } else { 0 },
    ]
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn signed_operations_keep_their_meaning() {
    let gpu = gpu();
    let shader = gpu.artifact("clumsy_spirv_signed_ops_i32");
    // Boundaries of each operation; the RHS doubles as F32 bits.
    let special = [
        (i32::MIN, -1),
        (i32::MIN, 1),
        (i32::MIN, i32::MIN),
        (-7, 2),
        (7, -2),
        (-7, -2),
        (3, -7),
        (-3, 7),
        (-1, i32::MIN),
        (5, 0),
        (i32::MAX, f32::NAN.to_bits() as i32),
        (3, f32::INFINITY.to_bits() as i32),
        (-3, f32::NEG_INFINITY.to_bits() as i32),
        (100, 3.0e9f32.to_bits() as i32),
        (-100, (-3.0e9f32).to_bits() as i32),
        (9, (-2_147_483_648.0f32).to_bits() as i32),
        (10, 2_147_483_520.0f32.to_bits() as i32),
        (-11, (-1.5f32).to_bits() as i32),
        (12, 1.5f32.to_bits() as i32),
        (-0x7fff_ff00, 1.0e9f32.to_bits() as i32),
    ];
    for len in LENGTHS {
        let pair = |at: usize| {
            special.get(at).copied().unwrap_or_else(|| {
                let a = (at as u32).wrapping_mul(0x9e37_79b9) ^ 0xa53c_1e07;
                let b = (at as u32).wrapping_mul(0x85eb_ca6b) ^ 0x2c1b_3c6d;
                (a as i32, (b as i32) >> (at % 29))
            })
        };
        let mut lhs = vec![0x5a5a_5a5au32; 1 + len as usize + 8];
        let mut rhs = vec![0x3c3c_3c3cu32; 2 + len as usize + 8];
        let initial = vec![OUTPUT_GUARD; 3 + 8 * len as usize + 9];
        let mut expected = initial.clone();
        for at in 0..len as usize {
            let (a, b) = pair(at);
            lhs[1 + at] = a as u32;
            rhs[2 + at] = b as u32;
            for (lane, value) in signed_results(a, b).into_iter().enumerate() {
                expected[3 + 8 * at + lane] = value as u32;
            }
        }
        let lhs = words(&lhs);
        let rhs = words(&rhs);
        for groups in GROUP_COUNTS {
            let actual = gpu.dispatch(
                &shader,
                &[(0, &lhs), (1, &rhs)],
                &words(&initial),
                [len, 4, 8, 12, 0],
                groups,
            );
            assert_eq!(actual, words(&expected), "len={len}, groups={groups}");
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn storage_accesses_before_their_root_reach_the_right_words() {
    check_u32_copy("clumsy_spirv_copy_u32_from_end", 1);
    check_u8_copy("clumsy_spirv_copy_u8_from_end", 1);
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn existing_copy_u8_preserves_neighbors_with_adjacent_byte_writers() {
    check_u8_copy("clumsy_copy_u8", 1);
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn existing_copy_u8_inline_preserves_neighbors_with_adjacent_byte_writers() {
    check_u8_copy("clumsy_copy_u8_inline", 2);
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn ordinary_private_arrays_preserve_callback_order_and_values() {
    let (info, gpu) = passthrough();
    for shader in arithmetic_records(&gpu, &info, "clumsy_spirv_private_arrays") {
        for half in [false, true] {
            for len in [0usize, 1, 65] {
                let input: Vec<u32> = (0..len + 5)
                    .map(|at| (at as u32).wrapping_mul(0x9e37_79b9) ^ 0xa53c_1e07)
                    .collect();
                let initial = vec![OUTPUT_GUARD; 3 + 4 * len + 7];
                let mut expected = initial.clone();
                for at in 0..len {
                    let mut state = input[1 + at];
                    let mut checksum = 0u32;
                    let mut order = 0u32;
                    let visits = if half { 8u32 } else { 16u32 };
                    for index in 0..visits {
                        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223 + index);
                        order = order.wrapping_mul(17).wrapping_add(index);
                        checksum = checksum
                            .wrapping_mul(257)
                            .wrapping_add(state & if half { 65535 } else { 255 });
                    }
                    expected[3 + 4 * at..3 + 4 * at + 4].copy_from_slice(&[checksum, state, visits, order]);
                }
                for groups in [1, 2] {
                    let actual = gpu.dispatch(
                        &shader,
                        &[(0, &words(&input)), (1, &[0; 4])],
                        &words(&initial),
                        [len as u32, 4, 0, 12, u32::from(half)],
                        groups,
                    );
                    assert_eq!(
                        actual,
                        words(&expected),
                        "{}: half={half}, len={len}, groups={groups}",
                        shader.name
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and the prebuilt workgroup prefix-copy artifact"]
fn shader_copy_prefix_preserves_zero_fill_and_neighbor_lanes() {
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    for shader in integer_records(&gpu, "clumsy_spirv_copy_prefix_workgroup") {
        assert_eq!(shader.workgroup_x, 64);
        for valid in 0..=16usize {
            for len in [0_usize, 1, 73] {
                let input: Vec<u8> = (0..32 + len * 16).map(|i| (i * 13 + 7) as u8).collect();
                let initial = vec![0xa5; 32 + len * 16 + 16];
                let mut expected = initial.clone();
                for at in 0..len {
                    let opposite = at / 64 * 64 + 63 - at % 64;
                    let destination = 32 + at * 16;
                    expected[destination..destination + 16].fill(0);
                    if opposite < len {
                        expected[destination..destination + valid]
                            .copy_from_slice(&input[16 + opposite * 16..16 + opposite * 16 + valid]);
                    }
                }
                // Empty prefixes have no readable source at their logical origin.
                let input_origin = if valid == 0 { 0x3fff_fff0 } else { 16 };
                let packet = [
                    len as u32,
                    input_origin,
                    0,
                    32,
                    valid as u32 | ((valid % 4) as u32) << 8,
                ];
                let groups = len.div_ceil(64) as u32 + 1;
                let actual = gpu.dispatch(&shader, &[(0, &input), (1, &[0; 4])], &initial, packet, groups);
                assert_eq!(actual, expected, "valid={valid}, len={len}, groups={groups}");
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn ordinary_storage_spans_preserve_payloads_neighbors_and_tails() {
    let (info, gpu) = passthrough();
    for shader in arithmetic_records(&gpu, &info, "clumsy_spirv_copy_storage") {
        for width in 1..=16usize {
            for lane in 0..4usize {
                // One group exercises a second loop iteration; two groups
                // give neighboring writers on opposite sides of a workgroup.
                let len = 65usize;
                let groups = 1 + (lane % 2) as u32;
                let origins = [8 + lane, 12 + (lane + 2) % 4, 16 + (lane + 1) % 4];
                let bytes = len * width;
                let lhs = padded(
                    (0..origins[0] + bytes)
                        .map(|n| (n as u8).wrapping_mul(73).wrapping_add(19))
                        .collect(),
                    0xce,
                );
                let rhs = padded(
                    (0..origins[1] + bytes)
                        .map(|n| 211u8.wrapping_sub((n as u8).wrapping_mul(29)))
                        .collect(),
                    0xdc,
                );
                // Most allocations end at the physical word containing the
                // exact logical tail. One lane also checks full guard words.
                let guard = if lane == 0 { 8 } else { 0 };
                let initial = padded(vec![0xa5; origins[2] + bytes + guard], 0xa5);
                for (chosen, input) in [&lhs, &rhs].into_iter().enumerate() {
                    let mut expected = initial.clone();
                    expected[origins[2]..origins[2] + bytes]
                        .copy_from_slice(&input[origins[chosen]..origins[chosen] + bytes]);
                    let packet = [
                        len as u32,
                        origins[0] as u32,
                        origins[1] as u32,
                        origins[2] as u32,
                        width as u32 | (chosen as u32) << 8,
                    ];
                    let actual = gpu.dispatch(&shader, &[(0, &lhs), (1, &rhs)], &initial, packet, groups);
                    assert_eq!(
                        actual, expected,
                        "{}: width={width}, lane={lane}, chosen={chosen}, groups={groups}",
                        shader.name
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn ordinary_u24_reconstruction_keeps_three_byte_stride() {
    let (info, gpu) = passthrough();
    let unused = [0x5au8; 4];
    for shader in arithmetic_records(&gpu, &info, "clumsy_spirv_u24_roundtrip") {
        for len in [0usize, 1, 65] {
            for lane in 0..4usize {
                let input_origin = 8 + lane;
                let output_origin = 12 + (lane + 1) % 4;
                let input = padded(
                    (0..input_origin + len * 3)
                        .map(|n| (n as u8).wrapping_mul(73).wrapping_add(19))
                        .collect(),
                    0xce,
                );
                let initial = padded(vec![0xa5; output_origin + len * 3], 0xa5);
                let mask = 0xa167_2bd3u32;
                let mut expected = initial.clone();
                for at in 0..len {
                    let source = input_origin + 3 * at;
                    let value = u32::from_le_bytes([input[source], input[source + 1], input[source + 2], 0]);
                    expected[output_origin + 3 * at..output_origin + 3 * at + 3]
                        .copy_from_slice(&(value ^ mask).to_le_bytes()[..3]);
                }
                let packet = [len as u32, input_origin as u32, 0, output_origin as u32, mask];
                let actual = gpu.dispatch(&shader, &[(0, &input), (1, &unused)], &initial, packet, 1);
                assert_eq!(actual, expected, "{}: len={len}, lane={lane}", shader.name);
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn unaligned_u32_primitives_preserve_shared_boundary_words() {
    let gpu = gpu();
    let shader = gpu.artifact("clumsy_spirv_copy_u32_unaligned");
    for len in LENGTHS {
        for input_residue in 0..4usize {
            for output_residue in 0..4usize {
                let input_origin = 8 + input_residue;
                let output_origin = 12 + output_residue;
                let bytes = len as usize * size_of::<u32>();
                let input = padded(
                    (0..input_origin + bytes + 8)
                        .map(|at| (at as u8).wrapping_mul(73).wrapping_add(19))
                        .collect(),
                    0xce,
                );
                let initial = padded(vec![0xa5u8; output_origin + bytes + 8], 0xa5);
                let mut expected = initial.clone();
                expected[output_origin..output_origin + bytes]
                    .copy_from_slice(&input[input_origin..input_origin + bytes]);
                for groups in GROUP_COUNTS {
                    let packet = [len, input_origin as u32, 0, output_origin as u32, 0];
                    let actual = gpu.dispatch(&shader, &[(0, &input)], &initial, packet, groups);
                    assert_eq!(
                        actual, expected,
                        "unaligned U32 records and full guards: packet={packet:?}, groups={groups}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn existing_fill_u32_preserves_full_guard_words() {
    let gpu = gpu();
    let shader = gpu.artifact("clumsy_fill_u32");
    for len in LENGTHS {
        for value in [0x0123_4567, 0x7fc1_2345, 0xffff_8001] {
            let initial = vec![OUTPUT_GUARD; 3 + len as usize + 9];
            let mut expected = initial.clone();
            expected[3..3 + len as usize].fill(value);
            for groups in GROUP_COUNTS {
                let fill = FillArgs::new(at_mut(12), len as usize, value);
                let actual = gpu.dispatch_packet(&shader, &fill, &[&words(&initial)], 0, groups);
                assert_eq!(
                    actual,
                    words(&expected),
                    "fill: len={len}, value={value:#010x}, groups={groups}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn existing_binary_add_f32_is_exact_for_finite_quarter_values() {
    let gpu = gpu();
    let shader = gpu.artifact("clumsy_add_f32_contiguous");
    for len in LENGTHS {
        let lhs = (0..1 + len as usize + 8)
            .map(|at| (at as f32 * 0.5 - 64.0).to_bits())
            .collect::<Vec<_>>();
        let rhs = (0..2 + len as usize + 8)
            .map(|at| (128.0 - at as f32 * 0.25).to_bits())
            .collect::<Vec<_>>();
        let initial = vec![OUTPUT_GUARD; 3 + len as usize + 9];
        let mut expected = initial.clone();
        for at in 0..len as usize {
            expected[3 + at] = (f32::from_bits(lhs[1 + at]) + f32::from_bits(rhs[2 + at])).to_bits();
        }
        let lhs = words(&lhs);
        let rhs = words(&rhs);
        for groups in GROUP_COUNTS {
            let add = BinaryArgs::<f32>::new(at(4), at(8), at_mut(12), len as usize).with_parameter(Add);
            let actual = gpu.dispatch_packet(&shader, &add, &[&lhs, &rhs, &words(&initial)], 2, groups);
            assert_eq!(
                actual,
                words(&expected),
                "add: all output/guard bits, len={len}, groups={groups}"
            );
        }
    }
}

/// Naga's SPIR-V frontend drops a barrier whose scope it does not recognize, so
/// a passing exchange alone does not show that the barrier reached the shader.
fn assert_workgroup_exchange(shader: &Shader, variables: usize) {
    assert_eq!(
        shader.source.matches("var<workgroup>").count(),
        variables,
        "{}: one workgroup variable per declaration",
        shader.name
    );
    assert!(
        shader.source.contains("workgroupBarrier()"),
        "{}: the workgroup barrier is in the emitted WGSL",
        shader.name
    );
}

/// Host model of the entry's exchange: every lane adds the partner whose index
/// differs in the round's bit, widest distance first.
fn butterfly_sum(row: &[f32], lanes: usize) -> f32 {
    let mut sums = vec![0.0f32; lanes];
    sums[..row.len()].copy_from_slice(row);
    let mut distance = lanes / 2;
    while distance != 0 {
        let previous = sums.clone();
        for (lane, sum) in sums.iter_mut().enumerate() {
            *sum = previous[lane] + previous[lane ^ distance];
        }
        distance /= 2;
    }
    sums[0]
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn workgroup_memory_and_barrier_sum_rows_in_butterfly_order() {
    let gpu = gpu();
    let shader = gpu.artifact("clumsy_spirv_butterfly_sum_f32");
    assert_workgroup_exchange(&shader, 1);
    let lanes = shader.workgroup_x as usize;
    assert_eq!(lanes, 64, "the entry exchanges one 64-value row per workgroup");
    let mut order_sensitive = false;
    for len in [0u32, 1, 17, 64, 73, 257] {
        // Mixed magnitudes make the rounded total depend on the pairing order.
        let input = (0..1 + len as usize + 8)
            .map(|at| {
                let hash = (at as u32).wrapping_mul(0x9e37_79b9) >> 8;
                (hash as f32 - 8_388_608.0) * [1.0, 1.0 / 4096.0, 1.0 / 16_777_216.0][at % 3]
            })
            .collect::<Vec<_>>();
        let values = &input[1..1 + len as usize];
        let rows = values.len().div_ceil(lanes);
        let initial = vec![OUTPUT_GUARD; 3 + rows + 9];
        let mut expected = initial.clone();
        for (row, values) in values.chunks(lanes).enumerate() {
            let sum = butterfly_sum(values, lanes);
            order_sensitive |= sum.to_bits() != values.iter().sum::<f32>().to_bits();
            expected[3 + row] = sum.to_bits();
        }
        let input = words(&input.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
        // The second count adds a workgroup past the last row, which must leave
        // the output and guards alone.
        for groups in [rows.max(1) as u32, rows as u32 + 1] {
            let actual = gpu.dispatch(&shader, &[(0, &input)], &words(&initial), [len, 4, 0, 12, 0], groups);
            assert_eq!(
                actual,
                words(&expected),
                "butterfly sum: all output/guard bits, len={len}, groups={groups}"
            );
        }
    }
    assert!(
        order_sensitive,
        "inputs must distinguish the pairing order from a sequential sum"
    );
}

/// Host model of the relay entry: the digest every lane of a row ends with.
/// Each round folds the shared word in, then the round's writer replaces it.
fn relay_digest(seed: u32, rounds: u32, lanes: u32) -> u32 {
    let (mut slot, mut digest) = (seed, 0u32);
    for round in 0..rounds {
        digest = digest.wrapping_mul(0x0100_0193) ^ slot;
        slot = slot.wrapping_mul(0x9e37_79b9).wrapping_add((round + 1) % lanes + 1);
    }
    digest
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn workgroup_word_is_read_again_after_every_barrier() {
    let gpu = gpu();
    let shader = gpu.artifact("clumsy_spirv_relay_u32");
    assert_workgroup_exchange(&shader, 1);
    let lanes = shader.workgroup_x as usize;
    assert_eq!(lanes, 64, "the entry relays one word around a 64-lane workgroup");
    let mut distinguishes_stale_reads = false;
    for len in [0u32, 1, 64, 73, 257] {
        let rows = (len as usize).div_ceil(lanes);
        let seeds = (0..1 + rows + 8)
            .map(|at| (at as u32).wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995)
            .collect::<Vec<_>>();
        let input = words(&seeds);
        // 67 rounds make every lane the writer once and wrap past the last lane.
        for rounds in [0u32, 1, 2, 67] {
            let initial = vec![OUTPUT_GUARD; 3 + len as usize + 9];
            let mut expected = initial.clone();
            for at in 0..len as usize {
                let seed = seeds[1 + at / lanes];
                expected[3 + at] = relay_digest(seed, rounds, lanes as u32);
                // A lane that kept the first word it loaded would fold the seed every round.
                let stale = (0..rounds).fold(0u32, |digest, _| digest.wrapping_mul(0x0100_0193) ^ seed);
                distinguishes_stale_reads |= expected[3 + at] != stale;
            }
            // The second count adds a workgroup past the last row, which must
            // leave the output and guards alone.
            for groups in [rows.max(1) as u32, rows as u32 + 1] {
                let actual = gpu.dispatch(
                    &shader,
                    &[(0, &input)],
                    &words(&initial),
                    [len, 4, 0, 12, rounds],
                    groups,
                );
                assert_eq!(
                    actual,
                    words(&expected),
                    "relay: all output/guard bits, len={len}, rounds={rounds}, groups={groups}"
                );
            }
        }
    }
    assert!(
        distinguishes_stale_reads,
        "the digest must differ from that of a lane that never reloads the word"
    );
}

/// Host model of the walk entry: what a lane sums over `rounds` steps of
/// `step` lanes around `published`, where `wrap` says whether a step past the
/// last lane starts again at the first or stays on the last.
fn walk_sum(published: impl Fn(usize) -> u32, lanes: usize, lane: usize, step: usize, rounds: u32, wrap: bool) -> u32 {
    let (mut position, mut sum) = (lane, 0u32);
    for _ in 0..rounds {
        position += step % lanes;
        if position >= lanes {
            position = if wrap { position - lanes } else { lanes - 1 };
        }
        sum = sum.wrapping_add(published(position));
    }
    sum
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn workgroup_index_carried_around_a_loop_keeps_its_stated_bound() {
    let gpu = gpu();
    let shader = gpu.artifact("clumsy_spirv_walk_u32");
    assert_workgroup_exchange(&shader, 1);
    let lanes = shader.workgroup_x as usize;
    assert_eq!(lanes, 64, "the entry walks a 64-lane workgroup");
    let mut distinguishes_a_clamped_walk = false;
    for len in [0u32, 1, 64, 73, 257] {
        let rows = (len as usize).div_ceil(lanes);
        let values = (0..1 + len as usize + 8)
            .map(|at| (at as u32).wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995)
            .collect::<Vec<_>>();
        let input = words(&values);
        // No step, single steps, an odd and an even stride, the last lane, and a
        // step the entry reduces by the lane count; 200 rounds wrap many times.
        for (step, rounds) in [(0u32, 0u32), (0, 3), (1, 1), (5, 64), (32, 3), (63, 200), (200, 7)] {
            let initial = vec![OUTPUT_GUARD; 3 + len as usize + 9];
            let mut expected = initial.clone();
            for at in 0..len as usize {
                let row = at / lanes * lanes;
                let published = |lane: usize| {
                    if row + lane < len as usize {
                        values[1 + row + lane]
                    } else {
                        0
                    }
                };
                expected[3 + at] = walk_sum(published, lanes, at % lanes, step as usize, rounds, true);
                // The stated bound is a minimum, so a walk that lost its wrap
                // would stay on the last lane.
                distinguishes_a_clamped_walk |=
                    expected[3 + at] != walk_sum(published, lanes, at % lanes, step as usize, rounds, false);
            }
            // The second count adds a workgroup past the last row, which must
            // leave the output and guards alone.
            for groups in [rows.max(1) as u32, rows as u32 + 1] {
                let actual = gpu.dispatch(
                    &shader,
                    &[(0, &input)],
                    &words(&initial),
                    [len, 4, 0, 12, rounds << 8 | step],
                    groups,
                );
                assert_eq!(
                    actual,
                    words(&expected),
                    "walk: all output/guard bits, len={len}, step={step}, rounds={rounds}, groups={groups}"
                );
            }
        }
    }
    assert!(
        distinguishes_a_clamped_walk,
        "the sums must differ from those of a walk that stays on the last lane"
    );
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn workgroup_memory_exchanges_bytes_halves_and_unaligned_words() {
    let gpu = gpu();
    let shader = gpu.artifact("clumsy_spirv_mirror_packed_u32");
    assert_workgroup_exchange(&shader, 3);
    let lanes = shader.workgroup_x as usize;
    assert_eq!(lanes, 64, "the entry mirrors the lanes of a 64-lane workgroup");
    for len in [0u32, 1, 17, 64, 73, 257] {
        // Every byte differs between neighbors, so a clobbered lane shows.
        let input = (0..1 + len as usize + 8)
            .map(|at| (at as u32).wrapping_mul(0x9e37_79b9) ^ 0xa511_e9b3)
            .collect::<Vec<_>>();
        let values = &input[1..1 + len as usize];
        let rows = values.len().div_ceil(lanes);
        let initial = vec![OUTPUT_GUARD; 3 + 3 * values.len() + 9];
        let mut expected = initial.clone();
        for at in 0..values.len() {
            // The opposite lane of the same row; a position past `len` stored zero.
            let mirror = at / lanes * lanes + (lanes - 1 - at % lanes);
            let value = values.get(mirror).copied().unwrap_or(0);
            expected[3 + 3 * at..][..3].copy_from_slice(&[value & 0xff, (value >> 8) & 0xffff, value]);
        }
        let input = words(&input);
        // The second count adds a workgroup past the last row, which must leave
        // the output and guards alone.
        for groups in [rows.max(1) as u32, rows as u32 + 1] {
            let actual = gpu.dispatch(&shader, &[(0, &input)], &words(&initial), [len, 4, 0, 12, 0], groups);
            assert_eq!(
                actual,
                words(&expected),
                "packed mirror: all output/guard bits, len={len}, groups={groups}"
            );
        }
    }
}

/// Leading output words the atomic entry's whole dispatch folds into; the
/// example crate's `TALLY_WORDS`.
const TALLY_WORDS: usize = 8;

/// Host model of the atomic entry over its output words. The folds commute,
/// so the result does not depend on the order invocations ran in.
fn tally_atomic(output: &mut [u32], values: &[u32], lanes: usize) {
    for &value in values {
        let bit = 1u32 << (value % 32);
        output[0] = output[0].wrapping_add(value);
        output[1] = output[1].wrapping_sub(value);
        output[2] |= bit;
        output[3] &= !bit;
        output[4] ^= value;
        output[5] = output[5].max(value);
        output[6] = output[6].min(value);
    }
    for (row, values) in values.chunks(lanes).enumerate() {
        let summed = values.iter().fold(row as u32, |sum, value| sum.wrapping_add(*value));
        for (lane, &value) in values.iter().enumerate() {
            let own = TALLY_WORDS + 2 * (row * lanes + lane);
            let previous = std::mem::replace(&mut output[own], value);
            output[own + 1] = (output[own + 1] ^ previous).wrapping_add(summed);
        }
    }
}

/// WGSL atomics carry no ordering or scope, so this qualifies the operations
/// and their results under contention, not a memory ordering.
#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn atomic_words_fold_a_dispatch_on_storage_and_workgroup_memory() {
    let gpu = gpu();
    let shader = gpu.artifact("clumsy_spirv_tally_atomic_u32");
    assert_workgroup_exchange(&shader, 1);
    for builtin in [
        "atomicLoad(",
        "atomicStore(",
        "atomicAdd(",
        "atomicSub(",
        "atomicOr(",
        "atomicAnd(",
        "atomicXor(",
        "atomicMax(",
        "atomicMin(",
        "atomicExchange(",
    ] {
        assert!(
            shader.source.contains(builtin),
            "{}: {builtin} is in the emitted WGSL",
            shader.name
        );
    }
    let lanes = shader.workgroup_x as usize;
    assert_eq!(lanes, 64, "the entry sums the rows of a 64-lane workgroup");
    let (mut maximum_kept, mut maximum_replaced) = (false, false);
    for len in [0u32, 1, 17, 64, 73, 257] {
        let input = (0..1 + len as usize + 8)
            .map(|at| (at as u32).wrapping_mul(0x9e37_79b9) ^ 0x3c6e_f372)
            .collect::<Vec<_>>();
        let values = &input[1..1 + len as usize];
        let rows = values.len().div_ceil(lanes);
        let mut initial = vec![OUTPUT_GUARD; 3 + TALLY_WORDS + 2 * values.len() + 9];
        for (at, word) in initial[3..3 + TALLY_WORDS + 2 * values.len()].iter_mut().enumerate() {
            *word = (at as u32).wrapping_mul(0x85eb_ca6b) ^ 0x27d4_eb2f;
        }
        // And starts with every bit set. The single value of the shortest
        // length lies between the initial minimum and maximum.
        initial[3 + 3] = u32::MAX;
        initial[3 + 5] = 0xb000_0000;
        initial[3 + 6] = 0xa000_0000;
        let mut expected = initial.clone();
        tally_atomic(&mut expected[3..], values, lanes);
        maximum_kept |= !values.is_empty() && expected[3 + 5] == initial[3 + 5];
        maximum_replaced |= expected[3 + 5] != initial[3 + 5];
        let input = words(&input);
        // The second count adds a workgroup past the last row, which must leave
        // the output and guards alone.
        for groups in [rows.max(1) as u32, rows as u32 + 1] {
            let actual = gpu.dispatch(&shader, &[(0, &input)], &words(&initial), [len, 4, 0, 12, 0], groups);
            assert_eq!(
                actual,
                words(&expected),
                "atomic tally: all output/guard bits, len={len}, groups={groups}"
            );
        }
    }
    assert!(
        maximum_kept && maximum_replaced,
        "inputs must leave the initial maximum in place once and replace it once"
    );
}

/// Logical subgroup size and words per lane of the subgroup exchange entry.
const LOGICAL_SUBGROUP_SIZE: usize = 32;
const WORDS_PER_LANE: usize = 15;

/// Scalar reference for `subgroup_exchange`. Odd lanes keep the guard in the
/// even-lane exchange, as do excluded lanes in the last two words.
fn subgroup_reference(values: &[u32], lane: usize) -> [u32; WORDS_PER_LANE] {
    let own = values[lane];
    let half = lane / 16 * 16..lane / 16 * 16 + 16;
    let mask = |keep: &dyn Fn(u32) -> bool| {
        (0..LOGICAL_SUBGROUP_SIZE).fold(0, |bits, i| bits | u32::from(keep(values[i])) << i)
    };
    let sum = values.iter().fold(0u32, |sum, value| sum.wrapping_add(*value));
    let high = |i: usize| values[i] & 0x80 != 0;
    let (any, all) = (half.clone().any(high), half.clone().all(high));
    // A logical subgroup whose first value is odd keeps its first eight lanes.
    let kept = |i: usize| values[0] & 1 == 0 || i < 8;
    let few = |word: u32| if kept(lane) { word } else { OUTPUT_GUARD };
    [
        lane as u32,
        values[lane ^ 1],
        values[(lane + 3) % LOGICAL_SUBGROUP_SIZE],
        if lane + 5 < LOGICAL_SUBGROUP_SIZE {
            values[lane + 5]
        } else {
            own
        },
        if lane % 16 >= 2 { values[lane - 2] } else { own },
        mask(&|value| value & 1 != 0),
        sum,
        sum,
        *values.iter().max().unwrap(),
        half.clone().fold(0, |bits, i| bits ^ values[i]),
        mask(&|value| value & 3 == own & 3),
        u32::from(any)
            | u32::from(all) << 1
            | u32::from(!any || all) << 2
            | (half.start as u32) << 8
            | u32::from(lane == half.start) << 16,
        if lane % 2 == 0 { values[lane ^ 2] } else { OUTPUT_GUARD },
        few((0..LOGICAL_SUBGROUP_SIZE)
            .filter(|&i| kept(i))
            .fold(0, |sum, i| sum.wrapping_add(values[i]))),
        few((0..LOGICAL_SUBGROUP_SIZE)
            .filter(|&i| kept(i) && values[i] & 3 == own & 3)
            .fold(0, |bits, i| bits | 1 << i)),
    ]
}

/// Both records use 32 consecutive invocations per logical subgroup. The first
/// requires those invocations in hardware lane order. Skip it on incompatible
/// widths; a device with a compatible width but a different ordering fails
/// this test. The portable record uses workgroup memory. Even groups with no
/// input must reach its collectives.
/// `CLUMSY_SPIRV_ADAPTER` numbers the hardware Vulkan adapter; unset, the test
/// takes the one the other tests run on. For the first record its compute
/// subgroups must have the basic, ballot and shuffle operations, which only a
/// provider checks.
#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn subgroup_operations_exchange_within_32_lanes() {
    let entry = "clumsy_spirv_subgroup_exchange_u32";
    // Subgroup basics, ballot and shuffle in the first record and nothing
    // optional in the second; no wider integer and no execution mode in either.
    assert_eq!(
        requirements(&receipt(entry)),
        [
            [serde_json::json!([61, 64, 65]), serde_json::json!([])],
            [serde_json::json!([]), serde_json::json!([])]
        ]
    );
    let (info, gpu) = passthrough();
    let fits_logical_subgroups = info.subgroup_min_size.is_multiple_of(LOGICAL_SUBGROUP_SIZE as u32);
    for record in 0..2 {
        if record == 0 && !fits_logical_subgroups {
            eprintln!(
                "SPIRV_SUBGROUP {} record 0 skipped: hardware width {} cannot fit whole logical subgroups",
                info.name, info.subgroup_min_size
            );
            continue;
        }
        // SAFETY: the test's adapter is one whose compute subgroups have the
        // three operations the first record declares; the second asks nothing.
        let shader = unsafe { gpu.record(entry, record) };
        let workgroup_x = shader.workgroup_x;
        for subgroup_count in [1usize, 3, 8] {
            // Five values past the last whole logical subgroup, which no lane may touch.
            let len = subgroup_count * LOGICAL_SUBGROUP_SIZE + 5;
            let input: Vec<u32> = (0..len as u32)
                .map(|i| (i ^ 0x9e37_79b9).wrapping_mul(0x85eb_ca6b).rotate_left(i % 29))
                .collect();
            // Two logical subgroups that share a 64-lane hardware subgroup keep different lanes.
            let keeps_all = |subgroup: usize| input[subgroup * LOGICAL_SUBGROUP_SIZE] & 1 == 0;
            assert!(
                subgroup_count < 2
                    || (0..subgroup_count / 2).any(|pair| keeps_all(2 * pair) != keeps_all(2 * pair + 1)),
                "the input gives no neighbouring logical subgroups different kept lanes"
            );
            let mut expected = vec![OUTPUT_GUARD; len * WORDS_PER_LANE];
            for at in 0..subgroup_count * LOGICAL_SUBGROUP_SIZE {
                let subgroup_base = at / LOGICAL_SUBGROUP_SIZE * LOGICAL_SUBGROUP_SIZE;
                expected[at * WORDS_PER_LANE..][..WORDS_PER_LANE].copy_from_slice(&subgroup_reference(
                    &input[subgroup_base..subgroup_base + LOGICAL_SUBGROUP_SIZE],
                    at % LOGICAL_SUBGROUP_SIZE,
                ));
            }
            // One workgroup more than the input needs: its logical subgroups hold no values.
            let groups = (len as u32).div_ceil(workgroup_x) + 1;
            let output = gpu.dispatch(
                &shader,
                &[(0, &words(&input)), (1, &words(&[0]))],
                &words(&vec![OUTPUT_GUARD; len * WORDS_PER_LANE]),
                [len as u32, 0, 0, 0, 0],
                groups,
            );
            let wrong: Vec<_> = (0..len * WORDS_PER_LANE)
                .filter(|&at| output[4 * at..4 * at + 4] != expected[at].to_le_bytes())
                .take(8)
                .map(|at| {
                    let actual = u32::from_le_bytes(output[4 * at..4 * at + 4].try_into().unwrap());
                    let lane = at / WORDS_PER_LANE;
                    format!(
                        "logical subgroup {} lane {} word {}: {actual:#x}, not {:#x}",
                        lane / LOGICAL_SUBGROUP_SIZE,
                        lane % LOGICAL_SUBGROUP_SIZE,
                        at % WORDS_PER_LANE,
                        expected[at]
                    )
                })
                .collect();
            let written = output
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|word| **word != OUTPUT_GUARD.to_le_bytes())
                .count();
            assert!(
                wrong.is_empty(),
                "{} record {record} with {subgroup_count} logical subgroups, {written} words written: {wrong:#?}",
                info.name
            );
        }
        eprintln!(
            "SPIRV_SUBGROUP {} hardware subgroups {}..{} workgroup {workgroup_x} record {record}: 12 logical subgroups of {LOGICAL_SUBGROUP_SIZE} lanes match",
            info.name, info.subgroup_min_size, info.subgroup_max_size
        );
    }
}

/// Invocations of a workgroup, and the words each writes, in the example's workgroup entry.
const WORKGROUP_SIZE: usize = 64;
const WORDS_PER_WORK_ITEM: usize = 6;

/// What the example crate's workgroup entry leaves for invocation `at` of a row
/// holding `values` with `active` workers, computed without a workgroup. A word
/// its invocation does not write keeps the guard.
fn workgroup_reference(values: &[u32], active: usize, at: usize) -> [u32; WORDS_PER_WORK_ITEM] {
    let subgroup = at / LOGICAL_SUBGROUP_SIZE;
    let lanes = &values[subgroup * LOGICAL_SUBGROUP_SIZE..][..LOGICAL_SUBGROUP_SIZE];
    let sum = |values: &[u32]| values.iter().fold(0u32, |sum, value| sum.wrapping_add(*value));
    let mut words = [OUTPUT_GUARD; WORDS_PER_WORK_ITEM];
    words[5] = lanes.iter().max().unwrap() ^ subgroup as u32;
    if at >= active {
        return words;
    }
    words[0] = at as u32 | (at as u32) << 8 | 1 << 24;
    // The last active lane of each logical subgroup keeps its own value.
    let group = active.min(LOGICAL_SUBGROUP_SIZE);
    words[1] = values[if at % group + 1 < group { at + 1 } else { at }];
    words[2] = values[active - 1 - at];
    if active >= LOGICAL_SUBGROUP_SIZE {
        words[3] = sum(lanes);
        if subgroup == 0 {
            words[4] = sum(&values[..active]);
        }
    }
    words
}

/// Exercise `Workgroup` and `WorkgroupValue` on the hardware and portable
/// records. Invocations outside the active prefix still reach all collectives
/// and barriers. The extra workgroup past the last row writes nothing.
#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn workgroup_workers_and_values_run_in_both_records() {
    let entry = "clumsy_spirv_workgroup_workers_u32";
    // Subgroup ballot and shuffle, which imply the basics, in the first
    // record and nothing optional in the second.
    assert_eq!(
        requirements(&receipt(entry)),
        [
            [serde_json::json!([64, 65]), serde_json::json!([])],
            [serde_json::json!([]), serde_json::json!([])]
        ]
    );
    let (info, gpu) = passthrough();
    let fits_logical_subgroups = info.subgroup_min_size.is_multiple_of(LOGICAL_SUBGROUP_SIZE as u32);
    for record in 0..2 {
        if record == 0 && !fits_logical_subgroups {
            eprintln!(
                "SPIRV_WORKGROUP {} record 0 skipped: hardware width {} cannot fit whole logical subgroups",
                info.name, info.subgroup_min_size
            );
            continue;
        }
        // SAFETY: the test's adapter is one whose compute subgroups have the
        // operations the first record declares; the second asks nothing.
        let shader = unsafe { gpu.record(entry, record) };
        assert_eq!(shader.workgroup_x as usize, WORKGROUP_SIZE);
        let rows = 3;
        // Seven values past the last row, which no invocation may touch.
        let len = rows * WORKGROUP_SIZE + 7;
        let input: Vec<u32> = (0..len as u32)
            .map(|i| (i ^ 0x51ed_270b).wrapping_mul(0x9e37_79b9).rotate_left(i % 23))
            .collect();
        for active in [1usize, 2, 4, 8, 16, 32, 64] {
            let mut expected = vec![OUTPUT_GUARD; len * WORDS_PER_WORK_ITEM];
            for at in 0..rows * WORKGROUP_SIZE {
                let row = at / WORKGROUP_SIZE * WORKGROUP_SIZE;
                expected[at * WORDS_PER_WORK_ITEM..][..WORDS_PER_WORK_ITEM].copy_from_slice(&workgroup_reference(
                    &input[row..row + WORKGROUP_SIZE],
                    active,
                    at % WORKGROUP_SIZE,
                ));
            }
            // One workgroup more than the rows: it leaves before any barrier.
            let output = gpu.dispatch(
                &shader,
                &[(0, &words(&input)), (1, &words(&[0]))],
                &words(&vec![OUTPUT_GUARD; len * WORDS_PER_WORK_ITEM]),
                [len as u32, 0, 0, 0, active as u32],
                rows as u32 + 1,
            );
            let wrong: Vec<_> = (0..len * WORDS_PER_WORK_ITEM)
                .filter(|&at| output[4 * at..4 * at + 4] != expected[at].to_le_bytes())
                .take(8)
                .map(|at| {
                    let actual = u32::from_le_bytes(output[4 * at..4 * at + 4].try_into().unwrap());
                    let invocation = at / WORDS_PER_WORK_ITEM;
                    format!(
                        "row {} invocation {} word {}: {actual:#x}, not {:#x}",
                        invocation / WORKGROUP_SIZE,
                        invocation % WORKGROUP_SIZE,
                        at % WORDS_PER_WORK_ITEM,
                        expected[at]
                    )
                })
                .collect();
            assert!(
                wrong.is_empty(),
                "{} record {record} with {active} workers: {wrong:#?}",
                info.name
            );
        }
        eprintln!(
            "SPIRV_WORKGROUP {} hardware subgroups {}..{} record {record}: {rows} rows match with each power of two from 1 to {WORKGROUP_SIZE} workers",
            info.name, info.subgroup_min_size, info.subgroup_max_size
        );
    }
}

fn native_tanh_source(workgroup_x: u32) -> String {
    // Independently authored shader, with no Clumsy implementation or generated
    // helper code. It evaluates the same backend-native WGSL operation directly.
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<storage, read> metadata: array<u32>;

@compute @workgroup_size({workgroup_x}, 1, 1)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {{
    let count = metadata[0];
    let input_origin = metadata[1] / 4u;
    let output_origin = metadata[3] / 4u;
    let step = groups.x * {workgroup_x}u;
    var at = invocation.x;
    loop {{
        if (at >= count) {{ break; }}
        output[output_origin + at] = bitcast<u32>(tanh(bitcast<f32>(input[input_origin + at])));
        at += step;
    }}
}}
"#
    )
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn existing_tanh_f32_matches_independent_native_wgsl_on_the_same_gpu() {
    let gpu = gpu();
    let shader = gpu.artifact("clumsy_tanh_f32_contiguous");
    let reference = gpu.shader("independent native WGSL tanh", native_tanh_source(shader.workgroup_x));
    let values = [
        -12.0f32, -7.25, -3.0, -1.0, -0.5, -0.03125, -0.0, 0.0, 0.03125, 0.5, 1.0, 3.0, 7.25, 12.0,
    ];
    for len in LENGTHS {
        let mut input = vec![0x3f01_2345u32; 1 + len as usize + 8];
        for at in 0..len as usize {
            input[1 + at] = values[at % values.len()].to_bits();
        }
        let input = words(&input);
        let initial = words(&vec![OUTPUT_GUARD; 3 + len as usize + 9]);
        for groups in GROUP_COUNTS {
            let packet = [len, 4, 0, 12, 0];
            let expected = gpu.dispatch(&reference, &[(0, &input)], &initial, packet, groups);
            let end = 12 + len as usize * 4;
            assert_eq!(
                &expected[..12],
                &initial[..12],
                "native tanh reference changed prefix guards"
            );
            assert_eq!(
                &expected[end..],
                &initial[end..],
                "native tanh reference changed suffix guards"
            );
            let tanh = Tanh::new(TanhVariant::Native);
            let actual = unary_dispatch(&gpu, &shader, tanh, len, &input, &initial, groups);
            assert_eq!(
                actual, expected,
                "native WGSL tanh and all guards: len={len}, groups={groups}"
            );
        }
    }
}

/// Order F32 bit patterns so neighbouring values differ by one.
fn ordered_f32(x: f32) -> u32 {
    let bits = x.to_bits();
    if bits >> 31 != 0 { !bits } else { bits | 0x8000_0000 }
}

/// Host F64 logistic sigmoid, rounded once to F32. Independent of Clumsy's
/// shader formula and its exponential.
fn sigmoid_reference(x: f32) -> f32 {
    let x = f64::from(x);
    let e = (-x.abs()).exp();
    (if x >= 0. { 1. / (1. + e) } else { e / (1. + e) }) as f32
}

/// Host F64 SiLU with the public contract's limits: -infinity gives -0 and a
/// positive input never rounds to zero.
fn silu_reference(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return -0.0;
    }
    let wide = f64::from(x);
    let e = (-wide.abs()).exp();
    let result = (wide * if wide >= 0. { 1. / (1. + e) } else { e / (1. + e) }) as f32;
    if x > 0. && result == 0. {
        f32::from_bits(1)
    } else {
        result
    }
}

/// Special values, a dense sweep over both tails and deterministic bit patterns.
fn activation_inputs() -> Vec<f32> {
    let mut inputs = vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::EPSILON,
        88.72,
        -87.33,
        -103.97,
        -104.0,
    ];
    inputs.extend((-7040..=7040).map(|step| step as f32 / 64.));
    let mut state = 0x9e37_79b9u32;
    inputs.extend((0..8192).map(|_| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        f32::from_bits(state)
    }));
    inputs
}

/// Read `(input, expected)` pairs from an `ACTV` oracle file written by
/// `clumsy-compute/tests/activation_reference.py`.
fn activation_oracle(directory: &std::path::Path, name: &str) -> Vec<(f32, f32)> {
    let path = directory.join(format!("{name}-f32.bin"));
    let data = std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    assert!(data.len() >= 8 && &data[..8] == b"ACTV\x20\0\0\0" && (data.len() - 8) % 17 == 0);
    data[8..]
        .as_chunks::<17>()
        .0
        .iter()
        .map(|record| {
            let word = |at: usize| f32::from_bits(u32::from_le_bytes(record[at..at + 4].try_into().unwrap()));
            (word(0), word(8))
        })
        .collect()
}

/// Run a unary entry over `cases` with the packet parameter and return its F32
/// results after checking that the guards around the output stayed intact.
fn run_activation<P: Copy>(gpu: &Gpu, shader: &Shader, cases: &[(f32, f32)], parameter: P) -> Vec<f32>
where
    UnaryArgs<f32, P>: ShaderArg,
{
    let len = cases.len();
    let mut input = vec![0x3f01_2345u32; 1 + len + 8];
    for (at, &(x, _)) in cases.iter().enumerate() {
        input[1 + at] = x.to_bits();
    }
    let initial = words(&vec![OUTPUT_GUARD; 3 + len + 9]);
    let len32 = u32::try_from(len).unwrap();
    let output = unary_dispatch(gpu, shader, parameter, len32, &words(&input), &initial, 16);
    let end = 12 + len * 4;
    assert_eq!(&output[..12], &initial[..12], "{} changed prefix guards", shader.name);
    assert_eq!(&output[end..], &initial[end..], "{} changed suffix guards", shader.name);
    output[12..end]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&bytes| f32::from_le_bytes(bytes))
        .collect()
}

/// Independent same-device evaluation of the mathematical definition using
/// native exp. No Clumsy math helper or generated shader code is reused.
fn native_activation_reference(gpu: &Gpu, shader: &Shader, cases: &[(f32, f32)], weighted: bool) -> Vec<f32> {
    let body = if weighted {
        "if (x >= 0.0) { value = x / (1.0 + e); } else { value = (x * e) / (1.0 + e); }"
    } else {
        "if (x >= 0.0) { value = 1.0 / (1.0 + e); } else { value = e / (1.0 + e); }"
    };
    let reference = gpu.shader(
        "independent native exponential activation",
        format!(
            r#"
@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@group(0) @binding(3) var<storage, read> metadata: array<u32>;
@compute @workgroup_size({}, 1, 1)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {{
    var at = invocation.x;
    loop {{
        if (at >= metadata[0]) {{ break; }}
        let x = bitcast<f32>(input[metadata[1] / 4u + at]);
        let e = exp(-abs(x));
        var value: f32;
        {body}
        output[metadata[3] / 4u + at] = bitcast<u32>(value);
        at += groups.x * {}u;
    }}
}}
"#,
            shader.workgroup_x, shader.workgroup_x
        ),
    );
    let mut input = vec![0x3f01_2345; 1];
    input.extend(cases.iter().map(|(x, _)| x.to_bits()));
    input.extend([0x3f01_2345; 8]);
    let initial = words(&vec![OUTPUT_GUARD; 3 + cases.len() + 9]);
    let output = gpu.dispatch(
        &reference,
        &[(0, &words(&input))],
        &initial,
        [cases.len() as u32, 4, 0, 12, 0],
        16,
    );
    let end = 12 + cases.len() * 4;
    assert_eq!(&output[..12], &initial[..12]);
    assert_eq!(&output[end..], &initial[end..]);
    output[12..end]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&bytes| f32::from_le_bytes(bytes))
        .collect()
}

/// Accurate follows the same GPU's native exponential formula, including its
/// tails. Four ULPs allow the independent shader compiler's division/operation
/// rounding. CPU/MPFR ULP budgets are diagnostics, not the shader contract.
/// Native retains its existing absolute budget. NaNs are required only when
/// the selected record declares preservation; infinity limits stay explicit.
fn check_activation(gpu: &Gpu, shader: &Shader, keeps_nan: bool, activation: &Activation, cases: &[(f32, f32)]) {
    let Activation {
        entry,
        run,
        budget,
        native_scale,
        native_limit,
        ..
    } = *activation;
    let accurate = run(gpu, shader, cases, true);
    let native = run(gpu, shader, cases, false);
    let device_reference = native_activation_reference(gpu, shader, cases, activation.name == "silu");
    let (mut maximum, mut native_maximum, mut tails, mut dropped) = (0, 0f32, 0, 0);
    let (mut cpu_over, mut device_maximum) = (0, 0);
    for ((&(x, expected), (&actual, &native)), &device_expected) in
        cases.iter().zip(accurate.iter().zip(&native)).zip(&device_reference)
    {
        if x.is_nan() {
            assert!(
                !keeps_nan || (actual.is_nan() && native.is_nan()),
                "{entry} NaN input: {actual:?}, {native:?}"
            );
            dropped += usize::from(!actual.is_nan()) + usize::from(!native.is_nan());
        } else if x.is_infinite() {
            assert_eq!(actual.to_bits(), expected.to_bits(), "{entry} input={x:?}: {actual:?}");
            let limit = native_limit(x);
            if limit.is_nan() {
                assert!(
                    !keeps_nan || native.is_nan(),
                    "{entry} Native input={x:?}: {native:?} vs {limit:?}"
                );
                dropped += usize::from(!native.is_nan());
            } else {
                assert_eq!(
                    native.to_bits(),
                    limit.to_bits(),
                    "{entry} Native input={x:?}: {native:?}"
                );
            }
        } else {
            let error = ordered_f32(actual).abs_diff(ordered_f32(expected));
            let device_error = ordered_f32(actual).abs_diff(ordered_f32(device_expected));
            assert!(
                actual.is_finite() && device_expected.is_finite() && device_error <= 4,
                "{entry} input={x:?}: {actual:?} vs device {device_expected:?}, {device_error} ULP"
            );
            if device_expected == 0.0 {
                assert_eq!(
                    actual, 0.0,
                    "{entry}: a device zero must not receive an underflow floor"
                );
            }
            device_maximum = device_maximum.max(device_error);
            maximum = maximum.max(error);
            cpu_over += usize::from(error > budget);
            if expected.abs() < f32::MIN_POSITIVE || f64::from(x).exp() < f64::from(f32::MIN_POSITIVE) {
                tails += 1;
            } else {
                let native_error = (native - expected).abs() / native_scale(x);
                assert!(
                    native_error <= 2f32.powi(-10),
                    "{entry} Native input={x:?}: {native:?} vs {expected:?}"
                );
                native_maximum = native_maximum.max(native_error);
            }
        }
    }
    eprintln!(
        "SPIRV_ACTIVATION {entry} keeps_nan={keeps_nan} rows={} cpu_max_ulp={maximum} \
         device_max_ulp={device_maximum} cpu_over_budget={cpu_over} \
         native_max_scaled_error={native_maximum:e} tail_rows={tails} nans_dropped={dropped}",
        cases.len()
    );
}

/// The sigmoid and SiLU entries of the example, with their host references.
fn activations() -> [Activation; 2] {
    [
        Activation {
            name: "sigmoid",
            entry: "clumsy_sigmoid_f32_contiguous",
            run: |gpu, shader, cases, accurate| {
                let variant = if accurate {
                    SigmoidVariant::Accurate
                } else {
                    SigmoidVariant::Native
                };
                run_activation(gpu, shader, cases, Sigmoid::new(variant))
            },
            reference: sigmoid_reference,
            budget: 2,
            native_scale: |_| 1.,
            native_limit: sigmoid_reference,
        },
        Activation {
            name: "silu",
            entry: "clumsy_silu_f32_contiguous",
            run: |gpu, shader, cases, accurate| {
                let variant = if accurate {
                    SiluVariant::Accurate
                } else {
                    SiluVariant::Native
                };
                run_activation(gpu, shader, cases, Silu::new(variant))
            },
            reference: silu_reference,
            budget: 3,
            native_scale: |x| x.abs().max(1.),
            // Native SiLU evaluates x/(1+exp(-x)): NaN at -infinity, +infinity kept.
            native_limit: |x| if x > 0. { x } else { f32::NAN },
        },
    ]
}

/// Check an activation's `shader` on its inputs and, where
/// `CLUMSY_ACTIVATION_ORACLE_DIR` names one, on the MPFR corpus from
/// `clumsy-compute/tests/activation_reference.py`.
fn check_activation_corpus(gpu: &Gpu, shader: &Shader, keeps_nan: bool, activation: &Activation) {
    let cases = activation_inputs()
        .iter()
        .map(|&x| (x, (activation.reference)(x)))
        .collect::<Vec<_>>();
    check_activation(gpu, shader, keeps_nan, activation, &cases);
    if let Some(directory) = std::env::var_os("CLUMSY_ACTIVATION_ORACLE_DIR") {
        let cases = activation_oracle(&PathBuf::from(directory), activation.name);
        check_activation(gpu, shader, keeps_nan, activation, &cases);
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn silu_f32_wgsl_keeps_the_accurate_negative_infinity_limit() {
    let gpu = gpu();
    let [_, silu] = activations();
    let shader = gpu.artifact(silu.entry);
    check_activation_corpus(&gpu, &shader, false, &silu);
}

/// The first record of an F32 entry declares that its 32-bit floats keep the
/// sign of zero, NaNs and infinities, and the second asks a device for
/// nothing. The first reaches the driver as built and answers a NaN with a
/// NaN, following the same-device native formula. `CLUMSY_SPIRV_ADAPTER` numbers
/// the hardware Vulkan adapter; its driver must honor
/// SignedZeroInfNanPreserve for 32-bit floats, which only a provider checks.
#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn sigmoid_and_silu_f32_follow_native_shader_math() {
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_ACTIVATION native records on {}", info.name);
    for activation in activations() {
        // The SignedZeroInfNanPreserve capability and its mode at 32 bits.
        assert_eq!(
            requirements(&receipt(activation.entry)),
            [
                [serde_json::json!([4466]), serde_json::json!([[4461, 32]])],
                [serde_json::json!([]), serde_json::json!([])]
            ],
            "{}",
            activation.entry
        );
        for (record, shader) in arithmetic_records(&gpu, &info, activation.entry).iter().enumerate() {
            check_activation_corpus(&gpu, shader, record == 0, &activation);
        }
    }
}

/// Evaluate an activation entry with its Accurate (true) or Native variant.
type Run = fn(&Gpu, &Shader, &[(f32, f32)], bool) -> Vec<f32>;

/// One activation entry with its host reference and acceptance budgets.
struct Activation {
    name: &'static str,
    entry: &'static str,
    run: Run,
    reference: fn(f32) -> f32,
    budget: u32,
    native_scale: fn(f32) -> f32,
    native_limit: fn(f32) -> f32,
}

/// Host copy of the kernel's most-significant-bit-first square-and-multiply.
/// Each F32 product is correctly rounded on both sides, so the results match
/// bit for bit while the device keeps the product order. WGSL permits
/// reassociation; the order holds today because each square feeds two
/// products, and a driver that reorders it fails this exact check.
fn powi_reference(base: f32, n: u32) -> f32 {
    if n == 0 {
        return 1.;
    }
    let mut result = base;
    let mut bit = (1u32 << (31 - n.leading_zeros())) >> 1;
    while bit != 0 {
        result *= result;
        if n & bit != 0 {
            result *= base;
        }
        bit >>= 1;
    }
    result
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn powi_f32_counts_exponent_bits_on_the_device() {
    let gpu = gpu();
    let shader = gpu.artifact("clumsy_powi_f32_contiguous");
    let bases = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.75,
        1.0009766,
        -1.5,
        2.0,
        3.0,
        10.0,
        -0.1,
        1e-3,
        f32::MIN_POSITIVE,
    ];
    let cases = bases.iter().map(|&x| (x, 0.)).collect::<Vec<_>>();
    for n in [0u32, 1, 2, 3, 7, 8, 13, 31, 32, 255, 1 << 16, u32::MAX] {
        let actual = run_activation(&gpu, &shader, &cases, n);
        for (&x, &y) in bases.iter().zip(&actual) {
            let expected = powi_reference(x, n);
            // A product below the normal range follows the device's subnormal handling.
            let tail = expected != 0. && expected.abs() < f32::MIN_POSITIVE;
            assert!(
                y.to_bits() == expected.to_bits()
                    || (tail && y.abs() < f32::MIN_POSITIVE && y.is_sign_negative() == expected.is_sign_negative()),
                "powi({x:?}, {n}) = {y:?}, host {expected:?}"
            );
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn elu_f32_follows_expm1_on_the_negative_side() {
    let gpu = gpu();
    let shader = gpu.artifact("clumsy_elu_f32_contiguous");
    let inputs = activation_inputs();
    for alpha in [1.0f32, 0.25, 1.6732632] {
        let cases = inputs
            .iter()
            .map(|&x| {
                let expected = if x >= 0. || x.is_nan() {
                    x
                } else {
                    (f64::from(alpha) * f64::from(x).exp_m1()) as f32
                };
                (x, expected)
            })
            .collect::<Vec<_>>();
        let actual = run_activation(&gpu, &shader, &cases, alpha);
        let mut maximum = 0;
        for (&(x, expected), &y) in cases.iter().zip(&actual) {
            if x.is_nan() {
                assert!(y.is_nan(), "elu(NaN) = {y:?}");
            } else if x.is_subnormal() || (expected != 0. && expected.abs() < f32::MIN_POSITIVE) {
                // A subnormal input or result follows the device's subnormal
                // handling; a flushed input takes the nonnegative side.
                let error = ordered_f32(y).abs_diff(ordered_f32(expected));
                assert!(
                    y.is_sign_negative() == expected.is_sign_negative() && (y.abs() < f32::MIN_POSITIVE || error <= 4),
                    "elu({x:?}) = {y:?} vs {expected:?}"
                );
            } else if x >= 0. {
                assert_eq!(y.to_bits(), x.to_bits(), "elu({x:?}) must return its input");
            } else {
                // libm's expm1f and one alpha product; the operation is algebraic.
                let error = ordered_f32(y).abs_diff(ordered_f32(expected));
                assert!(
                    error <= 4,
                    "elu({x:?}, alpha={alpha}) = {y:?} vs {expected:?}, {error} ULP"
                );
                maximum = maximum.max(error);
            }
        }
        eprintln!("SPIRV_ELU alpha={alpha} rows={} max_ulp={maximum}", cases.len());
    }
}

/// Host F64 erfc: a continued fraction, accurate to about 1e-13 for x > 2.5.
fn erfc_tail(x: f64) -> f64 {
    let mut fraction = x;
    for k in (1..=80).rev() {
        fraction = x + f64::from(k) / 2. / fraction;
    }
    (-x * x).exp() / core::f64::consts::PI.sqrt() / fraction
}

/// Host F64 erf from its Taylor series up to 2.5 and the tail beyond.
fn erf_reference(x: f64) -> f64 {
    if x.abs() > 2.5 {
        return x.signum() * (1. - erfc_tail(x.abs()));
    }
    let (mut term, mut sum) = (x, x);
    for n in 1..120 {
        term *= -x * x / f64::from(n);
        sum += term / f64::from(2 * n + 1);
    }
    sum * 2. / core::f64::consts::PI.sqrt()
}

/// Host F64 erfc, keeping the tail's relative accuracy.
fn erfc_reference(x: f64) -> f64 {
    if x > 2.5 { erfc_tail(x) } else { 1. - erf_reference(x) }
}

/// Check `cases` within `budget` ULPs. NaN must stay NaN; subnormal inputs and
/// nonzero results below the normal range follow the device's subnormal
/// handling with the expected sign.
fn check_unary(entry: &str, cases: &[(f32, f32)], actual: &[f32], budget: u32) -> u32 {
    let mut maximum = 0;
    for (&(x, expected), &y) in cases.iter().zip(actual) {
        let error = ordered_f32(y).abs_diff(ordered_f32(expected));
        if x.is_nan() {
            assert!(y.is_nan(), "{entry}(NaN) = {y:?}");
        } else if x.is_subnormal() || (expected != 0. && expected.abs() < f32::MIN_POSITIVE) {
            assert!(
                y.is_sign_negative() == expected.is_sign_negative() && (y.abs() < f32::MIN_POSITIVE || error <= budget),
                "{entry}({x:?}) = {y:?} vs {expected:?} in the subnormal tail"
            );
        } else {
            assert!(error <= budget, "{entry}({x:?}) = {y:?} vs {expected:?}, {error} ULP");
            maximum = maximum.max(error);
        }
    }
    maximum
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn erf_and_normcdf_f32_follow_the_libm_port_on_the_device() {
    let gpu = gpu();
    let inputs = activation_inputs();
    let erf = inputs
        .iter()
        .map(|&x| (x, erf_reference(f64::from(x)) as f32))
        .collect::<Vec<_>>();
    // NormCdf rounds its scaled argument to F32 first, as the kernel does.
    let normcdf = inputs
        .iter()
        .map(|&x| {
            let z = -x * core::f32::consts::FRAC_1_SQRT_2;
            (x, (0.5 * erfc_reference(f64::from(z))) as f32)
        })
        .collect::<Vec<_>>();
    for (entry, cases) in [
        ("clumsy_erf_f32_contiguous", erf),
        ("clumsy_normcdf_f32_contiguous", normcdf),
    ] {
        let shader = gpu.artifact(entry);
        let actual = run_activation(&gpu, &shader, &cases, ());
        let maximum = check_unary(entry, &cases, &actual, 4);
        eprintln!("SPIRV_UNARY {entry} rows={} max_ulp={maximum}", cases.len());
    }
}

/// F64 activations retain the shared CPU formula. These normal inputs and
/// special values exercise sign-dependent range reduction without imposing
/// a new device denormal arithmetic requirement.
#[test]
#[ignore = "requires qualified Vulkan F64/SZN64/RTE64 and prebuilt F64 ELU/Tanh artifacts"]
fn double_elu_and_tanh_preserve_the_shared_formula() {
    use clumsy_compute::ops::{
        Elu,
        UnaryOp,
    };
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    let values = [
        -100.0_f64,
        -20.0,
        -8.0,
        -2.0,
        -1.0,
        -0.4,
        -1e-12,
        -0.0,
        0.0,
        1e-12,
        0.4,
        1.0,
        2.0,
        8.0,
        20.0,
        1e12,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::NAN,
    ];
    macro_rules! check {
        ($entry:literal, $stride:expr, $parameter:expr, $operation:expr) => {{
            let parameter = $parameter;
            let operation = $operation(parameter);
            for shader in numeric_conversion_records(&gpu, $entry) {
                for len in LENGTHS.map(|v| v as usize) {
                    let mut input = vec![0x63; 8 + len * $stride * 8 + 8];
                    let initial = vec![0x5a; 16 + len * 8 + 16];
                    for i in 0..len {
                        input[8 + i * $stride * 8..16 + i * $stride * 8]
                            .copy_from_slice(&values[i % values.len()].to_le_bytes());
                    }
                    let mut packet = UnaryArgs::<f64, _>::new(at(8), at_mut(16), len, parameter);
                    if $stride != 1 {
                        packet = packet.with_inline(Axes::<4>::inline(&[len as u32], [&[$stride]], Dividers::None));
                    }
                    for groups in GROUP_COUNTS {
                        let actual = gpu.dispatch_packet(&shader, &packet, &[&input, &initial], 1, groups);
                        assert_eq!(&actual[..16], &initial[..16]);
                        assert_eq!(&actual[16 + len * 8..], &initial[16 + len * 8..]);
                        for i in 0..len {
                            let x = values[i % values.len()];
                            let got = f64::from_le_bytes(actual[16 + i * 8..24 + i * 8].try_into().unwrap());
                            let expected: f64 = operation.scalar(x);
                            if expected.is_nan() {
                                assert!(got.is_nan(), "{} x={x:?}", $entry);
                            } else {
                                assert_eq!(
                                    got.to_bits(),
                                    expected.to_bits(),
                                    "{} x={x:?} len={len} groups={groups}",
                                    $entry
                                );
                            }
                        }
                    }
                }
            }
        }};
    }
    check!("clumsy_elu_f64_contiguous", 1, 1.5_f64, Elu);
    check!("clumsy_elu_f64_strided", 3, 1.5_f64, Elu);
    check!(
        "clumsy_tanh_f64_contiguous",
        1,
        Tanh::new(TanhVariant::Accurate),
        core::convert::identity
    );
    check!(
        "clumsy_tanh_f64_strided",
        3,
        Tanh::new(TanhVariant::Accurate),
        core::convert::identity
    );
    check!(
        "clumsy_tanh_f64_contiguous",
        1,
        Tanh::new(TanhVariant::Native),
        core::convert::identity
    );
    check!(
        "clumsy_tanh_f64_strided",
        3,
        Tanh::new(TanhVariant::Native),
        core::convert::identity
    );
}

/// PowF's exponent-0.5 path contains the nested high products. Positive
/// normal inputs keep this qualification independent of denormal support.
#[test]
#[ignore = "requires qualified Vulkan F64/SZN64/RTE64 and prebuilt F64 PowF artifacts"]
fn double_powf_square_root_path_matches_cpu() {
    use clumsy_compute::ops::{
        UPowf,
        UnaryOp,
    };
    let (info, gpu) = passthrough();
    eprintln!("SPIRV_NATIVE_ADAPTER {info:?}");
    let values = [
        0.0_f64,
        -0.0,
        f64::MIN_POSITIVE,
        1e-100,
        0.000001,
        0.25,
        0.5,
        0.5_f64.next_up(),
        1.0,
        1.0_f64.next_up(),
        2.0,
        3.0,
        4.0,
        17.0,
        1e30,
        f64::MAX,
        f64::INFINITY,
        -1.0,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for (entry, stride) in [("clumsy_powf_f64_contiguous", 1_usize), ("clumsy_powf_f64_strided", 3)] {
        for shader in numeric_conversion_records(&gpu, entry) {
            for len in LENGTHS.map(|v| v as usize) {
                let mut input = vec![0x63; 8 + len * stride * 8 + 8];
                let initial = vec![0x5a; 16 + len * 8 + 16];
                for i in 0..len {
                    input[8 + i * stride * 8..16 + i * stride * 8]
                        .copy_from_slice(&values[i % values.len()].to_le_bytes());
                }
                let mut packet = UnaryArgs::<f64, _>::new(at(8), at_mut(16), len, 0.5_f64);
                if stride != 1 {
                    packet = packet.with_inline(Axes::<4>::inline(&[len as u32], [&[stride as u32]], Dividers::None));
                }
                for groups in GROUP_COUNTS {
                    let actual = gpu.dispatch_packet(&shader, &packet, &[&input, &initial], 1, groups);
                    assert_eq!(&actual[..16], &initial[..16]);
                    assert_eq!(&actual[16 + len * 8..], &initial[16 + len * 8..]);
                    for i in 0..len {
                        let x = values[i % values.len()];
                        let got = f64::from_le_bytes(actual[16 + i * 8..24 + i * 8].try_into().unwrap());
                        let expected: f64 = UPowf(0.5_f64).scalar(x);
                        if expected.is_nan() {
                            assert!(got.is_nan(), "{entry} x={x:?}");
                        } else {
                            assert_eq!(
                                got.to_bits(),
                                expected.to_bits(),
                                "{entry} x={x:?} len={len} groups={groups}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Wide stride metadata reaches the same orientation decisions as scalar
/// comparisons. Quarter-valued operands keep every product and sum exact;
/// the final BF16 rounding and every output guard are compared bit for bit.
#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn matmul_bf16_wide_strides_match_in_both_records() {
    use clumsy_compute::{
        BF16,
        memory::Global,
    };
    use clumsy_kernels_nn::arguments::WideMatmulArgs;
    let entry = "clumsy_matmul_bf16_f32_bt";
    let records = receipt(entry)["records"].as_array().unwrap().len();
    assert_eq!(records, 2);
    let (info, gpu) = passthrough();
    let value = |seed: usize| ((seed * 7 + 3) % 33) as f32 * 0.25 - 4.;
    let halves = |values: &[u16]| padded(values.iter().flat_map(|v| v.to_le_bytes()).collect(), 0x5a);
    for record in 0..records {
        // SAFETY: qualification uses an adapter that honors the native F32 mode.
        let shader = unsafe { gpu.record(entry, record) };
        assert_eq!(shader.workgroup_x, 256);
        for (m, n, k, transposed, pad) in [
            (64_usize, 128_usize, 16_usize, false, 0_usize),
            (64, 128, 16, true, 0),
            (70, 131, 37, true, 0),
            (6, 10, 13, false, 3),
            (4, 6, 0, false, 0),
        ] {
            let lhs_row = k + pad;
            let lhs: Vec<_> = (0..m * lhs_row).map(|at| value(at * 3 + 1)).collect();
            let rhs: Vec<_> = (0..k * n).map(|at| value(at * 5 + 2)).collect();
            let input = |values: &[f32], front: usize| {
                let mut bits = vec![0x5a5a; front];
                bits.extend(values.iter().map(|&v| BF16::from_f32(v).to_bits()));
                halves(&bits)
            };
            let guard = 0x7e57;
            let initial = halves(&vec![guard; 2 + m * n + 5]);
            let mut expected = vec![guard; 2 + m * n + 5];
            for r in 0..m {
                for c in 0..n {
                    let sum = (0..k).fold(0_f32, |sum, p| {
                        let b = if transposed { rhs[c * k + p] } else { rhs[p * n + c] };
                        lhs[r * lhs_row + p].mul_add(b, sum)
                    });
                    expected[2 + r * n + c] = BF16::from_f32(sum).to_bits();
                }
            }
            let expected = halves(&expected);
            let packet = WideMatmulArgs::<BF16> {
                lhs: Global::new(at(4)),
                rhs: Global::new(at(8)),
                output: Global::new_mut(at_mut(4)),
                len: (m * n) as u64,
                m: m as u64,
                n: n as u64,
                k: k as u64,
                lhs_strides: [lhs_row as u64, 1],
                rhs_strides: if transposed { [1, k as u64] } else { [n as u64, 1] },
                axes: Global::new(at(0)),
                batch_rank: 0,
            };
            for groups in [1, 3] {
                let actual = gpu.dispatch_packet(
                    &shader,
                    &packet,
                    &[&input(&lhs, 2), &input(&rhs, 4), &initial, &[0; 8]],
                    2,
                    groups,
                );
                let wrong = actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
                eprintln!(
                    "SPIRV_WIDE_STRIDES {} record={record} m={m} n={n} k={k} \
                     transposed={transposed} pad={pad} groups={groups} wrong_bytes={wrong}",
                    info.name,
                );
                assert_eq!(actual.len(), expected.len());
                assert_eq!(wrong, 0);
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and prebuilt F32 GEMM shaders"]
fn gemm_contracts_preserve_tiles_stages_and_idle_workgroups() {
    qualify_gemm_contract_cases(&[
        "clumsy_gemm_alu_direct_a_s1_f32",
        "clumsy_gemm_alu_direct_a_bt_f32",
        "clumsy_gemm_simt_frag4_64_f32",
    ]);
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and prebuilt shared64 GEMM shaders"]
fn gemm_shared64_preserves_edges_batches_and_empty_work() {
    qualify_gemm_contract_cases(&["clumsy_gemm_alu_shared64_fma_f32"]);
}

#[test]
#[ignore = "requires a Vulkan hardware adapter and the prebuilt K8 overlap GEMM"]
fn gemm_overlap_shader_panels_preserve_complete_tiles_and_slot_reuse() {
    qualify_gemm_contract_cases(&["clumsy_gemm_alu_direct_a_overlap2_f32"]);
}

#[test]
#[ignore = "requires Vulkan Float64 and the prebuilt K8 F64 GEMM"]
fn gemm_f64_shader_panels_preserve_edges_and_fused_order() {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_nn::arguments::WideMatmulArgs;
    let (_, gpu) = passthrough();
    let encode = |values: &[f64]| {
        values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect::<Vec<_>>()
    };
    for shader in numeric_conversion_records(&gpu, "clumsy_matmul_f64_f64") {
        assert_eq!(shader.workgroup_x, 256);
        for (m, n, k) in [
            (64, 128, 4),
            (64, 128, 7),
            (64, 128, 8),
            (65, 131, 9),
            (65, 132, 16),
            (65, 132, 17),
            (65, 132, 24),
        ] {
            for bt in [false, true] {
                let mut a = vec![73_f64; 2 + m * k + 2];
                let mut b = vec![79_f64; 4 + k * n + 2];
                for row in 0..m {
                    for p in 0..k {
                        a[2 + row * k + p] = if row == 0 {
                            match p {
                                0 => -1.,
                                1 => 1. + f64::EPSILON,
                                _ => 0.,
                            }
                        } else {
                            ((row * 7 + p * 3) % 17) as f64 * 0.125 - 1.
                        };
                    }
                }
                for p in 0..k {
                    for col in 0..n {
                        b[4 + if bt { col * k + p } else { p * n + col }] = match p {
                            0 => 1.,
                            1 => 1. - f64::EPSILON,
                            _ => ((p * 5 + col * 11) % 13) as f64 * 0.125 - 0.75,
                        };
                    }
                }
                let initial = vec![83_f64; 2 + m * n + 2];
                let mut expected = initial.clone();
                for row in 0..m {
                    for col in 0..n {
                        expected[2 + row * n + col] = (0..k).fold(0_f64, |sum, p| {
                            a[2 + row * k + p].mul_add(b[4 + if bt { col * k + p } else { p * n + col }], sum)
                        });
                    }
                }
                assert_eq!(expected[2].to_bits(), (-f64::EPSILON * f64::EPSILON).to_bits());
                let packet = WideMatmulArgs::<f64> {
                    lhs: Global::new(at(16)),
                    rhs: Global::new(at(32)),
                    output: Global::new_mut(at_mut(16)),
                    len: (m * n) as u64,
                    m: m as u64,
                    n: n as u64,
                    k: k as u64,
                    lhs_strides: [k as u64, 1],
                    rhs_strides: if bt { [1, k as u64] } else { [n as u64, 1] },
                    axes: Global::new(at(0)),
                    batch_rank: 0,
                };
                for groups in [1, 3] {
                    let actual = gpu.dispatch_packet(
                        &shader,
                        &packet,
                        &[&encode(&a), &encode(&b), &encode(&initial), &[0; 8]],
                        2,
                        groups,
                    );
                    assert_eq!(actual, encode(&expected), "m={m} n={n} k={k} bt={bt} groups={groups}");
                }
            }
        }
    }
}

fn qualify_gemm_contract_cases(entries: &[&str]) {
    use clumsy_compute::memory::Global;
    use clumsy_kernels_nn::arguments::WideMatmulArgs;

    let (info, gpu) = passthrough();
    let value = |index: usize| ((index * 7 + 3) % 33) as f32 * 0.25 - 4.;
    let input = |values: &[f32]| {
        let mut bits = vec![OUTPUT_GUARD; 4];
        bits.extend(values.iter().map(|v| v.to_bits()));
        bits.extend([OUTPUT_GUARD; 4]);
        words(&bits)
    };
    let mut dispatches = 0;
    for &entry in entries {
        let cases: &[(usize, usize, usize, bool, usize)] = match entry {
            "clumsy_gemm_alu_direct_a_s1_f32" | "clumsy_gemm_alu_direct_a_overlap2_f32" => &[
                (64, 128, 16, false, 1),
                (64, 128, 48, false, 1),
                (128, 256, 32, false, 1),
                (64, 256, 16, false, 1),
            ],
            "clumsy_gemm_alu_direct_a_bt_f32" => &[
                (64, 128, 16, true, 1),
                (64, 128, 48, true, 1),
                (128, 256, 32, true, 1),
                (64, 256, 16, true, 1),
            ],
            "clumsy_gemm_simt_frag4_64_f32" => &[
                (64, 64, 8, false, 1),
                (64, 64, 16, false, 1),
                (128, 128, 24, false, 1),
                (64, 128, 8, false, 1),
            ],
            _ => &[
                (4, 7, 1, false, 1),
                (4, 7, 31, false, 1),
                (4, 7, 32, false, 1),
                (67, 65, 33, false, 1),
                (67, 65, 33, true, 1),
                (67, 65, 33, false, 2),
                (4, 7, 0, false, 1),
                (0, 7, 13, false, 1),
            ],
        };
        for shader in arithmetic_records(&gpu, &info, entry) {
            assert_eq!(shader.workgroup_x, 256);
            for &(m, n, k, transposed, batches) in cases {
                let left_stride = m * k + 4;
                let lhs = (0..batches * left_stride).map(|i| value(i * 3 + 1)).collect::<Vec<_>>();
                let rhs = (0..k * n).map(|i| value(i * 5 + 2)).collect::<Vec<_>>();
                let initial = words(&vec![OUTPUT_GUARD; 4 + batches * m * n + 4]);
                let mut expected = initial.clone();
                for batch in 0..batches {
                    for row in 0..m {
                        for column in 0..n {
                            // Quarter-valued factors keep each product and the
                            // ordered F32 accumulation exact in these small panels.
                            let sum = (0..k).fold(0_f32, |sum, p| {
                                let b = if transposed {
                                    rhs[column * k + p]
                                } else {
                                    rhs[p * n + column]
                                };
                                lhs[batch * left_stride + row * k + p].mul_add(b, sum)
                            });
                            let offset = 16 + ((batch * m + row) * n + column) * 4;
                            expected[offset..][..4].copy_from_slice(&sum.to_bits().to_le_bytes());
                        }
                    }
                }
                // The batched shared worker has gapped A matrices and a
                // broadcast B. Other entries keep their rank-zero tile contract.
                let axes = [batches as u64, left_stride as u64, 0]
                    .into_iter()
                    .flat_map(u64::to_le_bytes)
                    .collect::<Vec<_>>();
                let packet = WideMatmulArgs::<f32> {
                    lhs: Global::new(at(16)),
                    rhs: Global::new(at(16)),
                    output: Global::new_mut(at_mut(16)),
                    len: (batches * m * n) as u64,
                    m: m as u64,
                    n: n as u64,
                    k: k as u64,
                    lhs_strides: [k as u64, 1],
                    rhs_strides: if transposed { [1, k as u64] } else { [n as u64, 1] },
                    axes: Global::new(at(0)),
                    batch_rank: u64::from(batches > 1),
                };
                for groups in [1, 3] {
                    let actual = gpu.dispatch_packet(
                        &shader,
                        &packet,
                        &[&input(&lhs), &input(&rhs), &initial, &axes],
                        2,
                        groups,
                    );
                    assert_eq!(
                        actual, expected,
                        "{entry} m={m} n={n} k={k} bt={transposed} batches={batches} groups={groups}"
                    );
                    dispatches += 1;
                }
            }
        }
    }
    eprintln!("SPIRV_GEMM_CONTRACT_CASES {} dispatches={dispatches}", info.name);
}

/// The BF16 matrix product with an inline packet against the host: products
/// and sums of quarter-valued operands are exact in F32, so the staged tile
/// and the reference worker match bit for bit whatever a device does with a
/// fused multiply-add, and the one rounding left is the store to BF16. The
/// whole output buffer is compared, guards included. Batches follow the
/// single products, through the reference worker and the packet's inline axes.
#[test]
#[ignore = "requires a Vulkan hardware adapter and CLUMSY_SPIRV_ARTIFACT_DIR"]
fn matmul_bf16_inline_matches_a_scalar_product_in_both_records() {
    use clumsy_compute::{
        BF16,
        memory::Global,
    };
    use clumsy_kernels_nn::arguments::{
        BatchAxes,
        InlineMatmulArgs,
        MatrixStrides,
    };
    const WORKERS: u32 = 256;
    const TILE: [usize; 2] = [64, 128];
    let entry = "clumsy_matmul_bf16_f32_inline";
    // Int64 is opt-in; both policies preserve the independent native F32 mode.
    let receipt = receipt(entry);
    let preferred = match receipt["int64"].as_str().expect("artifact Int64 policy") {
        "software" => serde_json::json!([4466]),
        "native" => serde_json::json!([11, 4466]),
        other => panic!("unknown Int64 policy {other}"),
    };
    assert_eq!(
        requirements(&receipt),
        [
            [preferred, serde_json::json!([[4461, 32]])],
            [serde_json::json!([]), serde_json::json!([])]
        ]
    );
    let (info, gpu) = passthrough();
    let halves = |values: &[u16], front: usize| {
        let mut bytes = vec![0x5a; front];
        bytes.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        padded(bytes, 0x5a)
    };
    let value = |seed: usize| ((seed * 7 + 3) % 33) as f32 * 0.25 - 4.;
    let bits = |values: &[f32]| {
        values
            .iter()
            .map(|&v| BF16::from_f32(v).to_bits())
            .collect::<Vec<u16>>()
    };
    // m, n, k, whether the right operand is stored as [n, k], and elements
    // between the left operand's rows. The first five take the tile: one
    // exact tile, edges in every direction, a fragment of one tile, several
    // tiles and panels, and a contraction shorter than a panel. The next
    // three take it with a transposed right operand, which needs an output
    // of at least one tile: an exact tile, edges with a contraction no group
    // of four divides, and several tiles and panels. The last four take the
    // reference worker: a transposed operand under a smaller output, one a
    // row short of a tile, padded rows and an empty contraction, which writes
    // zeros and reads nothing.
    let cases = [
        (64usize, 128usize, 16usize, false, 0usize),
        (70, 131, 37, false, 0),
        (3, 5, 7, false, 0),
        (129, 257, 64, false, 0),
        (65, 1, 3, false, 0),
        (64, 128, 16, true, 0),
        (70, 131, 37, true, 0),
        (129, 257, 64, true, 0),
        (5, 9, 11, true, 0),
        (63, 128, 16, true, 0),
        (6, 10, 13, false, 3),
        (4, 6, 0, false, 0),
    ];
    for record in 0..2 {
        // SAFETY: the test's adapter is one whose driver honors the first record's mode.
        let shader = unsafe { gpu.record(entry, record) };
        assert_eq!(shader.workgroup_x, WORKERS);
        for (m, n, k, transposed, pad) in cases {
            let lhs_row = k + pad;
            let lhs: Vec<f32> = (0..m * lhs_row).map(|at| value(at * 3 + 1)).collect();
            let rhs: Vec<f32> = (0..k * n).map(|at| value(at * 5 + 2)).collect();
            let rhs_at = |p: usize, c: usize| if transposed { rhs[c * k + p] } else { rhs[p * n + c] };
            let guard = 0x7e57u16;
            let mut expected = vec![guard; 2 + m * n + 5];
            for r in 0..m {
                for c in 0..n {
                    let sum = (0..k).fold(0f32, |sum, p| lhs[r * lhs_row + p].mul_add(rhs_at(p, c), sum));
                    expected[2 + r * n + c] = BF16::from_f32(sum).to_bits();
                }
            }
            let initial = halves(&vec![guard; expected.len()], 0);
            let expected = halves(&expected, 0);
            let packet = InlineMatmulArgs::<BF16> {
                lhs: Global::new(at(4)),
                rhs: Global::new(at(8)),
                output: Global::new_mut(at_mut(4)),
                m: m as u32,
                n: n as u32,
                k: k as u32,
                lhs_strides: MatrixStrides {
                    row: lhs_row as u32,
                    column: 1,
                },
                rhs_strides: if transposed {
                    MatrixStrides {
                        row: 1,
                        column: k as u32,
                    }
                } else {
                    MatrixStrides {
                        row: n as u32,
                        column: 1,
                    }
                },
                batches: 1,
                batch_axes: BatchAxes::flat(),
            };
            let tiled = packet.tiled();
            let whole = m >= TILE[0] && n >= TILE[1];
            assert_eq!(tiled, pad == 0 && k != 0 && (!transposed || whole), "m={m} n={n} k={k}");
            assert_eq!(packet.transposed(), tiled && transposed, "m={m} n={n} k={k}");
            let invocations = clumsy_kernels_nn::matmul::alu::admit_inline(&packet).expect("an admitted product");
            let all = if tiled {
                m.div_ceil(TILE[0]) * n.div_ceil(TILE[1]) * WORKERS as usize
            } else {
                m * n
            };
            assert_eq!(invocations, all as u64, "m={m} n={n} k={k}");
            // One workgroup, which strides over all the work, a count that
            // divides nothing evenly, and the grid the admission asks for.
            for groups in [1, 3, invocations.div_ceil(u64::from(WORKERS)) as u32] {
                let actual = gpu.dispatch_packet(
                    &shader,
                    &packet,
                    &[&halves(&bits(&lhs), 4), &halves(&bits(&rhs), 8), &initial],
                    2,
                    groups,
                );
                let wrong = actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
                eprintln!(
                    "SPIRV_MATMUL {} record={record} m={m} n={n} k={k} tiled={tiled} groups={groups} \
                     wrong_bytes={wrong}/{}",
                    info.name,
                    expected.len()
                );
                assert_eq!(actual.len(), expected.len());
                assert_eq!(wrong, 0, "m={m} n={n} k={k} groups={groups} record={record}");
            }
        }
        // Batch dimensions with each operand's strides over them: a batch in
        // both operands, one that shares the right matrix, one that shares
        // the left, and two axes of which each operand follows one.
        let (m, n, k) = (3usize, 5usize, 4usize);
        for (dims, left, right) in [
            (&[4u32][..], &[12u32][..], &[20u32][..]),
            (&[2, 3][..], &[36, 12][..], &[0, 0][..]),
            (&[3][..], &[0][..], &[20][..]),
            (&[2, 3][..], &[12, 0][..], &[0, 20][..]),
        ] {
            let batches = dims.iter().product::<u32>() as usize;
            let reach = |strides: &[u32]| {
                dims.iter()
                    .zip(strides)
                    .map(|(dim, stride)| (dim - 1) * stride)
                    .sum::<u32>() as usize
            };
            let lhs: Vec<f32> = (0..reach(left) + m * k).map(|at| value(at * 3 + 1)).collect();
            let rhs: Vec<f32> = (0..reach(right) + k * n).map(|at| value(at * 5 + 2)).collect();
            let guard = 0x7e57u16;
            let mut expected = vec![guard; 2 + batches * m * n + 5];
            for batch in 0..batches {
                // The batch's coordinates, last axis fastest.
                let (mut rest, mut a, mut b) = (batch, 0, 0);
                for axis in (0..dims.len()).rev() {
                    let coordinate = rest % dims[axis] as usize;
                    rest /= dims[axis] as usize;
                    a += coordinate * left[axis] as usize;
                    b += coordinate * right[axis] as usize;
                }
                for r in 0..m {
                    for c in 0..n {
                        let sum = (0..k).fold(0f32, |sum, p| lhs[a + r * k + p].mul_add(rhs[b + p * n + c], sum));
                        expected[2 + (batch * m + r) * n + c] = BF16::from_f32(sum).to_bits();
                    }
                }
            }
            let initial = halves(&vec![guard; expected.len()], 0);
            let expected = halves(&expected, 0);
            let packet = InlineMatmulArgs::<BF16> {
                lhs: Global::new(at(4)),
                rhs: Global::new(at(8)),
                output: Global::new_mut(at_mut(4)),
                m: m as u32,
                n: n as u32,
                k: k as u32,
                lhs_strides: MatrixStrides {
                    row: k as u32,
                    column: 1,
                },
                rhs_strides: MatrixStrides {
                    row: n as u32,
                    column: 1,
                },
                batches: batches as u32,
                batch_axes: BatchAxes::inline(dims, [left, right], Dividers::None),
            };
            assert!(!packet.tiled(), "{dims:?}");
            let invocations = clumsy_kernels_nn::matmul::alu::admit_inline(&packet).expect("an admitted batch");
            assert_eq!(invocations, (batches * m * n) as u64, "{dims:?}");
            for groups in [1, 3, invocations.div_ceil(u64::from(WORKERS)) as u32] {
                let actual = gpu.dispatch_packet(
                    &shader,
                    &packet,
                    &[&halves(&bits(&lhs), 4), &halves(&bits(&rhs), 8), &initial],
                    2,
                    groups,
                );
                let wrong = actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
                eprintln!(
                    "SPIRV_MATMUL {} record={record} batch={dims:?} lhs={left:?} rhs={right:?} groups={groups} \
                     wrong_bytes={wrong}/{}",
                    info.name,
                    expected.len()
                );
                assert_eq!(actual.len(), expected.len());
                assert_eq!(wrong, 0, "batch={dims:?} groups={groups} record={record}");
            }
        }
    }
}
