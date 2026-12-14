//! Entry/wrapper equivalence against an explicitly supplied NN image.
//!
//! Capture once before an entry refactor, then compare its plans and initialized
//! buffer bytes on the same backend. The snapshot never reads packet padding.
#![cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]

use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::{
    BF16,
    F16,
    TypedKernel,
    launch::{
        KernelResources,
        LaunchDecision,
        LaunchError,
    },
    memory::Global,
};
use clumsy_gpu_driver::{
    Device,
    Stream,
};
use clumsy_kernels::{
    Image,
    Modules,
    NN,
    NativeLoader,
    Target,
};
use clumsy_kernels_nn::paged::{
    flash::{
        self,
        Element,
        FlashArgs,
    },
    q8,
    turboquant,
};
use std::{
    collections::BTreeSet,
    fs,
    io::Write,
    path::{
        Path,
        PathBuf,
    },
    rc::Rc,
};

const GUARD: usize = 16;
const OUTPUT: usize = 5;
const PARTIAL: usize = 6;
const LSE: usize = 7;
const BUFFER_NAMES: [&str; 12] = [
    "query",
    "key",
    "value",
    "tables",
    "tiles",
    "output",
    "partial",
    "lse",
    "key_norm",
    "value_norm",
    "key_centroids",
    "value_centroids",
];
const PAIRS: [(usize, usize); 10] = [
    (32, 128),
    (32, 256),
    (64, 64),
    (64, 128),
    (64, 256),
    (128, 64),
    (128, 128),
    (256, 32),
    (256, 64),
    (512, 16),
];

trait Sample: Copy + 'static {
    fn bytes(values: impl Iterator<Item = f32>) -> Vec<u8>;
    fn finite(bytes: &[u8]) -> bool;
}
impl Sample for f32 {
    fn bytes(values: impl Iterator<Item = f32>) -> Vec<u8> {
        values.flat_map(f32::to_ne_bytes).collect()
    }
    fn finite(bytes: &[u8]) -> bool {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .all(|v| f32::from_ne_bytes(*v).is_finite())
    }
}
impl Sample for BF16 {
    fn bytes(values: impl Iterator<Item = f32>) -> Vec<u8> {
        values.flat_map(|v| BF16::from_f32(v).to_bits().to_ne_bytes()).collect()
    }
    fn finite(bytes: &[u8]) -> bool {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .all(|v| BF16::from_bits(u16::from_ne_bytes(*v)).to_f32().is_finite())
    }
}

fn guarded(bytes: Vec<u8>) -> Vec<u8> {
    let mut result = vec![0xa5; GUARD];
    result.extend(bytes);
    result.extend([0xa5; GUARD]);
    result
}

// The representations are constructed directly under their raw staging
// contracts; this check does not run unrelated append/encoding kernels.
trait TestSource: flash::Source {
    fn buffers(dim: usize, n: usize, slots: usize) -> [Vec<u8>; 6];
    fn bind(part: usize, addresses: &[usize; 12]) -> Self;
}
fn slot(logical: usize, slots: usize) -> usize {
    (slots / 16 - 1 - logical / 16) * 16 + logical % 16
}
impl TestSource for Global<BF16> {
    fn buffers(dim: usize, n: usize, slots: usize) -> [Vec<u8>; 6] {
        let mut result: [Vec<u8>; 6] = core::array::from_fn(|_| Vec::new());
        for (part, bytes) in result[..2].iter_mut().enumerate() {
            let mut values = vec![0.; slots * dim];
            for p in 0..slots {
                for d in 0..dim {
                    values[slot(p, slots) * dim + d] = if part == 0 {
                        ((11 * p + 5 * d) % 29) as f32 / 16. - 14. / 16. + (p / n) as f32 / 4.
                    } else {
                        ((7 * p + 3 * d) % 31) as f32 / 8. - 15. / 8.
                    };
                }
            }
            *bytes = BF16::bytes(values.into_iter());
        }
        result
    }
    fn bind(part: usize, addresses: &[usize; 12]) -> Self {
        Global::new(addresses[1 + part] as *const BF16)
    }
}
impl TestSource for turboquant::Source {
    fn buffers(dim: usize, _: usize, slots: usize) -> [Vec<u8>; 6] {
        let mut result: [Vec<u8>; 6] = core::array::from_fn(|_| Vec::new());
        let stride = (dim * 3).div_ceil(8);
        for part in 0..2 {
            let mut codes = vec![0u8; slots * stride];
            let mut norms = vec![0.; slots];
            for p in 0..slots {
                let physical = slot(p, slots);
                norms[physical] = if p == 0 { 0. } else { (p % 7 + 1) as f32 / 8. };
                for d in 0..dim {
                    let code = ((3 * p + 5 * d + part) % 8) as u16;
                    let bit = d * 3;
                    let at = physical * stride + bit / 8;
                    let packed = code << (bit % 8);
                    codes[at] |= packed as u8;
                    if bit % 8 > 5 {
                        codes[at + 1] |= (packed >> 8) as u8;
                    }
                }
            }
            result[part] = codes;
            result[2 + part] = f32::bytes(norms.into_iter());
            result[4 + part] = f32::bytes((0..8).map(|i| (2 * i) as f32 / 8. - 7. / 8. + part as f32 / 16.));
        }
        result
    }
    fn bind(part: usize, addresses: &[usize; 12]) -> Self {
        Self {
            codes: Global::new(addresses[1 + part] as *const u8),
            norms: Global::new(addresses[8 + part] as *const f32),
            centroids: Global::new(addresses[10 + part] as *const f32),
            bits: 3,
        }
    }
}
impl TestSource for q8::Source {
    fn buffers(dim: usize, _: usize, slots: usize) -> [Vec<u8>; 6] {
        let mut result: [Vec<u8>; 6] = core::array::from_fn(|_| Vec::new());
        let groups = dim.div_ceil(32);
        for (part, bytes) in result[..2].iter_mut().enumerate() {
            *bytes = vec![0; slots * groups * 34];
            for p in 0..slots {
                for group in 0..groups {
                    let at = (slot(p, slots) * groups + group) * 34;
                    let scale = (1 + (p + group + part) % 3) as f32 / 16.;
                    bytes[at..at + 2].copy_from_slice(&F16::from_f32(scale).to_bits().to_le_bytes());
                    for d in 0..32 {
                        let col = group * 32 + d;
                        let code = if col < dim {
                            ((7 * p + 3 * col + part) % 31) as i8 - 15
                        } else {
                            0
                        };
                        bytes[at + 2 + d] = code as u8;
                    }
                }
            }
        }
        result
    }
    fn bind(part: usize, addresses: &[usize; 12]) -> Self {
        Self {
            blocks: Global::new(addresses[1 + part] as *const u8),
        }
    }
}

#[derive(Clone, Copy)]
struct Shape {
    compiled_dim: usize,
    dim: usize,
    n: usize,
    masked: bool,
    grouped: bool,
    heads: usize,
    tokens: usize,
}
impl Shape {
    fn main(dim: usize, n: usize, masked: bool) -> Self {
        Self {
            compiled_dim: dim,
            dim,
            n,
            masked,
            grouped: false,
            heads: 2,
            tokens: 3,
        }
    }
    fn rows(self) -> usize {
        self.tokens * self.heads
    }
    fn len(self) -> usize {
        2 * self.n + 1
    }
    fn tiles(self) -> Vec<u32> {
        let first_key = if self.masked { 5 } else { 0 };
        if self.grouped {
            vec![0, 1, 0, (2 * self.n) as u32, first_key, self.len() as u32]
        } else {
            vec![
                0,
                1,
                0,
                0,
                first_key,
                self.len() as u32,
                1,
                2,
                0,
                (2 * self.n - 1) as u32,
                first_key,
                self.len() as u32,
            ]
        }
    }
    fn shared(self) -> usize {
        (flash::tile_rows(self.compiled_dim) + 2 * self.n) * self.compiled_dim * 2
    }
    fn packet<T, S: TestSource>(self, addresses: &[usize; 12], splits: usize, empty: bool) -> FlashArgs<T, S> {
        FlashArgs {
            query: Global::new(addresses[0] as *const T),
            key: S::bind(0, addresses),
            value: S::bind(1, addresses),
            tables: Global::new(addresses[3] as *const u32),
            tiles: Global::new(addresses[4] as *const u32),
            output: Global::new_mut(addresses[OUTPUT] as *mut T),
            partial: Global::new_mut(addresses[PARTIAL] as *mut f32),
            lse: Global::new_mut(addresses[LSE] as *mut f32),
            query_strides: [(self.heads * self.dim) as u64, self.dim as u64, 1],
            key_strides: [self.dim as u64, self.dim as u64, 1],
            value_strides: [self.dim as u64, self.dim as u64, 1],
            tokens: if empty { 0 } else { self.tokens as u32 },
            tile_count: if empty {
                0
            } else if self.grouped {
                1
            } else {
                2
            },
            heads: self.heads as u32,
            kv_heads: 1,
            dim: self.dim as u32,
            block_size: 16,
            max_len: self.len() as u32,
            splits: splits as u32,
            grouped: u32::from(self.grouped),
            scale: 0.125,
            causal: u32::from(!self.masked),
            window: 0,
        }
    }
    fn metadata<T, S>(self, kernel: &TypedKernel<FlashArgs<T, S>>, splits: usize, empty: bool) -> String {
        format!(
            "entry={} argument_bytes={} compiled_dim={} dim={} n={} masked={} grouped={} heads={} tokens={} splits={} tile_count={} kv_heads=1 block_size=16 max_len={} scale_bits={} window=0 query_strides={:?} kv_strides={:?}",
            kernel.name(),
            kernel.parameter_size(),
            self.compiled_dim,
            self.dim,
            self.n,
            self.masked,
            self.grouped,
            self.heads,
            if empty { 0 } else { self.tokens },
            splits,
            if empty {
                0
            } else if self.grouped {
                1
            } else {
                2
            },
            self.len(),
            0.125f32.to_bits(),
            [self.heads * self.dim, self.dim, 1],
            [self.dim, self.dim, 1]
        )
    }
}

struct Fixture {
    initial: [Vec<u8>; 12],
    splits: usize,
}
impl Fixture {
    fn new<T: Sample, S: TestSource>(shape: Shape, splits: usize) -> Self {
        let pages = shape.len().div_ceil(16);
        let [key, value, key_norm, value_norm, key_centroids, value_centroids] =
            S::buffers(shape.dim, shape.n, pages * 16);
        let query = T::bytes((0..shape.tokens).flat_map(|t| {
            (0..shape.heads)
                .flat_map(move |h| (0..shape.dim).map(move |d| ((13 * t + 7 * h + 3 * d) % 17) as f32 / 16. - 8. / 16.))
        }));
        let tables = (0..pages).rev().flat_map(|p| (p as u32).to_ne_bytes()).collect();
        let tiles = shape.tiles().into_iter().flat_map(u32::to_ne_bytes).collect();
        let poison = f32::from_bits(0x7fc1_1111);
        let output = T::bytes((0..shape.rows() * shape.dim).map(|_| poison));
        let partial = f32::bytes((0..splits * shape.rows() * shape.dim).map(|_| poison));
        let lse = f32::bytes((0..splits * shape.rows()).map(|_| poison));
        Self {
            initial: [
                query,
                key,
                value,
                tables,
                tiles,
                output,
                partial,
                lse,
                key_norm,
                value_norm,
                key_centroids,
                value_centroids,
            ]
            .map(guarded),
            splits,
        }
    }
    fn validate<T: Sample>(&self, name: &str, actual: &[Vec<u8>]) -> Result<()> {
        ensure!(actual.len() == self.initial.len(), "{name}: buffer count");
        for (index, (initial, bytes)) in self.initial.iter().zip(actual).enumerate() {
            let region = BUFFER_NAMES[index];
            ensure!(bytes.len() == initial.len(), "{name}: {region} extent");
            ensure!(bytes[..GUARD] == initial[..GUARD], "{name}: {region} prefix guard");
            ensure!(
                bytes[bytes.len() - GUARD..] == initial[initial.len() - GUARD..],
                "{name}: {region} suffix guard"
            );
            let active = index == LSE || index == if self.splits == 1 { OUTPUT } else { PARTIAL };
            if !active {
                ensure!(bytes == initial, "{name}: immutable or inactive {region} changed");
                continue;
            }
            let payload = &bytes[GUARD..bytes.len() - GUARD];
            let written = match index {
                OUTPUT => T::finite(payload),
                PARTIAL => f32::finite(payload),
                LSE => payload.as_chunks::<4>().0.iter().all(|v| {
                    let value = f32::from_ne_bytes(*v);
                    value.is_finite() || (self.splits != 1 && value == f32::NEG_INFINITY)
                }),
                _ => unreachable!(),
            };
            ensure!(
                written,
                "{name}: {region} contains unwritten poison or an invalid value"
            );
        }
        Ok(())
    }
}

struct Reference {
    directory: PathBuf,
    capture: bool,
    manifest: Vec<String>,
}
impl Reference {
    fn new() -> Result<Self> {
        let capture = match std::env::var("CLUMSY_FLASH_MODE").as_deref() {
            Ok("capture") => true,
            Ok("compare") => false,
            _ => anyhow::bail!("set CLUMSY_FLASH_MODE=capture or compare"),
        };
        let directory =
            PathBuf::from(std::env::var_os("CLUMSY_FLASH_REFERENCE").context("set CLUMSY_FLASH_REFERENCE")?);
        if capture {
            fs::create_dir_all(&directory)?;
            ensure!(
                fs::read_dir(&directory)?.next().is_none(),
                "capture directory must be empty: {}",
                directory.display()
            );
        } else {
            ensure!(
                directory.join("manifest.txt").is_file(),
                "missing complete baseline manifest in {}",
                directory.display()
            );
        }
        Ok(Self {
            directory,
            capture,
            manifest: Vec::new(),
        })
    }
    fn record(&mut self, name: &str, metadata: &str, buffers: &[Vec<u8>]) -> Result<()> {
        ensure!(!self.manifest.iter().any(|row| row == name), "duplicate case {name}");
        let mut bytes = Vec::new();
        bytes.extend((metadata.len() as u64).to_le_bytes());
        bytes.extend(metadata.as_bytes());
        bytes.extend((buffers.len() as u64).to_le_bytes());
        for buffer in buffers {
            bytes.extend((buffer.len() as u64).to_le_bytes());
            bytes.extend(buffer);
        }
        let path = self.directory.join(format!("{name}.bin"));
        if self.capture {
            create_file(&path, &bytes)?;
        } else {
            let expected = fs::read(&path).with_context(|| format!("read baseline {}", path.display()))?;
            let mismatch = bytes.iter().zip(&expected).position(|(a, b)| a != b);
            ensure!(
                mismatch.is_none() && bytes.len() == expected.len(),
                "{name}: baseline differs at {:?}; actual_bytes={} expected_bytes={}",
                mismatch,
                bytes.len(),
                expected.len()
            );
        }
        self.manifest.push(name.to_owned());
        Ok(())
    }
    fn finish(self) -> Result<()> {
        let text = self.manifest.join("\n") + "\n";
        let path = self.directory.join("manifest.txt");
        if self.capture {
            create_file(&path, text.as_bytes())?;
        } else {
            ensure!(fs::read_to_string(path)? == text, "baseline case manifest differs");
        }
        let wanted = self
            .manifest
            .iter()
            .map(|name| format!("{name}.bin"))
            .chain(["manifest.txt".to_owned()])
            .collect::<BTreeSet<_>>();
        let actual = fs::read_dir(&self.directory)?
            .map(|entry| entry.map(|entry| entry.file_name().to_string_lossy().into_owned()))
            .collect::<std::io::Result<BTreeSet<_>>>()?;
        ensure!(actual == wanted, "baseline directory has missing or unexpected files");
        println!(
            "FLASH_REFERENCE_PASS mode={} cases={} directory={}",
            if self.capture { "capture" } else { "compare" },
            self.manifest.len(),
            self.directory.display()
        );
        Ok(())
    }
}
fn create_file(path: &Path, bytes: &[u8]) -> Result<()> {
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create {}", path.display()))?
        .write_all(bytes)?;
    Ok(())
}

trait TestBackend: NativeLoader {
    fn image_target(modules: &Modules<Self>) -> Target;
    fn configure<A>(modules: &mut Modules<Self>, kernel: &TypedKernel<A>, requested: usize) -> Result<KernelResources>;
}
#[cfg(feature = "cuda")]
impl TestBackend for clumsy_gpu_driver::Cuda {
    fn image_target(modules: &Modules<Self>) -> Target {
        let (major, minor) = modules.gpu().compute_capability;
        Target::Sm(major * 10 + minor)
    }
    fn configure<A>(modules: &mut Modules<Self>, kernel: &TypedKernel<A>, requested: usize) -> Result<KernelResources> {
        let resources = modules.resources(&NN, kernel)?;
        if requested > resources.max_dynamic_shared_bytes
            && requested + resources.static_shared_bytes <= modules.gpu().shared_bytes_per_workgroup_optin
        {
            modules.set_max_dynamic_shared_bytes(&NN, kernel, requested)
        } else {
            Ok(resources)
        }
    }
}
#[cfg(feature = "hip")]
impl TestBackend for clumsy_gpu_driver::Hip {
    fn image_target(modules: &Modules<Self>) -> Target {
        Target::Gfx(modules.gfx().to_owned().into())
    }
    fn configure<A>(modules: &mut Modules<Self>, kernel: &TypedKernel<A>, _: usize) -> Result<KernelResources> {
        modules.resources(&NN, kernel)
    }
}
struct Native<B: TestBackend> {
    modules: Modules<B>,
    stream: Rc<Stream<B>>,
    wave: u32,
    reference: Reference,
    timing_path: Option<PathBuf>,
    timings: Vec<String>,
    descriptors: usize,
    admitted: usize,
    refused: usize,
    extra: usize,
}
impl<B: TestBackend> Native<B> {
    fn new(directory: &Path) -> Result<Self> {
        let device = Device::<B>::new(0)?;
        let stream = device.new_stream()?;
        let images = Image::from_directory(directory)?;
        let supplied = images
            .iter()
            .filter(|image| image.module().as_ref() == "nn")
            .filter_map(Image::target)
            .cloned()
            .collect::<Vec<_>>();
        let mut modules = Modules::with_images(device, images)?;
        let target = B::image_target(&modules);
        ensure!(
            supplied.iter().filter(|t| **t == target).count() == 1,
            "missing exact NN image for {target} in {}",
            directory.display()
        );
        let gpu = modules.module_gpu(&NN)?;
        let mut reference = Reference::new()?;
        reference.record("device", &format!("target={target} module_gpu={gpu:?}"), &[])?;
        let timing_path = if std::env::var("CLUMSY_FLASH_TIMING").as_deref() == Ok("1") {
            let path = PathBuf::from(
                std::env::var_os("CLUMSY_FLASH_TIMINGS").context("set CLUMSY_FLASH_TIMINGS for raw samples")?,
            );
            ensure!(!path.exists(), "timing report already exists: {}", path.display());
            Some(path)
        } else {
            None
        };
        println!("FLASH_IMAGE {} nn {target}", directory.display());
        println!("FLASH_DEVICE {gpu:?}");
        println!(
            "FLASH_TIMING_BOUNDARY warmed-stream-events retained-entries includes-plan/enqueue-and-submission-gaps rounds=3 repetitions=32"
        );
        Ok(Self {
            modules,
            stream,
            wave: gpu.subgroup_size,
            reference,
            timing_path,
            timings: vec!["case\trepetitions\tsample1_us\tsample2_us\tsample3_us\tmedian_us".to_owned()],
            descriptors: 0,
            admitted: 0,
            refused: 0,
            extra: 0,
        })
    }
    fn descriptor<T: Sample, S: TestSource>(
        &mut self,
        shape: Shape,
        expected_name: &str,
        kernel: &TypedKernel<FlashArgs<T, S>>,
    ) -> Result<()> {
        ensure!(
            kernel.name() == expected_name,
            "wrong selector: {} != {expected_name}",
            kernel.name()
        );
        let entry = self.modules.resolve(&NN, kernel)?;
        let args = shape.packet::<T, S>(&[0; 12], 1, true);
        let plan = self.modules.plan_resolved(&entry, &args, &())?;
        ensure!(
            plan == LaunchDecision::Skip,
            "{}: all-null empty packet did not skip",
            kernel.name()
        );
        // SAFETY: the admitted zero-work packet is skipped before any pointer use.
        unsafe {
            self.modules.launch_resolved(&self.stream, &entry, &args, &())?;
        }
        self.reference.record(
            &format!("{}_empty", kernel.name()),
            &format!("{} plan={plan:?}", shape.metadata(kernel, 1, true)),
            &[],
        )?;
        self.descriptors += 1;
        let run = self.case(shape, 1, kernel)?;
        ensure!(
            self.case(shape, 3, kernel)? == run,
            "{}: resource outcome depends on splits",
            kernel.name()
        );
        if run {
            self.admitted += 1;
        } else {
            self.refused += 1;
        }
        Ok(())
    }
    fn case<T: Sample, S: TestSource>(
        &mut self,
        shape: Shape,
        splits: usize,
        kernel: &TypedKernel<FlashArgs<T, S>>,
    ) -> Result<bool> {
        let name = format!(
            "{}_dim{}_heads{}_grouped{}_splits{splits}",
            kernel.name(),
            shape.dim,
            shape.heads,
            u8::from(shape.grouped)
        );
        let resources = B::configure(&mut self.modules, kernel, shape.shared())?;
        let fits = shape.shared() <= resources.max_dynamic_shared_bytes
            && shape.shared() + resources.static_shared_bytes <= self.modules.gpu().shared_bytes_per_workgroup_optin;
        let entry = self.modules.resolve(&NN, kernel)?;
        // Planning uses scalar metadata only. Null addresses are never launched.
        let metadata_args = shape.packet::<T, S>(&[0; 12], splits, false);
        let plan = self.modules.plan_resolved(&entry, &metadata_args, &());
        if !fits {
            let error = plan.expect_err("an oversized entry must be refused");
            let expected = LaunchError::InvalidGeometry("shared memory exceeds configured device/function limit");
            ensure!(
                error.downcast_ref::<LaunchError>() == Some(&expected),
                "{name}: unexpected refusal {error:#}"
            );
            self.reference.record(
                &name,
                &format!("{} error={expected:?}", shape.metadata(kernel, splits, false)),
                &[],
            )?;
            println!(
                "FLASH_REFUSED {name} requested_shared={} resources={resources:?}",
                shape.shared()
            );
            return Ok(false);
        }
        let plan = plan?;
        let LaunchDecision::Run(run) = plan else {
            anyhow::bail!("{name}: nonempty packet skipped")
        };
        let work_heads = if shape.grouped {
            shape.heads.div_ceil(flash::tile_rows(shape.compiled_dim))
        } else {
            shape.heads
        };
        let tile_count = if shape.grouped { 1 } else { 2 };
        let work = tile_count * work_heads * splits;
        ensure!(
            run.config.workgroup_size == [4 * self.wave, 1, 1]
                && run.config.workgroup_count == [work as u32, 1, 1]
                && run.config.dynamic_shared_bytes == shape.shared()
                && !run.config.cooperative
                && run.work_items == work as u64,
            "{name}: unexpected plan {plan:?}"
        );
        let fixture = Fixture::new::<T, S>(shape, splits);
        let mut storage = fixture
            .initial
            .iter()
            .map(|bytes| self.stream.clone_htod(bytes))
            .collect::<Result<Vec<_>, _>>()?;
        let guards = storage
            .iter_mut()
            .map(|buffer| buffer.device_ptr_mut(&self.stream))
            .collect::<Result<Vec<_>, _>>()?;
        let addresses = core::array::from_fn(|slot| guards[slot].0 as usize + GUARD);
        let args = shape.packet::<T, S>(&addresses, splits, false);
        ensure!(
            self.modules.plan_resolved(&entry, &args, &())? == plan,
            "{name}: addresses changed the plan"
        );
        // SAFETY: initialized source/table extents and private outputs satisfy the
        // selected staging contract; aligned prefixes preserve all element types.
        // Access guards cover every enqueue and allocations live through readback.
        unsafe {
            self.modules.launch_resolved(&self.stream, &entry, &args, &())?;
        }
        drop(guards);
        self.stream.synchronize_raw()?;
        self.stream.context().check_err()?;
        let mut actual = Vec::with_capacity(storage.len());
        for (buffer, initial) in storage.iter().zip(&fixture.initial) {
            let mut bytes = vec![0; initial.len()];
            self.stream.memcpy_dtoh(buffer, &mut bytes)?;
            actual.push(bytes);
        }
        // Validate the first result, including its exact saved baseline when
        // comparing, before any warmup or timing can run.
        fixture.validate::<T>(&name, &actual)?;
        self.reference.record(
            &name,
            &format!("{} plan={plan:?}", shape.metadata(kernel, splits, false)),
            &actual,
        )?;
        if self.timing_path.is_some() {
            let guards = storage
                .iter_mut()
                .map(|buffer| buffer.device_ptr_mut(&self.stream))
                .collect::<Result<Vec<_>, _>>()?;
            let addresses = core::array::from_fn(|slot| guards[slot].0 as usize + GUARD);
            let args = shape.packet::<T, S>(&addresses, splits, false);
            for _ in 0..3 {
                // SAFETY: the same live allocations and guards cover the warmup.
                unsafe {
                    self.modules.launch_resolved(&self.stream, &entry, &args, &())?;
                }
            }
            self.stream.synchronize_raw()?;
            self.stream.context().check_err()?;
            let mut events = [
                self.stream.context().timing_event()?,
                self.stream.context().timing_event()?,
            ];
            let mut samples = [0f64; 3];
            for sample in &mut samples {
                events[0].record(&self.stream)?;
                for _ in 0..32 {
                    // SAFETY: all allocations/guards stay live through the batch.
                    unsafe {
                        self.modules.launch_resolved(&self.stream, &entry, &args, &())?;
                    }
                }
                events[1].record(&self.stream)?;
                *sample = f64::from(events[0].elapsed_ms(&events[1])?) * 1000. / 32.;
                ensure!(
                    sample.is_finite() && *sample > 0.,
                    "{name}: unresolved event timing {sample}"
                );
            }
            let mut sorted = samples;
            sorted.sort_by(f64::total_cmp);
            let row = format!(
                "{name}\t32\t{:.9}\t{:.9}\t{:.9}\t{:.9}",
                samples[0], samples[1], samples[2], sorted[1]
            );
            println!("FLASH_TIMING {row}");
            self.timings.push(row);
            drop(guards);
            self.stream.synchronize_raw()?;
            self.stream.context().check_err()?;
            let mut after_timing = Vec::with_capacity(storage.len());
            for (buffer, initial) in storage.iter().zip(&fixture.initial) {
                let mut bytes = vec![0; initial.len()];
                self.stream.memcpy_dtoh(buffer, &mut bytes)?;
                after_timing.push(bytes);
            }
            fixture.validate::<T>(&format!("{name}/post-timing"), &after_timing)?;
            ensure!(
                after_timing == actual,
                "{name}: timed launches changed the validated result"
            );
        }
        println!(
            "FLASH_CASE {name} argument_bytes={} plan={plan:?} resources={resources:?}",
            kernel.parameter_size()
        );
        Ok(true)
    }
    fn extra<T: Sample, S: TestSource>(&mut self, shape: Shape, kernel: &TypedKernel<FlashArgs<T, S>>) -> Result<()> {
        for splits in [1, 3] {
            ensure!(
                self.case(shape, splits, kernel)?,
                "extra fixture must fit its selected entry"
            );
            self.extra += 1;
        }
        Ok(())
    }
    fn finish(self) -> Result<()> {
        ensure!(
            self.descriptors == 45 && self.admitted + self.refused == 45 && self.extra == 4,
            "incomplete descriptor coverage"
        );
        ensure!(self.reference.manifest.len() == 140, "incomplete case coverage");
        if let Some(path) = self.timing_path {
            ensure!(
                self.timings.len() == 1 + self.admitted * 2 + self.extra,
                "missing timing samples"
            );
            create_file(&path, &(self.timings.join("\n") + "\n").into_bytes())?;
        }
        self.reference.finish()?;
        println!(
            "FLASH_PASS descriptors={} empty=45 admitted={} refused={} nonempty_runs={} extra_runs={}",
            self.descriptors,
            self.admitted,
            self.refused,
            self.admitted * 2,
            self.extra
        );
        Ok(())
    }
}

fn run<B: TestBackend>() -> Result<()> {
    let directory = std::env::var_os("CLUMSY_KERNEL_IMAGES")
        .context("set CLUMSY_KERNEL_IMAGES to the supplied NN image directory")?;
    let mut native = Native::<B>::new(Path::new(&directory))?;
    for (dim, n) in PAIRS {
        let shape = Shape::main(dim, n, false);
        let name = format!("clumsy_bf16_d{dim}_n{n}");
        native.descriptor(shape, &name, <f32 as Element>::entry(dim, n).context("dense selector")?)?;
        native.descriptor(
            shape,
            &format!("{name}_native"),
            <BF16 as Element>::entry(dim, n).context("native selector")?,
        )?;
        native.descriptor(
            shape,
            &format!("{name}_turboquant"),
            <f32 as Element<turboquant::Source>>::entry(dim, n).context("TQ selector")?,
        )?;
        native.descriptor(
            shape,
            &format!("{name}_q8"),
            <BF16 as Element<q8::Source>>::entry(dim, n).context("Q8 selector")?,
        )?;
    }
    for dim in [32, 64, 128, 256, 512] {
        native.descriptor(
            Shape::main(dim, 64, true),
            &format!("clumsy_masked_d{dim}"),
            <BF16 as Element>::masked_noncausal_entry(dim).context("masked selector")?,
        )?;
    }
    native.extra(
        Shape {
            dim: 80,
            ..Shape::main(128, 64, false)
        },
        <BF16 as Element<q8::Source>>::entry(128, 64).context("padded Q8 selector")?,
    )?;
    native.extra(
        Shape {
            heads: 65,
            tokens: 1,
            grouped: true,
            ..Shape::main(512, 16, false)
        },
        <BF16 as Element>::entry(512, 16).context("grouped native selector")?,
    )?;
    native.finish()
}

#[test]
#[ignore = "requires an explicit CUDA NN image, a device and capture/compare paths"]
#[cfg(feature = "cuda")]
fn cuda_flash_entries() -> Result<()> {
    run::<clumsy_gpu_driver::Cuda>()
}

#[test]
#[ignore = "requires an explicit HIP NN image, a device and capture/compare paths"]
#[cfg(feature = "hip")]
fn hip_flash_entries() -> Result<()> {
    run::<clumsy_gpu_driver::Hip>()
}
