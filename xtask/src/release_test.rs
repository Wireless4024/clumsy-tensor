//! Fixed release cases; Cargo owns compilation and the package test runners.
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use clap::{
    Args,
    ValueEnum,
};
use serde_json::Value;
use std::{
    env,
    fs,
    io::{
        self,
        Write,
    },
    path::{
        Path,
        PathBuf,
    },
    process::{
        Command,
        Stdio,
    },
};

#[derive(Args, Debug)]
pub struct Options {
    /// List the supported cases without building or running tests.
    #[arg(long, conflicts_with_all = ["case", "prefetch_vendor"])]
    list: bool,
    /// Run only this case. By default run the fixed suite and stop at the first failure.
    /// Missing hardware is unverified, not passed: CUDA/HIP require discrete cards,
    /// WGPU needs Vulkan SPIR-V passthrough. Below sm_89, cuda-math is unverified:
    /// it runs a subset from sm_80 and does not run on earlier cards.
    #[arg(long, value_enum)]
    case: Option<Case>,
    /// Populate the managed SDK cache before each selected SDK check. Downloads require
    /// CLUMSY_VENDOR_ACCEPT_LICENSES=1.
    #[arg(long)]
    prefetch_vendor: bool,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Case {
    /// Strict host and device lint matrix; use `cargo xtask clippy --list` for individual cases.
    Clippy,
    /// Default Transformer -> NN -> Tensor model forward on CPU.
    CpuDefault,
    /// CPU GGML matmul and fastrace span assertions.
    CpuGgmlTrace,
    /// Build the Tensor and NN libraries for the book's browser examples, without running them.
    Wasm32Book,
    /// Build and verify all published SPIR-V records, without a GPU.
    SpirvArtifacts,
    /// Create WGPU pipelines for every compatible SPIR-V record on a Vulkan adapter.
    WgpuPipelines,
    /// Real CUDA GEMM with cuBLASLt dispatch and custom kernel fallback.
    CudaCublaslt,
    /// Every CUDA kernel family against its CPU or independent reference.
    CudaFamilies,
    /// Tensor math on CUDA: pointwise, reductions, indexing, normalization, spatial, packed, attention, GEMM.
    CudaMath,
    /// Real HIP GEMM with hipBLASLt dispatch and custom kernel fallback.
    HipHipblaslt,
    /// Every HIP kernel family against its CPU or independent reference.
    HipFamilies,
    /// Tensor math on HIP: pointwise, reductions, indexing, normalization, spatial, packed, attention, GEMM.
    HipMath,
    /// CUDA managed SDK resolution and generated driver/BLAS bindings.
    CudaVendorSdk,
    /// ROCm managed SDK resolution and generated driver/BLAS bindings.
    HipVendorSdk,
}

/// Tensor targets whose device tests cover the math both backends run.
const MATH: &[&str] = &[
    "unary_math",
    "compare",
    "cast",
    "reduce",
    "softmax",
    "cross_entropy",
    "normalization",
    "sort",
    "indexing",
    "conv",
    "conv2d",
    "pooling",
    "resizing",
    "row_accuracy",
    "quantized_forward",
    "quantized_backward",
    "ggml",
    "fp8_attention",
    "paged",
    "gemm_dispatch",
    "alu_gemm",
    "mma_gemm",
    "adamw",
];
/// Tensor targets that have device tests on CUDA only.
const CUDA_MATH: &[&str] = &["division", "jvp_extrema", "unary_shortcuts"];

/// The lowest CUDA processor `cuda-math` runs on. Its `mma_gemm` tests need
/// the native TF32 and F16 matrix tiles, which an image for an older processor
/// does not export.
const CUDA_MATH_FLOOR: u32 = 80;
/// The CUDA processor from which an image exports FP8 attention and the larger
/// FP8 matrix tiles. A CUDA device test of [`MATH`] that calls them carries
/// [`CUDA_FP8_TESTS`] in its name.
const CUDA_FP8_FLOOR: u32 = 89;
const CUDA_FP8_TESTS: &str = "cuda_sm89_";
/// Tensor targets whose every CUDA device test needs [`CUDA_FP8_FLOOR`].
const CUDA_FP8_TARGETS: &[&str] = &["fp8_attention"];

/// Image directories a caller may have exported. A device case never reads a
/// caller's, because nothing says it matches the source under test; it reads
/// the one its run built.
const IMAGES: [&str; 4] = [
    "CLUMSY_KERNEL_BUNDLE",
    "CLUMSY_GEMM_IMAGES",
    "CLUMSY_TEST_KERNEL_IMAGES",
    "CLUMSY_KERNEL_IMAGES",
];

/// A case either ran in full and passed, or could not run in full on this
/// machine. The second is reported as unverified and is never counted as a pass.
enum Outcome {
    Passed,
    Unverified(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Cuda,
    Hip,
}

impl Backend {
    fn name(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Hip => "hip",
        }
    }
    /// The vendor runtime's device filter. A process shown one device numbers
    /// it zero, which is the ordinal every device test opens.
    fn filter(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA_VISIBLE_DEVICES",
            Self::Hip => "HIP_VISIBLE_DEVICES",
        }
    }
}

impl std::str::FromStr for Backend {
    type Err = anyhow::Error;
    fn from_str(name: &str) -> Result<Self> {
        match name {
            "cuda" => Ok(Self::Cuda),
            "hip" => Ok(Self::Hip),
            _ => bail!("unknown device backend {name:?}"),
        }
    }
}

/// One native device, as the `devices` example of `clumsy-gpu-driver` lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Card {
    backend: Backend,
    ordinal: usize,
    target: String,
    integrated: bool,
    name: String,
}

pub fn run(root: &Path, options: Options) -> Result<()> {
    if options.list {
        for case in Case::value_variants() {
            let value = case.to_possible_value().expect("named case");
            println!("{}\t{}", value.get_name(), value.get_help().expect("case description"));
        }
        return Ok(());
    }
    let cases = options
        .case
        .as_ref()
        .map_or(Case::value_variants(), std::slice::from_ref);
    let mut runner = Runner {
        root,
        prefetch_vendor: options.prefetch_vendor,
        cards: None,
        unavailable: Vec::new(),
        images: Vec::new(),
        spirv: None,
    };
    let mut unverified = Vec::new();
    for case in cases {
        let value = case.to_possible_value().expect("named case");
        let name = value.get_name();
        println!("RELEASE_TEST_START case={name}");
        match runner
            .run(*case)
            .with_context(|| format!("release test case {name} did not pass"))?
        {
            Outcome::Passed => println!("RELEASE_TEST_PASS case={name}"),
            Outcome::Unverified(reason) => {
                println!("RELEASE_TEST_UNVERIFIED case={name} reason={reason}");
                unverified.push(name.to_owned());
            }
        }
    }
    if options.case.is_none() {
        if unverified.is_empty() {
            println!("RELEASE_SUITE_PASS cases={}", cases.len());
        } else {
            println!(
                "RELEASE_SUITE_UNVERIFIED passed={} unverified={}",
                cases.len() - unverified.len(),
                unverified.join(",")
            );
        }
    }
    Ok(())
}

/// What one run learns once and reuses across its cases.
struct Runner<'a> {
    root: &'a Path,
    prefetch_vendor: bool,
    /// The driver's device list, read by the first device case.
    cards: Option<Vec<Card>>,
    /// Backends whose driver could not list devices, with the driver's error.
    unavailable: Vec<(Backend, String)>,
    /// The image directory this run has built for a backend.
    images: Vec<(Backend, PathBuf)>,
    /// Both shader cases use the same verified store, even without a CUDA or HIP card.
    spirv: Option<PathBuf>,
}

impl Runner<'_> {
    fn run(&mut self, case: Case) -> Result<Outcome> {
        let backend = match case {
            Case::CudaCublaslt | Case::CudaFamilies | Case::CudaMath => Some(Backend::Cuda),
            Case::HipHipblaslt | Case::HipFamilies | Case::HipMath => Some(Backend::Hip),
            Case::Clippy
            | Case::CpuDefault
            | Case::CpuGgmlTrace
            | Case::Wasm32Book
            | Case::SpirvArtifacts
            | Case::WgpuPipelines
            | Case::CudaVendorSdk
            | Case::HipVendorSdk => None,
        };
        let mut command = cargo(self.root);
        // The card `cuda-math` runs on, when its image lacks FP8 attention and
        // the larger FP8 tiles.
        let mut without_fp8 = None;
        if let Some(backend) = backend {
            let Some(card) = self.card(backend)? else {
                let cards = self.cards.as_deref().unwrap_or_default();
                return Ok(Outcome::Unverified(absent(cards, &self.unavailable, backend)));
            };
            println!(
                "RELEASE_TEST_DEVICE backend={} ordinal={} target={} name={}",
                backend.name(),
                card.ordinal,
                card.target,
                card.name
            );
            if matches!(case, Case::CudaMath) {
                if below(&card.target, CUDA_MATH_FLOOR) {
                    return Ok(Outcome::Unverified(format!(
                        "cuda-math needs a CUDA card of sm_{CUDA_MATH_FLOOR} or later and {} is {}",
                        card.name, card.target
                    )));
                }
                if below(&card.target, CUDA_FP8_FLOOR) {
                    without_fp8 = Some(format!("{} is {}", card.name, card.target));
                }
            }
            isolate(&mut command, &card)?;
            // Every device case runs with the store this run built for its backend.
            // CUDA's built-in kernels are compiled with the test, so a CUDA test that
            // opens the card without a directory runs those; HIP's are code objects
            // the host build embeds from the store.
            supply(&mut command, &self.images(&card)?);
            if backend == Backend::Hip {
                // A caller's per-family selector would embed its file instead.
                for family in super::Family::ALL {
                    command.env_remove(format!("CLUMSY_AMDGPU_{}", family.name().to_ascii_uppercase()));
                }
            }
        }
        match case {
            Case::Clippy => super::clippy::run(self.root, Default::default())?,
            Case::CpuDefault => test(
                command.env("CLUMSY_DEVICE", "cpu"),
                &["-p", "clumsy-transformer", "--test", "auto"],
                &["directory_and_index_loading_share_forward_without_tokenizers"],
                &["--ignored"],
            )?,
            // Both targets use the same feature graph; let Cargo build them together.
            Case::CpuGgmlTrace => test(
                command.env("CLUMSY_DEVICE", "cpu"),
                &[
                    "-p",
                    "clumsy-tensor",
                    "--features",
                    "ggml,fastrace",
                    "--test",
                    "ggml",
                    "--test",
                    "fastrace",
                ],
                &[
                    "cpu_ggml_decode_and_matmul",
                    "cpu_report_preserves_values_errors_call_counts_and_parentage",
                ],
                &[],
            )?,
            Case::Wasm32Book => {
                let status = command
                    // Let Cargo use the workspace's wasm32 baseline, not host CPU flags.
                    .env_remove("RUSTFLAGS")
                    .env_remove("CARGO_ENCODED_RUSTFLAGS")
                    .args([
                        "build",
                        "--locked",
                        "--release",
                        "-Zbuild-std=std,panic_abort",
                        "--target",
                        "wasm32-unknown-unknown",
                        "--lib",
                        "-p",
                        "clumsy-tensor",
                        "-p",
                        "clumsy-nn",
                        "--no-default-features",
                        "--features",
                        "clumsy-tensor/fast-cpu-compile,clumsy-nn/fast-cpu-compile",
                    ])
                    .status()
                    .context("build the book's wasm32 libraries")?;
                ensure!(status.success(), "wasm32 book build exited with {status}");
            }
            Case::SpirvArtifacts => {
                self.spirv_store()?;
            }
            Case::WgpuPipelines => {
                supply(&mut command, &self.spirv_store()?);
                let status = command
                    .args([
                        "run",
                        "--locked",
                        "-p",
                        "clumsy-wgpu-backend",
                        "--features",
                        "verify-pipelines",
                        "--example",
                        "verify-pipelines",
                    ])
                    .status()
                    .context("run WGPU pipeline verification")?;
                return pipeline_outcome(status.code());
            }
            Case::CudaCublaslt => test(
                &mut command,
                &[
                    "--release",
                    "-p",
                    "clumsy-tensor",
                    "--features",
                    "cublaslt",
                    "--test",
                    "vendor_gemm",
                ],
                &["cuda_vendor_gemm_preserves_precision_layout_and_plan_ownership"],
                &["--ignored", "--test-threads=1"],
            )?,
            Case::HipHipblaslt => test(
                &mut command,
                &[
                    "--release",
                    "-p",
                    "clumsy-tensor",
                    "--features",
                    "hipblaslt",
                    "--test",
                    "vendor_gemm",
                ],
                &["hip_vendor_gemm_preserves_precision_layout_and_plan_ownership"],
                &["--ignored", "--test-threads=1"],
            )?,
            Case::CudaFamilies => device_tests(
                &mut command,
                &["--release", "-p", "clumsy-kernels", "--features", "cuda,ggml"],
                &["families"],
                "cuda_",
                &[],
            )?,
            Case::HipFamilies => device_tests(
                &mut command,
                &["--release", "-p", "clumsy-kernels", "--features", "hip,ggml"],
                &["families"],
                "hip_",
                &[],
            )?,
            Case::CudaMath => {
                let mut targets = [MATH, CUDA_MATH].concat();
                let mut skip: &[&str] = &[];
                if without_fp8.is_some() {
                    targets.retain(|target| !CUDA_FP8_TARGETS.contains(target));
                    skip = &[CUDA_FP8_TESTS];
                }
                device_tests(
                    &mut command,
                    &["--release", "-p", "clumsy-tensor", "--features", "cuda,ggml,fastrace"],
                    &targets,
                    "cuda_",
                    skip,
                )?;
                if let Some(card) = without_fp8 {
                    return Ok(Outcome::Unverified(format!(
                        "{card}, below sm_{CUDA_FP8_FLOOR}: the {CUDA_FP8_TESTS} tests did not run and the other cuda-math tests passed"
                    )));
                }
            }
            Case::HipMath => device_tests(
                &mut command,
                &["--release", "-p", "clumsy-tensor", "--features", "hip,ggml,fastrace"],
                MATH,
                "hip_",
                &[],
            )?,
            Case::CudaVendorSdk => sdk(self.root, self.prefetch_vendor, "cublaslt")?,
            Case::HipVendorSdk => sdk(self.root, self.prefetch_vendor, "hipblaslt")?,
        }
        Ok(Outcome::Passed)
    }

    fn spirv_store(&mut self) -> Result<PathBuf> {
        if let Some(directory) = &self.spirv {
            return Ok(directory.clone());
        }
        let directory = image_store(self.root, "spirv")?;
        let status = xtask(self.root)?
            .args(["spirv", "--locked", "--verify", "--store"])
            .arg(&directory)
            .status()
            .context("build and verify SPIR-V artifacts")?;
        ensure!(status.success(), "SPIR-V artifact verification exited with {status}");
        self.spirv = Some(directory.clone());
        Ok(directory)
    }

    /// The backend's first card that is not integrated with the host processor.
    fn card(&mut self, backend: Backend) -> Result<Option<Card>> {
        if self.cards.is_none() {
            let (cards, unavailable) = probe(self.root)?;
            self.cards = Some(cards);
            self.unavailable = unavailable;
        }
        Ok(discrete(self.cards.as_deref().unwrap_or_default(), backend).cloned())
    }

    /// Build the card's backend images from the source under test once per
    /// run, and return the directory the tests load them from.
    fn images(&mut self, card: &Card) -> Result<PathBuf> {
        if let Some((_, directory)) = self.images.iter().find(|(backend, _)| *backend == card.backend) {
            return Ok(directory.clone());
        }
        let directory = match card.backend {
            Backend::Cuda => cuda_images(self.root, &card.target)?,
            Backend::Hip => hip_images(self.root, &card.target)?,
        };
        self.images.push((card.backend, directory.clone()));
        Ok(directory)
    }
}

/// Why the backend has no card to run on: its driver could not list devices,
/// it listed only integrated ones, or it listed none.
fn absent(cards: &[Card], unavailable: &[(Backend, String)], backend: Backend) -> String {
    let name = backend.name();
    if let Some((_, error)) = unavailable.iter().find(|(unavailable, _)| *unavailable == backend) {
        format!("{name} driver unavailable: {error}")
    } else if cards.iter().any(|card| card.backend == backend) {
        format!("every {name} device is integrated")
    } else {
        format!("no {name} device")
    }
}

/// Show a child only `card`.
fn isolate(command: &mut Command, card: &Card) -> Result<()> {
    let filter = card.backend.filter();
    command.env(filter, visible(env::var(filter).ok().as_deref(), card.ordinal)?);
    Ok(())
}

// The probe reserves 77 for unavailable hardware. Build, driver and pipeline
// errors must fail qualification, not turn into skips.
fn pipeline_outcome(code: Option<i32>) -> Result<Outcome> {
    match code {
        Some(0) => Ok(Outcome::Passed),
        Some(77) => Ok(Outcome::Unverified(
            "no hardware adapter with Vulkan SPIR-V passthrough".into(),
        )),
        Some(code) => bail!("WGPU pipeline verification exited with code {code}"),
        None => bail!("WGPU pipeline verification terminated without an exit code"),
    }
}

/// Point a child's image directories at the one this run built, replacing any a caller exported.
fn supply(command: &mut Command, directory: &Path) {
    for images in IMAGES {
        command.env(images, directory);
    }
}

fn xtask(root: &Path) -> Result<Command> {
    let mut command = Command::new(env::current_exe().context("locate the running xtask")?);
    command.current_dir(root);
    Ok(command)
}

/// One fresh store per backend and run; another run's architectures never join it.
fn image_store(root: &Path, backend: &str) -> Result<PathBuf> {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let directory = root
        .join("target/kernels/release-test")
        .join(format!("{backend}-{}-{nonce}", std::process::id()));
    fs::create_dir_all(&directory)?;
    Ok(directory)
}

fn hip_images(root: &Path, gpu: &str) -> Result<PathBuf> {
    let directory = image_store(root, "hip")?;
    let status = xtask(root)?
        .args(["amdgpu", "--gfx", gpu, "--all-families", "--ggml", "--out-dir"])
        .arg(&directory)
        .status()
        .context("build HIP kernel images")?;
    ensure!(status.success(), "HIP kernel image build exited with {status}");
    Ok(directory)
}

/// The builder publishes exact targets directly; its human-readable output is
/// not an image-discovery protocol.
fn cuda_images(root: &Path, sm: &str) -> Result<PathBuf> {
    let config = root.join(".cargo/config.toml");
    let ptx = ptx_level(&fs::read_to_string(&config).with_context(|| format!("read {}", config.display()))?)?;
    let directory = image_store(root, "cuda")?;
    let status = xtask(root)?
        .args([
            "cuda",
            "--all-families",
            "--ggml",
            "--sm",
            sm,
            "--ptx",
            &ptx,
            "--release",
            "--out-dir",
        ])
        .arg(&directory)
        .status()
        .context("build CUDA kernel images")?;
    ensure!(status.success(), "CUDA kernel image build exited with {status}");
    Ok(directory)
}

/// The PTX ISA level in the workspace's NVPTX `target-feature` flag, in the
/// form `xtask cuda --ptx` takes.
fn ptx_level(config: &str) -> Result<String> {
    let level: String = config
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .find_map(|line| line.split_once("target-feature=+ptx"))
        .context("the Cargo configuration sets no NVPTX PTX level")?
        .1
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    ensure!(!level.is_empty(), "the Cargo configuration's PTX level is not a number");
    Ok(format!("ptx{level}"))
}

/// List native devices through the driver, and the backends whose driver
/// could not list any.
fn probe(root: &Path) -> Result<(Vec<Card>, Vec<(Backend, String)>)> {
    let output = cargo(root)
        .args([
            "run",
            "--locked",
            "--release",
            "--quiet",
            "-p",
            "clumsy-gpu-driver",
            "--features",
            "cuda,hip",
            "--example",
            "devices",
        ])
        .stderr(Stdio::inherit())
        .output()
        .context("list native devices")?;
    ensure!(output.status.success(), "device listing exited with {}", output.status);
    let listing = String::from_utf8(output.stdout).context("device listing is not UTF-8")?;
    print!("{listing}");
    listed(&listing)
}

fn listed(listing: &str) -> Result<(Vec<Card>, Vec<(Backend, String)>)> {
    let (mut cards, mut unavailable) = (Vec::new(), Vec::new());
    for line in listing.lines() {
        if let Some(device) = line.strip_prefix("DEVICE ") {
            cards.push(card(device)?);
        } else if let Some(driver) = line.strip_prefix("DRIVER_UNAVAILABLE backend=") {
            let (backend, error) = driver.split_once(" error=").context("unavailable line has no error")?;
            unavailable.push((backend.parse()?, error.to_owned()));
        }
    }
    Ok((cards, unavailable))
}

/// Parse `backend=<b> ordinal=<n> target=<t> integrated=<bool> name=<rest of line>`.
fn card(line: &str) -> Result<Card> {
    let (fields, name) = line.split_once(" name=").context("device line has no name")?;
    let (mut backend, mut ordinal, mut target, mut integrated) = (None, None, None, None);
    for field in fields.split(' ') {
        match field.split_once('=') {
            Some(("backend", value)) => backend = Some(value.parse()?),
            Some(("ordinal", value)) => ordinal = Some(value.parse().context("device ordinal")?),
            Some(("target", value)) => target = Some(value.to_owned()),
            Some(("integrated", value)) => integrated = Some(value.parse().context("integrated flag")?),
            _ => bail!("unexpected device field {field:?}"),
        }
    }
    Ok(Card {
        backend: backend.context("device line names no backend")?,
        ordinal: ordinal.context("device line has no ordinal")?,
        target: target.context("device line has no target")?,
        integrated: integrated.context("device line has no integrated flag")?,
        name: name.to_owned(),
    })
}

fn discrete(cards: &[Card], backend: Backend) -> Option<&Card> {
    cards.iter().find(|card| card.backend == backend && !card.integrated)
}

/// The filter value that leaves `ordinal` as a child's only device. The driver
/// counts ordinals inside a filter the caller already set, so that filter's
/// own entry is passed on.
fn visible(inherited: Option<&str>, ordinal: usize) -> Result<String> {
    match inherited.filter(|filter| !filter.is_empty()) {
        None => Ok(ordinal.to_string()),
        Some(filter) => filter
            .split(',')
            .nth(ordinal)
            .map(|entry| entry.trim().to_owned())
            .with_context(|| format!("device {ordinal} is not in the inherited filter {filter:?}")),
    }
}

fn cargo(root: &Path) -> Command {
    let mut command = Command::new(super::tool("CARGO", "cargo"));
    command.current_dir(root);
    command
}

fn sdk(root: &Path, prefetch: bool, blas: &str) -> Result<()> {
    // Use the consumer's Cargo target, build directory and component selection for both passes.
    if prefetch {
        let status = sdk_command(root, blas, false)
            .status()
            .context("prefetch managed SDK")?;
        ensure!(status.success(), "{blas} SDK prefetch exited with {status}");
    }
    let status = sdk_command(root, blas, true)
        .status()
        .context("run managed SDK build check")?;
    ensure!(status.success(), "managed SDK build check exited with {status}");
    Ok(())
}

fn sdk_command(root: &Path, blas: &str, offline: bool) -> Command {
    let mut command = cargo(root);
    command.args(["check", "--locked", "-p", "clumsy-gpu-driver", "--lib", "--features"]);
    command.arg(format!("{blas},vendor-header,vendor-library"));
    let mode = if offline {
        command.arg("--offline");
        "offline"
    } else {
        "prefetch"
    };
    command
        .arg("--config")
        .arg(format!("env.CLUMSY_VENDOR_SDK_CHECK.value=\"{mode}\""));
    command.args(["--config", "env.CLUMSY_VENDOR_SDK_CHECK.force=true"]);
    command
}

fn test(command: &mut Command, cargo_args: &[&str], names: &[&str], test_options: &[&str]) -> Result<()> {
    command
        .args(["test", "--locked"])
        .args(cargo_args)
        .args(["--", "-Z", "unstable-options", "--format", "json", "--exact"])
        .args(names)
        .args(test_options);
    let output = command.stderr(Stdio::inherit()).output().context("run Cargo test")?;
    io::stdout().write_all(&output.stdout).context("write libtest events")?;
    ensure!(
        output.status.success(),
        "{} exited with {}",
        names.join(", "),
        output.status
    );
    ensure!(
        passed(&output.stdout, names)?,
        "libtest did not pass exactly the expected tests: {}",
        names.join(", ")
    );
    Ok(())
}

/// Libtest can exit successfully without executing a test; require the named
/// success events and exactly one passing test per integration target.
fn passed(output: &[u8], names: &[&str]) -> Result<bool> {
    let mut remaining = names.to_vec();
    let mut suites = 0;
    let mut passes_in_suite = 0;
    for event in serde_json::Deserializer::from_slice(output).into_iter::<Value>() {
        let event = event.context("decode libtest JSON event")?;
        match (event["type"].as_str(), event["event"].as_str()) {
            (Some("test"), Some("ok")) => {
                let Some(index) = remaining.iter().position(|&name| event["name"] == name) else {
                    return Ok(false);
                };
                remaining.swap_remove(index);
                passes_in_suite += 1;
            }
            (Some("suite"), Some("ok")) if event["passed"] == 1 && passes_in_suite == 1 => {
                suites += 1;
                passes_in_suite = 0;
            }
            (Some("suite"), Some("ok" | "failed")) => return Ok(false),
            _ => {}
        }
    }
    Ok(remaining.is_empty() && suites == names.len())
}

/// Run the ignored tests whose names contain `filter` and no entry of `skip`
/// in each target. Every target must pass at least one, so a renamed or
/// compiled-out device test cannot leave its target counted as qualified.
fn device_tests(
    command: &mut Command,
    cargo_args: &[&str],
    targets: &[&str],
    filter: &str,
    skip: &[&str],
) -> Result<()> {
    // Qualification wants every failing target named, not only the first.
    command.args(["test", "--locked", "--no-fail-fast"]).args(cargo_args);
    for target in targets {
        command.args(["--test", target]);
    }
    command.args([
        "--",
        "-Z",
        "unstable-options",
        "--format",
        "json",
        "--ignored",
        "--test-threads=1",
        filter,
    ]);
    for name in skip {
        command.args(["--skip", name]);
    }
    let output = command.stderr(Stdio::inherit()).output().context("run Cargo test")?;
    io::stdout().write_all(&output.stdout).context("write libtest events")?;
    ensure!(
        output.status.success(),
        "{filter} device tests exited with {}",
        output.status
    );
    ensure!(
        ran_in_each(&output.stdout, targets.len())?,
        "a target ran no {filter} device test"
    );
    Ok(())
}

/// Whether a CUDA target such as `sm_86` names a processor below `floor`. A
/// target this cannot read is not below it, so its case runs.
fn below(target: &str, floor: u32) -> bool {
    target
        .strip_prefix("sm_")
        .and_then(|sm| sm.parse::<u32>().ok())
        .is_some_and(|sm| sm < floor)
}

/// Whether libtest reported one passing suite per target, each with at least
/// one test that ran.
fn ran_in_each(output: &[u8], targets: usize) -> Result<bool> {
    let mut suites = 0;
    for event in serde_json::Deserializer::from_slice(output).into_iter::<Value>() {
        let event = event.context("decode libtest JSON event")?;
        match (event["type"].as_str(), event["event"].as_str()) {
            (Some("suite"), Some("ok")) if event["passed"].as_u64().is_some_and(|passed| passed > 0) => suites += 1,
            (Some("suite"), Some("ok" | "failed")) => return Ok(false),
            _ => {}
        }
    }
    Ok(suites == targets)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selected(name: &str) -> Case {
        use clap::Parser;
        let cli = crate::Cli::try_parse_from(["xtask", "test", "--case", name]).unwrap();
        let Some(crate::Task::Test(options)) = cli.task else {
            unreachable!()
        };
        options.case.unwrap()
    }

    #[test]
    fn the_full_suite_starts_with_the_standalone_lint_matrix() {
        assert!(matches!(Case::value_variants().first(), Some(Case::Clippy)));
        assert!(matches!(selected("clippy"), Case::Clippy));
    }

    #[test]
    fn the_book_build_is_selectable_without_running_the_other_cases() {
        assert!(matches!(selected("wasm32-book"), Case::Wasm32Book));
    }

    fn device(line: &str) -> Card {
        card(line.strip_prefix("DEVICE ").unwrap()).unwrap()
    }

    #[test]
    fn pipeline_errors_and_missing_hardware_are_not_passes() {
        assert!(matches!(pipeline_outcome(Some(0)), Ok(Outcome::Passed)));
        assert!(matches!(pipeline_outcome(Some(77)), Ok(Outcome::Unverified(_))));
        for error in [Some(1), Some(101), None] {
            assert!(pipeline_outcome(error).is_err());
        }
    }

    #[test]
    fn the_first_card_that_is_not_integrated_is_chosen_per_backend() {
        let cards = [
            device("DEVICE backend=hip ordinal=0 target=gfx1036 integrated=true name=AMD Radeon Graphics"),
            device("DEVICE backend=cuda ordinal=0 target=sm_89 integrated=false name=NVIDIA GeForce RTX 4080"),
            device("DEVICE backend=hip ordinal=1 target=gfx1201 integrated=false name=AMD Radeon RX 9070 XT"),
        ];
        let hip = discrete(&cards, Backend::Hip).unwrap();
        assert_eq!(
            (hip.ordinal, hip.target.as_str(), hip.name.as_str()),
            (1, "gfx1201", "AMD Radeon RX 9070 XT")
        );
        assert_eq!(discrete(&cards, Backend::Cuda).unwrap().target, "sm_89");
        assert_eq!(discrete(&cards[..1], Backend::Hip), None);
        assert_eq!(discrete(&cards[..1], Backend::Cuda), None);
        assert!(card("backend=hip ordinal=0 target=gfx1201 name=no flag").is_err());
        assert!(card("backend=wgpu ordinal=0 target=x integrated=false name=other").is_err());
    }

    #[test]
    fn a_missing_card_says_whether_the_driver_or_the_device_is_absent() {
        let (cards, unavailable) = listed(
            "DEVICE backend=hip ordinal=0 target=gfx1036 integrated=true name=AMD Radeon Graphics\n\
             DRIVER_UNAVAILABLE backend=cuda error=Could not load CUDA driver (libcuda.so.1).\n",
        )
        .unwrap();
        assert_eq!(cards.len(), 1);
        assert_eq!(
            absent(&cards, &unavailable, Backend::Cuda),
            "cuda driver unavailable: Could not load CUDA driver (libcuda.so.1)."
        );
        assert_eq!(
            absent(&cards, &unavailable, Backend::Hip),
            "every hip device is integrated"
        );
        let (cards, unavailable) = listed("NO_DEVICE backend=cuda\nNO_DEVICE backend=hip\n").unwrap();
        assert!(cards.is_empty() && unavailable.is_empty());
        assert_eq!(absent(&cards, &unavailable, Backend::Hip), "no hip device");
    }

    #[test]
    fn image_build_uses_the_workspace_ptx_level() {
        let config = "[target.nvptx64-nvidia-cuda]\nrustflags = [\n    # not target-feature=+ptx70\n    \
                      \"-C\", \"target-feature=+ptx88\",\n]\n";
        assert_eq!(ptx_level(config).unwrap(), "ptx88");
        assert!(ptx_level("[build]\n").is_err());
        assert!(ptx_level("\"target-feature=+ptx\"").is_err());
    }

    #[test]
    fn a_child_sees_only_the_chosen_card_inside_an_inherited_filter() {
        assert_eq!(visible(None, 1).unwrap(), "1");
        assert_eq!(visible(Some(""), 0).unwrap(), "0");
        assert_eq!(visible(Some("2, GPU-5f"), 1).unwrap(), "GPU-5f");
        assert!(visible(Some("2"), 1).is_err());
    }

    #[test]
    fn cuda_math_runs_from_sm_80_and_with_its_sm_89_tests_from_sm_89() {
        for target in ["sm_70", "sm_75"] {
            assert!(below(target, CUDA_MATH_FLOOR), "{target}");
        }
        for target in ["sm_80", "sm_86", "sm_88"] {
            assert!(
                !below(target, CUDA_MATH_FLOOR) && below(target, CUDA_FP8_FLOOR),
                "{target}"
            );
        }
        for target in ["sm_89", "sm_90", "sm_100", "sm_120", "sm_", "gfx1201"] {
            assert!(!below(target, CUDA_FP8_FLOOR), "{target}");
        }
    }
    #[test]
    fn every_target_must_pass_a_device_test() {
        let suite = |event: &str, passed: u32| {
            format!("{{\"type\":\"suite\",\"event\":\"{event}\",\"passed\":{passed},\"failed\":0}}\n")
        };
        let started = "{\"type\":\"suite\",\"event\":\"started\",\"test_count\":1}\n";
        let two = format!("{started}{}{started}{}", suite("ok", 1), suite("ok", 3));
        assert!(ran_in_each(two.as_bytes(), 2).unwrap());
        assert!(!ran_in_each(two.as_bytes(), 3).unwrap());
        assert!(!ran_in_each(format!("{started}{}", suite("ok", 0)).as_bytes(), 1).unwrap());
        assert!(!ran_in_each(format!("{started}{}", suite("failed", 1)).as_bytes(), 1).unwrap());
    }

    #[test]
    fn managed_passes_check_the_same_consumer_without_granting_download_permission() {
        for blas in ["cublaslt", "hipblaslt"] {
            for (offline, mode) in [(false, "prefetch"), (true, "offline")] {
                let command = sdk_command(Path::new("."), blas, offline);
                let args: Vec<_> = command.get_args().map(|arg| arg.to_str().unwrap()).collect();
                assert!(args.windows(2).any(|pair| pair == ["-p", "clumsy-gpu-driver"]));
                assert!(args.contains(&format!("{blas},vendor-header,vendor-library").as_str()));
                assert_eq!(args.contains(&"--offline"), offline);
                assert!(args.contains(&format!("env.CLUMSY_VENDOR_SDK_CHECK.value=\"{mode}\"").as_str()));
                assert!(args.contains(&"env.CLUMSY_VENDOR_SDK_CHECK.force=true"));
                assert!(!args.iter().any(|arg| arg.contains("ACCEPT_LICENSES")));
                assert!(
                    command
                        .get_envs()
                        .all(|(name, _)| name != "CLUMSY_VENDOR_ACCEPT_LICENSES")
                );
            }
        }
    }

    #[test]
    fn a_green_but_empty_or_ignored_suite_is_not_a_release_pass() {
        let empty = br#"{"type":"suite","event":"ok","passed":0}"#;
        let ignored = br#"{"type":"test","event":"ignored","name":"gate"}
                         {"type":"suite","event":"ok","passed":0}"#;
        let passed_gate = br#"{"type":"test","event":"ok","name":"gate"}
                             {"type":"suite","event":"ok","passed":1}"#;
        assert!(!passed(empty, &["gate"]).unwrap());
        assert!(!passed(ignored, &["gate"]).unwrap());
        assert!(!passed(passed_gate, &["other"]).unwrap());
        assert!(passed(passed_gate, &["gate"]).unwrap());
    }

    #[test]
    fn a_batched_release_pass_requires_both_exact_gates_in_separate_suites() {
        let ggml = br#"{"type":"test","event":"ok","name":"ggml"}
                       {"type":"suite","event":"ok","passed":1}"#;
        let trace = br#"{"type":"test","event":"ok","name":"trace"}
                        {"type":"suite","event":"ok","passed":1}"#;
        let both_in_one = br#"{"type":"test","event":"ok","name":"ggml"}
                              {"type":"test","event":"ok","name":"trace"}
                              {"type":"suite","event":"ok","passed":2}"#;
        let empty = br#"{"type":"suite","event":"ok","passed":0}"#;
        let names = &["ggml", "trace"];
        assert!(passed(&[trace.as_slice(), ggml].concat(), names).unwrap());
        assert!(!passed(&[ggml.as_slice(), ggml].concat(), names).unwrap());
        assert!(!passed(&[ggml.as_slice(), empty].concat(), names).unwrap());
        assert!(!passed(both_in_one, names).unwrap());
    }
}
