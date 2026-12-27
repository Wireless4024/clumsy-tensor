//! Copyable GPU benchmark. Build and reporting instructions: tools/phoronix/README.md.
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use clap::Parser;
use clumsy_kernels::backend::UnsupportedOperation;
use clumsy_tensor::{
    DType,
    Device,
    DeviceSelector,
    Tensor,
    operation::normalization::rms_norm,
    transfer,
};
use clumsy_wgpu_backend as provider;
use serde_json::{
    Value,
    json,
};
use std::{
    env,
    fs::File,
    hint::black_box,
    path::PathBuf,
    process::ExitCode,
    time::Instant,
};

const WARMUP: usize = 10;
const SAMPLES: usize = 15;
const ITERATIONS: usize = 50;

#[derive(Parser)]
#[command(about = "Run resident FP32 Tensor operations with embedded GPU shaders")]
struct Options {
    /// Show the compiled catalog without opening a device.
    #[arg(long, group = "action")]
    list: bool,
    /// Open the adapter and try each case once, without collecting timings.
    #[arg(long, group = "action")]
    probe: bool,
    /// Measure all, add, rms_norm or an individual case from --list.
    #[arg(long, group = "action")]
    run: Option<Box<str>>,
    /// WGPU adapter index, not a CUDA or HIP ordinal.
    #[arg(long, default_value_t = 0)]
    adapter: usize,
    /// Pair Vulkan/SPIR-V with cuda:N or hip:N on the same Linux PCI device.
    #[arg(long, conflicts_with = "list")]
    compare: Option<DeviceSelector>,
    /// Write JSON to a new file instead of stdout.
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Add,
    RmsNorm,
}

#[derive(Clone, Copy)]
struct Case {
    op: Op,
    transposed: bool,
}

struct Fixture {
    data: Box<[f32]>,
    other: Box<[f32]>,
    expected: Box<[f32]>,
}

impl Case {
    fn name(self) -> &'static str {
        match self.op {
            Op::Add => "add",
            Op::RmsNorm => "rms_norm",
        }
    }

    fn side(self) -> usize {
        match self.op {
            Op::Add => 64,
            Op::RmsNorm => 1024,
        }
    }

    fn key(self) -> String {
        let layout = if self.transposed { "-transposed" } else { "" };
        format!("{}-f32-{n}x{n}{layout}", self.name(), n = self.side())
    }

    fn catalog() -> impl Iterator<Item = Self> {
        [Op::Add, Op::RmsNorm]
            .into_iter()
            .flat_map(|op| [false, true].map(move |transposed| Self { op, transposed }))
    }

    // Identical logical FP32 operands for both views and every host. The small
    // portable fixture has its own identity; it isn't the NumPy RNG stream.
    fn fixture(self) -> Fixture {
        let n = self.side();
        let mut state = 141u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 - 8388608.) / 4194304.
        };
        let mut x: Box<[_]> = (0..n * n).map(|_| next()).collect();
        let (rhs, expected): (Box<[_]>, Box<[_]>) = match self.op {
            Op::Add => {
                let rhs: Box<[_]> = (0..x.len()).map(|_| next()).collect();
                let expected = x
                    .iter()
                    .zip(&rhs)
                    .map(|(&a, &b)| (f64::from(a) + f64::from(b)) as f32)
                    .collect();
                (rhs, expected)
            }
            Op::RmsNorm => {
                let weight: Box<[_]> = (0..n).map(|_| 1. + next() * 0.25).collect();
                let mut expected = Vec::with_capacity(x.len());
                for row in x.chunks_exact(n) {
                    let squares: f64 = row.iter().map(|&v| f64::from(v).powi(2)).sum();
                    let rms = (squares / n as f64 + 1e-5).sqrt();
                    expected.extend(
                        row.iter()
                            .zip(&weight)
                            .map(|(&v, &w)| (f64::from(v) / rms * f64::from(w)) as f32),
                    );
                }
                (weight, expected.into_boxed_slice())
            }
        };
        if self.transposed {
            for i in 0..n {
                for j in 0..i {
                    x.swap(i * n + j, j * n + i);
                }
            }
        }
        Fixture {
            data: x,
            other: rhs,
            expected,
        }
    }

    async fn evaluate(self, x: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        match self.op {
            Op::Add => x.add(rhs).await,
            Op::RmsNorm => rms_norm(x, rhs, 1e-5).await,
        }
    }

    async fn check(self, device: &Device, output: Tensor, expected: &[f32]) -> Result<()> {
        ensure!(output.device() == device.as_ref(), "output on wrong device");
        ensure!(
            output.dtype() == DType::F32 && output.layout().dims().eq([self.side(); 2]),
            "unexpected output"
        );
        let host = output.to_device(&Device::Cpu).await?;
        let values = host.as_slice::<f32>()?;
        ensure!(values.len() == expected.len(), "wrong result length");
        for (index, (&got, &want)) in values.iter().zip(expected).enumerate() {
            let limit = match self.op {
                Op::Add => 0.,
                Op::RmsNorm => 1e-6 + 1e-5 * want.abs(),
            };
            ensure!(
                got.is_finite() && want.is_finite() && (got - want).abs() <= limit,
                "element {index}: got {got}, expected {want} within {limit}"
            );
        }
        Ok(())
    }

    async fn measure(self, device: &Device, fixture: &Fixture, probe: bool) -> Result<Value> {
        let n = self.side();
        let Fixture { data, other, expected } = fixture;
        let mut x = Tensor::from_slice_on(data, &[n, n], device).await?;
        if self.transposed {
            x = x.transpose(0, 1)?;
        }
        let shape: &[usize] = if self.op == Op::Add { &[n, n] } else { &[n] };
        let rhs = Tensor::from_slice_on(other, shape, device).await?;
        let operand = if self.op == Op::Add { "rhs" } else { "weight" };
        let mut row = json!({"case":self.key(), "status":"eligible", "shape":[n,n],
            "input_shapes":{"input":[n,n], (operand):shape},
            "strides":{"input":x.layout().strides().collect::<Vec<_>>(), (operand):rhs.layout().strides().collect::<Vec<_>>()},
            "tensor_bytes":(data.len() + other.len() + expected.len()) * size_of::<f32>()});
        // Only a typed capability refusal at admission can skip a case. Once
        // admitted, even losing that same route mid-measurement is a failure.
        let before = match self.evaluate(&x, &rhs).await {
            Err(e) if e.is::<UnsupportedOperation>() => {
                return Ok(json!({"case":self.key(), "status":"unsupported", "reason":format!("{e:#}")}));
            }
            value => value?,
        };
        self.check(device, before, expected).await?;
        if probe {
            return Ok(row);
        }
        for _ in 0..WARMUP {
            black_box(self.evaluate(&x, &rhs).await?);
        }
        device.synchronize().await?;
        // A WGPU pass timestamp measures a prepared dispatch, not a Tensor
        // call. Use the same synchronized wall interval on every backend.
        let mut samples = [0.; SAMPLES];
        for time in &mut samples {
            let start = Instant::now();
            for _ in 0..ITERATIONS {
                black_box(self.evaluate(&x, &rhs).await?);
            }
            device.synchronize().await?;
            *time = start.elapsed().as_secs_f64() * 1e6 / ITERATIONS as f64;
            ensure!(*time > 0., "unresolved wall interval");
        }
        self.check(device, self.evaluate(&x, &rhs).await?, expected).await?;
        samples.sort_unstable_by(f64::total_cmp);
        row["status"] = json!("verified");
        row["wall_us"] = json!(samples[SAMPLES / 2]);
        row["wall_samples_us"] = json!(samples);
        Ok(row)
    }

    async fn results(self, device: &Device, native: Option<&Device>, probe: bool) -> Value {
        let fixture = self.fixture();
        let measure = async |owner: &Device| {
            self.measure(owner, &fixture, probe)
                .await
                .unwrap_or_else(|error| json!({"case": self.key(), "status":"failed", "reason":format!("{error:#}")}))
        };
        let mut row = measure(device).await;
        if let Some(native) = native {
            let reference = measure(native).await;
            if let (Some(wall), Some(baseline)) = (row["wall_us"].as_f64(), reference["wall_us"].as_f64()) {
                row["wgpu_over_native"] = json!(wall / baseline);
            }
            row["native"] = reference;
        }
        row
    }
}

fn shader_archives(module: &clumsy_kernels::Module) -> Value {
    clumsy_kernels::catalogue::with_variant(module, provider::KEY, |_, variant| {
        let shaders = variant.and_then(clumsy_kernels::Variant::shaders);
        json!({"spirv": shaders.is_some(), "wgsl": shaders.is_some_and(|s| s.wgsl.is_some())})
    })
}

fn adapter(device: &Device, ordinal: usize) -> Result<Value> {
    let Device::Dynamic(owner) = device else {
        bail!("expected WGPU")
    };
    let info = provider::adapter_info(owner.erased()).context("not a WGPU device")?;
    let limits = provider::device_limits(owner.erased()).context("missing WGPU limits")?;
    let features = provider::device_features(owner.erased()).context("missing WGPU features")?;
    let shader = if features.contains(provider::SHADER_PASSTHROUGH) {
        "SPIR-V"
    } else {
        "WGSL"
    };
    Ok(
        json!({"backend":"wgpu", "ordinal":ordinal, "name":info.name, "api":format!("{:?}",info.backend),
        "driver":info.driver, "driver_info":info.driver_info, "pci":info.device_pci_bus_id,
        "vendor_id":info.vendor, "device_id":info.device, "shader":shader,
        "timestamp_query":features.contains(provider::TIMESTAMP_QUERY),
        "max_workgroup_invocations":limits.max_compute_invocations_per_workgroup,
        "max_storage_binding_bytes":limits.max_storage_buffer_binding_size}),
    )
}

fn native_info(device: &Device) -> Result<Value> {
    match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(owner) => {
            let (major, minor) = owner.gpu().compute_capability;
            Ok(
                json!({"backend":"cuda", "ordinal":owner.ordinal(), "pci":owner.context().pci_bus_id()?,
                "target":format!("sm_{major}{minor}"), "driver":format!("CUDA driver API {}", owner.context().driver_version()?)}),
            )
        }
        #[cfg(all(feature = "hip", target_os = "linux"))]
        Device::Hip(owner) => Ok(
            json!({"backend":"hip", "ordinal":owner.ordinal(), "pci":owner.context().pci_bus_id()?,
            "target":owner.context().gfx_arch()?, "driver":format!("HIP runtime {}", owner.context().runtime_version()?)}),
        ),
        _ => bail!("expected a native Linux GPU"),
    }
}

fn check_pair(card: &Value, native: &Value) -> Result<()> {
    ensure!(
        card["api"] == "Vulkan" && card["shader"] == "SPIR-V",
        "comparison requires Vulkan/SPIR-V"
    );
    ensure!(
        matches!(
            (card["vendor_id"].as_u64(), native["backend"].as_str()),
            (Some(0x10de), Some("cuda")) | (Some(0x1002), Some("hip"))
        ),
        "comparison requires NVIDIA for CUDA or AMD for HIP"
    );
    let pci = card["pci"]
        .as_str()
        .filter(|s| !s.is_empty())
        .context("adapter reported no PCI bus ID")?;
    let other = native["pci"].as_str().context("missing native PCI bus ID")?;
    ensure!(
        pci.eq_ignore_ascii_case(other),
        "different physical devices: WGPU {pci}, native {other}"
    );
    Ok(())
}

async fn run(args: &Options, report: &mut Value) -> Result<()> {
    if args.list {
        return Ok(());
    }
    let selected = args.run.as_deref().unwrap_or("all");
    let cases: Box<[_]> = Case::catalog()
        .filter(|c| selected == "all" || selected == c.name() || selected == c.key())
        .collect();
    ensure!(!cases.is_empty(), "unknown workload {selected:?}; see --list");
    ensure!(
        env::var_os("CLUMSY_CONFIG").is_none() && env::var_os("CLUMSY_CONFIG_SET").is_none(),
        "unset CLUMSY_CONFIG and CLUMSY_CONFIG_SET for fixed-policy measurements"
    );
    if let Some(selector) = args.compare {
        ensure!(
            cfg!(target_os = "linux") && selector != DeviceSelector::Cpu && selector.is_compiled(),
            "--compare needs a compiled Linux CUDA or HIP backend"
        );
        // Both owners retain the same DeviceReservation slot when given the
        // same absolute path. Backend-specific default locks do not do that.
        ensure!(
            env::var("CLUMSY_DEVICE_LOCK").as_deref() == Ok("wait") && env::var_os("CLUMSY_DEVICE_LOCK_PATH").is_some(),
            "set CLUMSY_DEVICE_LOCK=wait and CLUMSY_DEVICE_LOCK_PATH to the native card's lock"
        );
    }
    let _strict = transfer::auto_transfer_scope(false);
    let device = Device::dynamic("wgpu", &format!("adapter={}", args.adapter))?;
    report["card"] = adapter(&device, args.adapter)?;
    report["workload"] = json!(selected);
    let native = args.compare.map(DeviceSelector::open_with_env_images).transpose()?;
    if let Some(owner) = &native {
        let info = native_info(owner)?;
        report["compare"] = json!(format!(
            "{}:{}",
            info["backend"].as_str().context("no backend")?,
            info["ordinal"]
        ));
        report["native"] = info;
        check_pair(&report["card"], &report["native"])?;
    }
    let mut rows = Vec::new();
    for &case in &cases {
        rows.push(case.results(&device, native.as_ref(), args.probe).await);
    }
    report["rows"] = Value::Array(rows);
    let mut measured = false;
    for row in report["rows"].as_array().context("missing rows")? {
        for (backend, result) in [("wgpu", row), ("native", &row["native"])] {
            ensure!(
                result["status"] != "failed",
                "{backend} {}: {}",
                result["case"],
                result["reason"]
            );
            measured |= result["status"] == "verified";
        }
    }
    ensure!(args.probe || measured, "no supported cases selected");
    Ok(())
}

fn main() -> Result<ExitCode> {
    let args = Options::parse();
    ensure!(
        args.list || args.probe || args.run.is_some(),
        "select --list, --probe or --run"
    );
    let output = args.output.as_ref().map(File::create_new).transpose()?;
    let backends = [
        "wgpu",
        #[cfg(feature = "cuda")]
        "cuda",
        #[cfg(feature = "hip")]
        "hip",
    ];
    let mut archives = json!({});
    for module in [
        provider::binary_module(),
        provider::data_module(),
        provider::reduce_module(),
    ] {
        archives[module.name()] = shader_archives(&module);
    }
    let mut report = json!({
        "format":"clumsy-bench/v1", "revision":option_env!("CLUMSY_BUILD_REVISION").unwrap_or("unknown"),
        "os":env::consts::OS, "arch":env::consts::ARCH, "debug_assertions":cfg!(debug_assertions),
        "backends":backends, "cases":Case::catalog().map(Case::key).collect::<Vec<_>>(),
        "shader_archives":archives,
        "fixture":"fp32-lcg-141-v1", "numerical_policy":format!("{:?}",clumsy_compute::ops::NumericalPolicy::default()),
        "clock":"synchronized-wall", "scope":"tensor-call", "warmup":WARMUP, "iterations":ITERATIONS, "samples":SAMPLES,
    });
    let result = clumsy_runtime::block_on(run(&args, &mut report));
    if let Err(error) = &result {
        eprintln!("{error:#}");
        report["error"] = json!(format!("{error:#}"));
    }
    if let Some(file) = output {
        serde_json::to_writer_pretty(file, &report)?;
    } else {
        println!("{report:#}");
    }
    Ok(if result.is_ok() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_checks_both_views_against_the_same_logical_inputs() -> Result<()> {
        clumsy_runtime::block_on(async {
            for op in [Op::Add, Op::RmsNorm] {
                let case = Case { op, transposed: false };
                let transposed = Case {
                    transposed: true,
                    ..case
                };
                let a = case.fixture();
                let b = transposed.fixture();
                assert_eq!(a.expected, b.expected);
                assert_eq!(a.other, b.other);
                assert_eq!(a.data[1], b.data[case.side()]);
                for (view, fixture, strides) in [(case, &a, [case.side(), 1]), (transposed, &b, [1, case.side()])] {
                    let row = view.measure(&Device::Cpu, fixture, true).await?;
                    assert_eq!(row["status"], "eligible");
                    assert_eq!(row["strides"]["input"], json!(strides));
                    assert!(row.get("wall_us").is_none());
                }
            }
            Ok(())
        })
    }

    #[test]
    fn invalid_output_is_an_error_not_a_capability_refusal() {
        clumsy_runtime::block_on(async {
            let case = Case {
                op: Op::Add,
                transposed: false,
            };
            let mut fixture = case.fixture();
            for wrong in [f32::NAN, 10.] {
                fixture.expected[1] = wrong;
                let error = case.measure(&Device::Cpu, &fixture, true).await.unwrap_err();
                assert!(error.to_string().contains("element 1"), "{error:#}");
            }
        })
    }

    #[test]
    fn catalogue_name_alone_does_not_imply_embedded_shaders() {
        let missing = clumsy_kernels::Module::new("binary");
        assert_eq!(shader_archives(&missing), json!({"spirv":false, "wgsl":false}));
    }

    #[test]
    fn ordinals_do_not_establish_a_pair() {
        let mut card =
            json!({"api":"Vulkan", "shader":"SPIR-V", "vendor_id":0x10de, "pci":"0000:0a:00.0", "ordinal":1});
        let mut native = json!({"backend":"cuda", "pci":"0000:0A:00.0", "ordinal":0});
        assert!(check_pair(&card, &native).is_ok());
        card["vendor_id"] = json!(0x1002);
        assert!(check_pair(&card, &native).is_err());
        native["backend"] = json!("hip");
        assert!(check_pair(&card, &native).is_ok());
        native["ordinal"] = json!(1);
        for pci in ["", "0000:0a:00.1", "0001:0a:00.0"] {
            native["pci"] = json!(pci);
            assert!(check_pair(&card, &native).is_err());
        }
    }
}
