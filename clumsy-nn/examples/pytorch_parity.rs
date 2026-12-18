//! Standalone forward parity runner; see tools/pytorch-parity.md. Not a cargo test.
use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Result,
    Tensor,
    npy,
};
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::normalization::{
    layer_norm,
    rms_norm,
};
use clumsy_tensor::operation::reduction;
use clumsy_tensor::operation::sorting;
use clumsy_tensor::operation::spatial;
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    path::{
        Path,
        PathBuf,
    },
};

#[derive(Deserialize)]
struct Suite {
    version: u32,
    provenance: serde_json::Value,
    cases: Vec<Case>,
}
#[derive(Deserialize)]
struct Case {
    name: String,
    op: Operation,
    inputs: BTreeMap<String, PathBuf>,
    expected: BTreeMap<String, PathBuf>,
    eps: Option<f64>,
    kernel: Option<[usize; 2]>,
    stride: Option<[usize; 2]>,
    size: Option<[usize; 2]>,
    align_corners: Option<bool>,
    atol: f64,
    rtol: f64,
    convolution: Option<Convolution>,
    axis: Option<usize>,
    descending: Option<bool>,
    probability: Option<f64>,
    #[serde(default)]
    allow_nonfinite: bool,
}
#[derive(Deserialize)]
struct Convolution {
    stride: Vec<usize>,
    dilation: Vec<usize>,
    padding: Vec<usize>,
    output_padding: Vec<usize>,
    groups: usize,
}
#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Operation {
    RmsNorm,
    LayerNorm,
    Softmax,
    Sum,
    Matmul,
    Rsqrt,
    Silu,
    Sigmoid,
    Relu,
    MaxPool2d,
    Bilinear2d,
    Amin,
    Amax,
    Argmin,
    Argmax,
    GeluErf,
    GeluTanh,
    Tanh,
    Erf,
    Sqrt,
    Reciprocal,
    Exp,
    Log,
    Sin,
    Cos,
    Abs,
    Neg,
    Square,
    Ceil,
    Floor,
    Round,
    Sign,
    Add,
    Sub,
    Mul,
    Div,
    CrossEntropy,
    Conv1d,
    Conv2d,
    ConvTranspose1d,
    ConvTranspose2d,
    AvgPool2d,
    Nearest2d,
    IndexSelect,
    Gather,
    Scatter,
    ScatterAdd,
    IndexAdd,
    SortKeys,
    Sort,
    Argsort,
    Dropout,
}
enum HostValues {
    Float(Vec<f32>),
    Double(Vec<f64>),
    Index(Vec<u32>),
}
struct HostTensor {
    shape: Vec<usize>,
    values: HostValues,
}
struct CaseRun {
    actual: HostTensor,
    expected: HostTensor,
}

async fn input(root: &Path, case: &Case, name: &str, device: &Device) -> Result<Tensor> {
    let path = case.inputs.get(name).with_context(|| format!("missing input {name}"))?;
    let value = npy::load(root.join(path), device).await?;
    ensure!(
        matches!(value.dtype(), DType::F32 | DType::F64)
            || (matches!(name, "targets" | "indices") && value.dtype() == DType::I64),
        "input {name} must be F32/F64 or I64 targets/indices, got {:?}",
        value.dtype()
    );
    Ok(value)
}

async fn host(value: Tensor) -> Result<HostTensor> {
    let shape = value.layout().dims().collect();
    let value = value.to_device(&Device::Cpu).await?.contiguous().await?;
    let values = match value.dtype() {
        DType::F32 => HostValues::Float(value.as_slice::<f32>()?.to_vec()),
        DType::F64 => HostValues::Double(value.as_slice::<f64>()?.to_vec()),
        DType::U32 => HostValues::Index(value.as_slice::<u32>()?.to_vec()),
        DType::I64 => HostValues::Index(
            value
                .as_slice::<i64>()?
                .iter()
                .map(|&v| u32::try_from(v))
                .collect::<std::result::Result<_, _>>()?,
        ),
        dtype => bail!("output must be F32/F64 or an index tensor, got {dtype:?}"),
    };
    Ok(HostTensor { shape, values })
}

async fn prepare(root: &Path, case: &Case, device: &Device) -> Result<BTreeMap<String, Tensor>> {
    let mut values = BTreeMap::new();
    for name in case.inputs.keys() {
        values.insert(name.clone(), input(root, case, name, device).await?);
    }
    Ok(values)
}

async fn evaluate(case: &Case, values: &BTreeMap<String, Tensor>) -> Result<Tensor> {
    let get = |name: &str| values.get(name).with_context(|| format!("missing input {name}"));
    let x = get("input")?;
    Ok(match case.op {
        Operation::RmsNorm | Operation::LayerNorm => {
            let eps = case.eps.context("normalization requires eps")?;
            ensure!(eps.is_finite() && eps >= 0., "eps must be finite and nonnegative");
            if case.op == Operation::LayerNorm {
                layer_norm(x, get("weight")?, get("bias")?, eps).await?
            } else {
                rms_norm(x, get("weight")?, eps).await?
            }
        }
        Operation::Softmax => x.softmax(-1).await?,
        Operation::Rsqrt => x.rsqrt().await?,
        Operation::Silu => x.silu().await?,
        Operation::Sigmoid => x.sigmoid().await?,
        Operation::Relu => x.relu().await?,
        Operation::GeluErf => x.gelu_erf().await?,
        Operation::GeluTanh => {
            x.apply(clumsy_compute::ops::Gelu::new(clumsy_compute::ops::GeluVariant::Tanh))
                .await?
        }
        Operation::Tanh => x.tanh().await?,
        Operation::Erf => x.erf().await?,
        Operation::Sqrt => x.sqrt().await?,
        Operation::Reciprocal => x.recip().await?,
        Operation::Exp => x.exp().await?,
        Operation::Log => x.log().await?,
        Operation::Sin => x.sin().await?,
        Operation::Cos => x.cos().await?,
        Operation::Abs => x.abs().await?,
        Operation::Neg => x.neg().await?,
        Operation::Square => x.sqr().await?,
        Operation::Ceil => x.ceil().await?,
        Operation::Floor => x.floor().await?,
        Operation::Round => x.round().await?,
        Operation::Sign => x.sign().await?,
        Operation::Add => x.add(get("rhs")?).await?,
        Operation::Sub => x.sub(get("rhs")?).await?,
        Operation::Mul => x.mul(get("rhs")?).await?,
        Operation::Div => x.div(get("rhs")?).await?,
        Operation::CrossEntropy => cross_entropy(x, get("targets")?, -1, Reduction::None).await?,
        Operation::Conv1d | Operation::Conv2d | Operation::ConvTranspose1d | Operation::ConvTranspose2d => {
            let c = case
                .convolution
                .as_ref()
                .context("convolution requires configuration")?;
            let rank = if matches!(case.op, Operation::Conv1d | Operation::ConvTranspose1d) {
                1
            } else {
                2
            };
            ensure!(
                [&c.stride, &c.dilation, &c.padding, &c.output_padding]
                    .iter()
                    .all(|v| v.len() == rank),
                "convolution configuration rank mismatch"
            );
            let weight = get("weight")?;
            match case.op {
                Operation::Conv1d => {
                    spatial::conv1d(
                        x,
                        weight,
                        clumsy_tensor::Conv1dConfig {
                            stride: c.stride[0],
                            dilation: c.dilation[0],
                            padding: clumsy_tensor::Conv1dPadding::Explicit([c.padding[0]; 2]),
                            groups: c.groups,
                        },
                    )
                    .await?
                }
                Operation::ConvTranspose1d => {
                    spatial::conv_transpose1d(
                        x,
                        weight,
                        clumsy_tensor::ConvTranspose1dConfig {
                            stride: c.stride[0],
                            dilation: c.dilation[0],
                            padding: [c.padding[0]; 2],
                            output_padding: c.output_padding[0],
                            groups: c.groups,
                        },
                    )
                    .await?
                }
                Operation::Conv2d => {
                    spatial::conv2d(
                        x,
                        weight,
                        clumsy_tensor::Conv2dConfig {
                            stride: [c.stride[0], c.stride[1]],
                            dilation: [c.dilation[0], c.dilation[1]],
                            padding: [[c.padding[0]; 2], [c.padding[1]; 2]],
                            groups: c.groups,
                        },
                    )
                    .await?
                }
                _ => {
                    spatial::conv_transpose2d(
                        x,
                        weight,
                        clumsy_tensor::ConvTranspose2dConfig {
                            stride: [c.stride[0], c.stride[1]],
                            dilation: [c.dilation[0], c.dilation[1]],
                            padding: [[c.padding[0]; 2], [c.padding[1]; 2]],
                            output_padding: [c.output_padding[0], c.output_padding[1]],
                            groups: c.groups,
                        },
                    )
                    .await?
                }
            }
        }
        Operation::IndexSelect => {
            x.index_select(get("indices")?, case.axis.context("index_select requires axis")?)
                .await?
        }
        Operation::Gather => {
            x.gather(get("indices")?, case.axis.context("gather requires axis")?)
                .await?
        }
        Operation::Scatter => {
            x.scatter(
                get("indices")?,
                get("source")?,
                case.axis.context("scatter requires axis")?,
            )
            .await?
        }
        Operation::ScatterAdd => {
            x.scatter_add(
                get("indices")?,
                get("source")?,
                case.axis.context("scatter_add requires axis")?,
            )
            .await?
        }
        Operation::IndexAdd => {
            x.index_add(
                get("indices")?,
                get("source")?,
                case.axis.context("index_add requires axis")?,
            )
            .await?
        }
        Operation::SortKeys | Operation::Sort | Operation::Argsort => {
            let sort = clumsy_tensor::Sort {
                order: if case.descending.context("sort requires descending")? {
                    clumsy_tensor::SortOrder::Desc
                } else {
                    clumsy_tensor::SortOrder::Asc
                },
                stability: clumsy_tensor::SortStability::Stable,
            };
            match case.op {
                Operation::SortKeys => sorting::sort_values(x, -1, sort).await?,
                Operation::Sort => sorting::sort(x, -1, sort).await?.0,
                _ => sorting::argsort(x, -1, sort).await?,
            }
        }
        Operation::Dropout => {
            clumsy_tensor::DropoutReplay::new(
                19,
                0,
                x.numel(),
                case.probability.context("dropout requires probability")?,
            )?
            .apply(x)
            .await?
        }
        Operation::AvgPool2d => {
            spatial::avg_pool2d(
                x,
                clumsy_tensor::Pool2dConfig {
                    kernel: case.kernel.context("avg_pool2d requires kernel")?,
                    stride: case.stride.context("avg_pool2d requires stride")?,
                },
            )
            .await?
        }
        Operation::Nearest2d => spatial::upsample_nearest2d(x, case.size.context("nearest2d requires size")?).await?,
        Operation::MaxPool2d => {
            spatial::max_pool2d(
                x,
                clumsy_tensor::Pool2dConfig {
                    kernel: case.kernel.context("max_pool2d requires kernel")?,
                    stride: case.stride.context("max_pool2d requires stride")?,
                },
            )
            .await?
        }
        Operation::Bilinear2d => {
            spatial::upsample_bilinear2d(
                x,
                case.size.context("bilinear2d requires size")?,
                case.align_corners.context("bilinear2d requires align_corners")?,
            )
            .await?
        }
        Operation::Sum | Operation::Amin | Operation::Amax => {
            let mut shape = x.layout().dims().collect::<Vec<_>>();
            *shape
                .last_mut()
                .context("last-dimension reduction requires rank >= 1")? = 1;
            match case.op {
                Operation::Sum => reduction::sum_to_shape(x, &shape).await?,
                Operation::Amin => reduction::min_to_shape(x, &shape).await?,
                _ => reduction::max_to_shape(x, &shape).await?,
            }
        }
        Operation::Argmin => {
            x.argmin(x.layout().rank().checked_sub(1).context("argmin requires rank >= 1")?)
                .await?
        }
        Operation::Argmax => {
            x.argmax(x.layout().rank().checked_sub(1).context("argmax requires rank >= 1")?)
                .await?
        }
        Operation::Matmul => x.matmul(get("rhs")?, None).await?,
    })
}

async fn run_case(root: &Path, case: &Case, backend: &str, device: &Device) -> Result<CaseRun> {
    let actual = evaluate(case, &prepare(root, case, device).await?).await?;
    ensure!(
        actual.device() == device.as_ref(),
        "operation returned output on the wrong device"
    );
    let expected = case
        .expected
        .get(backend)
        .with_context(|| format!("missing PyTorch {backend} reference"))?;
    let actual = host(actual).await?;
    let expected = host(npy::load(root.join(expected), &Device::Cpu).await?).await?;
    ensure!(
        actual.shape == expected.shape,
        "output shape {:?} differs from reference {:?}",
        actual.shape,
        expected.shape
    );
    ensure!(
        std::mem::discriminant(&actual.values) == std::mem::discriminant(&expected.values),
        "output kind differs from reference"
    );
    Ok(CaseRun { actual, expected })
}

fn device(backend: &str) -> Result<Device> {
    Ok(match backend {
        "cpu" => Device::Cpu,
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0)?,
        _ => bail!("CUDA execution requires building with --features cuda"),
    })
}

async fn run_backend(root: &Path, suite: &Suite, backend: &str) -> Result<Vec<Result<CaseRun>>> {
    let device = device(backend)?;
    let mut results = Vec::new();
    for case in &suite.cases {
        results.push(
            run_case(root, case, backend, &device)
                .await
                .with_context(|| format!("{} on {backend}", case.name)),
        );
    }
    Ok(results)
}

async fn benchmark(
    root: &Path,
    suite: &Suite,
    backend: &str,
    warmup: usize,
    samples: usize,
    iterations: usize,
) -> Result<()> {
    let device = device(backend)?;
    for case in &suite.cases {
        if case.op == Operation::Matmul {
            continue;
        }
        let values = prepare(root, case, &device).await?;
        let expected = host(
            npy::load(
                root.join(case.expected.get(backend).context("missing reference")?),
                &Device::Cpu,
            )
            .await?,
        )
        .await?;
        let before = host(evaluate(case, &values).await?).await?;
        ensure!(
            compare(case, &format!("clumsy.{backend}/pytorch.{backend}"), &before, &expected),
            "benchmark correctness failed"
        );
        for _ in 0..warmup {
            std::hint::black_box(evaluate(case, &values).await?);
        }
        device.synchronize().await?;
        #[cfg(feature = "cuda")]
        let mut events = if let Device::Cuda(cuda) = &device {
            Some((cuda.context().new_event(true)?, cuda.context().new_event(true)?))
        } else {
            None
        };
        let (mut wall, mut gpu) = (Vec::new(), Vec::<f64>::new());
        for sample in 0..samples {
            #[cfg(feature = "cuda")]
            let label = std::ffi::CString::new(format!("parity/{}", case.name))?;
            #[cfg(feature = "cuda")]
            let _span = clumsy_tensor::profiling::Span::start(&label, sample as u64);
            let _ = sample;
            let start = std::time::Instant::now();
            #[cfg(feature = "cuda")]
            if let (Some((start, _)), Device::Cuda(cuda)) = (&mut events, &device) {
                start.record(cuda.stream())?;
            }
            for _ in 0..iterations {
                std::hint::black_box(evaluate(case, &values).await?);
            }
            #[cfg(feature = "cuda")]
            if let (Some((_, end)), Device::Cuda(cuda)) = (&mut events, &device) {
                end.record(cuda.stream())?;
            }
            device.synchronize().await?;
            wall.push(start.elapsed().as_secs_f64() * 1e6 / iterations as f64);
            #[cfg(feature = "cuda")]
            if let Some((start, end)) = &events {
                gpu.push(f64::from(start.elapsed_ms(end)?) * 1000. / iterations as f64);
            }
        }
        let after = host(evaluate(case, &values).await?).await?;
        ensure!(
            compare(
                case,
                &format!("clumsy.{backend}/pytorch.{backend}[after-timing]"),
                &after,
                &expected
            ),
            "post-benchmark correctness failed"
        );
        wall.sort_by(f64::total_cmp);
        gpu.sort_by(f64::total_cmp);
        println!(
            "PYTORCH_BENCH {}",
            serde_json::json!({"framework":"clumsy","case":case.name,"device":backend,
            "shape":before.shape,"warmup":warmup,"samples":samples,"iterations":iterations,
            "wall_us":wall[samples/2],"wall_samples_us":wall,"event_us":gpu.get(samples/2),"event_samples_us":gpu,
            "scope":"tensor-call; inputs resident; output allocation included; CUDA events may include host submission gaps"})
        );
    }
    Ok(())
}

macro_rules! float_comparison {
    ($name:ident,$float:ty) => {
        fn $name(case: &Case, label: &str, actual: &[$float], expected: &[$float]) -> bool {
            fn value_range(values: &[$float]) -> ($float, $float, usize, usize) {
                let (mut min, mut max, mut nan, mut inf) = (<$float>::INFINITY, <$float>::NEG_INFINITY, 0, 0);
                for &value in values {
                    if value.is_nan() {
                        nan += 1;
                    } else if value.is_infinite() {
                        inf += 1;
                    } else {
                        min = min.min(value);
                        max = max.max(value);
                    }
                }
                if min == <$float>::INFINITY {
                    min = <$float>::NAN;
                    max = <$float>::NAN;
                }
                (min, max, nan, inf)
            }

            if actual.len() != expected.len() {
                return false;
            }
            let (mut failed, mut different, mut worst, mut worst_scaled) = (0usize, 0usize, 0usize, 0usize);
            let (mut max_abs, mut max_scaled, mut mean_square) = (0. as $float, 0. as $float, 0. as $float);
            let count = actual.len();
            for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                different += usize::from(a.to_bits() != b.to_bits());
                let finite = a.is_finite() && b.is_finite();
                let matched_nonfinite = case.allow_nonfinite && (a == b || (a.is_nan() && b.is_nan()));
                let error = if finite {
                    (a - b).abs()
                } else if matched_nonfinite {
                    0.
                } else {
                    <$float>::INFINITY
                };
                let bound = case.atol as $float + case.rtol as $float * b.abs();
                let scaled = if error == 0. {
                    0.
                } else if finite {
                    error / bound
                } else {
                    <$float>::INFINITY
                };
                if (!finite && !matched_nonfinite) || error > bound {
                    failed += 1;
                }
                if error > max_abs {
                    max_abs = error;
                    worst = index;
                }
                if scaled > max_scaled {
                    max_scaled = scaled;
                    worst_scaled = index;
                }
                mean_square += error * error / count as $float;
            }
            let a = actual.get(worst).copied().unwrap_or(0.);
            let b = expected.get(worst).copied().unwrap_or(0.);
            let sa = actual.get(worst_scaled).copied().unwrap_or(0.);
            let sb = expected.get(worst_scaled).copied().unwrap_or(0.);
            let (a_min, a_max, a_nan, a_inf) = value_range(actual);
            let (b_min, b_max, b_nan, b_inf) = value_range(expected);
            println!(
                concat!(
                    "{} case={} pair={} n={} different_bits={} failed={} max_abs={:.8e} rms={:.8e}",
                    " worst_flat={} actual={:.8e} expected={:.8e} atol={:.2e} rtol={:.2e}",
                    " max_scaled={:.8e} worst_scaled_flat={} scaled_actual={:.8e} scaled_expected={:.8e}",
                    " actual_min={:.8e} actual_max={:.8e} actual_nan={} actual_inf={}",
                    " expected_min={:.8e} expected_max={:.8e} expected_nan={} expected_inf={}"
                ),
                if failed == 0 { "PASS" } else { "FAIL" },
                case.name,
                label,
                count,
                different,
                failed,
                max_abs,
                mean_square.sqrt(),
                worst,
                a,
                b,
                case.atol,
                case.rtol,
                max_scaled,
                worst_scaled,
                sa,
                sb,
                a_min,
                a_max,
                a_nan,
                a_inf,
                b_min,
                b_max,
                b_nan,
                b_inf
            );
            failed == 0
        }
    };
}
float_comparison!(compare_f32, f32);
float_comparison!(compare_f64, f64);

fn compare(case: &Case, label: &str, actual: &HostTensor, expected: &HostTensor) -> bool {
    if actual.shape != expected.shape {
        println!(
            "FAIL case={} pair={label} shape={:?} expected_shape={:?}",
            case.name, actual.shape, expected.shape
        );
        return false;
    }
    match (&actual.values, &expected.values) {
        (HostValues::Float(a), HostValues::Float(b)) => compare_f32(case, label, a, b),
        (HostValues::Double(a), HostValues::Double(b)) => compare_f64(case, label, a, b),
        (HostValues::Index(a), HostValues::Index(b)) => {
            let failed = a.iter().zip(b).filter(|(a, b)| a != b).count() + a.len().abs_diff(b.len());
            println!(
                "{} case={} pair={label} n={} failed={} comparison=exact-index",
                if failed == 0 { "PASS" } else { "FAIL" },
                case.name,
                a.len(),
                failed
            );
            failed == 0
        }
        _ => {
            println!("FAIL case={} pair={label} output kind mismatch", case.name);
            false
        }
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let Some(root) = args.next() else {
        bail!("usage: pytorch_parity <suite-directory> [--device cpu|cuda|both]");
    };
    if root == "--help" || root == "-h" {
        println!(
            "usage: pytorch_parity <suite-directory> [--device cpu|cuda|both] [--bench] [--case NAME] [--warmup N] [--samples N] [--iterations N]\nDefault: cpu. CUDA uses device 0. Parity runs CPU/CUDA concurrently; benchmarks run sequentially and exclude GEMM.\nCUDA/PyTorch CUDA parity is required. CPU and cross-device numerical comparisons are diagnostic; execution/data errors always fail."
        );
        return Ok(());
    }
    let root = PathBuf::from(root);
    let mut selection = "cpu".to_owned();
    let (mut bench, mut selected) = (false, None);
    let (mut warmup, mut samples, mut iterations) = (10usize, 15usize, 50usize);
    while let Some(option) = args.next() {
        if option == "--bench" {
            bench = true;
            continue;
        }
        let value = args
            .next()
            .context("option requires a value")?
            .into_string()
            .map_err(|_| anyhow::anyhow!("invalid option value"))?;
        match option.to_str() {
            Some("--device") => selection = value,
            Some("--case") => selected = Some(value),
            Some("--warmup") => warmup = value.parse()?,
            Some("--samples") => samples = value.parse()?,
            Some("--iterations") => iterations = value.parse()?,
            _ => bail!("unknown option {option:?}"),
        }
    }
    ensure!(samples > 0 && iterations > 0, "samples and iterations must be positive");
    let backends = match selection.as_str() {
        "cpu" => vec!["cpu"],
        "cuda" => vec!["cuda"],
        "both" => vec!["cpu", "cuda"],
        _ => bail!("device must be cpu, cuda, or both"),
    };
    ensure!(
        cfg!(feature = "cuda") || !backends.contains(&"cuda"),
        "CUDA execution requires building with --features cuda"
    );
    let mut suite: Suite =
        serde_json::from_slice(&std::fs::read(root.join("manifest.json")).context("reading manifest.json")?)?;
    if let Some(selected) = selected {
        suite.cases.retain(|case| case.name == selected);
    }
    ensure!(suite.version == 1, "unsupported suite version {}", suite.version);
    ensure!(!suite.cases.is_empty(), "suite has no cases");
    for case in &suite.cases {
        ensure!(
            case.atol.is_finite() && case.atol >= 0. && case.rtol.is_finite() && case.rtol >= 0.,
            "{}: tolerances must be finite and nonnegative",
            case.name
        );
    }
    println!(
        "PYTORCH_PARITY cases={} devices={selection} cublaslt={} numerical_policy={:?} reference={}",
        suite.cases.len(),
        cfg!(feature = "cublaslt"),
        clumsy_compute::ops::NumericalPolicy::default(),
        suite.provenance
    );
    if bench {
        ensure!(
            suite.cases.iter().any(|case| case.op != Operation::Matmul),
            "no non-GEMM cases selected"
        );
        for backend in backends {
            clumsy_runtime::block_on(benchmark(&root, &suite, backend, warmup, samples, iterations))?;
        }
        return Ok(());
    }
    // Each worker owns its device and runtime. Only host values cross the join.
    let runs = std::thread::scope(|scope| {
        let handles = backends
            .iter()
            .map(|&backend| {
                let root = &root;
                let suite = &suite;
                (
                    backend,
                    scope.spawn(move || clumsy_runtime::block_on(run_backend(root, suite, backend))),
                )
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|(backend, handle)| {
                let result = handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("{backend} worker panicked"))?;
                Ok((backend, result))
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let (mut checks, mut failures, mut errors, mut diagnostic_failures, mut reference_drift) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    for (backend, result) in &runs {
        match result {
            Err(error) => {
                errors += 1;
                println!("ERROR backend={backend} {error:#}");
            }
            Ok(results) => {
                for (case, result) in suite.cases.iter().zip(results) {
                    match result {
                        Err(error) => {
                            errors += 1;
                            println!("ERROR {error:#}");
                        }
                        Ok(run) => {
                            let required = *backend == "cuda";
                            if required {
                                checks += 1;
                            }
                            let label = format!(
                                "clumsy.{backend}/pytorch.{backend}{}",
                                if required { "" } else { "[diagnostic]" }
                            );
                            if !compare(case, &label, &run.actual, &run.expected) {
                                if required {
                                    failures += 1;
                                } else {
                                    diagnostic_failures += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if runs.len() == 2
        && let (Ok(cpu), Ok(cuda)) = (&runs[0].1, &runs[1].1)
    {
        for ((case, cpu), cuda) in suite.cases.iter().zip(cpu).zip(cuda) {
            if let (Ok(cpu), Ok(cuda)) = (cpu, cuda) {
                if !compare(case, "clumsy.cpu/pytorch.cuda[diagnostic]", &cpu.actual, &cuda.expected) {
                    diagnostic_failures += 1;
                }
                if !compare(case, "clumsy.cpu/clumsy.cuda[diagnostic]", &cpu.actual, &cuda.actual) {
                    diagnostic_failures += 1;
                }
                if !compare(
                    case,
                    "pytorch.cpu/pytorch.cuda[reference-only]",
                    &cpu.expected,
                    &cuda.expected,
                ) {
                    reference_drift += 1;
                }
            }
        }
    }
    println!(
        "PYTORCH_PARITY_SUMMARY cases={} checks={checks} failures={failures} errors={errors} diagnostic_failures={diagnostic_failures} reference_drift={reference_drift}",
        suite.cases.len()
    );
    ensure!(
        failures == 0 && errors == 0,
        "parity failed: {failures} comparisons, {errors} execution/data errors"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn comparison_preserves_finite_gate_and_exact_indices() {
        let mut case: Case = serde_json::from_value(serde_json::json!({
            "name":"comparison","op":"amin","inputs":{},"expected":{},"atol":0.,"rtol":0.
        }))
        .unwrap();
        let float = |values: Vec<f32>| HostTensor {
            shape: vec![values.len()],
            values: HostValues::Float(values),
        };
        let expected = float(vec![f32::NAN, f32::INFINITY, 1.]);
        assert!(!compare(&case, "strict", &expected, &expected));
        case.allow_nonfinite = true;
        assert!(compare(&case, "admitted", &expected, &expected));
        for actual in [
            vec![0., f32::INFINITY, 1.],
            vec![f32::NAN, f32::NEG_INFINITY, 1.],
            vec![f32::NAN, f32::INFINITY, 1. + f32::EPSILON],
        ] {
            assert!(!compare(&case, "mismatch", &float(actual), &expected));
        }
        let index = |value| HostTensor {
            shape: vec![1],
            values: HostValues::Index(vec![value]),
        };
        assert!(compare(&case, "index", &index(u32::MAX), &index(u32::MAX)));
        assert!(!compare(&case, "index", &index(u32::MAX - 1), &index(u32::MAX)));
        let double = |value| HostTensor {
            shape: vec![1],
            values: HostValues::Double(vec![value]),
        };
        assert!(compare(&case, "f64", &double(1.), &double(1.)));
        assert!(!compare(
            &case,
            "f64-not-narrowed",
            &double(1. + f64::EPSILON),
            &double(1.)
        ));
        assert!(!compare(&case, "dtype", &double(1.), &float(vec![1.])));
    }
}
