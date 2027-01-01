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
use clumsy_tensor::{
    BF16,
    Cast,
    CastImpl,
    F16,
    TensorElement,
};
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
    /// (start, length) of the logical input columns in a padded NPY matrix.
    input_columns: Option<[usize; 2]>,
    /// Restore the last two axes of weights saved as contiguous `[..., N, K]`.
    #[serde(default)]
    transpose_rhs: bool,
    /// NumPy has no native BF16: the input and reference files hold its U16 bits.
    #[serde(default)]
    bf16_bits: bool,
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
    Maximum,
    Minimum,
    Fma,
    Where,
    Clamp,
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
    Float(DType, Box<[f32]>),
    Double(Vec<f64>),
    Index(Vec<u32>),
}
impl HostValues {
    fn floats<T: TensorElement + CastImpl<f32>>(values: &[T]) -> Self {
        // Widen only for comparison, retaining the storage type as part of the gate.
        Self::Float(T::DTYPE, values.iter().map(|&x| x.conv::<f32>()).collect())
    }

    fn kind(&self) -> DType {
        match self {
            Self::Float(dtype, _) => *dtype,
            Self::Double(_) => DType::F64,
            Self::Index(_) => DType::U32,
        }
    }
}
struct HostTensor {
    shape: Vec<usize>,
    values: HostValues,
}
struct CaseRun {
    actual: HostTensor,
    expected: HostTensor,
}

async fn load(path: PathBuf, case: &Case, device: &Device) -> Result<Tensor> {
    let value = npy::load(path, device).await?;
    if case.bf16_bits {
        ensure!(value.dtype() == DType::U16, "expected BF16 bits in a U16 array");
        return value.reinterpret(DType::BF16);
    }
    Ok(value)
}

async fn input(root: &Path, case: &Case, name: &str, device: &Device) -> Result<Tensor> {
    let path = case.inputs.get(name).with_context(|| format!("missing input {name}"))?;
    let value = load(root.join(path), case, device).await?;
    ensure!(
        match name {
            "targets" | "indices" => value.dtype() == DType::I64,
            "mask" => value.dtype() == DType::U8,
            _ => matches!(value.dtype(), DType::F16 | DType::BF16 | DType::F32 | DType::F64),
        },
        "input {name} must be F16/BF16/F32/F64, I64 targets/indices or a U8 mask, got {:?}",
        value.dtype()
    );
    if name == "input"
        && let Some([start, length]) = case.input_columns
    {
        return value.narrow(1, start, length);
    }
    if name == "rhs" && case.transpose_rhs {
        return value.transpose(-2, -1);
    }
    Ok(value)
}

async fn host(value: Tensor) -> Result<HostTensor> {
    let shape = value.layout().dims().collect();
    let value = value.to_device(&Device::Cpu).await?.contiguous().await?;
    let values = match value.dtype() {
        DType::F16 => HostValues::floats::<F16>(&value.as_slice::<F16>()?),
        DType::BF16 => HostValues::floats::<BF16>(&value.as_slice::<BF16>()?),
        DType::F32 => HostValues::floats::<f32>(&value.as_slice::<f32>()?),
        DType::F64 => HostValues::Double(value.as_slice::<f64>()?.to_vec()),
        DType::U32 => HostValues::Index(value.as_slice::<u32>()?.to_vec()),
        DType::I64 => HostValues::Index(
            value
                .as_slice::<i64>()?
                .iter()
                .map(|&v| u32::try_from(v))
                .collect::<std::result::Result<_, _>>()?,
        ),
        dtype => bail!("output must be F16/BF16/F32/F64 or an index tensor, got {dtype:?}"),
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
        Operation::Maximum => x.maximum(get("rhs")?).await?,
        Operation::Minimum => x.minimum(get("rhs")?).await?,
        Operation::Where => get("mask")?.where_cond(x, get("rhs")?).await?,
        Operation::Clamp => x.clamp(get("min")?, get("max")?).await?,
        Operation::Fma => {
            use clumsy_compute::ops::{
                Fma,
                Policy,
            };
            let inputs = [x.clone(), get("rhs")?.clone(), get("addend")?.clone()];
            clumsy_tensor::operation::invoke(Fma(Policy::Full), &inputs).await?
        }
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
    let expected = host(load(root.join(expected), case, &Device::Cpu).await?).await?;
    ensure!(
        actual.shape == expected.shape,
        "output shape {:?} differs from reference {:?}",
        actual.shape,
        expected.shape
    );
    ensure!(
        actual.values.kind() == expected.values.kind(),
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

// Keep the sample independent: making it the local parent would inject
// per-dispatch GPU timing events into the batch we are measuring.
#[cfg(feature = "fastrace")]
fn sample_span(device: &Device, case: &str, sample: usize) -> fastrace::Span {
    fastrace::Span::root("parity.sample", fastrace::collector::SpanContext::random()).with_properties(|| {
        [
            ("device", device.to_string()),
            ("case", case.to_owned()),
            ("sample", sample.to_string()),
        ]
    })
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn gpu_samples<B: clumsy_gpu_driver::GpuBackend>(
    stream: &std::rc::Rc<clumsy_gpu_driver::Stream<B>>,
    device: &Device,
    _name: &str,
    samples: usize,
    mut batch: impl AsyncFnMut() -> Result<()>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut start = stream.context().new_event(true)?;
    let mut end = stream.context().new_event(true)?;
    let mut wall = Vec::with_capacity(samples);
    let mut gpu = Vec::with_capacity(samples);
    for _sample in 0..samples {
        #[cfg(feature = "fastrace")]
        let _span = sample_span(device, _name, _sample);
        let now = std::time::Instant::now();
        start.record(stream)?;
        batch().await?;
        end.record(stream)?;
        device.synchronize().await?;
        wall.push(now.elapsed().as_secs_f64() * 1e6);
        gpu.push(f64::from(start.elapsed_ms(&end)?) * 1000.);
    }
    Ok((wall, gpu))
}

#[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
#[path = "pytorch_parity/prepared.rs"]
mod prepared;

fn vendor_counts(device: &Device) -> (u64, u64) {
    #[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
    let counts = |stats: clumsy_gpu_driver::blaslt::Stats| (stats.executions, stats.matrices);
    match device {
        #[cfg(feature = "cublaslt")]
        Device::Cuda(d) => counts(d.vendor_gemm_stats()),
        #[cfg(feature = "hipblaslt")]
        Device::Hip(d) => counts(d.vendor_gemm_stats()),
        _ => (0, 0),
    }
}

struct Timing {
    warmup: usize,
    samples: usize,
    iterations: usize,
    prepared_blas: bool,
}

async fn benchmark(root: &Path, suite: &Suite, backend: &str, ordinal: usize, timing: &Timing) -> Result<()> {
    let Timing {
        warmup,
        samples,
        iterations,
        prepared_blas,
    } = *timing;
    use clumsy_tensor::DeviceSelector;
    let selector = match backend {
        "cpu" => DeviceSelector::Cpu,
        "cuda" => DeviceSelector::Cuda(ordinal),
        "hip" => DeviceSelector::Hip(ordinal),
        _ => bail!("unknown benchmark backend: {backend}"),
    };
    let device = selector.open_with_env_images()?;
    let mut eligible = false;
    for case in &suite.cases {
        let inputs = if prepared_blas { &Device::Cpu } else { &device };
        let values = prepare(root, case, inputs).await?;
        if case.op == Operation::Matmul {
            let lhs = values.get("input").context("missing input")?;
            let rhs = values.get("rhs").context("missing rhs")?;
            let rank = lhs.layout().rank();
            if !matches!(rank, 2 | 3) || rhs.layout().rank() != rank {
                eprintln!(
                    "SKIP {}: matmul timing requires two matrices or two rank-three tensors",
                    case.name
                );
                continue;
            }
        }
        eligible = true;
        let expected = host(
            load(
                root.join(case.expected.get(backend).context("missing reference")?),
                case,
                &Device::Cpu,
            )
            .await?,
        )
        .await?;
        let output_dtype;
        let (mut wall, mut gpu, executions, matrices) = if prepared_blas {
            #[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
            {
                let Some(times) = prepared::measure(&device, case, &values, &expected, timing).await? else {
                    println!("PYTORCH_BENCH_SKIP {}", case.name);
                    continue;
                };
                output_dtype = values["input"].dtype();
                times
            }
            #[cfg(not(any(feature = "cublaslt", feature = "hipblaslt")))]
            bail!("prepared GEMM requires cublaslt or hipblaslt");
        } else {
            let (first, first_matrices) = vendor_counts(&device);
            let output = evaluate(case, &values).await?;
            ensure!(output.device() == device.as_ref(), "benchmark output on wrong device");
            output_dtype = output.dtype();
            let before = host(output).await?;
            ensure!(
                compare(case, &format!("clumsy.{backend}/reference"), &before, &expected),
                "benchmark correctness failed"
            );
            for _ in 0..warmup {
                std::hint::black_box(evaluate(case, &values).await?);
            }
            device.synchronize().await?;
            let batch = async || -> Result<()> {
                for _ in 0..iterations {
                    std::hint::black_box(evaluate(case, &values).await?);
                }
                Ok(())
            };
            let (wall, gpu): (Vec<f64>, Vec<f64>) = match &device {
                #[cfg(feature = "cuda")]
                Device::Cuda(d) => gpu_samples(d.stream(), &device, &case.name, samples, batch).await?,
                #[cfg(feature = "hip")]
                Device::Hip(d) => gpu_samples(d.stream(), &device, &case.name, samples, batch).await?,
                Device::Cpu => {
                    let mut wall = Vec::with_capacity(samples);
                    for _sample in 0..samples {
                        #[cfg(feature = "fastrace")]
                        let _span = sample_span(&device, &case.name, _sample);
                        let start = std::time::Instant::now();
                        batch().await?;
                        wall.push(start.elapsed().as_secs_f64() * 1e6);
                    }
                    (wall, Vec::new())
                }
                _ => bail!("benchmark requires a native device"),
            };
            let after = host(evaluate(case, &values).await?).await?;
            ensure!(
                compare(
                    case,
                    &format!("clumsy.{backend}/reference[after-timing]"),
                    &after,
                    &expected
                ),
                "post-benchmark correctness failed"
            );
            let (last, last_matrices) = vendor_counts(&device);
            (wall, gpu, last - first, last_matrices - first_matrices)
        };
        for time in wall.iter_mut().chain(&mut gpu) {
            *time /= iterations as f64;
        }
        let strides: BTreeMap<_, Box<[_]>> = values
            .iter()
            .map(|(k, v)| (k, v.layout().strides().collect()))
            .collect();
        let shapes: BTreeMap<_, Box<[_]>> = values.iter().map(|(k, v)| (k, v.layout().dims().collect())).collect();
        wall.sort_by(f64::total_cmp);
        gpu.sort_by(f64::total_cmp);
        println!(
            "PYTORCH_BENCH {}",
            serde_json::json!({"framework":"clumsy","case":case.name,"device":backend,
            "ordinal":ordinal,"strides":strides,"input_shapes":shapes,"input_dtype":format!("{:?}",values["input"].dtype()),
            "input_offset":values["input"].start_offset(),
            "output_dtype":format!("{output_dtype:?}"),
            "numerical_policy":format!("{:?}",clumsy_compute::ops::NumericalPolicy::default()),
            "vendor_executions":executions,"vendor_matrices":matrices,"shape":expected.shape,
            "warmup":warmup,"samples":samples,"iterations":iterations,
            "wall_us":wall[samples/2],"wall_samples_us":wall,"event_us":gpu.get(samples/2),"event_samples_us":gpu,
            "scope":if prepared_blas {"prepared-blas; inputs and output resident; cached plan"} else {"tensor-call; inputs resident; output allocation included; GPU events may include host submission gaps"}})
        );
    }
    ensure!(eligible, "no benchmark cases selected");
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
        (HostValues::Float(x, a), HostValues::Float(y, b)) if x == y => compare_f32(case, label, a, b),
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
            "usage: pytorch_parity <suite-directory> [--device cpu|cuda|both] [--bench [--ordinal N] [--prepared-blas]] [--case NAME] [--warmup N] [--samples N] [--iterations N]\nDefault: cpu. Parity runs CPU/CUDA concurrently; benchmarks also accept --device hip and run sequentially. GPU benchmarks default to ordinal 0. --prepared-blas measures dense FP32/FP16/BF16 GEMM with a cached vendor plan.\nCUDA/PyTorch CUDA parity is required. CPU and cross-device numerical comparisons are diagnostic; execution/data errors always fail."
        );
        return Ok(());
    }
    let root = PathBuf::from(root);
    let mut selection = "cpu".to_owned();
    let (mut bench, mut selected) = (false, None);
    let mut ordinal = None;
    let mut prepared_blas = false;
    let (mut warmup, mut samples, mut iterations) = (10usize, 15usize, 50usize);
    while let Some(option) = args.next() {
        if option == "--prepared-blas" {
            prepared_blas = true;
            continue;
        }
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
            Some("--ordinal") => ordinal = Some(value.parse()?),
            Some("--case") => selected = Some(value),
            Some("--warmup") => warmup = value.parse()?,
            Some("--samples") => samples = value.parse()?,
            Some("--iterations") => iterations = value.parse()?,
            _ => bail!("unknown option {option:?}"),
        }
    }
    ensure!(samples > 0 && iterations > 0, "samples and iterations must be positive");
    ensure!(
        ordinal.is_none() || (bench && selection != "cpu"),
        "--ordinal requires a GPU benchmark"
    );
    let backends = match selection.as_str() {
        "cpu" => vec!["cpu"],
        "cuda" => vec!["cuda"],
        "hip" if bench => vec!["hip"],
        "both" => vec!["cpu", "cuda"],
        _ => bail!("device must be cpu, cuda, both or (with --bench) hip"),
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
    ensure!(
        !prepared_blas
            || (bench && !backends.contains(&"cpu") && suite.cases.iter().all(|case| case.op == Operation::Matmul)),
        "--prepared-blas requires a GPU benchmark with only matmul cases"
    );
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
        #[cfg(feature = "fastrace")]
        {
            let probe = clumsy_tensor::profiling::TraceProbe::from_env(0)?;
            if probe.file_enabled() {
                fastrace::set_reporter(probe, fastrace::collector::Config::default());
            }
        }
        let timing = Timing {
            warmup,
            samples,
            iterations,
            prepared_blas,
        };
        for backend in backends {
            let result = clumsy_runtime::block_on(benchmark(&root, &suite, backend, ordinal.unwrap_or(0), &timing));
            #[cfg(feature = "fastrace")]
            fastrace::flush();
            result?;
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
            values: HostValues::floats(&values),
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
        let half = |values| HostTensor { shape: vec![1], values };
        let fp16 = half(HostValues::floats(&[1f32.conv::<F16>()]));
        let bf16 = half(HostValues::floats(&[1f32.conv::<BF16>()]));
        assert!(compare(&case, "bf16", &bf16, &bf16));
        assert!(!compare(&case, "storage", &fp16, &bf16));
    }
}
