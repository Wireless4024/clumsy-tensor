//! Bounded CUDA/HIP comparison of explicit scaled-FP8 GEMM and weight-only GEMM.
//! Kernel timings use prepared operands and hardware events. Public-API timing
//! includes AbsMax activation preparation, allocation, launches and completion.
//! The weight-only baseline retains dense F32 activations: its precision differs.
//!
//! CLUMSY_TEST_KERNEL_IMAGES=<current-image-directory> cargo run --locked --release \
//!   -p clumsy-tensor --no-default-features --features \
//!   cuda,clumsy-kernels/kernel-nn,clumsy-kernels/kernel-data,clumsy-kernels/kernel-reduce,clumsy-kernels/kernel-abs,
//! clumsy-kernels/dtype-f32 \   --example fp8_matmul_bench -- [M N K REPEATS FORMAT BACKEND]
//! Defaults: 64 256 256 10 e4m3fn cuda. FORMAT is e4m3fn or e5m2;
//! BACKEND is cuda or hip, each using device ordinal 0. For HIP replace cuda
//! in --features with hip and supply hip as the final argument.
//! K must be at least 64 for the prepared weight-only baseline. Supply matching NN/DATA/REDUCE/UNARY images.
//! The selected image is used as supplied, including a software FP8 baseline.
//! Add cublaslt or hipblaslt to --features for the matched raw-FP8 vendor comparison.
//! Unsupported vendor format/layout/device combinations are reported as skipped.

#[cfg(feature = "cuda")]
use clumsy_tensor::CudaDevice;
#[cfg(feature = "hip")]
use clumsy_tensor::HipDevice;
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    F8E4M3FN,
    F8E5M2,
    Fp8Scale,
    QuantizedFormat,
    Result,
    Tensor,
};

#[cfg(any(feature = "cuda", feature = "hip"))]
const SAMPLES: usize = 5;

#[cfg(any(feature = "cuda", feature = "hip"))]
fn encode(values: &[f32], format: QuantizedFormat) -> (Vec<u8>, Vec<f32>, f32) {
    let maximum = match format {
        QuantizedFormat::ScaledF8E4M3FN => F8E4M3FN::MAX.to_f32(),
        QuantizedFormat::ScaledF8E5M2 => F8E5M2::MAX.to_f32(),
        _ => unreachable!("selected FP8 format"),
    };
    let peak = values.iter().fold(0f32, |peak, value| peak.max(value.abs()));
    let scale = if peak == 0. {
        1.
    } else {
        (peak / maximum).max(f32::from_bits(1))
    };
    let mut bytes = vec![0u8; 16];
    bytes[..4].copy_from_slice(&scale.to_le_bytes());
    let mut codes = Vec::with_capacity(values.len());
    for &value in values {
        let (bits, raw) = match format {
            QuantizedFormat::ScaledF8E4M3FN => {
                let value = F8E4M3FN::from_f32_saturating(value / scale);
                (value.to_bits(), value.to_f32())
            }
            QuantizedFormat::ScaledF8E5M2 => {
                let value = F8E5M2::from_f32_saturating(value / scale);
                (value.to_bits(), value.to_f32())
            }
            _ => unreachable!("selected FP8 format"),
        };
        bytes.push(bits);
        codes.push(raw);
    }
    (bytes, codes, scale)
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn plan<A>(
    device: &Device,
    kernel: &clumsy_compute::TypedKernel<A>,
    args: &A,
) -> Result<clumsy_compute::launch::LaunchDecision> {
    match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => device.plan(&clumsy_kernels::NN, kernel, args, &()),
        #[cfg(feature = "hip")]
        Device::Hip(device) => device.plan(&clumsy_kernels::NN, kernel, args, &()),
        _ => anyhow::bail!("native benchmark requires CUDA or HIP"),
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
unsafe fn launch<A>(device: &Device, kernel: &clumsy_compute::TypedKernel<A>, args: &A) -> Result<()> {
    match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => {
            unsafe { device.launch(&clumsy_kernels::NN, kernel, args, &())? };
        }
        #[cfg(feature = "hip")]
        Device::Hip(device) => {
            unsafe { device.launch(&clumsy_kernels::NN, kernel, args, &())? };
        }
        _ => anyhow::bail!("native benchmark requires CUDA or HIP"),
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn event_samples<B: clumsy_gpu_driver::GpuBackend, A>(
    device: &Device,
    stream: &std::rc::Rc<clumsy_gpu_driver::Stream<B>>,
    kernel: &clumsy_compute::TypedKernel<A>,
    args: &A,
    repeats: usize,
) -> Result<Vec<f64>> {
    for _ in 0..3 {
        unsafe { launch(device, kernel, args)? };
    }
    let mut start = stream.context().new_event(true)?;
    let mut end = stream.context().new_event(true)?;
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        start.record(stream)?;
        for _ in 0..repeats {
            unsafe { launch(device, kernel, args)? };
        }
        end.record(stream)?;
        samples.push(f64::from(start.elapsed_ms(&end)?) * 1000. / repeats as f64);
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples)
}

#[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
enum VendorHandle {
    #[cfg(feature = "cublaslt")]
    Cuda(clumsy_gpu_driver::cublaslt::Handle),
    #[cfg(feature = "hipblaslt")]
    Hip(clumsy_gpu_driver::hipblaslt::Handle),
}
#[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
impl VendorHandle {
    fn new(device: &Device) -> Result<Option<Self>> {
        Ok(match device {
            #[cfg(feature = "cublaslt")]
            Device::Cuda(device) => Some(Self::Cuda(clumsy_gpu_driver::cublaslt::Handle::new(
                device.stream().clone(),
            )?)),
            #[cfg(feature = "hipblaslt")]
            Device::Hip(device) => Some(Self::Hip(clumsy_gpu_driver::hipblaslt::Handle::new(
                device.stream().clone(),
            )?)),
            _ => None,
        })
    }
    fn name(&self) -> &'static str {
        match self {
            #[cfg(feature = "cublaslt")]
            Self::Cuda(_) => "cuBLASLt",
            #[cfg(feature = "hipblaslt")]
            Self::Hip(_) => "hipBLASLt",
        }
    }
    unsafe fn matmul(&mut self, args: &clumsy_gpu_driver::blaslt::ScaledFp8Matmul) -> Result<bool> {
        Ok(match self {
            #[cfg(feature = "cublaslt")]
            Self::Cuda(handle) => unsafe { handle.matmul_scaled_fp8(args)? },
            #[cfg(feature = "hipblaslt")]
            Self::Hip(handle) => unsafe { handle.matmul_scaled_fp8(args)? },
        })
    }
    fn stats(&self) -> clumsy_gpu_driver::blaslt::Stats {
        match self {
            #[cfg(feature = "cublaslt")]
            Self::Cuda(handle) => handle.stats(),
            #[cfg(feature = "hipblaslt")]
            Self::Hip(handle) => handle.stats(),
        }
    }
}

#[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
fn vendor_event_samples<B: clumsy_gpu_driver::GpuBackend>(
    stream: &std::rc::Rc<clumsy_gpu_driver::Stream<B>>,
    handle: &mut VendorHandle,
    args: &clumsy_gpu_driver::blaslt::ScaledFp8Matmul,
    repeats: usize,
) -> Result<Option<Vec<f64>>> {
    for _ in 0..3 {
        if !unsafe { handle.matmul(args)? } {
            return Ok(None);
        }
    }
    let mut start = stream.context().new_event(true)?;
    let mut end = stream.context().new_event(true)?;
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        start.record(stream)?;
        for _ in 0..repeats {
            anyhow::ensure!(
                unsafe { handle.matmul(args)? },
                "warmed FP8 vendor plan became unavailable"
            );
        }
        end.record(stream)?;
        samples.push(f64::from(start.elapsed_ms(&end)?) * 1000. / repeats as f64);
    }
    samples.sort_by(f64::total_cmp);
    Ok(Some(samples))
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn cells(m: usize, n: usize) -> Vec<(usize, usize)> {
    let mut cells = Vec::new();
    for row in [0, m / 2, m - 1] {
        for column in [0, n / 2, n - 1] {
            if !cells.contains(&(row, column)) {
                cells.push((row, column));
            }
        }
    }
    cells
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn verify(label: &str, actual: &[f32], n: usize, expected: &[(usize, usize, f32)]) -> Result<(f32, f32)> {
    let mut absolute = 0f32;
    let mut relative = 0f32;
    for &(row, column, want) in expected {
        let got = actual[row * n + column];
        let error = (got - want).abs();
        absolute = absolute.max(error);
        relative = relative.max(error / want.abs().max(1.));
        anyhow::ensure!(
            got.is_finite() && error <= 2e-4 * want.abs().max(1.),
            "{label} [{row},{column}]: {got} vs {want}"
        );
    }
    Ok((absolute, relative))
}

#[cfg(any(feature = "cuda", feature = "hip"))]
struct Fp8Reference {
    row: usize,
    column: usize,
    value: f64,
    sum_abs: f64,
    budget: f64,
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn verify_fp8(label: &str, actual: &[f32], n: usize, expected: &[Fp8Reference]) -> Result<(f64, f64, f64)> {
    anyhow::ensure!(actual.iter().all(|value| value.is_finite()), "nonfinite {label} output");
    let mut absolute = 0f64;
    let mut relative = 0f64;
    let mut conditioned = 0f64;
    for reference in expected {
        let Fp8Reference {
            row,
            column,
            value,
            sum_abs,
            budget,
        } = *reference;
        let got = f64::from(actual[row * n + column]);
        let error = (got - value).abs();
        let normalized = error / value.abs().max(1.);
        let condition_ratio = if sum_abs != 0. {
            error / sum_abs
        } else if error == 0. {
            0.
        } else {
            f64::INFINITY
        };
        absolute = absolute.max(error);
        relative = relative.max(normalized);
        conditioned = conditioned.max(condition_ratio);
        anyhow::ensure!(
            value.is_finite() && budget.is_finite() && error <= budget,
            "{label} [{row},{column}]: {got} vs {value}, absolute error {error:e}, budget {budget:e}, normalized error {normalized:e}, abs/sum_abs {condition_ratio:e}"
        );
    }
    Ok((absolute, relative, conditioned))
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn run() -> Result<()> {
    let input = std::env::args().skip(1).collect::<Vec<_>>();
    anyhow::ensure!(
        input.len() <= 6,
        "usage: fp8_matmul_bench [M N K REPEATS FORMAT BACKEND]"
    );
    let number = |i: usize, default: usize| input.get(i).map_or(Ok(default), |v| v.parse::<usize>());
    let (m, n, k, repeats) = (number(0, 64)?, number(1, 256)?, number(2, 256)?, number(3, 10)?);
    anyhow::ensure!(
        [m, n, k].iter().all(|&x| x > 0 && x <= 8192) && repeats > 0 && repeats <= 1000,
        "dimensions must be 1..8192 and repetitions 1..1000"
    );
    anyhow::ensure!(k >= 64, "weight-only baseline requires K >= 64");
    anyhow::ensure!(
        m * k + n * k + m * n <= 64 * 1024 * 1024,
        "combined matrix extent exceeds 64M elements"
    );
    anyhow::ensure!(
        2u128 * m as u128 * n as u128 * k as u128 * repeats as u128 * SAMPLES as u128 <= 10_000_000_000_000,
        "per-path sample work exceeds 10 trillion arithmetic operations; reduce dimensions/repetitions"
    );
    let format = match input.get(4).map_or("e4m3fn", String::as_str) {
        "e4m3fn" => QuantizedFormat::ScaledF8E4M3FN,
        "e5m2" => QuantizedFormat::ScaledF8E5M2,
        _ => anyhow::bail!("FORMAT must be e4m3fn or e5m2"),
    };
    let directory = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES");
    let images = directory
        .as_ref()
        .map(|path| clumsy_kernels::Image::from_directory(std::path::Path::new(path)))
        .transpose()?;
    match input.get(5).map_or("cuda", String::as_str) {
        #[cfg(feature = "cuda")]
        "cuda" => {
            let cuda = match images {
                Some(images) => CudaDevice::with_images(0, images)?,
                None => CudaDevice::new(0)?,
            };
            let (major, minor) = cuda.gpu().compute_capability;
            println!("FP8_DEVICE backend=cuda ordinal=0 sm={major}{minor}");
            cuda.inspect_image(&clumsy_kernels::NN, |source, _| {
                println!("FP8_IMAGE source={source:?} supplied_directory={directory:?}")
            })?;
            run_device(Device::Cuda(cuda.clone()), cuda.stream(), m, n, k, repeats, format).await
        }
        #[cfg(not(feature = "cuda"))]
        "cuda" => anyhow::bail!("BACKEND=cuda requires --features cuda; select the final hip argument for a HIP build"),
        #[cfg(feature = "hip")]
        "hip" => {
            let hip = match images {
                Some(images) => HipDevice::with_images(0, images)?,
                None => HipDevice::new(0)?,
            };
            println!("FP8_DEVICE backend=hip ordinal=0 arch={}", hip.context().gfx_arch()?);
            hip.inspect_image(&clumsy_kernels::NN, |bytes| {
                println!(
                    "FP8_IMAGE source=Hsaco bytes={} supplied_directory={directory:?}",
                    bytes.len()
                )
            })?;
            run_device(Device::Hip(hip.clone()), hip.stream(), m, n, k, repeats, format).await
        }
        #[cfg(not(feature = "hip"))]
        "hip" => anyhow::bail!("BACKEND=hip requires --features hip"),
        _ => anyhow::bail!("BACKEND must be cuda or hip"),
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn run_device<B: clumsy_gpu_driver::GpuBackend>(
    device: Device,
    stream: &std::rc::Rc<clumsy_gpu_driver::Stream<B>>,
    m: usize,
    n: usize,
    k: usize,
    repeats: usize,
    format: QuantizedFormat,
) -> Result<()> {
    use clumsy_compute::memory::Global;
    use clumsy_kernels::nn::{
        PreparedMatmul,
        gemm::{
            Fp8Scales,
            ScaledFp8Args,
            ScaledFp8Image,
        },
        quantized::{
            QuantizedMatmulArgs,
            QuantizedMatmulKernel,
        },
    };
    let values = (0..m * k)
        .map(|i| ((i * 17 % 101) as f32 - 50.) / 113.)
        .collect::<Vec<_>>();
    let weights = (0..n * k)
        .map(|i| ((i * 29 % 97) as f32 - 48.) / 127.)
        .collect::<Vec<_>>();
    let (left_bytes, left_codes, lhs_scale) = encode(&values, format);
    let (right_bytes, right_codes, rhs_scale) = encode(&weights, format);
    let lhs = stream.clone_htod(&values)?;
    let encoded_lhs = stream.clone_htod(&left_bytes)?;
    let encoded_rhs = stream.clone_htod(&right_bytes)?;
    let mut fp8_output = stream.clone_htod(&vec![f32::NAN; m * n])?;
    let mut weight_output = stream.clone_htod(&vec![f32::NAN; m * n])?;
    let prepared = PreparedMatmul::new(&DynLayout::contiguous(&[m, k])?, &DynLayout::strided(&[k, n], &[1, k])?)?;
    anyhow::ensure!(prepared.metadata().is_empty(), "rank-two benchmark needs no batch axes");
    let (fp8_samples, weight_samples) = {
        let (dense_a, _dense_a) = lhs.device_ptr(stream)?;
        let (a, _a) = encoded_lhs.device_ptr(stream)?;
        let (b, _b) = encoded_rhs.device_ptr(stream)?;
        let (fp8_c, _fp8_c) = fp8_output.device_ptr_mut(stream)?;
        let (weight_c, _weight_c) = weight_output.device_ptr_mut(stream)?;
        macro_rules! scaled {
            ($ty:ty) => {{
                let (left, lhs) = Fp8Scales::operand::<$ty>(a as *const u8, format, 0)?;
                let (right, rhs) = Fp8Scales::operand::<$ty>(b as *const u8, format, 0)?;
                let mut gemm = prepared.gemm(left, right, fp8_c as *mut f32)?;
                gemm.axes = Global::new(core::ptr::null());
                let args = ScaledFp8Args { gemm, lhs, rhs };
                let kernel = device.with_module(&clumsy_kernels::NN, |rt| {
                    let image = rt.image_fact::<ScaledFp8Image<ScaledFp8Args<$ty, f32>>>()?;
                    args.select(Some(image))
                        .ok_or_else(|| anyhow::anyhow!("no matching scaled FP8 entry"))
                })?;
                println!(
                    "FP8_KERNEL name={} input=scaled_fp8 output=f32 plan={:?}",
                    kernel.name(),
                    plan(&device, &kernel, &args)?
                );
                event_samples(&device, stream, &kernel, &args, repeats)?
            }};
        }
        let scaled_samples = match format {
            QuantizedFormat::ScaledF8E4M3FN => scaled!(F8E4M3FN),
            QuantizedFormat::ScaledF8E5M2 => scaled!(F8E5M2),
            _ => unreachable!("selected FP8 format"),
        };
        let weight_args = QuantizedMatmulArgs::new(
            prepared.bind(dense_a as *const f32, core::ptr::null(), weight_c as *mut f32),
            b as *const u8,
            0,
        );
        let weight_kernel = <f32 as QuantizedMatmulKernel>::kernels(format, DType::F32)
            .expect("registered weight-only kernels")
            .optimized(&weight_args)
            .expect("a contiguous contraction of at least 64 has a weight-only entry");
        println!(
            "WEIGHT_ONLY_KERNEL name={} input=dense_f32 output=f32 plan={:?}",
            weight_kernel.name(),
            plan(&device, &weight_kernel, &weight_args)?
        );
        (
            scaled_samples,
            event_samples(&device, stream, &weight_kernel, &weight_args, repeats)?,
        )
    };
    let actual = stream.clone_dtoh(&fp8_output)?;
    let baseline = stream.clone_dtoh(&weight_output)?;
    let mut expected = Vec::new();
    let mut weight_expected = Vec::new();
    for (row, column) in cells(m, n) {
        // F64 summation is independent of the matrix reduction schedule. The
        // sampled native qualification budget scales with absolute products.
        let mut sum = 0f64;
        let mut sum_abs = 0f64;
        for inner in 0..k {
            let product = f64::from(left_codes[row * k + inner]) * f64::from(right_codes[column * k + inner]);
            sum += product;
            sum_abs += product.abs();
        }
        let value = (sum * f64::from(lhs_scale)) * f64::from(rhs_scale);
        let budget = ((sum_abs / 4096.) * f64::from(lhs_scale)) * f64::from(rhs_scale);
        // Allow F32 conversion and scaling roundoff around the F64 reference.
        let scale_rounding = 4. * f64::from(f32::EPSILON) * value.abs() + 2. * f64::from(f32::from_bits(1));
        expected.push(Fp8Reference {
            row,
            column,
            value,
            sum_abs: (sum_abs * f64::from(lhs_scale)) * f64::from(rhs_scale),
            budget: budget + scale_rounding,
        });
        let mut sum = 0f32;
        for inner in 0..k {
            sum += values[row * k + inner] * (right_codes[column * k + inner] * rhs_scale);
        }
        weight_expected.push((row, column, sum));
    }
    let error = verify_fp8("custom FP8", &actual, n, &expected)?;
    let weight_error = verify("weight-only", &baseline, n, &weight_expected)?;
    let fp8_us = fp8_samples[SAMPLES / 2];
    let weight_us = weight_samples[SAMPLES / 2];
    let operations = 2. * m as f64 * n as f64 * k as f64;
    println!(
        "FP8_MATMUL_BENCH backend={} format={} m={m} n={n} k={k} repeats={repeats} samples={SAMPLES} lhs_scale={lhs_scale:e} rhs_scale={rhs_scale:e} kernel_median_us={fp8_us:.3} kernel_min_us={:.3} tflops={:.4} weight_only_median_us={weight_us:.3} fp8_over_weight_only={:.5} max_abs_error={:.8e} max_scaled_error={:.8e} max_abs_over_sum_abs={:.8e} checked_cells={}",
        B::BACKEND.name(),
        format.name(),
        fp8_samples[0],
        operations / (fp8_us * 1e6),
        fp8_us / weight_us,
        error.0,
        error.1,
        error.2,
        expected.len()
    );
    println!(
        "WEIGHT_ONLY_REFERENCE activation_precision=dense_f32 max_abs_error={:.8e} max_scaled_error={:.8e}; FP8 activation precision is reduced, so the timing ratio is not a matched-precision comparison",
        weight_error.0, weight_error.1
    );

    #[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
    if let Some(mut handle) = VendorHandle::new(&device)? {
        use clumsy_gpu_driver::blaslt::{
            Matmul,
            ScaledFp8Matmul,
        };
        let mut output = stream.clone_htod(&vec![f32::NAN; m * n])?;
        let samples = {
            let (a, _a) = encoded_lhs.device_ptr(stream)?;
            let (b, _b) = encoded_rhs.device_ptr(stream)?;
            let (c, _c) = output.device_ptr_mut(stream)?;
            let args = ScaledFp8Matmul {
                product: Matmul {
                    lhs: (a + 16) as *const core::ffi::c_void,
                    rhs: (b + 16) as *const core::ffi::c_void,
                    output: c as *mut core::ffi::c_void,
                    dtype: match format {
                        QuantizedFormat::ScaledF8E4M3FN => DType::F8E4M3FN,
                        QuantizedFormat::ScaledF8E5M2 => DType::F8E5M2,
                        _ => unreachable!("selected FP8 format"),
                    },
                    operation: clumsy_tensor::Gemm::default(),
                    shape: [m as u64, n as u64, k as u64],
                    lhs_strides: [k as u64, 1],
                    rhs_strides: [1, k as u64],
                    batch_count: 1,
                    batch_strides: [0, 0],
                },
                output_dtype: DType::F32,
                lhs_scale: a as *const f32,
                rhs_scale: b as *const f32,
            };
            vendor_event_samples(stream, &mut handle, &args, repeats)?
        };
        if let Some(samples) = samples {
            let vendor = stream.clone_dtoh(&output)?;
            let error = verify_fp8(handle.name(), &vendor, n, &expected)?;
            let mut difference = 0f32;
            let mut scaled_difference = 0f32;
            for (&custom, &reference) in actual.iter().zip(&vendor) {
                anyhow::ensure!(
                    custom.is_finite() && reference.is_finite(),
                    "nonfinite custom/vendor FP8 output"
                );
                let delta = (custom - reference).abs();
                difference = difference.max(delta);
                scaled_difference = scaled_difference.max(delta / reference.abs().max(1.));
            }
            let vendor_us = samples[SAMPLES / 2];
            println!(
                "FP8_VENDOR_BENCH backend={} format={} input=matched_raw_fp8 output=f32 scale=device_headers median_us={vendor_us:.3} min_us={:.3} tflops={:.4} custom_over_vendor={:.5} scalar_max_abs_error={:.8e} scalar_max_scaled_error={:.8e} scalar_max_abs_over_sum_abs={:.8e} custom_vendor_max_abs_diff={difference:.8e} custom_vendor_max_scaled_diff={scaled_difference:.8e} stats={:?}",
                handle.name(),
                format.name(),
                samples[0],
                operations / (vendor_us * 1e6),
                fp8_us / vendor_us,
                error.0,
                error.1,
                error.2,
                handle.stats()
            );
        } else {
            println!(
                "FP8_VENDOR_SKIP backend={} format={} reason=unsupported_format_layout_or_device stats={:?}",
                handle.name(),
                format.name(),
                handle.stats()
            );
        }
    }

    let input = Tensor::from_slice_on(&values, &[m, k], &device).await?;
    let weight = clumsy_tensor::quantized::from_encoded_format(format, &right_bytes, &device)
        .await?
        .reshape(&[n, k])?
        .permute(&[1, 0])?;
    for _ in 0..3 {
        std::hint::black_box(clumsy_tensor::operation::linalg::scaled_mm(&input, &weight, Fp8Scale::AbsMax).await?);
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    let mut last = None;
    for _ in 0..SAMPLES {
        device.synchronize().await?;
        let start = std::time::Instant::now();
        for _ in 0..repeats {
            last = Some(std::hint::black_box(
                clumsy_tensor::operation::linalg::scaled_mm(&input, &weight, Fp8Scale::AbsMax).await?,
            ));
        }
        device.synchronize().await?;
        samples.push(start.elapsed().as_secs_f64() * 1e6 / repeats as f64);
    }
    let output = last.expect("positive repetitions").to_device(&Device::Cpu).await?;
    let error = verify_fp8("public FP8 API", &output.as_slice::<f32>()?, n, &expected)?;
    samples.sort_by(f64::total_cmp);
    let total_us = samples[SAMPLES / 2];
    println!(
        "FP8_PUBLIC_API activation_scale=AbsMax scope=allocation+conversion+reduction+header+encoding+matmul+synchronize median_us={total_us:.3} min_us={:.3} tflops={:.4} api_over_kernel={:.5} max_abs_error={:.8e} max_scaled_error={:.8e} max_abs_over_sum_abs={:.8e}",
        samples[0],
        operations / (total_us * 1e6),
        total_us / fp8_us,
        error.0,
        error.1,
        error.2
    );
    match &device {
        #[cfg(feature = "cublaslt")]
        Device::Cuda(device) => println!(
            "FP8_PUBLIC_VENDOR_STATS backend=cuBLASLt {:?}",
            device.vendor_gemm_stats()
        ),
        #[cfg(feature = "hipblaslt")]
        Device::Hip(device) => println!(
            "FP8_PUBLIC_VENDOR_STATS backend=hipBLASLt {:?}",
            device.vendor_gemm_stats()
        ),
        _ => {}
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn main() -> Result<()> {
    clumsy_runtime::block_on(run())
}
#[cfg(not(any(feature = "cuda", feature = "hip")))]
fn main() {
    eprintln!("fp8_matmul_bench requires --features cuda or hip and matching NN/DATA/REDUCE/UNARY images");
}
