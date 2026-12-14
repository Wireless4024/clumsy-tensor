//! The public LayerNorm front door: empty work, both plan schedules, working
//! dtype and owner preparation. Optional timings include ordinary host allocation
//! and preparation, with completion at each sample boundary.
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorElement,
    autograd::{
        ConstantOutputs,
        vjp,
    },
    operation::normalization::{
        layer_norm,
        rms_norm,
    },
    transfer::auto_transfer_scope,
};

const EPS: f64 = 1e-5;

trait Sample: TensorElement {
    fn encode(value: f64) -> Self;
    fn decode(self) -> f64;
}
impl Sample for f32 {
    fn encode(value: f64) -> Self {
        value as Self
    }
    fn decode(self) -> f64 {
        self as f64
    }
}
impl Sample for f64 {
    fn encode(value: f64) -> Self {
        value
    }
    fn decode(self) -> f64 {
        self
    }
}
impl Sample for BF16 {
    fn encode(value: f64) -> Self {
        Self::from_f32(value as f32)
    }
    fn decode(self) -> f64 {
        self.to_f32() as f64
    }
}

async fn placed<T: Sample>(values: &[T], shape: &[usize], origin: usize, device: &Device) -> Result<Tensor> {
    let mut storage = vec![T::encode(-99.); origin];
    storage.extend_from_slice(values);
    storage.push(T::encode(-99.));
    Tensor::from_slice_on(&storage, &[storage.len()], device)
        .await?
        .view(DynLayout::contiguous(shape)?, origin)
}

async fn timing(name: &str, device: &Device, x: &Tensor, w: &Tensor, b: &Tensor) -> Result<()> {
    if std::env::var("CLUMSY_NORM_TIMING").as_deref() != Ok("1") {
        return Ok(());
    }
    const REPEATS: usize = 16;
    const SAMPLES: usize = 21;
    for _ in 0..3 {
        std::hint::black_box(layer_norm(x, w, b, EPS).await?);
    }
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        device.synchronize().await?;
        let start = std::time::Instant::now();
        for _ in 0..REPEATS {
            std::hint::black_box(layer_norm(x, w, b, EPS).await?);
        }
        device.synchronize().await?;
        samples.push(start.elapsed().as_secs_f64() * 1e6 / REPEATS as f64);
    }
    println!("NORM_SAMPLES case={name} repeats={REPEATS} us={samples:?}");
    samples.sort_by(f64::total_cmp);
    println!(
        "NORM_TIMING case={name} repeats={REPEATS} samples={SAMPLES} p25_us={:.6} median_us={:.6} p75_us={:.6}",
        samples[5], samples[10], samples[15]
    );
    Ok(())
}

async fn check_case<T: Sample>(
    name: &str,
    device: &Device,
    shape: [usize; 2],
    origin: usize,
    measure: bool,
) -> Result<()> {
    let [rows, cols] = shape;
    let values: Vec<T> = (0..rows * cols).map(|i| T::encode((i % 19) as f64 / 8. - 1.)).collect();
    let weights: Vec<T> = (0..cols).map(|i| T::encode(0.75 + (i % 7) as f64 / 16.)).collect();
    let biases: Vec<T> = (0..cols).map(|i| T::encode(-0.25 + (i % 5) as f64 / 16.)).collect();
    let x = placed(&values, &shape, origin, device).await?;
    let w = placed(&weights, &[cols], origin, device).await?;
    let b = placed(&biases, &[cols], origin, device).await?;
    let y = layer_norm(&x, &w, &b, EPS).await?;
    assert_eq!(y.dtype(), x.dtype(), "{name}");
    assert!(y.layout().dims().eq(shape), "{name}");
    assert!(y.device().same_device(&device.as_ref()), "{name}");
    let host = y.to_device(&Device::Cpu).await?;
    assert_eq!(host.numel(), rows * cols, "{name}");
    if x.dtype() == DType::BF16 {
        // Match the documented F32 working boundary on this same backend, so
        // vector fold order is not mistaken for a cross-backend promise.
        let widened = layer_norm(
            &x.to_dtype(DType::F32).await?,
            &w.to_dtype(DType::F32).await?,
            &b.to_dtype(DType::F32).await?,
            EPS,
        )
        .await?
        .to_device(&Device::Cpu)
        .await?;
        for (&actual, &expected) in host.as_slice::<BF16>()?.iter().zip(widened.as_slice::<f32>()?.iter()) {
            assert_eq!(actual.to_bits(), BF16::from_f32(expected).to_bits(), "{name}");
        }
    } else if rows * cols != 0 {
        let actual = host.as_slice::<T>()?;
        let (atol, rtol) = if x.dtype() == DType::F64 {
            (1e-12, 1e-12)
        } else {
            (1e-6, 1e-5)
        };
        for row in 0..rows {
            let input = &values[row * cols..(row + 1) * cols];
            let mean = input.iter().map(|v| v.decode()).sum::<f64>() / cols as f64;
            let variance = input.iter().map(|v| (v.decode() - mean).powi(2)).sum::<f64>() / cols as f64;
            for col in 0..cols {
                let expected = ((input[col].decode() - mean) / (variance + EPS).sqrt())
                    .mul_add(weights[col].decode(), biases[col].decode());
                let found = actual[row * cols + col].decode();
                assert!(
                    (found - expected).abs() <= atol + rtol * expected.abs(),
                    "{name} [{row},{col}]: {found} != {expected}"
                );
            }
        }
    }
    println!(
        "NORM_CHECK case={name} shape={shape:?} origin={origin} dtype={:?}",
        x.dtype()
    );
    if measure {
        timing(name, device, &x, &w, &b).await?;
    }
    Ok(())
}

async fn empty_vjp(device: &Device) -> Result<()> {
    let x = Tensor::from_slice_on::<f32>(&[], &[0, 33], device).await?.with_grad()?;
    let w = Tensor::from_slice_on(&[1f32; 33], &[33], device).await?.with_grad()?;
    let b = Tensor::from_slice_on(&[0f32; 33], &[33], device).await?.with_grad()?;
    let y = layer_norm(&x, &w, &b, EPS).await?;
    let seed = Tensor::from_slice_on::<f32>(&[], &[0, 33], device).await?;
    let gradients = vjp(&[(&y, &seed)], &[&x, &w, &b], ConstantOutputs::Reject).await?;
    for (gradient, expected_len) in gradients.iter().zip([0, 33, 33]) {
        assert!(gradient.device().same_device(&device.as_ref()));
        let host = gradient.to_device(&Device::Cpu).await?;
        assert_eq!(host.numel(), expected_len);
        assert!(host.as_slice::<f32>()?.iter().all(|v| *v == 0.));
    }
    println!("NORM_CHECK case=empty_vjp");
    Ok(())
}

async fn check(device: Device) -> Result<()> {
    println!("NORM_DEVICE {device:?}");
    check_case::<f32>("empty_rows_f32", &device, [0, 33], 0, true).await?;
    check_case::<f32>("empty_cols_f32", &device, [2, 0], 0, true).await?;
    check_case::<f64>("empty_rows_f64", &device, [0, 33], 0, false).await?;
    check_case::<f64>("empty_cols_f64", &device, [2, 0], 0, false).await?;
    check_case::<BF16>("empty_rows_bf16", &device, [0, 33], 0, false).await?;
    check_case::<BF16>("empty_cols_bf16", &device, [2, 0], 0, false).await?;
    check_case::<f32>("vector_f32", &device, [2, 32], 0, true).await?;
    check_case::<f32>("scalar_f32", &device, [2, 32], 1, true).await?;
    check_case::<f64>("scalar_f64", &device, [2, 33], 0, true).await?;
    check_case::<BF16>("working_bf16", &device, [2, 32], 0, true).await?;
    empty_vjp(&device).await?;

    let x = Tensor::from_slice_on(&[1f32; 64], &[2, 32], &device).await?;
    let w = Tensor::from_slice(&[1f32; 32], &[32])?;
    let b = Tensor::from_slice(&[0.25f32; 32], &[32])?;
    let _permit = auto_transfer_scope(true);
    let y = layer_norm(&x, &w, &b, EPS).await?;
    assert!(y.device().same_device(&device.as_ref()));
    assert!(
        y.to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?
            .iter()
            .all(|v| *v == 0.25)
    );
    let rms = rms_norm(&x, &w, EPS).await?.to_device(&Device::Cpu).await?;
    let expected = (1f64 + EPS).sqrt().recip() as f32;
    assert!(rms.as_slice::<f32>()?.iter().all(|v| (*v - expected).abs() <= 1e-6));
    println!("NORM_CHECK case=mixed_affine_and_rms_control");
    device.synchronize().await
}

#[clumsy_compute_macros::test]
async fn cpu_layernorm_front_door() -> Result<()> {
    check(Device::Cpu).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn images() -> Result<Vec<clumsy_kernels::Image>> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES")
        .ok_or_else(|| anyhow::anyhow!("set CLUMSY_TEST_KERNEL_IMAGES to the exact reduce/data image store"))?;
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?;
    for module in ["reduce", "data"] {
        assert_eq!(
            images
                .iter()
                .filter(|image| image.module().as_ref() == module && image.target().is_some())
                .count(),
            1,
            "one exact {module} image"
        );
    }
    for image in &images {
        let Some(target) = image.target() else { continue };
        println!(
            "NORM_IMAGE module={} target={} bytes={} store={}",
            image.module(),
            target,
            image.bytes().len(),
            std::path::Path::new(&path).display()
        );
    }
    Ok(images)
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires explicit CUDA reduce/data images"]
async fn cuda_layernorm_front_door() -> Result<()> {
    let images = images()?;
    let expected: Vec<_> = images
        .iter()
        .filter(|image| image.target().is_some())
        .map(|image| (image.module().clone(), image.bytes().clone()))
        .collect();
    let device = Device::cuda_with_images(0, images)?;
    let Device::Cuda(owner) = &device else { unreachable!() };
    for module in [&clumsy_kernels::REDUCE, &clumsy_kernels::DATA] {
        let bytes = &expected
            .iter()
            .find(|(name, _)| name == module.name())
            .expect("supplied module")
            .1;
        owner.inspect_image(module, |source, actual| {
            assert_eq!(actual, bytes.as_ref());
            println!(
                "NORM_LOADED module={} source={source:?} bytes={} gpu={:?}",
                module.name(),
                actual.len(),
                owner.gpu()
            );
        })?;
    }
    check(device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires explicit HIP reduce/data images"]
async fn hip_layernorm_front_door() -> Result<()> {
    let images = images()?;
    let expected: Vec<_> = images
        .iter()
        .filter(|image| image.target().is_some())
        .map(|image| (image.module().clone(), image.bytes().clone()))
        .collect();
    let device = Device::hip_with_images(0, images)?;
    let Device::Hip(owner) = &device else { unreachable!() };
    for module in [&clumsy_kernels::REDUCE, &clumsy_kernels::DATA] {
        let bytes = &expected
            .iter()
            .find(|(name, _)| name == module.name())
            .expect("supplied module")
            .1;
        owner.inspect_image(module, |actual| {
            assert_eq!(actual, bytes.as_ref());
            println!("NORM_LOADED module={} bytes={}", module.name(), actual.len());
        })?;
        println!(
            "NORM_MODULE_GPU module={} gpu={:?}",
            module.name(),
            owner.module_gpu(module)?
        );
    }
    check(device).await
}
