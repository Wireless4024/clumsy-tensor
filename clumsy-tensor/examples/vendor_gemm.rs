//! Device-event timing of the complete Tensor GEMM path, including allocation,
//! staging and stream gaps. This is not an isolated vendor-kernel benchmark.
#[cfg(any(feature = "cuda", feature = "hip"))]
mod native {
    use clumsy_gpu_driver::{
        GpuBackend,
        Stream,
    };
    use clumsy_tensor::{
        BF16,
        Cast,
        CastImpl,
        Device,
        DynLayout,
        F8E4M3FN,
        F8E5M2,
        F16,
        Gemm,
        Result,
        Tensor,
        TensorElement,
    };
    use std::rc::Rc;
    async fn time<B: GpuBackend>(stream: &Rc<Stream<B>>, a: &Tensor, b: &Tensor, operation: Gemm) -> Result<f64> {
        let mut start = stream.context().new_event(true)?;
        let mut end = stream.context().new_event(true)?;
        let mut samples = Vec::new();
        for _ in 0..7 {
            start.record(stream)?;
            for _ in 0..10 {
                let _output = clumsy_tensor::operation::linalg::gemm(a, b, operation).await?;
            }
            end.record(stream)?;
            samples.push(f64::from(start.elapsed_ms(&end)?) * 100.);
        }
        samples.sort_by(f64::total_cmp);
        Ok(samples[3])
    }
    async fn run<T: TensorElement + CastImpl<f32>>(device: &Device, n: usize, bt: bool, operation: Gemm) -> Result<()>
    where
        f32: CastImpl<T>,
    {
        let a = Tensor::from_slice_on(&vec![0.125f32.conv::<T>(); n * n], &[n, n], device).await?;
        let mut b = Tensor::from_slice_on(&vec![0.0625f32.conv::<T>(); n * n], &[n, n], device).await?;
        if bt {
            b = b.view(DynLayout::strided(&[n, n], &[1, n])?, 0)?;
        }
        for _ in 0..3 {
            let _output = clumsy_tensor::operation::linalg::gemm(&a, &b, operation).await?;
        }
        let checked = clumsy_tensor::operation::linalg::gemm(&a, &b, operation)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        let expected = (n as f32 / 128.).conv::<T>().conv::<f32>();
        anyhow::ensure!(
            checked.as_slice::<T>()?.iter().all(|&x| x.conv::<f32>() == expected),
            "GEMM benchmark correctness"
        );
        let us = match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => time(device.stream(), &a, &b, operation).await?,
            #[cfg(feature = "hip")]
            Device::Hip(device) => time(device.stream(), &a, &b, operation).await?,
            _ => anyhow::bail!("native device required"),
        };
        println!(
            "TENSOR_GEMM dtype={:?} operation={operation:?} size={n} bt={bt} median_us={us:.3} tflops={:.3}",
            T::DTYPE,
            2. * (n as f64).powi(3) / (us * 1e6)
        );
        match device {
            #[cfg(feature = "cublaslt")]
            Device::Cuda(device) => println!("VENDOR_STATS {:?}", device.vendor_gemm_stats()),
            #[cfg(feature = "hipblaslt")]
            Device::Hip(device) => println!("VENDOR_STATS {:?}", device.vendor_gemm_stats()),
            _ => {}
        }
        Ok(())
    }
    pub async fn main() -> Result<()> {
        let args: Vec<_> = std::env::args().collect();
        let backend = args.get(1).map(String::as_str).unwrap_or("cuda");
        let mode = args.get(2).map(String::as_str).unwrap_or("f16");
        let n = args.get(3).map(|x| x.parse()).transpose()?.unwrap_or(2048usize);
        let bt = args.get(4).map(|x| x == "1").unwrap_or(true);
        let images = if let Some(path) = std::env::var_os("CLUMSY_GEMM_IMAGES") {
            clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?
        } else {
            Vec::new()
        };
        let device = match backend {
            #[cfg(feature = "cuda")]
            "cuda" => Device::Cuda(clumsy_tensor::CudaDevice::with_images(0, images)?),
            #[cfg(feature = "hip")]
            "hip" => Device::Hip(clumsy_tensor::HipDevice::with_images(0, images)?),
            _ => anyhow::bail!("usage: vendor_gemm cuda|hip f32|tf32|f64|f16|bf16|e4m3|e5m2 [N] [BT:0|1]"),
        };
        let operation = Gemm {
            reduced_precision: mode == "tf32",
            reduced_accumulator_precision: false,
        };
        match mode {
            "f32" | "tf32" => run::<f32>(&device, n, bt, operation).await,
            "f64" => run::<f64>(&device, n, bt, operation).await,
            "f16" => run::<F16>(&device, n, bt, operation).await,
            "bf16" => run::<BF16>(&device, n, bt, operation).await,
            "e4m3" => run::<F8E4M3FN>(&device, n, bt, operation).await,
            "e5m2" => run::<F8E5M2>(&device, n, bt, operation).await,
            _ => anyhow::bail!("unknown GEMM storage/precision"),
        }
    }
}
fn main() -> clumsy_tensor::Result<()> {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    {
        clumsy_runtime::block_on(native::main())
    }
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    {
        anyhow::bail!("enable cuda/hip or cublaslt/hipblaslt")
    }
}
