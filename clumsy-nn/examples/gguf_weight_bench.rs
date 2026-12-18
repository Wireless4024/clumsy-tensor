//! Inventory GGUF tensors and time one actual weight matrix through Tensor::matmul.
//!
//! Build with --features ggml and any requested cuda/hip backend. Usage:
//!   gguf_weight_bench inventory FILE
//!   gguf_weight_bench run FILE TENSOR cpu|cuda|hip bf16|f16|f32 M REPEATS
//!     [--rows N] [--row-start N] [--samples N] [--warmup N] [--strided] [--dump DIR]
//!
//! CLUMSY_TEST_KERNEL_IMAGES selects supplied device images. Timing includes output
//! allocation, dispatch and completion; loading, transfers, input construction and
//! checks are excluded. Repeated operands are warm. --rows crops the output rows;
//! the archive importer still reads the selected tensor's complete source payload.
//! Dump files contain logical little-endian input/output and the imported weight
//! representation. Quantized weights retain their GGUF format and source block bytes.
//! Sampled F64 dots are diagnostics, not independent codec/parity qualification.
#[cfg(feature = "ggml")]
mod bench {
    use anyhow::{
        Context,
        ensure,
    };
    use clumsy_nn::{
        DType,
        Device,
        GgufArchive,
        Result,
        Tensor,
    };
    use clumsy_tensor::bytes::to_le_bytes;
    use clumsy_tensor::{
        BF16,
        DynLayout,
        F16,
        StorageFormat,
    };
    use serde_json::{
        Value,
        json,
    };
    use std::{
        collections::BTreeMap,
        path::{
            Path,
            PathBuf,
        },
        time::Instant,
    };

    struct Options {
        path: PathBuf,
        tensor: String,
        backend: String,
        dtype: DType,
        m: usize,
        repeats: usize,
        rows: Option<usize>,
        row_start: usize,
        samples: usize,
        warmup: usize,
        strided: bool,
        dump: Option<PathBuf>,
    }

    fn dtype_name(dtype: DType) -> &'static str {
        match dtype {
            DType::BF16 => "bf16",
            DType::F16 => "f16",
            DType::F32 => "f32",
            _ => unreachable!("validated benchmark dtype"),
        }
    }

    fn format_name(format: StorageFormat) -> String {
        match format {
            StorageFormat::Dense(dtype) => format!("{dtype:?}"),
            StorageFormat::Encoded(format) => format.name().to_owned(),
        }
    }

    impl Options {
        fn parse(a: &[String]) -> Result<Self> {
            ensure!(
                a.len() >= 7,
                "usage: gguf_weight_bench run FILE TENSOR cpu|cuda|hip bf16|f16|f32 M REPEATS [--rows N] [--row-start N] [--samples N] [--warmup N] [--strided] [--dump DIR]"
            );
            let mut o = Self {
                path: PathBuf::from(&a[1]),
                tensor: a[2].clone(),
                backend: a[3].clone(),
                dtype: match a[4].as_str() {
                    "bf16" => DType::BF16,
                    "f16" => DType::F16,
                    "f32" => DType::F32,
                    _ => anyhow::bail!("dtype must be bf16, f16 or f32"),
                },
                m: a[5].parse()?,
                repeats: a[6].parse()?,
                rows: None,
                row_start: 0,
                samples: 5,
                warmup: 3,
                strided: false,
                dump: None,
            };
            let mut i = 7;
            while i < a.len() {
                if a[i] == "--strided" {
                    o.strided = true;
                    i += 1;
                    continue;
                }
                let value = a.get(i + 1).with_context(|| format!("{} requires a value", a[i]))?;
                match a[i].as_str() {
                    "--rows" => o.rows = Some(value.parse()?),
                    "--row-start" => o.row_start = value.parse()?,
                    "--samples" => o.samples = value.parse()?,
                    "--warmup" => o.warmup = value.parse()?,
                    "--dump" => o.dump = Some(PathBuf::from(value)),
                    _ => anyhow::bail!("unknown option {}", a[i]),
                }
                i += 2;
            }
            ensure!(matches!(o.backend.as_str(), "cpu" | "cuda" | "hip"), "invalid backend");
            ensure!(
                o.m > 0 && o.repeats > 0 && o.samples > 0,
                "M, repetitions and samples must be positive"
            );
            if let Some(directory) = &o.dump {
                ensure!(
                    !directory.as_os_str().is_empty() && !directory.exists(),
                    "--dump must name a new directory"
                );
                ensure!(
                    directory
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or(Path::new("."))
                        .is_dir(),
                    "--dump parent directory must exist"
                );
            }
            Ok(o)
        }
    }

    fn inventory(archive: &GgufArchive<'_>, path: &Path) -> Result<Value> {
        let mut counts = BTreeMap::<u32, (usize, u64, u64)>::new();
        let mut tensors = Vec::with_capacity(archive.tensors().len());
        for (name, info) in archive.tensors() {
            let count = counts.entry(info.ggml_type).or_default();
            count.0 += 1;
            count.1 += info.length as u64;
            count.2 += info.shape.iter().map(|&n| n as u64).product::<u64>();
            tensors.push(json!({
                "name": name, "ggml_type": info.ggml_type, "shape": info.shape,
                "offset": info.offset, "bytes": info.length,
                "source_format": format_name(info.source_format),
                "imported_format": format_name(info.imported_format()),
            }));
        }
        let counts = counts.into_iter().map(|(kind, (tensors, bytes, elements))|
            json!({"ggml_type":kind, "tensors":tensors, "bytes":bytes, "elements":elements})
        ).collect::<Vec<_>>();
        Ok(json!({
            "kind":"inventory", "schema":"clumsy.gguf-weight-inventory.v1",
            "files":[{
                "path":path, "tensor_count":archive.tensors().len(),
                "header_bytes":archive.header_bytes(), "data_offset":0,
                "offset_convention":"absolute file offsets", "formats":counts, "tensors":tensors
            }]
        }))
    }

    fn device(backend: &str) -> Result<(Device, Value)> {
        if backend == "cpu" {
            return Ok((Device::Cpu, json!({"backend":"cpu"})));
        }
        #[cfg(any(feature = "cuda", feature = "hip"))]
        {
            let directory = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES");
            let images = directory
                .as_ref()
                .map(|p| clumsy_kernels::Image::from_directory(Path::new(p)))
                .transpose()?;
            let mut detail = json!({
                "backend":backend, "ordinal":0,
                "images_directory":directory.as_ref().map(|p| p.to_string_lossy())
            });
            match backend {
                #[cfg(feature = "cuda")]
                "cuda" => {
                    let d = match images {
                        Some(i) => clumsy_tensor::CudaDevice::with_images(0, i)?,
                        None => clumsy_tensor::CudaDevice::new(0)?,
                    };
                    detail["compute_capability"] = json!(d.gpu().compute_capability);
                    for module in [&clumsy_kernels::GGML, &clumsy_kernels::NN] {
                        if let Err(e) = d.inspect_image(module, |source, image| {
                            detail[format!("{}_image", module.name())] =
                                json!({"source":format!("{source:?}"),"bytes":image.len()});
                        }) && !e.is::<clumsy_kernels::MissingImage>()
                        {
                            return Err(e);
                        }
                    }
                    return Ok((Device::Cuda(d), detail));
                }
                #[cfg(feature = "hip")]
                "hip" => {
                    let d = match images {
                        Some(i) => clumsy_tensor::HipDevice::with_images(0, i)?,
                        None => clumsy_tensor::HipDevice::new(0)?,
                    };
                    detail["gfx"] = json!(d.context().gfx_arch()?);
                    for module in [&clumsy_kernels::GGML, &clumsy_kernels::NN] {
                        if let Err(e) = d.inspect_image(module, |image| {
                            detail[format!("{}_image", module.name())] = json!({"source":"Hsaco","bytes":image.len()});
                        }) && !e.is::<clumsy_kernels::MissingImage>()
                        {
                            return Err(e);
                        }
                    }
                    return Ok((Device::Hip(d), detail));
                }
                _ => {}
            }
        }
        anyhow::bail!("requested backend was not enabled at build time")
    }

    fn round(value: f32, dtype: DType) -> f32 {
        match dtype {
            DType::BF16 => BF16::from_f32(value).to_f32(),
            DType::F16 => F16::from_f32(value).to_f32(),
            DType::F32 => value,
            _ => unreachable!("validated benchmark dtype"),
        }
    }

    async fn decoded(weight: &Tensor, dtype: DType) -> Result<Tensor> {
        let value = if weight.quantization().is_some() {
            match dtype {
                DType::BF16 => clumsy_tensor::quantized::dequantize::<BF16>(weight).await?,
                DType::F16 => clumsy_tensor::quantized::dequantize::<F16>(weight).await?,
                DType::F32 => clumsy_tensor::quantized::dequantize::<f32>(weight).await?,
                _ => unreachable!("validated benchmark dtype"),
            }
        } else {
            weight.to_dtype(dtype).await?
        };
        value.to_dtype(DType::F32).await
    }

    async fn diagnostic(
        weight: &Tensor,
        input: &[f32],
        output: &[f32],
        m: usize,
        n: usize,
        k: usize,
        dtype: DType,
    ) -> Result<Value> {
        let mut samples = Vec::new();
        let mut columns = vec![0, n / 2, n - 1];
        columns.sort_unstable();
        columns.dedup();
        let mut rows = vec![0, m / 2, m - 1];
        rows.sort_unstable();
        rows.dedup();
        for col in columns {
            let w = decoded(&weight.narrow(0, col, 1)?, dtype).await?;
            let w = w.as_slice::<f32>()?;
            for &row in &rows {
                let mut dot = 0f64;
                let mut absolute_sum = 0f64;
                for inner in 0..k {
                    let product = f64::from(input[row * k + inner]) * f64::from(w[inner]);
                    dot += product;
                    absolute_sum += product.abs();
                }
                let expected = round(dot as f32, dtype);
                let actual = output[row * n + col];
                samples.push(json!({
                    "row":row, "column":col, "actual":actual, "rounded_f64_dot":expected,
                    "absolute_error":(f64::from(actual) - f64::from(expected)).abs(),
                    "sum_absolute_products":absolute_sum
                }));
            }
        }
        Ok(json!({
            "kind":"sampled_f64_dot", "samples":samples,
            "scope":"diagnostic only; uses Clumsy CPU decode rounded to the selected dtype, not an independent codec oracle"
        }))
    }

    async fn run(o: Options) -> Result<()> {
        let archive = GgufArchive::open(&o.path).await?;
        let info = archive.tensor(&o.tensor)?;
        ensure!(info.shape.len() == 2, "selected tensor must be a matrix [N,K]");
        let (source_n, k) = (info.shape[0], info.shape[1]);
        ensure!(o.row_start < source_n, "row start exceeds the source matrix");
        let n = o.rows.unwrap_or(source_n - o.row_start);
        ensure!(
            n > 0 && n <= source_n - o.row_start,
            "selected row range exceeds the source matrix"
        );
        let input_elements = o.m.checked_mul(k).context("input extent overflow")?;
        let output_elements = o.m.checked_mul(n).context("output extent overflow")?;
        let factor = if o.strided { 2 } else { 1 };
        let backing_elements = input_elements
            .checked_mul(factor)
            .context("strided input extent overflow")?;
        let host_source = archive.load_tensor(&o.tensor, &Device::Cpu).await?;
        let selected = host_source.narrow(0, o.row_start, n)?;
        // Reimport the selected range so the GPU allocation and dump contain only
        // the requested rows, rather than the original tensor's backing allocation.
        let host_weight = if let Some(format) = selected.quantization() {
            let bytes = clumsy_tensor::quantized::encoded_bytes(&selected).await?;
            clumsy_tensor::quantized::from_encoded_format(format, &bytes, &Device::Cpu)
                .await?
                .reshape(&[n, k])?
                .with_dequant_dtype(o.dtype)?
        } else if selected.dtype() == o.dtype {
            // Contiguous row views still retain the source backing, and a
            // same-dtype cast only clones that view. Compact the selected rows.
            selected.copy().await?
        } else {
            selected.to_dtype(o.dtype).await?
        };
        drop(selected);
        drop(host_source);
        let (device, device_info) = device(&o.backend)?;
        let weight = host_weight.to_device(&device).await?;
        let rhs = weight.permute(&[1, 0])?;
        let mut state = 0x6a09e667f3bcc909u64;
        let logical = (0..input_elements)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                round((state >> 32) as u32 as f32 / u32::MAX as f32 * 2. - 1., o.dtype)
            })
            .collect::<Vec<_>>();
        let mut backing = vec![f32::NAN; backing_elements];
        for (i, &value) in logical.iter().enumerate() {
            backing[i * factor] = value;
        }
        let host_input = Tensor::from_slice_on(&backing, &[backing_elements], &Device::Cpu)
            .await?
            .to_dtype(o.dtype)
            .await?
            .view(DynLayout::strided(&[o.m, k], &[k * factor, factor])?, 0)?;
        let input = host_input.to_device(&device).await?;
        for _ in 0..o.warmup {
            std::hint::black_box(input.matmul(&rhs, None).await?);
        }
        let mut times = Vec::with_capacity(o.samples);
        let mut last = None;
        for _ in 0..o.samples {
            device.synchronize().await?;
            let start = Instant::now();
            for _ in 0..o.repeats {
                last = Some(std::hint::black_box(input.matmul(&rhs, None).await?));
            }
            device.synchronize().await?;
            times.push(start.elapsed().as_secs_f64() * 1e6 / o.repeats as f64);
        }
        let output = last
            .context("benchmark produced no result")?
            .to_device(&Device::Cpu)
            .await?;
        let output_f32 = output.to_dtype(DType::F32).await?;
        let actual = output_f32.as_slice::<f32>()?;
        ensure!(actual.len() == output_elements, "incorrect output extent");
        ensure!(
            actual.iter().all(|x| x.is_finite()),
            "output contains non-finite values"
        );
        let sum = actual.iter().map(|&x| f64::from(x)).sum::<f64>();
        let l2 = actual.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        let max_abs = actual.iter().fold(0f32, |a, x| a.max(x.abs()));
        let diagnostics = diagnostic(&host_weight, &logical, &actual, o.m, n, k, o.dtype).await?;
        let mut sorted = times.clone();
        sorted.sort_by(f64::total_cmp);
        let median = sorted[sorted.len() / 2];
        let case = json!({
            "path":o.path, "tensor":o.tensor, "source_shape":info.shape, "ggml_type":info.ggml_type,
            "source_format":format_name(info.source_format), "imported_format":format_name(info.imported_format()),
            "m":o.m, "n":n, "k":k, "row_start":o.row_start, "dtype":dtype_name(o.dtype),
            "weight_decode_dtype":dtype_name(o.dtype), "layout":if o.strided {"strided"} else {"contiguous"},
            "input_strides":[k * factor, factor], "weight_strides":[k,1],
            "warmup":o.warmup, "samples":o.samples, "repeats":o.repeats,
            "weight_bytes":host_weight.storage().num_bytes(),
            "cache":"warm repeated operands", "device":device_info,
            "completion_mode":format!("{:?}",device.completion_mode()),
        });
        let result = json!({
            "kind":"gguf_weight_bench", "case":case,
            "timing":{"scope":"public Tensor matmul: output allocation, dispatch and completion; excludes loading, transfers and checks",
                "samples_us":times, "median_us":median, "min_us":sorted[0],
                "useful_tflops":2. * o.m as f64 * n as f64 * k as f64 / (median * 1e6)},
            "output":{"elements":actual.len(), "all_finite":true, "sum":sum, "l2_norm":l2, "max_abs":max_abs},
            "diagnostic":diagnostics
        });
        println!("{}", serde_json::to_string(&result)?);
        if let Some(directory) = &o.dump {
            std::fs::create_dir(directory)?;
            let weight_bytes = if host_weight.quantization().is_some() {
                clumsy_tensor::quantized::encoded_bytes(&host_weight).await?
            } else {
                to_le_bytes(&host_weight).await?
            };
            std::fs::write(directory.join("weight.bin"), &weight_bytes)?;
            std::fs::write(directory.join("input.bin"), to_le_bytes(&host_input).await?)?;
            std::fs::write(directory.join("output.bin"), to_le_bytes(&output).await?)?;
            let source_row_bytes = info.length / source_n;
            let manifest = json!({
                "schema":"clumsy.gguf-weight-execution-dump.v1", "case":case,
                "byte_order":"little", "dense_dtype":dtype_name(o.dtype),
                "files":{"input":"input.bin", "weight":"weight.bin", "output":"output.bin"},
                "weight":{"shape":[n,k], "format":host_weight.quantization().map(|f|f.name()),
                    "dense_dtype":if host_weight.quantization().is_none() {Some(dtype_name(o.dtype))} else {None},
                    "decode_dtype":dtype_name(o.dtype), "bytes":weight_bytes.len()},
                "source":{"path":o.path, "tensor":o.tensor, "ggml_type":info.ggml_type,
                    "shape":info.shape, "selected_file_offset":info.offset + (o.row_start * source_row_bytes) as u64,
                    "selected_file_bytes":n * source_row_bytes,
                    "import":"encoded tensors retain their GGUF format and block bytes; dense tensors use the requested benchmark dtype"},
                "input_layout":"dump contains logical row-major values; case.input_strides describes the executed allocation",
                "reference_operation":"linear(input rounded to dense_dtype, weights decoded and rounded to decode_dtype), F32 accumulation, output converted to dense_dtype",
                "scope":"saved outside timing; independent reference validation is separate",
                "result":result
            });
            std::fs::write(directory.join("manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
            println!("{}", json!({"kind":"numerical_dump","directory":directory}));
        }
        Ok(())
    }

    pub async fn main() -> Result<()> {
        let args = std::env::args().skip(1).collect::<Vec<_>>();
        match args.first().map(String::as_str) {
            Some("inventory") if args.len() == 2 => {
                let archive = GgufArchive::open(&args[1]).await?;
                println!("{}", serde_json::to_string(&inventory(&archive, Path::new(&args[1]))?)?);
                Ok(())
            }
            Some("run") => run(Options::parse(&args)?).await,
            _ => anyhow::bail!(
                "usage: gguf_weight_bench inventory FILE | run FILE TENSOR cpu|cuda|hip bf16|f16|f32 M REPEATS [options]"
            ),
        }
    }
}

fn main() -> clumsy_nn::Result<()> {
    #[cfg(feature = "ggml")]
    {
        clumsy_runtime::block_on(bench::main())
    }
    #[cfg(not(feature = "ggml"))]
    {
        anyhow::bail!("gguf_weight_bench requires --features ggml")
    }
}
