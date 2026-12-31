//! Bounded BF16-I/O comparison of FP8 execution policies and dense BF16 GEMM.
//!
//! ```bash
//! fp8_bench_features="cublaslt,hipblaslt"
//! fp8_bench_features+=",clumsy-kernels/kernel-nn,clumsy-kernels/kernel-data"
//! fp8_bench_features+=",clumsy-kernels/kernel-reduce,clumsy-kernels/kernel-abs"
//! fp8_bench_features+=",clumsy-kernels/dtype-f32,clumsy-kernels/dtype-bf16"
//! cargo run --locked --release -p clumsy-tensor --no-default-features \
//!   --features "$fp8_bench_features" --example fp8_execution_bench -- \
//!   cuda block 16 6144 2048 5 contiguous
//! ```
//!
//! Arguments: BACKEND MODE M N K REPEATS LAYOUT. BACKEND: cuda|hip (ordinal 0).
//! MODE: absmax|rows|block|mx|bf16. LAYOUT: contiguous|strided (activation K stride 2).
//! MX needs K divisible by 32. Short or strided K runs the public path only;
//! the prepared MX worker and its optional dump need contiguous K >= 64.
//! CLUMSY_TEST_KERNEL_IMAGES selects the supplied current device-image directory.
//! Weights are prepared once outside timing. Public wall time includes allocation,
//! activation preparation, validation readback, dispatch and completion. Prepared
//! stream-event spans exclude those preparation costs but can include submission
//! gaps; they are not profiler kernel durations. Numerical checks are benchmark
//! smoke checks against sampled F64 dots, not strict model/parity qualification.
//! For MODE=mx, CLUMSY_FP8_BENCH_DUMP names a new directory beneath an existing
//! parent for binary operands/output and a JSON manifest, written outside timing.
#[cfg(any(feature = "cuda", feature = "hip"))]
mod native {
    use clumsy_compute::encoding::{
        FP8_GRID_HEADER_BYTES,
        Fp8BlockLayout,
        Fp8Grid,
        ScaledF8E4M3FN,
    };
    use clumsy_compute::memory::Global;
    use clumsy_gpu_driver::{
        GpuBackend,
        Stream,
    };
    use clumsy_kernels::nn::{
        PreparedMatmul,
        gemm::{
            Bf16Args,
            Fp8Scales,
            HalfImage,
            ScaledFp8Args,
            ScaledFp8Image,
            select_bf16,
        },
        quantized::{
            QuantizedMatmulArgs,
            QuantizedMatmulKernel,
        },
    };
    #[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
    use clumsy_tensor::Gemm;
    use clumsy_tensor::{
        BF16,
        DType,
        Device,
        DynLayout,
        F8E4M3FN,
        Fp8Scale,
        QuantizedFormat,
        Result,
        Tensor,
    };
    use serde_json::{
        Value,
        json,
    };
    use std::rc::Rc;

    const SAMPLES: usize = 5;
    const WARMUP: usize = 3;

    struct Options {
        backend: String,
        mode: String,
        m: usize,
        n: usize,
        k: usize,
        repeats: usize,
        strided: bool,
        dump_directory: Option<std::path::PathBuf>,
    }
    impl Options {
        fn parse() -> Result<Self> {
            let a = std::env::args().skip(1).collect::<Vec<_>>();
            anyhow::ensure!(
                a.len() == 7,
                "usage: fp8_execution_bench cuda|hip absmax|rows|block|mx|bf16 M N K REPEATS contiguous|strided"
            );
            let o = Self {
                backend: a[0].clone(),
                mode: a[1].clone(),
                m: a[2].parse()?,
                n: a[3].parse()?,
                k: a[4].parse()?,
                repeats: a[5].parse()?,
                strided: match a[6].as_str() {
                    "contiguous" => false,
                    "strided" => true,
                    _ => anyhow::bail!("LAYOUT must be contiguous or strided"),
                },
                dump_directory: std::env::var_os("CLUMSY_FP8_BENCH_DUMP").map(std::path::PathBuf::from),
            };
            anyhow::ensure!(matches!(o.backend.as_str(), "cuda" | "hip"), "invalid backend");
            anyhow::ensure!(
                matches!(o.mode.as_str(), "absmax" | "rows" | "block" | "mx" | "bf16"),
                "invalid mode"
            );
            anyhow::ensure!(
                [o.m, o.n, o.k].iter().all(|&x| x > 0 && x <= 8192),
                "dimensions must be 1..8192"
            );
            anyhow::ensure!((1..=1000).contains(&o.repeats), "repeats must be 1..1000");
            anyhow::ensure!(
                o.m * o.k * 2 + o.n * o.k + o.m * o.n <= 64 * 1024 * 1024,
                "combined backing extent exceeds 64M elements"
            );
            anyhow::ensure!(
                2u128 * o.m as u128 * o.n as u128 * o.k as u128 * o.repeats as u128 * SAMPLES as u128
                    <= 10_000_000_000_000,
                "sample work exceeds 10 trillion operations; reduce repeats"
            );
            anyhow::ensure!(
                o.mode != "mx" || o.k.is_multiple_of(32),
                "MX fixture requires K divisible by 32"
            );
            if let Some(directory) = &o.dump_directory {
                anyhow::ensure!(o.mode == "mx", "CLUMSY_FP8_BENCH_DUMP requires MODE=mx");
                anyhow::ensure!(
                    !directory.as_os_str().is_empty() && !directory.exists(),
                    "CLUMSY_FP8_BENCH_DUMP must name a new, nonempty directory"
                );
                let parent = directory.parent().filter(|p| !p.as_os_str().is_empty());
                anyhow::ensure!(
                    parent.unwrap_or(std::path::Path::new(".")).is_dir(),
                    "CLUMSY_FP8_BENCH_DUMP parent directory must already exist"
                );
            }
            Ok(o)
        }
        fn fp8_activations(&self) -> bool {
            matches!(self.mode.as_str(), "absmax" | "rows" | "block")
        }
        fn scale(&self) -> Fp8Scale {
            match self.mode.as_str() {
                "rows" => Fp8Scale::DynamicRows,
                "block" => Fp8Scale::DynamicGroups,
                _ => Fp8Scale::AbsMax,
            }
        }
        fn case(&self) -> Value {
            json!({"backend":self.backend,"mode":self.mode,"m":self.m,"n":self.n,"k":self.k,
                "repeats":self.repeats,"samples":SAMPLES,"warmup":WARMUP,"cache":"warm repeated operands","layout":if self.strided {"strided"} else {"contiguous"},
                "activation_dtype":"bf16","output_dtype":"bf16","weight_layout":"row_major_NK_transposed_view"})
        }
    }

    fn emit(o: &Options, kind: &str, detail: Value) {
        println!("{}", json!({"kind":kind,"case":o.case(),"detail":detail}));
    }
    fn dump_mx(o: &Options, input: &[BF16], weight: &[u8], public: &[BF16], prepared: &[BF16]) -> Result<()> {
        let Some(directory) = &o.dump_directory else {
            return Ok(());
        };
        let layout = Fp8BlockLayout::new(o.n, o.k, Fp8Grid::Row32)?;
        anyhow::ensure!(weight.len() == layout.byte_len()?, "MX dump encoded weight extent");
        layout.validate_header(&weight[..FP8_GRID_HEADER_BYTES])?;
        anyhow::ensure!(
            input.len() == o.m * o.k && public.len() == o.m * o.n && prepared.len() == public.len(),
            "MX dump dense tensor extent"
        );
        // Exclusive creation prevents an accidental overwrite of another run.
        std::fs::create_dir(directory)?;
        for (name, values) in [
            ("input.bf16.bin", input),
            ("public.bf16.bin", public),
            ("prepared.bf16.bin", prepared),
        ] {
            let bytes = values
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect::<Vec<_>>();
            std::fs::write(directory.join(name), bytes)?;
        }
        std::fs::write(directory.join("weight.mx.bin"), weight)?;
        let manifest = json!({
            "schema":"clumsy.fp8.mx-execution-dump.v1", "case":o.case(),
            "byte_order":"little", "dense_dtype":"BF16",
            "files":{"input":"input.bf16.bin", "weight":"weight.mx.bin",
                     "public":"public.bf16.bin", "prepared":"prepared.bf16.bin"},
            "weight":{"format":"BlockScaledF8E4M3FN", "rows":o.n, "columns":o.k,
                "row_group":1, "column_group":32, "header_bytes":FP8_GRID_HEADER_BYTES,
                "payload_dtype":"E4M3FN", "scale_dtype":"F32", "scale_offset":layout.scale_offset()?,
                "scale_count":layout.scale_count()?, "bytes":weight.len()},
            "reference_operation":"linear(input_bf16, BF16(F32(E4M3FN(code)) * F32(scale)))",
            "accumulation_dtype":"F32", "output_dtype":"BF16",
            "input_layout":"logical row-major values; case.layout identifies contiguous or K-stride-2 input",
            "scope":"saved outside timing; weight is the native encoded allocation used by this run"
        });
        std::fs::write(directory.join("manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
        emit(
            o,
            "numerical_dump",
            json!({"directory":directory,"schema":manifest["schema"]}),
        );
        Ok(())
    }
    fn latency(times: &[f64]) -> Value {
        let mut sorted = times.to_vec();
        sorted.sort_by(f64::total_cmp);
        let median = sorted[sorted.len() / 2];
        json!({"samples_us":times,"median_us":median,"min_us":sorted[0]})
    }
    fn timing(times: &[f64], o: &Options) -> Value {
        let mut result = latency(times);
        let median = result["median_us"].as_f64().expect("finite measured latency");
        result["useful_tflops"] = json!((2. * o.m as f64 * o.n as f64 * o.k as f64) / (median * 1e6));
        result
    }
    fn vendor_stats(device: &Device) -> Value {
        match device {
            #[cfg(feature = "cublaslt")]
            Device::Cuda(d) => stats_json(d.vendor_gemm_stats()),
            #[cfg(feature = "hipblaslt")]
            Device::Hip(d) => stats_json(d.vendor_gemm_stats()),
            _ => Value::Null,
        }
    }
    #[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
    fn stats_json(s: clumsy_gpu_driver::blaslt::Stats) -> Value {
        json!({"executions":s.executions,"cache_hits":s.cache_hits,"cached_plans":s.cached_plans,"workspace_bytes":s.workspace_bytes})
    }
    fn execution_delta(before: &Value, after: &Value) -> Option<u64> {
        after["executions"]
            .as_u64()?
            .checked_sub(before["executions"].as_u64()?)
    }
    fn plan<A, W>(device: &Device, kernel: &clumsy_compute::TypedKernel<A, W>, args: &A, work: &W) -> Result<String> {
        let p = match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(d) => d.plan(&clumsy_kernels::NN, kernel, args, work)?,
            #[cfg(feature = "hip")]
            Device::Hip(d) => d.plan(&clumsy_kernels::NN, kernel, args, work)?,
            _ => anyhow::bail!("native device required"),
        };
        Ok(format!("{p:?}"))
    }
    unsafe fn launch<A, W>(
        device: &Device,
        kernel: &clumsy_compute::TypedKernel<A, W>,
        args: &A,
        work: &W,
    ) -> Result<()> {
        match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(d) => unsafe {
                d.launch(&clumsy_kernels::NN, kernel, args, work)?;
            },
            #[cfg(feature = "hip")]
            Device::Hip(d) => unsafe {
                d.launch(&clumsy_kernels::NN, kernel, args, work)?;
            },
            _ => anyhow::bail!("native device required"),
        }
        Ok(())
    }
    fn event_times<B: GpuBackend>(
        stream: &Rc<Stream<B>>,
        repeats: usize,
        mut run: impl FnMut() -> Result<()>,
    ) -> Result<Vec<f64>> {
        for _ in 0..WARMUP {
            run()?;
        }
        let mut start = stream.context().new_event(true)?;
        let mut end = stream.context().new_event(true)?;
        let mut times = Vec::new();
        for _ in 0..SAMPLES {
            start.record(stream)?;
            for _ in 0..repeats {
                run()?;
            }
            end.record(stream)?;
            times.push(f64::from(start.elapsed_ms(&end)?) * 1000. / repeats as f64);
        }
        Ok(times)
    }
    async fn wall_times(
        device: &Device,
        repeats: usize,
        mut run: impl AsyncFnMut() -> Result<Tensor>,
    ) -> Result<(Tensor, Vec<f64>)> {
        for _ in 0..WARMUP {
            std::hint::black_box(run().await?);
        }
        let mut times = Vec::new();
        let mut last = None;
        for _ in 0..SAMPLES {
            device.synchronize().await?;
            let start = std::time::Instant::now();
            for _ in 0..repeats {
                last = Some(std::hint::black_box(run().await?));
            }
            device.synchronize().await?;
            times.push(start.elapsed().as_secs_f64() * 1e6 / repeats as f64);
        }
        Ok((last.expect("positive repetitions"), times))
    }
    async fn prepare(input: &Tensor, mode: &str) -> Result<Tensor> {
        match mode {
            "absmax" => clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(input, Fp8Scale::AbsMax).await,
            "rows" => clumsy_tensor::quantized::quantize_fp8_rowwise(input).await,
            "block" => clumsy_tensor::quantized::quantize_fp8_groupwise(input).await,
            _ => anyhow::bail!("this mode retains dense activations"),
        }
    }
    async fn public(input: &Tensor, weight: &Tensor, o: &Options) -> Result<Tensor> {
        if o.fp8_activations() {
            clumsy_tensor::operation::linalg::scaled_mm(input, weight, o.scale()).await
        } else {
            input.matmul(weight, None).await
        }
    }

    // A synthetic valid MX weight allocation. This does not implement or qualify
    // an external producer: it exercises imported E4M3 codes with power-of-two
    // group32 scales, using the production weight-only execution contract.
    fn mx_bytes(weights: &[BF16], n: usize, k: usize) -> Result<(QuantizedFormat, Vec<u8>)> {
        let layout = Fp8BlockLayout::new(n, k, Fp8Grid::Row32)?;
        let mut bytes = vec![0u8; layout.byte_len()?];
        bytes[..FP8_GRID_HEADER_BYTES].copy_from_slice(&layout.header()?);
        for (g, values) in weights.as_chunks::<32>().0.iter().enumerate() {
            let peak = values.iter().fold(0f32, |p, x| p.max(x.to_f32().abs()));
            let scale = if peak == 0. {
                1.
            } else {
                2f32.powi((peak / 448.).log2().ceil() as i32)
            };
            let offset = layout.scale_offset()? + g * 4;
            bytes[offset..offset + 4].copy_from_slice(&scale.to_le_bytes());
            for (j, &v) in values.iter().enumerate() {
                bytes[FP8_GRID_HEADER_BYTES + g * 32 + j] = F8E4M3FN::from_f32_saturating(v.to_f32() / scale).to_bits();
            }
        }
        Ok((QuantizedFormat::BlockScaledF8E4M3FN(layout), bytes))
    }

    fn decode(bytes: &[u8], format: QuantizedFormat, i: usize, rounded: bool) -> f64 {
        let (code, offset) = match format {
            QuantizedFormat::ScaledF8E4M3FN => (bytes[16 + i], 0),
            QuantizedFormat::BlockScaledF8E4M3FN(l) => {
                let row = i / l.columns as usize;
                let column = i % l.columns as usize;
                let (row_group, column_group) = l.grid.groups();
                let g = if l.grid == Fp8Grid::FullRow {
                    row
                } else {
                    (row / row_group as usize) * (l.columns as usize).div_ceil(column_group as usize)
                        + column / column_group as usize
                };
                (bytes[32 + i], l.scale_offset().expect("validated layout") + 4 * g)
            }
            _ => unreachable!("E4M3 benchmark"),
        };
        let scale = f32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("scale"));
        let code = F8E4M3FN::from_bits(code).to_f32();
        if rounded {
            f64::from(BF16::from_f32(code * scale).to_f32())
        } else {
            f64::from(code) * f64::from(scale)
        }
    }
    struct Reference {
        cells: Vec<(usize, f64, f64)>,
    }
    impl Reference {
        fn new(
            o: &Options,
            lhs: &[BF16],
            weights: &[BF16],
            a: Option<(&[u8], QuantizedFormat)>,
            b: Option<(&[u8], QuantizedFormat)>,
        ) -> Self {
            let mut cells = Vec::new();
            for row in [0, o.m / 2, o.m - 1] {
                for col in [0, o.n / 2, o.n - 1] {
                    let index = row * o.n + col;
                    if cells.iter().any(|&(i, _, _)| i == index) {
                        continue;
                    }
                    let mut sum = 0f64;
                    let mut sum_abs = 0f64;
                    for inner in 0..o.k {
                        let x = a.map_or_else(
                            || f64::from(lhs[row * o.k + inner].to_f32()),
                            |(v, f)| decode(v, f, row * o.k + inner, false),
                        );
                        let w = b.map_or_else(
                            || f64::from(weights[col * o.k + inner].to_f32()),
                            |(v, f)| decode(v, f, col * o.k + inner, o.mode == "mx"),
                        );
                        sum += x * w;
                        sum_abs += (x * w).abs();
                    }
                    let expected = f64::from(BF16::from_f32(sum as f32).to_f32());
                    // BF16 output rounding plus a conditioned arithmetic budget.
                    // Strict operator/model qualification remains in existing tests.
                    let budget =
                        sum_abs / if o.fp8_activations() { 4096. } else { 1_048_576. } + expected.abs() / 128. + 1e-4;
                    cells.push((index, expected, budget));
                }
            }
            Self { cells }
        }
        fn verify(&self, values: &[BF16]) -> Result<Value> {
            anyhow::ensure!(
                values.iter().all(|v| v.to_f32().is_finite()),
                "nonfinite benchmark output"
            );
            let mut max_error = 0f64;
            let mut max_ratio = 0f64;
            for &(i, want, budget) in &self.cells {
                let got = f64::from(values[i].to_f32());
                let error = (got - want).abs();
                max_error = max_error.max(error);
                max_ratio = max_ratio.max(error / budget);
                anyhow::ensure!(
                    error <= budget,
                    "benchmark smoke cell {i}: {got} vs {want}, error {error}, budget {budget}"
                );
            }
            Ok(
                json!({"checked_cells":self.cells.len(),"all_outputs_finite":true,"max_abs_error":max_error,"max_error_over_budget":max_ratio,
                "reference":"sampled F64 dot with policy-specific decoding and BF16 output; benchmark smoke only"}),
            )
        }
    }

    #[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
    enum Vendor {
        #[cfg(feature = "cublaslt")]
        Cuda(clumsy_gpu_driver::cublaslt::Handle),
        #[cfg(feature = "hipblaslt")]
        Hip(clumsy_gpu_driver::hipblaslt::Handle),
    }
    #[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
    impl Vendor {
        fn new(device: &Device) -> Result<Option<Self>> {
            Ok(match device {
                #[cfg(feature = "cublaslt")]
                Device::Cuda(d) => Some(Self::Cuda(clumsy_gpu_driver::cublaslt::Handle::new(
                    d.stream().clone(),
                )?)),
                #[cfg(feature = "hipblaslt")]
                Device::Hip(d) => Some(Self::Hip(clumsy_gpu_driver::hipblaslt::Handle::new(
                    d.stream().clone(),
                )?)),
                _ => None,
            })
        }
        fn stats(&self) -> Value {
            match self {
                #[cfg(feature = "cublaslt")]
                Self::Cuda(h) => stats_json(h.stats()),
                #[cfg(feature = "hipblaslt")]
                Self::Hip(h) => stats_json(h.stats()),
            }
        }
        unsafe fn enqueue(
            &mut self,
            dense: &clumsy_gpu_driver::blaslt::Matmul,
            scaled: Option<&clumsy_gpu_driver::blaslt::ScaledFp8Matmul>,
        ) -> Result<bool> {
            Ok(match self {
                #[cfg(feature = "cublaslt")]
                Self::Cuda(h) => unsafe {
                    if let Some(s) = scaled {
                        h.matmul_scaled_fp8(s)?
                    } else {
                        h.matmul(dense)?
                    }
                },
                #[cfg(feature = "hipblaslt")]
                Self::Hip(h) => unsafe {
                    if let Some(s) = scaled {
                        h.matmul_scaled_fp8(s)?
                    } else {
                        h.matmul(dense)?
                    }
                },
            })
        }
    }

    async fn run_device<B: GpuBackend>(device: Device, stream: &Rc<Stream<B>>, o: &Options) -> Result<()> {
        let logical = (0..o.m * o.k)
            .map(|i| BF16::from_f32(((i * 17 % 101) as f32 - 50.) / 113.))
            .collect::<Vec<_>>();
        let weights = (0..o.n * o.k)
            .map(|i| BF16::from_f32(((i * 29 % 97) as f32 - 48.) / 127.))
            .collect::<Vec<_>>();
        let factor = if o.strided { 2 } else { 1 };
        let mut backing = vec![BF16::from_f32(0.); logical.len() * factor];
        for (i, &value) in logical.iter().enumerate() {
            backing[i * factor] = value;
        }
        let input = Tensor::from_slice_on(&backing, &[backing.len()], &device)
            .await?
            .view(DynLayout::strided(&[o.m, o.k], &[o.k * factor, factor])?, 0)?;
        let dense_weight = Tensor::from_slice_on(&weights, &[o.n, o.k], &device).await?;
        let weight = match o.mode.as_str() {
            "bf16" => dense_weight.clone(),
            "block" => clumsy_tensor::quantized::quantize_fp8_blockwise(&dense_weight).await?,
            "mx" => {
                let (format, bytes) = mx_bytes(&weights, o.n, o.k)?;
                clumsy_tensor::quantized::from_encoded_format(format, &bytes, &device)
                    .await?
                    .reshape(&[o.n, o.k])?
                    .with_dequant_dtype(DType::BF16)?
            }
            _ => clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&dense_weight, Fp8Scale::AbsMax).await?,
        };
        let rhs_format = weight.quantization();
        let rhs_bytes = if rhs_format.is_some() {
            Some(clumsy_tensor::quantized::encoded_bytes(&weight).await?)
        } else {
            None
        };
        let weight_t = weight.permute(&[1, 0])?;
        let (activation, prep_times) = if o.fp8_activations() {
            let (a, t) = wall_times(&device, o.repeats, async || prepare(&input, &o.mode).await).await?;
            (Some(a), Some(t))
        } else {
            (None, None)
        };
        let lhs_format = activation.as_ref().and_then(Tensor::quantization);
        let lhs_bytes = if let Some(a) = &activation {
            Some(clumsy_tensor::quantized::encoded_bytes(a).await?)
        } else {
            None
        };
        let reference = Reference::new(
            o,
            &logical,
            &weights,
            lhs_bytes.as_deref().zip(lhs_format),
            rhs_bytes.as_deref().zip(rhs_format),
        );
        if let Some(t) = prep_times {
            emit(
                o,
                "activation_prepare_wall",
                json!({"scope":"allocation+contiguous_copy_if_needed+scale_fitting+encoding+validation_readback+completion",
                "timing":latency(&t),"encoded_bytes":lhs_bytes.as_ref().map(Vec::len)}),
            );
        } else {
            emit(
                o,
                "activation_prepare_skip",
                json!({"reason":"dense activations retained"}),
            );
        }
        let before = vendor_stats(&device);
        let (output, times) = wall_times(&device, o.repeats, async || public(&input, &weight_t, o).await).await?;
        let after = vendor_stats(&device);
        let output = output.to_device(&Device::Cpu).await?;
        let public_values = output.as_slice::<BF16>()?.to_vec();
        emit(
            o,
            "public_wall",
            json!({"scope":"allocation+activation_preparation_if_any+matmul+completion","timing":timing(&times,o),
            "vendor_executions_delta":execution_delta(&before,&after),"vendor_before":before,"vendor_after":after,
            "verification":reference.verify(&public_values)?,"weight_bytes":weight.storage().num_bytes(),
            "mx_source":if o.mode == "mx" {Some("synthetic valid group32 power-of-two scales; no producer compatibility claim")} else {None}}),
        );

        // Reuse exactly the production quantizer's bytes. Copies and all resource
        // creation precede timing; pointer guards remain alive for every enqueue.
        let dense_a = stream.clone_htod(&backing)?;
        let dense_b = stream.clone_htod(&weights)?;
        let encoded_a = stream.clone_htod(lhs_bytes.as_deref().unwrap_or(&[0u8; 16]))?;
        let encoded_b = stream.clone_htod(rhs_bytes.as_deref().unwrap_or(&[0u8; 16]))?;
        let mut raw_output = stream.clone_htod(&vec![BF16::from_f32(f32::NAN); o.m * o.n])?;
        let lhs_layout = if o.fp8_activations() {
            DynLayout::contiguous(&[o.m, o.k])?
        } else {
            DynLayout::strided(&[o.m, o.k], &[o.k * factor, factor])?
        };
        let prepared = PreparedMatmul::new(&lhs_layout, &DynLayout::strided(&[o.k, o.n], &[1, o.k])?)?;
        anyhow::ensure!(
            prepared.metadata().is_empty(),
            "rank-two benchmark needs no device batch metadata"
        );
        let (times, kernel_name, selected_plan, algorithm) = {
            let (a, _a) = dense_a.device_ptr(stream)?;
            let (b, _b) = dense_b.device_ptr(stream)?;
            let (ea, _ea) = encoded_a.device_ptr(stream)?;
            let (eb, _eb) = encoded_b.device_ptr(stream)?;
            let (c, _c) = raw_output.device_ptr_mut(stream)?;
            if o.fp8_activations() {
                let (left, lhs) = Fp8Scales::operand::<F8E4M3FN>(ea as *const u8, lhs_format.expect("encoded A"), 0)?;
                let (right, rhs) = Fp8Scales::operand::<F8E4M3FN>(eb as *const u8, rhs_format.expect("encoded W"), 0)?;
                let mut gemm = prepared.gemm(left, right, c as *mut BF16)?;
                gemm.axes = Global::new(core::ptr::null());
                let args = ScaledFp8Args { gemm, lhs, rhs };
                let kernel = device.with_module(&clumsy_kernels::NN, |rt| {
                    let image = rt.image_fact::<ScaledFp8Image<ScaledFp8Args<F8E4M3FN, BF16>>>()?;
                    args.select(Some(image))
                        .ok_or_else(|| anyhow::anyhow!("no scaled FP8 entry in NN image"))
                })?;
                let selected = plan(&device, &kernel, &args, &())?;
                let t = event_times(stream, o.repeats, || unsafe { launch(&device, &kernel, &args, &()) })?;
                (t, kernel.name(), selected, "scaled_fp8")
            } else if o.mode == "mx" {
                let args = QuantizedMatmulArgs::new(
                    prepared.bind(a as *const BF16, core::ptr::null(), c as *mut BF16),
                    eb as *const u8,
                    0,
                );
                let Some(kernel) =
                    <BF16 as QuantizedMatmulKernel>::kernels(rhs_format.expect("encoded W"), DType::BF16)
                        .expect("MX entries")
                        .optimized(&args)
                else {
                    let reason = "prepared MX worker requires contiguous K >= 64";
                    anyhow::ensure!(o.dump_directory.is_none(), "cannot dump MX outputs: {reason}");
                    emit(o, "prepared_custom_skip", json!({"reason":reason}));
                    emit(
                        o,
                        "prepared_vendor_skip",
                        json!({"reason":"vendor adapter does not support MX"}),
                    );
                    return Ok(());
                };
                let selected = plan(&device, &kernel, &args, &())?;
                // Keep the report labels, but identify the worker from the entry actually launched.
                let algorithm = match kernel.name().rsplit('_').next() {
                    Some("matrix") => "Mxfp8Bf16Matrix",
                    Some("mmvq") => "Mmvq",
                    Some("mmq") => "Mmq",
                    _ => kernel.name(),
                };
                let t = event_times(stream, o.repeats, || unsafe { launch(&device, &kernel, &args, &()) })?;
                (t, kernel.name(), selected, algorithm)
            } else {
                let mut gemm = prepared.gemm(a as *const BF16, b as *const BF16, c as *mut BF16)?;
                gemm.axes = Global::new(core::ptr::null());
                let args = Bf16Args {
                    gemm,
                    bias: Global::new(core::ptr::null()),
                    bias_stride: 0,
                };
                let kernel = device.with_module(&clumsy_kernels::NN, |rt| {
                    Ok(select_bf16(&args, Some(rt.image_fact::<HalfImage>()?)).direct)
                })?;
                let selected = plan(&device, &kernel, &args, &())?;
                let t = event_times(stream, o.repeats, || unsafe { launch(&device, &kernel, &args, &()) })?;
                (t, kernel.name(), selected, "dense_custom_direct")
            }
        };
        let raw_values = stream.clone_dtoh(&raw_output)?;
        let max_diff = raw_values
            .iter()
            .zip(&public_values)
            .fold(0f32, |m, (a, b)| m.max((a.to_f32() - b.to_f32()).abs()));
        emit(
            o,
            "prepared_custom_stream",
            json!({"scope":"prepared_operands+repeated_launches; stream elapsed includes possible host submission gaps",
            "timing":timing(&times,o),"kernel":kernel_name,"plan":selected_plan,"algorithm":algorithm,
            "verification":reference.verify(&raw_values)?,"max_abs_difference_from_public":max_diff}),
        );
        if o.dump_directory.is_some() {
            dump_mx(
                o,
                &logical,
                rhs_bytes.as_deref().expect("MX encoded weight"),
                &public_values,
                &raw_values,
            )?;
        }

        #[cfg(any(feature = "cublaslt", feature = "hipblaslt"))]
        if matches!(o.mode.as_str(), "bf16" | "absmax") {
            if let Some(mut handle) = Vendor::new(&device)? {
                use clumsy_gpu_driver::blaslt::{
                    Matmul,
                    ScaledFp8Matmul,
                };
                let mut vendor_output = stream.clone_htod(&vec![BF16::from_f32(f32::NAN); o.m * o.n])?;
                let (supported, times, before, after) = {
                    let (a, _a) = dense_a.device_ptr(stream)?;
                    let (b, _b) = dense_b.device_ptr(stream)?;
                    let (ea, _ea) = encoded_a.device_ptr(stream)?;
                    let (eb, _eb) = encoded_b.device_ptr(stream)?;
                    let (c, _c) = vendor_output.device_ptr_mut(stream)?;
                    let dense = Matmul {
                        lhs: a as *const _,
                        rhs: b as *const _,
                        output: c as *mut _,
                        dtype: DType::BF16,
                        operation: Gemm::default(),
                        shape: [o.m as u64, o.n as u64, o.k as u64],
                        lhs_strides: [(o.k * factor) as u64, factor as u64],
                        rhs_strides: [1, o.k as u64],
                        batch_count: 1,
                        batch_strides: [0, 0],
                    };
                    let scaled = if o.mode == "absmax" {
                        Some(ScaledFp8Matmul {
                            product: Matmul {
                                lhs: (ea + 16) as *const _,
                                rhs: (eb + 16) as *const _,
                                dtype: DType::F8E4M3FN,
                                lhs_strides: [o.k as u64, 1],
                                ..dense
                            },
                            output_dtype: DType::BF16,
                            lhs_scale: ea as *const f32,
                            rhs_scale: eb as *const f32,
                        })
                    } else {
                        None
                    };
                    let before = handle.stats();
                    let supported = unsafe { handle.enqueue(&dense, scaled.as_ref())? };
                    let times = if supported {
                        Some(event_times(stream, o.repeats, || {
                            anyhow::ensure!(
                                unsafe { handle.enqueue(&dense, scaled.as_ref())? },
                                "warmed vendor plan became unavailable"
                            );
                            Ok(())
                        })?)
                    } else {
                        None
                    };
                    (supported, times, before, handle.stats())
                };
                if supported {
                    let values = stream.clone_dtoh(&vendor_output)?;
                    emit(
                        o,
                        "prepared_vendor_stream",
                        json!({"scope":"prepared_operands+repeated_vendor_enqueues; stream elapsed includes possible host submission gaps",
                        "timing":timing(&times.expect("supported timing"),o),"vendor_executions_delta":execution_delta(&before,&after),
                        "vendor_before":before,"vendor_after":after,"verification":reference.verify(&values)?}),
                    );
                } else {
                    emit(
                        o,
                        "prepared_vendor_skip",
                        json!({"reason":"unsupported_format_layout_or_device","vendor_before":before,"vendor_after":after}),
                    );
                }
            } else {
                emit(
                    o,
                    "prepared_vendor_skip",
                    json!({"reason":"backend vendor feature disabled"}),
                );
            }
        } else {
            emit(
                o,
                "prepared_vendor_skip",
                json!({"reason":"vendor adapter supports scalar scales or dense BF16, not this policy"}),
            );
        }
        #[cfg(not(any(feature = "cublaslt", feature = "hipblaslt")))]
        emit(o, "prepared_vendor_skip", json!({"reason":"vendor features disabled"}));
        Ok(())
    }

    pub async fn run() -> Result<()> {
        let o = Options::parse()?;
        let directory = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES");
        let images = directory
            .as_ref()
            .map(|p| clumsy_kernels::Image::from_directory(std::path::Path::new(p)))
            .transpose()?;
        match o.backend.as_str() {
            #[cfg(feature = "cuda")]
            "cuda" => {
                let d = match images {
                    Some(i) => clumsy_tensor::CudaDevice::with_images(0, i)?,
                    None => clumsy_tensor::CudaDevice::new(0)?,
                };
                emit(
                    &o,
                    "device",
                    json!({"ordinal":0,"sm":d.gpu().compute_capability,"images_directory":directory.as_ref().map(|x|x.to_string_lossy())}),
                );
                for (name, module) in [("nn", &clumsy_kernels::NN), ("data", &clumsy_kernels::DATA)] {
                    d.inspect_image(module, |source, image| {
                        emit(
                            &o,
                            "image",
                            json!({"module":name,"source":format!("{source:?}"),"bytes":image.len()}),
                        )
                    })?;
                }
                run_device(Device::Cuda(d.clone()), d.stream(), &o).await
            }
            #[cfg(feature = "hip")]
            "hip" => {
                let d = match images {
                    Some(i) => clumsy_tensor::HipDevice::with_images(0, i)?,
                    None => clumsy_tensor::HipDevice::new(0)?,
                };
                emit(
                    &o,
                    "device",
                    json!({"ordinal":0,"gfx":d.context().gfx_arch()?,"images_directory":directory.as_ref().map(|x|x.to_string_lossy())}),
                );
                for (name, module) in [("nn", &clumsy_kernels::NN), ("data", &clumsy_kernels::DATA)] {
                    d.inspect_image(module, |image| {
                        emit(&o, "image", json!({"module":name,"source":"Hsaco","bytes":image.len()}))
                    })?;
                }
                run_device(Device::Hip(d.clone()), d.stream(), &o).await
            }
            _ => anyhow::bail!("requested backend was not enabled at build time"),
        }
    }
}
fn main() -> clumsy_tensor::Result<()> {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    {
        clumsy_runtime::block_on(native::run())
    }
    #[cfg(not(any(feature = "cuda", feature = "hip")))]
    {
        anyhow::bail!("enable cuda/hip, optionally cublaslt/hipblaslt")
    }
}
