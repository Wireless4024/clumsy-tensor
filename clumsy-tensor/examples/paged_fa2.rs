//! Replay saved attention inputs through the stock BF16 paged cache.
//! Usage: paged_fa2 <input-directory> <new-output-directory> [timing-repetitions] [backward].
//! CLUMSY_DEVICE selects the backend. Native timing includes append and attention,
//! using events around a captured batch; setup, allocation and readback are excluded.
//! input.json records count (query suffix), len (KV history), heads, kv_heads, dim,
//! strided and provenance (reference backend/input identity). query.bin, key.bin,
//! value.bin and expected.bin are little-endian F32; expected is dense [count,heads,dim].
//! Strided Q/K backing has every logical scalar at an even offset; V is always dense.
//! native_bf16 selects BF16 input/output instead of F32 carrying BF16 matrix values.
//! BF16 output uses atol=1e-3, rtol=8e-3 across math modes and tile schedules.
//! F32 output retains atol=rtol=3e-5.
//! accuracy.json reports reference-local ULPs in the output dtype, independently of acceptance.
//! Backward requires native_bf16, grad.bin and expected_{dq,dk,dv}.bin.
//! It checks the production SDPA VJP at atol=rtol=3e-5 and times backward only,
//! including gradient initialization/conversion/GQA reduction, not saved forward.
use clumsy_tensor::autograd::{
    self,
    BackwardMode,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    paged::{
        Bf16PagedKv,
        KvSequence,
    },
};
use serde_json::Value;
use std::{
    fs,
    path::Path,
};
#[path = "common/paged_reference.rs"]
mod reference;

fn data(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    anyhow::ensure!(bytes.len().is_multiple_of(4), "invalid F32 backing");
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect())
}
async fn input(
    root: &Path,
    name: &str,
    shape: [usize; 3],
    strided: bool,
    native: bool,
    device: &Device,
) -> Result<Tensor> {
    let values = data(&root.join(format!("{name}.bin")))?;
    let factor = if strided { 2 } else { 1 };
    anyhow::ensure!(
        values.len() == shape.iter().product::<usize>() * factor,
        "wrong {name} backing size"
    );
    let tensor = if native {
        Tensor::from_slice_on(
            &values.iter().copied().map(BF16::from_f32).collect::<Vec<_>>(),
            &[values.len()],
            device,
        )
        .await?
    } else {
        Tensor::from_slice_on(&values, &[values.len()], device).await?
    };
    tensor.view(
        DynLayout::strided(&shape, &[shape[1] * shape[2] * factor, shape[2] * factor, factor])?,
        0,
    )
}
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn benchmark(
    device: &Device,
    repetitions: usize,
    scope: &str,
    mut run: impl AsyncFnMut() -> Result<()>,
) -> Result<Value> {
    for _ in 0..3 {
        run().await?;
    }
    let mut capture = clumsy_tensor::NativeGraphCapture::record(device)?;
    for _ in 0..repetitions {
        run().await?;
    }
    unsafe {
        capture.begin_capture()?;
    }
    let captured = async {
        for _ in 0..repetitions {
            run().await?;
        }
        Ok::<_, anyhow::Error>(())
    }
    .await;
    let graph = capture.finish();
    captured?;
    let mut graph = graph?;
    fn time<B: clumsy_gpu_driver::GpuBackend>(
        stream: &std::rc::Rc<clumsy_gpu_driver::Stream<B>>,
        graph: &mut clumsy_tensor::NativeGraph,
        repetitions: usize,
        scope: &str,
    ) -> Result<Value> {
        let mut start = stream.context().new_event(true)?;
        let mut end = stream.context().new_event(true)?;
        for _ in 0..3 {
            unsafe {
                graph.launch()?;
            }
        }
        let mut samples = Vec::new();
        for _ in 0..7 {
            start.record(stream)?;
            unsafe {
                graph.launch()?;
            }
            end.record(stream)?;
            samples.push(f64::from(start.elapsed_ms(&end)?) * 1000. / repetitions as f64);
        }
        let mut sorted = samples.clone();
        sorted.sort_by(f64::total_cmp);
        Ok(
            serde_json::json!({"sample_mean_us":samples,"median_us":sorted[3],"repetitions":repetitions,
            "scope":scope}),
        )
    }
    match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => {
            use sha2::Digest;
            device.inspect_image(&clumsy_kernels::NN, |source, image| {
                println!(
                    "NN_IMAGE source={source:?} sha256={}",
                    sha2::Sha256::digest(image)
                        .iter()
                        .map(|byte| format!("{byte:02x}"))
                        .collect::<String>()
                )
            })?;
            time(device.stream(), &mut graph, repetitions, scope)
        }
        #[cfg(feature = "hip")]
        Device::Hip(device) => {
            use sha2::Digest;
            device.inspect_image(&clumsy_kernels::NN, |image| {
                println!(
                    "NN_IMAGE sha256={}",
                    sha2::Sha256::digest(image)
                        .iter()
                        .map(|byte| format!("{byte:02x}"))
                        .collect::<String>()
                )
            })?;
            time(device.stream(), &mut graph, repetitions, scope)
        }
        _ => anyhow::bail!("native timing requires CUDA or HIP"),
    }
}
async fn backward(
    root: &Path,
    output: &Path,
    device: &Device,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    scale: f32,
    repetitions: Option<usize>,
) -> Result<()> {
    let query = query.with_grad_dtype(DType::BF16)?;
    let key = key.with_grad_dtype(DType::BF16)?;
    let value = value.with_grad_dtype(DType::BF16)?;
    let shape = std::array::from_fn(|i| query.layout().dim(i));
    let grad = input(root, "grad", shape, false, true, device).await?;
    let position = u32::try_from(key.layout().dim(0) - shape[0])?;
    let saved = clumsy_tensor::paged::sdpa(&query, &key, &value, position, scale, None).await?;
    let gradients = autograd::backward(&saved, Some(&grad), BackwardMode::Detached).await?;
    fs::create_dir(output)?;
    let mut reports = Vec::new();
    let mut passed = true;
    for (name, input) in [("dq", &query), ("dk", &key), ("dv", &value)] {
        let tensor = gradients.get(input)?.ok_or_else(|| anyhow::anyhow!("missing {name}"))?;
        let actual = tensor.to_dtype(DType::F32).await?.to_device(&Device::Cpu).await?;
        fs::write(output.join(format!("{name}.bin")), to_le_bytes(&actual).await?)?;
        let actual = actual.as_slice::<f32>()?;
        let expected = data(&root.join(format!("expected_{name}.bin")))?;
        anyhow::ensure!(actual.len() == expected.len(), "wrong {name} reference size");
        let mut failing = 0;
        let mut max_absolute_error = 0f32;
        for (&a, &b) in actual.iter().zip(&expected) {
            if !a.is_finite() || !b.is_finite() || (a - b).abs() > 3e-5 + 3e-5 * b.abs() {
                failing += 1;
            }
            max_absolute_error = max_absolute_error.max((a - b).abs());
        }
        passed &= failing == 0;
        reports.push(
            serde_json::json!({"gradient":name,"count":actual.len(),"failing_values":failing,
            "max_absolute_error":max_absolute_error,"atol":3e-5,"rtol":3e-5}),
        );
    }
    let accuracy = serde_json::json!({"correctness_pass":passed,"gradients":reports});
    fs::write(output.join("accuracy.json"), serde_json::to_vec_pretty(&accuracy)?)?;
    println!("BACKWARD_ACCURACY {accuracy}");
    anyhow::ensure!(passed, "backward differs from the saved reference; see accuracy.json");
    if let Some(repetitions) = repetitions {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        {
            let timing=benchmark(device,repetitions,"SDPA backward including gradient initialization, conversion and GQA reduction; excludes saved forward, allocation and readback",
                async || {drop(autograd::backward(&saved, Some(&grad), BackwardMode::Detached).await?);Ok(())}).await?;
            fs::write(output.join("timing.json"), serde_json::to_vec_pretty(&timing)?)?;
            println!("BACKWARD_TIMING {timing}");
        }
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        {
            let _ = repetitions;
            anyhow::bail!("native timing requires CUDA or HIP");
        }
    }
    Ok(())
}
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let root = std::path::PathBuf::from(
        args.next()
            .ok_or_else(|| anyhow::anyhow!("expected fixture directory and new output directory"))?,
    );
    let output = std::path::PathBuf::from(
        args.next()
            .ok_or_else(|| anyhow::anyhow!("expected new output directory"))?,
    );
    let repetitions = args.next().map(|value| value.parse::<usize>()).transpose()?;
    let backward_mode = match args.next().as_deref() {
        None => false,
        Some("backward") => true,
        _ => anyhow::bail!("expected backward mode"),
    };
    anyhow::ensure!(
        args.next().is_none() && repetitions != Some(0),
        "unexpected argument or zero timing repetitions"
    );
    let config: Value = serde_json::from_slice(&fs::read(root.join("input.json"))?)?;
    let get = |name: &str| -> Result<usize> {
        Ok(config[name].as_u64().ok_or_else(|| anyhow::anyhow!("missing {name}"))? as usize)
    };
    let (len, count, heads, kv_heads, dim) = (get("len")?, get("count")?, get("heads")?, get("kv_heads")?, get("dim")?);
    anyhow::ensure!(
        count > 0 && count <= len,
        "fixture must append a nonempty suffix of the KV history"
    );
    let strided = config["strided"].as_bool().unwrap_or(false);
    let native = config["native_bf16"].as_bool().unwrap_or(false);
    let device = Device::from_env()?;
    let query = input(&root, "query", [count, heads, dim], strided, native, &device).await?;
    let key = input(&root, "key", [len, kv_heads, dim], strided, native, &device).await?;
    let value = input(&root, "value", [len, kv_heads, dim], false, native, &device).await?;
    let scale = 1.0 / (dim as f32).sqrt();
    if backward_mode {
        anyhow::ensure!(native, "backward requires native_bf16");
        {
            return backward(&root, &output, &device, query, key, value, scale, repetitions).await;
        }
    }
    let block_size = 16;
    let blocks = (0..len.div_ceil(block_size) as u32).collect::<Vec<_>>();
    let mut cache = Bf16PagedKv::new(
        1,
        u32::try_from(blocks.len())?,
        block_size as u32,
        kv_heads,
        dim,
        &device,
    )
    .await?;
    if count != len {
        let prefill = cache
            .prepare(&[KvSequence {
                position: 0,
                count: len,
                blocks: &blocks,
            }])
            .await?;
        let zero = Tensor::from_slice_on(&vec![0f32; len * heads * dim], &[len, heads, dim], &device)
            .await?
            .to_dtype(query.dtype())
            .await?;
        cache.append_attention(0, &prefill, &zero, &key, &value, scale).await?;
    }
    let key = key.narrow(0, len - count, count)?;
    let value = value.narrow(0, len - count, count)?;
    let batch = cache
        .prepare(&[KvSequence {
            position: u32::try_from(len - count)?,
            count,
            blocks: &blocks,
        }])
        .await?;
    let actual = cache
        .append_attention(0, &batch, &query, &key, &value, scale)
        .await?
        .to_dtype(DType::F32)
        .await?
        .to_device(&Device::Cpu)
        .await?;
    fs::create_dir(&output)?;
    fs::write(output.join("output.bin"), to_le_bytes(&actual).await?)?;
    let expected = data(&root.join("expected.bin"))?;
    let actual = actual.as_slice::<f32>()?;
    anyhow::ensure!(actual.len() == expected.len(), "expected output shape differs");
    println!(
        "Clumsy {device:?} vs saved reference {}: identical Q/K/V in {}",
        config["provenance"],
        root.display()
    );
    let report = if native {
        let actual = actual.iter().copied().map(BF16::from_f32).collect::<Vec<_>>();
        let reference = expected.iter().copied().map(BF16::from_f32).collect::<Vec<_>>();
        anyhow::ensure!(
            expected
                .iter()
                .zip(&reference)
                .all(|(&a, &b)| a.is_nan() || a == b.to_f32()),
            "native BF16 reference contains higher-precision values; cannot narrow them for the ULP report"
        );
        clumsy_compute::accuracy::ulp_report(&actual, &reference)?
    } else {
        clumsy_compute::accuracy::ulp_report(&actual, &expected)?
    };
    let accuracy = serde_json::json!({
        "dtype":if native {"bf16"}else{"f32"},"metric":"reference-local ULP error",
        "count":report.count,"finite_pairs":report.finite_pairs,"nan_pairs":report.nan_pairs,"infinite_pairs":report.infinite_pairs,
        "bucket_upper_bounds":clumsy_compute::accuracy::ULP_BUCKET_UPPER_BOUNDS,"buckets":report.buckets,
        "percentiles":report.percentiles.map(|p|serde_json::json!({"p50":p.p50,"p90":p.p90,"p95":p.p95,"p99":p.p99})),
        "worst":report.worst.map(|w|serde_json::json!({"index":w.index,"actual":w.actual,"reference":w.reference,"absolute_error":w.absolute_error,"ulps":w.ulps})),
        "max_absolute_error":report.max_absolute_error,"rmse":report.rmse,
    });
    fs::write(output.join("accuracy.json"), serde_json::to_vec_pretty(&accuracy)?)?;
    println!("ULP_REPORT {accuracy}");
    let (atol, rtol) = reference::tolerance(native);
    let mut outside_strict = 0;
    for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
        anyhow::ensure!(
            reference::matches(a, b, native),
            "element {i}: actual={a}, reference={b}, bf16={native}, atol={atol}, rtol={rtol}"
        );
        if !reference::matches(a, b, false) {
            outside_strict += 1;
        }
    }
    println!(
        "PASS {} values at atol={atol}, rtol={rtol}, bf16={native}, outside_strict={outside_strict}",
        actual.len()
    );
    if let Some(repetitions) = repetitions {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        {
            let timing = benchmark(
                &device,
                repetitions,
                "append plus attention, native graph device interval; excludes preparation, allocation and readback",
                async || {
                    drop(cache.append_attention(0, &batch, &query, &key, &value, scale).await?);
                    Ok(())
                },
            )
            .await?;
            fs::write(output.join("timing.json"), serde_json::to_vec_pretty(&timing)?)?;
            println!("PAGED_TIMING {timing}");
        }
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        {
            let _ = repetitions;
            anyhow::bail!("native timing requires CUDA or HIP");
        }
    }
    Ok(())
}
