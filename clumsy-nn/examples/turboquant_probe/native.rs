//! Native validation of the public cache, separate from codec distortion.
use super::{
    load,
    relative,
    softmax,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::encoding::turboquant::Mse;
use clumsy_nn::{
    BF16,
    Device,
    Tensor,
};
use clumsy_tensor::paged::{
    Bf16PagedKv,
    KvSequence,
    TurboQuantPagedKv,
};
use serde_json::{
    Value,
    json,
};
use std::{
    fs,
    path::Path,
};

fn basis(plan: &Mse, input: &[f32]) -> Result<Vec<f32>> {
    let mut output = vec![0.; input.len()];
    let mut codes = vec![0; plan.codes_len()];
    for (input, output) in input
        .chunks_exact(plan.dimension())
        .zip(output.chunks_exact_mut(plan.dimension()))
    {
        let norm = plan.encode(input, &mut codes)?;
        for (i, out) in output.iter_mut().enumerate() {
            let index = clumsy_compute::encoding::turboquant::index(&codes, plan.bits(), i);
            *out = if norm == 0. {
                0.
            } else {
                BF16::from_f32(norm * plan.centroids()[index]).to_f32()
            };
        }
    }
    Ok(output)
}
fn rotate_query(plan: &Mse, input: &[f32]) -> Vec<f32> {
    let dim = plan.dimension();
    let mut output = vec![0.; input.len()];
    for (input, output) in input.chunks_exact(dim).zip(output.chunks_exact_mut(dim)) {
        for (r, out) in output.iter_mut().enumerate() {
            let mut sum = 0f32;
            for d in 0..dim {
                sum += plan.rotation()[r * dim + d] * input[d];
            }
            *out = BF16::from_f32(sum).to_f32();
        }
    }
    output
}
// Independent dense F64 causal/GQA reference. No production page mapping, FA2
// scheduling, softmax primitive or matrix engine is used here.
fn context(q: &[f32], k: &[f32], v: &[f32], [tokens, heads, dim]: [usize; 3], kv_heads: usize) -> Vec<f64> {
    let scale = (1. / (dim as f32).sqrt()) as f64;
    let mut output = vec![0.; q.len()];
    let mut scores = vec![0.; tokens];
    for t in 0..tokens {
        for h in 0..heads {
            let head = h / (heads / kv_heads);
            let query = &q[(t * heads + h) * dim..][..dim];
            for p in 0..=t {
                let key = &k[(p * kv_heads + head) * dim..][..dim];
                scores[p] = query.iter().zip(key).map(|(&q, &k)| q as f64 * k as f64).sum::<f64>() * scale;
            }
            softmax(&mut scores[..=t]);
            let output = &mut output[(t * heads + h) * dim..][..dim];
            for p in 0..=t {
                let value = &v[(p * kv_heads + head) * dim..][..dim];
                for (out, &v) in output.iter_mut().zip(value) {
                    *out += scores[p] * v as f64;
                }
            }
        }
    }
    output
}
fn inverse(plan: &Mse, input: &[f64]) -> Vec<f64> {
    let dim = plan.dimension();
    let mut output = vec![0.; input.len()];
    for (input, output) in input.chunks_exact(dim).zip(output.chunks_exact_mut(dim)) {
        for (d, out) in output.iter_mut().enumerate() {
            *out = (0..dim).map(|r| plan.rotation()[r * dim + d] as f64 * input[r]).sum();
        }
    }
    output
}
fn compare(actual: &[f32], expected: &[f64], round: bool) -> Value {
    let (mut failures, mut squared, mut energy, mut max_absolute) = (0usize, 0f64, 0f64, 0f64);
    let mut examples = Vec::new();
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let expected = if round {
            BF16::from_f32(expected as f32).to_f32() as f64
        } else {
            expected
        };
        let error = (actual as f64 - expected).abs();
        squared += error * error;
        energy += expected * expected;
        max_absolute = max_absolute.max(error);
        // Unchanged BF16 paged-attention tolerance; codec quality is reported
        // separately rather than relabelled as implementation correctness.
        if !actual.is_finite() || error > 1e-3 + 8e-3 * expected.abs() {
            failures += 1;
            if examples.len() < 8 {
                examples.push(json!({"index":index,"actual":actual,"reference":expected}));
            }
        }
    }
    json!({"count":actual.len(),"failing_values":failures,"max_absolute_error":max_absolute,
        "rmse":(squared/actual.len() as f64).sqrt(),"relative_squared_error":relative(squared,energy),
        "atol":1e-3,"rtol":8e-3,"examples":examples})
}
async fn values(tensor: Tensor) -> Result<Vec<f32>> {
    let tensor = tensor.to_device(&Device::Cpu).await?;
    Ok(tensor.as_slice::<BF16>()?.iter().map(|x| x.to_f32()).collect())
}
fn save(path: &Path, values: &[f32]) -> Result<()> {
    fs::write(path, values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
    Ok(())
}

// Same graph/event timing boundary as the paged_fa2 diagnostic: amortized device
// execution, excluding host setup, allocation and readback, including transforms.
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn benchmark(device: &Device, repetitions: usize, mut run: impl AsyncFnMut() -> Result<()>) -> Result<Value> {
    for _ in 0..3 {
        run().await?;
    }
    let mut capture = clumsy_nn::NativeGraphCapture::record(device)?;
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
        graph: &mut clumsy_nn::NativeGraph,
        repetitions: usize,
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
        Ok(json!({"sample_mean_us":samples,"median_us":sorted[3],"repetitions":repetitions}))
    }
    match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => time(device.stream(), &mut graph, repetitions),
        #[cfg(feature = "hip")]
        Device::Hip(device) => time(device.stream(), &mut graph, repetitions),
        _ => anyhow::bail!("device-event timing requires CUDA or HIP"),
    }
}
fn image(device: &Device) -> Result<Value> {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    use sha2::Digest;
    let hash = Value::Null;
    #[cfg(any(feature = "cuda", feature = "hip"))]
    let mut hash = hash;
    #[cfg(feature = "cuda")]
    if let Device::Cuda(device) = device {
        device.inspect_image(&clumsy_kernels::NN, |_, bytes| {
            hash = json!(
                sha2::Sha256::digest(bytes)
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
            )
        })?;
    }
    #[cfg(feature = "hip")]
    if let Device::Hip(device) = device {
        device.inspect_image(&clumsy_kernels::NN, |bytes| {
            hash = json!(
                sha2::Sha256::digest(bytes)
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
            )
        })?;
    }
    let _ = device;
    Ok(hash)
}

pub async fn run(directory: &Path, mut args: impl Iterator<Item = String>) -> Result<()> {
    let output = args.next().context("expected new native-output directory")?;
    let limit = args
        .next()
        .map(|x| x.parse::<usize>())
        .transpose()?
        .unwrap_or(usize::MAX);
    let repetitions = args.next().map(|x| x.parse::<usize>()).transpose()?.unwrap_or(0);
    ensure!(
        args.next().is_none() && limit > 0,
        "unexpected argument or zero layer count"
    );
    let output = Path::new(&output);
    fs::create_dir(output)?;
    let manifest: Value = serde_json::from_slice(&fs::read(directory.join("manifest.json"))?)?;
    let tokens = manifest["tokens"].as_array().context("missing tokens")?.len();
    ensure!(
        tokens > 0
            && manifest["version"] == 1
            && manifest["framework"] == "clumsy"
            && manifest["dtype"] == "bfloat16"
            && manifest["chunks"] == json!([tokens])
            && manifest["settings"]["qkv"] == true,
        "expected a complete fresh BF16 Clumsy QKV prefix"
    );
    let points = manifest["points"].as_array().context("missing points")?;
    let device = Device::from_env()?;
    let mut layers = Vec::new();
    let mut passed = true;
    for point in points {
        let Some(layer) = point["name"].as_str().and_then(|name| name.strip_suffix(".query")) else {
            continue;
        };
        if layers.len() == limit {
            break;
        }
        let q = load(directory, points, &format!("{layer}.query")).await?;
        let k = load(directory, points, &format!("{layer}.key")).await?;
        let v = load(directory, points, &format!("{layer}.value")).await?;
        let shape: [usize; 3] = q.layout().dims().collect::<Vec<_>>().try_into().unwrap();
        let [count, heads, dim] = shape;
        let kv_heads = k.layout().dim(1);
        ensure!(
            count == tokens
                && heads > 0
                && kv_heads > 0
                && heads % kv_heads == 0
                && k.layout().dims().eq([count, kv_heads, dim])
                && v.layout().dims().eq([count, kv_heads, dim]),
            "invalid QKV shape"
        );
        let (q, k, v) = (q.as_slice::<f32>()?, k.as_slice::<f32>()?, v.as_slice::<f32>()?);
        ensure!(
            q.iter()
                .chain(k.iter())
                .chain(v.iter())
                .all(|&x| BF16::from_f32(x).to_f32() == x),
            "saved QKV is not exactly BF16"
        );
        let kp = Mse::new(dim, 8, 123)?;
        let vp = Mse::new(dim, 8, 321)?;
        let dense_reference = context(&q, &k, &v, shape, kv_heads);
        let encoded_reference = inverse(
            &vp,
            &context(
                &rotate_query(&kp, &q),
                &basis(&kp, &k)?,
                &basis(&vp, &v)?,
                shape,
                kv_heads,
            ),
        );
        let upload = async |input: &[f32], heads: usize| {
            Tensor::from_slice_on(
                &input.iter().copied().map(BF16::from_f32).collect::<Vec<_>>(),
                &[tokens, heads, dim],
                &device,
            )
            .await
        };
        let q = upload(&q, heads).await?;
        let k = upload(&k, kv_heads).await?;
        let v = upload(&v, kv_heads).await?;
        let blocks = (0..tokens.div_ceil(16) as u32).collect::<Vec<_>>();
        let mut compact = TurboQuantPagedKv::new(1, blocks.len() as u32, 16, kv_heads, dim, &device).await?;
        let mut dense = Bf16PagedKv::new(1, blocks.len() as u32, 16, kv_heads, dim, &device).await?;
        let full = compact
            .prepare(&[KvSequence {
                position: 0,
                count: tokens,
                blocks: &blocks,
            }])
            .await?;
        compact.append_kv(0, &full, &k, &v).await?;
        dense.append_kv(0, &full, &k, &v).await?;
        let scale = 1. / (dim as f32).sqrt();
        let mut cases = Vec::new();
        for (mode, count) in [("prefill", tokens), ("chunk", tokens.min(17)), ("decode", 1)] {
            let start = tokens - count;
            let query = q.narrow(0, start, count)?;
            let key = k.narrow(0, start, count)?;
            let value = v.narrow(0, start, count)?;
            let batch = compact
                .prepare(&[KvSequence {
                    position: start as u32,
                    count,
                    blocks: &blocks,
                }])
                .await?;
            let actual = values(compact.append_attention(0, &batch, &query, &key, &value, scale).await?).await?;
            let baseline = values(dense.append_attention(0, &batch, &query, &key, &value, scale).await?).await?;
            save(&output.join(format!("{layer}-{mode}-compact.bin")), &actual)?;
            save(&output.join(format!("{layer}-{mode}-dense.bin")), &baseline)?;
            let offset = start * heads * dim;
            let compact_check = compare(&actual, &encoded_reference[offset..], true);
            let dense_check = compare(&baseline, &dense_reference[offset..], true);
            passed &= compact_check["failing_values"] == 0 && dense_check["failing_values"] == 0;
            let timing = Value::Null;
            #[cfg(any(feature = "cuda", feature = "hip"))]
            let mut timing = timing;
            #[cfg(any(feature = "cuda", feature = "hip"))]
            if repetitions > 0 && layers.is_empty() {
                let dense_append = benchmark(&device, repetitions, async || {
                    dense.append_kv(0, &batch, &key, &value).await
                })
                .await?;
                let compact_append = benchmark(&device, repetitions, async || {
                    compact.append_kv(0, &batch, &key, &value).await
                })
                .await?;
                let dense_attention = benchmark(&device, repetitions, async || {
                    drop(dense.attention(0, &batch, &query, scale, None).await?);
                    Ok(())
                })
                .await?;
                let compact_attention = benchmark(&device, repetitions, async || {
                    drop(compact.attention(0, &batch, &query, scale, None).await?);
                    Ok(())
                })
                .await?;
                let dense_total = benchmark(&device, repetitions, async || {
                    drop(dense.append_attention(0, &batch, &query, &key, &value, scale).await?);
                    Ok(())
                })
                .await?;
                let compact_total = benchmark(&device, repetitions, async || {
                    drop(compact.append_attention(0, &batch, &query, &key, &value, scale).await?);
                    Ok(())
                })
                .await?;
                timing = json!({"dense_append":dense_append,"compact_append":compact_append,"dense_attention":dense_attention,
                    "compact_attention":compact_attention,"dense_total":dense_total,"compact_total":compact_total});
            }
            let _ = repetitions;
            cases.push(json!({"mode":mode,"tokens":count,"compact_correctness":compact_check,"dense_correctness":dense_check,
                "compact_vs_original_f64":compare(&actual,&dense_reference[offset..],false),
                "compact_vs_native_dense":compare(&actual,&baseline.iter().map(|&x|x as f64).collect::<Vec<_>>(),false),"timing":timing}));
        }
        let storage = compact.storage();
        let layer_report = json!({"layer":layer,"shape_q":shape,"kv_heads":kv_heads,"cases":cases,
            "compact_history_bytes":storage[0].numel()+4*storage[1].numel(),"dense_history_bytes":2*dense.storage().numel(),
            "shared_plan_bytes":4*(kp.rotation().len()+vp.rotation().len()+kp.centroids().len()+vp.centroids().len())});
        eprintln!(
            "{layer} checks: {}",
            layer_report["cases"]
                .as_array()
                .unwrap()
                .iter()
                .map(|case| format!(
                    "{} compact={} dense={}",
                    case["mode"],
                    case["compact_correctness"]["failing_values"],
                    case["dense_correctness"]["failing_values"]
                ))
                .collect::<Vec<_>>()
                .join(", ")
        );
        layers.push(layer_report);
    }
    ensure!(!layers.is_empty(), "no saved QKV triples");
    let report = json!({"version":1,"device":format!("{device:?}"),"nn_image_sha256":image(&device)?,
        "source_trace":fs::canonicalize(directory)?,"input":manifest,"key_bits":8,"value_bits":8,
        "reference":"independent CPU F64 causal GQA; compact uses BF16 rotated operands and inverse value rotation, then final BF16 output",
        "timing_scope":"native graph device interval; excludes setup/allocation/readback; includes Q/output transforms in attention",
        "correctness_pass":passed,"layers":layers});
    fs::write(output.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
    ensure!(
        passed,
        "native attention exceeds unchanged BF16 tolerance; see report.json"
    );
    Ok(())
}
