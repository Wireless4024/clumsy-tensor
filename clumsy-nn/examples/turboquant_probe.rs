//! Host TurboQuant-MSE probe on saved ordinary-forward Q/K/V; defaults to K8/V8.
//! This measures codec distortion, not native cache execution or model quality.
//! Use `<trace> --native <new-output-directory> [layer-count] [timing-repetitions]`
//! for public-cache execution on CLUMSY_DEVICE; timing covers the first layer.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::encoding::turboquant::Mse;
use clumsy_nn::{
    DType,
    Device,
    Tensor,
};
use serde_json::{
    Value,
    json,
};
use std::{
    fs,
    path::Path,
};
#[path = "turboquant_probe/native.rs"]
mod native;

async fn load(directory: &Path, points: &[Value], name: &str) -> Result<Tensor> {
    let point = points
        .iter()
        .find(|point| point["name"] == name)
        .with_context(|| format!("missing {name}"))?;
    let value = clumsy_nn::npy::load(
        directory.join(point["file"].as_str().context("missing NPY filename")?),
        &Device::Cpu,
    )
    .await?;
    ensure!(
        value.dtype() == DType::F32 && value.layout().rank() == 3,
        "{name} must be F32 [tokens,heads,dim]"
    );
    ensure!(
        value.as_slice::<f32>()?.iter().all(|x| x.is_finite()),
        "{name} contains nonfinite values"
    );
    Ok(value)
}

fn roundtrip(plan: &Mse, input: &[f32]) -> Result<Vec<f32>> {
    let mut output = vec![0.; input.len()];
    let mut codes = vec![0; plan.codes_len()];
    for (input, output) in input
        .chunks_exact(plan.dimension())
        .zip(output.chunks_exact_mut(plan.dimension()))
    {
        let norm = plan.encode(input, &mut codes)?;
        plan.decode(&codes, norm, output)?;
    }
    Ok(output)
}

fn relative(error: f64, energy: f64) -> Value {
    if energy == 0. {
        Value::Null
    } else {
        json!(error / energy)
    }
}

fn reconstruction(input: &[f32], output: &[f32]) -> Value {
    let error = input
        .iter()
        .zip(output)
        .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
        .sum::<f64>();
    let energy = input.iter().map(|&x| (x as f64).powi(2)).sum::<f64>();
    json!({"relative_squared_error":relative(error,energy),"rmse":(error/input.len() as f64).sqrt()})
}

fn softmax(values: &mut [f64]) {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for x in values.iter_mut() {
        *x = (*x - max).exp();
    }
    let sum = values.iter().sum::<f64>();
    for x in values {
        *x /= sum;
    }
}

// Both sides use the same independent F64 causal/GQA attention calculation.
// No BF16 attention rounding or model execution is attributed to this probe.
fn attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    decoded_key: &[f32],
    decoded_value: &[f32],
    shape: [usize; 3],
    kv_heads: usize,
) -> Value {
    let [tokens, heads, dim] = shape;
    let scale = 1. / (dim as f64).sqrt();
    let (mut score_error, mut score_energy, mut score_count) = (0., 0., 0usize);
    let mut context_error = [0.; 3];
    let mut context_energy = 0.;
    let mut scores = vec![0.; tokens];
    let mut decoded_scores = vec![0.; tokens];
    for t in 0..tokens {
        for head in 0..heads {
            let kv_head = head / (heads / kv_heads);
            let q = &query[(t * heads + head) * dim..][..dim];
            for s in 0..=t {
                let offset = (s * kv_heads + kv_head) * dim;
                scores[s] = q
                    .iter()
                    .zip(&key[offset..][..dim])
                    .map(|(&q, &k)| q as f64 * k as f64)
                    .sum::<f64>()
                    * scale;
                decoded_scores[s] = q
                    .iter()
                    .zip(&decoded_key[offset..][..dim])
                    .map(|(&q, &k)| q as f64 * k as f64)
                    .sum::<f64>()
                    * scale;
                score_error += (scores[s] - decoded_scores[s]).powi(2);
                score_energy += scores[s] * scores[s];
                score_count += 1;
            }
            softmax(&mut scores[..=t]);
            softmax(&mut decoded_scores[..=t]);
            for column in 0..dim {
                let mut baseline = 0.;
                let mut changed = [0.; 3];
                for s in 0..=t {
                    let offset = (s * kv_heads + kv_head) * dim + column;
                    let v = value[offset] as f64;
                    let decoded = decoded_value[offset] as f64;
                    baseline += scores[s] * v;
                    changed[0] += decoded_scores[s] * v;
                    changed[1] += scores[s] * decoded;
                    changed[2] += decoded_scores[s] * decoded;
                }
                context_energy += baseline * baseline;
                for i in 0..3 {
                    context_error[i] += (changed[i] - baseline).powi(2);
                }
            }
        }
    }
    json!({"score_count":score_count,"qk_rmse":(score_error/score_count as f64).sqrt(),
        "qk_relative_squared_error":relative(score_error,score_energy),"context_energy":context_energy,
        "context_relative_squared_error":{"key_only":relative(context_error[0],context_energy),
            "value_only":relative(context_error[1],context_energy),"combined":relative(context_error[2],context_energy)}})
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let directory = args
        .next()
        .context("usage: turboquant_probe <smollm3_trace-directory> [key-bits value-bits]")?;
    let next = args.next();
    if next.as_deref() == Some("--native") {
        return native::run(Path::new(&directory), args).await;
    }
    let bits = if let Some(key) = next {
        [
            key.parse::<u8>()?,
            args.next()
                .context("value bits are required with key bits")?
                .parse::<u8>()?,
        ]
    } else {
        [8, 8]
    };
    ensure!(
        bits.iter().all(|bits| (1..=8).contains(bits)),
        "key/value bits must be in 1..=8"
    );
    ensure!(args.next().is_none(), "unexpected argument");
    let directory = Path::new(&directory);
    let manifest: Value = serde_json::from_slice(&fs::read(directory.join("manifest.json"))?)?;
    ensure!(
        manifest["version"] == 1 && manifest["framework"] == "clumsy" && manifest["dtype"] == "bfloat16",
        "expected a BF16 Clumsy trace"
    );
    let tokens = manifest["tokens"].as_array().context("missing tokens")?.len();
    ensure!(
        tokens > 0 && manifest["chunks"] == json!([tokens]),
        "probe requires a fresh complete prefix, not a partial cached append"
    );
    ensure!(manifest["settings"]["qkv"] == true, "trace must be captured with --qkv");
    let points = manifest["points"].as_array().context("missing points")?;
    let mut layers = Vec::new();
    for point in points {
        let Some(layer) = point["name"].as_str().and_then(|name| name.strip_suffix(".query")) else {
            continue;
        };
        let query = load(directory, points, &format!("{layer}.query")).await?;
        let key = load(directory, points, &format!("{layer}.key")).await?;
        let value = load(directory, points, &format!("{layer}.value")).await?;
        let shape: [usize; 3] = query.layout().dims().collect::<Vec<_>>().try_into().unwrap();
        let [count, heads, dim] = shape;
        let kv_heads = key.layout().dim(1);
        ensure!(
            count == tokens && heads > 0 && kv_heads > 0 && dim > 0 && heads % kv_heads == 0,
            "invalid Q/GQA shape"
        );
        ensure!(
            key.layout().dims().eq([count, kv_heads, dim]) && value.layout().dims().eq([count, kv_heads, dim]),
            "K/V shape mismatch"
        );
        let kplan = Mse::new(dim, bits[0], 123)?;
        let vplan = Mse::new(dim, bits[1], 321)?;
        let q = query.as_slice::<f32>()?;
        let k = key.as_slice::<f32>()?;
        let v = value.as_slice::<f32>()?;
        let decoded_k = roundtrip(&kplan, &k)?;
        let decoded_v = roundtrip(&vplan, &v)?;
        layers.push(json!({"layer":layer,"shape_q":shape,"kv_heads":kv_heads,
            "key":reconstruction(&k,&decoded_k),"value":reconstruction(&v,&decoded_v),
            "attention":attention(&q,&k,&v,&decoded_k,&decoded_v,shape,kv_heads),
            "bytes_per_kv_pair":kplan.codes_len()+vplan.codes_len()+2*size_of::<f32>(),"bf16_bytes_per_kv_pair":4*dim,
            "shared_plan_bytes":4*(2*dim*dim+kplan.centroids().len()+vplan.centroids().len())}));
    }
    ensure!(!layers.is_empty(), "no saved Q/K/V observation triples");
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"version":2,"variant":"TurboQuant-MSE (Algorithm 1, arXiv:2504.19874v1)",
        "codec_backend":"cpu","attention_reference":"cpu f64 causal GQA; no BF16 output rounding", "key_bits":bits[0],"value_bits":bits[1],
        "key_seed":123,"value_seed":321,"source_trace":fs::canonicalize(directory)?,"input":manifest,"layers":layers})
        )?
    );
    Ok(())
}

#[test]
fn causal_gqa_probe_separates_key_and_value_effects() {
    let q = [0.; 4];
    let k = [2., 3.];
    let v = [4., 8.];
    let exact = attention(&q, &k, &v, &k, &v, [2, 2, 1], 1);
    assert_eq!(exact["score_count"], 6);
    assert_eq!(exact["context_energy"], 104.);
    assert_eq!(exact["context_relative_squared_error"]["combined"], 0.);
    let zero = attention(&q, &k, &v, &k, &[0., 0.], [2, 2, 1], 1);
    assert_eq!(zero["context_relative_squared_error"]["key_only"], 0.);
    assert_eq!(zero["context_relative_squared_error"]["value_only"], 1.);
    assert_eq!(zero["context_relative_squared_error"]["combined"], 1.);
}
