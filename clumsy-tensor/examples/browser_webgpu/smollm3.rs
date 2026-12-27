//! Fixed F32 graph for the seeded four-layer SmolLM3 fixture, not a checkpoint loader.
//! Only inputs and reference checks live on the host. Keep the KV cache on the model device.
use super::operations::read;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_tensor::{
    DType,
    Device,
    Silu,
    SiluVariant,
    Tensor,
    autograd::{
        BackwardMode,
        backward,
    },
    bytes,
    no_grad,
    operation::{
        loss::{
            Reduction,
            cross_entropy,
        },
        normalization::rms_norm,
        rotary_split_half,
        shape::cat,
    },
    transfer,
};
use safetensors::{
    Dtype,
    SafeTensors,
};
use std::collections::BTreeMap;

const LR: f32 = 1. / 32.;
const TOL: f32 = 3e-5;
type Weights = BTreeMap<Box<str>, Tensor>;
type Cache = [Option<(Tensor, Tensor)>; 4];

async fn project(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    input.matmul(&weight.transpose(0, 1)?, None).await
}

async fn forward(device: &Device, weights: &Weights, tokens: &[u32], cache: &mut Cache) -> Result<Tensor> {
    let rows = tokens.len();
    let start = cache[0].as_ref().map_or(0, |(k, _)| k.shape()[0]);
    let end = start + rows;
    let ids = Tensor::from_slice_on(tokens, &[rows], device).await?;
    let weight = |name: &str| weights.get(name).with_context(|| format!("missing {name}"));
    let embedding = weight("model.embed_tokens.weight")?;
    let mut hidden = embedding.index_select(&ids, 0).await?;

    // Head width 4, theta 10,000: the two frequencies are 1 and 1/100.
    let angles = (start..end).flat_map(|i| [i as f32, i as f32 / 100.]);
    let cos = Tensor::from_slice_on(&angles.clone().map(f32::cos).collect::<Vec<_>>(), &[rows, 1, 2], device).await?;
    let sin = Tensor::from_slice_on(&angles.map(f32::sin).collect::<Vec<_>>(), &[rows, 1, 2], device).await?;
    let mask: Vec<_> = (start..end)
        .flat_map(|i| (0..end).map(move |j| if j <= i { 0f32 } else { -1e9 }))
        .collect();
    let mask = Tensor::from_slice_on(&mask, &[rows, end], device).await?;

    for (layer, past) in cache.iter_mut().enumerate() {
        let w = |name: &str| weight(&format!("model.layers.{layer}.{name}.weight"));
        let x = rms_norm(&hidden, w("input_layernorm")?, 1e-6).await?;
        let mut q = project(&x, w("self_attn.q_proj")?).await?.reshape(&[rows, 4, 4])?;
        let mut k = project(&x, w("self_attn.k_proj")?).await?.reshape(&[rows, 2, 4])?;
        let mut v = project(&x, w("self_attn.v_proj")?).await?.reshape(&[rows, 2, 4])?;
        // Every fourth layer skips RoPE. Never rotate cached keys twice.
        if layer != 3 {
            q = rotary_split_half(&q, &cos, &sin, start != 0).await?;
            k = rotary_split_half(&k, &cos, &sin, start != 0).await?;
        }
        if let Some((old_k, old_v)) = past.take() {
            k = cat(&[&old_k, &k], 0).await?;
            v = cat(&[&old_v, &v], 0).await?;
        }
        // Broadcast each KV head over its two query heads, without copying it.
        let q = q.reshape(&[rows, 2, 2, 4])?.permute(&[1, 2, 0, 3])?;
        let keys = k.transpose(0, 1)?.unsqueeze(1)?.transpose(2, 3)?;
        let values = v.transpose(0, 1)?.unsqueeze(1)?;
        *past = Some((k, v));
        let scores = q.matmul(&keys, None).await?.mul_scalar(0.5f32).await?;
        let probabilities = scores.add(&mask).await?.softmax(-1).await?;
        let attended = probabilities
            .matmul(&values, None)
            .await?
            .permute(&[2, 0, 1, 3])?
            .contiguous()
            .await?
            .reshape(&[rows, 16])?;
        hidden = hidden.add(&project(&attended, w("self_attn.o_proj")?).await?).await?;

        let x = rms_norm(&hidden, w("post_attention_layernorm")?, 1e-6).await?;
        let gate = project(&x, w("mlp.gate_proj")?)
            .await?
            .apply(Silu::new(SiluVariant::Accurate))
            .await?;
        let activated = gate.mul(&project(&x, w("mlp.up_proj")?).await?).await?;
        hidden = hidden.add(&project(&activated, w("mlp.down_proj")?).await?).await?;
    }
    let output = rms_norm(&hidden, weight("model.norm.weight")?, 1e-6).await?;
    project(&output, embedding).await
}

async fn cached(device: &Device, weights: &Weights, tokens: &[u32]) -> Result<Tensor> {
    let mut cache = Cache::default();
    let mut logits = vec![
        forward(device, weights, &tokens[..3], &mut cache)
            .await
            .context("prefill")?,
    ];
    for token in &tokens[3..] {
        logits.push(
            forward(device, weights, std::slice::from_ref(token), &mut cache)
                .await
                .context("decode")?,
        );
    }
    cat(logits.as_slice(), 0).await
}

async fn compare(
    device: &Device,
    fixture: &SafeTensors<'_>,
    name: &str,
    value: &Tensor,
    tol: f32,
) -> Result<(Tensor, f32)> {
    let expected = fixture.tensor(name)?;
    ensure!(expected.dtype() == Dtype::F32, "expected F32 {name}");
    let host = read(device, value, expected.shape())
        .await
        .with_context(|| name.to_owned())?;
    let mut max = 0f32;
    for (i, (&actual, &bytes)) in host
        .as_slice::<f32>()?
        .iter()
        .zip(expected.data().as_chunks::<4>().0)
        .enumerate()
    {
        let reference = f32::from_le_bytes(bytes);
        let error = (actual - reference).abs();
        ensure!(
            actual.is_finite() && reference.is_finite() && error <= tol + tol * reference.abs(),
            "{name}[{i}] = {actual}, expected {reference}"
        );
        max = max.max(error);
    }
    Ok((host, max))
}

async fn step(device: &Device, fixture: &SafeTensors<'_>, weights: &mut Weights, loss: &Tensor) -> Result<(f32, f32)> {
    let grads = backward(loss, None, BackwardMode::Detached).await?;
    let (mut grad_error, mut update_error) = (0f32, 0f32);
    for (name, weight) in weights {
        let grad = grads
            .get(weight)?
            .with_context(|| format!("missing gradient for {name}"))?;
        let (gradient, error) = compare(device, fixture, &format!("grad.{name}"), grad, TOL).await?;
        grad_error = grad_error.max(error);
        *weight = weight.detach().sub(&grad.mul_scalar(LR).await?).await?;
        let (updated, error) = compare(device, fixture, &format!("updated.{name}"), weight, 1e-6).await?;
        update_error = update_error.max(error);

        // Even a tiny update hidden by the reference tolerance must use our own gradient.
        let original = fixture.tensor(name)?;
        let gradient = gradient.as_slice::<f32>()?;
        let updated = updated.as_slice::<f32>()?;
        let mut changed = false;
        for (i, &bytes) in original.data().as_chunks::<4>().0.iter().enumerate() {
            let before = f32::from_le_bytes(bytes);
            ensure!(
                updated[i] == before - LR * gradient[i],
                "incorrect SGD update for {name}[{i}]"
            );
            changed |= updated[i] != before;
        }
        ensure!(changed, "unchanged parameter {name}");
    }
    Ok((grad_error, update_error))
}

pub(super) async fn check(device: &Device, data: &[u8], bench: bool) -> Result<String> {
    let _no_fallback = transfer::auto_transfer_scope(false);
    let fixture = SafeTensors::deserialize(data)?;
    let ids = fixture.tensor("tokens")?;
    ensure!(ids.dtype() == Dtype::U32 && ids.shape() == [6], "expected six tokens");
    let tokens: Vec<_> = ids
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let mut weights = Weights::new();
    for (name, view) in fixture.tensors() {
        if name.starts_with("model.") {
            ensure!(view.dtype() == Dtype::F32, "expected F32 {name}");
            let weight = bytes::from_le_bytes(view.data(), DType::F32, view.shape(), device).await?;
            weights.insert(name.into_boxed_str(), weight.with_grad()?);
        }
    }
    let count = weights.len();
    ensure!(count == 38, "expected 38 parameters");
    // Each sample starts with an empty KV cache. Include the readback and
    // comparison so the timer cannot stop at GPU command submission.
    let inference = async || -> Result<f32> {
        let logits = no_grad(cached(device, &weights, &tokens)).await?;
        let (_, error) = compare(device, &fixture, "prefixes", &logits, TOL).await?;
        Ok(error)
    };
    let mut cached_error = inference().await?;
    let first_checked = super::now();
    let mut timing = format!("first_checked_ms={first_checked:.1}");
    if bench {
        use std::fmt::Write;
        for _ in 0..2 {
            cached_error = cached_error.max(inference().await?);
        }
        let mut samples = [0.; 11];
        for sample in &mut samples {
            let start = super::now();
            cached_error = cached_error.max(inference().await?);
            *sample = super::now() - start;
        }
        samples.sort_unstable_by(f64::total_cmp);
        write!(
            timing,
            " warmups=3 samples={} median_ms={:.1} min_ms={:.1} max_ms={:.1}",
            samples.len(),
            samples[samples.len() / 2],
            samples[0],
            samples[samples.len() - 1]
        )?;
    }

    // Shift the three supervised labels left once, as in HF's causal LM loss.
    let skip = u32::MAX;
    let labels = [skip, skip, tokens[3], tokens[4], tokens[5], skip];
    let targets = Tensor::from_slice_on(&labels, &[6], device).await?;
    let logits = forward(device, &weights, &tokens, &mut Cache::default())
        .await
        .context("training")?;
    let (_, train_error) = compare(device, &fixture, "prefixes", &logits, TOL).await?;
    let loss = cross_entropy(&logits, &targets, -1, Reduction::Mean).await?;
    let (before, _) = compare(device, &fixture, "loss", &loss, TOL).await?;
    let (grad_error, update_error) = step(device, &fixture, &mut weights, &loss).await.context("SGD step")?;

    let logits = forward(device, &weights, &tokens, &mut Cache::default())
        .await
        .context("after SGD")?;
    let (_, post_error) = compare(device, &fixture, "updated.logits", &logits, TOL).await?;
    let loss = cross_entropy(&logits, &targets, -1, Reduction::Mean).await?;
    let (after, _) = compare(device, &fixture, "updated.loss", &loss, TOL).await?;
    let before = before.as_slice::<f32>()?[0];
    let after = after.as_slice::<f32>()?[0];
    ensure!(after < before && !transfer::auto_transfer_enabled());
    Ok(format!(
        "prefill=3 decode=3 gradients={count} updates={count} loss={before}->{after} \
                max_abs(cached={cached_error:e} train={train_error:e} grad={grad_error:e} update={update_error:e} post={post_error:e})\n{timing}"
    ))
}
