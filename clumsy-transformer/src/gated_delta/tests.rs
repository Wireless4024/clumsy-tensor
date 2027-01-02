use crate::gated_delta as delta;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::reduction;
mod conv;
mod norm;
mod qkv;
use clumsy_compute::memory::Global;
use clumsy_kernels::{
    reduce::arguments::{
        ColumnSumArgs,
        ReduceKernel,
    },
    transformer::gated_delta::{
        GatedDelta128Args,
        clumsy_gated_delta_step128_f32,
    },
};
use clumsy_tensor::{
    BF16,
    Device,
    Result,
    Tensor,
    TensorMut,
};

const W: usize = 128;

async fn paired_slots(device: &Device) -> Result<()> {
    assert!(delta::slots::admits(device, 4, 128, 128)?);
    assert!(!delta::slots::admits(device, 3, 128, 128)?);
    assert!(!delta::slots::admits(device, 4, 64, 128)?);
    assert!(!delta::slots::admits(device, 4, 128, 64)?);
    let c = 13;
    let input = Tensor::from_slice_on(&vec![BF16::from_f32(2.); c], &[1, 1, c], device).await?;
    let weights = Tensor::from_slice_on(&samples(4 * c, 2), &[c, 1, 4], device).await?;
    let history = samples(4 * 4 * c, 3)
        .into_iter()
        .map(BF16::from_f32)
        .collect::<Vec<_>>();
    let mut conv = TensorMut::from_slice_on(&history, &[4, c * 4], device).await?;
    let mut state = TensorMut::from_slice_on(&samples(4 * W * W, 5), &[4, W * W], device).await?;
    let mut selector = TensorMut::from_slice_on(&[0u32; 2], &[2], device).await?;
    let slot = selector.narrow(0, 1, 1)?;
    let mut one = [0f32; W];
    one[0] = 1.;
    let key = Tensor::from_slice_on(&one, &[1, 1, W, 1], device).await?;
    let value = Tensor::from_slice_on(&[2f32; W], &[1, 1, 1, W], device).await?;
    let factor = Tensor::from_slice_on(&[0.5f32], &[1, 1, 1, 1], device).await?;
    // Retry the same unpublished step, change lane, then swap both pairs.
    for src in [3usize, 3, 0, 2, 1] {
        selector.set_slice(&[0, src as u32]).await?;
        let past = conv.narrow(0, src, 1)?.reshape(&[1, c, 4])?;
        let (expected, next) = delta::conv(&input, &weights, Some(&past), delta::History::Last).await?;
        let old = to_le_bytes(&conv).await?;
        let mixed = delta::slots::conv(&mut conv, &slot, &input, &weights).await?;
        assert_eq!(to_le_bytes(&mixed).await?, to_le_bytes(&expected).await?);
        let mut updated = old;
        let start = (src ^ 1) * c * 8;
        updated[start..start + c * 8].copy_from_slice(&to_le_bytes(&next).await?);
        assert_eq!(to_le_bytes(&conv).await?, updated);

        let host = state.to_device(&Device::Cpu).await?;
        let mut target = host.as_slice::<f32>()?.to_vec();
        let mut readout = [0f32; W];
        for i in 0..W * W {
            let decayed = target[src * W * W + i] * 0.5;
            let next = if i < W {
                readout[i] = decayed + (2. - decayed) * 0.5;
                readout[i]
            } else {
                decayed
            };
            target[(src ^ 1) * W * W + i] = next;
        }
        let out = delta::slots::step(&mut state, &slot, &key, &key, &value, &factor, &factor).await?;
        same_bits(&out.to_device(&Device::Cpu).await?.as_slice::<f32>()?, &readout);
        same_bits(&state.to_device(&Device::Cpu).await?.as_slice::<f32>()?, &target);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_paired_slots() -> Result<()> {
    paired_slots(&Device::Cpu).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE and current transformer kernels"]
async fn native_paired_slots() -> Result<()> {
    paired_slots(&Device::from_env()?).await
}

fn samples(count: usize, mut seed: u32) -> Vec<f32> {
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32) as f32 / 2147483648.
        })
        .collect()
}

// Replay the eager GPU reduction entry on the CPU. reduction::sum_to_shape on
// the CPU uses a different tree and is not an oracle for this specialization.
fn columns(products: &[f32], heads: usize) -> Result<Vec<f32>> {
    let data = Tensor::from_slice(products, &[heads, W, W])?;
    let input = data.as_slice::<f32>()?;
    let mut output = vec![f32::NAN; heads * W];
    // SAFETY: input owns heads packed matrices at a 64-byte-aligned origin;
    // each output column has one disjoint slot, with no partials or final pass.
    unsafe {
        f32::COLUMN_SUM.dispatch(ColumnSumArgs {
            source: Global::new(input.as_ptr()),
            output: Global::new_mut(output.as_mut_ptr()),
            columns: W as u64,
            rows: W as u64,
            column_stride: 1,
            row_stride: W as u64,
            batches: heads as u64,
            batch_stride: (W * W) as u64,
            parts: 1,
            height: 4,
            output_vec: 4,
            reduce_x: 0,
            final_pass: 0,
            reserved: [0; _],
        });
    }
    Ok(output)
}

fn same_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "element {i}");
    }
}

#[test]
fn host_subgroup_matches_both_materialized_column_sums() -> Result<()> {
    let heads = 2;
    let state = samples(heads * W * W, 1);
    let key = samples(heads * W, 2);
    let query = samples(heads * W, 3);
    let value = samples(heads * W, 4);
    let decay = [0.97, 0.83];
    let beta = [0.37, 0.19];
    let decayed: Vec<_> = state.iter().enumerate().map(|(i, s)| s * decay[i / (W * W)]).collect();
    let dot = |s: &[f32], k: &[f32]| {
        columns(
            &s.iter().enumerate().map(|(i, x)| x * k[i / W]).collect::<Vec<_>>(),
            heads,
        )
    };
    let memory = dot(&decayed, &key)?;
    let delta: Vec<_> = value
        .iter()
        .zip(memory)
        .enumerate()
        .map(|(i, (v, m))| (v - m) * beta[i / W])
        .collect();
    let expected: Vec<_> = decayed
        .iter()
        .enumerate()
        .map(|(i, s)| s + key[i / W] * delta[i / (W * W) * W + i % W])
        .collect();
    let readout = dot(&expected, &query)?;
    let mut next = vec![f32::NAN; expected.len()];
    let mut out = vec![f32::NAN; readout.len()];
    // SAFETY: each input covers its packed head extent; the two outputs are
    // separate owned buffers and neither aliases the previous state.
    unsafe {
        clumsy_gated_delta_step128_f32::TYPED.dispatch(GatedDelta128Args {
            state: Global::new(state.as_ptr()),
            key: Global::new(key.as_ptr()),
            query: Global::new(query.as_ptr()),
            value: Global::new(value.as_ptr()),
            decay: Global::new(decay.as_ptr()),
            beta: Global::new(beta.as_ptr()),
            next: Global::new_mut(next.as_mut_ptr()),
            output: Global::new_mut(out.as_mut_ptr()),
            heads: heads as u64,
        });
    }
    same_bits(&next, &expected);
    same_bits(&out, &readout);
    Ok(())
}

#[test]
fn host_delta_norm_transposes_and_normalizes_bf16_rows() {
    use clumsy_kernels::transformer::delta_norm::{
        DeltaNormArgs,
        clumsy_delta_norm128_bf16_f32,
    };

    let (tokens, heads) = (3, 16);
    let len = tokens * heads * W;
    let mut input: Vec<_> = samples(len, 17).into_iter().map(BF16::from_f32).collect();
    input[..W].fill(BF16::from_f32(0.));
    let mut output = vec![f32::NAN; len];
    // SAFETY: the two separate buffers cover the complete packed extent.
    unsafe {
        clumsy_delta_norm128_bf16_f32::TYPED.dispatch(DeltaNormArgs {
            input: Global::new(input.as_ptr()),
            output: Global::new_mut(output.as_mut_ptr()),
            tokens: tokens as u32,
            heads: heads as u32,
        });
    }
    for (r, row) in input.as_chunks::<W>().0.iter().enumerate() {
        let mut sums = [0f32; 32];
        for (sum, values) in sums.iter_mut().zip(row.as_chunks::<4>().0) {
            *sum = values.iter().map(|x| x.to_f32() * x.to_f32()).sum();
        }
        for width in [16, 8, 4, 2, 1] {
            for i in 0..width {
                sums[i] += sums[i + width];
            }
        }
        let inv = 1. / (sums[0] + 1e-6f32).sqrt();
        let out = (r % heads * tokens + r / heads) * W;
        for (i, x) in row.iter().enumerate() {
            assert_eq!(
                output[out + i].to_bits(),
                (x.to_f32() * inv).to_bits(),
                "row {r}, column {i}"
            );
        }
    }
}

async fn recurrence(device: Device, h: usize) -> Result<()> {
    let dims = [1, h, W, W];
    // A contiguous state need not start at storage offset zero.
    let len = h * W * W;
    let state = Tensor::from_slice_on(&samples(len + 1, 1), &[len + 1], &device)
        .await?
        .narrow(0, 1, len)?
        .reshape(&dims)?;
    let key = Tensor::from_slice_on(&samples(h * W, 2), &[1, h, W, 1], &device).await?;
    let query = Tensor::from_slice_on(&samples(h * W, 3), &[1, h, W, 1], &device).await?;
    let value = Tensor::from_slice_on(&samples(h * W, 4), &[1, h, 1, W], &device).await?;
    let factor = Tensor::from_slice_on(&samples(h, 5), &[1, h, 1, 1], &device).await?;
    let read = |s: Tensor, k: Tensor| async move { reduction::sum_to_shape(&s.mul(&k).await?, &[1, h, 1, W]).await };
    let mut actual_state = state.clone();
    let mut eager_state = state.clone();
    for _ in 0..2 {
        let (out, next) = delta::step(&actual_state, &key, &query, &value, &factor, &factor).await?;
        assert!(!next.shares_storage(&actual_state) && !out.shares_storage(&next));
        let s = eager_state.mul(&factor).await?;
        let delta = value
            .sub(&read(s.clone(), key.clone()).await?)
            .await?
            .mul(&factor)
            .await?;
        eager_state = s.add(&key.mul(&delta).await?).await?;
        let o = read(eager_state.clone(), query.clone()).await?;
        for (actual, eager) in [(&next, &eager_state), (&out, &o)] {
            same_bits(
                &actual.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
                &eager.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            );
        }
        actual_state = next;
    }
    let short = state.narrow(1, 0, 1)?;
    assert!(
        delta::step(&short, &key, &query, &value, &factor, &factor)
            .await
            .is_err()
    );
    let incompatible = state.with_grad_dtype(clumsy_tensor::DType::BF16)?;
    let error = delta::step(&incompatible, &key, &query, &value, &factor, &factor)
        .await
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<clumsy_tensor::TensorError>(),
        Some(clumsy_tensor::TensorError::UnsupportedGradient { operation: "mul", .. })
    ));
    for other in [state.permute(&[0, 1, 3, 2])?, state.with_grad()?] {
        let (out, next) = delta::step(&other, &key, &query, &value, &factor, &factor).await?;
        assert_eq!(out.requires_grad(), other.requires_grad());
        assert_eq!(next.requires_grad(), other.requires_grad());
        assert_eq!(out.shape(), value.shape());
        assert_eq!(next.shape(), state.shape());
    }
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("state", &state)?;
        delta::step(&state, &key, &query, &value, &factor, &factor).await
    })
    .await?;
    assert_eq!(captured.trace.outputs.len(), 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_keeps_eager_recurrence() -> Result<()> {
    recurrence(Device::Cpu, 2).await
}

#[cfg(all(feature = "cuda", not(feature = "built-in")))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA with eager images in CLUMSY_KERNEL_IMAGES and no embedded transformer image"]
async fn missing_transformer_image_keeps_eager_recurrence() -> Result<()> {
    let directory = std::env::var("CLUMSY_KERNEL_IMAGES")?;
    let mut images = clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))?;
    images.retain(|image| image.module().as_ref() != clumsy_kernels::TRANSFORMER.name());
    recurrence(Device::cuda_with_images(0, images)?, 3).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_DEVICE to a native GPU and CLUMSY_KERNEL_IMAGES to matching images"]
async fn native_cached_delta_recurrence() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    for h in [3, 32] {
        recurrence(device.clone(), h).await?;
    }
    Ok(())
}

// Token-major BF16 rows whose contiguous view starts past the storage origin.
// The first row is zero, so only the epsilon keeps its inverse norm finite.
async fn rows(device: &Device, n: usize, h: usize) -> Result<Tensor> {
    let len = n * h * W;
    let mut data: Vec<_> = samples(len + 1, (n * h) as u32)
        .into_iter()
        .map(BF16::from_f32)
        .collect();
    data[1..=W].fill(BF16::from_f32(0.));
    Tensor::from_slice_on(&data, &[len + 1], device)
        .await?
        .narrow(0, 1, len)?
        .reshape(&[1, n, h, W])
}

#[clumsy_compute_macros::test]
async fn cpu_keeps_eager_normalization() -> Result<()> {
    let input = Tensor::from_slice(&[3f32, 4., 0., 0., -4., 3., 0., 5.], &[1, 2, 2, 2])?;
    let output = delta::normalize(&input).await?;
    assert_eq!(output.shape(), [1, 2, 2, 2]);
    let r = (25. + 1e-6f32).sqrt().recip();
    assert_eq!(
        output.as_slice::<f32>()?,
        &[3. * r, 4. * r, -4. * r, 3. * r, 0., 0., 0., 5. * r]
    );
    assert!(delta::normalize(&input.reshape(&[2, 1, 2, 2])?).await.is_err());
    Ok(())
}

async fn check_delta_gates(device: &Device) -> Result<()> {
    use clumsy_tensor::DType;

    let threshold = Tensor::from_slice_on(&[20f32], &[], device).await?;
    for (n, h) in [(1, 48), (7, 5), (512, 48), (2049, 65)] {
        // Offset views, an uneven last workgroup and repeated per-head parameters.
        let projection = async |seed| -> Result<Tensor> {
            let mut values: Vec<_> = samples(n * h + 1, seed)
                .into_iter()
                .map(|x| BF16::from_f32(x * 8.))
                .collect();
            // Exercise both sides of the threshold and overflow in the unselected exp.
            values[1..6].copy_from_slice(&[-100., 19., 20., 21., 100.].map(BF16::from_f32));
            Tensor::from_slice_on(&values, &[values.len()], device)
                .await?
                .narrow(0, 1, n * h)?
                .reshape(&[n, h])
        };
        let a = projection(11).await?;
        let b = projection(12).await?;
        let mut bias = samples(h + 1, 13);
        bias[3] = 0.;
        let bias = Tensor::from_slice_on(&bias, &[h + 1], device).await?;
        let rounded = bias.to_dtype(DType::BF16).await?.narrow(0, 1, h)?;
        let bias = bias.narrow(0, 1, h)?;
        let rate = Tensor::from_slice_on(&samples(h + 1, 14), &[h + 1], device)
            .await?
            .narrow(0, 1, h)?;
        let beta = b.sigmoid().await?;
        let x = a
            .to_dtype(DType::F32)
            .await?
            .add(&rounded.to_dtype(DType::F32).await?)
            .await?;
        let softplus = x
            .gt(&threshold)
            .await?
            .where_cond(&x, &x.exp().await?.log1p().await?)
            .await?;
        let g = rate.mul(&softplus).await?;
        let log = rate.to_dtype(DType::BF16).await?;
        let signed = log.to_dtype(DType::F32).await?.exp().await?.neg().await?;
        let log_g = signed.mul(&softplus).await?;
        for (dt_bias, decay, log_decay, expected) in [
            (&bias, &rate, false, &g),
            (&rounded, &rate, false, &g),
            (&bias, &rate, true, &log_g),
            (&rounded, &rate, true, &log_g),
            (&rounded, &log, true, &log_g),
        ] {
            let (actual_g, actual_beta) = delta::gates(&a, &b, dt_bias, decay, log_decay).await?;
            for t in [&actual_g, &actual_beta] {
                assert!(t.layout().is_contiguous());
            }
            exact(&actual_g, expected, device).await?;
            exact(&actual_beta, &beta, device).await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_delta_gates_match_eager() -> Result<()> {
    check_delta_gates(&Device::Cpu).await?;
    let x = Tensor::from_slice(&[BF16::from_f32(1.); 4], &[2, 2])?;
    let w = Tensor::from_slice(&[1f32; 2], &[2])?;
    let b = x.with_grad()?;
    let rate = w.with_grad()?;
    let (g, beta) = delta::gates(&x, &b, &w, &rate, true).await?;
    assert!(backward(&g, None, BackwardMode::Detached).await?.get(&rate)?.is_some());
    assert!(backward(&beta, None, BackwardMode::Detached).await?.get(&b)?.is_some());
    let (_, strided) = delta::gates(&x, &x.transpose(0, 1)?, &w, &w, false).await?;
    assert_eq!(to_le_bytes(&strided).await?, to_le_bytes(&beta).await?);
    assert!(delta::gates(&x, &x, &w.narrow(0, 0, 1)?, &w, false).await.is_err());
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("a", &x)?;
        delta::gates(&x, &x, &w, &w, false).await
    })
    .await;
    assert!(captured.is_err(), "gate selection rejects capture");
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_DEVICE and supply transformer, data, unary, binary and ternary images"]
async fn native_delta_gates_match_eager() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    check_delta_gates(&device).await
}

async fn check_gated_norm(device: &Device) -> Result<()> {
    use clumsy_tensor::{
        DType,
        operation::normalization::rms_norm,
    };
    let weight = Tensor::from_slice_on(&samples(W + 1, 123), &[W + 1], device)
        .await?
        .narrow(0, 1, W)?;
    let unit = Tensor::from_slice_on(&[1f32; W], &[W], device).await?;
    // Nonzero origins, a zero row, incomplete groups and a grid-stride revisit.
    for n in [1, 3, 48, 2049] {
        let input = rows(device, n, 1).await?.reshape(&[n, W])?;
        let gate = rows(device, n + 1, 1).await?.reshape(&[n + 1, W])?.narrow(0, 1, n)?;
        let eps = if n == 3 { 0.01f32 } else { 1e-6f32 };
        // Compare with the staged operations on this same device. In particular
        // the weight multiply must occur *after* rounding the normalized input.
        let norm = rms_norm(&input.to_dtype(DType::F32).await?, &unit, f64::from(eps))
            .await?
            .to_dtype(DType::BF16)
            .await?;
        let expected = weight
            .to_dtype(DType::BF16)
            .await?
            .mul(&norm)
            .await?
            .to_dtype(DType::F32)
            .await?
            .mul(&gate.to_dtype(DType::F32).await?.silu().await?)
            .await?
            .to_dtype(DType::BF16)
            .await?;
        let actual = delta::gated_norm(&input, &weight, &gate, eps).await?;
        assert!(actual.layout().dims().eq([n, W]) && actual.layout().is_contiguous());
        let actual = actual.to_device(&Device::Cpu).await?;
        let expected = expected.to_device(&Device::Cpu).await?;
        for (i, (a, b)) in actual
            .as_slice::<BF16>()?
            .iter()
            .zip(expected.as_slice::<BF16>()?.iter())
            .enumerate()
        {
            assert_eq!(a.to_bits(), b.to_bits(), "{n} rows, element {i}: {a:?} vs {b:?}");
        }
    }
    Ok(())
}

fn shader_device() -> Result<Device> {
    use clumsy_kernels::{
        BackendKey,
        TRANSFORMER,
        Variant,
        catalogue,
    };
    use sha2::{
        Digest,
        Sha256,
    };

    let device = Device::from_env()?;
    clumsy_tensor::transfer::set_auto_transfer(false);
    assert!(device.as_ref().native_gpu().is_none() && super::gpu_fusion(device.as_ref()));
    assert!(!delta::slots::admits(&device, 4, 128, 128)?);
    if let Some(shaders) = catalogue::with_variant(&TRANSFORMER, BackendKey::WGPU, |_, v| v.and_then(Variant::shaders))
    {
        for (format, bytes) in shaders.archives() {
            eprintln!(
                "{device:?} transformer {format}_sha256={:02x?}",
                &Sha256::digest(bytes)[..]
            );
        }
    }
    Ok(device)
}

async fn exact(actual: &Tensor, expected: &Tensor, device: &Device) -> Result<()> {
    assert!(actual.device().same_device(&device.as_ref()));
    assert_eq!(actual.shape(), expected.shape());
    assert_eq!(actual.dtype(), expected.dtype());
    assert_eq!(to_le_bytes(actual).await?, to_le_bytes(expected).await?);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a Fast shader provider and the transformer image"]
async fn shader_delta_projections() -> Result<()> {
    let device = shader_device()?;
    conv::check(&device).await?;

    // Unequal key/value widths and both head orders, starting one BF16 into storage.
    let values: Vec<_> = (0..326).map(|i| BF16::from_f32((i % 17) as f32 * 0.25 - 2.)).collect();
    let host = Tensor::from_slice(&values, &[values.len()])?;
    let gpu = host.to_device(&device).await?;
    for groups in [[3, 1, 7], [1, 3, 7]] {
        let split = async |x: &Tensor| {
            let x = x.narrow(0, 1, 324)?.reshape(&[1, 3, 108])?;
            delta::split_qkv(&x, groups, [6, 11], Some(Default::default())).await
        };
        let (q, k, v) = split(&gpu).await?;
        let (cq, ck, cv) = split(&host).await?;
        for (actual, expected) in [(&q, &cq), (&k, &ck), (&v, &cv)] {
            exact(actual, expected, &device).await?;
        }
    }

    // Bias rounds through BF16; cross the softplus threshold with a signed rate.
    let gates = async |x: &Tensor, dtype| {
        let owner = x.device().to_owned();
        let a = x.narrow(0, 1, 162)?.reshape(&[27, 6])?;
        let b = x.narrow(0, 164, 162)?.reshape(&[27, 6])?;
        let bias = Tensor::from_slice_on(&[0.11f32, -0.17, 0., 19., 20., 100.], &[6], &owner).await?;
        let rate = Tensor::from_slice_on(&[-1f32, -2., -0.5, -0.25, -4., -8.], &[6], &owner).await?;
        delta::gates(&a, &b, &bias.to_dtype(dtype).await?, &rate, false).await
    };
    let (g, beta) = gates(&gpu, clumsy_tensor::DType::F32).await?;
    let (compact_g, compact_beta) = gates(&gpu, clumsy_tensor::DType::BF16).await?;
    exact(&compact_g, &g, &device).await?;
    exact(&compact_beta, &beta, &device).await?;
    let (expected, update) = gates(&host, clumsy_tensor::DType::F32).await?;
    exact(&beta, &update, &device).await?;
    assert!(g.device().same_device(&device.as_ref()));
    assert_eq!(g.shape(), expected.shape());
    let g = g.to_device(&Device::Cpu).await?;
    for (&x, &y) in g.as_slice::<f32>()?.iter().zip(expected.as_slice::<f32>()?.iter()) {
        assert!((x - y).abs() <= 1e-6 * y.abs().max(1.), "decay {x} vs {y}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a Fast shader provider and the transformer and data images"]
async fn shader_delta_inference() -> Result<()> {
    let device = shader_device()?;

    // Two distinct token-major rows per head. With one ±8 per row, adding
    // epsilon to the square rounds back to 64. The normalized key and query
    // therefore pick exact rows, independent of the provider's eager sum tree.
    let heads = 16;
    let mut data = vec![BF16::from_f32(0.); 1 + 2 * heads * W];
    for h in 0..heads {
        data[1 + h * W + h] = BF16::from_f32(8.);
        data[1 + (heads + h) * W + h] = BF16::from_f32(-8.);
    }
    let input = Tensor::from_slice_on(&data, &[data.len()], &device)
        .await?
        .narrow(0, 1, data.len() - 1)?
        .reshape(&[1, 2, heads, W])?;
    let normalized = delta::normalize(&input).await?;
    assert_eq!(normalized.shape(), [1, heads, 2, W]);
    let column = async |token| {
        normalized
            .narrow(2, token, 1)?
            .contiguous()
            .await?
            .reshape(&[1, heads, W, 1])
    };
    let key = column(0).await?;
    let query = column(1).await?;
    let len = heads * W * W;
    let state = Tensor::from_slice_on(&vec![2f32; len + 1], &[len + 1], &device)
        .await?
        .narrow(0, 1, len)?
        .reshape(&[1, heads, W, W])?;
    let value = Tensor::from_slice_on(&vec![9f32; heads * W], &[1, heads, 1, W], &device).await?;
    let decay = Tensor::from_slice_on(&[0.5f32; 16], &[1, heads, 1, 1], &device).await?;
    let beta = Tensor::from_slice_on(&[0.25f32; 16], &[1, heads, 1, 1], &device).await?;
    let (out, next) = delta::step(&state, &key, &query, &value, &decay, &beta).await?;
    assert!(out.device().same_device(&device.as_ref()) && next.device().same_device(&device.as_ref()));
    assert!(!next.shares_storage(&state) && !out.shares_storage(&next));
    let next = next.to_device(&Device::Cpu).await?;
    for (i, row) in next.as_slice::<f32>()?.as_chunks::<W>().0.iter().enumerate() {
        let expected = if i % W == i / W { 3. } else { 1. };
        assert_eq!(row, &[expected; W]);
    }
    let out = out.to_device(&Device::Cpu).await?;
    assert!(out.as_slice::<f32>()?.iter().all(|&x| x == -3.));
    let gated = async |x: &Tensor| {
        let x = x.reshape(&[2 * heads, W])?;
        let weight = Tensor::from_slice_on(&[1f32; W], &[W], &x.device().to_owned()).await?;
        delta::gated_norm(&x, &weight, &x, 1e-6).await
    };
    let expected = gated(&input.to_device(&Device::Cpu).await?).await?;
    exact(&gated(&input).await?, &expected, &device).await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Fast transformer, reduce, data, binary and unary shader images"]
async fn shader_delta_eager() -> Result<()> {
    let device = shader_device()?;
    // The standalone adjoint does not make tracked Q/K normalization eligible.
    // A seed in a different column from the nonzero input has zero row dot.
    let mut data = [BF16::from_f32(0.); 16 * W];
    for row in data.as_chunks_mut::<W>().0 {
        row[0] = BF16::from_f32(8.);
    }
    let x = Tensor::from_slice_on(&data, &[1, 2, 8, W], &device)
        .await?
        .with_grad()?;
    let y = delta::normalize(&x).await?;
    let mut seed = [0f32; 16 * W];
    for (i, row) in seed.as_chunks_mut::<W>().0.iter_mut().enumerate() {
        row[1] = (i + 1) as f32;
    }
    let dy = Tensor::from_slice_on(&seed, &[1, 8, 2, W], &device).await?;
    let gradients = backward(&y, Some(&dy), BackwardMode::Detached).await?;
    let expected = Tensor::from_slice(&seed.map(|g| g / 8.), &[1, 8, 2, W])?.transpose(1, 2)?;
    exact(gradients.get(&x)?.unwrap(), &expected, &device).await?;

    // Two copies of each query times SiLU'(0) = 1. K and V get no seed.
    let packed = Tensor::from_slice_on(&[BF16::from_f32(0.); 6], &[1, 1, 6], &device)
        .await?
        .with_grad()?;
    let (q, _, _) = delta::split_qkv(&packed, [1, 1, 2], [2, 1], Some(Default::default())).await?;
    let gradients = backward(&q, None, BackwardMode::Detached).await?;
    let expected = Tensor::from_slice(&[1f32, 1., 0., 0., 0., 0.], &[1, 1, 6])?;
    exact(gradients.get(&packed)?.unwrap(), &expected, &device).await?;
    check_gated_norm(&device).await
}

#[clumsy_compute_macros::test]
async fn cpu_delta_gated_norm_matches_eager() -> Result<()> {
    check_gated_norm(&Device::Cpu).await?;
    let x = rows(&Device::Cpu, 2, 1).await?.reshape(&[2, W])?;
    let w = Tensor::from_slice(&[1f32; W], &[W])?;
    let weight = w.with_grad()?;
    let gate = x.with_grad()?;
    let scaled = delta::gated_norm(&x, &weight, &gate, 1e-6).await?;
    let gradients = backward(&scaled, None, BackwardMode::Detached).await?;
    assert!(gradients.get(&weight)?.is_some() && gradients.get(&gate)?.is_some());
    assert!(delta::gated_norm(&x, &w, &x.narrow(0, 0, 1)?, 1e-6).await.is_err());
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("input", &x)?;
        delta::gated_norm(&x, &w, &x, 1e-6).await
    })
    .await;
    assert!(captured.is_err(), "unit weight construction rejects capture");
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_DEVICE and supply transformer, reduce, data, binary and unary images"]
async fn native_delta_gated_norm_matches_eager() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    check_gated_norm(&device).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_DEVICE to a native GPU and CLUMSY_KERNEL_IMAGES to matching images"]
async fn native_delta_norm_matches_eager_rows() -> Result<()> {
    use clumsy_tensor::DType;
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    // One token, short blocks, both sides of a 64-row chunk and long prefills.
    for (n, h) in [
        (1, 8),
        (5, 3),
        (15, 1),
        (1, 16),
        (2, 16),
        (3, 16),
        (16, 1),
        (4, 5),
        (9, 16),
        (64, 16),
        (65, 1),
        (1000, 16),
        (4097, 32),
    ] {
        let input = rows(&device, n, h).await?;
        let actual = delta::normalize(&input).await?;
        assert!(actual.layout().dims().eq([1, h, n, W]) && !actual.shares_storage(&input));
        let eager = input
            .permute(&[0, 2, 1, 3])?
            .to_dtype(DType::F32)
            .await?
            .contiguous()
            .await?
            .reshape(&[n * h, W])?;
        let inverse = reduction::sum_to_shape(&eager.sqr().await?, &[n * h, 1])
            .await?
            .add_scalar(1e-6f32)
            .await?
            .rsqrt()
            .await?;
        let eager = eager.mul(&inverse).await?;
        same_bits(
            &actual.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            &eager.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        );
    }
    let input = rows(&device, 3, 16).await?;
    assert!(delta::normalize(&input.reshape(&[3, 16, W])?).await.is_err());
    assert_eq!(
        delta::normalize(&input.reshape(&[1, 3, 32, W / 2])?).await?.shape(),
        [1, 32, 3, W / 2]
    );
    let float = input.to_dtype(DType::F32).await?;
    assert_eq!(
        to_le_bytes(&delta::normalize(&float).await?).await?,
        to_le_bytes(&delta::normalize(&input).await?).await?
    );
    Ok(())
}
