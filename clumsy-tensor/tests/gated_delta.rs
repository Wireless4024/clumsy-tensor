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
    assert!(device.has_delta_slots()?);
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
        let (expected, next) = input.try_delta_conv4(&weights, Some(&past)).await?.unwrap();
        let old = conv.to_le_bytes().await?;
        let mixed = conv.delta_conv4_slots(&slot, &input, &weights).await?;
        assert_eq!(mixed.to_le_bytes().await?, expected.to_le_bytes().await?);
        let mut updated = old;
        let start = (src ^ 1) * c * 8;
        updated[start..start + c * 8].copy_from_slice(&next.to_le_bytes().await?);
        assert_eq!(conv.to_le_bytes().await?, updated);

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
        let out = state
            .gated_delta_slots128(&slot, &key, &key, &value, &factor, &factor)
            .await?;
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

// Replay the eager GPU reduction entry on the CPU. Tensor::sum_to_shape on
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

async fn admission(device: Device, h: usize, eligible: bool) -> Result<()> {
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
    let read = |s: Tensor, k: Tensor| async move { s.mul(&k).await?.sum_to_shape(&[1, h, 1, W]).await };
    let mut fused_state = state.clone();
    let mut eager_state = state.clone();
    for _ in 0..2 {
        let result = fused_state
            .try_cached_gated_delta_step(&key, &query, &value, &factor, &factor)
            .await?;
        if !eligible {
            assert!(result.is_none());
            return Ok(());
        }
        let (out, next) = result.expect("native dense inference");
        assert!(!next.shares_storage(&fused_state) && !out.shares_storage(&next));
        let s = eager_state.mul(&factor).await?;
        let delta = value
            .sub(&read(s.clone(), key.clone()).await?)
            .await?
            .mul(&factor)
            .await?;
        eager_state = s.add(&key.mul(&delta).await?).await?;
        let o = read(eager_state.clone(), query.clone()).await?;
        for (native, eager) in [(&next, &eager_state), (&out, &o)] {
            same_bits(
                &native.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
                &eager.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            );
        }
        fused_state = next;
    }
    for other in [
        state.narrow(1, 0, 1)?,
        state.permute(&[0, 1, 3, 2])?,
        state.with_grad_dtype(clumsy_tensor::DType::BF16)?,
    ] {
        assert!(
            other
                .try_cached_gated_delta_step(&key, &query, &value, &factor, &factor)
                .await?
                .is_none()
        );
    }
    let tracked = state.with_grad()?;
    let (out, next) = tracked
        .try_cached_gated_delta_step(&key, &query, &value, &factor, &factor)
        .await?
        .expect("native tracked F32 recurrence");
    assert!(out.requires_grad() && next.requires_grad());
    clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("state", &state)?;
        assert!(
            state
                .try_cached_gated_delta_step(&key, &query, &value, &factor, &factor)
                .await?
                .is_none()
        );
        Ok(state.clone())
    })
    .await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_keeps_eager_recurrence() -> Result<()> {
    admission(Device::Cpu, 2, false).await
}

#[cfg(all(feature = "cuda", not(feature = "built-in")))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA with no embedded transformer image"]
async fn missing_transformer_image_keeps_eager_recurrence() -> Result<()> {
    admission(Device::cuda_with_images(0, Vec::new())?, 3, false).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_DEVICE to a native GPU and CLUMSY_KERNEL_IMAGES to matching images"]
async fn native_cached_delta_admission() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    for h in [3, 32] {
        admission(device.clone(), h, true).await?;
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
    assert!(rows(&Device::Cpu, 3, 16).await?.try_delta_norm128().await?.is_none());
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
        let bias = Tensor::from_slice_on(&bias, &[h + 1], device).await?.narrow(0, 1, h)?;
        let rate = Tensor::from_slice_on(&samples(h + 1, 14), &[h + 1], device)
            .await?
            .narrow(0, 1, h)?;
        let beta = b.sigmoid().await?;
        let x = a
            .to_dtype(DType::F32)
            .await?
            .add(&bias.to_dtype(DType::BF16).await?.to_dtype(DType::F32).await?)
            .await?;
        let softplus = x
            .gt(&threshold)
            .await?
            .where_cond(&x, &x.exp().await?.log1p().await?)
            .await?;
        let g = rate.mul(&softplus).await?;
        let (actual_g, actual_beta) = a.try_delta_gates(&b, &bias, &rate).await?.expect("eligible gates");
        for t in [&actual_g, &actual_beta] {
            assert!(t.layout().dims().eq([n, h]) && t.layout().is_contiguous());
        }
        let actual_g = actual_g.to_device(&Device::Cpu).await?;
        let g = g.to_device(&Device::Cpu).await?;
        same_bits(&actual_g.as_slice::<f32>()?, &g.as_slice::<f32>()?);
        let actual = actual_beta.to_device(&Device::Cpu).await?;
        let expected = beta.to_device(&Device::Cpu).await?;
        for (i, (x, y)) in actual
            .as_slice::<BF16>()?
            .iter()
            .zip(expected.as_slice::<BF16>()?.iter())
            .enumerate()
        {
            assert_eq!(x.to_bits(), y.to_bits(), "beta element {i}");
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_delta_gates_match_eager() -> Result<()> {
    check_delta_gates(&Device::Cpu).await?;
    let x = Tensor::from_slice(&[BF16::from_f32(1.); 4], &[2, 2])?;
    let w = Tensor::from_slice(&[1f32; 2], &[2])?;
    assert!(x.try_delta_gates(&x.with_grad()?, &w, &w).await?.is_none());
    assert!(x.try_delta_gates(&x, &w, &w.with_grad()?).await?.is_none());
    assert!(x.try_delta_gates(&x.transpose(0, 1)?, &w, &w).await?.is_none());
    assert!(x.try_delta_gates(&x, &w.narrow(0, 0, 1)?, &w).await?.is_none());
    clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("a", &x)?;
        assert!(x.try_delta_gates(&x, &w, &w).await?.is_none());
        Ok(x.clone())
    })
    .await?;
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
        let actual = input
            .try_delta_gated_norm128(&weight, &gate, eps)
            .await?
            .expect("eligible gated rows");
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

#[clumsy_compute_macros::test]
async fn cpu_delta_gated_norm_matches_eager() -> Result<()> {
    check_gated_norm(&Device::Cpu).await?;
    let x = rows(&Device::Cpu, 2, 1).await?.reshape(&[2, W])?;
    let w = Tensor::from_slice(&[1f32; W], &[W])?;
    assert!(x.try_delta_gated_norm128(&w.with_grad()?, &x, 1e-6).await?.is_none());
    assert!(x.try_delta_gated_norm128(&w, &x.with_grad()?, 1e-6).await?.is_none());
    assert!(
        x.try_delta_gated_norm128(&w, &x.narrow(0, 0, 1)?, 1e-6)
            .await?
            .is_none()
    );
    clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("input", &x)?;
        assert!(x.try_delta_gated_norm128(&w, &x, 1e-6).await?.is_none());
        Ok(x.clone())
    })
    .await?;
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
        let fused = input.try_delta_norm128().await?.expect("native dense BF16 rows");
        assert!(fused.layout().dims().eq([1, h, n, W]) && !fused.shares_storage(&input));
        let eager = input
            .permute(&[0, 2, 1, 3])?
            .to_dtype(DType::F32)
            .await?
            .contiguous()
            .await?
            .reshape(&[n * h, W])?;
        let inverse = eager
            .sqr()
            .await?
            .sum_to_shape(&[n * h, 1])
            .await?
            .add_scalar(1e-6f32)
            .await?
            .rsqrt()
            .await?;
        let eager = eager.mul(&inverse).await?;
        same_bits(
            &fused.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            &eager.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        );
    }
    // Eager reduction sums fewer than sixteen rows in a different order.
    for (n, h) in [(1, 8), (5, 3), (15, 1)] {
        assert!(rows(&device, n, h).await?.try_delta_norm128().await?.is_none());
    }
    let input = rows(&device, 3, 16).await?;
    for other in [
        input.permute(&[0, 2, 1, 3])?,
        input.reshape(&[3, 1, 16, W])?,
        input.reshape(&[1, 3, 32, W / 2])?,
        input.reshape(&[3, 16, W])?,
        input.to_dtype(DType::F32).await?,
        input.with_grad_dtype(DType::BF16)?,
    ] {
        assert!(other.try_delta_norm128().await?.is_none());
    }
    assert!(input.with_grad()?.try_delta_norm128().await?.is_some());
    clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("rows", &input)?;
        assert!(input.try_delta_norm128().await?.is_none());
        Ok(input.clone())
    })
    .await?;
    Ok(())
}
