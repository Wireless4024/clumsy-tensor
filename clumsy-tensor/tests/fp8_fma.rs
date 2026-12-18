use clumsy_compute::{
    Cast,
    CastImpl,
    FloatBits,
    ScalarBits,
    ops::Policy,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::{
    self,
    fma::Fma,
};
use clumsy_tensor::{
    DType,
    DynLayout,
};
use clumsy_tensor::{
    Device,
    F8E4M3FN,
    F8E5M2,
    F16,
    Result,
    Tensor,
    TensorElement,
};

async fn host(value: &Tensor) -> Result<Vec<f32>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?
        .as_slice::<f32>()?
        .to_vec())
}
fn compare(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a == b || a.is_nan() && b.is_nan() || (a - b).abs() <= 3e-6 * b.abs(),
            "element {i}: {a} != {b}"
        );
    }
}
#[clumsy_compute_macros::test]
async fn cpu_real_fma_prepared_strides() -> Result<()> {
    macro_rules! check {
        ($ty:ty) => {{
            let (rows, cols) = (3, 257);
            let xs = (0..rows * cols + 1)
                .map(|i| ((i % 13) as $ty - 6.) / 4.)
                .collect::<Vec<_>>();
            let bs = (0..cols * 2 + 1)
                .map(|i| ((i % 7) as $ty - 3.) / 2.)
                .collect::<Vec<_>>();
            let x = Tensor::from_slice(&xs, &[xs.len()])?
                .view(clumsy_tensor::DynLayout::strided(&[rows, cols], &[1, rows])?, 1)?;
            let b = Tensor::from_slice(&bs, &[bs.len()])?.view(clumsy_tensor::DynLayout::strided(&[cols], &[2])?, 1)?;
            let c = Tensor::from_slice(&[0.25 as $ty], &[])?;
            for policy in [Policy::Full, Policy::Approx] {
                let output = operation::invoke(Fma(policy), &[x.clone(), b.clone(), c.clone()]).await?;
                let actual = output.as_slice::<$ty>()?;
                for row in 0..rows {
                    for col in 0..cols {
                        assert_eq!(
                            actual[row * cols + col].to_bits(),
                            xs[1 + row + col * rows].mul_add(bs[1 + col * 2], 0.25).to_bits()
                        );
                    }
                }
            }
        }};
    }
    check!(f32);
    check!(f64);
    Ok(())
}

async fn forward<T>(device: &Device, native_half: bool) -> Result<()>
where
    T: TensorElement + ScalarBits<Bits = u8> + FloatBits + CastImpl<f32>,
    f32: CastImpl<T>,
{
    // Exhaust each input encoding across selected multiplier/addend encodings.
    // Full works in F32; Approx may use native half before FP8 conversion.
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut c = Vec::new();
    let mut expected = Vec::new();
    let mut policy_witness = 0;
    for bits in 0..=255 {
        for multiplier in [0, 1, 7, 32, 57, 89, 123, 124, 126, 127, 128, 193, 255] {
            for addend in [0, 1, 53, 96, 128, 181, 255] {
                let x = T::from_bits(bits);
                let y = T::from_bits(multiplier);
                let z = T::from_bits(addend);
                let (xf, yf, zf) = (x.conv::<f32>(), y.conv::<f32>(), z.conv::<f32>());
                let wide = xf.mul_add(yf, zf);
                let half: F16 = f64::from(xf).mul_add(f64::from(yf), f64::from(zf)).conv();
                let expected_value = if native_half { half.to_f32() } else { wide };
                let narrow = expected_value.conv::<T>();
                let other = wide.conv::<T>();
                if !narrow.is_nan() && !other.is_nan() && narrow.to_bits() != other.to_bits() {
                    policy_witness += 1;
                }
                a.push(x);
                b.push(y);
                c.push(z);
                expected.push((other, narrow));
            }
        }
    }
    let inputs = [
        Tensor::from_slice_on(&a, &[a.len()], device).await?,
        Tensor::from_slice_on(&b, &[b.len()], device).await?,
        Tensor::from_slice_on(&c, &[c.len()], device).await?,
    ];
    for policy in [Policy::Full, Policy::Approx] {
        let output = operation::invoke(Fma(policy), &inputs)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        let got = output.as_slice::<T>()?;
        for (i, (got, (full, approx))) in got.iter().zip(&expected).enumerate() {
            let want = match policy {
                Policy::Full => full,
                Policy::Approx => approx,
            };
            assert!(
                got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
                "FMA {:?} {policy:?} at {i}: {:?} != {:?}",
                T::DTYPE,
                got.to_bits(),
                want.to_bits()
            );
        }
    }
    if native_half {
        assert!(
            policy_witness > 0,
            "fixture must distinguish native-half working precision from forced F32"
        );
    }
    println!(
        "FP8_FMA_FORWARD {:?}: {} cases per policy; native_half={native_half}; differing_working_precision_cases={policy_witness}",
        T::DTYPE,
        a.len()
    );
    Ok(())
}
async fn run<T>(device: &Device) -> Result<()>
where
    T: TensorElement + ScalarBits<Bits = u8> + FloatBits + CastImpl<f32>,
    f32: CastImpl<T>,
{
    let native_half = match device {
        Device::Cpu => clumsy_compute::FP16_NATIVE,
        #[allow(unreachable_patterns)]
        _ => true,
    };
    forward::<T>(device, native_half).await?;
    {
        for mask in 1..8 {
            for policy in [Policy::Full, Policy::Approx] {
                let (rows, cols) = (3, 17);
                let xs = (0..rows * cols + 1)
                    .map(|i| (((i % 13) as f32 - 6.) / 4.).conv::<T>())
                    .collect::<Vec<_>>();
                let bs = (0..cols * 2 + 1)
                    .map(|i| (((i % 7) as f32 - 3.) / 2.).conv::<T>())
                    .collect::<Vec<_>>();
                let x = Tensor::from_slice_on(&xs, &[xs.len()], device)
                    .await?
                    .view(DynLayout::strided(&[rows, cols], &[1, rows])?, 1)?;
                let b = Tensor::from_slice_on(&bs, &[bs.len()], device)
                    .await?
                    .view(DynLayout::strided(&[cols], &[2])?, 1)?;
                let c = Tensor::from_slice_on(&[0.25f32.conv::<T>()], &[], device).await?;
                let inputs = [x, b, c]
                    .into_iter()
                    .enumerate()
                    .map(|(i, x)| if mask & (1 << i) != 0 { x.with_grad() } else { Ok(x) })
                    .collect::<Result<Vec<_>>>()?
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("three inputs"))?;
                let inputs: [Tensor; 3] = inputs;
                let output = operation::invoke(Fma(policy), &inputs).await?;
                assert_eq!(output.dtype(), T::DTYPE);
                assert_eq!(output.gradient_spec().unwrap().dtype(), DType::F32);
                // Forward packet indexing is independent of the saved-operand VJP.
                // Read expected values from the original backing/strides, not that VJP.
                let actual = output.detach().to_device(&Device::Cpu).await?;
                let actual = actual.as_slice::<T>()?;
                for row in 0..rows {
                    for col in 0..cols {
                        let x = xs[1 + row + col * rows].conv::<f32>();
                        let b = bs[1 + col * 2].conv::<f32>();
                        let wide = x.mul_add(b, 0.25);
                        let half: F16 = f64::from(x).mul_add(f64::from(b), 0.25).conv();
                        let expected = if native_half && policy == Policy::Approx {
                            half.to_f32()
                        } else {
                            wide
                        };
                        let expected = expected.conv::<T>();
                        assert_eq!(
                            actual[row * cols + col].to_bits(),
                            expected.to_bits(),
                            "strided/broadcast FMA row {row}, column {col}, {policy:?}"
                        );
                    }
                }
                let seed_values = (0..rows * cols + 1)
                    .map(|i| ((i % 9) as f32 - 4.) * 1e-12)
                    .collect::<Vec<_>>();
                let seed = Tensor::from_slice_on(&seed_values, &[seed_values.len()], device)
                    .await?
                    .view(DynLayout::contiguous(&[rows, cols])?, 1)?;
                let x = host(&inputs[0]).await?;
                let b = host(&inputs[1]).await?;
                let seed = seed.permute(&[1, 0])?;
                let moved = output.permute(&[1, 0])?;
                let (seed, moved) = (
                    seed.to_device(&Device::Cpu).await?,
                    moved.to_device(&Device::Cpu).await?,
                );
                let mut store = backward(&moved, Some(&seed), BackwardMode::Detached).await?;
                let mut dx = vec![0.; rows * cols];
                let mut db = vec![0.; cols];
                let mut dc = 0.;
                for row in 0..rows {
                    for col in 0..cols {
                        let at = row * cols + col;
                        let g = seed_values[at + 1];
                        dx[at] = g * b[col];
                        db[col] += g * x[at];
                        dc += g;
                    }
                }
                let want = [dx, db, vec![dc]];
                for i in 0..3 {
                    let got = store.get(&inputs[i])?;
                    if mask & (1 << i) == 0 {
                        assert!(got.is_none());
                        continue;
                    }
                    let got = got.unwrap();
                    assert_eq!(got.dtype(), DType::F32);
                    assert!(got.device().same_device(&device.as_ref()));
                    compare(&host(got).await?, &want[i]);
                }
                let held = store
                    .get(&inputs[(0..3).find(|i| mask & (1 << i) != 0).unwrap()])?
                    .unwrap()
                    .clone();
                store.reset();
                store.accumulate(&moved, Some(&seed)).await?;
                assert!(
                    store
                        .get(&inputs[(0..3).find(|i| mask & (1 << i) != 0).unwrap()])?
                        .unwrap()
                        .shares_storage(&held)
                );
                store.accumulate(&moved, Some(&seed)).await?;
                for i in 0..3 {
                    if mask & (1 << i) != 0 {
                        compare(
                            &host(store.get(&inputs[i])?.unwrap()).await?,
                            &want[i].iter().map(|v| v * 2.).collect::<Vec<_>>(),
                        );
                    }
                }
                assert!(backward(&output, None, BackwardMode::Recorded).await.is_err());
            }
        }
        let x = Tensor::from_slice_on(&[1.5f32.conv::<T>(), (-2f32).conv::<T>()], &[2], device)
            .await?
            .with_grad()?;
        let y = operation::invoke(Fma(Policy::Full), &[x.clone(), x.clone(), x.clone()]).await?;
        assert_eq!(
            host(backward(&y, None, BackwardMode::Detached).await?.get(&x)?.unwrap()).await?,
            [4., -3.]
        );
        {
            let invalid = x.detach().with_grad_dtype(DType::F64)?;
            assert!(
                operation::invoke(Fma(Policy::Full), &[invalid, x.clone(), x.clone()])
                    .await
                    .is_err()
            );
        }
        let saturated = Tensor::from_slice_on(&[1_000_000f32.conv::<T>()], &[], device)
            .await?
            .with_grad()?;
        let two = Tensor::from_slice_on(&[2f32.conv::<T>()], &[], device).await?;
        let zero = Tensor::from_slice_on(&[0f32.conv::<T>()], &[], device).await?;
        let y = operation::invoke(Fma(Policy::Full), &[saturated.clone(), two, zero.clone()]).await?;
        assert_eq!(
            host(
                backward(&y, None, BackwardMode::Detached)
                    .await?
                    .get(&saturated)?
                    .unwrap()
            )
            .await?,
            [2.],
            "arithmetic rule is not a clipping-mask surrogate"
        );
        let nan = Tensor::from_slice_on(&[T::from_bits(255)], &[], device).await?;
        let y = operation::invoke(Fma(Policy::Full), &[saturated.clone(), nan, zero]).await?;
        let seed = Tensor::from_slice_on(&[0f32], &[], device).await?;
        assert!(
            host(
                backward(&y, Some(&seed), BackwardMode::Detached)
                    .await?
                    .get(&saturated)?
                    .unwrap()
            )
            .await?[0]
                .is_nan(),
            "numerical zero must not bypass NaN multiplication"
        );
        // Empty broadcast outputs still contribute zero to a nonempty scalar.
        let empty = Tensor::from_slice_on::<T>(&[], &[2, 0, 3], device).await?.with_grad()?;
        let scalar = Tensor::from_slice_on(&[1f32.conv::<T>()], &[], device)
            .await?
            .with_grad()?;
        let y = operation::invoke(Fma(Policy::Full), &[empty.clone(), scalar.clone(), scalar.clone()]).await?;
        let seed = Tensor::from_slice_on::<f32>(&[], &[2, 0, 3], device).await?;
        let gradients = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        assert_eq!(gradients.get(&empty)?.unwrap().numel(), 0);
        assert_eq!(host(gradients.get(&scalar)?.unwrap()).await?, [0.]);
    }
    Ok(())
}
async fn check(device: Device) -> Result<()> {
    run::<F8E4M3FN>(&device).await?;
    run::<F8E5M2>(&device).await?;
    captured(&device).await?;
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_fp8_fma() -> Result<()> {
    check(Device::Cpu).await
}

#[clumsy_compute_macros::test]
async fn fp8_fma_capture_uses_its_owned_policy_and_one_node() -> Result<()> {
    captured(&Device::Cpu).await
}
async fn captured(device: &Device) -> Result<()> {
    let inputs = [
        Tensor::from_slice_on(&[F8E4M3FN::from_f32(1.)], &[1], device).await?,
        Tensor::from_slice_on(&[F8E4M3FN::from_f32(2.)], &[1], device).await?,
        Tensor::from_slice_on(&[F8E4M3FN::from_f32(3.)], &[1], device).await?,
    ];
    let inputs = inputs.map(|x| x.with_grad().unwrap());
    let captured = clumsy_tensor::capture::with_capture(async {
        for (name, input) in ["input", "multiplier", "addend"].iter().zip(&inputs) {
            clumsy_tensor::capture::input(name, input)?;
        }
        operation::invoke(Fma(Policy::Full), &inputs).await
    })
    .await?;
    assert_eq!(captured.trace.nodes.len(), 1);
    assert_eq!(captured.trace.nodes[0].operation.kind, "clumsy.math.fma");
    assert_eq!(
        captured
            .output
            .detach()
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<F8E4M3FN>()?[0],
        F8E4M3FN::from_f32(5.)
    );
    {
        let gradients = backward(&captured.output, None, BackwardMode::Detached).await?;
        for (i, input) in inputs.iter().enumerate() {
            assert_eq!(
                host(gradients.get(input)?.unwrap()).await?,
                [if i == 0 { 2. } else { 1. }]
            );
        }
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "run in no-builtins configuration to prove no numerical image dependency"]
async fn empty_precision_domains_need_no_images() -> Result<()> {
    let mut owners = vec![Device::Cpu];
    #[cfg(feature = "cuda")]
    owners.push(Device::cuda(0)?);
    #[cfg(feature = "hip")]
    owners.push(Device::hip(0)?);
    for owner in owners {
        let x = Tensor::from_slice_on::<F8E4M3FN>(&[], &[0, 32], &owner)
            .await?
            .with_grad()?;
        let y = operation::invoke(Fma(Policy::Full), &[x.clone(), x.clone(), x.clone()]).await?;
        let seed = Tensor::from_slice_on::<f32>(&[], &[0, 32], &owner).await?;
        assert_eq!(
            backward(&y, Some(&seed), BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap()
                .numel(),
            0
        );
        let q = clumsy_tensor::quantized::with_fp8_scale(&Tensor::from_slice::<F8E4M3FN>(&[], &[0, 32])?, 1.)
            .await?
            .to_device(&owner)
            .await?;
        let x = Tensor::from_slice_on::<f32>(&[], &[0, 0], &owner).await?.with_grad()?;
        assert_eq!(
            backward(&x.matmul(&q, None).await?, Some(&seed), BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap()
                .numel(),
            0
        );
    }
    Ok(())
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "explicit mixed-owner preparation"]
async fn fp8_prepared_inputs_return_original_owner_gradients() -> Result<()> {
    let owners = [Device::Cpu, Device::cuda(0)?, Device::hip(0)?];
    for target in &owners {
        let mut inputs = Vec::new();
        for (i, d) in owners.iter().enumerate() {
            inputs.push(
                Tensor::from_slice_on(&[F8E4M3FN::from_f32(i as f32 + 1.)], &[], d)
                    .await?
                    .with_grad()?,
            );
        }
        let prepared = clumsy_tensor::transfer::prepare_inputs(&inputs, target).await?;
        let prepared: &[Tensor; 3] = prepared
            .as_ref()
            .try_into()
            .map_err(|_| anyhow::anyhow!("three inputs"))?;
        let g = backward(
            &operation::invoke(Fma(Policy::Full), prepared).await?,
            None,
            BackwardMode::Detached,
        )
        .await?;
        for (i, input) in inputs.iter().enumerate() {
            let got = g.get(input)?.unwrap();
            assert!(got.device().same_device(&owners[i].as_ref()));
            assert_eq!(host(got).await?, [if i == 0 { 2. } else { 1. }]);
        }
    }
    Ok(())
}
