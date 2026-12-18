use clumsy_compute::{
    BF16,
    memory::Global,
};
use clumsy_kernels::nn::rotary::{
    Rotary64BackwardArgs,
    clumsy_rotary64_head256_bf16_backward_f32,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::shape;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    operation::rotary_split_half,
};

async fn eager(x: &Tensor, c: &Tensor, s: &Tensor) -> Result<Tensor> {
    let l = x.narrow(2, 0, 32)?;
    let r = x.narrow(2, 32, 32)?;
    let a = l.mul(c).await?.add(&r.neg().await?.mul(s).await?).await?;
    let b = r.mul(c).await?.add(&l.mul(s).await?).await?;
    shape::cat(&[&a, &b, &x.narrow(2, 64, 192)?], 2).await
}

fn same_f32(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        if actual.is_nan() && expected.is_nan() {
            continue;
        }
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "F32 index {index}: {actual} vs {expected}"
        );
    }
}

async fn same_gradient(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.dtype(), DType::F32);
    assert_eq!(actual.shape(), expected.shape());
    let actual = actual.to_device(&Device::Cpu).await?;
    let expected = expected.to_device(&Device::Cpu).await?;
    same_f32(&actual.as_slice::<f32>()?, &expected.as_slice::<f32>()?);
    Ok(())
}

async fn check(device: Device, native: bool) -> Result<()> {
    for (heads, offset, strided) in [(1, false, false), (3, true, false), (4, false, true), (16, true, true)] {
        for pattern in 0..5 {
            let origin = if offset { 256 } else { 0 };
            let mut x_values = (0..origin + heads * 256)
                .map(|i| BF16::from_f32(((i * 17 % 127) as f32 - 63.) / 64.))
                .collect::<Box<[_]>>();
            for head in 0..heads {
                x_values[origin + head * 256 + 65] = BF16::from_bits(0xff89);
            }
            let mut cos = (0..33)
                .map(|i| BF16::from_f32((i as f32 * 0.37).cos()))
                .collect::<Box<[_]>>();
            let mut sin = (0..33)
                .map(|i| BF16::from_f32((i as f32 * 0.37).sin()))
                .collect::<Box<[_]>>();
            let mut seed = (0..heads * 256)
                .map(|i| ((i * 13 % 97) as f32 - 48.) / 32. + 1. / 1048576.)
                .collect::<Box<[_]>>();
            for head in 0..heads {
                for channel in 0..32 {
                    let left = head * 256 + channel;
                    let right = left + 32;
                    match pattern {
                        1 => {
                            cos[channel + 1] = BF16::ONE;
                            sin[channel + 1] = BF16::ONE;
                            seed[left] = if channel % 2 == 0 { -0. } else { 0. };
                            seed[right] = -0.;
                        }
                        2 => {
                            cos[channel + 1] = BF16::ONE;
                            sin[channel + 1] = BF16::from_bits(0x3f81);
                            seed[left] = -1.0078125;
                            seed[right] = f32::from_bits(0x3f800001);
                        }
                        3 => {
                            cos[channel + 1] = BF16::from_f32(2.);
                            sin[channel + 1] = BF16::from_f32(2.);
                            seed[left] = f32::MAX;
                            seed[right] = -f32::MAX;
                        }
                        4 => match channel % 4 {
                            0 => {
                                cos[channel + 1] = BF16::from_f32(f32::INFINITY);
                                sin[channel + 1] = BF16::ZERO;
                                seed[left] = 0.;
                                seed[right] = 1.;
                            }
                            1 => {
                                cos[channel + 1] = BF16::from_bits(1);
                                sin[channel + 1] = BF16::from_bits(0x8001);
                                seed[left] = f32::from_bits(0x3f800001);
                                seed[right] = f32::from_bits(0x00800001);
                            }
                            2 => {
                                cos[channel + 1] = BF16::ONE;
                                sin[channel + 1] = BF16::from_f32(-1.);
                                seed[left] = f32::from_bits(1);
                                seed[right] = f32::from_bits(0x80000001);
                            }
                            _ => {
                                cos[channel + 1] = BF16::from_bits(0x7fc1);
                                seed[left] = 0.;
                                seed[right] = f32::INFINITY;
                            }
                        },
                        _ => {}
                    }
                }
                if pattern == 1 {
                    seed[head * 256 + 64..(head + 1) * 256].fill(-0.);
                }
                if pattern == 4 {
                    seed[head * 256 + 66] = f32::from_bits(0x7fc12345);
                }
            }
            let x = Tensor::from_slice_on(&x_values, &[1, heads + usize::from(offset), 256], &device)
                .await?
                .narrow(1, usize::from(offset), heads)?
                .with_grad()?;
            let c = Tensor::from_slice_on(&cos, &[1, 1, 33], &device)
                .await?
                .narrow(2, 1, 32)?;
            let s = Tensor::from_slice_on(&sin, &[1, 1, 33], &device)
                .await?
                .narrow(2, 1, 32)?;
            let g = if strided {
                let mut backing = vec![19.25f32; heads * 515 + 3].into_boxed_slice();
                for head in 0..heads {
                    for channel in 0..256 {
                        backing[3 + head * 515 + channel * 2] = seed[head * 256 + channel];
                    }
                }
                Tensor::from_slice_on(&backing, &[backing.len()], &device)
                    .await?
                    .view(DynLayout::strided(&[1, heads, 256], &[heads * 515, 515, 2])?, 3)?
            } else {
                Tensor::from_slice_on(&seed, &[1, heads, 256], &device).await?
            };
            let reference = eager(&x, &c, &s).await?;
            let mut expected = backward(&reference, Some(&g), BackwardMode::Detached).await?;
            let rotated = rotary_split_half(&x, &c, &s, true).await?;
            assert!(rotated.requires_grad());
            assert!(!rotated.shares_storage(&x));
            assert!(rotated.layout().is_contiguous());
            let actual_bytes = to_le_bytes(&rotated).await?;
            let expected_bytes = to_le_bytes(&reference).await?;
            for (index, (a, b)) in actual_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .zip(expected_bytes.as_chunks::<2>().0)
                .enumerate()
            {
                let a = u16::from_le_bytes(*a);
                let b = u16::from_le_bytes(*b);
                let nan = |v: u16| v & 0x7f80 == 0x7f80 && v & 0x7f != 0;
                if index % 256 < 64 && nan(a) && nan(b) {
                    continue;
                }
                assert_eq!(a, b, "BF16 forward index {index}");
            }
            let mut actual = backward(&rotated, Some(&g), BackwardMode::Detached).await?;
            let dx = actual.get(&x)?.unwrap();
            assert!(!dx.shares_storage(&g));
            same_gradient(dx, expected.get(&x)?.unwrap()).await?;
            if heads == 3 && pattern == 0 {
                expected.accumulate(&reference, Some(&g)).await?;
                actual.accumulate(&rotated, Some(&g)).await?;
                same_gradient(actual.get(&x)?.unwrap(), expected.get(&x)?.unwrap()).await?;
                expected.reset();
                actual.reset();
                expected.accumulate(&reference, Some(&g)).await?;
                actual.accumulate(&rotated, Some(&g)).await?;
                same_gradient(actual.get(&x)?.unwrap(), expected.get(&x)?.unwrap()).await?;
                let untracked = clumsy_tensor::no_grad(rotary_split_half(&x, &c, &s, true)).await?;
                assert!(!untracked.requires_grad());
            }
            if native && heads == 3 && pattern == 0 {
                assert!(backward(&rotated, Some(&g), BackwardMode::Recorded).await.is_err());
                use clumsy_tensor::autograd::{
                    ConstantOutputs,
                    jvp,
                    taylor,
                };
                assert!(jvp(&[&rotated], &[&x], &[&g], ConstantOutputs::Reject).await.is_err());
                assert!(
                    taylor(&[&rotated], &[&x], &[&[&g]], ConstantOutputs::Reject)
                        .await
                        .is_err()
                );
            }
            if !native {
                let guard = f32::from_bits(0x4f7abcde);
                let mut output = vec![guard; heads * 256 + 6].into_boxed_slice();
                // SAFETY: all input slices cover their initialized logical regions; the output subrange is fresh,
                // disjoint and exactly heads*256 values, with three guarded elements on either side.
                unsafe {
                    clumsy_rotary64_head256_bf16_backward_f32::TYPED.dispatch(Rotary64BackwardArgs {
                        gradient: Global::new(seed.as_ptr()),
                        cos: Global::new(cos[1..].as_ptr()),
                        sin: Global::new(sin[1..].as_ptr()),
                        output: Global::new_mut(output[3..].as_mut_ptr()),
                        heads: heads as u32,
                    });
                }
                assert!(
                    output[..3]
                        .iter()
                        .chain(&output[heads * 256 + 3..])
                        .all(|v| v.to_bits() == guard.to_bits())
                );
                let expected = expected.get(&x)?.unwrap();
                same_f32(&output[3..heads * 256 + 3], &expected.as_slice::<f32>()?);
            }
            if pattern == 1 {
                let dx = expected.get(&x)?.unwrap().to_device(&Device::Cpu).await?;
                assert!(dx.as_slice::<f32>()?.iter().all(|v| v.to_bits() == 0));
            }
            if heads == 3 && pattern == 0 {
                let plain = x.detach();
                let bf = plain.with_grad_dtype(DType::BF16)?;
                assert_eq!(
                    rotary_split_half(&bf, &c, &s, true)
                        .await?
                        .gradient_spec()
                        .unwrap()
                        .dtype(),
                    DType::BF16
                );
                assert!(
                    rotary_split_half(&plain.with_grad_dtype(DType::F64)?, &c, &s, true)
                        .await
                        .is_err()
                );
                let cos = c.with_grad()?;
                let sin = s.with_grad()?;
                let output = rotary_split_half(&plain, &cos, &sin, true).await?;
                let grad = backward(&output, Some(&g), BackwardMode::Detached).await?;
                let expected = backward(&eager(&plain, &cos, &sin).await?, Some(&g), BackwardMode::Detached).await?;
                for factor in [&cos, &sin] {
                    same_gradient(grad.get(factor)?.unwrap(), expected.get(factor)?.unwrap()).await?;
                }
                let strided = plain.reshape(&[1, 256, heads])?.permute(&[0, 2, 1])?.with_grad()?;
                let grad = backward(
                    &rotary_split_half(&strided, &c, &s, true).await?,
                    Some(&g),
                    BackwardMode::Detached,
                )
                .await?;
                same_gradient(grad.get(&strided)?.unwrap(), actual.get(&x)?.unwrap()).await?;
                if native {
                    let cpu_factor = c.to_device(&Device::Cpu).await?;
                    assert!(rotary_split_half(&x, &cpu_factor, &s, true).await.is_err());
                }
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_rotary_raw_and_split_half_adjoints_match_eager() -> Result<()> {
    check(Device::Cpu, false).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA/HIP and the current NN backward entry"]
async fn native_rotary_managed_adjoint_matches_eager() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    check(device, true).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires a valid old NN image with rotary forward but no rotary backward entry"]
async fn native_rotary_tracked_uses_eager_with_forward_only_image() -> Result<()> {
    let device = Device::from_env()?;
    let x = Tensor::from_slice_on(&[BF16::ONE; 256], &[1, 1, 256], &device).await?;
    let c = Tensor::from_slice_on(&[BF16::ONE; 32], &[1, 1, 32], &device).await?;
    let s = Tensor::from_slice_on(&[BF16::ZERO; 32], &[1, 1, 32], &device).await?;
    assert_eq!(
        to_le_bytes(&rotary_split_half(&x, &c, &s, true).await?).await?,
        to_le_bytes(&x).await?
    );
    let x = x.with_grad()?;
    let seed = Tensor::from_slice_on(&[1f32; 256], &[1, 1, 256], &device).await?;
    let gradients = backward(
        &rotary_split_half(&x, &c, &s, true).await?,
        Some(&seed),
        BackwardMode::Detached,
    )
    .await?;
    let dx = gradients.get(&x)?.unwrap().to_device(&Device::Cpu).await?;
    assert!(dx.as_slice::<f32>()?.iter().all(|&v| v == 1.));
    Ok(())
}
