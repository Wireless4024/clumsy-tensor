use super::super::normalize;
use clumsy_compute::{
    BF16,
    memory::Global,
};
use clumsy_kernels::{
    reduce::arguments::{
        ColumnSumArgs,
        ReduceKernel,
    },
    transformer::delta_norm::{
        DeltaNormBackwardArgs,
        clumsy_delta_norm128_bf16_f32_backward,
    },
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::reduction;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
};

async fn eager(input: &Tensor) -> Result<Tensor> {
    let n = input.layout().dim(1);
    let h = input.layout().dim(2);
    let x = input
        .permute(&[0, 2, 1, 3])?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?
        .reshape(&[n * h, 128])?;
    let r = reduction::sum_to_shape(&x.sqr().await?, &[n * h, 1])
        .await?
        .add_scalar(1e-6f32)
        .await?
        .rsqrt()
        .await?;
    x.mul(&r).await?.reshape(&[1, h, n, 128])
}

// The CPU Tensor reduction has another tree. Replay the actual column-sum owner over materialized products.
fn canonical_sum(input: &Tensor, rows: usize) -> Result<Tensor> {
    let values = input.as_slice::<f32>()?;
    assert_eq!(values.len(), rows * 128);
    assert_eq!(values.as_ptr() as usize % 16, 0);
    let mut output = vec![f32::NAN; rows].into_boxed_slice();
    // SAFETY: the CPU tensor owns aligned, initialized packed rows. Each column has a distinct output slot;
    // this canonical 128-wide plan has no scratch, partials or final pass.
    unsafe {
        f32::COLUMN_SUM.dispatch(ColumnSumArgs {
            source: Global::new(values.as_ptr()),
            output: Global::new_mut(output.as_mut_ptr()),
            columns: rows as u64,
            rows: 128,
            column_stride: 128,
            row_stride: 1,
            batches: 1,
            batch_stride: 0,
            parts: 1,
            height: 16,
            output_vec: 1,
            reduce_x: 1,
            final_pass: 0,
            reserved: [0; _],
        });
    }
    Tensor::from_slice(&output, &[rows, 1])
}

async fn cpu_oracle(input: &Tensor, seed: &Tensor) -> Result<Tensor> {
    let n = input.layout().dim(1);
    let h = input.layout().dim(2);
    let rows = n * h;
    let x = input
        .detach()
        .permute(&[0, 2, 1, 3])?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?
        .reshape(&[rows, 128])?
        .with_grad()?;
    let g = seed.contiguous().await?.reshape(&[rows, 128])?;
    let square = x.sqr().await?;
    let u = canonical_sum(&square, rows)?.add_scalar(1e-6f32).await?.with_grad()?;
    let r = u.rsqrt().await?;
    let dot = canonical_sum(&g.mul(&x.detach()).await?, rows)?;
    // Separate owning unary calls retain their rounded intermediate, including subnormal division results.
    let norm_store = backward(&r, Some(&dot), BackwardMode::Detached).await?;
    let du = norm_store.get(&u)?.unwrap().broadcast_as(&[rows, 128])?;
    let square_store = backward(&square, Some(&du), BackwardMode::Detached).await?;
    g.mul(&r.detach())
        .await?
        .add(square_store.get(&x)?.unwrap())
        .await?
        .reshape(&[1, h, n, 128])?
        .permute(&[0, 2, 1, 3])?
        .contiguous()
        .await
}

fn same_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        if a.is_nan() && b.is_nan() {
            continue;
        }
        assert_eq!(a.to_bits(), b.to_bits(), "F32 index {index}: {a} vs {b}");
    }
}
async fn same(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.dtype(), DType::F32);
    assert_eq!(actual.shape(), expected.shape());
    let a = actual.to_device(&Device::Cpu).await?;
    let b = expected.to_device(&Device::Cpu).await?;
    same_bits(&a.as_slice::<f32>()?, &b.as_slice::<f32>()?);
    Ok(())
}

fn fixture(n: usize, h: usize, pattern: usize) -> (Box<[BF16]>, Box<[f32]>) {
    let mut x = (0..n * h * 128)
        .map(|i| BF16::from_f32(((i * 17 % 127) as f32 - 63.) / 64.))
        .collect::<Box<[_]>>();
    let mut g = (0..n * h * 128)
        .map(|i| ((i * 13 % 97) as f32 - 48.) / 32. + 1. / 1048576.)
        .collect::<Box<[_]>>();
    for row in 0..n * h {
        for col in 0..128 {
            let i = row * 128 + col;
            match pattern {
                1 => {
                    x[i] = BF16::ONE;
                    g[i] = -0.;
                }
                2 => {
                    x[i] = BF16::ONE;
                    g[i] = match col {
                        0 => 16777216.,
                        1 | 2 => 1.,
                        3 => -16777216.,
                        _ => 0.,
                    };
                }
                3 => {
                    x[i] = BF16::from_bits(0x3a80);
                    g[i] = if col == 0 { f32::from_bits(0x400) } else { 0. };
                }
                // Cancelling the half and double across division changes +0 into -16 minimum subnormals.
                4 => {
                    x[i] = BF16::from_f32(16.);
                    g[i] = if col == 0 { f32::from_bits(0x40000) } else { 0. };
                }
                5 => {
                    x[i] = BF16::from_bits(if col % 2 == 0 { 0 } else { 0x8000 });
                    g[i] = f32::from_bits(0x3f800001);
                }
                6 => {
                    x[i] = BF16::from_bits([1, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080][col % 6]);
                    g[i] = f32::from_bits(0x3f800001);
                }
                7 => {
                    x[i] = BF16::from_bits(0x5f80);
                    g[i] = 1.;
                }
                8 => {
                    x[i] = BF16::ONE;
                    g[i] = f32::from_bits(0x7c000000);
                }
                9 => {
                    x[i] = BF16::from_bits([0x7f80, 0xff80, 0x7fc1, 0x7f7f][row % 4]);
                    g[i] = 0.;
                }
                10 => {
                    x[i] = BF16::from_bits(if row % 2 == 0 { 0x3880 } else { 0x3900 });
                }
                _ => {}
            }
        }
    }
    (x, g)
}

async fn check(device: Device, native: bool) -> Result<()> {
    for (n, h, offset, strided) in [
        (1, 16, false, false),
        (3, 16, true, true),
        (48, 1, true, false),
        (4, 5, false, true),
        (64, 16, false, false),
    ] {
        let patterns = if n == 1 { 11 } else { 1 };
        for pattern in 0..patterns {
            let (values, seed) = fixture(n, h, pattern);
            let origin = usize::from(offset);
            let mut backing = vec![BF16::from_bits(0x7fc1); values.len() + origin].into_boxed_slice();
            backing[origin..].copy_from_slice(&values);
            let input = Tensor::from_slice_on(&backing, &[backing.len()], &device)
                .await?
                .narrow(0, origin, values.len())?
                .reshape(&[1, n, h, 128])?
                .with_grad()?;
            let gradient = if strided {
                let mut backing = vec![19.25f32; n * h * 259 + 3].into_boxed_slice();
                for row in 0..n * h {
                    for col in 0..128 {
                        backing[3 + row * 259 + col * 2] = seed[row * 128 + col];
                    }
                }
                Tensor::from_slice_on(&backing, &[backing.len()], &device)
                    .await?
                    .view(DynLayout::strided(&[1, h, n, 128], &[n * h * 259, n * 259, 259, 2])?, 3)?
            } else {
                Tensor::from_slice_on(&seed, &[1, h, n, 128], &device).await?
            };
            let before = to_le_bytes(&input).await?;
            let reference = eager(&input).await?;
            let mut expected_store = backward(&reference, Some(&gradient), BackwardMode::Detached).await?;
            let expected = if native {
                expected_store.get(&input)?.unwrap().clone()
            } else {
                cpu_oracle(&input, &gradient).await?
            };
            let normalized = normalize(&input).await?;
            assert!(normalized.requires_grad() && normalized.layout().is_contiguous());
            assert!(!normalized.shares_storage(&input));
            same(&normalized, &reference).await?;
            let mut actual = backward(&normalized, Some(&gradient), BackwardMode::Detached).await?;
            assert!(!actual.get(&input)?.unwrap().shares_storage(&gradient));
            same(actual.get(&input)?.unwrap(), expected_store.get(&input)?.unwrap()).await?;
            if n == 3 {
                expected_store.accumulate(&reference, Some(&gradient)).await?;
                actual.accumulate(&normalized, Some(&gradient)).await?;
                same(actual.get(&input)?.unwrap(), expected_store.get(&input)?.unwrap()).await?;
                expected_store.reset();
                actual.reset();
                expected_store.accumulate(&reference, Some(&gradient)).await?;
                actual.accumulate(&normalized, Some(&gradient)).await?;
                same(actual.get(&input)?.unwrap(), expected_store.get(&input)?.unwrap()).await?;
                let plain = clumsy_tensor::no_grad(normalize(&input)).await?;
                assert!(!plain.requires_grad());
            }
            if native && n == 3 {
                assert!(
                    backward(&normalized, Some(&gradient), BackwardMode::Recorded)
                        .await
                        .is_err()
                );
                use clumsy_tensor::autograd::{
                    ConstantOutputs,
                    jvp,
                    taylor,
                };
                assert!(
                    jvp(&[&normalized], &[&input], &[&expected], ConstantOutputs::Reject)
                        .await
                        .is_err()
                );
                assert!(
                    taylor(&[&normalized], &[&input], &[&[&expected]], ConstantOutputs::Reject)
                        .await
                        .is_err()
                );
            }
            if !native {
                let guard = f32::from_bits(0x4f7abcde);
                let mut output = vec![guard; values.len() + 6].into_boxed_slice();
                // SAFETY: input and seed slices cover the complete initialized logical regions. Output owns
                // a fresh disjoint extent with three untouched guards before and after its token-major rows.
                unsafe {
                    clumsy_delta_norm128_bf16_f32_backward::TYPED.dispatch(DeltaNormBackwardArgs {
                        input: Global::new(backing[origin..].as_ptr()),
                        gradient: Global::new(seed.as_ptr()),
                        output: Global::new_mut(output[3..].as_mut_ptr()),
                        tokens: n as u32,
                        heads: h as u32,
                    });
                }
                assert!(
                    output[..3]
                        .iter()
                        .chain(&output[values.len() + 3..])
                        .all(|v| v.to_bits() == guard.to_bits())
                );
                same_bits(&output[3..values.len() + 3], &expected.as_slice::<f32>()?);
            }
            if pattern == 1 {
                assert!(
                    expected
                        .to_device(&Device::Cpu)
                        .await?
                        .as_slice::<f32>()?
                        .iter()
                        .all(|v| v.to_bits() == 0x80000000)
                );
            }
            if pattern == 4 {
                let host = expected.to_device(&Device::Cpu).await?;
                let data = host.as_slice::<f32>()?;
                assert!(data.iter().enumerate().all(|(i, v)| if i % 128 == 0 {
                    v.to_bits() == 0x5a8
                } else {
                    v.to_bits() == 0
                }));
            }
            if pattern == 9 && clumsy_compute::math::STRICT_MATH && !native {
                // Strict square backward doubles the maximal finite input before multiplying by zero. The
                // native reference comes from device images, which the host's strict-math feature does not reach.
                assert!(
                    expected
                        .to_device(&Device::Cpu)
                        .await?
                        .as_slice::<f32>()?
                        .iter()
                        .all(|v| v.is_nan())
                );
            }
            assert_eq!(to_le_bytes(&input).await?, before);
            if n == 3 {
                let plain = input.detach();
                for dtype in [DType::BF16, DType::F64] {
                    let tracked = plain.with_grad_dtype(dtype)?;
                    let output = normalize(&tracked).await?;
                    assert!(output.requires_grad());
                    same(&output, &reference).await?;
                }
                let strided = plain.permute(&[0, 2, 1, 3])?.with_grad()?;
                same(&normalize(&strided).await?, &eager(&strided).await?).await?;
                let captured = clumsy_tensor::capture::with_capture(async {
                    clumsy_tensor::capture::input("rows", &plain)?;
                    normalize(&plain).await
                })
                .await?;
                same(&captured.output, &reference).await?;
            }
        }
    }
    let small = Tensor::from_slice_on(&[BF16::ONE; 15 * 128], &[1, 15, 1, 128], &device)
        .await?
        .with_grad()?;
    let output = normalize(&small).await?;
    assert!(output.requires_grad());
    same(&output, &eager(&small).await?).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_delta_norm_adjoint_matches_materialized_column_reference() -> Result<()> {
    check(Device::Cpu, false).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA/HIP and the current transformer backward entry"]
async fn native_delta_norm_managed_adjoint_matches_eager() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    check(device, true).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires an old transformer image with normalization forward but no backward"]
async fn native_delta_norm_uses_eager_with_forward_only_image() -> Result<()> {
    let device = Device::from_env()?;
    let x = Tensor::from_slice_on(&[BF16::ONE; 16 * 128], &[1, 1, 16, 128], &device).await?;
    same(&normalize(&x).await?, &eager(&x).await?).await?;
    let x = x.with_grad()?;
    let g = Tensor::from_slice_on(&[1f32; 16 * 128], &[1, 16, 1, 128], &device).await?;
    let gradients = backward(&normalize(&x).await?, Some(&g), BackwardMode::Detached).await?;
    let expected = backward(&eager(&x).await?, Some(&g), BackwardMode::Detached).await?;
    same(gradients.get(&x)?.unwrap(), expected.get(&x)?.unwrap()).await?;
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA/HIP eager and transformer images in CLUMSY_KERNEL_IMAGES; no embedded transformer module"]
async fn native_delta_norm_distinguishes_missing_and_invalid_images() -> Result<()> {
    let selector = std::env::var("CLUMSY_DEVICE")?.parse::<clumsy_tensor::DeviceSelector>()?;
    let directory = std::env::var("CLUMSY_KERNEL_IMAGES")?;
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))?;
    let (mut transformer, eager_images): (Vec<_>, Vec<_>) = images
        .into_iter()
        .partition(|image| image.module().as_ref() == clumsy_kernels::TRANSFORMER.name());
    assert!(!transformer.is_empty());
    {
        let device = selector.open_with_images(eager_images)?;
        assert!(!super::super::slots::admits(&device, 4, 128, 128)?);
        let x = Tensor::from_slice_on(&[BF16::ONE; 16 * 128], &[1, 1, 16, 128], &device).await?;
        for input in [x.clone(), x.with_grad()?] {
            let normalized = normalize(&input).await?;
            assert_eq!(normalized.requires_grad(), input.requires_grad());
            same(&normalized, &eager(&input).await?).await?;
        }
    }
    for image in &mut transformer {
        let (clumsy_kernels::Image::Raw { bytes, .. } | clumsy_kernels::Image::Archive { bytes, .. }) = image;
        *bytes = b"not an ELF image".as_slice().into();
    }
    let device = selector.open_with_images(transformer)?;
    assert!(super::super::slots::admits(&device, 4, 128, 128).is_err());
    let x = Tensor::from_slice_on(&[BF16::ONE; 16 * 128], &[1, 1, 16, 128], &device).await?;
    for input in [x.clone(), x.with_grad()?] {
        let error = normalize(&input).await.expect_err("invalid image must propagate");
        assert!(!error.is::<clumsy_kernels::MissingImage>() && format!("{error:#}").contains("ELF"));
    }
    Ok(())
}
