//! Logical-index oracles, not a comparison of two copies of the same VJP.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use clumsy_tensor::operation::shape;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
};

async fn host(value: &Tensor) -> Result<Vec<f64>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
fn coordinate(mut at: usize, shape: &[usize]) -> Vec<usize> {
    let mut result = vec![0; shape.len()];
    for i in (0..shape.len()).rev() {
        result[i] = at % shape[i];
        at /= shape[i];
    }
    result
}
fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= 1e-25 + b.abs() * 1e-12, "{a} differs from {b}");
    }
}
async fn inner_axis_bits(owner: &Device) -> Result<()> {
    for dtype in [
        DType::F32,
        DType::BF16,
        DType::U8,
        DType::FloatExpansion32 {
            limbs: std::num::NonZeroU32::new(3).unwrap(),
        },
        DType::FloatExpansion64 {
            limbs: std::num::NonZeroU32::new(2).unwrap(),
        },
        DType::DECIMAL128,
        DType::DECIMAL512,
    ] {
        let width = dtype.size_in_bytes();
        // Includes floating NaN payloads, signed zero, infinities and subnormals;
        // composition must copy their representations without interpreting them.
        let pattern = [0, 0, 0x80, 0x7f, 1, 0, 0xc0, 0x7f, 0, 0, 0, 0x80, 1, 0, 0, 0];
        let bytes: Vec<u8> = (0..6 * width).map(|i| pattern[i % pattern.len()]).collect();
        let input = from_le_bytes(&bytes, dtype, &[2, 3], owner).await?;
        let left = input.narrow(1, 1, 2)?;
        let right = input.narrow(1, 0, 1)?;
        let empty = input.narrow(1, 3, 0)?;
        let expected = |indices: &[usize]| {
            indices
                .iter()
                .flat_map(|&i| bytes[i * width..(i + 1) * width].iter().copied())
                .collect::<Vec<_>>()
        };
        let joined = shape::cat(&[&left, &empty, &right], 1).await?;
        assert_eq!(to_le_bytes(&joined).await?, expected(&[1, 2, 0, 4, 5, 3]));
        assert!(joined.layout().is_contiguous() && !joined.shares_storage(&input));
        let one = shape::cat(&[&empty, &left, &empty], 1).await?;
        assert_eq!(to_le_bytes(&one).await?, expected(&[1, 2, 4, 5]));
        let broadcast = right.broadcast_as(&[2, 2])?;
        let stacked = shape::stack(&[&left, &broadcast], 2).await?;
        assert_eq!(to_le_bytes(&stacked).await?, expected(&[1, 0, 2, 0, 4, 3, 5, 3]));
        assert_eq!(to_le_bytes(&input).await?, bytes);
    }
    // A whole-input permutation can require the generic copy metadata path even
    // though each old per-row piece was rank one.
    let input = Tensor::from_slice_on(&(0..32).map(|i| i as f32).collect::<Vec<_>>(), &[32], owner).await?;
    let reversed_axes = input.view(DynLayout::strided(&[2, 2, 2, 2, 2], &[1, 2, 4, 8, 16])?, 0)?;
    let output = shape::stack(&[&reversed_axes, &reversed_axes], 5).await?;
    let expected: Vec<u8> = (0usize..32)
        .flat_map(|i| {
            let value = (i.reverse_bits() >> (usize::BITS - 5)) as f32;
            [value, value].into_iter().flat_map(f32::to_le_bytes)
        })
        .collect();
    assert_eq!(to_le_bytes(&output).await?, expected);
    Ok(())
}
async fn exercise(owner: &Device) -> Result<()> {
    inner_axis_bits(owner).await?;
    let shape = [2, 3, 4];
    let strides = [1, 8, 2];
    let backing = (0..25).map(|i| i as f64 - 7.).collect::<Vec<_>>();
    for dtype in [DType::F32, DType::F64] {
        for axis in 0..3 {
            let raw = Tensor::from_slice_on(&backing, &[25], owner)
                .await?
                .to_dtype(dtype)
                .await?
                .view(DynLayout::strided(&shape, &strides)?, 1)?;
            let x = raw.with_grad_dtype(DType::F64)?;
            let head = x.narrow(axis, 0, 1)?;
            let tail = x.narrow(axis, 1, shape[axis] - 1)?;
            assert!(head.shares_storage(&x) && tail.shares_storage(&x));
            let y = shape::cat(&[&tail, &head, &tail], axis).await?;
            assert!(!y.shares_storage(&x));
            assert!(y.layout().is_contiguous());
            assert_eq!(y.start_offset(), 0);
            let mut output_shape = shape;
            output_shape[axis] = 2 * shape[axis] - 1;
            let mut expected = Vec::new();
            let mut expected_gradient = [0.; 24];
            let mut seeds = Vec::new();
            for at in 0..output_shape.iter().product() {
                let mut c = coordinate(at, &output_shape);
                let position = c[axis];
                let length = shape[axis] - 1;
                c[axis] = if position < length {
                    position + 1
                } else if position == length {
                    0
                } else {
                    position - length
                };
                let source = 1 + c.iter().zip(strides).map(|(a, b)| a * b).sum::<usize>();
                expected.push(backing[source]);
                let logical = (c[0] * shape[1] + c[1]) * shape[2] + c[2];
                let seed = (at as f64 % 7. - 3.) * 1e-12;
                seeds.push(seed);
                expected_gradient[logical] += seed;
            }
            assert_eq!(host(&y).await?, expected);
            {
                let seed = Tensor::from_slice_on(&seeds, &output_shape, owner).await?;
                assert_eq!(y.gradient_spec().unwrap().dtype(), DType::F64);
                let mut gradients = backward(&y, Some(&seed), BackwardMode::Detached).await?;
                close(&host(gradients.get(&x)?.unwrap()).await?, &expected_gradient);
                let held = gradients.get(&x)?.unwrap().clone();
                gradients.reset();
                gradients.accumulate(&y, Some(&seed)).await?;
                assert!(held.shares_storage(gradients.get(&x)?.unwrap()));
                gradients.accumulate(&y, Some(&seed)).await?;
                close(
                    &host(gradients.get(&x)?.unwrap()).await?,
                    &expected_gradient.iter().map(|v| 2. * v).collect::<Vec<_>>(),
                );
                if dtype == DType::F64 {
                    close(
                        &host(
                            backward(&y, Some(&seed), BackwardMode::Recorded)
                                .await?
                                .get(&x)?
                                .unwrap(),
                        )
                        .await?,
                        &expected_gradient,
                    );
                } else {
                    assert!(backward(&y, None, BackwardMode::Recorded).await.is_err());
                }
                assert!(x.view(x.layout().clone(), x.start_offset()).is_err());
                let empty = x.narrow(axis, shape[axis], 0)?;
                assert_eq!(empty.numel(), 0);
                assert!(empty.start_offset() <= x.storage().len());
                let zeros = backward(&empty, None, BackwardMode::Detached).await?;
                assert_eq!(host(zeros.get(&x)?.unwrap()).await?, vec![0.; 24]);
                let untracked = clumsy_tensor::no_grad(async { shape::cat(&[&x, &x], axis).await }).await?;
                assert!(!untracked.requires_grad());
            }
            assert!(x.narrow(axis, shape[axis], 1).is_err());
            assert!(x.narrow(axis, usize::MAX, 1).is_err());
            assert_eq!(
                host(&x).await?,
                (0..24)
                    .map(|i| {
                        let c = coordinate(i, &shape);
                        backing[1 + c.iter().zip(strides).map(|(a, b)| a * b).sum::<usize>()]
                    })
                    .collect::<Vec<_>>()
            );
        }
    }
    let source = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[3, 2], owner).await?;
    {
        let source = source.with_grad_dtype(DType::F64)?;
        let rows = shape::gather_rows(&source, &[2, 0, 2]).await?;
        let grad = backward(&rows, None, BackwardMode::Detached).await?;
        assert_eq!(grad.get(&source)?.unwrap().dtype(), DType::F64);
        assert_eq!(host(grad.get(&source)?.unwrap()).await?, [1., 1., 0., 0., 2., 2.]);
        let other = source.detach().with_grad()?;
        assert!(shape::cat(&[&source, &other], 0).await.is_err());
        let x = Tensor::from_slice_on(&[2f64, 3.], &[1, 2], owner).await?.with_grad()?;
        let sliced = x.broadcast_as(&[3, 2])?.narrow(0, 1, 2)?;
        let joined = shape::cat(&[&sliced, &sliced], 0).await?;
        assert_eq!(
            host(backward(&joined, None, BackwardMode::Detached).await?.get(&x)?.unwrap()).await?,
            [4., 4.]
        );
        let frozen = x.detach();
        let joined = shape::cat(&[&x, &frozen], 0).await?;
        let gradients = backward(&joined, None, BackwardMode::Detached).await?;
        assert_eq!(host(gradients.get(&x)?.unwrap()).await?, [1., 1.]);
        assert!(gradients.get(&frozen)?.is_none());
    }
    let mut codes = [clumsy_tensor::F8E4M3FN::ONE; 64];
    codes[32..].fill(clumsy_tensor::F8E4M3FN::from_f32(6.));
    let q = clumsy_tensor::quantized::with_fp8_scale(&Tensor::from_slice_on(&codes, &[64], owner).await?, 1.).await?;
    let part = q.narrow(0, 31, 2)?;
    assert!(part.shares_storage(&q));
    assert_eq!(
        host(&clumsy_tensor::quantized::dequantize::<f32>(&part).await?).await?,
        [1., 6.]
    );
    assert!(shape::cat(&[&part, &part], 0).await.is_err());
    assert!(shape::cat(&[] as &[Tensor], 0).await.is_err());
    assert!(shape::cat(&[&source], 2).await.is_err());
    assert!(
        shape::cat(&[&source, &source.to_dtype(DType::F64).await?], 0)
            .await
            .is_err()
    );
    let empty = Tensor::from_slice_on::<f32>(&[], &[2, 0, 3], owner).await?;
    assert_eq!(
        shape::cat(&[&empty, &empty], 0)
            .await?
            .layout()
            .dims()
            .collect::<Vec<_>>(),
        [4, 0, 3]
    );
    {
        assert!(
            clumsy_tensor::capture::with_capture(async { source.narrow(0, 0, 1) })
                .await
                .is_err()
        );
        assert!(
            clumsy_tensor::capture::with_capture(async { shape::cat(&[&source, &source], 0).await })
                .await
                .is_err()
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_composition() -> Result<()> {
    exercise(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA data/index/reduction images"]
async fn cuda_composition() -> Result<()> {
    exercise(&clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP data/index/reduction images"]
async fn hip_composition() -> Result<()> {
    exercise(&clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?).await
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CPU/CUDA/HIP owners"]
async fn concatenation_transfers_return_original_owner_gradients() -> Result<()> {
    use clumsy_tensor::transfer;
    let owners = [Device::Cpu, Device::cuda(0)?, Device::hip(0)?];
    for first in &owners {
        for second in &owners {
            let a = Tensor::from_slice_on(&[1f32, 2.], &[1, 2], first).await?.with_grad()?;
            let b = Tensor::from_slice_on(&[3f32, 4., 5., 6.], &[2, 2], second)
                .await?
                .with_grad()?;
            transfer::set_auto_transfer(false);
            if !first.same_device(second) {
                assert!(shape::cat(&[&a, &b], 0).await.is_err());
            }
            transfer::set_auto_transfer(true);
            let y = shape::cat(&[&a, &b, &a], 0).await;
            transfer::set_auto_transfer(false);
            let y = y?;
            assert!(y.device().same_device(&first.as_ref()));
            assert_eq!(host(&y).await?, [1., 2., 3., 4., 5., 6., 1., 2.]);
            let gradients = backward(&y, None, BackwardMode::Detached).await?;
            for (value, want) in [(&a, vec![2.; 2]), (&b, vec![1.; 4])] {
                let gradient = gradients.get(value)?.unwrap();
                assert!(gradient.device().same_device(&value.device()));
                assert_eq!(host(gradient).await?, want);
            }
        }
    }
    Ok(())
}

#[cfg(all(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "run without built-in images for the empty-domain control"]
async fn empty_composition_needs_no_kernel_images() -> Result<()> {
    for owner in [Device::cuda(0)?, Device::hip(0)?] {
        let x = Tensor::from_slice_on::<f32>(&[], &[3, 0], &owner)
            .await?
            .with_grad_dtype(DType::F64)?;
        let slice = x.narrow(0, 1, 2)?;
        let rows = shape::gather_rows(&x, &[2, 0]).await?;
        let y = shape::cat(&[&slice, &rows], 0).await?;
        assert_eq!(y.layout().dims().collect::<Vec<_>>(), [4, 0]);
        let gradient = backward(&y, None, BackwardMode::Detached)
            .await?
            .get(&x)?
            .unwrap()
            .clone();
        assert_eq!(gradient.dtype(), DType::F64);
        assert_eq!(gradient.layout().dims().collect::<Vec<_>>(), [3, 0]);
    }
    Ok(())
}
