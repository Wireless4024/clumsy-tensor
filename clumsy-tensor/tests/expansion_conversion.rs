use clumsy_compute::{
    FloatExpansion32 as E32,
    FloatExpansion64 as E64,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    ExpansionCastError,
    Result,
    StorageFormat,
    Tensor,
    TensorError,
    TensorMut,
    TensorPool,
};
use core::num::NonZeroU32;
#[path = "../../clumsy-compute/tests/support/expansion_fixtures.rs"]
mod fixture;
const EXPANSIONS: [DType; 4] = [
    DType::FloatExpansion32 {
        limbs: NonZeroU32::new(2).unwrap(),
    },
    DType::FloatExpansion32 {
        limbs: NonZeroU32::new(4).unwrap(),
    },
    DType::FloatExpansion64 {
        limbs: NonZeroU32::new(2).unwrap(),
    },
    DType::FloatExpansion64 {
        limbs: NonZeroU32::new(4).unwrap(),
    },
];

async fn oracle(device: &Device) -> Result<()> {
    let cases = fixture::cases();
    let mut pairs = Vec::new();
    let mut count = 0;
    for case in &cases {
        for expected in &case.expected {
            if !pairs.contains(&(case.dtype, expected.dtype)) {
                pairs.push((case.dtype, expected.dtype));
            }
            count += 1;
        }
    }
    assert_eq!(pairs.len(), 28);
    assert_eq!(count, 2080);
    for (from, to) in pairs {
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut errors = Vec::new();
        for case in cases.iter().filter(|case| case.dtype == from) {
            let Some(expected) = case.expected.iter().find(|expected| expected.dtype == to) else {
                continue;
            };
            if expected.status == 0 {
                inputs.extend_from_slice(&case.bytes);
                outputs.extend_from_slice(&expected.bytes);
            } else {
                errors.push((case, expected));
            }
        }
        let len = inputs.len() / from.size_in_bytes();
        let input = Tensor::from_le_bytes(&inputs, from, &[len], device).await?;
        let output = input.to_dtype(to).await?;
        assert_eq!(output.dtype(), to);
        assert!(output.layout().dims().eq([len]));
        assert!(output.device().same_device(&input.device()));
        assert_eq!(output.storage().num_bytes(), outputs.len());
        assert_eq!(output.to_le_bytes().await?, outputs, "{from:?} -> {to:?}");
        for (case, expected) in errors {
            let input = Tensor::from_le_bytes(&case.bytes, from, &[], device).await?;
            let error = input.to_dtype(to).await.unwrap_err();
            assert_eq!(
                error.downcast_ref::<TensorError>(),
                Some(&TensorError::ExpansionCast {
                    from,
                    to,
                    index: 0,
                    reason: if expected.status == 1 {
                        ExpansionCastError::NonFinite
                    } else {
                        ExpansionCastError::Overflow
                    }
                })
            );
        }
        let empty = Tensor::from_le_bytes(&[], from, &[0, 3], device)
            .await?
            .to_dtype(to)
            .await?;
        assert!(empty.layout().dims().eq([0, 3]));
        assert!(empty.to_le_bytes().await?.is_empty());
    }
    device.synchronize().await
}
async fn layouts_and_failures(device: &Device) -> Result<()> {
    let values: Vec<_> = (0..12)
        .map(|i| E64 {
            limbs: [i as f64 + 1.0, 2f64.powi(-30)],
        })
        .collect();
    let input = Tensor::from_slice_on(&values, &[3, 4], device).await?;
    let view = input.view(DynLayout::strided(&[2, 2], &[4, 1])?, 5)?;
    let converted = view
        .to_dtype(DType::FloatExpansion32 {
            limbs: NonZeroU32::new(2).unwrap(),
        })
        .await?
        .to_device(&Device::Cpu)
        .await?;
    let actual: Vec<_> = converted.as_slice::<E32<2>>()?.iter().map(|v| v.limbs).collect();
    assert_eq!(
        actual,
        vec![
            [6., 2f32.powi(-30)],
            [7., 2f32.powi(-30)],
            [10., 2f32.powi(-30)],
            [11., 2f32.powi(-30)]
        ]
    );
    assert_eq!(
        view.to_dtype(DType::F64)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f64>()?,
        [6., 7., 10., 11.].map(|v| v + 2f64.powi(-30))
    );
    for index in [0, 17, 1024] {
        let mut values = vec![1f64; 1025];
        values[index] = f64::INFINITY;
        let input = Tensor::from_slice_on(&values, &[1025], device).await?;
        let error = input
            .to_dtype(DType::FloatExpansion32 {
                limbs: NonZeroU32::new(4).unwrap(),
            })
            .await
            .unwrap_err();
        assert_eq!(
            error.downcast_ref::<TensorError>(),
            Some(&TensorError::ExpansionCast {
                from: DType::F64,
                to: DType::FloatExpansion32 {
                    limbs: NonZeroU32::new(4).unwrap()
                },
                index,
                reason: ExpansionCastError::NonFinite
            })
        );
        assert!(format!("{error}").contains(&format!("logical element {index}")));
    }
    // Failure is reported in logical order, including a nonzero strided origin.
    let input = Tensor::from_slice_on(&[0f64, 1., f64::INFINITY, 3., 4., f64::MAX], &[2, 3], device).await?;
    let view = input.view(DynLayout::strided(&[2, 2], &[3, 1])?, 1)?;
    assert_eq!(
        view.to_dtype(EXPANSIONS[0])
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::ExpansionCast {
            from: DType::F64,
            to: EXPANSIONS[0],
            index: 1,
            reason: ExpansionCastError::NonFinite
        })
    );
    let unsupported = Tensor::from_slice_on(&[E32 { limbs: [1., 0., 0.] }], &[1], device).await?;
    assert!(unsupported.to_dtype(DType::F32).await.is_err());
    device.synchronize().await
}
async fn component_codec(device: &Device) -> Result<()> {
    for dtype in EXPANSIONS.into_iter().chain([DType::FloatExpansion32 {
        limbs: NonZeroU32::new(3).unwrap(),
    }]) {
        let width = dtype.size_in_bytes();
        let bytes: Vec<_> = (0..12 * width)
            .map(|i| [0, 0x80, 0xff, 0x7f, 0x42, 0x55, 0xaa, 0][i % 8])
            .collect();
        let input = Tensor::from_le_bytes(&bytes, dtype, &[3, 4], device).await?;
        assert_eq!(input.to_le_bytes().await?, bytes);
        let view = input.view(DynLayout::strided(&[2, 2], &[4, 1])?, 5)?;
        let expected: Vec<_> = [5, 6, 9, 10]
            .into_iter()
            .flat_map(|i| bytes[i * width..(i + 1) * width].iter().copied())
            .collect();
        assert_eq!(view.to_le_bytes().await?, expected);
        assert_eq!(view.copy().await?.to_le_bytes().await?, expected);
        assert_eq!(view.contiguous().await?.to_le_bytes().await?, expected);
        let mut destination = TensorMut::from_le_bytes(&vec![0; 4 * width], dtype, &[2, 2], device).await?;
        destination.set(&view).await?;
        assert_eq!(destination.to_tensor().to_le_bytes().await?, expected);
        // Singleton/empty axes may carry arbitrarily large unused strides.
        let singleton = input.view(DynLayout::strided(&[1, 1], &[usize::MAX, usize::MAX])?, 0)?;
        assert_eq!(singleton.copy().await?.to_le_bytes().await?, bytes[..width]);
        let mut target = TensorMut::from_le_bytes(&vec![0; width], dtype, &[1, 1], device).await?;
        target.set(&singleton).await?;
        assert_eq!(target.to_tensor().to_le_bytes().await?, bytes[..width]);
        let empty = input.view(DynLayout::strided(&[0, 2], &[usize::MAX, usize::MAX])?, 0)?;
        assert!(empty.copy().await?.to_le_bytes().await?.is_empty());
        let scalar = Tensor::from_le_bytes(&bytes[..width], dtype, &[], device).await?;
        assert!(scalar.to_dtype(dtype).await?.shares_storage(&scalar));
        let pool = TensorPool::new(expected.len());
        let pooled = pool
            .load_bytes(&expected, StorageFormat::Dense(dtype), &[2, 2], device, expected.len())
            .await?;
        assert_eq!(pooled.to_le_bytes().await?, expected);
    }
    device.synchronize().await
}
#[clumsy_compute_macros::test]
async fn cpu_expansion_numerical_oracle() -> Result<()> {
    oracle(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_expansion_layouts_and_checked_failure() -> Result<()> {
    layouts_and_failures(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_expansion_component_codec_and_copy() -> Result<()> {
    component_codec(&Device::Cpu).await
}

#[clumsy_compute_macros::test]
async fn expansion_numeric_conversion_requires_explicit_detach() -> Result<()> {
    let input = Tensor::from_slice(&[1f32], &[1])?.with_grad()?;
    assert!(input.to_dtype(EXPANSIONS[0]).await.is_err());
    assert!(clumsy_tensor::no_grad(input.to_dtype(EXPANSIONS[0])).await.is_err());
    assert!(!input.detach().to_dtype(EXPANSIONS[0]).await?.requires_grad());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn caught_expansion_conversion_error_invalidates_capture() -> Result<()> {
    let input = Tensor::from_slice(&[1f32], &[1])?;
    assert!(
        clumsy_tensor::capture::with_capture(async {
            clumsy_tensor::capture::input("input", &input)?;
            assert!(input.to_dtype(EXPANSIONS[0]).await.is_err());
            Ok(input.clone())
        })
        .await
        .is_err()
    );
    Ok(())
}
#[cfg(any(feature = "cuda", feature = "hip"))]
fn images() -> Result<Vec<clumsy_tensor::Image>> {
    let path = std::env::var_os("CLUMSY_EXPANSION_IMAGES")
        .ok_or_else(|| anyhow::anyhow!("set CLUMSY_EXPANSION_IMAGES to the rebuilt DATA artifacts"))?;
    clumsy_tensor::Image::from_directory(std::path::Path::new(&path))
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt CUDA DATA image"]
async fn cuda_expansion_conversion_and_codec() -> Result<()> {
    let device = Device::Cuda(clumsy_tensor::CudaDevice::with_images(0, images()?)?);
    oracle(&device).await?;
    layouts_and_failures(&device).await?;
    component_codec(&device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt HIP DATA image"]
async fn hip_expansion_conversion_and_codec() -> Result<()> {
    let device = Device::Hip(clumsy_tensor::HipDevice::with_images(0, images()?)?);
    oracle(&device).await?;
    layouts_and_failures(&device).await?;
    component_codec(&device).await
}
