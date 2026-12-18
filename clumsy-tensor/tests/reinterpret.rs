use clumsy_compute::{
    FloatExpansion32,
    FloatExpansion64,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    StorageFormat,
    Tensor,
    TensorError,
    TensorMut,
};
use core::num::NonZeroU32;

#[test]
fn expansion_word_byte_chain_preserves_bits_and_one_owner() -> Result<()> {
    let bits = [0x3f80_0000u32, 0x8000_0000, 0x7fc0_1234, 0xff80_0000];
    let input = Tensor::from_slice(&bits.map(f32::from_bits), &[4])?;
    let pointer = input.as_slice::<f32>()?.as_ptr().cast::<u8>();
    let expansion = input.reinterpret(DType::FloatExpansion32 {
        limbs: NonZeroU32::new(4).unwrap(),
    })?;
    assert!(expansion.layout().dims().eq([1]));
    assert_eq!(
        expansion.as_slice::<FloatExpansion32<4>>()?[0].limbs.map(f32::to_bits),
        bits
    );
    let words = expansion.reinterpret(DType::U64)?;
    assert!(words.layout().dims().eq([2]));
    let bytes = words.reinterpret(DType::U8)?;
    assert!(bytes.layout().dims().eq([16]));
    for view in [&expansion, &words, &bytes] {
        assert!(view.shares_storage(&input));
    }
    assert_eq!(bytes.as_slice::<u8>()?.as_ptr(), pointer);
    assert_eq!(bytes.as_slice::<u8>()?, bits.map(u32::to_ne_bytes).as_flattened());
    assert_eq!(bytes.reinterpret(DType::U32)?.as_slice::<u32>()?, bits);
    assert_eq!(words.format(), StorageFormat::Dense(DType::U64));
    assert_eq!(words.storage().format(), StorageFormat::Dense(DType::F32));
    drop((input, expansion, words));
    assert_eq!(
        bytes
            .reinterpret(DType::F32)?
            .as_slice::<f32>()?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        bits
    );
    Ok(())
}

#[test]
fn double_quad_and_generic_expansion_views_do_not_round_components() -> Result<()> {
    let f32s = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6., 7., 8.], &[2, 4])?;
    let double = f32s.reinterpret(DType::FloatExpansion32 {
        limbs: NonZeroU32::new(2).unwrap(),
    })?;
    assert!(double.layout().dims().eq([2, 2]));
    assert_eq!(double.get::<FloatExpansion32<2>>(&[1, 0])?.limbs, [5., 6.]);
    let quad = f32s.reinterpret_with_shape(
        DType::FloatExpansion32 {
            limbs: NonZeroU32::new(4).unwrap(),
        },
        &[2],
    )?;
    let components = quad.reinterpret_with_shape(DType::F32, &[2, 4])?;
    assert_eq!(components.as_slice::<f32>()?, f32s.as_slice::<f32>()?);
    let f64s = Tensor::from_slice(&[1f64, 2., 3., 4.], &[4])?;
    let double = f64s.reinterpret(DType::FloatExpansion64 {
        limbs: NonZeroU32::new(2).unwrap(),
    })?;
    assert_eq!(double.as_slice::<FloatExpansion64<2>>()?[1].limbs, [3., 4.]);
    let scalar = f64s.reinterpret_with_shape(
        DType::FloatExpansion64 {
            limbs: NonZeroU32::new(4).unwrap(),
        },
        &[],
    )?;
    assert_eq!(scalar.get::<FloatExpansion64<4>>(&[])?.limbs, [1., 2., 3., 4.]);
    assert!(scalar.reinterpret(DType::U64)?.layout().dims().eq([4]));
    let triple = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[6])?.reinterpret(DType::FloatExpansion32 {
        limbs: NonZeroU32::new(3).unwrap(),
    })?;
    assert_eq!(triple.as_slice::<FloatExpansion32<3>>()?[1].limbs, [4., 5., 6.]);
    assert!(triple.reinterpret(DType::U64)?.layout().dims().eq([3]));
    Ok(())
}

#[test]
fn shape_offset_and_representation_failures_are_checked() -> Result<()> {
    let bytes = Tensor::from_slice(&[0u8; 7], &[7])?;
    let error = bytes.reinterpret(DType::F32).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<TensorError>(),
        Some(TensorError::Reinterpret { .. })
    ));
    assert!(error.to_string().contains("last-axis byte extent"));
    assert!(Tensor::from_slice(&[0u8; 6], &[2, 3])?.reinterpret(DType::U16).is_err());
    assert!(bytes.reinterpret_with_shape(DType::F32, &[1]).is_err());
    let offset = bytes.view(DynLayout::contiguous(&[4])?, 1)?;
    assert!(
        offset
            .reinterpret(DType::F32)
            .unwrap_err()
            .to_string()
            .contains("byte offset")
    );
    for dtype in [
        DType::F4E2M1FN,
        DType::BigInteger { limbs: NonZeroU32::MIN },
        DType::BigDecimal { limbs: NonZeroU32::MIN },
    ] {
        assert!(
            bytes.reinterpret(dtype).is_err(),
            "unreviewed/invalid {dtype:?} must fail"
        );
    }
    let short = bytes.view(DynLayout::contiguous(&[4])?, 0)?.reinterpret(DType::F32)?;
    assert_eq!(short.as_slice::<f32>()?, [0.]);
    assert_eq!(short.get::<f32>(&[0])?, 0.);
    assert_eq!(
        short.storage().num_bytes(),
        7,
        "a partial backing tail is not a typed element"
    );
    assert!(short.view(DynLayout::contiguous(&[2])?, 0).is_err());
    let larger = Tensor::from_slice(&[0u64; 2], &[2])?.reinterpret(DType::U8)?;
    assert!(larger.reshape(&[4, 4])?.permute(&[1, 0])?.get::<u8>(&[3, 3]).is_ok());
    assert!(larger.view(DynLayout::contiguous(&[1])?, 16).is_err());
    let empty = Tensor::from_slice::<f64>(&[], &[0, usize::MAX])?;
    assert!(
        empty.reinterpret(DType::U8).is_err(),
        "unused axes still need representable bitcast dimensions"
    );
    Ok(())
}

#[test]
fn scalar_empty_and_equal_width_strided_views_have_predictable_shapes() -> Result<()> {
    let scalar = Tensor::from_slice(&[0x3f80_0000u32], &[])?;
    assert_eq!(scalar.reinterpret(DType::F32)?.get::<f32>(&[])?, 1.);
    assert!(scalar.reinterpret(DType::U8)?.layout().dims().eq([4]));
    let empty = Tensor::from_boxed_slice(Vec::<u8>::new().into_boxed_slice(), &[2, 0])?;
    let empty = empty.reinterpret(DType::F64)?;
    assert!(empty.layout().dims().eq([2, 0]));
    assert!(empty.as_slice::<f64>()?.is_empty());
    assert!(Tensor::from_slice::<u8>(&[], &[0, 7])?.reinterpret(DType::F32).is_err());
    let input = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.].map(f32::to_bits), &[2, 3])?;
    let strided = input.permute(&[1, 0])?.reinterpret(DType::F32)?;
    assert_eq!(strided.get::<f32>(&[2, 1])?, 6.);
    assert!(strided.layout().strides().eq([1, 3]));
    assert!(strided.reinterpret(DType::U8).is_err());
    assert!(strided.reinterpret_with_shape(DType::U32, &[6]).is_err());
    assert_eq!(format!("{:?}", scalar.reinterpret(DType::F32)?), "Tensor[1; f32]");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn numeric_operations_use_the_view_dtype_and_origin() -> Result<()> {
    let bits = Tensor::from_slice(&[0x3f80_0000u32], &[1])?;
    assert_eq!(bits.to_dtype(DType::F32).await?.as_slice::<f32>()?, [1065353216.]);
    assert_eq!(bits.reinterpret(DType::F32)?.as_slice::<f32>()?, [1.]);
    let input = Tensor::from_slice(&[99f32, 1., 2., 3., 4., 5., 6.].map(f32::to_bits), &[7])?
        .view(DynLayout::contiguous(&[2, 3])?, 1)?
        .reinterpret(DType::F32)?;
    assert_eq!(input.start_offset(), 1);
    let transposed = input.permute(&[1, 0])?;
    assert_eq!(transposed.copy().await?.as_slice::<f32>()?, [1., 4., 2., 5., 3., 6.]);
    assert_eq!(
        transposed.to_dtype(DType::F64).await?.as_slice::<f64>()?,
        [1., 4., 2., 5., 3., 6.]
    );
    assert_eq!(input.add(&input).await?.as_slice::<f32>()?, [2., 4., 6., 8., 10., 12.]);
    assert_eq!(
        input.apply(|v: f32| v + 1.).await?.as_slice::<f32>()?,
        [2., 3., 4., 5., 6., 7.]
    );
    let output = clumsy_tensor::operation::invoke(
        clumsy_tensor::operation::pointwise::Binary::<f32, _>::new(clumsy_compute::ops::Add),
        &[transposed.clone(), transposed.clone()],
    )
    .await?;
    assert_eq!(output.as_slice::<f32>()?, [2., 8., 4., 10., 6., 12.]);
    assert!(format!("{transposed}").contains("f32"));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn reinterpret_reads_share_mutation_exclusion_and_pool_ownership() -> Result<()> {
    let mut original = TensorMut::from_slice(&[1f32.to_bits(); 4], &[4])?;
    let view = original.reinterpret(DType::F32)?;
    let guard = view.as_slice::<f32>()?;
    assert_eq!(
        original
            .fill(2f32.to_bits())
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::StorageBorrow)
    );
    drop(guard);
    original.fill(2f32.to_bits()).await?;
    assert_eq!(view.as_slice::<f32>()?, [2.; 4]);
    let pool = clumsy_tensor::TensorPool::new(4096);
    let mut block = pool.acquire(16, Device::Cpu.as_ref())?;
    unsafe {
        block.cpu_mut()?.as_mut_ptr().write_bytes(0, 16);
    }
    let original = Tensor::from_storage(unsafe { block.into_storage::<f32>()? }, DynLayout::contiguous(&[4])?, 0)?;
    let view = original
        .reinterpret(DType::FloatExpansion32 {
            limbs: NonZeroU32::new(4).unwrap(),
        })?
        .reinterpret(DType::U8)?;
    drop(original);
    assert_eq!(pool.stats().cached_blocks, 0);
    assert_eq!(view.as_slice::<u8>()?, [0; 16]);
    drop(view);
    assert_eq!(pool.stats().cached_blocks, 1);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bitcasts_require_explicit_detach_but_new_float_leaves_can_differentiate() -> Result<()> {
    let tracked = Tensor::from_slice(&[1f32, 2.], &[2])?.with_grad()?;
    for error in [
        tracked.reinterpret(DType::U32).unwrap_err(),
        tracked.reinterpret_with_shape(DType::U32, &[2]).unwrap_err(),
        clumsy_tensor::no_grad(async { tracked.reinterpret(DType::U32) })
            .await
            .unwrap_err(),
    ] {
        assert_eq!(
            error.downcast_ref::<TensorError>(),
            Some(&TensorError::BackwardNotSupported {
                operation: "reinterpret"
            })
        );
    }
    assert!(tracked.reinterpret(DType::F32)?.requires_grad());
    let reshaped = tracked.reinterpret_with_shape(DType::F32, &[1, 2])?;
    assert_eq!(
        backward(&reshaped, None, BackwardMode::Detached)
            .await?
            .get(&tracked)?
            .unwrap()
            .as_slice::<f32>()?,
        [1., 1.]
    );
    assert!(!tracked.detach().reinterpret(DType::U32)?.requires_grad());
    let words = Tensor::from_slice(&[9f32, 1., 2., 3., 4.].map(f32::to_bits), &[5])?;
    let value = words
        .view(DynLayout::contiguous(&[2, 2])?, 1)?
        .reinterpret(DType::F32)?
        .with_grad()?;
    let input = value.permute(&[1, 0])?;
    let grad = backward(
        &input.apply(clumsy_compute::ops::UPowi(2)).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    assert_eq!(grad.get(&value)?.unwrap().as_slice::<f32>()?, [2., 4., 6., 8.]);
    let output = clumsy_tensor::operation::invoke(
        clumsy_tensor::operation::pointwise::Binary::<f32, _>::new(clumsy_compute::ops::Mul),
        &[input.clone(), input],
    )
    .await?;
    assert_eq!(
        backward(&output, None, BackwardMode::Detached)
            .await?
            .get(&value)?
            .unwrap()
            .as_slice::<f32>()?,
        [2., 4., 6., 8.]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn caught_reinterpret_rejection_still_invalidates_capture() -> Result<()> {
    let input = Tensor::from_slice(&[1f32], &[1])?;
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("input", &input)?;
        assert!(input.reinterpret(DType::U32).is_err());
        Ok(input.clone())
    })
    .await;
    assert!(captured.is_err());
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn native_views(device: &Device) -> Result<()> {
    let original = Tensor::from_slice(&[99f32, 1., 2., 3., 4.].map(f32::to_bits), &[5])?;
    let view = original
        .view(DynLayout::contiguous(&[4])?, 1)?
        .reinterpret(DType::F32)?;
    let uploaded = view.to_device(device).await?;
    assert_eq!(uploaded.dtype(), DType::F32);
    assert_eq!(uploaded.start_offset(), 1);
    assert_eq!(uploaded.storage().num_bytes(), 20);
    assert_eq!(
        uploaded.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [1., 2., 3., 4.]
    );
    let bytes = uploaded.reinterpret(DType::U8)?;
    assert!(bytes.shares_storage(&uploaded));
    assert_eq!(bytes.start_offset(), 4);
    assert_eq!(
        bytes.to_device(&Device::Cpu).await?.as_slice::<u8>()?,
        [1f32, 2., 3., 4.].map(f32::to_ne_bytes).as_flattened()
    );
    let expanded = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[4], device)
        .await?
        .reinterpret(DType::FloatExpansion32 {
            limbs: NonZeroU32::new(4).unwrap(),
        })?
        .reinterpret(DType::U64)?
        .reinterpret(DType::U8)?;
    assert_eq!(
        expanded.to_device(&Device::Cpu).await?.as_slice::<u8>()?,
        [1f32, 2., 3., 4.].map(f32::to_ne_bytes).as_flattened()
    );
    // A native ALU GEMM consumes the view dtype, changed-width origin and shape.
    let values = bytes.reinterpret(DType::F32)?.reshape(&[2, 2])?;
    assert_eq!(
        values
            .matmul(&values, None)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [7., 10., 15., 22.]
    );
    device.synchronize().await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
fn images() -> Result<Vec<clumsy_tensor::Image>> {
    let path = std::env::var_os("CLUMSY_REINTERPRET_IMAGES").ok_or_else(|| {
        anyhow::anyhow!("set CLUMSY_REINTERPRET_IMAGES to the directory containing the NN device artifacts")
    })?;
    clumsy_tensor::Image::from_directory(std::path::Path::new(&path))
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA NN artifacts in CLUMSY_REINTERPRET_IMAGES"]
async fn cuda_reinterpret_views_transfer_and_execute() -> Result<()> {
    native_views(&Device::Cuda(clumsy_tensor::CudaDevice::with_images(0, images()?)?)).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP NN artifacts in CLUMSY_REINTERPRET_IMAGES"]
async fn hip_reinterpret_views_transfer_and_execute() -> Result<()> {
    native_views(&Device::Hip(clumsy_tensor::HipDevice::with_images(0, images()?)?)).await
}
