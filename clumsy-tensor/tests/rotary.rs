use clumsy_compute::{
    BF16,
    memory::Global,
};
use clumsy_kernels::nn::rotary::{
    Rotary64Args,
    clumsy_rotary64_head256_bf16,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::shape;
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
    operation::rotary_split_half,
};

fn input(heads: usize) -> Vec<BF16> {
    let mut seed = 123u32;
    (0..heads * 256)
        .map(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            match i % 256 {
                0 | 32 => BF16::from_bits(0x8000),
                1 => BF16::from_bits(1),
                65 => BF16::from_bits(0xff89), // Payload bits in the unrotated suffix.
                _ => BF16::from_f32((seed as i32) as f32 / 2147483648.),
            }
        })
        .collect()
}

async fn eager(x: &Tensor, c: &Tensor, s: &Tensor) -> Result<Tensor> {
    let l = x.narrow(2, 0, 32)?;
    let r = x.narrow(2, 32, 32)?;
    let a = l.mul(c).await?.add(&r.neg().await?.mul(s).await?).await?;
    let b = r.mul(c).await?.add(&l.mul(s).await?).await?;
    shape::cat(&[&a, &b, &x.narrow(2, 64, 192)?], 2).await
}

async fn check(device: Device) -> Result<()> {
    let angles: Vec<_> = (0..33).map(|i| i as f32 * 0.37).collect();
    let cos: Vec<_> = angles.iter().map(|v| BF16::from_f32(v.cos())).collect();
    let sin: Vec<_> = angles.iter().map(|v| BF16::from_f32(v.sin())).collect();
    let c = Tensor::from_slice_on(&cos, &[1, 1, 33], &device)
        .await?
        .narrow(2, 1, 32)?;
    let s = Tensor::from_slice_on(&sin, &[1, 1, 33], &device)
        .await?
        .narrow(2, 1, 32)?;
    for heads in [3, 4, 16] {
        let values = input(heads + 1);
        let x = Tensor::from_slice_on(&values, &[1, heads + 1, 256], &device)
            .await?
            .narrow(1, 1, heads)?;
        let expected = to_le_bytes(&eager(&x, &c, &s).await?).await?;
        for cached in [false, true] {
            let y = rotary_split_half(&x, &c, &s, cached).await?;
            assert!(y.layout().is_contiguous() && y.layout().dims().eq([1, heads, 256]));
            assert_eq!(to_le_bytes(&y).await?, expected);
        }
        if matches!(device, Device::Cpu) {
            let mut y = vec![BF16::ZERO; heads * 256];
            // SAFETY: subranges at the specified origins cover all initialized
            // operands, and y exclusively owns space for every output.
            unsafe {
                clumsy_rotary64_head256_bf16::TYPED.dispatch(Rotary64Args {
                    input: Global::new(values[256..].as_ptr()),
                    cos: Global::new(cos[1..].as_ptr()),
                    sin: Global::new(sin[1..].as_ptr()),
                    output: Global::new_mut(y.as_mut_ptr()),
                    heads: heads as u32,
                });
            }
            assert!(y.iter().flat_map(|v| v.to_bits().to_le_bytes()).eq(expected));
        }
        let narrow = x.narrow(2, 0, 128)?;
        assert_eq!(rotary_split_half(&narrow, &c, &s, true).await?.shape(), narrow.shape());
        assert!(rotary_split_half(&x.narrow(2, 0, 63)?, &c, &s, true).await.is_err());
        assert!(rotary_split_half(&x, &c, &s.narrow(2, 0, 31)?, true).await.is_err());
        let strided = x.reshape(&[1, 256, heads])?.permute(&[0, 2, 1])?;
        assert_eq!(
            to_le_bytes(&rotary_split_half(&strided, &c, &s, true).await?).await?,
            to_le_bytes(&eager(&strided, &c, &s).await?).await?
        );
        let captured = clumsy_tensor::capture::with_capture(async {
            clumsy_tensor::capture::input("x", &x)?;
            rotary_split_half(&x, &c, &s, true).await
        })
        .await;
        assert!(captured.is_err(), "narrow rejects capture");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn host_entry_and_split_half_match_eager_bf16() -> Result<()> {
    check(Device::Cpu).await
}

#[clumsy_compute_macros::test]
async fn prompt_rotates_each_row_with_its_own_factors() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[2, 1, 3])?;
    let c = Tensor::from_slice(&[1f32, 0.], &[2, 1, 1])?;
    let s = Tensor::from_slice(&[0f32, 1.], &[2, 1, 1])?;
    let output = rotary_split_half(&x, &c, &s, false).await?;
    assert_eq!(output.as_slice::<f32>()?, &[1., 2., 3., -5., 4., 6.]);
    let full = rotary_split_half(&x.narrow(2, 0, 2)?, &c, &s, false).await?;
    assert_eq!(full.as_slice::<f32>()?, &[1., 2., -5., 4.]);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_DEVICE and CLUMSY_KERNEL_IMAGES with the fused NN entry"]
async fn native_cached_rotary_matches_eager() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    check(device).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_DEVICE and CLUMSY_KERNEL_IMAGES with an NN image omitting the fused entry"]
async fn native_cached_rotary_uses_eager_for_missing_entry() -> Result<()> {
    let device = Device::from_env()?;
    let error = device
        .plan(
            &clumsy_kernels::NN,
            &clumsy_rotary64_head256_bf16::TYPED,
            &Rotary64Args {
                input: Global::new(core::ptr::null()),
                cos: Global::new(core::ptr::null()),
                sin: Global::new(core::ptr::null()),
                output: Global::new_mut(core::ptr::null_mut()),
                heads: 3,
            },
            &(),
        )
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<clumsy_kernels::SymbolError>(),
        Some(clumsy_kernels::SymbolError::Missing { .. })
    ));
    check(device).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_DEVICE and CLUMSY_KERNEL_IMAGES with an NN image for that device"]
async fn native_cached_rotary_rejects_invalid_image() -> Result<()> {
    let selector = std::env::var("CLUMSY_DEVICE")?.parse::<clumsy_tensor::DeviceSelector>()?;
    let directory = std::env::var("CLUMSY_KERNEL_IMAGES")?;
    let mut images = clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))?;
    assert!(
        images
            .iter()
            .any(|image| image.module().as_ref() == clumsy_kernels::NN.name())
    );
    for image in &mut images {
        if image.module().as_ref() == clumsy_kernels::NN.name() {
            let (clumsy_kernels::Image::Raw { bytes, .. } | clumsy_kernels::Image::Archive { bytes, .. }) = image;
            *bytes = b"not an ELF image".as_slice().into();
        }
    }
    for error in nn_image_errors(selector.open_with_images(images)?).await? {
        let diagnostic = format!("{error:#}");
        assert!(
            !error.is::<clumsy_kernels::MissingImage>() && diagnostic.contains("nn") && diagnostic.contains("ELF"),
            "{diagnostic}"
        );
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "set a native CLUMSY_DEVICE and build without embedded NN images"]
async fn native_cached_rotary_rejects_missing_module() -> Result<()> {
    let selector = std::env::var("CLUMSY_DEVICE")?.parse::<clumsy_tensor::DeviceSelector>()?;
    let device = selector.open_with_images(Vec::new())?;
    assert!(!matches!(device, Device::Cpu));
    for error in nn_image_errors(device).await? {
        assert_eq!(
            error.downcast_ref::<clumsy_kernels::MissingImage>().map(|e| e.0),
            Some(clumsy_kernels::NN.name()),
            "{error:#}"
        );
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn nn_image_errors(device: Device) -> Result<[clumsy_tensor::Error; 2]> {
    let x = Tensor::from_slice_on(&input(4), &[1, 4, 256], &device).await?;
    let table = Tensor::from_slice_on(&[BF16::ZERO; 32], &[1, 1, 32], &device).await?;
    Ok([
        rotary_split_half(&x, &table, &table, true)
            .await
            .expect_err("no usable NN image"),
        rotary_split_half(&x.with_grad()?, &table, &table, true)
            .await
            .expect_err("no usable NN image for tracked input"),
    ])
}
