//! Warm sparse packed-matmul anchors, then execute an unseen activation-row extent.
//! Select a native owner with CLUMSY_DEVICE; CLUMSY_KERNEL_IMAGES can supply images.

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_tensor::main]
async fn main() -> clumsy_tensor::Result<()> {
    use clumsy_compute::{
        DType,
        F16,
        encoding::QuantizedFormat,
    };
    use clumsy_tensor::{
        Device,
        Tensor,
        TuningLevel,
        do_tuning,
        tuning::{
            PackedRowProfile,
            suggest_refinements,
            with_packed_profile,
        },
    };

    let device = Device::from_env()?;
    let native = match &device {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => true,
        #[cfg(feature = "hip")]
        Device::Hip(_) => true,
        _ => false,
    };
    anyhow::ensure!(native, "select a CUDA or HIP device");
    const N: usize = 128;
    const K: usize = 1024;
    let format = QuantizedFormat::Q8_0;
    // Each block encodes the exactly representable weight 0.5. A real model can
    // use its existing packed weight tensor with the same profile interface.
    let mut block = vec![1u8; format.block_bytes()];
    block[..2].copy_from_slice(&F16::from_f32(0.5).to_bits().to_le_bytes());
    let bytes = block.repeat(N * K / format.block_values());
    let weights = clumsy_tensor::quantized::from_encoded_format(format, &bytes, &device)
        .await?
        .reshape(&[N, K])?
        .with_dequant_dtype(DType::F32)?
        .permute(&[1, 0])?;

    // ANCHOR: profile
    let profile = PackedRowProfile::new(1..=2048)?;
    for rows in [1, 16, 64, 2048] {
        let input = Tensor::from_slice_on(&vec![127f32; rows * K], &[rows, K], &device).await?;
        let output = do_tuning(TuningLevel::Plans, || {
            with_packed_profile(&profile, || input.matmul(&weights, None))
        })
        .await?;
        let output = output.to_device(&Device::Cpu).await?;
        assert!(
            output
                .as_slice::<f32>()?
                .iter()
                .all(|&value| value == 127. * 0.5 * K as f32)
        );
    }

    // Opt in to at most two extra experiments between measured recipe changes.
    // These are operation rows; model reports can use a different coordinate.
    for point in suggest_refinements(&profile.observations(), 2)? {
        let rows = usize::try_from(point.extent)?;
        let input = Tensor::from_slice_on(&vec![127f32; rows * K], &[rows, K], &device).await?;
        let output = do_tuning(point.level, || {
            with_packed_profile(&profile, || input.matmul(&weights, None))
        })
        .await?;
        let output = output.to_device(&Device::Cpu).await?;
        assert!(
            output
                .as_slice::<f32>()?
                .iter()
                .all(|&value| value == 127. * 0.5 * K as f32)
        );
    }

    // Default effort can use the profile at an unseen extent without timing it.
    let input = Tensor::from_slice_on(&vec![254f32; 37 * K], &[37, K], &device).await?;
    let output = with_packed_profile(&profile, || input.matmul(&weights, None)).await?;
    println!("Unseen extent selection: {:?}", profile.last_outcome());
    println!("Retained sample statistics: {:?}", profile.stats());
    for observation in profile.observations() {
        println!(
            "rows={} effort={:?} selected={:?} measured candidates={}",
            observation.extent,
            observation.searched_level,
            observation.selected,
            observation.ranked.len()
        );
    }
    // ANCHOR_END: profile
    let output = output.to_device(&Device::Cpu).await?;
    assert!(
        output
            .as_slice::<f32>()?
            .iter()
            .all(|&value| value == 254. * 0.5 * K as f32)
    );
    Ok(())
}

#[cfg(not(any(feature = "cuda", feature = "hip")))]
fn main() -> clumsy_tensor::Result<()> {
    anyhow::bail!("enable cuda or hip together with ggml to run packed_profile")
}
