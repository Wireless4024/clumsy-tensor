use clumsy_tensor::{
    BF16,
    Conv1dConfig,
    Conv1dPadding,
    DType,
    Device,
    Result,
    Tensor,
};

async fn check(device: &Device) -> Result<()> {
    // An odd width and nonzero origins exercise partial workgroups and views.
    let c = 67;
    let taps: Vec<_> = (0..4 * c + 1).map(|i| (i % 19) as f32 / 11. - 0.7).collect();
    let weights = Tensor::from_slice_on(&taps, &[taps.len()], device)
        .await?
        .narrow(0, 1, 4 * c)?
        .reshape(&[c, 1, 4])?;
    let rounded = Tensor::from_slice(&taps[1..], &[c, 1, 4])?
        .to_dtype(DType::BF16)
        .await?;
    for n in [1, 2, 3, 4, 7, 512] {
        let data: Vec<_> = (0..(n + 1) * c)
            .map(|i| BF16::from_f32((i % 37) as f32 / 13. - 1.))
            .collect();
        let input = Tensor::from_slice_on(&data, &[1, n + 1, c], device)
            .await?
            .narrow(1, 1, n)?;
        let mut past: Option<Tensor> = None;
        for cached in [false, true] {
            // Ordinary Qwen path: explicit short-prompt zeros or the previous
            // four rows, then causal NCL convolution and the last n positions.
            let mut rows = if let Some(ref history) = past {
                history
                    .to_device(&Device::Cpu)
                    .await?
                    .transpose(1, 2)?
                    .contiguous()
                    .await?
                    .as_slice::<BF16>()?
                    .to_vec()
            } else {
                vec![BF16::from_f32(0.); 4usize.saturating_sub(n) * c]
            };
            rows.extend_from_slice(&data[c..]);
            let len = rows.len() / c;
            let source = Tensor::from_slice(&rows, &[1, len, c])?.transpose(1, 2)?;
            let expected = source
                .conv1d(
                    &rounded,
                    Conv1dConfig {
                        groups: c,
                        padding: Conv1dPadding::Causal,
                        ..Default::default()
                    },
                )
                .await?
                .narrow(2, len - n, n)?
                .transpose(1, 2)?
                .contiguous()
                .await?;
            let state = source.narrow(2, len - 4, 4)?.contiguous().await?;
            let (output, next) = input
                .try_delta_conv4(&weights, past.as_ref())
                .await?
                .expect("eligible convolution");
            for (actual, reference) in [(&output, &expected), (&next, &state)] {
                assert!(actual.layout().is_contiguous());
                assert!(actual.layout().dims().eq(reference.layout().dims()));
                let actual = actual.to_device(&Device::Cpu).await?;
                assert!(
                    actual
                        .as_slice::<BF16>()?
                        .iter()
                        .zip(reference.as_slice::<BF16>()?.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "n={n} cached={cached}"
                );
            }
            past = Some(next);
        }
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn cpu_delta_conv4() -> Result<()> {
    check(&Device::Cpu).await?;
    let input = Tensor::from_slice(&[BF16::from_f32(1.); 6], &[1, 2, 3])?;
    let weights = Tensor::from_slice(&[1f32; 12], &[3, 1, 4])?;
    assert!(input.try_delta_conv4(&weights.with_grad()?, None).await?.is_none());
    assert!(input.try_delta_conv4(&weights, Some(&input)).await?.is_none());
    assert!(
        input
            .try_delta_conv4(&weights.to_dtype(DType::BF16).await?, None)
            .await?
            .is_none()
    );
    let strided = input.transpose(1, 2)?.contiguous().await?.transpose(1, 2)?;
    assert!(strided.try_delta_conv4(&weights, None).await?.is_none());
    clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("input", &input)?;
        assert!(input.try_delta_conv4(&weights, None).await?.is_none());
        Ok(input.clone())
    })
    .await?;
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_tensor::test]
#[ignore = "requires CLUMSY_DEVICE and a current transformer image"]
async fn native_delta_conv4() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    check(&device).await
}
