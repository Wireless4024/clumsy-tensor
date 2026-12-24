use super::super::{
    History,
    conv,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    BF16,
    Conv1dConfig,
    Conv1dPadding,
    DType,
    Device,
    Result,
    Tensor,
};

pub(super) async fn check(device: &Device) -> Result<()> {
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
            let expected = spatial::conv1d(
                &source,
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
            let (output, next) = conv(&input, &weights, past.as_ref(), History::Last).await?;
            for (actual, reference) in [(&output, &expected), (&next, &state)] {
                assert!(actual.device().same_device(&device.as_ref()));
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
    let tracked = weights.with_grad()?;
    let (output, next) = conv(&input, &tracked, None, History::Last).await?;
    assert!(
        backward(&output, None, BackwardMode::Detached)
            .await?
            .get(&tracked)?
            .is_some()
    );
    assert!(conv(&input, &weights, Some(&input), History::Last).await.is_err());
    let strided = input.transpose(1, 2)?.contiguous().await?.transpose(1, 2)?;
    let rounded = weights.to_dtype(DType::BF16).await?;
    for (x, w) in [(&strided, &weights), (&input, &rounded)] {
        let (actual, state) = conv(x, w, None, History::Last).await?;
        assert_eq!(to_le_bytes(&actual).await?, to_le_bytes(&output).await?);
        assert_eq!(to_le_bytes(&state).await?, to_le_bytes(&next).await?);
    }
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("input", &input)?;
        Ok(conv(&input, &weights, None, History::Last).await?.0)
    })
    .await;
    assert!(captured.is_err(), "ordinary convolution rejects capture");
    Ok(())
}

#[clumsy_tensor::test]
async fn every_prefix_has_the_same_window_as_a_separate_call() -> Result<()> {
    let input = Tensor::from_slice(&[4f32, 5., 6., 7.], &[1, 4, 1])?;
    let weight = Tensor::from_slice(&[1f32, 2., 3.], &[1, 1, 3])?;
    let past = Tensor::from_slice(&[1f32, 2., 3.], &[1, 1, 3])?;
    let (out, history) = conv(&input, &weight, Some(&past), History::All).await?;
    assert_eq!(out.as_slice::<f32>()?, &[20., 26., 32., 38.]);
    for n in 1..=4 {
        let (_, next) = conv(&input.narrow(1, 0, n)?, &weight, Some(&past), History::Last).await?;
        assert_eq!(to_le_bytes(&next).await?, to_le_bytes(&history.narrow(2, n, 3)?).await?);
    }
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
