use clumsy_tensor::operation::creation;
use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Tensor,
    spectral::{
        self,
        PadMode,
        RfftPlan,
        StftConfig,
    },
};

#[clumsy_compute_macros::test]
async fn empty_complex_geometry_does_not_overflow() -> Result<()> {
    let input = Tensor::from_slice::<f32>(&[], &[usize::MAX, 2, 0, 2])?;
    let magnitude = spectral::magnitude(&input).await?;
    let power = spectral::power(&input).await?;
    for result in [magnitude, power] {
        assert_eq!(result.shape(), [usize::MAX, 2, 0]);
        assert_eq!(result.numel(), 0);
    }
    Ok(())
}

async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<f32>()?
        .to_vec())
}

fn close(actual: &[f32], expected: &[f64], name: &str) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(a) - b).abs() <= 3e-5 + 3e-5 * b.abs(),
            "{name} [{i}]: {a} vs {b}"
        );
    }
}

fn dft(frame: &[f32]) -> Vec<f64> {
    (0..=frame.len() / 2)
        .flat_map(|frequency| {
            let mut sum = [0.0; 2];
            for (time, &value) in frame.iter().enumerate() {
                let angle = -std::f64::consts::TAU * frequency as f64 * time as f64 / frame.len() as f64;
                sum[0] += f64::from(value) * angle.cos();
                sum[1] += f64::from(value) * angle.sin();
            }
            sum
        })
        .collect()
}

async fn contract(device: &Device) -> Result<()> {
    let n = 400;
    let plan = RfftPlan::new(n, device).await?;
    let signal = (0..n)
        .map(|i| ((i * 43 % 101) as f32 - 50.0) / 200.0)
        .collect::<Vec<_>>();
    let input = Tensor::from_slice_on(&signal, &[n], device).await?;
    let result = plan.rfft(&input).await?;
    assert!(result.device().same_device(&device.as_ref()));
    assert_eq!(result.shape(), [201, 2]);
    close(&values(&result).await?, &dft(&signal), "rfft");
    let mut backing = vec![f32::NAN; 2 * n + 7];
    for (index, &sample) in signal.iter().enumerate() {
        backing[3 + index * 2] = sample;
    }
    let backing = Tensor::from_vec(backing, &[2 * n + 7])?.to_device(device).await?;
    let strided = backing.view(DynLayout::strided(&[n], &[2])?, 3)?;
    assert_eq!(values(&plan.rfft(&strided).await?).await?, values(&result).await?);

    // Materialize reflection independently, then compare each F64 DFT frame.
    let length = 641;
    let mut audio = vec![0.0f32; length];
    for (at, value) in [(0, 0.75), (159, -0.5), (199, 0.3), (200, -0.125), (640, 0.625)] {
        audio[at] = value;
    }
    let window = spectral::hann_window(n, true, device).await?;
    let window_values = values(&window).await?;
    assert_eq!(window_values[0], 0.0);
    assert!(
        window_values[n - 1] > 0.0,
        "periodic Hann does not duplicate its first endpoint"
    );
    let audio_tensor = Tensor::from_slice_on(&audio, &[length], device).await?;
    let config = StftConfig {
        hop_length: 160,
        center: true,
        pad_mode: PadMode::Reflect,
    };
    let stft = plan.stft(&audio_tensor, &window, config).await?;
    assert!(stft.device().same_device(&device.as_ref()));
    let frames = length / 160 + 1;
    assert_eq!(stft.shape(), [201, frames, 2]);
    let padded = audio[1..=200]
        .iter()
        .rev()
        .chain(&audio)
        .chain(audio[length - 201..length - 1].iter().rev())
        .copied()
        .collect::<Vec<_>>();
    let mut expected = vec![0.0f64; 201 * frames * 2];
    for frame in 0..frames {
        let frame_values = padded[frame * 160..frame * 160 + n]
            .iter()
            .zip(&window_values)
            .map(|(&sample, &window)| sample * window)
            .collect::<Vec<_>>();
        for (frequency, pair) in dft(&frame_values).as_chunks::<2>().0.iter().enumerate() {
            expected[(frequency * frames + frame) * 2..(frequency * frames + frame) * 2 + 2].copy_from_slice(pair);
        }
    }
    close(&values(&stft).await?, &expected, "centered reflection");
    let retained = stft.narrow(1, 0, frames - 1)?;
    let power = spectral::power(&retained).await?;
    let magnitude = spectral::magnitude(&retained).await?;
    assert!(power.device().same_device(&device.as_ref()));
    assert!(magnitude.device().same_device(&device.as_ref()));
    assert_eq!(power.shape(), [201, frames - 1]);
    assert!(power.layout().is_contiguous());
    assert_eq!(values(&power).await?, values(&magnitude.sqr().await?).await?);

    let empty = Tensor::from_slice_on::<f32>(&[], &[0, n], device).await?;
    assert_eq!(plan.rfft(&empty).await?.shape(), [0, 201, 2]);
    assert!(
        plan.stft(
            &input,
            &window,
            StftConfig {
                hop_length: 0,
                ..config
            }
        )
        .await
        .is_err()
    );
    let short = creation::full(0f32, &[200], device).await?;
    assert!(plan.stft(&short, &window, config).await.is_err());
    assert!(plan.rfft(&short).await.is_err());
    assert!(plan.rfft(&input.with_grad()?).await.is_err());
    assert!(plan.stft(&input, &window.with_grad()?, config).await.is_err());
    assert!(spectral::power(&result.with_grad()?).await.is_err());
    assert!(
        clumsy_tensor::capture::with_capture(async { plan.rfft(&input).await })
            .await
            .is_err()
    );

    let logarithms = Tensor::from_slice_on(&[1e-10f32, 0.001, 1.0, 10.0, 100.0], &[5], device).await?;
    close(
        &values(&logarithms.log10().await?).await?,
        &[-10.0, -3.0, 0.0, 1.0, 2.0],
        "F32 log10",
    );
    assert!(logarithms.with_grad()?.log10().await.is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_spectral_contract() -> Result<()> {
    contract(&Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt CUDA NN and unary images"]
async fn cuda_spectral_contract() -> Result<()> {
    contract(&Device::cuda(0)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt HIP NN and unary images"]
async fn hip_spectral_contract() -> Result<()> {
    contract(&clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?).await
}

#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "requires WGPU with shader Float64 and the NN, data and unary shaders"]
async fn wgpu_spectral_contract() -> Result<()> {
    let device = Device::from_env()?;
    clumsy_tensor::transfer::set_auto_transfer(false);
    anyhow::ensure!(matches!(&device, Device::Dynamic(d) if d.erased().backend().name() == "wgpu"));
    contract(&device).await
}

#[clumsy_compute_macros::test]
async fn unsupported_lengths_and_nonfinite_logarithm_domain() -> Result<()> {
    for n in [0, 1, 3, 399, 401, 1025] {
        assert!(RfftPlan::new(n, &Device::Cpu).await.is_err());
    }
    let input = Tensor::from_slice(&[0.0f32, -1.0, f32::INFINITY, f32::NAN], &[4])?;
    let output = input.log10().await?;
    let output = output.as_slice::<f32>()?;
    assert_eq!(output[0], f32::NEG_INFINITY);
    assert!(output[1].is_nan());
    assert_eq!(output[2], f32::INFINITY);
    assert!(output[3].is_nan());
    Ok(())
}
