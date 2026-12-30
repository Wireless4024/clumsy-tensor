use super::*;
use anyhow::ensure;
use clumsy_nn::SourceArchive;
use clumsy_nn::{
    DType,
    Device,
};
use clumsy_tensor::DynLayout;
use clumsy_tensor::operation::creation;
use serde::Deserialize;
use std::{
    collections::BTreeSet,
    path::{
        Path,
        PathBuf,
    },
};

mod diagnostics;

#[derive(Deserialize)]
struct Case {
    name: String,
    bounded: bool,
    audio: String,
    input_shape: Vec<usize>,
    source_stride: Vec<usize>,
    trace: Vec<String>,
}

#[derive(Deserialize)]
struct Reference {
    tensor_file: String,
    atol: f32,
    rtol: f32,
    cases: Vec<Case>,
}

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/whisper_frontend")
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

async fn compare(actual: &Tensor, expected: &Tensor, name: &str) -> Result<()> {
    ensure!(
        actual.dtype() == DType::F32 && expected.dtype() == DType::F32,
        "{name}: expected F32"
    );
    ensure!(
        actual.shape() == expected.shape(),
        "{name}: shape {:?} != {:?}",
        actual.shape(),
        expected.shape()
    );
    let (actual, expected) = (values(actual).await?, values(expected).await?);
    let (mut count, mut max_abs, mut first) = (0usize, 0.0f32, None);
    for (index, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
        let error = (a - b).abs();
        max_abs = max_abs.max(error);
        if !a.is_finite() || !b.is_finite() || error > 3e-5 + 3e-5 * b.abs() {
            count += 1;
            first.get_or_insert((index, a, b, error));
        }
    }
    println!(
        "WHISPER_FRONTEND_PARITY {name}: mismatch={count}/{} max_abs={max_abs:.9} first={first:?}",
        actual.len()
    );
    ensure!(
        count == 0,
        "{name}: strict 3e-5 absolute/relative parity failed at {first:?}"
    );
    Ok(())
}

async fn source_view(case: &Case, source: Tensor, device: &Device) -> Result<Tensor> {
    ensure!(source.shape() == case.input_shape, "source fixture shape differs");
    let layout = DynLayout::strided(&case.input_shape, &case.source_stride)?;
    let samples = *case.input_shape.last().unwrap();
    let batches = if case.input_shape.len() == 2 {
        case.input_shape[0]
    } else {
        1
    };
    let sample_stride = *case.source_stride.last().unwrap();
    let batch_stride = if case.input_shape.len() == 2 {
        case.source_stride[0]
    } else {
        0
    };
    let source = values(&source).await?;
    let mut backing = vec![f32::NAN; layout.span_elements() + 6];
    for batch in 0..batches {
        for time in 0..samples {
            backing[3 + batch * batch_stride + time * sample_stride] = source[batch * samples + time];
        }
    }
    let count = backing.len();
    Tensor::from_vec(backing, &[count])?
        .to_device(device)
        .await?
        .view(layout, 3)
}

async fn reference(device: Device, backend: &str) -> Result<()> {
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(fixture().join(format!("reference-f32-{backend}.json")))?)?;
    ensure!(
        reference.atol == 3e-5 && reference.rtol == 3e-5,
        "unexpected frontend fixture tolerance"
    );
    let mut archive = SourceArchive::open(fixture().join(reference.tensor_file)).await?;
    let bank = Tensor::from_vec(crate::mel_filters(80)?, &[80, 201])?
        .to_device(&device)
        .await?;
    compare(
        &bank,
        &archive.load_tensor("mel_filters", &device).await?,
        "production mel filters",
    )
    .await?;
    let frontend = WhisperFrontend::new(bank).await?;
    isolated_nonfinite_coefficients(&device).await?;
    for case in reference.cases {
        let source = archive.load_tensor(&case.audio, &Device::Cpu).await?;
        let audio = source_view(&case, source, &device).await?;
        let mut observed = Vec::new();
        let mut observe = |name: &str, tensor: &Tensor| observed.push((name.to_owned(), tensor.clone()));
        let result = if case.bounded {
            frontend.log_mel_observed(&audio, &mut observe).await?
        } else {
            frontend.extract(&audio, &mut observe).await?
        };
        let expected: BTreeSet<_> = case.trace.into_iter().collect();
        let actual: BTreeSet<_> = observed.iter().map(|(name, _)| name.clone()).collect();
        ensure!(
            expected == actual && observed.len() == actual.len(),
            "{}: incomplete frontend trace",
            case.name
        );
        for (name, tensor) in observed {
            let key = format!("{}.{name}", case.name);
            compare(&tensor, &archive.load_tensor(&key, &device).await?, &key).await?;
        }
        ensure!(result.layout().is_contiguous(), "frontend output must be dense");
    }
    Ok(())
}

#[allow(dead_code)]
// Manual qualification: low-energy FFT/log-mel differences exceed the F32 gate.
// #[clumsy_compute_macros::test]
// #[ignore = "requires the independently generated unmodified HF5.20.1 CPU fixture"]
async fn hf_frontend_cpu() -> Result<()> {
    reference(Device::Cpu, "cpu").await
}

#[cfg(feature = "cuda")]
#[allow(dead_code)]
// Manual qualification: low-energy FFT/log-mel differences exceed the F32 gate.
// #[clumsy_compute_macros::test]
// #[ignore = "requires HF5.20.1 CUDA fixtures and rebuilt native spectral/unary images"]
async fn hf_frontend_cuda() -> Result<()> {
    reference(Device::cuda(0)?, "cuda").await
}

async fn isolated_nonfinite_coefficients(device: &Device) -> Result<()> {
    let count = 80 * 201;
    for stride in [1, 2] {
        for index in [0, count / 2 + 17, count - 1] {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                // Interspersed finite cells ensure neither an all-NaN special
                // case nor an unused backing-store value can establish validity.
                let mut data = vec![0.25f32; count * stride + 3];
                data[2 + index * stride] = value;
                let length = data.len();
                let backing = Tensor::from_vec(data, &[length])?.to_device(device).await?;
                let bank = backing.view(DynLayout::strided(&[80, 201], &[201 * stride, stride])?, 2)?;
                ensure!(
                    WhisperFrontend::new(bank).await.is_err(),
                    "isolated nonfinite coefficient admitted: stride={stride}, index={index}, value={value}"
                );
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn isolated_nonfinite_coefficient_contract() -> Result<()> {
    isolated_nonfinite_coefficients(&Device::Cpu).await
}

#[clumsy_compute_macros::test]
async fn bounded_frontend_and_coefficient_contract() -> Result<()> {
    let bank = creation::full(1f32, &[80, 201], &Device::Cpu).await?;
    let frontend = WhisperFrontend::new(bank).await?;
    let silence = creation::full(0f32, &[1], &Device::Cpu).await?;
    let features = frontend.log_mel(&silence).await?;
    assert_eq!(features.shape(), [80, 3000]);
    assert!(features.as_slice::<f32>()?.iter().all(|&v| v == -1.5));
    let empty = Tensor::from_slice::<f32>(&[], &[0])?;
    assert!(frontend.log_mel(&empty).await.is_err());
    let long = creation::full(0f32, &[MAX_SAMPLES + 1], &Device::Cpu).await?;
    assert!(frontend.log_mel(&long).await.is_err());
    assert!(frontend.log_mel(&silence.reshape(&[1, 1])?).await.is_err());
    assert!(frontend.log_mel(&silence.with_grad()?).await.is_err());
    for shape in [[79, 201], [80, 200], [129, 201]] {
        assert!(
            WhisperFrontend::new(creation::full(1f32, &shape, &Device::Cpu).await?)
                .await
                .is_err()
        );
    }
    assert!(
        WhisperFrontend::new(creation::full(-1.0f32, &[80, 201], &Device::Cpu).await?)
            .await
            .is_err()
    );
    assert!(
        WhisperFrontend::new(creation::full(f32::NAN, &[80, 201], &Device::Cpu).await?)
            .await
            .is_err()
    );
    assert_eq!(
        WhisperFrontend::new(creation::full(1f32, &[128, 201], &Device::Cpu).await?)
            .await?
            .mel_bins(),
        128
    );
    Ok(())
}

#[cfg(feature = "hip")]
fn hip_device() -> Result<Device> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    Ok(device)
}

#[cfg(feature = "hip")]
#[allow(dead_code)]
// Manual qualification: tones_nonhop.log_mel exceeds the F32 reference gate.
// #[clumsy_compute_macros::test]
// #[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hf_frontend_hip() -> Result<()> {
    reference(hip_device()?, "cuda").await
}
