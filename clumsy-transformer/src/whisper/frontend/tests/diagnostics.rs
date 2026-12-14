//! Complete failure diagnostics, separate from the strict reference tests.
//! The second run substitutes only the saved donor window. Neither run changes
//! production coefficients, transform arithmetic, clipping or parity thresholds.
use super::*;
use serde::Serialize;

type SavedTensors = Vec<(String, Vec<usize>, Vec<u8>)>;

#[derive(Serialize)]
struct StageDifference {
    key: String,
    shape: Vec<usize>,
    elements: usize,
    mismatches: usize,
    max_abs: f32,
    first: Option<(usize, f32, f32, f32)>,
}

#[derive(Serialize)]
struct DiagnosticRun {
    variant: &'static str,
    tensor_file: String,
    strict_mismatch_elements: usize,
    strict_mismatch_stages: usize,
    stages: Vec<StageDifference>,
}

#[derive(Serialize)]
struct DiagnosticReport<'a> {
    backend: &'a str,
    atol: f32,
    rtol: f32,
    experiment: &'static str,
    runs: Vec<DiagnosticRun>,
}

fn retain(saved: &mut SavedTensors, key: String, shape: Vec<usize>, values: &[f32]) {
    let bytes = values.iter().flat_map(|value| value.to_le_bytes()).collect();
    saved.push((key, shape, bytes));
}

fn save_tensors(path: &Path, saved: &SavedTensors) -> Result<()> {
    let views = saved
        .iter()
        .map(|(name, shape, bytes)| {
            Ok((
                name.as_str(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    safetensors::serialize_to_file(views, None, path)?;
    Ok(())
}

async fn record_difference(
    actual: &Tensor,
    expected: &Tensor,
    key: String,
    saved: &mut SavedTensors,
) -> Result<StageDifference> {
    ensure!(
        actual.dtype() == DType::F32 && expected.dtype() == DType::F32,
        "{key}: diagnostic requires F32"
    );
    ensure!(
        actual.shape() == expected.shape(),
        "{key}: shape {:?} != {:?}",
        actual.shape(),
        expected.shape()
    );
    let shape = actual.shape().to_vec();
    let (actual, expected) = (values(actual).await?, values(expected).await?);
    retain(saved, key.clone(), shape.clone(), &actual);
    let (mut mismatches, mut max_abs, mut first) = (0usize, 0.0f32, None);
    for (index, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
        let error = (a - b).abs();
        max_abs = max_abs.max(error);
        // Keep the exact expression used by compare(), including nonfinite
        // rejection. Diagnostics continue to collect evidence after failure.
        if !a.is_finite() || !b.is_finite() || error > 3e-5 + 3e-5 * b.abs() {
            mismatches += 1;
            first.get_or_insert((index, a, b, error));
        }
    }
    Ok(StageDifference {
        key,
        shape,
        elements: actual.len(),
        mismatches,
        max_abs,
        first,
    })
}

async fn diagnose(device: Device, backend: &str) -> Result<()> {
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(fixture().join(format!("reference-f32-{backend}.json")))?)?;
    ensure!(
        reference.atol == 3e-5 && reference.rtol == 3e-5,
        "unexpected frontend fixture tolerance"
    );
    let mut archive = SourceArchive::open(fixture().join(reference.tensor_file)).await?;
    let bank = Tensor::from_vec(crate::whisper::mel_filters(80)?, &[80, 201])?
        .to_device(&device)
        .await?;
    let mut frontend = WhisperFrontend::new(bank).await?;
    let production_window = frontend.core.window.clone();
    let output = Path::new(env!("CARGO_MANIFEST_DIR")).join("../.agents/scratchpad/whisper-a1/frontend-diagnostics");
    std::fs::create_dir_all(&output)?;
    let mut runs = Vec::new();
    for variant in ["production_window", "reference_window"] {
        let mut saved = Vec::new();
        let mut stages = Vec::new();
        stages.push(
            record_difference(
                &frontend.core.mel_filters,
                &archive.load_tensor("mel_filters", &device).await?,
                "mel_filters".to_owned(),
                &mut saved,
            )
            .await?,
        );
        for case in &reference.cases {
            // This private-field substitution is confined to the diagnostic
            // module. The plan, coefficients and production frontend are the
            // same object in both runs; only its Hann input changes.
            frontend.core.window = if variant == "reference_window" {
                archive.load_tensor(&format!("{}.window", case.name), &device).await?
            } else {
                production_window.clone()
            };
            ensure!(
                frontend.core.window.dtype() == DType::F32 && frontend.core.window.shape() == [N_FFT],
                "invalid diagnostic window"
            );
            let source = archive.load_tensor(&case.audio, &Device::Cpu).await?;
            let audio = source_view(case, source, &device).await?;
            retain(
                &mut saved,
                case.audio.clone(),
                audio.shape().to_vec(),
                &values(&audio).await?,
            );
            let mut observed = Vec::new();
            let mut observe = |name: &str, tensor: &Tensor| observed.push((name.to_owned(), tensor.clone()));
            let result = if case.bounded {
                frontend.log_mel_observed(&audio, &mut observe).await?
            } else {
                frontend.extract(&audio, &mut observe).await?
            };
            let expected: BTreeSet<_> = case.trace.iter().cloned().collect();
            let actual: BTreeSet<_> = observed.iter().map(|(name, _)| name.clone()).collect();
            ensure!(
                expected == actual && observed.len() == actual.len(),
                "{}: incomplete diagnostic frontend trace",
                case.name
            );
            for (name, tensor) in observed {
                let key = format!("{}.{name}", case.name);
                let stage =
                    record_difference(&tensor, &archive.load_tensor(&key, &device).await?, key, &mut saved).await?;
                println!(
                    "WHISPER_FRONTEND_DIAGNOSTIC {backend}/{variant}/{}: mismatch={}/{} max_abs={:.9} first={:?}",
                    stage.key, stage.mismatches, stage.elements, stage.max_abs, stage.first
                );
                stages.push(stage);
            }
            ensure!(result.layout().is_contiguous(), "frontend output must be dense");
        }
        let tensor_file = format!("native-f32-{backend}-{variant}.safetensors");
        save_tensors(&output.join(&tensor_file), &saved)?;
        runs.push(DiagnosticRun {
            variant,
            tensor_file,
            strict_mismatch_elements: stages.iter().map(|stage| stage.mismatches).sum(),
            strict_mismatch_stages: stages.iter().filter(|stage| stage.mismatches != 0).count(),
            stages,
        });
    }
    let strict_mismatches: usize = runs.iter().map(|run| run.strict_mismatch_elements).sum();
    let report = DiagnosticReport {
        backend,
        atol: 3e-5,
        rtol: 3e-5,
        experiment: "production frontend versus the same frontend with only the saved donor Hann substituted",
        runs,
    };
    let report_path = output.join(format!("native-f32-{backend}-diagnostics.json"));
    std::fs::write(&report_path, serde_json::to_vec_pretty(&report)?)?;
    println!(
        "WHISPER_FRONTEND_DIAGNOSTIC saved={} strict_mismatch_elements={strict_mismatches}",
        report_path.display()
    );
    ensure!(
        strict_mismatches == 0,
        "frontend diagnostic recorded {strict_mismatches} strict mismatches; evidence saved to {}",
        report_path.display()
    );
    Ok(())
}

#[allow(dead_code)]
// Manual qualification: this diagnostic records FFT/log-mel differences and then
// enforces zero F32 mismatches; saving the report does not make the check pass.
// #[clumsy_compute_macros::test]
// #[ignore = "writes all native stages and diagnoses unchanged strict CPU parity failures"]
async fn hf_frontend_cpu_diagnostics() -> Result<()> {
    diagnose(Device::Cpu, "cpu").await
}

#[cfg(feature = "cuda")]
#[allow(dead_code)]
// Manual qualification: this diagnostic records FFT/log-mel differences and then
// enforces zero F32 mismatches; saving the report does not make the check pass.
// #[clumsy_compute_macros::test]
// #[ignore = "requires CUDA fixtures and rebuilt images; writes complete strict parity diagnostics"]
async fn hf_frontend_cuda_diagnostics() -> Result<()> {
    diagnose(Device::cuda(0)?, "cuda").await
}
