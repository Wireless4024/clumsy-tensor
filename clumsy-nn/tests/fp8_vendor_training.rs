//! Aligned FP8 Linear training and native replay through the actual Lt adapter.
//! Select CLUMSY_DEVICE and matching CLUMSY_KERNEL_IMAGES; enable cublaslt or
//! hipblaslt. Native images include the F32 clumsy_adamw_f32 entry.
#![cfg(any(feature = "cublaslt", feature = "hipblaslt"))]

use clumsy_compute::encoding::{
    ScaledF8E4M3FN,
    ScaledF8E5M2,
};
use clumsy_gpu_driver::blaslt::Stats;
use clumsy_nn::{
    AdamW,
    AdamWConfig,
    AdamWOptions,
    DType,
    Device,
    Fp8Scale,
    Linear,
    Module,
    MomentPolicy,
    NativeGraphCapture,
    Result,
    StepSchedules,
    Tensor,
    TensorMut,
    VarBuilder,
    VarStore,
    linear_b,
    no_grad,
};
use clumsy_tensor::QuantizedFormat;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};

const SIDE: usize = 32;
const RATE: f32 = 0.03125;
const EPSILON: f32 = 0.25;

#[derive(Clone, Copy, Debug)]
enum Format {
    E4,
    #[cfg_attr(not(feature = "hipblaslt"), expect(dead_code))]
    E5,
}
impl Format {
    fn kind(self) -> QuantizedFormat {
        match self {
            Self::E4 => QuantizedFormat::ScaledF8E4M3FN,
            Self::E5 => QuantizedFormat::ScaledF8E5M2,
        }
    }
    fn maximum(self) -> f32 {
        match self {
            Self::E4 => 448.,
            Self::E5 => 57344.,
        }
    }
    fn decode(self, code: u8) -> f32 {
        let (bits, bias) = match self {
            Self::E4 => (3, 7),
            Self::E5 => (2, 15),
        };
        let exponent = (code & 127) >> bits;
        let mantissa = code & ((1 << bits) - 1);
        let value = if exponent == 0 {
            mantissa as f32 * 2f32.powi(1 - bias - bits)
        } else {
            (1. + mantissa as f32 / (1 << bits) as f32) * 2f32.powi(exponent as i32 - bias)
        };
        if code & 128 == 0 { value } else { -value }
    }
    fn encode(self, value: f32) -> u8 {
        assert!(value.is_finite());
        let last = match self {
            Self::E4 => 126,
            Self::E5 => 123,
        };
        let mut best = 0;
        let mut distance = f64::INFINITY;
        for code in 0..=last {
            let next = (self.decode(code) as f64 - value.abs() as f64).abs();
            if next < distance || (next == distance && code & 1 == 0) {
                best = code;
                distance = next;
            }
        }
        best | if value.is_sign_negative() { 128 } else { 0 }
    }
}

struct Encoded {
    scale: f32,
    bytes: Vec<u8>,
    raw: Vec<f32>,
    logical: Vec<f32>,
}
fn encoded(format: Format, source: &[f32]) -> Encoded {
    let peak = source.iter().copied().map(f32::abs).fold(0f32, f32::max);
    assert!(peak.is_finite() && peak > 0.);
    let scale = peak / format.maximum();
    let codes = source.iter().map(|&x| format.encode(x / scale)).collect::<Vec<_>>();
    let raw = codes.iter().map(|&x| format.decode(x)).collect::<Vec<_>>();
    let logical = raw.iter().map(|&x| x * scale).collect();
    let mut bytes = scale.to_le_bytes().to_vec();
    bytes.resize(16, 0);
    bytes.extend(codes);
    Encoded {
        scale,
        bytes,
        raw,
        logical,
    }
}
fn inputs(revision: usize) -> Vec<f32> {
    let factor = [1f32, 2., 0.5][revision % 3];
    (0..SIDE * SIDE)
        .map(|i| ((i * 7 + i / SIDE * 3 + revision * 5) % 31 + 1) as f32 * 0.031 * factor)
        .collect()
}
fn stats(device: &Device) -> Stats {
    match device {
        #[cfg(feature = "cublaslt")]
        Device::Cuda(device) => device.vendor_gemm_stats(),
        #[cfg(feature = "hipblaslt")]
        Device::Hip(device) => device.vendor_gemm_stats(),
        _ => panic!("FP8 vendor acceptance requires its native execution owner"),
    }
}
async fn values(value: &Tensor) -> Result<Vec<f32>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<f32>()?
        .to_vec())
}
async fn checked_encoding(source: &Tensor, format: Format, expected: &Encoded) -> Result<Tensor> {
    let value = no_grad(async {
        match format {
            Format::E4 => clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&source, Fp8Scale::AbsMax).await,
            Format::E5 => clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(&source, Fp8Scale::AbsMax).await,
        }
    })
    .await?;
    assert!(value.storage().alignment() >= 16);
    assert_eq!(value.start_offset(), 0);
    assert_eq!(value.storage().num_bytes(), 16 + SIDE * SIDE);
    // A fixed 16-byte header leaves the zero-origin payload equally aligned.
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&value).await?, expected.bytes);
    Ok(value)
}
async fn forward(device: &Device, layer: &Linear, input: &Tensor, reused: bool) -> Result<Tensor> {
    let before = stats(device);
    // Bias-free training policy performs one scaled-FP8 GEMM. Encoding is the
    // only other work inside this interval; dense GEMMs cannot inflate the count.
    let output = layer.forward_single(input).await?;
    let after = stats(device);
    assert_eq!(
        after.executions - before.executions,
        1,
        "scaled FP8 silently bypassed Lt"
    );
    if reused {
        assert!(
            after.cache_hits > before.cache_hits,
            "fresh operands did not reuse the Lt plan"
        );
        assert_eq!(after.cached_plans, before.cached_plans);
    }
    assert_eq!(output.dtype(), DType::F32);
    assert!(output.layout().dims().eq([SIDE, SIDE]));
    assert!(output.storage().alignment() >= 16);
    Ok(output)
}
fn check_forward(device: &Device, actual: &[f32], a: &Encoded, w: &Encoded) -> f32 {
    let cuda = match device {
        #[cfg(feature = "cublaslt")]
        Device::Cuda(_) => true,
        _ => false,
    };
    let mut maximum = 0f32;
    for row in 0..SIDE {
        for col in 0..SIDE {
            let mut sum = 0f64;
            let mut sum_abs = 0f64;
            for k in 0..SIDE {
                let term = a.raw[row * SIDE + k] as f64 * w.raw[col * SIDE + k] as f64;
                sum += term;
                sum_abs += term.abs();
            }
            let expected = ((sum as f32) * a.scale) * w.scale;
            let got = actual[row * SIDE + col];
            assert!(got.is_finite() && expected.is_finite());
            let error = (got - expected).abs() / expected.abs().max(1.);
            maximum = maximum.max(error);
            if cuda {
                // Same empirical K32 native budget as Tensor's FP8 acceptance;
                // it is not a hardware accuracy guarantee or a widened Lt gate.
                let budget = sum_abs / 4096.;
                let lower = (((sum - budget) as f32) * a.scale) * w.scale;
                let upper = (((sum + budget) as f32) * a.scale) * w.scale;
                assert!(
                    lower <= got && got <= upper,
                    "FP8 [{row},{col}]: {got} vs {expected}, interval [{lower},{upper}]"
                );
            } else {
                assert!(error <= 2e-5, "FP8 [{row},{col}]: {got} vs {expected}, error {error:e}");
            }
        }
    }
    maximum
}
fn close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&got, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            got.is_finite() && (got - expected).abs() <= tolerance * (1. + expected.abs()),
            "{label}[{i}]: {got} vs {expected}"
        );
    }
}
fn gradients(a: &Encoded, w: &Encoded, seed: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut dx = vec![0f32; SIDE * SIDE];
    let mut dw = vec![0f32; SIDE * SIDE];
    for row in 0..SIDE {
        for k in 0..SIDE {
            dx[row * SIDE + k] = (0..SIDE)
                .map(|col| seed[row * SIDE + col] as f64 * w.logical[col * SIDE + k] as f64)
                .sum::<f64>() as f32;
        }
    }
    for col in 0..SIDE {
        for k in 0..SIDE {
            dw[col * SIDE + k] = (0..SIDE)
                .map(|row| seed[row * SIDE + col] as f64 * a.logical[row * SIDE + k] as f64)
                .sum::<f64>() as f32;
        }
    }
    (dx, dw)
}

async fn replay(device: &Device, layer: &Linear, store: &VarStore, format: Format) -> Result<()> {
    let original = values(&store.get("proj.weight")?).await?;
    let mut input = TensorMut::from_slice_on(&inputs(0), &[SIDE, SIDE], device).await?;
    let (mut graph, output) = no_grad(async {
        drop(forward(device, layer, &input, true).await?);
        let mut frame = NativeGraphCapture::record(device)?;
        drop(forward(device, layer, &input, true).await?);
        unsafe {
            frame.begin_capture()?;
        }
        let output = forward(device, layer, &input, true).await;
        let graph = frame.finish();
        Ok::<_, anyhow::Error>((graph?, output?))
    })
    .await?;
    assert!(!output.requires_grad());
    let mut previous_scales = None;
    for revision in 1..=2 {
        let source = inputs(revision);
        let weight = original
            .iter()
            .map(|&x| x * [1f32, 1.5, 0.5][revision])
            .collect::<Vec<_>>();
        input.set_slice(&source).await?;
        store.get_mutable("proj.weight")?.set_slice(&weight).await?;
        let a = encoded(format, &source);
        let w = encoded(format, &weight);
        if let Some((left, right)) = previous_scales {
            assert_ne!(a.scale, left);
            assert_ne!(w.scale, right);
        }
        previous_scales = Some((a.scale, w.scale));
        unsafe {
            graph.launch()?;
        }
        let expected_snapshot = values(&output).await?;
        check_forward(device, &expected_snapshot, &a, &w);
        let eager = no_grad(forward(device, layer, &input, true)).await?;
        assert_eq!(
            values(&eager).await?,
            expected_snapshot,
            "Lt replay differs from the same eager forward"
        );

        // Each checked encoder must reject a bad replay and reset its own status
        // on the next valid launch. Failed output is never read or published.
        for invalid_weight in [false, true] {
            let mut invalid = if invalid_weight { weight.clone() } else { source.clone() };
            invalid[17] = f32::NAN;
            if invalid_weight {
                store.get_mutable("proj.weight")?.set_slice(&invalid).await?;
            } else {
                input.set_slice(&invalid).await?;
            }
            assert!(
                unsafe { graph.launch() }.is_err(),
                "nonfinite FP8 replay input was accepted"
            );
            input.set_slice(&source).await?;
            store.get_mutable("proj.weight")?.set_slice(&weight).await?;
            unsafe {
                graph.launch()?;
            }
            assert_eq!(
                values(&output).await?,
                expected_snapshot,
                "failed replay status or scale survived recovery"
            );
        }
    }
    drop(graph);
    store.get_mutable("proj.weight")?.set_slice(&original).await?;
    Ok(())
}

async fn run(device: &Device, format: Format) -> Result<()> {
    let store = VarStore::for_training()?;
    let initial = (0..SIDE * SIDE)
        .map(|i| ((i * 11 + i / SIDE * 5) % 37) as f32 * 0.07 - 1.26)
        .collect::<Vec<_>>();
    let canonical = store.insert_parameter(
        "proj.weight",
        TensorMut::from_slice_on(&initial, &[SIDE, SIDE], device).await?,
    )?;
    let variables = VarBuilder::from_existing(store.clone(), DType::F32, device.clone()).with_fp8_training(
        format.kind(),
        Fp8Scale::AbsMax,
        Fp8Scale::AbsMax,
    )?;
    let layer = linear_b(SIDE, SIDE, false, variables.pp("proj")).await?;
    assert!(layer.weight().quantization().is_none() && layer.bias().is_none());
    assert!(layer.weight().as_tensor()?.shares_storage(&canonical));
    let state = VarStore::new();
    let mut adam = AdamW::new_with_options(
        store.parameters(),
        AdamWConfig {
            learning_rate: RATE,
            beta1: 0.,
            beta2: 0.,
            epsilon: EPSILON,
            weight_decay: 0.,
            ..Default::default()
        },
        StepSchedules::default(),
        AdamWOptions {
            moments: MomentPolicy::Dense,
            ..Default::default()
        },
        VarBuilder::from_store(state.clone(), DType::F32, device.clone()).pp("optimizer"),
    )
    .await?;
    let seed = (0..SIDE * SIDE)
        .map(|i| ((i * 3 + i / SIDE) % 13 + 1) as f32 / 128.)
        .collect::<Vec<_>>();
    let seed_tensor = Tensor::from_slice_on(&seed, &[SIDE, SIDE], device).await?;
    let mut retained = Vec::<(Tensor, Vec<f32>, Tensor, Tensor)>::new();
    let mut previous_scales = None;
    let mut maximum = 0f32;
    for revision in 0..=2 {
        let source = inputs(revision);
        let input = Tensor::from_slice_on(&source, &[SIDE, SIDE], device)
            .await?
            .with_grad()?;
        let weight = values(&canonical).await?;
        let a = encoded(format, &source);
        let w = encoded(format, &weight);
        let encoded_a = checked_encoding(&input, format, &a).await?;
        let encoded_w = checked_encoding(&canonical, format, &w).await?;
        for (_, _, old_a, old_w) in &retained {
            assert!(!encoded_a.shares_storage(old_a) && !encoded_w.shares_storage(old_w));
        }
        if let Some((left, right)) = previous_scales {
            assert_ne!(a.scale, left, "activation scale did not change");
            assert_ne!(w.scale, right, "updated canonical weight was not re-encoded");
        }
        previous_scales = Some((a.scale, w.scale));
        let output = forward(device, &layer, &input, revision != 0).await?;
        assert!(output.requires_grad());
        let actual = values(&output).await?;
        maximum = maximum.max(check_forward(device, &actual, &a, &w));
        if revision < 2 {
            let (dx, dw) = gradients(&a, &w, &seed);
            let gradients = backward(&output, Some(&seed_tensor), BackwardMode::Detached).await?;
            let actual_dx = values(gradients.get(&input)?.expect("activation gradient")).await?;
            let actual_dw = values(gradients.get(&canonical)?.expect("canonical weight gradient")).await?;
            close(&actual_dx, &dx, 3e-5, "activation gradient");
            close(&actual_dw, &dw, 3e-5, "canonical weight gradient");
            assert!(
                actual_dw.iter().all(|&x| x > 0.),
                "fixture must update every canonical weight"
            );
            assert_eq!(values(&canonical).await?, weight, "backward mutated the parameter");
            assert_eq!(adam.step(&gradients).await?, 1);
            assert_eq!(adam.step_count()?, revision as u64 + 1);
            assert_eq!(adam.parameter_update_count("proj.weight")?, revision as u64 + 1);
            // beta1=beta2=0 gives unit bias corrections, m=g and v=fma(g,g,0).
            // Native AdamW places epsilon after sqrt and fuses the final add.
            let second = actual_dw.iter().map(|&g| g.mul_add(g, 0.)).collect::<Vec<_>>();
            let updated = weight
                .iter()
                .zip(&actual_dw)
                .zip(&second)
                .map(|((&w, &g), &v)| (-RATE).mul_add(g / (v.sqrt() + EPSILON), w))
                .collect::<Vec<_>>();
            close(&values(&canonical).await?, &updated, 2e-6, "AdamW update");
            let (first, actual_second) = adam.moments("proj.weight")?;
            assert_eq!(values(first).await?, actual_dw);
            assert_eq!(values(actual_second).await?, second);
            assert!(adam.master_weight("proj.weight")?.is_none());
        }
        // The tracked output retains the actual temporary FP8 weight and saved
        // activation, preventing stale Lt scale pointers from passing by reuse.
        retained.push((output, actual, encoded_a, encoded_w));
        assert_eq!(store.parameters().len(), 1);
        assert_eq!(store.get("proj.weight")?.id(), canonical.id());
        assert!(store.get("proj.weight")?.shares_storage(&canonical));
        assert!(canonical.quantization().is_none());
    }
    for (output, original, _, _) in &retained {
        assert_eq!(
            values(output).await?,
            *original,
            "later forwarding overwrote an earlier output"
        );
    }
    assert!(state.parameters().is_empty());
    replay(device, &layer, &store, format).await?;
    println!(
        "FP8_VENDOR_TRAINING_PASS {device:?} {format:?}: isolated Lt enqueues, cached plans, fresh scales, F32 gradients, two AdamW updates, native replay and recovery; maximum normalized forward error {maximum:e}"
    );
    Ok(())
}

#[cfg(feature = "cublaslt")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA SM89+, cuBLASLt, and current CLUMSY_KERNEL_IMAGES including OPTIM"]
async fn cuda_fp8_vendor_training() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(&device, Device::Cuda(_)), "select CUDA with CLUMSY_DEVICE");
    run(&device, Format::E4).await
}
#[cfg(feature = "hipblaslt")]
#[clumsy_compute_macros::test]
#[ignore = "requires gfx12/gfx950 hipBLASLt and current CLUMSY_KERNEL_IMAGES including OPTIM"]
async fn hip_fp8_vendor_training() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(&device, Device::Hip(_)), "select HIP with CLUMSY_DEVICE");
    run(&device, Format::E4).await?;
    run(&device, Format::E5).await
}
