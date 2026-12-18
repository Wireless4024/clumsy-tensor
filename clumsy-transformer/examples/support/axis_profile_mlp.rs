//! A real packed SwiGLU MLP with an explicit two-lane token-to-row relation.
use clumsy_compute::{
    DType,
    F16,
    encoding::QuantizedFormat,
};
use clumsy_nn::{
    capture,
    tuning::{
        AxisSweep,
        ModelProfile,
        ProfileContext,
        WorkloadPartition,
    },
    *,
};
use clumsy_tensor::operation::shape;
use clumsy_tensor::{
    capture::shapes::InputAxis,
    without_tuning,
};
use clumsy_transformer::gated_mlp::{
    Mlp,
    MlpConfig,
};

pub const ANCHORS: [usize; 2] = [32, 512];
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const LANES: usize = 2;

/// The explicit flatten changes packed M while the workload coordinate remains
/// per-lane tokens. The structural reference restores both original prefix axes.
pub struct AxisMlp {
    mlp: Mlp,
    context: ProfileContext,
}
impl AxisMlp {
    pub async fn new(device: &Device, profile: &ModelProfile) -> Result<Self> {
        let store = VarStore::new();
        for (name, n, k, scale) in [
            ("gate_proj", INTERMEDIATE, HIDDEN, 1. / HIDDEN as f32),
            ("up_proj", INTERMEDIATE, HIDDEN, 0.5 / HIDDEN as f32),
            ("down_proj", HIDDEN, INTERMEDIATE, 1. / INTERMEDIATE as f32),
        ] {
            let format = QuantizedFormat::Q8_0;
            let mut block = vec![1u8; format.block_bytes()];
            block[..2].copy_from_slice(&F16::from_f32(scale).to_bits().to_le_bytes());
            let bytes = block.repeat(n * k / format.block_values());
            let weight = clumsy_tensor::quantized::from_encoded_format(format, &bytes, device)
                .await?
                .reshape(&[n, k])?
                .with_dequant_dtype(DType::F32)?;
            store.insert_quantized_parameter(&format!("mlp.{name}.weight"), weight)?;
        }
        let variables = VarBuilder::from_existing(store, DType::F32, device.clone())
            .with_tuning_profile(profile)
            .pp("mlp");
        Ok(Self {
            mlp: MlpConfig {
                hidden_size: HIDDEN.try_into().unwrap(),
                intermediate_size: INTERMEDIATE.try_into().unwrap(),
                hidden_act: clumsy_nn::Activation::Silu,
            }
            .load(variables)
            .await?,
            context: profile.context(),
        })
    }
}
#[clumsy_nn::module]
impl ModuleImpl for AxisMlp {
    fn tuning_context(&self) -> Option<&ProfileContext> {
        Some(&self.context)
    }
    async fn forward_impl_t(&self, [activations]: &[Tensor; 1], train: bool) -> Result<Tensor> {
        let rows = activations.flatten(0, 1)?;
        let projected = self.mlp.forward_single_t(&rows, train).await?;
        shape::unflatten_like(&projected, 0, activations, 0, 1)?
            .add_same_shape(activations)
            .await
    }
}

pub async fn input(device: &Device, tokens: usize) -> Result<Tensor> {
    // Constant channels make each activation packing block uniform while rows
    // differ, checking fresh bindings and complete output coverage at M=200.
    let values: Vec<_> = (0..LANES * tokens)
        .flat_map(|row| std::iter::repeat_n(1. + (row % 7) as f32 / 8., HIDDEN))
        .collect();
    Tensor::from_slice_on(&values, &[LANES, tokens, HIDDEN], device).await
}

pub async fn capture_sweep(model: &AxisMlp, device: &Device) -> Result<AxisSweep> {
    let input = input(device, ANCHORS[0]).await?;
    let captured = capture::with_capture(model.forward_single(&input)).await?;
    AxisSweep::new(
        &captured.trace,
        &[InputAxis {
            input: "activations".into(),
            axis: 1,
            name: "tokens".into(),
        }],
        "tokens",
        1..=512,
        ANCHORS.to_vec(),
    )
}

pub fn partition(phase: &str) -> WorkloadPartition {
    WorkloadPartition {
        phase: phase.into(),
        context: vec![("lanes".into(), LANES.to_string()), ("kv_context".into(), "0".into())],
    }
}

/// Compare selected execution with the same native operation's ordinary path.
/// This checks recipe changes without claiming equivalence to CPU dequantization.
pub async fn check_output(model: &AxisMlp, input: &Tensor, actual: Tensor) -> Result<()> {
    let expected = without_tuning(|| model.forward_single(input)).await?;
    anyhow::ensure!(
        actual.layout() == expected.layout(),
        "profiled MLP output layout differs"
    );
    let actual = actual.to_device(&Device::Cpu).await?;
    let expected = expected.to_device(&Device::Cpu).await?;
    for (index, (&actual, &expected)) in actual
        .as_slice::<f32>()?
        .iter()
        .zip(expected.as_slice::<f32>()?.iter())
        .enumerate()
    {
        anyhow::ensure!(
            actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= 2e-5 + 2e-5 * expected.abs(),
            "profiled native MLP differs at {index}: {actual} versus {expected}"
        );
    }
    Ok(())
}
