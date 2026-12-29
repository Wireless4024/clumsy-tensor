//! Linear projection, optional adapter and output activation.
use crate::{
    Activation,
    DType,
    ExecutionGroup,
    ModuleImpl,
    ModuleRegistry,
    Result,
    SerializableModule,
    Tensor,
    VarBuilder,
    Weight,
};
use anyhow::ensure;
use clumsy_tensor::{
    QuantizedFormat,
    operation::Projection,
};
use serde::{
    Deserialize,
    Serialize,
};

mod init;
pub use init::with_linear_init;

/// Row32 is a weight-only grid; Cell128 pairs with grouped activations.
/// Activation grids are not FP8 matrix weight operands.
fn grid_weight_scale(grid: clumsy_compute::encoding::Fp8Grid) -> Result<Option<crate::Fp8Scale>> {
    use clumsy_compute::encoding::Fp8Grid;
    match grid {
        Fp8Grid::Row32 => Ok(None),
        Fp8Grid::Cell128 => Ok(Some(crate::Fp8Scale::DynamicGroups)),
        _ => anyhow::bail!("FP8 Linear cannot use the {grid:?} activation grid as a weight"),
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ProjectionPolicy {
    EncodedFp8(crate::Fp8Scale),
    #[cfg(feature = "ggml")]
    WeightTraining(QuantizedFormat),
    Fp8BlockTraining,
    Fp8Training {
        format: QuantizedFormat,
        activation_scale: crate::Fp8Scale,
        weight_scale: crate::Fp8Scale,
    },
}
impl ProjectionPolicy {
    pub(crate) fn encoded(scale: crate::Fp8Scale) -> Result<Self> {
        Self::validate_scale(scale)?;
        Ok(Self::EncodedFp8(scale))
    }
    pub(crate) fn training(
        format: QuantizedFormat,
        activation_scale: crate::Fp8Scale,
        weight_scale: crate::Fp8Scale,
    ) -> Result<Self> {
        ensure!(
            matches!(format, QuantizedFormat::ScaledF8E4M3FN | QuantizedFormat::ScaledF8E5M2),
            "FP8 training requires scaled E4M3FN or E5M2"
        );
        ensure!(
            matches!(activation_scale, crate::Fp8Scale::AbsMax | crate::Fp8Scale::Value(_))
                && matches!(weight_scale, crate::Fp8Scale::AbsMax | crate::Fp8Scale::Value(_)),
            "tensor-scaled FP8 training requires AbsMax or Value scales"
        );
        Self::validate_scale(activation_scale)?;
        Self::validate_scale(weight_scale)?;
        Ok(Self::Fp8Training {
            format,
            activation_scale,
            weight_scale,
        })
    }
    fn validate_scale(policy: crate::Fp8Scale) -> Result<()> {
        if let crate::Fp8Scale::Value(scale) = policy {
            ensure!(
                scale.is_finite() && scale > 0.,
                "FP8 decode scale must be positive and finite"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
/// Serialized projection for native model recipes and adapter bindings.
/// Ordinary construction uses [`linear`] or [`linear_b`] and [`Linear::with_activation`].
pub struct LinearConfig {
    pub in_features: usize,
    pub out_features: usize,
    pub bias: bool,
    /// Applied after bias and any adapter residual. Defaults to identity.
    #[serde(default)]
    pub activation: Activation,
}

/// `[..., in_features] -> [..., out_features]`, including a single input vector.
/// Weight is `[out_features, in_features]`; optional bias is `[out_features]`.
/// Fresh weights default to Kaiming normal (fan-in, ReLU gain); biases use
/// uniform [-1/sqrt(in), 1/sqrt(in)]. A zero input fan initializes zeros.
/// Use with_linear_init for a scoped weight recipe; explicit builder overrides win.
/// Held tensors preserve shared parameter identity and observe in-place restore.
/// BF16/F32/F64 dense forward and autograd follow Tensor backend capabilities.
/// Optional GGML weights use [`Tensor::matmul`]: packed entries read the codes,
/// and a product none of them takes decodes the weight for that one product.
/// Native tensorwide E4M3FN/E5M2
/// weights automatically use FP8 operands with per-forward AbsMax activation scaling
/// on supported owners, otherwise retaining weight-only matmul. HF tensorwide
/// E4M3FN sources select DynamicRows through their placement builder. The 128x128
/// E4M3FN weight layout selects DynamicGroups and requires FP8 execution without
/// that fallback. Imported 1x32 weights retain dense activations with ordinary matmul.
/// Encoded projections add bias in the input dtype. Tracked encoded weights
/// receive dense BF16/F32 logical-value gradients; activations default to F32
/// gradients with BF16 opt-in. Narrow-output bias training needs its own
/// supported addition signature. Dense resident training uses F32/F64 state.
/// Model::load_with_lora can attach optional factors during construction without
/// changing native Linear fields. The model-level plan owns checkpoint/merge policy.
///
/// ```
/// use clumsy_nn::*;
/// # clumsy_runtime::block_on(async {
/// let store = VarStore::new();
/// store.insert_parameter("proj.weight", TensorMut::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[3, 2])?)?;
/// let layer = linear_b(2, 3, false,
///     VarBuilder::from_store(store, DType::F32, Device::Cpu).pp("proj")).await?;
/// let input = Tensor::from_slice(&[10f32, 100.], &[2])?;
/// assert_eq!(layer.forward_single(&input).await?.as_slice::<f32>()?, [210., 430., 650.]);
/// # Ok::<(), clumsy_nn::Error>(())
/// # })?;
/// # Ok::<(), clumsy_nn::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Linear {
    weight: Weight,
    bias: Option<Weight>,
    adapter: Option<std::rc::Rc<std::cell::OnceCell<crate::LoraState>>>,
    frozen: bool,
    group: Option<ExecutionGroup>,
    tuning: Option<crate::tuning::ProfileContext>,
    config: LinearConfig,
    projection_policy: Option<ProjectionPolicy>,
    bf16_bias_before_rounding: bool,
    #[cfg(feature = "ggml")]
    packed_decode: bool,
}
impl Linear {
    /// Apply `activation` to the complete projection, including bias and any
    /// LoRA update. The default is [`Activation::Linear`] (identity). Execution
    /// may combine the activation with the matrix product when equivalent.
    ///
    /// ```
    /// use clumsy_nn::*;
    /// # clumsy_runtime::block_on(async {
    /// let vb = VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu);
    /// let model = seq()
    ///     .add(linear(4, 32, vb.pp("hidden")).await?.with_activation(Activation::Gelu))
    ///     .add(linear(32, 2, vb.pp("output")).await?);
    /// # Ok::<(), clumsy_nn::Error>(())
    /// # })?;
    /// # Ok::<(), clumsy_nn::Error>(())
    /// ```
    pub fn with_activation(mut self, activation: Activation) -> Self {
        self.config.activation = activation;
        self
    }

    /// Add dense BF16 bias to the F32 accumulator before rounding to BF16,
    /// instead of adding to the rounded product. This uses the biased
    /// [`Tensor::matmul`] contract. Encoded weights and LoRA are unaffected.
    /// Like FP8 compute, this is an execution policy, not serialized geometry.
    pub fn with_bf16_bias_before_rounding(mut self) -> Self {
        self.bf16_bias_before_rounding = true;
        self
    }

    /// Select AbsMax/Value for tensorwide FP8 weights, DynamicRows for tensorwide
    /// E4M3FN, or DynamicGroups for block-scaled E4M3FN. The original dense output
    /// dtype is retained. This execution policy is separate from serialized
    /// geometry; reapply it after loading native state.
    /// See clumsy_tensor::operation::linalg::scaled_mm for numerical, derivative and capture boundaries.
    pub fn with_fp8_compute(mut self, activation_scale: crate::Fp8Scale) -> Result<Self> {
        match self.weight.quantization() {
            Some(QuantizedFormat::ScaledF8E4M3FN) => ensure!(
                matches!(
                    activation_scale,
                    crate::Fp8Scale::AbsMax | crate::Fp8Scale::Value(_) | crate::Fp8Scale::DynamicRows
                ),
                "tensor-scaled E4M3FN Linear requires AbsMax, Value, or DynamicRows activation scales"
            ),
            Some(QuantizedFormat::ScaledF8E5M2) => ensure!(
                matches!(activation_scale, crate::Fp8Scale::AbsMax | crate::Fp8Scale::Value(_)),
                "tensor-scaled E5M2 Linear requires AbsMax or Value activation scales"
            ),
            Some(QuantizedFormat::BlockScaledF8E4M3FN(layout)) => ensure!(
                layout.grid == clumsy_compute::encoding::Fp8Grid::Cell128
                    && matches!(activation_scale, crate::Fp8Scale::DynamicGroups),
                "block FP8 Linear requires 128x128 weights and DynamicGroups activations"
            ),
            _ => anyhow::bail!("FP8 Linear compute requires encoded E4M3FN or E5M2 weights"),
        }
        self.projection_policy = Some(ProjectionPolicy::encoded(activation_scale)?);
        Ok(self)
    }
    /// Prepare a temporary scaled FP8 weight from the current dense BF16/F32
    /// parameter on every forward, then use FP8 activation/weight arithmetic.
    /// The canonical weight and tied aliases retain their dense storage and
    /// optimizer ownership. Existing quantization STE returns logical gradients
    /// to that parameter; activation and weight scale selection are stop-gradient.
    /// Output retains the input dtype, and bias uses the ordinary dense addition.
    pub fn with_fp8_training(
        mut self,
        format: QuantizedFormat,
        activation_scale: crate::Fp8Scale,
        weight_scale: crate::Fp8Scale,
    ) -> Result<Self> {
        ensure!(
            self.weight.quantization().is_none() && matches!(self.weight.dtype(), DType::BF16 | DType::F32),
            "FP8 training requires a dense BF16/F32 canonical weight"
        );
        self.projection_policy = Some(ProjectionPolicy::training(format, activation_scale, weight_scale)?);
        Ok(self)
    }
    /// Prepare 128x128 E4M3FN weights and 1x128 activation groups per forward.
    /// The optimizer continues to own the dense BF16/F32 canonical parameter;
    /// first-order backward uses saved rounded operands and identity STE.
    pub fn with_fp8_block_training(mut self) -> Result<Self> {
        ensure!(
            self.weight.quantization().is_none() && matches!(self.weight.dtype(), DType::BF16 | DType::F32),
            "block FP8 training requires a dense BF16/F32 canonical weight"
        );
        self.projection_policy = Some(ProjectionPolicy::Fp8BlockTraining);
        Ok(self)
    }
    /// Metadata is available without loading; as_tensor borrows direct state,
    /// acquire returns a logical group's temporary Tensor and completion lease.
    pub fn weight(&self) -> &Weight {
        &self.weight
    }
    /// Whether forward uses an encoded weight, including a dense QAT master
    /// encoded at each call. Dense-only projection kernels must not bypass it.
    pub fn uses_encoded_weight(&self) -> bool {
        self.weight.quantization().is_some() || self.projection_policy.is_some()
    }
    pub fn bias(&self) -> Option<&Weight> {
        self.bias.as_ref()
    }
    /// Optional factors installed by the model's startup LoRA plan.
    pub fn adapter(&self) -> Option<&crate::LoraState> {
        self.adapter.as_deref().and_then(std::cell::OnceCell::get)
    }
    /// Finish a projection that computed its base output with a specialized kernel.
    /// Pass the same input as the base projection, on the projection owner. The
    /// update is computed in factor precision and the result has the base output's
    /// type.
    pub async fn apply_adapter(&self, input: &Tensor, base: Tensor) -> Result<Tensor> {
        let Some(slot) = &self.adapter else {
            return Ok(base);
        };
        let adapter = slot
            .get()
            .ok_or_else(|| anyhow::anyhow!("LoRA factors have not been materialized"))?;
        crate::lora::add_residual(base, &adapter.residual(input).await?).await
    }
}

/// Create or retrieve a dense layer with bias from the builder's named source.
/// Fresh stores use layer defaults; checkpoint stores reject missing weights.
/// Like Candle, the weight default is Kaiming normal (fan-in, ReLU gain), and
/// bias uses uniform [-1/sqrt(in), 1/sqrt(in)]. See with_linear_init and Init.
/// <https://github.com/huggingface/candle/blob/main/candle-nn/src/linear.rs>
/// ```
/// use clumsy_nn::*;
/// # clumsy_runtime::block_on(async {
/// let store = VarStore::new();
/// let vb = VarBuilder::from_store(store, DType::F32, Device::Cpu).with_rng(Rng::new(42));
/// let projection = linear(128, 64, vb.pp("projection")).await?;
/// assert!(projection.weight().layout().dims().eq([64, 128]));
/// assert!(projection.bias().is_some());
/// # Ok::<(), clumsy_nn::Error>(())
/// # })?;
/// # Ok::<(), clumsy_nn::Error>(())
/// ```
pub async fn linear(in_features: usize, out_features: usize, variables: VarBuilder) -> Result<Linear> {
    linear_b(in_features, out_features, true, variables).await
}

/// The same factory with an explicit bias switch. False does not request or
/// initialize a bias.
pub async fn linear_b(in_features: usize, out_features: usize, bias: bool, variables: VarBuilder) -> Result<Linear> {
    let config = LinearConfig {
        in_features,
        out_features,
        bias,
        activation: Activation::Linear,
    };
    build_linear(config, variables).await
}
async fn build_linear(config: LinearConfig, variables: VarBuilder) -> Result<Linear> {
    variables
        .with_group("linear", async |variables| bind_linear(config, variables).await)
        .await
}
async fn bind_linear(config: LinearConfig, variables: VarBuilder) -> Result<Linear> {
    let LinearConfig {
        in_features,
        out_features,
        bias,
        ..
    } = config;
    ensure!(
        matches!(variables.dtype(), DType::F32 | DType::F64 | DType::F16 | DType::BF16),
        "unsupported Linear value dtype"
    );
    let weight = variables
        .get_weight(&[out_features, in_features], "weight", init::weight_init().into())
        .await?;
    if let Some(QuantizedFormat::BlockScaledF8E4M3FN(layout)) = weight.quantization() {
        grid_weight_scale(layout.grid)?;
    }
    #[cfg(feature = "ggml")]
    let (weight, source_qat) = {
        let mut weight = weight;
        let qat = weight.bind_qat_projection(variables.prefix())?;
        (weight, qat)
    };
    ensure!(
        weight.quantization().is_some() || matches!(variables.dtype(), DType::BF16 | DType::F32 | DType::F64),
        "dense Linear requires BF16, F32 or F64 weights"
    );
    let bias_init = if in_features == 0 {
        crate::Init::Zeros
    } else {
        let bound = 1. / (in_features as f64).sqrt();
        crate::Init::Uniform {
            min: -bound,
            max: bound,
        }
    };
    let bias = if bias {
        Some(
            variables
                .get_weight(
                    &[out_features],
                    "bias",
                    crate::WeightOptions::Parameter {
                        init: bias_init,
                        policy: Some(crate::ParameterPolicy {
                            decay: crate::ParameterDecay::Disabled,
                            ..Default::default()
                        }),
                    },
                )
                .await?,
        )
    } else {
        None
    };
    ensure!(
        !bias.as_ref().is_some_and(Weight::is_quantized),
        "Linear bias must remain dense"
    );
    let mut layer = Linear {
        #[cfg(feature = "ggml")]
        packed_decode: variables.packed_decode && weight.quantization().is_some() && source_qat.is_none(),
        weight,
        bias,
        adapter: None,
        frozen: false,
        group: variables.execution_group()?,
        tuning: variables.tuning_context().cloned(),
        config,
        projection_policy: None,
        bf16_bias_before_rounding: false,
    };
    #[cfg(feature = "ggml")]
    let variables = match source_qat {
        Some((format, true)) => variables.with_weight_qat(format)?,
        _ => variables,
    };
    match variables.projection_policy() {
        Some(ProjectionPolicy::EncodedFp8(scale))
            if matches!(
                layer.weight.quantization(),
                Some(
                    QuantizedFormat::ScaledF8E4M3FN
                        | QuantizedFormat::ScaledF8E5M2
                        | QuantizedFormat::BlockScaledF8E4M3FN(_)
                )
            ) =>
        {
            layer = layer.with_fp8_compute(scale)?
        }
        Some(ProjectionPolicy::Fp8Training {
            format,
            activation_scale,
            weight_scale,
        }) => {
            layer = layer.with_fp8_training(format, activation_scale, weight_scale)?;
        }
        Some(ProjectionPolicy::Fp8BlockTraining) => layer = layer.with_fp8_block_training()?,
        #[cfg(feature = "ggml")]
        Some(ProjectionPolicy::WeightTraining(format)) => {
            ensure!(
                layer.weight.quantization().is_none() && matches!(layer.weight.dtype(), DType::BF16 | DType::F32),
                "weight-only training requires a dense BF16/F32 canonical weight"
            );
            format.bytes_for_shape(&[out_features, in_features])?;
            layer.projection_policy = Some(ProjectionPolicy::WeightTraining(format));
        }
        _ => {}
    }
    if let Some(context) = variables.adaptation() {
        layer.frozen = true;
        layer.adapter = context
            .linear(&layer.config, &variables)?
            .map(|state| std::rc::Rc::new(std::cell::OnceCell::from(state)));
    } else if let Some(factors) = &variables.rebound_lora {
        layer.adapter = factors
            .get(variables.prefix())
            .cloned()
            .map(|state| std::rc::Rc::new(std::cell::OnceCell::from(state)));
    } else if let Some(group) = &layer.group {
        layer.adapter = group.declare_lora(
            variables.prefix(),
            layer.config.in_features,
            layer.config.out_features,
            &layer.weight,
        )?;
    }
    Ok(layer)
}

impl ModuleImpl for Linear {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    fn execution_group(&self) -> Option<&ExecutionGroup> {
        self.group.as_ref()
    }
    fn tuning_context(&self) -> Option<&crate::tuning::ProfileContext> {
        self.tuning.as_ref()
    }
    fn validate_placement_inputs(&self, [input]: &Self::Parameters) -> Result<()> {
        let rank = input.layout().rank();
        ensure!(
            rank >= 1 && input.dim(-1)? == self.weight.layout().dim(1),
            "Linear input feature dimension mismatch"
        );
        ensure!(input.quantization().is_none(), "Linear activations must remain dense");
        if self.weight.quantization().is_none()
            && self.projection_policy.is_none()
            && crate::amp::casts_dense_projection(
                input.dtype(),
                self.weight.dtype(),
                self.bias.as_ref().map(Weight::dtype),
            )
        {
            return Ok(());
        }
        if self.weight.quantization().is_some() {
            ensure!(
                matches!(input.dtype(), DType::F32 | DType::F16 | DType::BF16),
                "unsupported quantized Linear activation dtype"
            );
        } else {
            ensure!(input.dtype() == self.weight.dtype(), "Linear input dtype mismatch");
        }
        ensure!(
            self.bias.as_ref().is_none_or(|bias| bias.dtype() == input.dtype()),
            "Linear bias/output dtype mismatch"
        );
        Ok(())
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, _train: bool) -> Result<Tensor> {
        let weight = self.weight.prepared()?;
        let weight = weight.as_ref();
        let bias = self.bias.as_ref().map(Weight::prepared).transpose()?;
        #[cfg(feature = "ggml")]
        let prepared;
        #[cfg(feature = "ggml")]
        let weight = if self.packed_decode {
            prepared = clumsy_tensor::operation::Projection::prepare_weight(input, weight)?;
            &prepared
        } else {
            weight
        };
        let rank = input.layout().rank();
        ensure!(rank >= 1, "Linear input must have rank at least one");
        ensure!(
            input.dim(-1)? == weight.layout().dim(1),
            "Linear input feature dimension mismatch"
        );
        let frozen_weight;
        let frozen_bias;
        let (weight, bias) = if self.frozen {
            frozen_weight = weight.detach();
            frozen_bias = bias.as_deref().map(Tensor::detach);
            (&frozen_weight, frozen_bias.as_ref())
        } else {
            (weight, bias.as_deref())
        };
        let (weight, fp8_scale) = projection_weight(input, weight, self.projection_policy).await?;
        let projection = Projection {
            weight: &weight,
            bias,
            fp8_scale,
            bf16_bias_before_rounding: self.bf16_bias_before_rounding,
        };
        let matrix;
        let rows = if rank == 1 {
            matrix = input.contiguous().await?.reshape(&[1, input.numel()])?;
            &matrix
        } else {
            input
        };
        // A residual belongs inside the activation, not on top of it.
        let activation = if self.adapter.is_some() {
            Activation::Linear
        } else {
            self.config.activation
        };
        let mut base = activation.apply(rows, Some(projection)).await?;
        if rank == 1 {
            base = base.reshape(&[self.config.out_features])?;
        }
        if self.adapter.is_none() {
            return Ok(base);
        }
        let adapted = self.apply_adapter(input, base).await?;
        self.config.activation.apply(&adapted, None).await
    }
}

async fn projection_weight(
    input: &Tensor,
    weight: &Tensor,
    policy: Option<ProjectionPolicy>,
) -> Result<(Tensor, Option<crate::Fp8Scale>)> {
    let prepared_weight = match policy {
        #[cfg(feature = "ggml")]
        Some(ProjectionPolicy::WeightTraining(format)) => {
            Some(clumsy_tensor::quantized::quantize_weight_training(weight, format).await?)
        }
        Some(ProjectionPolicy::Fp8BlockTraining) => {
            Some(clumsy_tensor::quantized::quantize_fp8_blockwise(weight).await?)
        }
        Some(ProjectionPolicy::Fp8Training {
            format, weight_scale, ..
        }) => Some(match format {
            QuantizedFormat::ScaledF8E4M3FN => {
                clumsy_tensor::quantized::quantize_with::<clumsy_compute::encoding::ScaledF8E4M3FN>(
                    weight,
                    weight_scale,
                )
                .await?
            }
            QuantizedFormat::ScaledF8E5M2 => {
                clumsy_tensor::quantized::quantize_with::<clumsy_compute::encoding::ScaledF8E5M2>(weight, weight_scale)
                    .await?
            }
            _ => unreachable!("validated FP8 training format"),
        }),
        _ => None,
    };
    let weight = prepared_weight.as_ref().unwrap_or(weight).permute(&[1, 0])?;
    let explicit_scale = match policy {
        Some(
            ProjectionPolicy::EncodedFp8(scale)
            | ProjectionPolicy::Fp8Training {
                activation_scale: scale,
                ..
            },
        ) => Some(scale),
        Some(ProjectionPolicy::Fp8BlockTraining) => Some(crate::Fp8Scale::DynamicGroups),
        #[cfg(feature = "ggml")]
        Some(ProjectionPolicy::WeightTraining(_)) => None,
        None => None,
    };
    let activation_scale = match (explicit_scale, weight.quantization()) {
        (Some(scale), _) => Some(scale),
        (_, Some(QuantizedFormat::BlockScaledF8E4M3FN(layout))) => grid_weight_scale(layout.grid)?,
        (_, Some(QuantizedFormat::ScaledF8E4M3FN | QuantizedFormat::ScaledF8E5M2))
            if input.device().selects_fp8_matmul() =>
        {
            Some(crate::Fp8Scale::AbsMax)
        }
        _ => None,
    };
    Ok((weight, activation_scale))
}
impl SerializableModule for Linear {
    type Config = LinearConfig;
    const KEY: &'static str = "clumsy.nn.linear";
    fn config(&self) -> &Self::Config {
        &self.config
    }
    async fn load(config: Self::Config, _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        build_linear(config, variables).await
    }
}
