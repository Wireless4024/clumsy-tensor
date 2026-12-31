//! Linear projection, optional adapter and output activation.
use crate::{
    Activation,
    DType,
    ExecutionGroup,
    Init,
    ModuleConfiguration,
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
    // Compute overrides follow matching encoded weights in a mixed checkpoint;
    // training policies instead require every selected master to stay dense.
    fn bind(self, weight: &Weight) -> Result<Option<Self>> {
        if let Self::EncodedFp8(activation_scale) = self {
            match weight.quantization() {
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
                _ => return Ok(None),
            }
        } else {
            ensure!(
                !weight.is_quantized() && matches!(weight.dtype(), DType::BF16 | DType::F32),
                "projection training requires a dense BF16/F32 canonical weight"
            );
            #[cfg(feature = "ggml")]
            if let Self::WeightTraining(format) = self {
                format.bytes_for_shape(&[weight.layout().dim(0), weight.layout().dim(1)])?;
            }
        }
        Ok(Some(self))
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
/// Projection geometry and activation for [`crate::SequentialConfig`], native
/// model recipes and adapter bindings. Use [`linear`] to load a layer directly.
pub struct LinearConfig {
    pub in_features: usize,
    pub out_features: usize,
    pub bias: bool,
    /// Applied after bias and any adapter residual. Defaults to identity.
    #[serde(default)]
    pub activation: Activation,
}

impl LinearConfig {
    /// Match [`linear`]: include a bias and leave the output unactivated.
    pub fn new(in_features: usize, out_features: usize) -> Self {
        Self {
            in_features,
            out_features,
            bias: true,
            activation: Activation::Linear,
        }
    }

    /// Select the output activation before loading the layer.
    pub fn with_activation(mut self, activation: Activation) -> Self {
        self.activation = activation;
        self
    }

    /// Customize how the named parameters are bound, without changing the
    /// serialized geometry or the defaults for other layers.
    pub fn builder(self) -> LinearBuilder {
        LinearBuilder {
            config: self,
            weight_init: None,
            bias_init: None,
            matmul_order: false,
        }
    }
}

/// Construction settings for one [`LinearConfig`]. Pass the builder to
/// [`crate::SequentialConfig::add`] or call [`ModuleConfiguration::load`].
/// Recipes only apply to missing parameters in a fresh store. An explicit
/// [`VarBuilder::with_init`] overrides both recipes.
///
/// ```
/// use clumsy_nn::*;
/// # clumsy_runtime::block_on(async {
/// let hidden = LinearConfig::new(3, 8)
///     .with_activation(Activation::TanhAccurate)
///     .builder()
///     .in_matmul_order()
///     .with_weight_init(Init::XavierNormal { gain: 1. })
///     .with_bias_init(Init::Zeros);
/// let vb = VarBuilder::from_store(VarStore::new(), DType::F64, Device::Cpu);
/// let layer = hidden.load(vb).await?;
/// assert!(layer.weight().layout().dims().eq([3, 8]));
/// # Ok::<(), clumsy_nn::Error>(())
/// # })?;
/// # Ok::<(), clumsy_nn::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct LinearBuilder {
    config: LinearConfig,
    weight_init: Option<Init>,
    bias_init: Option<Init>,
    matmul_order: bool,
}

impl LinearBuilder {
    /// Override the scoped [`with_linear_init`] or default weight recipe.
    pub fn with_weight_init(mut self, init: Init) -> Self {
        self.weight_init = Some(init);
        self
    }

    /// Replace the uniform bias initializer. A bias-free layer stays bias-free.
    pub fn with_bias_init(mut self, init: Init) -> Self {
        self.bias_init = Some(init);
        self
    }

    /// Request the dense `[in, out]` right operand used by [`Linear::from_matmul`].
    /// Fan-in still means the input width. This resident layout is not a native
    /// `[out, in]` module recipe and does not support placement, encoding or LoRA.
    pub fn in_matmul_order(mut self) -> Self {
        self.matmul_order = true;
        self
    }
}

/// `[..., in_features] -> [..., out_features]`, including a single input vector.
/// Named weights default to `[out_features, in_features]`; optional bias is `[out_features]`.
/// Use [`LinearConfig::builder`] to select the weight order and initializers.
/// [`Linear::from_matmul`] binds an existing right operand in `[in_features, out_features]` order.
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
    matmul_order: bool,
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
    /// Bind a dense `[in, out]` right operand and optional `[out]` bias directly.
    /// The layer owns the handles, not copies. Reusing the original operand
    /// avoids introducing transpose nodes that regroup gradient contributions
    /// when a field is evaluated repeatedly. No initialization or transfer occurs.
    ///
    /// Use [`linear`] for the standard `[out, in]` checkpoint recipe and placement.
    pub fn from_matmul(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        ensure!(
            weight.layout().rank() == 2 && weight.quantization().is_none(),
            "Linear requires a dense [in, out] right operand"
        );
        let out_features = weight.dim(1)?;
        if let Some(bias) = &bias {
            ensure!(
                bias.layout().dims().eq([out_features])
                    && bias.dtype() == weight.dtype()
                    && bias.quantization().is_none()
                    && bias.device().same_device(&weight.device()),
                "Linear requires a matching dense [out] bias"
            );
        }
        let config = LinearConfig {
            bias: bias.is_some(),
            ..LinearConfig::new(weight.dim(0)?, out_features)
        };
        let mut layer = Self::new(config, weight.into(), bias.map(Weight::from));
        layer.matmul_order = true;
        Ok(layer)
    }

    fn new(config: LinearConfig, weight: Weight, bias: Option<Weight>) -> Self {
        Self {
            weight,
            matmul_order: false,
            bias,
            adapter: None,
            frozen: false,
            group: None,
            tuning: None,
            config,
            projection_policy: None,
            bf16_bias_before_rounding: false,
            #[cfg(feature = "ggml")]
            packed_decode: false,
        }
    }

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

    fn input_rank(&self, input: &Tensor) -> Result<usize> {
        let rank = input.layout().rank();
        ensure!(
            rank >= 1 && input.dim(-1)? == self.config.in_features,
            "Linear input feature dimension mismatch"
        );
        Ok(rank)
    }
    /// The weight in its supplied order, `[out, in]` for [`linear`] and
    /// `[in, out]` for [`Self::from_matmul`] or [`LinearBuilder::in_matmul_order`].
    /// Metadata is available without loading;
    /// `as_tensor` borrows direct state, `acquire` returns a logical group's
    /// temporary Tensor and completion lease.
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
pub fn linear(in_features: usize, out_features: usize, variables: VarBuilder) -> impl Future<Output = Result<Linear>> {
    linear_b(in_features, out_features, true, variables)
}

/// The same factory with an explicit bias switch. False does not request or
/// initialize a bias.
pub fn linear_b(
    in_features: usize,
    out_features: usize,
    bias: bool,
    variables: VarBuilder,
) -> impl Future<Output = Result<Linear>> {
    let config = LinearConfig {
        bias,
        ..LinearConfig::new(in_features, out_features)
    };
    config.load(variables)
}

impl ModuleConfiguration for LinearBuilder {
    type Module = Linear;

    fn load(self, variables: VarBuilder) -> impl Future<Output = Result<Linear>> {
        variables.with_group("linear", move |variables| bind_linear(self, variables))
    }
}
async fn bind_linear(builder: LinearBuilder, mut variables: VarBuilder) -> Result<Linear> {
    let LinearBuilder {
        config,
        weight_init,
        mut bias_init,
        matmul_order,
    } = builder;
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
    let mut weight_init = weight_init.unwrap_or_else(init::weight_init);
    let mut shape = [out_features, in_features];
    if matmul_order {
        ensure!(
            !variables.is_placement()
                && variables.execution_group()?.is_none()
                && variables.projection_policy().is_none()
                && variables.adaptation().is_none()
                && variables.rebound_lora.is_none(),
            "matmul-order Linear requires resident dense weights without encoding or adapters"
        );
        // Resolve the builder override before mapping logical fans to storage axes.
        if let Some(recipe) = variables.take_init() {
            weight_init = recipe;
            bias_init = Some(recipe);
        }
        weight_init = init::transpose_fans(weight_init);
        shape.swap(0, 1);
    }
    let weight = variables.get_weight(&shape, "weight", weight_init.into()).await?;
    ensure!(
        !matmul_order || (!weight.is_logical() && !weight.is_quantized()),
        "matmul-order Linear requires a dense resident weight"
    );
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
    let bias = if bias {
        let options = crate::WeightOptions::Parameter {
            init: bias_init.unwrap_or_else(|| init::bias_init(in_features)),
            policy: Some(crate::ParameterPolicy::bias()),
        };
        let bias = variables.get_weight(&[out_features], "bias", options).await?;
        ensure!(!bias.is_quantized(), "Linear bias must remain dense");
        ensure!(
            !matmul_order || !bias.is_logical(),
            "matmul-order Linear requires a resident bias"
        );
        Some(bias)
    } else {
        None
    };
    #[cfg(feature = "ggml")]
    let variables = match source_qat {
        Some((format, true)) => variables.with_weight_qat(format)?,
        _ => variables,
    };
    let mut layer = Linear::new(config, weight, bias);
    layer.matmul_order = matmul_order;
    if let Some(policy) = variables.projection_policy() {
        layer.projection_policy = policy.bind(&layer.weight)?;
    }
    #[cfg(feature = "ggml")]
    {
        layer.packed_decode = variables.packed_decode && layer.weight.quantization().is_some() && source_qat.is_none();
    }
    layer.group = variables.execution_group()?;
    layer.tuning = variables.tuning_context().cloned();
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
        self.input_rank(input)?;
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
        let rank = self.input_rank(input)?;
        let frozen_weight;
        let frozen_bias;
        let (weight, bias) = if self.frozen {
            frozen_weight = weight.detach();
            frozen_bias = bias.as_deref().map(Tensor::detach);
            (&frozen_weight, frozen_bias.as_ref())
        } else {
            (weight, bias.as_deref())
        };
        let (weight, fp8_scale) = if self.matmul_order {
            (weight.clone(), None)
        } else {
            projection_weight(input, weight, self.projection_policy).await?
        };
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
impl ModuleConfiguration for LinearConfig {
    type Module = Linear;

    fn load(self, variables: VarBuilder) -> impl Future<Output = Result<Linear>> {
        self.builder().load(variables)
    }
}
impl SerializableModule for Linear {
    type Config = LinearConfig;
    const KEY: &'static str = "clumsy.nn.linear";
    fn config(&self) -> &Self::Config {
        &self.config
    }
    fn spec(&self) -> Result<crate::ModuleSpec> {
        ensure!(!self.matmul_order, "the Linear recipe requires an [out, in] weight");
        crate::ModuleSpec::new(Self::KEY, Self::VERSION, self.config())
    }
    fn load(config: Self::Config, _: &ModuleRegistry, variables: VarBuilder) -> impl Future<Output = Result<Self>> {
        config.load(variables)
    }
}
