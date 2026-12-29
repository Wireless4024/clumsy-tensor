//! Channels-first convolutions. Tensor owns spatial arithmetic and derivatives;
//! the layer owns parameter layout, bias rounding and pointwise projections.
use crate::{
    Conv1dConfig,
    Conv1dPadding,
    Conv2dConfig,
    ConvTranspose1dConfig,
    DType,
    ExecutionGroup,
    ModuleImpl,
    PointwiseLora,
    QuantizedFormat,
    Result,
    Tensor,
    VarBuilder,
    Weight,
};
use anyhow::ensure;
use clumsy_tensor::operation::spatial;

/// Kernel extent and spatial configuration. Transposed weights use IOK rather than OIK.
#[derive(Debug, Clone, Copy)]
pub enum ConvKernel {
    D1(usize, Conv1dConfig),
    D2([usize; 2], Conv2dConfig),
    Transpose1d(usize, ConvTranspose1dConfig),
}

impl ConvKernel {
    // A channel residual can use the original input only when every output
    // position corresponds to the same position in that input.
    fn pointwise(self) -> bool {
        match self {
            Self::D1(1, c) => {
                c.groups == 1
                    && c.stride == 1
                    && matches!(c.padding, Conv1dPadding::Causal | Conv1dPadding::Explicit([0, 0]))
            }
            Self::D2([1, 1], c) => c.groups == 1 && c.stride == [1; 2] && c.padding == [[0; 2]; 2],
            _ => false,
        }
    }
}

/// By default load a dense kernel and bias and add in the input dtype.
#[derive(Clone, Copy, Debug)]
pub struct ConvOptions {
    pub bias: bool,
    /// For BF16, keep the CPU convolution and bias in F32 until the final cast.
    /// Native GPUs still materialize the convolution before bias, matching cuDNN.
    pub widen_cpu: bool,
    /// Allow a selected pointwise QAT master or its packed deployment at this scope.
    pub pointwise_encoding: bool,
}

impl Default for ConvOptions {
    fn default() -> Self {
        Self {
            bias: true,
            widen_cpu: false,
            pointwise_encoding: false,
        }
    }
}

/// NCL or NCHW convolution over F32 or BF16 weights. Dense pointwise
/// projections participate in placement LoRA at the layer's own scope.
#[derive(Debug)]
pub struct Conv {
    kernel: ConvKernel,
    weight: Weight,
    bias: Option<Weight>,
    widen_cpu: bool,
    pointwise_format: Option<QuantizedFormat>,
    adapter: Option<PointwiseLora>,
    group: Option<ExecutionGroup>,
}

impl Conv {
    /// Load `weight` and optional `bias` as one group. A fresh builder initializes both to zero.
    pub async fn load(
        input: usize,
        output: usize,
        kernel: ConvKernel,
        options: ConvOptions,
        variables: VarBuilder,
    ) -> Result<Self> {
        let (kind, groups) = match kernel {
            ConvKernel::D1(_, c) => ("conv", c.groups),
            ConvKernel::D2(_, c) => ("conv", c.groups),
            ConvKernel::Transpose1d(_, c) => ("conv_transpose", c.groups),
        };
        ensure!(
            groups > 0 && input.is_multiple_of(groups) && output.is_multiple_of(groups),
            "convolution groups must divide input and output channels"
        );
        ensure!(
            matches!(variables.dtype(), DType::F32 | DType::BF16),
            "convolution weights must be F32 or BF16"
        );
        let shape: &[usize] = match kernel {
            ConvKernel::D1(k, _) => &[output, input / groups, k],
            ConvKernel::D2([h, w], _) => &[output, input / groups, h, w],
            ConvKernel::Transpose1d(k, _) => &[input, output / groups, k],
        };
        variables
            .with_group(kind, async |v| {
                let mut weight = v.get_weight(shape, "weight", Default::default()).await?;
                let pointwise_format = if options.pointwise_encoding {
                    ensure!(
                        kernel.pointwise(),
                        "encoded convolution requires a pointwise projection"
                    );
                    weight.bind_pointwise_weight(v.prefix())?
                } else {
                    ensure!(!weight.is_quantized(), "convolution requires a dense weight");
                    None
                };
                let bias = if options.bias {
                    let bias = v.get_weight(&[output], "bias", Default::default()).await?;
                    ensure!(!bias.is_quantized(), "convolution bias must be dense");
                    Some(bias)
                } else {
                    None
                };
                let adapter = if kernel.pointwise() && pointwise_format.is_none() {
                    PointwiseLora::declare(v.prefix(), &weight)?
                } else {
                    None
                };
                Ok(Self {
                    kernel,
                    weight,
                    bias,
                    widen_cpu: options.widen_cpu,
                    pointwise_format,
                    adapter,
                    group: v.execution_group()?,
                })
            })
            .await
    }

    pub fn weight(&self) -> &Weight {
        &self.weight
    }

    /// Includes a training master that needs a decoded operand during forward.
    pub fn pointwise_format(&self) -> Option<QuantizedFormat> {
        self.pointwise_format
    }
}

impl ModuleImpl for Conv {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    fn execution_group(&self) -> Option<&ExecutionGroup> {
        self.group.as_ref()
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, _train: bool) -> Result<Tensor> {
        ensure!(
            input.dtype() == self.weight.dtype(),
            "convolution input and weight dtypes must match"
        );
        let dtype = if self.widen_cpu && input.device().native_gpu().is_none() {
            DType::F32
        } else {
            input.dtype()
        };
        let weight = self.weight.prepared()?;
        let kernel: &Tensor = if let Some(format) = self.pointwise_format {
            &clumsy_tensor::quantized::pointwise_weight(&weight, format).await?
        } else {
            &weight
        };
        let x = input.to_dtype(dtype).await?;
        let w = kernel.to_dtype(dtype).await?;
        let mut result = match self.kernel {
            ConvKernel::D1(_, c) => spatial::conv1d(&x, &w, c).await?,
            ConvKernel::D2(_, c) => spatial::conv2d(&x, &w, c).await?,
            ConvKernel::Transpose1d(_, c) => spatial::conv_transpose1d(&x, &w, c).await?,
        };
        if let Some(bias) = &self.bias {
            let bias = bias.prepared()?.to_dtype(dtype).await?;
            let shape = [1, bias.numel(), 1, 1];
            result = result.add(&bias.reshape(&shape[..result.rank()])?).await?;
        }
        let output = result.to_dtype(input.dtype()).await?;
        match &self.adapter {
            Some(adapter) => adapter.apply(input, output).await,
            None => Ok(output),
        }
    }
}
