//! Checked convolution; numerical forward and adjoint work belongs to the conv family.
use crate::execution::family;
use crate::operation::record::SingleRule;
use crate::{
    Conv1dConfig,
    Conv2dConfig,
    ConvTranspose1dConfig,
    ConvTranspose2dConfig,
    DType,
    DynLayout,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
    spec::GradientServices,
};
use clumsy_compute::{
    BigDecimal,
    Entry,
};
use clumsy_kernels::conv::{
    PreparedConv1d,
    PreparedConv2d,
    PreparedConvTranspose1d,
    PreparedConvTranspose2d,
    arguments::{
        Conv1dArgs,
        Conv2dArgs,
        ConvTranspose1dArgs,
        ConvTranspose2dArgs,
    },
};
mod backward;

/// Convolution and max pooling share the same narrow first-order boundary.
pub(crate) fn narrow_gradient(
    inputs: &[&Tensor],
    operation: &'static str,
) -> Result<&'static crate::spec::GradientServices> {
    if inputs[0].dtype() == DType::BF16 {
        return family::bf16_gradient(inputs, operation);
    }
    for input in inputs {
        if let Some(node) = input.backprop()
            && node.gradient.dtype != DType::F32
        {
            return Err(TensorError::UnsupportedGradient {
                operation,
                expected: DType::F32,
                actual: node.gradient.dtype,
            }
            .into());
        }
    }
    Ok(crate::spec::services::<f32>())
}

/// Transposed NCHW cross-correlation with IOHW weights. Padding crops
/// `[[top,bottom],[left,right]]`; output padding extends bottom/right.
/// Spatial stride/dilation/output-padding are independent. F32/F64 graph VJP/JVP,
/// direct strided reads, no scatter atomics, zero insertion or scratch.
/// F16 and BF16 support first-order gradients only, as in [`conv1d`].
pub async fn conv_transpose2d(source: &Tensor, weight: &Tensor, config: ConvTranspose2dConfig) -> Result<Tensor> {
    Kind::Transposed2(config).apply(source, weight).await
}

/// Direct NCL/OIK cross-correlation on the input owner. Supports groups,
/// stride/dilation and explicit or causal zero padding; no kernel reversal.
/// Input and weights share dtype, may be strided, and remain unchanged.
/// A fresh dense output retains the input dtype. F16/BF16 accumulate in F32,
/// F32/F64 in their own type, and integers wrap. No valid window gives an
/// empty output; empty contractions initialize nonempty outputs to +0.
/// Matching F32/F64 graph VJP/JVP; mixed owners require auto-transfer permission.
/// Ordinary Conv1D also supports CPU DECIMAL128/512 with ordered products,
/// sums and matching graph VJP/JVP in the input dtype.
/// First-order F16 gradients require F32 cotangents; BF16 accepts BF16 or F32.
/// Execution follows the input owner; no encoded tensors or capture.
/// Dynamic providers require same-owner operands, 32-bit packet and padded
/// coordinates, and entries for each requested first-order gradient.
pub async fn conv1d(source: &Tensor, weight: &Tensor, config: Conv1dConfig) -> Result<Tensor> {
    Kind::Ordinary1(config).apply(source, weight).await
}

/// Direct NCHW/OIHW cross-correlation, without reversing kernel taps.
/// Per-axis strides/dilations and `[[top,bottom],[left,right]]` zero padding;
/// groups and all extents are checked before output allocation. Arbitrary
/// supported input strides/origins are read directly. Dot order is kernel
/// height, kernel width, input channel. Arithmetic, empty work and gradient
/// support match [`conv1d`] except for Decimal. Mixed CPU/CUDA/HIP weights require auto-transfer
/// permission and execute on the input owner.
pub async fn conv2d(source: &Tensor, weight: &Tensor, config: Conv2dConfig) -> Result<Tensor> {
    Kind::Ordinary2(config).apply(source, weight).await
}

/// Transposed NCL cross-correlation with IOK weights: the first weight axis
/// is input channels, the second output channels per group. Padding crops
/// `[left,right]`; output_padding selects a longer right boundary rather
/// than forcing extra values to zero. Empty spatial input or full cropping
/// yields zero length. Dot order, arithmetic and gradient support match
/// [`conv1d`] except for Decimal. Input and weight strides/origins are read directly.
pub async fn conv_transpose1d(source: &Tensor, weight: &Tensor, config: ConvTranspose1dConfig) -> Result<Tensor> {
    Kind::Transposed1(config).apply(source, weight).await
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Ordinary1(Conv1dConfig),
    Ordinary2(Conv2dConfig),
    Transposed1(ConvTranspose1dConfig),
    Transposed2(ConvTranspose2dConfig),
}

enum Prepared {
    Ordinary1(PreparedConv1d),
    Ordinary2(PreparedConv2d),
    Transposed1(PreparedConvTranspose1d),
    Transposed2(PreparedConvTranspose2d),
}
impl Prepared {
    fn output_layout(&self) -> &DynLayout {
        match self {
            Self::Ordinary1(p) => p.output_layout(),
            Self::Ordinary2(p) => p.output_layout(),
            Self::Transposed1(p) => p.output_layout(),
            Self::Transposed2(p) => p.output_layout(),
        }
    }
}

/// Both adjoints use the same two-axis packet, with a unit height for NCL.
struct Window {
    stride: [usize; 2],
    dilation: [usize; 2],
    padding: [[usize; 2]; 2],
    groups: usize,
    transposed: bool,
}

impl Kind {
    fn prepare(self, source: &Tensor, weight: &Tensor) -> Result<(Prepared, Window)> {
        let (x, w) = (source.layout(), weight.layout());
        let (prepared, window) = match self {
            Self::Ordinary1(c) => {
                let p = PreparedConv1d::new(x, w, c)?;
                let padding = p.padding();
                (
                    Prepared::Ordinary1(p),
                    Window {
                        stride: [1, c.stride],
                        dilation: [1, c.dilation],
                        padding: [[0; 2], padding],
                        groups: c.groups,
                        transposed: false,
                    },
                )
            }
            Self::Ordinary2(c) => (
                Prepared::Ordinary2(PreparedConv2d::new(x, w, c)?),
                Window {
                    stride: c.stride,
                    dilation: c.dilation,
                    padding: c.padding,
                    groups: c.groups,
                    transposed: false,
                },
            ),
            Self::Transposed1(c) => (
                Prepared::Transposed1(PreparedConvTranspose1d::new(x, w, c)?),
                Window {
                    stride: [1, c.stride],
                    dilation: [1, c.dilation],
                    padding: [[0; 2], c.padding],
                    groups: c.groups,
                    transposed: true,
                },
            ),
            Self::Transposed2(c) => (
                Prepared::Transposed2(PreparedConvTranspose2d::new(x, w, c)?),
                Window {
                    stride: c.stride,
                    dilation: c.dilation,
                    padding: c.padding,
                    groups: c.groups,
                    transposed: true,
                },
            ),
        };
        #[cfg(feature = "dynamic")]
        if let crate::DeviceRef::Dynamic(device) = source.device() {
            // Individual packet fields fitting u32 isn't enough. The padded
            // domain bounds both Axis projections, including the last stride
            // plus dilated tap. Transpose expands before cropping, not after.
            let domain = if window.transposed { prepared.output_layout() } else { x };
            for (axis, [before, after]) in window.padding.into_iter().rev().take(domain.rank() - 2).enumerate() {
                let len = domain.dim(domain.rank() - 1 - axis);
                if len + before + after > u32::MAX as usize {
                    return Err(crate::execution::dynamic::unsupported(
                        device,
                        "convolution padded extent",
                    ));
                }
            }
        }
        Ok((prepared, window))
    }

    async fn apply(self, source: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let attempt = self.on_owner(source, weight).await;
        crate::execution::or_last_resort(source, attempt, [source, weight], async |[input, weight]| {
            self.on_owner(&input, &weight).await
        })
        .await
    }

    async fn on_owner(self, source: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let operation = self.key();
        for input in [source, weight] {
            input.storage().require_dense(operation)?;
        }
        if source.dtype() != weight.dtype() {
            return Err(TensorError::DType {
                expected: source.dtype(),
                actual: weight.dtype(),
            }
            .into());
        }
        let gradient = backward::gradient(source, weight)?;
        crate::capture::reject("convolution capture is not implemented")?;
        let (prepared, _window) = self.prepare(source, weight)?;
        #[cfg(feature = "dynamic")]
        if let crate::DeviceRef::Dynamic(device) = source.device()
            && source.device().same_device(&weight.device())
            && let Some(seed) = gradient
        {
            _window.offered(device, source, weight, prepared.output_layout(), seed.dtype)?;
        }
        macro_rules! run {
            ($p:ident, $args:ident, $ty:ty) => {
                self.forward::<$ty, $args<$ty>>(source, weight, gradient, $p.output_layout(), |x, w, y| {
                    $p.bind(x, w, y)
                })
                .await
            };
        }
        macro_rules! types {
            ($($variant:ident => $ty:ty),+) => {match (source.dtype(), prepared) {
                (DType::DECIMAL128, Prepared::Ordinary1(p)) => run!(p, Conv1dArgs, BigDecimal<3>),
                (DType::DECIMAL512, Prepared::Ordinary1(p)) => run!(p, Conv1dArgs, BigDecimal<15>),
                $((DType::$variant, Prepared::Ordinary1(p)) => run!(p, Conv1dArgs, $ty),
                  (DType::$variant, Prepared::Ordinary2(p)) => run!(p, Conv2dArgs, $ty),
                  (DType::$variant, Prepared::Transposed1(p)) => run!(p, ConvTranspose1dArgs, $ty),
                  (DType::$variant, Prepared::Transposed2(p)) => run!(p, ConvTranspose2dArgs, $ty),)+
                (dtype, _) => Err(TensorError::UnsupportedOperation { operation, dtype }.into()),
            }};
        }
        types!(F32 => f32, F64 => f64, F16 => crate::F16, BF16 => crate::BF16, U8 => u8, U16 => u16, U32 => u32, I64 => i64)
    }

    async fn forward<T: TensorElement, A: Entry>(
        self,
        source: &Tensor,
        weight: &Tensor,
        gradient: Option<&'static GradientServices>,
        layout: &DynLayout,
        bind: impl Fn(*const T, *const T, *mut T) -> A,
    ) -> Result<Tensor> {
        let bytes = family::output_bytes(layout.numel(), size_of::<T>())?;
        let moved = family::prepare(
            family::Family::Conv,
            source,
            &[source, weight],
            bytes,
            A::KERNEL,
            self.key(),
        )
        .await?;
        let (source, weight) = moved
            .as_ref()
            .map_or((source, weight), |inputs| (&inputs[0], &inputs[1]));
        let inputs = &[source, weight];
        let allocation = match source.device() {
            #[cfg(feature = "dynamic")]
            crate::DeviceRef::Dynamic(device) => {
                // SAFETY: Prepared* validated the strided operands and output
                // domain. Binding applies each logical origin exactly once.
                let ([output], _) = unsafe {
                    family::launch_dynamic(
                        family::Family::Conv,
                        device,
                        inputs,
                        [(T::DTYPE, layout)],
                        (T::DTYPE, &[]),
                        |i, o, _| {
                            let args = bind(i[0].dense::<T>()?, i[1].dense::<T>()?, o[0].dense::<T>()?);
                            Ok(clumsy_compute::Passes::new((A::KERNEL, args), None))
                        },
                    )
                    .await?
                };
                output
            }
            _ => crate::execution::conv::launch(inputs, bytes, A::KERNEL, self.key(), |p, out| {
                bind(p[0] as *const T, p[1] as *const T, out as *mut T)
            })?,
        };
        // SAFETY: every convolution writes the complete fresh output, including
        // +0 for an empty contraction, before any subsequent owner reads it.
        let result = Tensor::from_storage(unsafe { Storage::initialized(T::DTYPE, allocation) }, layout.clone(), 0)?;
        match gradient {
            Some(gradient) => backward::record(result, source, weight, self, gradient),
            None => Ok(result),
        }
    }
}
