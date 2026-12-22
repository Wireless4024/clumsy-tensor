//! Parameter-explicit normalization through the ordinary extensible operation boundary.
//! Convenience functions prepare mixed owners before invoking the typed operation;
//! direct `operation::invoke` requires inputs on one owner. Both preserve the shared
//! F32/F64 kernels, dtype boundaries, VJP and forward-mode rules.
use super::*;
use crate::operation::{
    self,
    Forward,
    ForwardContext,
    Operation,
    Saved,
    TensorOperation,
    Vjp,
};
use crate::operation::{
    BackwardContext,
    Contribution,
};
use crate::{
    GradientSpec,
    OutputSpec,
    StorageFormat,
    ValueSpec,
};
use anyhow::{
    Context,
    ensure,
};

/// Reuse the scalar configuration encoding so JSON never replaces epsilon with null.
pub mod epsilon {
    use serde::{
        Deserialize,
        Serialize,
    };
    pub fn serialize<S: serde::Serializer>(eps: &f64, serializer: S) -> core::result::Result<S::Ok, S::Error> {
        clumsy_compute::Literal::f64(*eps).serialize(serializer)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(deserializer: D) -> core::result::Result<f64, D::Error> {
        clumsy_compute::Literal::deserialize(deserializer)?
            .get()
            .map_err(serde::de::Error::custom)
    }
}

/// Layer normalization over the last dimension. The affine multiply-add is fused.
/// Every execution schedule uses one-pass Welford statistics.
/// BF16 inputs and affine parameters use F32 working values,
/// then round once to BF16. BF16 supports first-order reverse differentiation
/// with BF16 or F32 cotangents.
/// Empty inputs preserve shape and dtype and retain no normalization statistics.
/// Shader execution supports F32, BF16 and device-enabled F64 for fewer than
/// 2^31 values. The selected row and gradient workgroups must fit the device.
pub async fn layer_norm(input: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> Result<Tensor> {
    let attempt = async {
        let inputs = prepare_inputs([input, weight, bias], "layer_norm").await?;
        operation::invoke(LayerNorm { eps }, &inputs).await
    }
    .await;
    crate::execution::or_last_resort(input, attempt, [input, weight, bias], async |[input, weight, bias]| {
        layer_norm(&input, &weight, &bias, eps).await
    })
    .await
}
/// RMS normalization: `x * rsqrt(mean(x * x) + eps) * weight` over the last dimension.
/// BF16 uses F32 working values and rounds to BF16 before the weight multiply.
/// Its first-order VJP retains that rounding boundary and the declared BF16/F32 cotangents.
/// Shader execution supports F32, BF16 and device-enabled F64 for fewer than 2^31 values.
pub async fn rms_norm(input: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let attempt = async {
        let inputs = prepare_inputs([input, weight], "rms_norm").await?;
        operation::invoke(RmsNorm { eps }, &inputs).await
    }
    .await;
    crate::execution::or_last_resort(input, attempt, [input, weight], async |[input, weight]| {
        rms_norm(&input, &weight, eps).await
    })
    .await
}

/// RMS normalization with a unit-offset scale. Widen both operands to F32,
/// normalize and multiply by `weight + 1` in F32, then cast to the input dtype.
/// Unlike ordinary BF16 [`rms_norm`], there is no rounding before the multiply.
/// Tracked inputs and capture use the differentiable composition.
pub async fn rms_norm_unit_offset(input: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = input.device()
        && input.device().same_device(&weight.device())
        && !crate::capture::is_recording_session()
        && [input, weight].iter().all(|t| {
            t.format() == StorageFormat::Dense(DType::BF16) && t.layout().is_contiguous() && !t.requires_grad()
        })
    {
        validate(&[input, weight].map(ValueSpec::of))?;
        let layout = crate::DynLayout::contiguous(input.layout())?;
        let entry = clumsy_kernels::reduce::exports::clumsy_rmsnorm_unit_offset_bf16_workgroup::TYPED;
        if let Some(allocation) = rms_workgroup(device, input, weight, &layout, eps as f32, entry).await? {
            // SAFETY: the admitted workgroup writes every element of this fresh dense output.
            let storage = unsafe { Storage::initialized(DType::BF16, allocation) };
            return Tensor::from_storage(storage, layout, 0);
        }
    }
    let scale = weight.to_dtype(DType::F32).await?.add_scalar(1f32).await?;
    rms_norm(&input.to_dtype(DType::F32).await?, &scale, eps)
        .await?
        .to_dtype(input.dtype())
        .await
}

fn validate<const N: usize>(inputs: &[ValueSpec; N]) -> Result<()> {
    let input = &inputs[0];
    if !matches!(input.dtype, DType::BF16 | DType::F32 | DType::F64) {
        return Err(TensorError::UnsupportedOperation {
            operation: if N == 3 { "layer_norm" } else { "rms_norm" },
            dtype: input.dtype,
        }
        .into());
    }
    if input.layout.rank() == 0 {
        return Err(TensorError::Layout(LayoutError::RankMismatch).into());
    }
    let cols = input.layout.dim(input.layout.rank() - 1);
    for (i, value) in inputs.iter().enumerate() {
        ensure!(
            value.format == StorageFormat::Dense(value.dtype),
            "normalization input {i} must remain dense"
        );
        if value.dtype != input.dtype {
            return Err(TensorError::DType {
                expected: input.dtype,
                actual: value.dtype,
            }
            .into());
        }
        if i != 0 && !value.layout.dims().eq([cols]) {
            return Err(TensorError::ShapeMismatch.into());
        }
    }
    Ok(())
}
async fn prepare_inputs<const N: usize>(inputs: [&Tensor; N], name: &'static str) -> Result<[Tensor; N]> {
    validate(&inputs.map(ValueSpec::of))?;
    if inputs[0].dtype() == DType::BF16 && crate::autograd::recording() && inputs.iter().any(|v| v.requires_grad()) {
        family::bf16_gradient(&inputs, name)?;
    } else {
        family::track_values(&inputs, name)?;
    }
    let input = inputs[0];
    macro_rules! prepare_parameters {
        ($T:ty) => {{
            if N == 3 {
                let vector = <$T as RowKernel>::LAYERNORM_VECTOR;
                let entries = [
                    <$T as RowKernel>::LAYERNORM_MOMENTS,
                    <$T as RowKernel>::LAYERNORM_AFFINE,
                    vector.unwrap_or(<$T as RowKernel>::LAYERNORM_MOMENTS),
                ];
                family::prepare_entries(
                    family::Family::Reduce,
                    input,
                    &inputs,
                    output_bytes(input.numel(), size_of::<$T>())?,
                    &entries[..2 + usize::from(vector.is_some())],
                    name,
                )
                .await?
            } else {
                family::prepare(
                    family::Family::Reduce,
                    input,
                    &inputs,
                    output_bytes(input.numel(), size_of::<$T>())?,
                    <$T as RowKernel>::RMSNORM,
                    name,
                )
                .await?
            }
        }};
    }
    let moved = match input.dtype() {
        DType::F32 => prepare_parameters!(f32),
        DType::F64 => prepare_parameters!(f64),
        DType::BF16 if N == 3 => prepare_parameters!(f32),
        DType::BF16 => {
            family::prepare(
                family::Family::Reduce,
                input,
                &inputs,
                output_bytes(input.numel(), size_of::<clumsy_compute::BF16>())?,
                clumsy_kernels::reduce::exports::clumsy_rmsnorm_bf16::TYPED,
                name,
            )
            .await?
        }
        _ => unreachable!(),
    };
    match moved {
        Some(values) => values
            .try_into()
            .map_err(|_| anyhow::anyhow!("normalization preparation changed input count")),
        None => Ok(inputs.map(Tensor::clone)),
    }
}
fn resolve<const N: usize>(inputs: &[ValueSpec; N], gradients: &[Option<GradientSpec>; N]) -> Result<[OutputSpec; 1]> {
    validate(inputs)?;
    let input = &inputs[0];
    let dims = input.layout.dims().collect::<Vec<_>>();
    for (value, gradient) in inputs.iter().zip(gradients) {
        ensure!(
            value.owner.same_device(&input.owner),
            "normalization owner mismatch; prepare inputs before invoke"
        );
        ensure!(
            gradient
                .as_ref()
                .is_none_or(|g| g.dtype() == input.dtype || (input.dtype == DType::BF16 && g.dtype() == DType::F32)),
            "normalization requires matching cotangents or BF16 values with F32 cotangents"
        );
    }
    #[cfg(feature = "dynamic")]
    if let crate::Device::Dynamic(device) = &input.owner
        && input.layout.numel() > i32::MAX as usize
    {
        return Err(crate::execution::dynamic::unsupported(
            device,
            "shader normalization requires fewer than 2^31 values",
        ));
    }
    if input.dtype == DType::BF16 {
        let gradient = if gradients.iter().flatten().any(|g| g.dtype() == DType::F32) {
            GradientSpec::dense::<f32>(&dims, input.owner.clone())?
        } else {
            GradientSpec::dense::<crate::BF16>(&dims, input.owner.clone())?
        };
        #[cfg(feature = "dynamic")]
        if N == 2
            && let crate::Device::Dynamic(device) = &input.owner
            && !input.layout.is_empty()
            && gradients.iter().any(Option::is_some)
        {
            let admit = if gradient.dtype() == DType::F32 {
                backward::admit_rms_bf16::<f32>
            } else {
                backward::admit_rms_bf16::<crate::BF16>
            };
            admit(device, &input.layout, gradients[0].as_ref(), gradients[1].is_some())?;
        }
        return Ok([OutputSpec {
            value: ValueSpec::dense::<clumsy_compute::BF16>(&dims, input.owner.clone())?,
            cotangent: Some(gradient),
        }]);
    }
    let (value, gradient) = match input.dtype {
        DType::F32 => (
            ValueSpec::dense::<f32>(&dims, input.owner.clone())?,
            GradientSpec::dense::<f32>(&dims, input.owner.clone())?,
        ),
        DType::F64 => (
            ValueSpec::dense::<f64>(&dims, input.owner.clone())?,
            GradientSpec::dense::<f64>(&dims, input.owner.clone())?,
        ),
        _ => unreachable!(),
    };
    Ok([OutputSpec {
        value,
        cotangent: Some(gradient),
    }])
}
#[cfg(feature = "dynamic")]
async fn layer_dynamic<T: TensorElement + RowKernel>(
    device: &crate::DynamicDevice,
    inputs: &[&Tensor],
    layout: &crate::DynLayout,
    eps: T,
    save_statistics: bool,
) -> Result<(Allocation, Option<Allocation>)> {
    let source = inputs[0];
    let (rows, cols) = rows_and_cols(source);
    let plan = clumsy_kernels::reduce::LayerNormPlan::new(rows, cols)?;
    let bytes = output_bytes(rows, size_of::<T>())?;
    // SAFETY: validation and packing provide rows*cols source and
    // output values and cols affine parameters. Each statistic has
    // its own rows-element storage. The vector pass writes all three
    // arrays, or moments initializes both statistics before affine.
    let ([output], planes) = unsafe {
        family::launch_dynamic(
            family::Family::Reduce,
            device,
            inputs,
            [(T::DTYPE, layout)],
            (T::DTYPE, &[bytes, bytes]),
            |i, o, s| {
                Ok(plan.bind_statistics(
                    i[0].dense::<T>()?,
                    i[1].dense()?,
                    i[2].dense()?,
                    o[0].dense()?,
                    [s[0].pointer()?, s[1].pointer()?],
                    eps,
                ))
            },
        )
        .await?
    };
    // The shaders need disjoint writable roots. Only after submission
    // can we pack their exact Welford values into the shared [2, rows] save.
    let statistics = if save_statistics && rows != 0 {
        let planes: [Allocation; 2] = planes
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected two LayerNorm statistics planes"))?;
        let mut packed = Allocation::new_format(
            output_bytes(plan.scratch_len(), size_of::<T>())?,
            StorageFormat::Dense(T::DTYPE),
            source.device(),
        )
        .await?;
        for (i, plane) in planes.into_iter().enumerate() {
            let value = Tensor::from_storage(
                // SAFETY: both schedules initialized every row of each plane.
                unsafe { Storage::initialized(T::DTYPE, plane) },
                crate::DynLayout::contiguous(&[rows])?,
                0,
            )?;
            crate::data::copy_into(&value, &mut packed, i * rows).await?;
        }
        Some(packed)
    } else {
        None
    };
    Ok((output, statistics))
}

async fn forward<const N: usize>(
    inputs: &[Tensor; N],
    eps: f64,
    name: &'static str,
    save_statistics: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let output_dtype = inputs[0].dtype();
    let dtype = if N == 3 && output_dtype == DType::BF16 {
        DType::F32
    } else {
        output_dtype
    };
    let source = inputs[0].to_dtype(dtype).await?.contiguous().await?;
    let weight = inputs[1].to_dtype(dtype).await?.contiguous().await?;
    let bias = if N == 3 {
        Some(inputs[2].to_dtype(dtype).await?.contiguous().await?)
    } else {
        None
    };
    let (rows, cols) = rows_and_cols(&source);
    // A contiguous view can keep arbitrary singleton or empty-axis strides.
    // The fresh result has the canonical dense layout declared by resolve.
    let output_layout = crate::DynLayout::contiguous(source.layout())?;
    let mut inputs = vec![&source, &weight];
    if let Some(bias) = &bias {
        inputs.push(bias);
    }
    let (allocation, statistics) = match (source.device(), source.dtype()) {
        #[cfg(feature = "dynamic")]
        (crate::DeviceRef::Dynamic(device), DType::F32) if N == 3 => {
            layer_dynamic(device, &inputs, &output_layout, eps as f32, save_statistics).await?
        }
        #[cfg(feature = "dynamic")]
        (crate::DeviceRef::Dynamic(device), DType::F64) if N == 3 => {
            layer_dynamic(device, &inputs, &output_layout, eps, save_statistics).await?
        }
        #[cfg(feature = "dynamic")]
        (crate::DeviceRef::Dynamic(device), dtype) if N == 2 => {
            use clumsy_kernels::reduce::exports;
            let allocation = match dtype {
                DType::F32 => {
                    rms_rows(
                        device,
                        &source,
                        &weight,
                        &output_layout,
                        eps as f32,
                        f32::RMSNORM,
                        Some(exports::clumsy_rmsnorm_f32_workgroup::TYPED),
                    )
                    .await?
                }
                DType::BF16 => {
                    rms_rows(
                        device,
                        &source,
                        &weight,
                        &output_layout,
                        eps as f32,
                        exports::clumsy_rmsnorm_bf16::TYPED,
                        Some(exports::clumsy_rmsnorm_bf16_workgroup::TYPED),
                    )
                    .await?
                }
                DType::F64 => rms_rows(device, &source, &weight, &output_layout, eps, f64::RMSNORM, None).await?,
                _ => unreachable!(),
            };
            (allocation, None)
        }
        (_, DType::F32) => launch_norm::<f32>(&inputs, rows, cols, eps, N == 3, name)?,
        (_, DType::F64) => launch_norm::<f64>(&inputs, rows, cols, eps, N == 3, name)?,
        (_, DType::BF16) => launch_norm_native(
            &inputs,
            rows,
            cols,
            eps as f32,
            clumsy_kernels::reduce::exports::clumsy_rmsnorm_bf16::TYPED,
            name,
        )
        .map(|output| (output, None))?,
        _ => unreachable!(),
    };
    let output = Tensor::from_storage(
        // SAFETY: every launch path returns a fresh allocation of source numel values; the layer/RMS norm
        // entries (row, moments+affine or BF16) write all rows*cols outputs of the contiguous source, inline
        // on CPU, enqueued on the source owner's stream or submitted to its dynamic device.
        unsafe { Storage::initialized(source.dtype(), allocation) },
        output_layout,
        0,
    )?;
    let statistics = statistics
        .filter(|_| save_statistics)
        .map(|allocation| {
            Tensor::from_storage(
                // SAFETY: the plan or both device copies initialized both
                // arrays with the exact statistics used by forward.
                unsafe { Storage::initialized(source.dtype(), allocation) },
                crate::DynLayout::contiguous(&[2, rows])?,
                0,
            )
        })
        .transpose()?;
    Ok((output.to_dtype(output_dtype).await?, statistics))
}

/// Managed primal saves shared by the two normalization signatures.
pub struct Backward {
    input: Saved,
    weight: Saved,
    bias: Option<Saved>,
    statistics: Option<Saved>,
    eps: f64,
    narrow: bool,
}
macro_rules! normalization {
    ($op:ident,$arity:literal,$key:literal,$name:literal,$ports:expr) => {
        #[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct $op {
            #[serde(with = "epsilon")]
            pub eps: f64,
        }
        impl Operation for $op {
            const KEY: &'static str = $key;
            const INPUTS: &'static [&'static str] = $ports;
        }
        impl clumsy_compute::ops::OperationConfig for $op {
            type Config = Self;
            type Error = core::convert::Infallible;
            fn config(&self) -> Self {
                *self
            }
            fn from_config(config: Self) -> core::result::Result<Self, Self::Error> {
                Ok(config)
            }
        }
        impl TensorOperation<$arity, 1> for $op {
            type Output = Tensor;
            type Backward = Backward;
            fn shape_rule(&self) -> crate::capture::ShapeRule {
                crate::capture::ShapeRule::Normalize
            }
            fn resolve(
                &self,
                inputs: &[ValueSpec; $arity],
                gradients: &[Option<GradientSpec>; $arity],
            ) -> Result<[OutputSpec; 1]> {
                resolve(inputs, gradients)
            }
            async fn forward(
                self,
                inputs: &[Tensor; $arity],
                cx: ForwardContext<'_>,
            ) -> Result<Forward<Tensor, Backward>> {
                let save_statistics = cx.recording() && (inputs[0].requires_grad() || inputs[1].requires_grad());
                let (output, statistics) = forward(inputs, self.eps, $name, save_statistics).await?;
                cx.finish(output, |save| {
                    Ok(Backward {
                        input: save.input(0)?,
                        weight: save.input(1)?,
                        bias: if $arity == 3 { Some(save.input(2)?) } else { None },
                        statistics: statistics.as_ref().map(|value| save.auxiliary(value)),
                        eps: self.eps,
                        narrow: inputs[0].dtype() == DType::BF16,
                    })
                })
            }
        }
    };
}
normalization!(RmsNorm, 2, "clumsy.function.rms_norm", "rms_norm", &["input", "weight"]);
normalization!(
    LayerNorm,
    3,
    "clumsy.function.layer_norm",
    "layer_norm",
    &["input", "weight", "bias"]
);

impl<const N: usize> Vjp<N, 1> for Backward {
    fn supports_graph(&self) -> bool {
        !self.narrow
    }
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [grad]: &[Option<&Tensor>; 1],
        needed: [bool; N],
    ) -> Result<[Contribution; N]> {
        let mut result = core::array::from_fn(|i| {
            if needed[i] {
                Contribution::Zero
            } else {
                Contribution::Unrequested
            }
        });
        let Some(grad) = grad else {
            return Ok(result);
        };
        let input = cx.value(&self.input)?;
        let weight = cx.value(&self.weight)?;
        let statistics = if needed[0] || needed[1] {
            self.statistics
                .as_ref()
                .map(|value| cx.auxiliary_primal(value))
                .transpose()?
        } else {
            None
        };
        // LayerNorm shares its F32 cotangent across all requested adjoints.
        // BF16 RMSNorm retains the incoming dtype for its rounding boundaries.
        let widened = if self.narrow && N == 3 && needed.iter().any(|&needed| needed) {
            Some(grad.to_dtype(DType::F32).await?)
        } else {
            None
        };
        let grad = widened.as_ref().unwrap_or(grad);
        let (dx, dw) = if !needed[0] && !needed[1] {
            (None, None)
        } else if self.narrow && N == 3 {
            let input_f32 = input.to_dtype(DType::F32).await?;
            let weight_f32 = weight.to_dtype(DType::F32).await?;
            let (dx, dw) = backward::normalise(
                &input_f32,
                &weight_f32,
                grad,
                statistics.as_ref(),
                self.eps,
                true,
                needed[0],
                needed[1],
            )
            .await?;
            let dx = match dx {
                Some(value) => Some(
                    value
                        .to_dtype(input.gradient_spec().context("LayerNorm input cotangent")?.dtype())
                        .await?,
                ),
                None => None,
            };
            let dw = match dw {
                Some(value) => Some(
                    value
                        .to_dtype(weight.gradient_spec().context("LayerNorm weight cotangent")?.dtype())
                        .await?,
                ),
                None => None,
            };
            (dx, dw)
        } else if self.narrow {
            backward::rms_bf16(&input, &weight, grad, self.eps, needed[0], needed[1]).await?
        } else {
            backward::normalise(
                &input,
                &weight,
                grad,
                statistics.as_ref(),
                self.eps,
                N == 3,
                needed[0],
                needed[1],
            )
            .await?
        };
        result[0] = dx.map_or(Contribution::Unrequested, Contribution::Value);
        result[1] = dw.map_or(Contribution::Unrequested, Contribution::Value);
        if N == 3 && needed[2] {
            let bias = cx.value(self.bias.as_ref().context("LayerNorm bias save")?)?;
            result[2] = Contribution::Value(
                crate::reduce::sum_to_shape(grad, &weight.shape())
                    .await?
                    .to_dtype(bias.gradient_spec().context("LayerNorm bias cotangent")?.dtype())
                    .await?,
            );
        }
        Ok(result)
    }
}
impl<const N: usize> crate::operation::Jvp<N, 1> for Backward {
    fn supports_graph(&self) -> bool {
        !self.narrow
    }
    async fn tangents(
        &self,
        cx: &crate::operation::DerivativeContext<'_>,
        tangents: &[Option<&Tensor>; N],
    ) -> Result<[Option<Tensor>; 1]> {
        ensure!(
            !self.narrow,
            "BF16 normalization supports first-order reverse differentiation only"
        );
        let statistics = if tangents[0].is_some() || tangents[1].is_some() {
            self.statistics
                .as_ref()
                .map(|value| cx.auxiliary_primal(value))
                .transpose()?
        } else {
            None
        };
        Ok([backward::normalise_tangent(
            &cx.value(&self.input)?,
            &cx.value(&self.weight)?,
            tangents,
            statistics.as_ref(),
            self.eps,
        )
        .await?])
    }
}
