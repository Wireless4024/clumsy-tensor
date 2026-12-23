//! Conditional selection. Layouts and dtypes are validated before
//! allocation; the family helper retains every owner and applies byte offsets.
use crate::execution::family;
use crate::{
    DType,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_kernels::binary::prepare;
use clumsy_kernels::ternary::WhereArgs;
use clumsy_kernels::ternary::WhereKernel;
use futures_util::FutureExt;
mod backward;
mod clamp;
pub(crate) mod destination;

fn gradient(inputs: &[&Tensor], operation: &'static str) -> Result<Option<&'static crate::spec::GradientServices>> {
    if !crate::autograd::recording() || !inputs.iter().any(|t| t.requires_grad()) {
        return Ok(None);
    }
    if inputs[0].dtype() == DType::BF16 {
        return family::bf16_gradient(inputs, operation).map(Some);
    }
    for input in inputs {
        family::check_same_dtype(input, operation)?;
    }
    family::float_gradient(inputs[0].dtype(), operation).map(Some)
}

fn broadcast(inputs: &[&Tensor; 3]) -> Result<(crate::DynLayout, Vec<u64>)> {
    broadcast_layouts(inputs.map(Tensor::layout))
}

pub(crate) fn broadcast_layouts(inputs: [&crate::DynLayout; 3]) -> Result<(crate::DynLayout, Vec<u64>)> {
    let pair = prepare(inputs[1], inputs[2])?;
    let output = prepare(inputs[0], pair.output_layout())?.into_output_layout();
    let rank = output.rank();
    let mut axes = Vec::new();
    if output.numel() != 0
        && !inputs
            .iter()
            .all(|layout| layout.is_contiguous() && layout.dims().eq(output.dims()))
    {
        axes.extend(output.dims().map(|v| v as u64));
        for layout in inputs {
            let leading = rank - layout.rank();
            axes.extend((0..rank).map(|axis| {
                if axis < leading || layout.dim(axis - leading) == 1 {
                    0
                } else {
                    layout.stride(axis - leading) as u64
                }
            }));
        }
    }
    Ok((output, axes))
}

impl Tensor {
    /// Select values using a U8/U16/U32/I64 mask: zero selects `on_false`, any
    /// other integer selects `on_true`. Execution follows the true-value owner;
    /// mixed inputs require auto-transfer permission, including masks.
    /// The three shapes broadcast from the right. Selected bits are copied,
    /// including NaN payloads and signed zeros; no numeric mask conversion occurs.
    /// F32/F64 and registered decimal gradients select the same branch and reduce
    /// broadcast axes. BF16 first-order gradients route BF16 or F32 cotangents;
    /// broadcast sums use F32 before conversion to each branch's gradient dtype.
    /// For the wide signatures, graph VJP, JVP and Taylor retain value/seed histories;
    /// the fixed mask is saved metadata and has no gradient.
    /// This does not make unsafe arithmetic in other graph nodes lazy or safe.
    /// Captured execution remains unsupported.
    pub fn where_cond(&self, on_true: &Self, on_false: &Self) -> impl Future<Output = Result<Self>> {
        where_cond(self, on_true, on_false)
    }
}

async fn where_cond(mask: &Tensor, on_true: &Tensor, on_false: &Tensor) -> Result<Tensor> {
    let attempt = select_values(mask, on_true, on_false).await;
    crate::execution::or_last_resort(
        on_true,
        attempt,
        [mask, on_true, on_false],
        async |[mask, on_true, on_false]| select_values(&mask, &on_true, &on_false).await,
    )
    .await
}

async fn select_values(mask: &Tensor, on_true: &Tensor, on_false: &Tensor) -> Result<Tensor> {
    let inputs = [mask, on_true, on_false];
    for input in inputs {
        if input.quantization().is_some() {
            return Err(TensorError::EncodedOperation {
                operation: "where_cond",
            }
            .into());
        }
    }
    crate::capture::reject("where_cond capture is not implemented")?;
    if on_true.dtype() != on_false.dtype() {
        return Err(TensorError::DType {
            expected: on_true.dtype(),
            actual: on_false.dtype(),
        }
        .into());
    }
    let gradient = gradient(&[on_true, on_false], "where_cond")?;
    let (output, axes) = broadcast(&inputs)?;
    macro_rules! run {
        ($I:ty,$T:ty) => {{
            let bytes = family::output_bytes(output.numel(), size_of::<$T>())?;
            match on_true.device() {
                #[cfg(feature = "dynamic")]
                crate::DeviceRef::Dynamic(device) => {
                    match select_dynamic::<$I, $T>(device, &inputs, &output, &axes).await? {
                        Dynamic::Selected(result) => Ok(result),
                        Dynamic::Moved(moved) => {
                            return select_values(&moved[0], &moved[1], &moved[2]).boxed_local().await;
                        }
                    }
                }
                _ => {
                    if let Some(moved) = family::prepare(
                        family::Family::Ternary,
                        on_true,
                        &inputs,
                        bytes,
                        <$I as WhereKernel<$T>>::KERNEL,
                        "where_cond",
                    )
                    .await?
                    {
                        return select_values(&moved[0], &moved[1], &moved[2]).boxed_local().await;
                    }
                    select::<$I, $T>(&inputs, &output, &axes, bytes).await
                }
            }
        }};
    }
    macro_rules! values {
        ($I:ty) => {
            match on_true.dtype() {
                DType::F32 => run!($I, f32),
                DType::F64 => run!($I, f64),
                DType::DECIMAL128 => run!($I, clumsy_compute::BigDecimal<3>),
                DType::DECIMAL512 => run!($I, clumsy_compute::BigDecimal<15>),
                DType::F16 => run!($I, crate::F16),
                DType::BF16 => run!($I, crate::BF16),
                DType::U8 => run!($I, u8),
                DType::U16 => run!($I, u16),
                DType::U32 => run!($I, u32),
                DType::I64 => run!($I, i64),
                dtype => Err(TensorError::UnsupportedOperation {
                    operation: "where_cond values",
                    dtype,
                }
                .into()),
            }
        };
    }
    let result = match mask.dtype() {
        DType::U8 => values!(u8),
        DType::U16 => values!(u16),
        DType::U32 => values!(u32),
        DType::I64 => values!(i64),
        dtype => Err(TensorError::UnsupportedOperation {
            operation: "where_cond mask",
            dtype,
        }
        .into()),
    }?;
    let result = if let Some(gradient) = gradient {
        backward::record(result, mask, on_true, on_false, gradient)?
    } else {
        result
    };
    Ok(result)
}
/// What a dynamic device made of a selection.
#[cfg(feature = "dynamic")]
enum Dynamic {
    Selected(Tensor),
    /// Retry with the transferred operands so the rule saves values on the executing device.
    Moved(Vec<Tensor>),
}
/// Selection through the ternary family's entries on a dynamic device. With
/// mixed owners the device is asked whether it takes the launch before any
/// operand moves to it.
#[cfg(feature = "dynamic")]
async fn select_dynamic<I: TensorElement + WhereKernel<T>, T: TensorElement>(
    device: &crate::DynamicDevice,
    inputs: &[&Tensor; 3],
    layout: &crate::DynLayout,
    axes: &[u64],
) -> Result<Dynamic> {
    use crate::execution::dynamic;
    let plan = dynamic::ternary_entry(layout, axes, I::CONTIGUOUS, I::INLINE_GRID_STRIDE1);
    let len = layout.numel();
    let bind = |inputs: &[crate::operation::kernel::Input<'_>], outputs: &[crate::operation::kernel::Output<'_>]| {
        let args = WhereArgs::new(
            inputs[0].after_packing::<I>(plan.pack)?,
            inputs[1].after_packing::<T>(plan.pack)?,
            inputs[2].after_packing::<T>(plan.pack)?,
            outputs[0].dense::<T>()?,
            len,
        );
        Ok(match plan.inline {
            Some(axes) => args.with_inline(axes),
            None => args,
        })
    };
    // SAFETY: the where entries initialize every output value from the selected operand.
    unsafe { launch_dynamic::<T, _>(device, "where_cond", inputs[1], inputs, layout, &plan, bind).await }
}

/// # Safety
/// `bind` describes the prepared operands of `plan.entry`, which must initialize
/// the full dense output of type T for every admitted layout.
#[cfg(feature = "dynamic")]
async unsafe fn launch_dynamic<T: TensorElement, A>(
    device: &crate::DynamicDevice,
    operation: &'static str,
    target: &Tensor,
    inputs: &[&Tensor; 3],
    layout: &crate::DynLayout,
    plan: &crate::execution::dynamic::TernaryPlan<A>,
    bind: impl FnOnce(&[crate::operation::kernel::Input<'_>], &[crate::operation::kernel::Output<'_>]) -> Result<A>,
) -> Result<Dynamic> {
    use crate::execution::dynamic;
    if !inputs.iter().all(|value| value.device().same_device(&target.device())) {
        crate::transfer::check_implicit_inputs(operation, target, inputs)?;
        dynamic::ternary_preflight::<_, T>(device, inputs, layout, plan, bind)?;
        let mut moved = Vec::with_capacity(inputs.len());
        for value in inputs {
            moved.push(
                crate::transfer::prepare_input(value, target.device())
                    .await?
                    .into_owned(),
            );
        }
        return Ok(Dynamic::Moved(moved));
    }
    // SAFETY: the caller supplied the checked entry and packet for this layout.
    let allocation = unsafe { dynamic::ternary::<_, T>(device, inputs, layout, plan, bind).await? };
    // SAFETY: the launch above initialized all `len` values of its fresh output.
    let storage = unsafe { Storage::initialized(T::DTYPE, allocation) };
    Tensor::from_storage(storage, layout.clone(), 0).map(Dynamic::Selected)
}
async fn select<I: TensorElement + WhereKernel<T>, T: TensorElement>(
    inputs: &[&Tensor; 3],
    layout: &crate::DynLayout,
    axes: &[u64],
    bytes: usize,
) -> Result<Tensor> {
    let allocation = family::map_ternary(
        inputs,
        layout,
        axes,
        bytes,
        I::KERNEL,
        family::Ternary::Where,
        |p, out, len, axes| {
            let mut args = WhereArgs::new(p[0] as *const I, p[1] as *const T, p[2] as *const T, out as *mut T, len);
            args.axes = axes;
            args
        },
    )
    .await?;
    // SAFETY: where writes every element of the fresh dense allocation, before
    // returning on CPU or enqueued on the inputs' owner stream.
    Tensor::from_storage(unsafe { Storage::initialized(T::DTYPE, allocation) }, layout.clone(), 0)
}
