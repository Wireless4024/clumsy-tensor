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
    let pair = prepare(inputs[1].layout(), inputs[2].layout())?;
    let output = prepare(inputs[0].layout(), pair.output_layout())?.into_output_layout();
    let rank = output.rank();
    let mut axes = Vec::new();
    if output.numel() != 0
        && !inputs
            .iter()
            .all(|input| input.layout().is_contiguous() && input.layout().dims().eq(output.dims()))
    {
        axes.extend(output.dims().map(|v| v as u64));
        for input in inputs {
            let layout = input.layout();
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
    pub async fn where_cond(&self, on_true: &Self, on_false: &Self) -> Result<Self> {
        let attempt = self.select_values(on_true, on_false).await;
        crate::execution::or_last_resort(
            on_true,
            attempt,
            [self, on_true, on_false],
            async |[mask, on_true, on_false]| Box::pin(mask.where_cond(&on_true, &on_false)).await,
        )
        .await
    }
    async fn select_values(&self, on_true: &Self, on_false: &Self) -> Result<Self> {
        let inputs = [self, on_true, on_false];
        for input in inputs {
            if input.is_quantized() {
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
                                return Box::pin(moved[0].select_values(&moved[1], &moved[2])).await;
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
                            return Box::pin(moved[0].select_values(&moved[1], &moved[2])).await;
                        }
                        select::<$I, $T>(&inputs, &output, &axes)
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
        let result = match self.dtype() {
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
            backward::record(result, self, on_true, on_false, gradient)?
        } else {
            result
        };
        Ok(result)
    }
}
/// What a dynamic device made of a selection.
#[cfg(feature = "dynamic")]
enum Dynamic {
    Selected(Tensor),
    /// The inputs on the true values' device, which their owners did not
    /// share; the selection runs again from these.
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
    let (entry, inline) = dynamic::ternary_entry(
        device,
        "where_cond on layouts its packet cannot carry inline with 32-bit extents and strides",
        layout,
        axes,
        I::CONTIGUOUS,
        I::INLINE_GRID_STRIDE1,
    )?;
    let len = layout.numel();
    let bind = |inputs: &[crate::operation::kernel::Input<'_>], outputs: &[crate::operation::kernel::Output<'_>]| {
        let args = WhereArgs::new(
            inputs[0].dense::<I>()?,
            inputs[1].dense::<T>()?,
            inputs[2].dense::<T>()?,
            outputs[0].dense::<T>()?,
            len,
        );
        Ok(match inline {
            Some(axes) => args.with_inline(axes),
            None => args,
        })
    };
    let target = inputs[1];
    if !inputs.iter().all(|value| value.device().same_device(&target.device())) {
        crate::transfer::check_implicit_inputs("where_cond", target, inputs)?;
        dynamic::ternary_preflight::<_, T>(device, inputs, layout, &entry, bind)?;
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
    // SAFETY: the where entries write every output value from the selected
    // operand, and the packet is the one the native devices bind for these
    // validated layouts.
    let allocation = unsafe { dynamic::ternary::<_, T>(device, inputs, layout, &entry, bind).await? };
    // SAFETY: the launch above initialized all `len` values of its fresh output.
    let storage = unsafe { Storage::initialized(T::DTYPE, allocation) };
    Tensor::from_storage(storage, layout.clone(), 0).map(Dynamic::Selected)
}
fn select<I: TensorElement + WhereKernel<T>, T: TensorElement>(
    inputs: &[&Tensor],
    layout: &crate::DynLayout,
    axes: &[u64],
) -> Result<Tensor> {
    let inline = clumsy_compute::element::packet::Axes::<6>::try_prepared::<3>(axes, layout.rank(), layout.numel());
    let axes = if inline.is_some() { &[][..] } else { axes };
    let bind = |args: WhereArgs<I, T>, metadata: *const u64| {
        if let Some(inline) = inline {
            args.with_inline(inline)
        } else {
            args.with_strides(metadata, if axes.is_empty() { 0 } else { layout.rank() })
        }
    };
    let bytes = family::output_bytes(layout.numel(), size_of::<T>())?;
    let allocation = family::launch(
        family::Family::Ternary,
        inputs,
        bytes,
        axes,
        I::KERNEL,
        "where_cond",
        |p, out, metadata| {
            let args = WhereArgs::new(
                p[0] as *const I,
                p[1] as *const T,
                p[2] as *const T,
                out as *mut T,
                layout.numel(),
            );
            bind(args, metadata as *const u64)
        },
    )?;
    // SAFETY: family::launch returns a fresh allocation of numel T values; the where entry writes every
    // logical output from the selected operand, inline on CPU or enqueued on the inputs' owner stream.
    Tensor::from_storage(unsafe { Storage::initialized(T::DTYPE, allocation) }, layout.clone(), 0)
}
