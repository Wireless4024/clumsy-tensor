//! Compute's Fma as a TensorOperation: F32/F64 with matching cotangents, or
//! E4M3FN/E5M2 with F32 cotangents. Working precision follows compute.
//! Prepare mixed-owner inputs before invoke. This is reference execution, not
//! native FP8 instruction/Tensor Core throughput or a quantizer surrogate.
use super::{
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    Saved,
    TensorOperation,
    Vjp,
};
use crate::execution::family;
use crate::{
    DType,
    DynLayout,
    GradientSpec,
    OutputSpec,
    Result,
    Storage,
    StorageFormat,
    Tensor,
    TensorElement,
    ValueSpec,
};
use anyhow::ensure;
pub use clumsy_compute::ops::Fma;
use clumsy_kernels::binary::prepare;
use clumsy_kernels::ternary::fma::{
    FmaArgs,
    FmaKernel,
};

fn shape(inputs: &[ValueSpec; 3]) -> Result<DynLayout> {
    let product = prepare(&inputs[0].layout, &inputs[1].layout)?;
    Ok(prepare(product.output_layout(), &inputs[2].layout)?.into_output_layout())
}
/// Managed context; constructed by Fma::forward only when recording is needed.
pub struct Backward {
    inputs: [Saved; 3],
    graph: bool,
}
impl TensorOperation<3, 1> for Fma {
    type Output = Tensor;
    type Backward = Backward;
    fn resolve(&self, inputs: &[ValueSpec; 3], gradients: &[Option<GradientSpec>; 3]) -> Result<[OutputSpec; 1]> {
        let dtype = inputs[0].dtype;
        let owner = &inputs[0].owner;
        ensure!(
            matches!(dtype, DType::F32 | DType::F64 | DType::F8E4M3FN | DType::F8E5M2),
            "FMA Tensor signature requires F32, F64, E4M3FN or E5M2"
        );
        let grad_dtype = if dtype == DType::F64 { DType::F64 } else { DType::F32 };
        for (i, (input, gradient)) in inputs.iter().zip(gradients).enumerate() {
            ensure!(
                input.format == StorageFormat::Dense(dtype),
                "FMA input {} dtype/representation mismatch",
                <Self as super::Operation>::INPUTS[i]
            );
            ensure!(
                input.owner.same_device(owner),
                "FMA input {} owner mismatch; prepare_inputs before invoke",
                <Self as super::Operation>::INPUTS[i]
            );
            ensure!(
                gradient.as_ref().is_none_or(|g| g.dtype() == grad_dtype),
                "FMA input {} requires {grad_dtype:?} cotangents",
                <Self as super::Operation>::INPUTS[i]
            );
        }
        let layout = shape(inputs)?;
        let dims = layout.dims().collect::<Vec<_>>();
        let value = match dtype {
            DType::F32 => ValueSpec::dense::<f32>(&dims, owner.clone())?,
            DType::F64 => ValueSpec::dense::<f64>(&dims, owner.clone())?,
            DType::F8E4M3FN => ValueSpec::dense::<crate::F8E4M3FN>(&dims, owner.clone())?,
            DType::F8E5M2 => ValueSpec::dense::<crate::F8E5M2>(&dims, owner.clone())?,
            _ => unreachable!(),
        };
        let gradient = if grad_dtype == DType::F64 {
            GradientSpec::dense::<f64>(&dims, owner.clone())?
        } else {
            GradientSpec::dense::<f32>(&dims, owner.clone())?
        };
        Ok([OutputSpec {
            value,
            cotangent: Some(gradient),
        }])
    }
    async fn forward(self, inputs: &[Tensor; 3], cx: ForwardContext<'_>) -> Result<Forward<Tensor, Backward>> {
        let layout = shape(&inputs.each_ref().map(ValueSpec::of))?;
        let mut axes = Vec::new();
        let rank = layout.rank();
        if layout.numel() != 0
            && !inputs
                .iter()
                .all(|x| x.layout().is_contiguous() && x.layout().dims().eq(layout.dims()))
        {
            axes.extend(layout.dims().map(|d| d as u64));
            for input in inputs {
                let leading = rank - input.layout().rank();
                axes.extend((0..rank).map(|a| {
                    if a < leading || input.layout().dim(a - leading) == 1 {
                        0
                    } else {
                        input.layout().stride(a - leading) as u64
                    }
                }));
            }
        }
        let output = match inputs[0].dtype() {
            DType::F32 => execute::<f32>(inputs, layout, &axes, self).await?,
            DType::F64 => execute::<f64>(inputs, layout, &axes, self).await?,
            DType::F8E4M3FN => execute::<crate::F8E4M3FN>(inputs, layout, &axes, self).await?,
            DType::F8E5M2 => execute::<crate::F8E5M2>(inputs, layout, &axes, self).await?,
            _ => unreachable!("resolved FMA signature"),
        };
        cx.finish(output, |save| {
            Ok(Backward {
                inputs: [save.input(0)?, save.input(1)?, save.input(2)?],
                graph: matches!(inputs[0].dtype(), DType::F32 | DType::F64),
            })
        })
    }
}
async fn execute<T: TensorElement + FmaKernel>(
    inputs: &[Tensor; 3],
    layout: DynLayout,
    axes: &[u64],
    parameter: Fma,
) -> Result<Tensor> {
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = inputs[0].device() {
        use crate::execution::dynamic;
        let (entry, inline) = dynamic::ternary_entry(
            device,
            "FMA on layouts its packet cannot carry inline with 32-bit extents and strides",
            &layout,
            axes,
            T::CONTIGUOUS,
            T::INLINE_GRID_STRIDE1,
        )?;
        let len = layout.numel();
        family::output_bytes(len, size_of::<T>())?;
        // SAFETY: the FMA entries write every output value, and the packet is
        // the one the native devices bind for these validated layouts.
        let allocation = unsafe {
            dynamic::ternary::<_, T>(device, &inputs.each_ref(), &layout, &entry, |inputs, outputs| {
                let args = FmaArgs::new(
                    inputs[0].dense::<T>()?,
                    inputs[1].dense::<T>()?,
                    inputs[2].dense::<T>()?,
                    outputs[0].dense::<T>()?,
                    len,
                    parameter,
                );
                Ok(match inline {
                    Some(axes) => args.with_inline(axes),
                    None => args,
                })
            })
            .await?
        };
        // SAFETY: the launch above initialized all `len` values of its fresh output.
        return Tensor::from_storage(unsafe { Storage::initialized(T::DTYPE, allocation) }, layout, 0);
    }
    let inline = clumsy_compute::element::packet::Axes::<6>::try_prepared::<3>(axes, layout.rank(), layout.numel());
    let axes = if inline.is_some() { &[][..] } else { axes };
    let bind = |args: FmaArgs<T>, metadata: *const u64| {
        if let Some(inline) = inline {
            args.with_inline(inline)
        } else {
            args.with_strides(metadata, if axes.is_empty() { 0 } else { layout.rank() })
        }
    };
    let bytes = family::output_bytes(layout.numel(), size_of::<T>())?;
    let input_refs = inputs.each_ref();
    let allocation = family::launch(
        family::Family::Ternary,
        &input_refs,
        bytes,
        axes,
        T::KERNEL,
        "FMA",
        |p, out, metadata| {
            bind(
                FmaArgs::new(
                    p[0] as *const T,
                    p[1] as *const T,
                    p[2] as *const T,
                    out as *mut T,
                    layout.numel(),
                    parameter,
                ),
                metadata as *const u64,
            )
        },
    )?;
    // SAFETY: family::launch allocated exactly layout.numel() values and ran (CPU) or enqueued (GPU) the
    // FMA entry bound with len layout.numel(), whose linear plan covers and writes every output value.
    Tensor::from_storage(unsafe { Storage::initialized(T::DTYPE, allocation) }, layout, 0)
}
impl Vjp<3, 1> for Backward {
    fn supports_graph(&self) -> bool {
        self.graph
    }
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [grad]: &[Option<&Tensor>; 1],
        needed: [bool; 3],
    ) -> Result<[Contribution; 3]> {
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
        // These are the compute Fma real-arithmetic adjoints. Real operands retain
        // their graph/domain; FP8 operands widen to F32. Reduce before owner transfer.
        for i in 0..3 {
            if needed[i] {
                let input = cx.value(&self.inputs[i])?;
                let value = if i == 2 {
                    (*grad).clone()
                } else {
                    let other = cx.value(&self.inputs[1 - i])?;
                    let other = if self.graph {
                        other
                    } else {
                        other.to_dtype(DType::F32).await?
                    };
                    grad.mul(&other).await?
                };
                result[i] = Contribution::Value(value.sum_to_shape(&input.layout().dims().collect::<Vec<_>>()).await?);
            }
        }
        Ok(result)
    }
}
impl super::Taylor<3, 1> for Backward {
    fn supports(&self) -> bool {
        self.graph
    }
    fn supports_graph(&self) -> bool {
        self.graph
    }
    async fn coefficients(
        &self,
        _: &super::DerivativeContext<'_>,
        [lhs, rhs, add]: &[crate::autograd::TaylorSeries; 3],
        output: &Tensor,
        order: usize,
    ) -> Result<[Option<crate::autograd::TaylorSeries>; 1]> {
        ensure!(self.graph, "automatic FMA Taylor requires F32/F64 real arithmetic");
        let mut result = crate::autograd::TaylorSeries::constant(output.clone())?;
        for k in 1..=order {
            result.push(
                lhs.mul_coefficient(rhs, k)
                    .await?
                    .add(&add.coefficient(k).await?)
                    .await?,
            )?;
        }
        Ok([Some(result)])
    }
}
impl super::Jvp<3, 1> for Backward {
    fn supports_graph(&self) -> bool {
        self.graph
    }
    async fn tangents(
        &self,
        cx: &super::DerivativeContext<'_>,
        tangents: &[Option<&Tensor>; 3],
    ) -> Result<[Option<Tensor>; 1]> {
        ensure!(self.graph, "FMA JVP requires matching F32/F64 primals and tangents");
        let inputs = [
            cx.value(&self.inputs[0])?,
            cx.value(&self.inputs[1])?,
            cx.value(&self.inputs[2])?,
        ];
        let mut result: Option<Tensor> = None;
        for (i, tangent) in tangents.iter().enumerate() {
            if let Some(tangent) = tangent {
                let term = if i == 2 {
                    (*tangent).clone()
                } else {
                    tangent.mul(&inputs[1 - i]).await?
                };
                result = Some(if let Some(value) = result {
                    value.add(&term).await?
                } else {
                    term
                });
            }
        }
        let dims = shape(&inputs.each_ref().map(ValueSpec::of))?.dims().collect::<Vec<_>>();
        Ok([result.map(|value| value.broadcast_as(&dims)).transpose()?])
    }
}
