//! First-order unary kernels write directly into the sink's declared gradient storage.
use super::*;
use crate::operation::{
    GradientSink,
    kernel::Kernel,
    record::{
        SingleRule,
        record_single,
    },
};
use clumsy_compute::shader_arg::ShaderArg;
use clumsy_kernels::UNARY;
use clumsy_kernels::unary::backward::{
    BackwardKernel,
    Prepared,
};

pub(super) trait Capability<T>: Sized {
    fn factory(&self, input: &Tensor) -> Result<Option<Factory<Self>>>;
}
impl<T, Op> Capability<T> for Op {
    default fn factory(&self, _: &Tensor) -> Result<Option<Factory<Self>>> {
        Ok(None)
    }
}
macro_rules! rules {
    ($($ty:ty => $grad:ty),+) => {$(
        impl<Op> Capability<$ty> for Op
        where
            Op: BackwardKernel<$ty, $grad> + Copy + fmt::Debug + 'static,
            Op::Parameter: ShaderArg,
        {
            fn factory(&self, input: &Tensor) -> Result<Option<Factory<Self>>> {
                factory::<$ty, $grad, Op>(self, input)
            }
        }
    )+};
}
rules!(crate::F16 => f32, crate::F8E4M3FN => f32, crate::F8E5M2 => f32);
#[cfg(feature = "dynamic")]
rules!(f32 => f32, f64 => f64);

impl<Op> Capability<crate::BF16> for Op
where
    Op: BackwardKernel<crate::BF16, crate::BF16> + BackwardKernel<crate::BF16, f32> + Copy + std::fmt::Debug + 'static,
    Op::Parameter: ShaderArg,
{
    fn factory(&self, input: &Tensor) -> Result<Option<Factory<Self>>> {
        let gradient = crate::execution::family::bf16_gradient(&[input], core::any::type_name::<Op>())?;
        if gradient.dtype == DType::BF16 {
            factory::<crate::BF16, crate::BF16, Op>(self, input)
        } else {
            factory::<crate::BF16, f32, Op>(self, input)
        }
    }
}

fn factory<T, G, Op>(_op: &Op, _input: &Tensor) -> Result<Option<Factory<Op>>>
where
    T: TensorElement + fmt::Debug,
    G: TensorElement + ArithmeticIdentity + fmt::Debug,
    Op: BackwardKernel<T, G> + Copy + fmt::Debug + 'static,
    Op::Parameter: ShaderArg,
{
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = _input.device() {
        // The forward output and the planned dense cotangent/target start at zero.
        // Only a contiguous saved view retains its offset after packing.
        if !_input.is_empty() {
            let origin = crate::data::packing_offered(device, _input)?;
            let flat = crate::DynLayout::contiguous(&[_input.numel()]).map_err(TensorError::from)?;
            let args = Prepared::new(&flat, &flat, &flat)?.bind::<T, _, G>(
                core::ptr::null::<T>().wrapping_add(origin),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null_mut(),
                _op.parameter(),
                WriteMode::Overwrite,
            );
            crate::execution::dynamic::planned_kernel::<G, _>(
                device,
                &UNARY,
                Op::BACKWARD,
                args,
                &[0, 1, 2, 3],
                _input.numel(),
            )?;
        }
    } else if matches!(T::DTYPE, DType::F32 | DType::F64) {
        // Wide native rules keep their graph and Taylor support.
        return Ok(None);
    }
    Ok(Some(Factory {
        record: |op, input, output| {
            record_single(
                output,
                [input.clone()],
                Backward::<T, G, Op>(op, PhantomData),
                services::<G>(),
            )
        },
        input: services::<G>(),
        output: services::<G>(),
    }))
}

#[derive(Debug)]
struct Backward<T, G, Op>(Op, PhantomData<(T, G)>);
impl<T, G, Op> SingleRule<1> for Backward<T, G, Op>
where
    T: TensorElement + fmt::Debug,
    G: TensorElement + fmt::Debug,
    Op: BackwardKernel<T, G> + Copy + fmt::Debug + 'static,
{
    fn key(&self) -> &'static str {
        core::any::type_name::<Op>()
    }
    fn names(&self) -> &'static [&'static str] {
        &["input"]
    }
    async fn backward(
        &self,
        [input]: &[Tensor; 1],
        output: &Tensor,
        grad: &Tensor,
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        sink.write(0, async |target, mode| {
            backward::<T, G, _>(self.0, input, output, grad, target, mode).await
        })
        .await
    }
}

async fn backward<T: TensorElement, G: TensorElement, Op: BackwardKernel<T, G>>(
    op: Op,
    input: &Tensor,
    output: &Tensor,
    grad: &Tensor,
    target: &mut TensorMut,
    mode: WriteMode,
) -> Result<()> {
    let owner = input.device().to_owned();
    #[cfg(feature = "dynamic")]
    let (packed_input, packed_grad);
    let axes;
    let prepared;
    let sources: &[&Tensor] = match input.device() {
        #[cfg(feature = "dynamic")]
        crate::DeviceRef::Dynamic(_) => {
            // The forward result is already dense. The shader has no axes binding.
            packed_input = crate::data::packed(input).await?;
            packed_grad = crate::data::packed(grad).await?;
            prepared = Prepared::new(packed_input.layout(), output.layout(), packed_grad.layout())?;
            &[&packed_input, output, &packed_grad]
        }
        _ => {
            prepared = Prepared::new(input.layout(), output.layout(), grad.layout())?;
            axes = Tensor::from_slice_on(prepared.metadata(), &[prepared.metadata().len()], &owner).await?;
            &[input, output, grad, &axes]
        }
    };
    let kernel = Kernel::new(&owner, &UNARY, &Op::BACKWARD);
    // SAFETY: BackwardArgs is Op::BACKWARD's packet, built only by the callback from dtype- and
    // alignment-checked dense handles. Prepared::new matched all three source dims; its uploaded
    // axes address each non-flat native view. The sink supplies a dense gradient destination with the
    // input's shape and declared cotangent dtype; write_into checks that it is disjoint from the
    // sources. The worker rounds each contribution to G before the supplied Overwrite/Add mode.
    unsafe {
        kernel
            .write_into(sources, &mut [target], &[], &(), |inputs, outputs, _| {
                let args = prepared.bind(
                    inputs[0].dense::<T>()?,
                    inputs[1].dense::<T>()?,
                    inputs[2].dense::<G>()?,
                    outputs[0].dense::<G>()?,
                    op.parameter(),
                    mode,
                );
                Ok(match inputs.get(3) {
                    Some(axes) => args.with_metadata(axes.dense::<u64>()?),
                    None => args,
                })
            })
            .await
    }
}
