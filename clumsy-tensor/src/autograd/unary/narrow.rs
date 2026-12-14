//! BF16 unary rules use the same configured F32 derivative on every execution owner.
use super::*;
use crate::operation::{
    GradientSink,
    kernel::Kernel,
    record::{
        SingleRule,
        record_single,
    },
};
use clumsy_kernels::UNARY;
use clumsy_kernels::unary::backward::{
    BackwardKernel,
    Prepared,
};

pub(super) trait Capability<T>: Sized {
    fn factory(input: &Tensor) -> Result<Option<Factory<Self>>>;
}
impl<T, Op> Capability<T> for Op {
    default fn factory(_: &Tensor) -> Result<Option<Factory<Self>>> {
        Ok(None)
    }
}
#[derive(Debug)]
struct Backward<Op>(Op);
impl<Op> Capability<crate::BF16> for Op
where
    Op: BackwardKernel<crate::BF16, crate::BF16> + BackwardKernel<crate::BF16, f32> + Copy + std::fmt::Debug + 'static,
{
    fn factory(input: &Tensor) -> Result<Option<Factory<Self>>> {
        // The backward entries have no Dynamic admission, so a dynamic device
        // declines a tracked input when the value is asked for and not when
        // its gradient is.
        #[cfg(feature = "dynamic")]
        if let crate::DeviceRef::Dynamic(device) = input.device() {
            return Err(crate::execution::dynamic::unsupported(device, "native unary backward"));
        }
        let gradient = crate::execution::family::bf16_gradient(&[input], core::any::type_name::<Op>())?;
        Ok(Some(Factory {
            record: |op, input, output| {
                let gradient = crate::execution::family::bf16_gradient(&[input], core::any::type_name::<Op>())?;
                record_single(output, [input.clone()], Backward(op), gradient)
            },
            input: gradient,
            output: gradient,
        }))
    }
}
impl<Op> SingleRule<1> for Backward<Op>
where
    Op: BackwardKernel<crate::BF16, crate::BF16> + BackwardKernel<crate::BF16, f32> + Copy + std::fmt::Debug + 'static,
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
        sink.write(0, async |target, mode| match grad.dtype() {
            DType::BF16 => backward::<crate::BF16, _>(self.0, input, output, grad, target, mode).await,
            DType::F32 => backward::<f32, _>(self.0, input, output, grad, target, mode).await,
            _ => unreachable!("BF16 unary cotangent admission"),
        })
        .await
    }
}

async fn backward<G: TensorElement, Op: BackwardKernel<crate::BF16, G>>(
    op: Op,
    input: &Tensor,
    output: &Tensor,
    grad: &Tensor,
    target: &mut TensorMut,
    mode: WriteMode,
) -> Result<()> {
    let prepared = Prepared::new(input.layout(), output.layout(), grad.layout())?;
    let owner = input.device().to_owned();
    let axes = Tensor::from_slice_on(prepared.metadata(), &[prepared.metadata().len()], &owner).await?;
    let kernel = Kernel::new(&owner, &UNARY, &Op::BACKWARD);
    // SAFETY: BackwardArgs is Op::BACKWARD's packet, built only by the callback from dtype- and
    // alignment-checked dense handles. Prepared::new matched all three source dims; its uploaded
    // axes address each view. The sink supplies an initialized dense gradient destination with the
    // input's shape and declared cotangent dtype; write_into checks that it is disjoint from the
    // sources. The worker rounds each contribution to G before the supplied Overwrite/Add mode.
    unsafe {
        kernel
            .write_into(
                &[input, output, grad, &axes],
                &mut [target],
                &[],
                &(),
                |inputs, outputs, _| {
                    Ok(prepared
                        .bind(
                            inputs[0].dense::<crate::BF16>()?,
                            inputs[1].dense::<crate::BF16>()?,
                            inputs[2].dense::<G>()?,
                            outputs[0].dense::<G>()?,
                            op.parameter(),
                            mode,
                        )
                        .with_metadata(inputs[3].dense::<u64>()?))
                },
            )
            .await
    }
}
