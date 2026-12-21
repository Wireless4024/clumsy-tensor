//! Narrow unary rules use the same configured F32 derivative on CPU, CUDA and HIP.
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
macro_rules! f32_cotangent {
    ($($ty:ty),+) => {$(
        impl<Op: BackwardKernel<$ty, f32> + Copy + fmt::Debug + 'static> Capability<$ty> for Op {
            fn factory(input: &Tensor) -> Result<Option<Factory<Self>>> {
                factory::<$ty, f32, Op>(input)
            }
        }
    )+};
}
f32_cotangent!(crate::F16, crate::F8E4M3FN, crate::F8E5M2);

impl<Op> Capability<crate::BF16> for Op
where
    Op: BackwardKernel<crate::BF16, crate::BF16> + BackwardKernel<crate::BF16, f32> + Copy + std::fmt::Debug + 'static,
{
    fn factory(input: &Tensor) -> Result<Option<Factory<Self>>> {
        let gradient = crate::execution::family::bf16_gradient(&[input], core::any::type_name::<Op>())?;
        if gradient.dtype == DType::BF16 {
            factory::<crate::BF16, crate::BF16, Op>(input)
        } else {
            factory::<crate::BF16, f32, Op>(input)
        }
    }
}

fn factory<T, G, Op>(_input: &Tensor) -> Result<Option<Factory<Op>>>
where
    T: TensorElement + fmt::Debug,
    G: TensorElement + ArithmeticIdentity + fmt::Debug,
    Op: BackwardKernel<T, G> + Copy + fmt::Debug + 'static,
{
    // Decline a tracked dynamic input at forward admission, not during backward.
    #[cfg(feature = "dynamic")]
    if let crate::DeviceRef::Dynamic(device) = _input.device() {
        return Err(crate::execution::dynamic::unsupported(device, "native unary backward"));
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
                            inputs[0].dense::<T>()?,
                            inputs[1].dense::<T>()?,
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
