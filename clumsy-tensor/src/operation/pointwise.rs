//! CPU reference adapters for compute BinaryBackward/TernaryBackward rules.
//! These lower to the SAME invoke/producer/sink as other TensorOperation authors.
//! They do not invent native exports for arbitrary Rust scalar implementations.
use super::{
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    Operation,
    Saved,
    TensorOperation,
    Vjp,
};
use crate::{
    ArithmeticIdentity,
    Device,
    GradientSpec,
    OutputSpec,
    Result,
    StorageFormat,
    Tensor,
    TensorElement,
    ValueSpec,
};
use anyhow::ensure;
use clumsy_compute::{
    Scalar as _,
    ops::{
        BinaryBackward,
        TernaryBackward,
    },
};
use core::marker::PhantomData;

pub struct Binary<T, Op> {
    op: Op,
    _value: PhantomData<fn(T) -> T>,
}
pub struct Ternary<T, Op> {
    op: Op,
    _value: PhantomData<fn(T) -> T>,
}
macro_rules! identity {
    ($name:ident) => {
        impl<T, Op> $name<T, Op> {
            pub fn new(op: Op) -> Self {
                Self {
                    op,
                    _value: PhantomData,
                }
            }
        }
        impl<T: 'static, Op: Operation> Operation for $name<T, Op> {
            const KEY: &'static str = Op::KEY;
            const VERSION: u32 = Op::VERSION;
            const INPUTS: &'static [&'static str] = Op::INPUTS;
            const OUTPUTS: &'static [&'static str] = Op::OUTPUTS;
        }
        impl<T: 'static, Op: clumsy_compute::ops::OperationConfig> clumsy_compute::ops::OperationConfig
            for $name<T, Op>
        {
            type Config = Op::Config;
            type Error = Op::Error;
            fn config(&self) -> Self::Config {
                self.op.config()
            }
            fn from_config(c: Self::Config) -> std::result::Result<Self, Self::Error> {
                Ok(Self::new(Op::from_config(c)?))
            }
        }
    };
}
identity!(Binary);
identity!(Ternary);

trait Scalar<const N: usize>: Operation + Sized {
    type X: TensorElement;
    type Y: TensorElement;
    type G: TensorElement + ArithmeticIdentity;
    type H: TensorElement + ArithmeticIdentity;
    fn forward_values(&self, x: [Self::X; N]) -> Self::Y;
    fn backward_values(&self, x: [Self::X; N], y: Self::Y, g: Self::H) -> [Self::G; N];
}
impl<T, Op> Scalar<2> for Binary<T, Op>
where
    T: TensorElement,
    Op: BinaryBackward<T> + Operation,
    Op::Output: TensorElement,
    Op::InputGrad: TensorElement + ArithmeticIdentity,
    Op::OutputGrad: TensorElement + ArithmeticIdentity,
{
    type X = T;
    type Y = Op::Output;
    type G = Op::InputGrad;
    type H = Op::OutputGrad;
    fn forward_values(&self, [a, b]: [T; 2]) -> Self::Y {
        self.op.scalar(a, b)
    }
    fn backward_values(&self, [a, b]: [T; 2], y: Self::Y, g: Self::H) -> [Self::G; 2] {
        let (a, b) = self.op.backward(a, b, y, g);
        [a, b]
    }
}
impl<T, Op> Scalar<3> for Ternary<T, Op>
where
    T: TensorElement,
    Op: TernaryBackward<T> + Operation,
    Op::Output: TensorElement,
    Op::InputGrad: TensorElement + ArithmeticIdentity,
    Op::OutputGrad: TensorElement + ArithmeticIdentity,
{
    type X = T;
    type Y = Op::Output;
    type G = Op::InputGrad;
    type H = Op::OutputGrad;
    fn forward_values(&self, [a, b, c]: [T; 3]) -> Self::Y {
        self.op.scalar(a, b, c)
    }
    fn backward_values(&self, [a, b, c]: [T; 3], y: Self::Y, g: Self::H) -> [Self::G; 3] {
        let (a, b, c) = self.op.backward(a, b, c, y, g);
        [a, b, c]
    }
}

fn shape(inputs: &[ValueSpec]) -> Result<Vec<usize>> {
    let rank = inputs.iter().map(|v| v.layout.rank()).max().unwrap_or(0);
    let mut shape = vec![1; rank];
    for value in inputs {
        for axis in 0..value.layout.rank() {
            let target = rank - value.layout.rank() + axis;
            let dim = value.layout.dim(axis);
            ensure!(
                shape[target] == dim || shape[target] == 1 || dim == 1,
                "pointwise broadcast dimension mismatch"
            );
            if shape[target] == 1 {
                shape[target] = dim;
            }
        }
    }
    Ok(shape)
}
fn resolve<S: Scalar<N>, const N: usize>(
    inputs: &[ValueSpec; N],
    gradients: &[Option<GradientSpec>; N],
) -> Result<[OutputSpec; 1]> {
    for (i, (value, gradient)) in inputs.iter().zip(gradients).enumerate() {
        ensure!(
            value.owner == Device::Cpu,
            "{} input {}: the scalar reference adapter has no native kernel; supply a native TensorOperation",
            S::KEY,
            S::INPUTS[i]
        );
        ensure!(
            value.format == StorageFormat::Dense(S::X::DTYPE),
            "{} input {} dtype/representation mismatch",
            S::KEY,
            S::INPUTS[i]
        );
        ensure!(
            gradient.as_ref().is_none_or(|g| g.dtype() == S::G::DTYPE),
            "{} input {} cotangent signature mismatch",
            S::KEY,
            S::INPUTS[i]
        );
    }
    let shape = shape(inputs)?;
    Ok([OutputSpec {
        value: ValueSpec::dense::<S::Y>(&shape, Device::Cpu)?,
        cotangent: Some(GradientSpec::dense::<S::H>(&shape, Device::Cpu)?),
    }])
}
fn at<T: Copy>(tensor: &Tensor, values: &[T], mut flat: usize) -> T {
    let mut offset = 0;
    let layout = tensor.layout();
    for axis in (0..layout.rank()).rev() {
        let dim = layout.dim(axis);
        offset += (flat % dim) * layout.stride(axis);
        flat /= dim;
    }
    values[offset]
}
fn expanded<const N: usize>(inputs: &[Tensor; N], dims: &[usize]) -> Result<[Tensor; N]> {
    inputs
        .iter()
        .map(|t| t.broadcast_as(dims))
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| anyhow::anyhow!("pointwise arity mismatch"))
}
/// Owned implementation detail named publicly because it is an associated VJP
/// type. Use Binary/Ternary::new; authors do not construct this saved state.
pub struct PointwiseVjp<S, const N: usize> {
    op: S,
    inputs: [Saved; N],
    output: Saved,
}
async fn forward<S: Scalar<N>, const N: usize>(
    op: S,
    inputs: &[Tensor; N],
    cx: ForwardContext<'_>,
) -> Result<Forward<Tensor, PointwiseVjp<S, N>>> {
    let values = core::array::from_fn::<_, N, _>(|i| ValueSpec::of(&inputs[i]));
    let dims = shape(&values)?;
    let x = expanded(inputs, &dims)?;
    let reads = x.iter().map(|t| t.read_values::<S::X>()).collect::<Result<Vec<_>>>()?;
    let len = crate::DynLayout::contiguous(&dims)?.numel();
    let mut output = Vec::with_capacity(len);
    for i in 0..len {
        output.push(op.forward_values(core::array::from_fn(|j| at(&x[j], &reads[j], i))));
    }
    cx.finish(Tensor::from_vec(output, &dims)?, |save| {
        let inputs = (0..N)
            .map(|i| save.input(i))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("pointwise save arity"))?;
        Ok(PointwiseVjp {
            op,
            inputs,
            output: save.output(0)?,
        })
    })
}
impl<S: Scalar<N>, const N: usize> Vjp<N, 1> for PointwiseVjp<S, N> {
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [g]: &[Option<&Tensor>; 1],
        needed: [bool; N],
    ) -> Result<[Contribution; N]> {
        let Some(g) = g else {
            return Ok(core::array::from_fn(|i| {
                if needed[i] {
                    Contribution::Zero
                } else {
                    Contribution::Unrequested
                }
            }));
        };
        let inputs = self
            .inputs
            .iter()
            .map(|v| cx.value(v))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("pointwise save arity"))?;
        let output = cx.value(&self.output)?;
        let dims = output.layout().dims().collect::<Vec<_>>();
        let x = expanded::<N>(&inputs, &dims)?;
        let reads = x.iter().map(|t| t.read_values::<S::X>()).collect::<Result<Vec<_>>>()?;
        let y = output.read_values::<S::Y>()?;
        let grad = g.read_values::<S::H>()?;
        let mut values: [Option<Vec<S::G>>; N] =
            core::array::from_fn(|i| needed[i].then(|| Vec::with_capacity(output.numel())));
        for i in 0..output.numel() {
            let contributions = self.op.backward_values(
                core::array::from_fn(|j| at(&x[j], &reads[j], i)),
                at(&output, &y, i),
                at(g, &grad, i),
            );
            for (destination, value) in values.iter_mut().zip(contributions) {
                if let Some(destination) = destination {
                    destination.push(value);
                }
            }
        }
        drop(reads);
        drop(y);
        drop(grad);
        let mut result = core::array::from_fn(|_| Contribution::Unrequested);
        for (i, value) in values.into_iter().enumerate() {
            if let Some(value) = value {
                result[i] = Contribution::Value(
                    crate::reduce::sum_to_shape(
                        &Tensor::from_vec(value, &dims)?,
                        &inputs[i].layout().dims().collect::<Vec<_>>(),
                    )
                    .await?,
                );
            }
        }
        Ok(result)
    }
}
macro_rules! tensor_adapter {
    ($name:ident,$n:literal,$trait:ident) => {
        impl<T, Op> TensorOperation<$n, 1> for $name<T, Op>
        where
            T: TensorElement,
            Op: $trait<T> + Operation,
            Op::Output: TensorElement,
            Op::InputGrad: TensorElement + ArithmeticIdentity,
            Op::OutputGrad: TensorElement + ArithmeticIdentity,
        {
            type Output = Tensor;
            type Backward = PointwiseVjp<Self, $n>;
            fn resolve(&self, x: &[ValueSpec; $n], g: &[Option<GradientSpec>; $n]) -> Result<[OutputSpec; 1]> {
                resolve::<Self, $n>(x, g)
            }
            async fn forward(
                self,
                x: &[Tensor; $n],
                cx: ForwardContext<'_>,
            ) -> Result<Forward<Tensor, Self::Backward>> {
                forward(self, x, cx).await
            }
        }
    };
}
tensor_adapter!(Binary, 2, BinaryBackward);
tensor_adapter!(Ternary, 3, TernaryBackward);
