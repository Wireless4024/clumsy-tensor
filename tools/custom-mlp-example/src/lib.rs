//! A custom MLP boundary and first-order VJP, built only from public Tensor APIs.
//! No fused kernel, alternate graph walker or optimizer. Checkpointing reuses this VJP.
use anyhow::ensure;
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::reduction;
use clumsy_tensor::operation::{
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    Operation,
    Saved,
    TensorOperation,
    Vjp,
};
use clumsy_tensor::{
    DType,
    GradientSpec,
    OutputSpec,
    Result,
    StorageFormat,
    Tensor,
    ValueSpec,
};
use std::{
    cell::Cell,
    rc::Rc,
};
pub mod checkpoint;

/// Example instrumentation only; these counters do not control autograd.
#[derive(Default)]
pub struct Calls {
    pub forward: Cell<usize>,
    pub saved: Cell<usize>,
    pub backward: Cell<usize>,
    pub needed: Cell<[bool; 5]>,
}
#[derive(Default)]
pub struct Mlp {
    pub calls: Rc<Calls>,
}
pub struct MlpBackward {
    x: Saved,
    w1: Saved,
    w2: Saved,
    z: Saved,
    h: Saved,
    calls: Rc<Calls>,
}

impl Operation for Mlp {
    const KEY: &'static str = "example.mlp.tanh";
    const INPUTS: &'static [&'static str] = &["x", "w1", "b1", "w2", "b2"];
}
impl clumsy_compute::ops::OperationConfig for Mlp {
    type Config = ();
    type Error = core::convert::Infallible;
    fn config(&self) {}
    fn from_config(_: ()) -> std::result::Result<Self, Self::Error> {
        Ok(Self::default())
    }
}
async fn hidden([x, w1, b1, _, _]: &[Tensor; 5]) -> Result<(Tensor, Tensor)> {
    let z = x.matmul(&w1.permute([1, 0])?, None).await?.add(b1).await?;
    let h = z.tanh().await?;
    Ok((z, h))
}
/// The ordinary compositional reference has no custom backward boundary.
pub async fn reference(inputs: &[Tensor; 5]) -> Result<Tensor> {
    let (_, h) = hidden(inputs).await?;
    h.matmul(&inputs[3].permute([1, 0])?, None).await?.add(&inputs[4]).await
}
impl TensorOperation<5, 1> for Mlp {
    type Output = Tensor;
    type Backward = MlpBackward;
    fn resolve(&self, inputs: &[ValueSpec; 5], gradients: &[Option<GradientSpec>; 5]) -> Result<[OutputSpec; 1]> {
        let [x, w1, b1, w2, b2] = inputs;
        ensure!(
            matches!(x.dtype, DType::F32 | DType::F64),
            "MLP requires F32 or F64 values/cotangents"
        );
        for (i, (value, gradient)) in inputs.iter().zip(gradients).enumerate() {
            ensure!(
                value.format == StorageFormat::Dense(x.dtype),
                "input {} dtype/representation mismatch",
                Self::INPUTS[i]
            );
            ensure!(
                value.owner.same_device(&x.owner),
                "input {} owner mismatch; prepare_inputs before invoke",
                Self::INPUTS[i]
            );
            ensure!(
                gradient.as_ref().is_none_or(|g| g.dtype() == x.dtype),
                "input {} cotangent dtype mismatch",
                Self::INPUTS[i]
            );
        }
        ensure!(
            x.layout.rank() == 2
                && w1.layout.rank() == 2
                && w2.layout.rank() == 2
                && b1.layout.rank() == 1
                && b2.layout.rank() == 1,
            "expected x [batch,in], w1 [hidden,in], b1 [hidden], w2 [out,hidden], b2 [out]"
        );
        ensure!(
            x.layout.dim(1) == w1.layout.dim(1)
                && w1.layout.dim(0) == w2.layout.dim(1)
                && b1.layout.dim(0) == w1.layout.dim(0)
                && b2.layout.dim(0) == w2.layout.dim(0),
            "MLP dimension mismatch"
        );
        let shape = [x.layout.dim(0), w2.layout.dim(0)];
        let (value, cotangent) = match x.dtype {
            DType::F32 => (
                ValueSpec::dense::<f32>(&shape, x.owner.clone())?,
                GradientSpec::dense::<f32>(&shape, x.owner.clone())?,
            ),
            DType::F64 => (
                ValueSpec::dense::<f64>(&shape, x.owner.clone())?,
                GradientSpec::dense::<f64>(&shape, x.owner.clone())?,
            ),
            _ => unreachable!(),
        };
        Ok([OutputSpec {
            value,
            cotangent: Some(cotangent),
        }])
    }
    async fn forward(self, inputs: &[Tensor; 5], cx: ForwardContext<'_>) -> Result<Forward<Tensor, MlpBackward>> {
        self.calls.forward.set(self.calls.forward.get() + 1);
        let (z, h) = hidden(inputs).await?;
        let y = h
            .matmul(&inputs[3].permute([1, 0])?, None)
            .await?
            .add(&inputs[4])
            .await?;
        cx.finish(y, |save| {
            // Bias values are not needed by the VJP. Frozen weights still are.
            self.calls.saved.set(self.calls.saved.get() + 1);
            Ok(MlpBackward {
                x: save.input(0)?,
                w1: save.input(1)?,
                w2: save.input(3)?,
                z: save.auxiliary(&z),
                h: save.auxiliary(&h),
                calls: self.calls,
            })
        })
    }
}
impl Vjp<5, 1> for MlpBackward {
    async fn gradients(
        &self,
        cx: &BackwardContext<'_>,
        [g]: &[Option<&Tensor>; 1],
        needed: [bool; 5],
    ) -> Result<[Contribution; 5]> {
        self.calls.backward.set(self.calls.backward.get() + 1);
        self.calls.needed.set(needed);
        let mut result = core::array::from_fn(|i| {
            if needed[i] {
                Contribution::Zero
            } else {
                Contribution::Unrequested
            }
        });
        let Some(g) = g else {
            return Ok(result);
        };
        if needed[4] {
            result[4] = Contribution::Value(reduction::sum_to_shape(g, &[g.layout().dim(1)]).await?);
        }
        if needed[3] {
            result[3] = Contribution::Value(g.permute([1, 0])?.matmul(&cx.value(&self.h)?, None).await?);
        }
        if needed[..3].iter().any(|v| *v) {
            let dh = g.matmul(&cx.value(&self.w2)?, None).await?;
            // sech(z)^2 = (2 exp(-abs(z)) / (1 + exp(-2 abs(z))))^2.
            // Like compute's tanh VJP, do not subtract a saturated rounded h*h
            // from one. Tensor exp uses its existing backend numerical contract.
            let e = cx.value(&self.z)?.abs().await?.neg().await?.exp().await?;
            let ratio = e
                .add(&e)
                .await?
                .div(&creation::ones_like(&e).await?.add(&e.sqr().await?).await?)
                .await?;
            let dz = dh.mul(&ratio.sqr().await?).await?;
            if needed[0] {
                result[0] = Contribution::Value(dz.matmul(&cx.value(&self.w1)?, None).await?);
            }
            if needed[1] {
                result[1] = Contribution::Value(dz.permute([1, 0])?.matmul(&cx.value(&self.x)?, None).await?);
            }
            if needed[2] {
                result[2] = Contribution::Value(reduction::sum_to_shape(&dz, &[dz.layout().dim(1)]).await?);
            }
        }
        // First order only: z/h are opaque auxiliaries, not a derivative graph.
        Ok(result)
    }
}
