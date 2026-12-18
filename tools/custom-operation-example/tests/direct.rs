use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::{
    self as api,
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    GradientSink,
    Operation,
    TensorOperation,
    Vjp,
    WriteMode,
};
use clumsy_tensor::{
    DType,
    Device,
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

struct Identity {
    calls: Rc<Cell<usize>>,
}
impl Operation for Identity {
    const KEY: &'static str = "example.direct-identity";
    const INPUTS: &'static [&'static str] = &["input"];
}
impl TensorOperation<1, 1> for Identity {
    type Output = Tensor;
    type Backward = Self;
    fn resolve(&self, [x]: &[ValueSpec; 1], g: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        anyhow::ensure!(
            x.owner.same_device(&Device::Cpu) && x.format == StorageFormat::Dense(DType::F64),
            "example requires CPU F64"
        );
        anyhow::ensure!(
            g[0].as_ref().is_none_or(|g| g.dtype() == DType::F64),
            "example requires F64 cotangents"
        );
        Ok([OutputSpec {
            value: x.clone(),
            cotangent: g[0].clone(),
        }])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Tensor, Self>> {
        cx.finish(x.clone(), |_| Ok(self))
    }
}
impl Vjp<1, 1> for Identity {
    async fn write_gradients(
        &self,
        _: &BackwardContext<'_>,
        [g]: &[Option<&Tensor>; 1],
        sink: &mut GradientSink<'_>,
    ) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        if !sink.needed::<1>()?[0] {
            return sink.contribute(0, Contribution::Unrequested).await;
        }
        if let Some(g) = g {
            sink.write(0, async |target, mode| match mode {
                WriteMode::Overwrite => target.set(g).await,
                WriteMode::Add => target.add_assign(g).await,
            })
            .await
        } else {
            sink.contribute(0, Contribution::Zero).await
        }
    }
}
#[clumsy_compute_macros::test]
async fn direct_vjp_uses_ordinary_backward_and_reuses_its_destination() -> Result<()> {
    let x = Tensor::from_slice(&[2f64, 3., 4.], &[3])?.with_grad()?;
    let seed = Tensor::from_slice(&[1e-12f64, -2., 0.], &[3])?;
    let calls = Rc::new(Cell::new(0));
    let y = api::invoke(Identity { calls: calls.clone() }, std::array::from_ref(&x)).await?;
    let mut store = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    let held = store.get(&x)?.unwrap().clone();
    assert_eq!(held.as_slice::<f64>()?, [1e-12, -2., 0.]);
    store.reset();
    store.accumulate(&y, Some(&seed)).await?;
    assert!(held.shares_storage(store.get(&x)?.unwrap()));
    store.accumulate(&y, Some(&seed)).await?;
    assert_eq!(store.get(&x)?.unwrap().as_slice::<f64>()?, [2e-12, -4., 0.]);
    assert_eq!(calls.get(), 3);
    assert!(backward(&y, None, BackwardMode::Recorded).await.is_err());
    assert_eq!(
        calls.get(),
        3,
        "unsupported graph mode must reject before the direct callback"
    );
    Ok(())
}
