use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::{
    self,
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    Operation,
    Taylor,
    TensorOperation,
    Vjp,
    checkpoint::region,
};
use clumsy_tensor::{
    Device,
    DynLayout,
    OutputSpec,
    Result,
    Tensor,
    ValueSpec,
    autograd::{
        self,
        ConstantOutputs,
        TaylorSeries,
    },
};
use std::{
    cell::Cell,
    rc::Rc,
};
#[path = "common/unsupported.rs"]
mod unsupported;
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
async fn read(value: &Tensor) -> Result<Vec<f64>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
fn spec(value: &Tensor) -> OutputSpec {
    OutputSpec {
        value: ValueSpec::of(value),
        cotangent: value.gradient_spec(),
    }
}
async fn make(device: &Device, values: &[f64], shape: &[usize]) -> Result<Tensor> {
    Tensor::from_slice_on(values, shape, device).await
}
async fn equal(a: &Tensor, b: &Tensor) -> Result<()> {
    assert!(a.device().same_device(&b.device()));
    assert_eq!(read(a).await?, read(b).await?);
    Ok(())
}
struct Count(Rc<Cell<usize>>);
impl Operation for Count {
    const KEY: &'static str = "test.taylor.count";
    const INPUTS: &'static [&'static str] = &["x"];
}
impl TensorOperation<1, 1> for Count {
    type Output = Tensor;
    type Backward = Self;
    fn resolve(&self, [x]: &[ValueSpec; 1], [g]: &[Option<clumsy_tensor::GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        Ok([OutputSpec {
            value: x.clone(),
            cotangent: g.clone(),
        }])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Tensor, Self>> {
        cx.finish(x.clone(), |_| Ok(self))
    }
}
impl Vjp<1, 1> for Count {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn gradients(
        &self,
        _: &BackwardContext<'_>,
        [g]: &[Option<&Tensor>; 1],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        Ok([if !needed {
            Contribution::Unrequested
        } else if let Some(g) = g {
            Contribution::Value((*g).clone())
        } else {
            Contribution::Zero
        }])
    }
}
impl Taylor<1, 1> for Count {
    fn supports_graph(&self) -> bool {
        true
    }
    async fn coefficients(
        &self,
        _: &BackwardContext<'_>,
        [x]: &[TaylorSeries; 1],
        output: &Tensor,
        order: usize,
    ) -> Result<[Option<TaylorSeries>; 1]> {
        self.0.set(self.0.get() + 1);
        let mut values = vec![output.clone()];
        for k in 1..=order {
            values.push(x.coefficient(k).await?);
        }
        Ok([Some(TaylorSeries::new(values)?)])
    }
}
async fn body(a: &Tensor, b: &Tensor, mask: &Tensor) -> Result<[Tensor; 4]> {
    let y = mask.where_cond(&a.sqr().await?, &a.mul(b).await?).await?;
    Ok([y.clone(), y.sum(.., false).await?, y, mask.clone()])
}
async fn checkpoint(device: &Device) -> Result<()> {
    let x = make(device, &[2., 3.], &[2]).await?.with_grad()?;
    let b = x.sqr().await?;
    let mask = Tensor::from_slice_on(&[1u8, 0], &[2], device).await?;
    let direct = body(&x, &b, &mask).await?;
    let calls = Rc::new(Cell::new(0));
    let f = calls.clone();
    let [y, sum, alias, _] = region(
        &[x.clone(), b, mask.clone()],
        [
            spec(&direct[0]),
            spec(&direct[1]),
            spec(&direct[2]),
            OutputSpec {
                value: ValueSpec::of(&mask),
                cotangent: None,
            },
        ],
        async move |[a, b, mask]| {
            f.set(f.get() + 1);
            body(a, b, mask).await
        },
    )
    .await?;
    assert_eq!(calls.get(), 1);
    let c = make(device, &[3., 4.], &[2]).await?.with_grad()?;
    let zero = x.sub(&x.detach()).await?;
    let coefficients = [&c, &zero, &c];
    for graph in [false, true] {
        let actual = clumsy_tensor::no_grad(async {
            if graph {
                autograd::taylor_graph(&[&y, &sum, &alias], &[&x], &[&coefficients], REJECT).await
            } else {
                autograd::taylor(&[&y, &sum, &alias], &[&x], &[&coefficients], REJECT).await
            }
        })
        .await?;
        let expected =
            autograd::taylor_graph(&[&direct[0], &direct[1], &direct[2]], &[&x], &[&coefficients], REJECT).await?;
        for (degree, (row, want)) in actual.iter().zip(expected).enumerate() {
            for (value, reference) in row.iter().zip(want) {
                equal(value, &reference).await?;
                if graph && degree > 0 {
                    let g = autograd::grad(&value.sum(.., false).await?, &[&x, &c]).await?;
                    let h = autograd::grad(&reference.sum(.., false).await?, &[&x, &c]).await?;
                    for (g, h) in g.iter().zip(h) {
                        equal(g, &h).await?;
                    }
                } else if !graph {
                    assert!(!value.requires_grad());
                }
            }
        }
    }
    assert_eq!(calls.get(), 3, "one replay for each shared multioutput request");
    let description = spec(&x);
    let nested_calls = Rc::new(Cell::new(0));
    let f = nested_calls.clone();
    let [nested] = region(&[x.clone(), x.clone()], [description], async move |[a, b]| {
        f.set(f.get() + 1);
        let description = spec(a);
        let [inner] = region(core::array::from_ref(a), [description], async |[a]| {
            Ok([a.sqr().await?])
        })
        .await?;
        Ok([inner.mul(b).await?])
    })
    .await?;
    let expected = x.cube().await?;
    let actual = autograd::taylor_graph(&[&nested], &[&x], &[&coefficients], REJECT).await?;
    let oracle = autograd::taylor_graph(&[&expected], &[&x], &[&coefficients], REJECT).await?;
    for (a, b) in actual.iter().zip(oracle) {
        equal(&a[0], &b[0]).await?;
    }
    assert_eq!(nested_calls.get(), 2);
    let g = autograd::grad_graph(&nested.sum(.., false).await?, &[&x]).await?;
    assert_eq!(read(&g[0]).await?, [12., 27.]);
    let t = autograd::jvp_graph(&[&nested], &[&x], &[&c], REJECT).await?;
    assert_eq!(read(&t[0]).await?, [36., 108.]);
    Ok(())
}
async fn preflight(device: &Device) -> Result<()> {
    let x = make(device, &[2.], &[]).await?.with_grad()?;
    let inactive = make(device, &[3.], &[]).await?.with_grad()?;
    let direction = creation::ones_like(&x).await?;
    let callbacks = Rc::new(Cell::new(0));
    let counted = operation::invoke(Count(callbacks.clone()), std::array::from_ref(&x)).await?;
    let replays = Rc::new(Cell::new(0));
    let f = replays.clone();
    let [good, _unused] = region(
        std::array::from_ref(&inactive),
        [spec(&inactive), spec(&inactive)],
        async move |[x]| {
            f.set(f.get() + 1);
            Ok([x.sqr().await?, unsupported::terminal_only(x).await?])
        },
    )
    .await?;
    let output = counted.add(&good).await?;
    // The region lies on no path from the selected input, so its unsupported
    // interior is neither preflighted nor replayed; only Count propagates.
    let rows = autograd::taylor(&[&output], &[&x], &[&[&direction]], REJECT).await?;
    assert_eq!(read(&rows[1][0]).await?, [1.]);
    assert_eq!(callbacks.get(), 1);
    assert_eq!(replays.get(), 1, "an inactive region is not replayed");
    let zero = autograd::taylor(&[&good], &[&x], &[&[]], REJECT).await?;
    assert_eq!(read(&zero[0][0]).await?, [9.]);
    assert_eq!(replays.get(), 1, "order zero does not replay");
    assert!(
        autograd::taylor(&[&good], &[&x], &[&[&direction.reshape(&[1])?]], REJECT)
            .await
            .is_err()
    );
    assert_eq!(replays.get(), 1, "bad external coefficient rejects before replay");
    let state = Rc::new(Cell::new(0));
    let mode = state.clone();
    let [y] = region(std::array::from_ref(&x), [spec(&x)], async move |[x]| {
        match mode.get() {
            1 => anyhow::bail!("intentional replay failure"),
            2 => Ok([x.reshape(&[1])?]),
            _ => Ok([x.cube().await?]),
        }
    })
    .await?;
    for mode in [1, 2] {
        state.set(mode);
        clumsy_tensor::no_grad(async {
            assert!(
                autograd::taylor_graph(&[&y], &[&x], &[&[&direction]], REJECT)
                    .await
                    .is_err()
            );
            assert!(!x.sqr().await?.requires_grad());
            Ok::<_, clumsy_tensor::Error>(())
        })
        .await?;
    }
    state.set(0);
    assert_eq!(
        read(&autograd::taylor_graph(&[&y], &[&x], &[&[&direction]], REJECT).await?[1][0]).await?,
        [12.]
    );
    let hidden = x.clone();
    let [bad] = region(
        std::array::from_ref(&inactive),
        [spec(&inactive)],
        async move |[value]| Ok([value.mul(&hidden).await?]),
    )
    .await?;
    assert!(
        autograd::taylor(&[&bad], &[&inactive], &[&[&direction]], REJECT)
            .await
            .is_err()
    );
    Ok(())
}
async fn transfers(origin: &Device, target: &Device) -> Result<()> {
    let x = make(origin, &[99., 2., 88., 3.], &[4])
        .await?
        .view(DynLayout::strided(&[2], &[2])?, 1)?
        .with_grad()?;
    let c = make(origin, &[99., 4., 88., 5.], &[4])
        .await?
        .view(DynLayout::strided(&[2], &[2])?, 1)?
        .with_grad()?;
    let y = x.to_device(target).await?;
    let rows = autograd::taylor_graph(&[&y], &[&x], &[&[&c]], REJECT).await?;
    assert_eq!(rows[0][0].layout(), y.layout());
    assert_eq!(rows[0][0].start_offset(), 1);
    assert!(rows[1][0].device().same_device(&target.as_ref()));
    assert_eq!(read(&rows[1][0]).await?, [4., 5.]);
    assert_eq!(rows[1][0].storage().len(), 2);
    let gradient = autograd::grad(&rows[1][0].sqr().await?.sum(.., false).await?, &[&c]).await?;
    assert!(gradient[0].device().same_device(&origin.as_ref()));
    assert_eq!(read(&gradient[0]).await?, [8., 10.]);
    let empty = make(origin, &[], &[0, 3]).await?.with_grad()?;
    let empty_target = empty.to_device(target).await?;
    let rows = autograd::taylor(
        &[&empty_target],
        &[&empty],
        &[&[&creation::ones_like(&empty).await?]],
        REJECT,
    )
    .await?;
    assert_eq!(rows[1][0].numel(), 0);
    assert!(rows[1][0].device().same_device(&target.as_ref()));
    Ok(())
}
async fn inactive_outputs(device: &Device) -> Result<()> {
    let x = make(device, &[2.], &[]).await?.with_grad()?;
    let other = make(device, &[3.], &[]).await?.with_grad()?;
    let [constant, inactive] = region(
        &[x.clone(), other.clone()],
        [spec(&x), spec(&other)],
        async |[x, other]| Ok([x.detach(), other.sqr().await?]),
    )
    .await?;
    let infinity = make(device, &[f64::INFINITY], &[]).await?;
    let callbacks = Rc::new(Cell::new(0));
    let counted = operation::invoke(Count(callbacks.clone()), std::array::from_ref(&constant)).await?;
    let outputs = [counted.mul(&infinity).await?, inactive.mul(&infinity).await?];
    let one = creation::ones_like(&x).await?;
    let coefficients = [&one, &one];
    for graph in [false, true] {
        let rows = if graph {
            autograd::taylor_graph(&outputs.iter().collect::<Vec<_>>(), &[&x], &[&coefficients], REJECT).await?
        } else {
            autograd::taylor(&outputs.iter().collect::<Vec<_>>(), &[&x], &[&coefficients], REJECT).await?
        };
        assert_eq!(
            callbacks.get(),
            0,
            "disconnected replay output stays structurally inactive"
        );
        for row in &rows[1..] {
            for value in row {
                assert_eq!(read(value).await?, [0.]);
            }
        }
    }
    Ok(())
}
async fn check(device: Device) -> Result<()> {
    checkpoint(&device).await?;
    preflight(&device).await?;
    inactive_outputs(&device).await?;
    if !matches!(device, Device::Cpu) {
        transfers(&Device::Cpu, &device).await?;
        transfers(&device, &Device::Cpu).await?;
    }
    device.synchronize().await?;
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_checkpoint_taylor() -> Result<()> {
    check(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA"]
async fn cuda_checkpoint_taylor() -> Result<()> {
    let first = Device::cuda(0)?;
    let second = Device::cuda(0)?;
    transfers(&first, &second).await?;
    check(first).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP"]
async fn hip_checkpoint_taylor() -> Result<()> {
    let first = Device::hip(0)?;
    let second = Device::hip(0)?;
    transfers(&first, &second).await?;
    check(first).await
}
