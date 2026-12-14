//! One checkpoint/Taylor/history contract across all four dense real domains.
use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::operation::checkpoint::region;
use clumsy_tensor::{
    DType,
    Device,
    OutputSpec,
    Result,
    Tensor,
    ValueSpec,
    autograd::{
        self,
        ConstantOutputs,
    },
};
use std::{
    cell::Cell,
    rc::Rc,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;

fn scalar(dtype: DType, value: i32) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice(&[value as f32], &[]),
        DType::F64 => Tensor::from_slice(&[f64::from(value)], &[]),
        DType::DECIMAL128 => Tensor::from_slice(&[BigDecimal::<3>::from(BigInteger::from(value))], &[]),
        DType::DECIMAL512 => Tensor::from_slice(&[BigDecimal::<15>::from(BigInteger::from(value))], &[]),
        _ => unreachable!(),
    }
}
fn check(tensor: &Tensor, dtype: DType, expected: i32) -> Result<()> {
    assert_eq!(tensor.dtype(), dtype);
    assert_eq!(tensor.layout().rank(), 0);
    assert_eq!(tensor.numel(), 1);
    assert!(tensor.device().same_device(&Device::Cpu.as_ref()));
    match dtype {
        DType::F32 => assert_eq!(tensor.as_slice::<f32>()?, [expected as f32]),
        DType::F64 => assert_eq!(tensor.as_slice::<f64>()?, [f64::from(expected)]),
        DType::DECIMAL128 => assert_eq!(
            tensor.as_slice::<BigDecimal<3>>()?,
            [BigDecimal::from(BigInteger::from(expected))]
        ),
        DType::DECIMAL512 => assert_eq!(
            tensor.as_slice::<BigDecimal<15>>()?,
            [BigDecimal::from(BigInteger::from(expected))]
        ),
        _ => unreachable!(),
    }
    Ok(())
}
async fn checkpoint_history(dtype: DType) -> Result<()> {
    let root = scalar(dtype, 1)?.with_grad()?;
    let a = scalar(dtype, 3)?.with_grad()?;
    let b = scalar(dtype, 0)?.with_grad()?;
    let calls = Rc::new(Cell::new(0));
    let released = Rc::downgrade(&calls);
    let replay_calls = calls.clone();
    let description = OutputSpec {
        value: ValueSpec::of(&root),
        cotangent: root.gradient_spec(),
    };
    let [center] = region(
        core::array::from_ref(&root),
        [description],
        async move |[x]: &[Tensor; 1]| {
            replay_calls.set(replay_calls.get() + 1);
            Ok([x.add(x).await?])
        },
    )
    .await?;
    let output = center.cube().await?;
    let seed = a.sqr().await?;
    // y(t)=8*(root+a*a*t+b*t*t)^3. All oracle values are exact small integers,
    // including the nonzero sensitivity to the numerically zero quadratic seed.
    let coefficients = [&seed, &b];
    let detached = autograd::taylor(&[&output], &[&root], &[&coefficients], REJECT).await?;
    let mut recorded = autograd::taylor_graph(&[&output], &[&root], &[&coefficients], REJECT).await?;
    assert_eq!(detached.len(), 3);
    assert_eq!(recorded.len(), 3);
    for ((plain, graph), expected) in detached.iter().zip(&recorded).zip([8, 216, 1944]) {
        assert_eq!(plain.len(), 1);
        assert_eq!(graph.len(), 1);
        assert!(!plain[0].requires_grad());
        assert!(graph[0].requires_grad());
        check(&plain[0], dtype, expected)?;
        check(&graph[0], dtype, expected)?;
    }
    assert_eq!(calls.get(), 3, "one forward and one replay per Taylor request");
    check(&seed, dtype, 9)?;
    let retained = recorded.pop().unwrap().remove(0);
    drop(recorded);
    drop(output);
    drop(center);
    drop(seed);
    drop(calls);
    // The retained coefficient must still reach the original root and seed
    // producers after the explicit intermediate/output handles have been dropped.
    let gradients = autograd::grad_graph(&retained, &[&root, &a, &b]).await?;
    assert_eq!(gradients.len(), 3);
    for (gradient, expected) in gradients.iter().zip([1944, 2592, 24]) {
        check(gradient, dtype, expected)?;
    }
    let later = autograd::grad(&gradients[2], &[&root, &a, &b]).await?;
    assert_eq!(later.len(), 3);
    for (gradient, expected) in later.iter().zip([48, 0, 0]) {
        check(gradient, dtype, expected)?;
    }
    check(&retained, dtype, 1944)?;
    check(&root, dtype, 1)?;
    check(&a, dtype, 3)?;
    check(&b, dtype, 0)?;
    drop(gradients);
    drop(retained);
    assert!(
        released.upgrade().is_none(),
        "completed derivative graphs retained the checkpoint callback"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_f32() -> Result<()> {
    checkpoint_history(DType::F32).await
}
#[clumsy_compute_macros::test]
async fn cpu_f64() -> Result<()> {
    checkpoint_history(DType::F64).await
}
#[clumsy_compute_macros::test]
async fn cpu_decimal128() -> Result<()> {
    checkpoint_history(DType::DECIMAL128).await
}
#[clumsy_compute_macros::test]
async fn cpu_decimal512() -> Result<()> {
    checkpoint_history(DType::DECIMAL512).await
}
