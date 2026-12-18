use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    Result,
    Tensor,
};

#[clumsy_compute_macros::test]
async fn polynomial_graph_vjp_keeps_primal_and_seed_history() -> Result<()> {
    let x = Tensor::from_slice(&[-2f64, 0.5, 3.], &[3])?.with_grad()?;
    let seed = Tensor::from_slice(&[0.25f64, -2., 1.5], &[3])?.with_grad()?;
    let output = x.sqr().await?.sqr().await?;
    let first = backward(&output, Some(&seed), BackwardMode::Recorded).await?;
    let gradient = first.get(&x)?.unwrap();
    assert_eq!(gradient.as_slice::<f64>()?, [-8., -1., 162.]);
    let second = backward(gradient, None, BackwardMode::Recorded).await?;
    assert_eq!(second.get(&x)?.unwrap().as_slice::<f64>()?, [12., -6., 162.]);
    assert_eq!(second.get(&seed)?.unwrap().as_slice::<f64>()?, [-32., 0.5, 108.]);
    let third = backward(second.get(&x)?.unwrap(), None, BackwardMode::Detached).await?;
    assert_eq!(third.get(&x)?.unwrap().as_slice::<f64>()?, [-12., -24., 108.]);
    assert_eq!(third.get(&seed)?.unwrap().as_slice::<f64>()?, [48., 3., 108.]);
    Ok(())
}

macro_rules! parity_test {
    ($name:ident,$ty:ty) => {
        #[clumsy_compute_macros::test]
        async fn $name() -> Result<()> {
            use clumsy_compute::ops::*;
            async fn check<O: UnaryBackward<$ty, Output = $ty, InputGrad = $ty, OutputGrad = $ty> + Copy + 'static>(
                op: O,
            ) -> Result<()> {
                let values = [
                    -2.,
                    -0.,
                    0.,
                    0.5,
                    3.,
                    <$ty>::INFINITY,
                    <$ty>::NEG_INFINITY,
                    <$ty>::NAN,
                ];
                let seeds = [0.25, -0., 0., -2., 1.5, 0., 2., <$ty>::NAN];
                let data: Vec<$ty> = values.into_iter().flat_map(|value| [value, 99.]).collect();
                let incoming: Vec<$ty> = seeds.into_iter().flat_map(|value| [99., value]).collect();
                let x = Tensor::from_slice(&data, &[16])?
                    .view(clumsy_tensor::DynLayout::strided(&[8], &[2])?, 0)?
                    .with_grad()?;
                let seed = Tensor::from_slice(&incoming, &[16])?
                    .view(clumsy_tensor::DynLayout::strided(&[8], &[2])?, 1)?
                    .with_grad()?;
                let y = x.apply(op).await?;
                let direct = backward(&y, Some(&seed), BackwardMode::Detached).await?;
                let graph =
                    clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await }).await?;
                let actual = graph.get(&x)?.unwrap().contiguous().await?;
                assert!(
                    actual.requires_grad(),
                    "{} lost the seed graph",
                    core::any::type_name::<O>()
                );
                let actual = actual.as_slice::<$ty>()?;
                let expected = direct.get(&x)?.unwrap().as_slice::<$ty>()?;
                for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
                    if b.is_nan() {
                        assert!(a.is_nan(), "{} index {i}", core::any::type_name::<O>());
                    } else {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{} index {i}: {a} != {b}",
                            core::any::type_name::<O>()
                        );
                    }
                }
                Ok(())
            }
            check(Identity).await?;
            check(Neg).await?;
            check(Sqr).await?;
            check(Cube).await?;
            check(UAdd(-0. as $ty)).await?;
            check(USub(2. as $ty)).await?;
            check(UMul(-0. as $ty)).await?;
            check(UMul(1.5 as $ty)).await?;
            check(Affine {
                mul: -2.25 as $ty,
                add: 0.75 as $ty,
            })
            .await?;
            Ok(())
        }
    };
}
parity_test!(f32_graph_rules_preserve_direct_numerics_and_strided_seeds, f32);
parity_test!(f64_graph_rules_preserve_direct_numerics_and_strided_seeds, f64);

#[clumsy_compute_macros::test]
async fn graph_rules_preserve_empty_extents_and_first_order_destinations() -> Result<()> {
    let empty = Tensor::from_slice::<f32>(&[], &[0])?.with_grad()?;
    assert_eq!(
        backward(&empty.sqr().await?, None, BackwardMode::Recorded)
            .await?
            .get(&empty)?
            .unwrap()
            .numel(),
        0
    );
    let x = Tensor::from_slice(&[1f32, -2., 3.], &[3])?.with_grad()?;
    let y = x.sqr().await?;
    let mut store = clumsy_tensor::GradStore::new();
    store.accumulate(&y, None).await?;
    let ptr = store.get(&x)?.unwrap().as_slice::<f32>()?.as_ptr();
    store.accumulate(&y, None).await?;
    assert_eq!(store.get(&x)?.unwrap().as_slice::<f32>()?, [4., -8., 12.]);
    assert_eq!(ptr, store.get(&x)?.unwrap().as_slice::<f32>()?.as_ptr());
    store.reset();
    store.accumulate(&y, None).await?;
    assert_eq!(store.get(&x)?.unwrap().as_slice::<f32>()?, [2., -4., 6.]);
    assert_eq!(ptr, store.get(&x)?.unwrap().as_slice::<f32>()?.as_ptr());
    Ok(())
}
