use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
#[path = "common/unsupported.rs"]
mod unsupported;
use clumsy_compute::ops::*;
use clumsy_tensor::{
    DynLayout,
    GradStore,
    Result,
    Tensor,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
#[path = "unary_backward/native.rs"]
mod native;

fn numerical<O: UnaryOp<f64, Output = f64>>(op: &O, x: f64) -> f64 {
    let h = 1e-4 * (1. + x.abs());
    (-op.scalar(x + 2. * h) + 8. * op.scalar(x + h) - 8. * op.scalar(x - h) + op.scalar(x - 2. * h)) / (12. * h)
}
async fn check<O>(op: O) -> Result<()>
where
    O: UnaryBackward<f64, Output = f64, InputGrad = f64, OutputGrad = f64> + Copy + 'static,
{
    let data: Vec<_> = (0..1000).map(|i| 0.25 + (i % 19) as f64 * 0.125).collect();
    let base = Tensor::from_slice(&data, &[data.len()])?;
    for n in [0, 1, 3, 4, 5, 17, 257] {
        for stride in [1, 3] {
            let x = base.view(DynLayout::strided(&[n], &[stride])?, 1)?.with_grad()?;
            let y = x.apply(op).await?;
            let seed_data: Vec<_> = (0..n * 2).map(|i| ((i % 7) as f64 - 3.) * 0.25).collect();
            let seed = Tensor::from_slice(&seed_data, &[seed_data.len()])?.view(DynLayout::strided(&[n], &[2])?, 0)?;
            let mut store = GradStore::new();
            for round in 1..=2 {
                store.accumulate(&y, Some(&seed)).await?;
                let actual = store.get(&x).unwrap().unwrap().as_slice::<f64>()?;
                for (i, &a) in actual.iter().enumerate() {
                    let expected = numerical(&op, data[1 + i * stride]) * seed_data[2 * i] * f64::from(round);
                    assert!(
                        (a - expected).abs() <= 2e-8 * expected.abs().max(1.),
                        "{} n={n} i={i}: {a} != {expected}",
                        core::any::type_name::<O>()
                    );
                }
            }
            let pointer = store.get(&x).unwrap().unwrap().as_slice::<f64>()?.as_ptr();
            store.reset();
            store.accumulate(&y, Some(&seed)).await?;
            assert_eq!(pointer, store.get(&x).unwrap().unwrap().as_slice::<f64>()?.as_ptr());
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn all_smooth_unaries_and_activation_choices_train_through_strided_seeds() -> Result<()> {
    macro_rules! op {($($op:expr),+) => {$(check($op).await?;)+};}
    op!(
        Identity,
        Neg,
        Abs,
        Sqr,
        Cube,
        Relu,
        Sqrt(Policy::Full),
        Sqrt(Policy::Approx),
        Rsqrt(Policy::Full),
        Rsqrt(Policy::Approx),
        Recip::default(),
        Exp,
        Log,
        Sin,
        Cos,
        UAdd(2f64),
        USub(2f64),
        UMul(2f64),
        UDiv(2f64),
        UPowf(2.5f64),
        UPowi(3),
        Erf,
        NormCdf,
        Elu(1.75f64),
        Affine {
            mul: -2.25f64,
            add: 0.75f64
        }
    );
    for variant in [GeluVariant::Full, GeluVariant::Tanh, GeluVariant::Quick] {
        check(Gelu::new(variant)).await?;
    }
    for variant in [SigmoidVariant::Native, SigmoidVariant::Accurate] {
        check(Sigmoid::new(variant)).await?;
    }
    for variant in [SiluVariant::Native, SiluVariant::Accurate] {
        check(Silu::new(variant)).await?;
    }
    check(Tanh::default()).await?;
    check(Tanh::new(TanhVariant::Accurate)).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn backward_unswitch_is_once_per_traversal_in_overwrite_and_add_modes() -> Result<()> {
    use std::{
        cell::Cell,
        rc::Rc,
    };
    struct Configured {
        bias: Box<f64>,
        visits: Rc<Cell<usize>>,
    }
    impl UnaryOp<f64> for Configured {
        type Output = f64;
        fn scalar(&self, x: f64) -> f64 {
            x * x + *self.bias
        }
        fn unswitch<R>(&self, run: impl FnOnce(&Self) -> R) -> R {
            self.visits.set(self.visits.get() + 1);
            run(self)
        }
    }
    impl UnaryBackward<f64> for Configured {
        type InputGrad = f64;
        type OutputGrad = f64;
        fn backward(&self, x: f64, y: f64, g: f64) -> f64 {
            assert_eq!(y, x * x + *self.bias);
            2. * x * g
        }
    }
    let visits = Rc::new(Cell::new(0));
    let base = Tensor::from_slice(&[1f64; 60], &[60])?;
    for stride in [1, 3] {
        let x = base.view(DynLayout::strided(&[17], &[stride])?, 1)?.with_grad()?;
        let y = x
            .apply(Configured {
                bias: Box::new(7.),
                visits: visits.clone(),
            })
            .await?;
        let mut store = GradStore::new();
        let before = visits.get();
        store.accumulate(&y, None).await?;
        assert_eq!(visits.get(), before + 1);
        store.accumulate(&y, None).await?;
        assert_eq!(visits.get(), before + 2);
        assert_eq!(store.get(&x).unwrap().unwrap().as_slice::<f64>()?, [4.; 17]);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn named_activation_chain_broadcasts_and_shared_parents_accumulate() -> Result<()> {
    let x = Tensor::from_slice(&[0.75f64], &[])?.with_grad()?;
    let input = x.broadcast_as(&[3, 5])?.permute(&[1, 0])?;
    let chain = async |x: &Tensor| {
        x.sigmoid()
            .await?
            .silu()
            .await?
            .apply(Gelu::new(GeluVariant::Quick))
            .await?
            .tanh()
            .await?
            .sqr()
            .await
    };
    let output = chain(&input).await?.add(&input).await?;
    let gradients = backward(&output, None, BackwardMode::Detached).await?;
    let value =
        async |v: f64| -> Result<f64> { Ok(chain(&Tensor::from_slice(&[v], &[])?).await?.as_slice::<f64>()?[0] + v) };
    let h = 1e-4;
    let expected = (value(0.75 + h).await? - value(0.75 - h).await?) / (2. * h) * 15.;
    let actual = gradients.get(&x).unwrap().unwrap().as_slice::<f64>()?[0];
    assert!((actual - expected).abs() < 1e-7);
    let recorded = backward(&output, None, BackwardMode::Recorded).await?;
    assert_eq!(recorded.get(&x)?.unwrap().as_slice::<f64>()?[0], actual);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn nonsmooth_shortcuts_have_explicit_zero_conventions_and_invalid_domains() -> Result<()> {
    let x = Tensor::from_slice(&[-1f32, -0., 0., 0.5, 1.], &[5])?.with_grad()?;
    for y in [x.sign().await?, x.ceil().await?, x.floor().await?, x.round().await?] {
        assert_eq!(
            backward(&y, None, BackwardMode::Detached)
                .await?
                .get(&x)
                .unwrap()
                .unwrap()
                .as_slice::<f32>()?,
            [0.; 5]
        );
    }
    assert_eq!(
        backward(&x.abs().await?, None, BackwardMode::Detached)
            .await?
            .get(&x)
            .unwrap()
            .unwrap()
            .as_slice::<f32>()?,
        [-1., 0., 0., 1., 1.]
    );
    assert_eq!(
        backward(&x.relu().await?, None, BackwardMode::Detached)
            .await?
            .get(&x)
            .unwrap()
            .unwrap()
            .as_slice::<f32>()?,
        [0., 0., 0., 1., 1.]
    );
    assert!(
        backward(&x.log().await?, None, BackwardMode::Detached)
            .await?
            .get(&x)
            .unwrap()
            .unwrap()
            .as_slice::<f32>()?[0]
            .is_nan()
    );
    assert!(Tensor::from_slice(&[1u32], &[1])?.with_grad().is_err());
    assert_eq!(
        Tensor::from_slice(&[clumsy_tensor::BF16::from_f32(1.)], &[1])?
            .with_grad()?
            .gradient_spec()
            .unwrap()
            .dtype(),
        clumsy_tensor::DType::F32
    );
    Ok(())
}
