use clumsy_compute::{
    BigDecimal,
    BigInteger,
    ops::RoundMode,
};
use clumsy_tensor::{
    Clamp,
    DynLayout,
    Result,
    Tensor,
    autograd::{
        BackwardMode,
        ConstantOutputs::Reject,
        backward,
        grad,
        jvp_graph,
        vjp_graph,
    },
};

macro_rules! width {
    ($name:ident, $n:literal, $places:literal) => {
        mod $name {
            use super::*;
            type D = BigDecimal<$n>;
            const ZERO: D = D::ZERO;
            const ONE: D = D::ONE;
            const TWO: D = D::TWO;

            // Exact whole + tail * 10^-places. Build references from integers,
            // not the context-rounded arithmetic or a binary approximation.
            fn point(whole: i64, tail: i64) -> D {
                let mut digits = BigInteger::<$n>::from(whole);
                for _ in 0..$places {
                    digits = digits * BigInteger::TEN;
                }
                D::from_parts(digits + BigInteger::from(tail), $places)
            }

            async fn values(t: &Tensor, expected: &[D]) -> Result<()> {
                let dense = t.detach().contiguous().await?;
                assert_eq!(&*dense.as_slice::<D>()?, expected);
                Ok(())
            }

            async fn derivatives(x: &Tensor, y: &Tensor, seed: &Tensor, expected: &[D]) -> Result<[Tensor; 2]> {
                let terminal = backward(y, Some(seed), BackwardMode::Detached).await?;
                values(terminal.get(x)?.unwrap(), expected).await?;
                let reverse = vjp_graph(&[(y, seed)], &[x], Reject).await?.remove(0);
                let forward = jvp_graph(&[y], &[x], &[seed], Reject).await?.remove(0);
                values(&reverse, expected).await?;
                values(&forward, expected).await?;
                Ok([reverse, forward])
            }

            #[clumsy_compute_macros::test]
            async fn rounding_and_sign() -> Result<()> {
                let tie: D = "2.5".parse()?;
                // This coefficient fits but has one more digit than the default
                // context. Pre-rounding would turn the value into the tie 1.5.
                let below = format!("1.4{}", "9".repeat(D::max_precision() as usize - 1)).parse::<D>()?;
                let tiny = D::from_parts(BigInteger::ONE, i32::MAX);
                let huge = D::from_parts(BigInteger::ONE, i32::MIN);
                let three = D::from(BigInteger::from(3));
                let data = [
                    -tie,
                    below,
                    "1.5".parse()?,
                    tie,
                    tie + point(0, 1),
                    ZERO,
                    tiny,
                    huge,
                ];
                let padded = data.map(|v| [ZERO, v]);
                let x = Tensor::from_slice(padded.as_flattened(), &[16])?
                    .view(DynLayout::strided(&[8], &[2])?, 1)?
                    .with_grad()?;
                let seed = Tensor::from_slice(&[ONE; 8], &[8])?.with_grad()?;
                let even = [-TWO, ONE, TWO, TWO, three, ZERO, ZERO, huge];
                let down = [-three, ONE, ONE, TWO, TWO, ZERO, ZERO, huge];
                let up = [-TWO, TWO, TWO, three, three, ZERO, ONE, huge];
                for (y, expected) in [
                    (x.sign().await?, [-ONE, ONE, ONE, ONE, ONE, ZERO, ONE, ONE]),
                    (x.floor().await?, down),
                    (x.ceil().await?, up),
                    (x.round().await?, even),
                ] {
                    values(&y, &expected).await?;
                    for d in derivatives(&x, &y, &seed, &[ZERO; 8]).await? {
                        assert!(!d.requires_grad());
                    }
                }
                for (mode, expected) in [
                    (
                        RoundMode::NearestAway,
                        [-three, ONE, TWO, three, three, ZERO, ZERO, huge],
                    ),
                    (
                        RoundMode::TowardZero,
                        [-TWO, ONE, ONE, TWO, TWO, ZERO, ZERO, huge],
                    ),
                    (RoundMode::Down, down),
                    (RoundMode::Up, up),
                ] {
                    values(&x.round_with(mode).await?, &expected).await?;
                }
                Ok(())
            }

            #[clumsy_compute_macros::test]
            async fn fixed_branches_keep_the_seed() -> Result<()> {
                let a = point(1, 1);
                let b = point(1, 2);
                let x = Tensor::from_slice(&[-ONE, ZERO, ONE, a, b, TWO], &[6])?.with_grad()?;
                let seed = Tensor::from_slice(&[a; 6], &[6])?.with_grad()?;
                assert!(Clamp::new(b, a).is_err());
                for (y, expected, mask) in [
                    (
                        x.relu().await?,
                        [ZERO, ZERO, ONE, a, b, TWO],
                        [false, false, true, true, true, true],
                    ),
                    (
                        x.apply(Clamp::new(a, b)?).await?,
                        [a, a, a, a, b, b],
                        [false, false, false, true, true, false],
                    ),
                ] {
                    values(&y, &expected).await?;
                    let routed = mask.map(|keep| if keep { a } else { ZERO });
                    for d in derivatives(&x, &y, &seed, &routed).await? {
                        let second = grad(&d.sum(.., false).await?, &[&x, &seed]).await?;
                        values(&second[0], &[ZERO; 6]).await?;
                        values(&second[1], &mask.map(|keep| if keep { ONE } else { ZERO })).await?;
                    }
                }
                Ok(())
            }

            #[clumsy_compute_macros::test]
            async fn tensor_bounds_route_and_reduce_broadcast_seeds() -> Result<()> {
                let a = point(1, 1);
                let b = point(1, 2);
                let x = Tensor::from_slice(&[ZERO, ZERO, ZERO, ONE, ZERO, a, ZERO, b, ZERO, TWO], &[5, 2])?
                    .narrow(1, 1, 1)?
                    .with_grad()?;
                let lo = Tensor::from_slice(&[ONE, a, b], &[3])?.with_grad()?;
                let hi = Tensor::from_slice(&[b, a, ONE], &[3])?.with_grad()?;
                let y = x.clamp(&lo, &hi).await?;
                values(&y, &[ONE, a, ONE, ONE, a, ONE, a, a, ONE, b, a, ONE, b, a, ONE]).await?;
                let seed = Tensor::from_slice(&[a; 15], &[5, 3])?;
                let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
                values(grads.get(&x)?.unwrap(), &[ZERO, a, point(2, 2), a, ZERO]).await?;
                values(grads.get(&lo)?.unwrap(), &[a, ZERO, ZERO]).await?;
                values(grads.get(&hi)?.unwrap(), &[a, point(2, 2), point(5, 5)]).await?;
                let empty = Tensor::from_slice::<D>(&[], &[0, 1])?;
                assert_eq!(empty.clamp(&lo, &hi).await?.numel(), 0);
                Ok(())
            }

            #[clumsy_compute_macros::test]
            async fn integer_powers() -> Result<()> {
                let a = point(1, 1);
                let x = Tensor::from_slice(&[a, -TWO, ZERO], &[3])?.with_grad()?;
                let one = Tensor::from_slice(&[ONE; 3], &[3])?;
                let y = x.powi(5).await?;
                // All terms quadratic or higher in the tail round out.
                values(&y, &[point(1, 5), point(-32, 0), ZERO]).await?;
                for d in derivatives(&x, &y, &one, &[point(5, 20), point(80, 0), ZERO]).await? {
                    let second = grad(&d.sum(.., false).await?, &[&x]).await?;
                    values(&second[0], &[point(20, 60), point(-160, 0), ZERO]).await?;
                }
                let zero_power = x.powi(0).await?;
                values(&zero_power, &[ONE; 3]).await?;
                derivatives(&x, &zero_power, &one, &[ZERO; 3]).await?;
                derivatives(&x, &x.powi(1).await?, &one, &[ONE; 3]).await?;
                let minus_one = Tensor::from_slice(&[-ONE], &[])?.with_grad()?;
                let odd = minus_one.powi(u32::MAX).await?;
                values(&odd, &[-ONE]).await?;
                values(
                    &grad(&odd, &[&minus_one]).await?[0],
                    &[D::from(BigInteger::from(u32::MAX))],
                )
                .await?;
                Ok(())
            }
        }
    };
}
width!(decimal128, 3, 24);
width!(decimal512, 15, 140);
