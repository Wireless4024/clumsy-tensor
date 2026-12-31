use clumsy_compute::{
    BigDecimal,
    BigInteger,
    ops::{
        Asin,
        Fma,
        Policy,
        Powf,
        RoundMode,
    },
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
        taylor_graph,
        vjp_graph,
    },
    capture,
    operation::invoke,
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
            async fn capture_needs_a_tensor_for_a_decimal_operand() -> Result<()> {
                let x = Tensor::from_slice(&[ONE], &[1])?;
                let offset = point(0, 1);
                let error = capture::with_capture(async {
                    capture::input("x", &x)?;
                    x.add_scalar(offset).await
                })
                .await
                .unwrap_err();
                assert!(format!("{error:#}").contains("no OperationConfig"), "{error:#}");

                let c = Tensor::from_slice(&[offset], &[])?;
                let captured = capture::with_capture(async {
                    capture::input("x", &x)?;
                    capture::input("c", &c)?;
                    x.add(&c).await
                })
                .await?;
                assert_eq!(captured.trace.nodes.len(), 1);
                values(&captured.output, &[point(1, 1)]).await
            }

            #[clumsy_compute_macros::test]
            async fn fused_cancellation_and_affine() -> Result<()> {
                // With u = 10^-places, (1+u)(1-u)-1 = -u². Neither rounding
                // the product nor staging the factors in F64 retains this term.
                let a = point(1, 1);
                let b = point(1, -1);
                let residual = D::from_parts(-BigInteger::ONE, 2 * $places);
                let x = Tensor::from_slice(&[a, ONE], &[2])?.with_grad()?;
                let w = Tensor::from_slice(&[b; 2], &[2])?;
                let c = Tensor::from_slice(&[-ONE; 2], &[2])?;
                let expected = [residual, point(0, -1)];
                let captured = capture::with_capture(async {
                    capture::input("x", &x)?;
                    capture::input("w", &w)?;
                    capture::input("c", &c)?;
                    invoke(Fma(Policy::Approx), &[x.clone(), w, c]).await
                })
                .await?;
                assert_eq!(captured.trace.nodes.len(), 1);
                assert_eq!(captured.trace.nodes[0].operation.kind, "clumsy.math.fma");
                values(&captured.output, &expected).await?;

                let y = x.affine(b, -ONE).await?;
                values(&y, &expected).await?;
                let seed = Tensor::from_slice(&[ONE; 2], &[2])?.with_grad()?;
                for d in derivatives(&x, &y, &seed, &[b; 2]).await? {
                    values(&grad(&d.sum(.., false).await?, &[&seed]).await?[0], &[b; 2]).await?;
                }
                assert!(
                    capture::with_capture(async {
                        capture::input("x", &x)?;
                        x.affine(b, -ONE).await
                    })
                    .await
                    .is_err()
                );
                Ok(())
            }

            #[clumsy_compute_macros::test]
            async fn fused_broadcast_and_derivatives() -> Result<()> {
                let a = point(1, 1);
                let b = point(1, -1);
                let u = point(0, 1);
                let x = Tensor::from_slice(&[ZERO, a, ZERO, ONE], &[2, 2])?
                    .narrow(1, 1, 1)?
                    .with_grad()?;
                let w = Tensor::from_slice(&[b, ONE], &[2])?.with_grad()?;
                let c = Tensor::from_slice(&[-ONE], &[])?.with_grad()?;
                let y = invoke(Fma(Policy::Full), &[x.clone(), w.clone(), c.clone()]).await?;
                values(&y, &[D::from_parts(-BigInteger::ONE, 2 * $places), u, -u, ZERO]).await?;
                let seed = Tensor::from_slice(&[ONE, TWO, point(3, 0), point(4, 0)], &[2, 2])?;
                let inputs = [&x, &w, &c];
                let vjp = vjp_graph(&[(&y, &seed)], &inputs, Reject).await?;
                let detached = backward(&y, Some(&seed), BackwardMode::Detached).await?;
                for (i, expected) in [
                    &[point(3, -1), point(7, -3)][..],
                    &[point(4, 1), point(6, 2)],
                    &[point(10, 0)],
                ]
                .iter()
                .enumerate()
                {
                    values(&vjp[i], expected).await?;
                    values(detached.get(inputs[i])?.unwrap(), expected).await?;
                }
                values(
                    &grad(&vjp[0].sum(.., false).await?, &[&w]).await?[0],
                    &[point(4, 0), point(6, 0)],
                )
                .await?;

                let dx = Tensor::from_slice(&[ONE; 2], &[2, 1])?;
                let dw = Tensor::from_slice(&[ONE; 2], &[2])?;
                let dc = Tensor::from_slice(&[ONE], &[])?;
                let first = [point(3, 0), point(3, 1), point(3, -1), point(3, 0)];
                let jvp = jvp_graph(&[&y], &inputs, &[&dx, &dw, &dc], Reject).await?;
                values(&jvp[0], &first).await?;
                values(&grad(&jvp[0].sum(.., false).await?, &[&x]).await?[0], &[TWO; 2]).await?;
                let zx = Tensor::from_slice(&[ZERO; 2], &[2, 1])?;
                let zw = Tensor::from_slice(&[ZERO; 2], &[2])?;
                let zc = Tensor::from_slice(&[ZERO], &[])?;
                let series = taylor_graph(&[&y], &inputs, &[&[&dx, &zx], &[&dw, &zw], &[&dc, &zc]], Reject).await?;
                values(&series[1][0], &first).await?;
                values(&series[2][0], &[ONE; 4]).await?;
                let empty = Tensor::from_slice::<D>(&[], &[0, 1])?;
                assert_eq!(invoke(Fma::default(), &[empty, w, c]).await?.numel(), 0);
                Ok(())
            }

            #[clumsy_compute_macros::test]
            async fn real_power_and_asin_views() -> Result<()> {
                let half = "0.5".parse::<D>()?;
                let four = point(4, 0);
                let x = Tensor::from_slice(&[ZERO, four, ZERO, ONE], &[2, 2])?.narrow(1, 1, 1)?;
                let p = Tensor::from_slice(&[half, "-1.5".parse()?, ZERO], &[3])?;
                let powered = capture::with_capture(async {
                    capture::input("x", &x)?;
                    capture::input("p", &p)?;
                    x.map_binary(&p, &Powf).await
                })
                .await?;
                assert_eq!(powered.trace.nodes[0].operation.kind, "clumsy.math.powf");
                values(&powered.output, &[TWO, "0.125".parse()?, ONE, ONE, ONE, ONE]).await?;
                values(&x.powf(half).await?, &[TWO, ONE]).await?;
                assert!(x.powf(0.5f64).await.is_err());
                assert!(
                    capture::with_capture(async {
                        capture::input("x", &x)?;
                        x.powf(half).await
                    })
                    .await
                    .is_err()
                );
                // asin(u) = u + O(u³), well below the rounding threshold here.
                let u = point(0, 1);
                let tiny = Tensor::from_slice(&[TWO, u, TWO, -u], &[2, 2])?.narrow(1, 1, 1)?;
                let angles = capture::with_capture(async {
                    capture::input("tiny", &tiny)?;
                    tiny.apply(Asin).await
                })
                .await?;
                assert_eq!(angles.trace.nodes[0].operation.kind, "clumsy.math.asin");
                values(&angles.output, &[u, -u]).await?;
                let empty = Tensor::from_slice::<D>(&[], &[0, 1])?;
                assert_eq!(empty.apply(Asin).await?.numel(), 0);
                assert_eq!(empty.powf(half).await?.numel(), 0);
                assert_eq!(empty.map_binary(&p, &Powf).await?.numel(), 0);
                assert!(tiny.with_grad()?.apply(Asin).await.is_err());
                assert!(x.with_grad()?.map_binary(&p, &Powf).await.is_err());
                Ok(())
            }

            #[clumsy_compute_macros::test]
            async fn real_power_derivatives() -> Result<()> {
                let p = "1.5".parse::<D>()?;
                let four = point(4, 0);
                let x = Tensor::from_slice(&[ONE, four], &[2])?.with_grad()?;
                let seed = Tensor::from_slice(&[ZERO, four], &[2])?.with_grad()?;
                let y = x.powf(p).await?;
                values(&y, &[ONE, point(8, 0)]).await?;
                for d in derivatives(&x, &y, &seed, &[ZERO, point(12, 0)]).await? {
                    let next = grad(&d.sum(.., false).await?, &[&x, &seed]).await?;
                    values(&next[0], &[ZERO, p]).await?;
                    values(&next[1], &[p, point(3, 0)]).await?;
                }
                let x = Tensor::from_slice(&[-ONE, ZERO, ONE], &[3])?.with_grad()?;
                let seed = Tensor::from_slice(&[ONE; 3], &[3])?;
                derivatives(&x, &x.powf(ZERO).await?, &seed, &[ZERO; 3]).await?;
                derivatives(&x, &x.powf(ONE).await?, &seed, &[ONE; 3]).await?;
                // p is even and representable, but p-1 does not fit the coefficient.
                let huge = D::from_parts(BigInteger::ONE, -200);
                // At ±1, p*(p-1) rounds to 10^400 in either width. This term
                // needs the history of the saved power, not just its value.
                let curvature = D::from_parts(BigInteger::ONE, -400);
                for d in derivatives(&x, &x.powf(huge).await?, &seed, &[-huge, ZERO, huge]).await? {
                    let second = grad(&d.sum(.., false).await?, &[&x]).await?;
                    values(&second[0], &[curvature, ZERO, curvature]).await?;
                }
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
