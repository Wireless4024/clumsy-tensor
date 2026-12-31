use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::{
    creation,
    shape,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    autograd::{
        self,
        ConstantOutputs,
    },
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
const ALLOW: ConstantOutputs = ConstantOutputs::Allow;
macro_rules! width {
    ($module:ident,$limbs:literal,$tail:literal) => {
        mod $module {
            use super::*;
            type Decimal = BigDecimal<$limbs>;
            fn integer(value: i64) -> Decimal {
                Decimal::from(BigInteger::from(value))
            }
            fn near(value: i64, tail: i64) -> Decimal {
                let mut base = BigInteger::<$limbs>::ONE;
                for _ in 0..$tail {
                    base = base * BigInteger::TEN;
                }
                Decimal::from_parts(base * BigInteger::from(value) + BigInteger::from(tail), $tail)
            }
            fn tenth(value: i64) -> Decimal {
                Decimal::from_parts(BigInteger::from(value), 1)
            }
            async fn make(values: &[Decimal], shape: &[usize], device: &Device) -> Result<Tensor> {
                Tensor::from_slice_on(values, shape, device).await
            }
            async fn values(value: &Tensor, expected: &[Decimal]) -> Result<()> {
                let cpu = value.detach().contiguous().await?.to_device(&Device::Cpu).await?;
                assert_eq!(&*cpu.as_slice::<Decimal>()?, expected);
                Ok(())
            }
            async fn selection(device: &Device) -> Result<()> {
                let x = make(&[integer(1), integer(2)], &[2], device).await?.with_grad()?;
                let mask = Tensor::from_slice_on(&[1u8, 0], &[2], device).await?;
                let loss = mask
                    .where_cond(&x.sqr().await?, &x.cube().await?)
                    .await?
                    .sum(.., false)
                    .await?;
                let one = creation::ones_like(&x).await?;
                let zero = make(&[Decimal::ZERO; 2], &[2], device).await?;
                let input = [&one, &zero, &zero];
                let series = autograd::taylor(&[&loss], &[&x], &[&input], REJECT).await?;
                for (degree, expected) in [9, 14, 7, 1].into_iter().enumerate() {
                    values(&series[degree][0], &[integer(expected)]).await?;
                }
                values(
                    &autograd::grad(&mask.where_cond(&x, &x).await?.sum(.., false).await?, &[&x]).await?[0],
                    &[Decimal::ONE; 2],
                )
                .await?;

                let row = make(&[integer(1), integer(2), integer(3)], &[1, 3], device)
                    .await?
                    .with_grad()?;
                let scalar = make(&[integer(5)], &[], device).await?.with_grad()?;
                let mask = Tensor::from_slice_on(&[1u32, 0], &[2, 1], device).await?;
                let selected = mask.where_cond(&row, &scalar).await?;
                let gradient = autograd::grad_graph(&selected.sum(.., false).await?, &[&row, &scalar]).await?;
                values(&gradient[0], &[Decimal::ONE; 3]).await?;
                values(&gradient[1], &[integer(3)]).await?;
                let direction = make(&[integer(7)], &[], device).await?;
                let tangent = autograd::jvp(&[&selected], &[&scalar], &[&direction], REJECT).await?;
                assert_eq!(tangent[0].layout().dims().collect::<Vec<_>>(), [2, 3]);
                values(
                    &tangent[0],
                    &[
                        Decimal::ZERO,
                        Decimal::ZERO,
                        Decimal::ZERO,
                        integer(7),
                        integer(7),
                        integer(7),
                    ],
                )
                .await?;

                let signs = make(&[near(-2, 1), Decimal::ZERO, near(3, 1)], &[3], device)
                    .await?
                    .with_grad()?;
                let seed = signs.sqr().await?;
                let absolute = signs.abs().await?;
                let vjp = autograd::vjp_graph(&[(&absolute, &seed)], &[&signs], REJECT).await?;
                values(&vjp[0], &[near(-4, 4), Decimal::ZERO, near(9, 6)]).await?;
                values(
                    &autograd::grad(&vjp[0].sum(.., false).await?, &[&signs]).await?[0],
                    &[near(4, -2), Decimal::ZERO, near(6, 2)],
                )
                .await?;
                let zeros = make(&[Decimal::ZERO; 3], &[3], device).await?;
                let coefficients = [&seed, &zeros, &zeros];
                let series = autograd::taylor_graph(&[&absolute], &[&signs], &[&coefficients], REJECT).await?;
                values(&series[1][0], &[near(-4, 4), Decimal::ZERO, near(9, 6)]).await?;
                values(
                    &autograd::grad(&series[1][0].sum(.., false).await?, &[&signs]).await?[0],
                    &[near(4, -2), Decimal::ZERO, near(6, 2)],
                )
                .await?;
                values(&series[2][0], &[Decimal::ZERO; 3]).await?;

                let a = make(&[near(1, 1), integer(1), integer(2)], &[3], device)
                    .await?
                    .with_grad()?;
                let b = make(&[integer(1), near(1, 1), integer(2)], &[3], device)
                    .await?
                    .with_grad()?;
                let da = make(&[integer(2), integer(4), integer(6)], &[3], device)
                    .await?
                    .with_grad()?;
                let db = make(&[integer(3), integer(5), integer(7)], &[3], device)
                    .await?
                    .with_grad()?;
                let seed = make(&[integer(3), integer(5), integer(7)], &[3], device)
                    .await?
                    .with_grad()?;
                let ca = make(&[integer(9), integer(11), integer(13)], &[3], device).await?;
                let cb = make(&[integer(10), integer(12), integer(14)], &[3], device).await?;
                for maximum in [false, true] {
                    let y = if maximum {
                        a.maximum(&b).await?
                    } else {
                        a.minimum(&b).await?
                    };
                    let primal = if maximum {
                        [near(1, 1), near(1, 1), integer(2)]
                    } else {
                        [integer(1), integer(1), integer(2)]
                    };
                    values(&y, &primal).await?;
                    let vjp = autograd::vjp_graph(&[(&y, &seed)], &[&a, &b], REJECT).await?;
                    let wants = if maximum {
                        [
                            [integer(3), Decimal::ZERO, tenth(35)],
                            [Decimal::ZERO, integer(5), tenth(35)],
                        ]
                    } else {
                        [
                            [Decimal::ZERO, integer(5), tenth(35)],
                            [integer(3), Decimal::ZERO, tenth(35)],
                        ]
                    };
                    values(&vjp[0], &wants[0]).await?;
                    values(&vjp[1], &wants[1]).await?;
                    let weights = if maximum {
                        [Decimal::ONE, Decimal::ZERO, tenth(5)]
                    } else {
                        [Decimal::ZERO, Decimal::ONE, tenth(5)]
                    };
                    values(
                        &autograd::grad(&vjp[0].sum(.., false).await?, &[&seed]).await?[0],
                        &weights,
                    )
                    .await?;
                    let first = if maximum {
                        [integer(2), integer(5), tenth(65)]
                    } else {
                        [integer(3), integer(4), tenth(65)]
                    };
                    values(
                        &autograd::jvp(&[&y], &[&a, &b], &[&da, &db], REJECT).await?[0],
                        &first,
                    )
                    .await?;
                    let ac = [&da, &ca];
                    let bc = [&db, &cb];
                    let series = autograd::taylor_graph(&[&y], &[&a, &b], &[&ac, &bc], REJECT).await?;
                    values(&series[1][0], &first).await?;
                    let second = if maximum {
                        [integer(9), integer(12), tenth(135)]
                    } else {
                        [integer(10), integer(11), tenth(135)]
                    };
                    values(&series[2][0], &second).await?;
                    values(
                        &autograd::grad(&series[1][0].sum(.., false).await?, &[&da]).await?[0],
                        &weights,
                    )
                    .await?;
                }
                values(
                    &autograd::grad(&a.maximum(&a).await?.sum(.., false).await?, &[&a]).await?[0],
                    &[Decimal::ONE; 3],
                )
                .await?;
                Ok(())
            }
            async fn piecewise_separation(device: &Device) -> Result<()> {
                let large = Decimal::from_parts(BigInteger::ONE, if $limbs == 3 { -40 } else { -200 });
                let mut coefficient = BigInteger::<$limbs>::ONE;
                for _ in 0..Decimal::max_precision() {
                    coefficient = coefficient * BigInteger::TEN;
                }
                let extreme = Decimal::from_parts(coefficient - BigInteger::ONE, i32::MIN);
                let a = make(&[integer(2), integer(1), integer(2)], &[3], device)
                    .await?
                    .with_grad()?;
                let b = make(&[integer(1), integer(2), integer(1)], &[3], device)
                    .await?
                    .with_grad()?;
                for maximum in [false, true] {
                    let da = make(
                        &[
                            if maximum { Decimal::ONE } else { large },
                            if maximum { large } else { Decimal::ONE },
                            extreme,
                        ],
                        &[3],
                        device,
                    )
                    .await?
                    .with_grad()?;
                    let db = make(
                        &[
                            if maximum { large } else { Decimal::ONE },
                            if maximum { Decimal::ONE } else { large },
                            extreme,
                        ],
                        &[3],
                        device,
                    )
                    .await?
                    .with_grad()?;
                    let y = if maximum {
                        a.maximum(&b).await?
                    } else {
                        a.minimum(&b).await?
                    };
                    let tangent = autograd::jvp_graph(&[&y], &[&a, &b], &[&da, &db], REJECT).await?;
                    values(&tangent[0], &[Decimal::ONE, Decimal::ONE, extreme]).await?;
                    let weights = if maximum {
                        [Decimal::ONE, Decimal::ZERO, Decimal::ONE]
                    } else {
                        [Decimal::ZERO, Decimal::ONE, Decimal::ZERO]
                    };
                    let seed = creation::ones_like(&tangent[0]).await?;
                    values(
                        &autograd::vjp(&[(&tangent[0], &seed)], &[&da], REJECT).await?[0],
                        &weights,
                    )
                    .await?;
                    let ac = [&da];
                    let bc = [&db];
                    let series = autograd::taylor_graph(&[&y], &[&a, &b], &[&ac, &bc], REJECT).await?;
                    values(&series[1][0], &[Decimal::ONE, Decimal::ONE, extreme]).await?;
                    values(
                        &autograd::vjp(&[(&series[1][0], &seed)], &[&da], REJECT).await?[0],
                        &weights,
                    )
                    .await?;
                }
                Ok(())
            }
            async fn mask_transport(device: &Device) -> Result<()> {
                let stored = [
                    "1.0".parse::<Decimal>()?,
                    "2.00".parse::<Decimal>()?,
                    "3.000".parse::<Decimal>()?,
                    "-4.0000".parse::<Decimal>()?,
                ];
                let backing = [
                    integer(99),
                    stored[0],
                    stored[1],
                    integer(99),
                    stored[2],
                    stored[3],
                    integer(99),
                ];
                let on_true = make(&backing, &[7], device)
                    .await?
                    .view(DynLayout::strided(&[2, 2], &[3, 1])?, 1)?;
                let fallback = "9.00".parse::<Decimal>()?;
                let on_false = make(&[fallback], &[], device).await?;
                let masks = [
                    Tensor::from_slice_on(&[0u8, 2, 0, 1], &[2, 2], device).await?,
                    Tensor::from_slice_on(&[0u16, 2, 0, 1], &[2, 2], device).await?,
                    Tensor::from_slice_on(&[0u32, 2, 0, 1], &[2, 2], device).await?,
                    Tensor::from_slice_on(&[0i64, 2, 0, -1], &[2, 2], device).await?,
                ];
                for mask in masks {
                    let y = mask
                        .permute(&[1, 0])?
                        .where_cond(&on_true, &on_false)
                        .await?
                        .to_device(&Device::Cpu)
                        .await?;
                    for (actual, expected) in y
                        .as_slice::<Decimal>()?
                        .iter()
                        .zip([fallback, fallback, stored[2], stored[3]])
                    {
                        assert_eq!(actual.coefficient(), expected.coefficient());
                        assert_eq!(actual.scale(), expected.scale());
                    }
                }
                Ok(())
            }
            async fn composition(device: &Device) -> Result<()> {
                let x = make(
                    &[
                        integer(1),
                        integer(2),
                        integer(3),
                        integer(4),
                        integer(5),
                        integer(6),
                    ],
                    &[2, 3],
                    device,
                )
                .await?
                .with_grad()?;
                let transposed = x.permute(&[1, 0])?;
                let part = transposed.narrow(0, 1, 1)?;
                let empty = transposed.narrow(0, 3, 0)?;
                let y = shape::cat(&[&part, &empty, &part], 0)
                    .await?
                    .sqr()
                    .await?
                    .sum(.., false)
                    .await?;
                let gradient = autograd::grad_graph(&y, &[&x]).await?;
                values(
                    &gradient[0],
                    &[
                        integer(0),
                        integer(8),
                        integer(0),
                        integer(0),
                        integer(20),
                        integer(0),
                    ],
                )
                .await?;
                values(
                    &autograd::grad(&gradient[0].sum(.., false).await?, &[&x]).await?[0],
                    &[
                        integer(0),
                        integer(4),
                        integer(0),
                        integer(0),
                        integer(4),
                        integer(0),
                    ],
                )
                .await?;
                values(
                    &autograd::grad(&empty.sum(.., false).await?, &[&x]).await?[0],
                    &[Decimal::ZERO; 6],
                )
                .await?;
                let one = creation::ones_like(&x).await?;
                let taylor = autograd::taylor(&[&y], &[&x], &[&[&one]], REJECT).await?;
                values(&taylor[1][0], &[integer(28)]).await?;
                Ok(())
            }
            async fn jacobians(device: &Device) -> Result<()> {
                let raw = make(&[integer(99), near(1, 1), integer(99), near(2, -1)], &[4], device).await?;
                let x = raw.view(DynLayout::strided(&[2], &[2])?, 1)?.with_grad()?;
                let a = x.narrow(0, 0, 1)?.contiguous().await?.reshape(&[])?;
                let b = x.narrow(0, 1, 1)?.contiguous().await?.reshape(&[])?;
                let left = a
                    .cube()
                    .await?
                    .add(&a.mul(&b).await?.mul_scalar(Decimal::TWO).await?)
                    .await?;
                let y = shape::cat(&[&left.reshape(&[1])?, &b.sqr().await?.reshape(&[1])?], 0).await?;
                let expected = [near(7, 4), near(2, 2), Decimal::ZERO, near(4, -2)];
                for forward in [true, false] {
                    for graph in [false, true] {
                        let blocks = clumsy_tensor::no_grad(async {
                            match (forward, graph) {
                                (true, false) => autograd::jacfwd(&[&y], &[&x], REJECT).await,
                                (true, true) => autograd::jacfwd_graph(&[&y], &[&x], REJECT).await,
                                (false, false) => autograd::jacrev(&[&y], &[&x], REJECT).await,
                                (false, true) => autograd::jacrev_graph(&[&y], &[&x], REJECT).await,
                            }
                        })
                        .await?;
                        let j = &blocks[0][0];
                        assert_eq!(j.layout().dims().collect::<Vec<_>>(), [2, 2]);
                        values(j, &expected).await?;
                        if graph {
                            values(
                                &autograd::grad(&j.sum(.., false).await?, &[&x]).await?[0],
                                &[near(8, 6), integer(4)],
                            )
                            .await?;
                        }
                    }
                }
                let loss = y.sum(.., false).await?;
                values(&loss, &[near(9, 1)]).await?;
                let gradient = autograd::grad_graph(&loss, &[&x]).await?;
                let hessian = autograd::jacrev(&[&gradient[0]], &[&x], ALLOW).await?;
                values(&hessian[0][0], &[near(6, 6), integer(2), integer(2), integer(2)]).await?;
                let direction = make(&[integer(3), integer(-2)], &[2], device).await?;
                values(
                    &autograd::hvp(&loss, &[&x], &[&direction]).await?[0],
                    &[near(14, 18), integer(2)],
                )
                .await?;
                Ok(())
            }
            async fn casts(device: &Device) -> Result<()> {
                let x = Tensor::from_slice_on(&[1.25f64], &[], device)
                    .await?
                    .with_grad()?;
                let direction = Tensor::from_slice_on(&[0.75f64], &[], device)
                    .await?
                    .with_grad()?;
                let zero = Tensor::from_slice_on(&[0f64], &[], device).await?;
                let coefficients = [&direction, &zero, &zero];
                let y = x
                    .to_dtype(<Decimal as clumsy_compute::Scalar>::DTYPE)
                    .await?
                    .sqr()
                    .await?;
                let series = autograd::taylor_graph(&[&y], &[&x], &[&coefficients], REJECT).await?;
                let expected = [
                    "1.5625".parse::<Decimal>()?,
                    "1.875".parse::<Decimal>()?,
                    "0.5625".parse::<Decimal>()?,
                    Decimal::ZERO,
                ];
                for k in 0..4 {
                    values(&series[k][0], &[expected[k]]).await?;
                }
                let gradient = autograd::grad(&series[1][0], &[&x, &direction]).await?;
                for (value, expected) in gradient.iter().zip([1.5f64, 2.5]) {
                    assert_eq!(
                        value.to_device(&Device::Cpu).await?.as_slice::<f64>()?[0],
                        expected
                    );
                }
                let x = make(&["1.25".parse::<Decimal>()?], &[], device)
                    .await?
                    .with_grad()?;
                let direction = make(&["0.75".parse::<Decimal>()?], &[], device).await?;
                let y = x.to_dtype(DType::F64).await?.sqr().await?;
                let coefficients = [&direction];
                let series = autograd::taylor(&[&y], &[&x], &[&coefficients], REJECT).await?;
                assert_eq!(
                    series[1][0].to_device(&Device::Cpu).await?.as_slice::<f64>()?[0],
                    1.875
                );
                Ok(())
            }
            async fn checkpoint(device: &Device) -> Result<()> {
                use clumsy_tensor::{
                    OutputSpec,
                    ValueSpec,
                    operation::checkpoint::region,
                };
                let x = make(&[near(1, 1)], &[], device).await?.with_grad()?;
                let direction = make(&[near(1, 2)], &[], device).await?.with_grad()?;
                let [y] = region(
                    &[x.clone(), x.clone()],
                    [OutputSpec {
                        value: ValueSpec::of(&x),
                        cotangent: x.gradient_spec(),
                    }],
                    async |[a, b]| Ok([a.sqr().await?.mul(b).await?]),
                )
                .await?;
                values(&autograd::grad_graph(&y, &[&x]).await?[0], &[near(3, 6)]).await?;
                values(
                    &autograd::jvp_graph(&[&y], &[&x], &[&direction], REJECT).await?[0],
                    &[near(3, 12)],
                )
                .await?;
                let zero = make(&[Decimal::ZERO], &[], device).await?;
                let coefficients = [&direction, &zero, &zero];
                for graph in [false, true] {
                    let rows = if graph {
                        autograd::taylor_graph(&[&y], &[&x], &[&coefficients], REJECT).await?
                    } else {
                        autograd::taylor(&[&y], &[&x], &[&coefficients], REJECT).await?
                    };
                    for (row, expected) in rows
                        .iter()
                        .zip([near(1, 3), near(3, 12), near(3, 15), near(1, 6)])
                    {
                        values(&row[0], &[expected]).await?;
                    }
                    if graph {
                        let g = autograd::grad(&rows[1][0], &[&x, &direction]).await?;
                        values(&g[0], &[near(6, 18)]).await?;
                        values(&g[1], &[near(3, 6)]).await?;
                    } else {
                        assert!(!rows[1][0].requires_grad());
                    }
                }
                Ok(())
            }
            #[clumsy_compute_macros::test]
            async fn cpu_checkpoint() -> Result<()> {
                checkpoint(&Device::Cpu).await
            }
            #[clumsy_compute_macros::test]
            async fn cpu_selection() -> Result<()> {
                selection(&Device::Cpu).await?;
                mask_transport(&Device::Cpu).await
            }
            #[clumsy_compute_macros::test]
            async fn cpu_piecewise_separation() -> Result<()> {
                piecewise_separation(&Device::Cpu).await
            }
            #[clumsy_compute_macros::test]
            async fn cpu_sum_squares_derivatives() -> Result<()> {
                let a = near(1, 1);
                let x = Tensor::from_slice(&[a, integer(2)], &[2])?.with_grad()?;
                let v = Tensor::from_slice(&[Decimal::ONE, a], &[2])?;
                let loss = clumsy_tensor::operation::reduction::sum_squares_to_shape(&x, &[]).await?;
                values(&loss, &[near(5, 2)]).await?;
                let gradient = autograd::grad_graph(&loss, &[&x]).await?;
                values(&gradient[0], &[near(2, 2), integer(4)]).await?;
                let tangent = autograd::jvp(&[&loss, &gradient[0]], &[&x], &[&v], REJECT).await?;
                values(&tangent[0], &[near(6, 6)]).await?;
                values(&tangent[1], &[integer(2), near(2, 2)]).await
            }
            #[clumsy_compute_macros::test]
            async fn cpu_extrema_curvature() -> Result<()> {
                // min(row maxima) = a = 1 + δ. The fixed tie rule gives each
                // copy of a half the gradient; the direction moves a by one.
                let a = near(1, 1);
                let x = Tensor::from_slice(&[a, a, near(1, 2), Decimal::ONE], &[2, 2])?.with_grad()?;
                let v = Tensor::from_slice(&[0, 2, 3, 4].map(integer), &[2, 2])?;
                let loss = x.max(-1, false).await?.min(.., false).await?.powi(4).await?;
                let gradient = autograd::grad_graph(&loss, &[&x]).await?;
                let forward = autograd::jvp_graph(&[&gradient[0]], &[&x], &[&v], REJECT).await?;
                let reverse = autograd::hvp_graph(&loss, &[&x], &[&v]).await?;
                // Each winning component of H v is 6a²; δ² rounds away.
                let winners = |d| [d, d, Decimal::ZERO, Decimal::ZERO];
                for h in [&forward[0], &reverse[0]] {
                    values(h, &winners(near(6, 12))).await?;
                }
                let third = autograd::jvp_graph(&[&reverse[0]], &[&x], &[&v], REJECT).await?;
                values(&third[0], &winners(near(12, 12))).await?;
                let fourth = autograd::jvp(&[&third[0]], &[&x], &[&v], REJECT).await?;
                values(&fourth[0], &winners(integer(12))).await
            }
            #[clumsy_compute_macros::test]
            async fn cpu_composition() -> Result<()> {
                composition(&Device::Cpu).await?;
                jacobians(&Device::Cpu).await
            }
            #[clumsy_compute_macros::test]
            async fn cpu_cast_taylor() -> Result<()> {
                casts(&Device::Cpu).await
            }
        }
    };
}
width!(decimal128, 3, 18);
width!(decimal512, 15, 100);

#[clumsy_compute_macros::test]
async fn saved_selection_mask_cannot_alias_a_reused_gradient() -> Result<()> {
    let x = Tensor::from_slice(&[2f64], &[])?.with_grad()?;
    let mut store = backward(&x.sqr().await?, None, BackwardMode::Detached).await?;
    let held = store.get(&x)?.unwrap().clone();
    let mask = held.detach().reinterpret(DType::U8)?.narrow(0, 0, 1)?.reshape(&[])?;
    let y = mask.where_cond(&x.sqr().await?, &x.cube().await?).await?;
    store.reset();
    let error = store
        .accumulate(&y, None)
        .await
        .expect_err("saved mask aliases the reused destination");
    assert_eq!(
        error.downcast_ref::<clumsy_tensor::TensorError>(),
        Some(&clumsy_tensor::TensorError::AliasedMutation)
    );
    assert_eq!(held.as_slice::<f64>()?, [4.]);
    Ok(())
}
