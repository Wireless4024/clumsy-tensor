use clumsy_compute::ops::Sqrt;
use clumsy_tensor::autograd::{
    ConstantOutputs,
    TaylorRows,
    direction_coefficients,
    grad,
    jet_graph,
    taylor,
    taylor_graph,
    taylor_graph_with,
    taylor_with,
};
use clumsy_tensor::operation::reduction;
use clumsy_tensor::operation::{
    creation,
    shape,
};
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tanh,
    TanhVariant,
    Tensor,
    no_grad,
};
#[path = "common/unsupported.rs"]
mod unsupported;
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
const ALLOW: ConstantOutputs = ConstantOutputs::Allow;
async fn make(dtype: DType, values: &[f64], shape: &[usize]) -> Result<Tensor> {
    match dtype {
        DType::F32 => {
            Tensor::from_slice_on(
                &values.iter().map(|v| *v as f32).collect::<Vec<_>>(),
                shape,
                &Device::Cpu,
            )
            .await
        }
        DType::F64 => Tensor::from_slice_on(values, shape, &Device::Cpu).await,
        _ => unreachable!(),
    }
}
async fn compare(a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!(
        a.layout().dims().collect::<Vec<_>>(),
        b.layout().dims().collect::<Vec<_>>()
    );
    let a = a.detach().to_dtype(DType::F64).await?.contiguous().await?;
    let b = b.detach().to_dtype(DType::F64).await?.contiguous().await?;
    for (&a, &b) in a.as_slice::<f64>()?.iter().zip(b.as_slice::<f64>()?.iter()) {
        let tolerance = 5e-5 * a.abs().max(b.abs()).max(1.);
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() < tolerance,
            "{a} != {b}"
        );
    }
    Ok(())
}
async fn scalar(dtype: DType, value: f64) -> Result<Tensor> {
    make(dtype, &[value], &[]).await
}

#[clumsy_compute_macros::test]
async fn abs_uses_fixed_positive_zero_at_signed_zero_and_nan() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = make(dtype, &[-1., -0., 0., f64::NAN, 1.], &[5]).await?.with_grad()?;
        let dx = make(dtype, &[-2.; 5], &[5]).await?;
        let rows = taylor(&[&x.abs().await?], &[&x], &[&[&dx]], REJECT).await?;
        let first = rows[1][0].to_dtype(DType::F64).await?;
        // The factor is +0, but multiplication by a negative coefficient gives -0.
        for (&got, expected) in first.as_slice::<f64>()?.iter().zip([2f64, -0., -0., -0., -2.]) {
            assert_eq!(got.to_bits(), expected.to_bits());
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn composed_arithmetic_shapes_and_retained_gradients() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = make(dtype, &[1., 2., 3., 4.], &[2, 2]).await?.with_grad()?;
        let y = make(dtype, &[0.4, 0.7, 0.2, 0.5], &[2, 2]).await?.with_grad()?;
        let x1 = make(dtype, &[0.2, 0.1, 0.3, -0.1], &[2, 2]).await?.with_grad()?;
        let x2 = make(dtype, &[0.03, 0.05, -0.02, 0.01], &[2, 2]).await?.with_grad()?;
        let y1 = make(dtype, &[0.1, -0.2, 0.05, 0.08], &[2, 2]).await?.with_grad()?;
        let y2 = make(dtype, &[0., 0.01, -0.02, 0.03], &[2, 2]).await?.with_grad()?;
        let output = async |a: &Tensor, b: &Tensor| -> Result<Tensor> {
            let dot = a.matmul(b, None).await?.permute(&[1, 0])?;
            let mixed = dot
                .mul(&a.sqr().await?.add(b).await?)
                .await?
                .div(&b.add(&scalar(dtype, 2.).await?).await?)
                .await?;
            mixed.reshape(&[4])?.add(&a.reshape(&[4])?).await
        };
        let actual = output(&x, &y).await?;
        for graph in [false, true] {
            let rows = if graph {
                taylor_graph(&[&actual, &actual], &[&x, &y], &[&[&x1, &x2], &[&y1, &y2]], REJECT).await?
            } else {
                taylor(&[&actual, &actual], &[&x, &y], &[&[&x1, &x2], &[&y1, &y2]], REJECT).await?
            };
            let oracle = jet_graph(&[&x, &y], &[&[&x1, &x2], &[&y1, &y2]], REJECT, async |a| {
                let z = output(&a[0], &a[1]).await?;
                Ok(vec![z.clone(), z])
            })
            .await?;
            assert_eq!(rows.len(), 3);
            for k in 0..rows.len() {
                for i in 0..2 {
                    compare(&rows[k][i], &oracle[k][i]).await?;
                }
                if graph {
                    for (actual, expected) in grad(&rows[k][0].sum(.., false).await?, &[&x, &y, &x1, &x2, &y1, &y2])
                        .await?
                        .iter()
                        .zip(grad(&oracle[k][0].sum(.., false).await?, &[&x, &y, &x1, &x2, &y1, &y2]).await?)
                    {
                        compare(actual, &expected).await?;
                    }
                } else {
                    assert!(!rows[k][0].requires_grad());
                }
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn smooth_unary_exp_tanh_sin_cos_and_aliases() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = make(dtype, &[-0.15, 0.12], &[2]).await?.with_grad()?;
        let a = make(dtype, &[0.10, -0.08], &[2]).await?.with_grad()?;
        let b = make(dtype, &[0.04, 0.03], &[2]).await?;
        let c = make(dtype, &[-0.02, 0.01], &[2]).await?;
        let output = async |x: &Tensor| -> Result<Tensor> {
            let t = x.apply(Tanh::new(TanhVariant::Accurate)).await?;
            t.exp()
                .await?
                .add(&x.sin().await?)
                .await?
                .sub(&x.cos().await?)
                .await?
                .mul(&x.sqr().await?.add(&scalar(dtype, 2.).await?).await?)
                .await
        };
        let primal = output(&x).await?;
        let actual = taylor_graph(&[&primal, &primal], &[&x], &[&[&a, &b, &c]], REJECT).await?;
        let expected = jet_graph(&[&x], &[&[&a, &b, &c]], REJECT, async |p| {
            let y = output(&p[0]).await?;
            Ok(vec![y.clone(), y])
        })
        .await?;
        for k in 0..4 {
            for j in 0..2 {
                compare(&actual[k][j], &expected[k][j]).await?;
            }
            for (v, w) in grad(&actual[k][0].sum(.., false).await?, &[&x, &a])
                .await?
                .iter()
                .zip(grad(&expected[k][0].sum(.., false).await?, &[&x, &a]).await?)
            {
                compare(v, &w).await?;
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn preflight_constants_unselected_and_recording_mode() -> Result<()> {
    let dtype = DType::F64;
    let x = scalar(dtype, 2.).await?.with_grad()?;
    let y = scalar(dtype, 3.).await?.with_grad()?;
    let dir = scalar(dtype, 0.5).await?.with_grad()?;
    let unsupported = unsupported::terminal_only(&y).await?;
    let composite = x.add(&unsupported).await?;
    // The unsupported producer depends only on y, which is constant along the path.
    let constant_branch = taylor(&[&composite], &[&x], &[&[&dir]], REJECT).await?;
    compare(&constant_branch[1][0], &dir).await?;
    assert!(
        taylor(
            &[&x.add(&unsupported::terminal_only(&x).await?).await?],
            &[&x],
            &[&[&dir]],
            REJECT
        )
        .await
        .is_err()
    );
    let zero = taylor(&[&unsupported], &[&x], &[&[]], REJECT).await?;
    compare(&zero[0][0], &unsupported).await?;
    let detached = scalar(dtype, 17.).await?;
    assert!(taylor(&[&detached], &[&x], &[&[&dir]], REJECT).await.is_err());
    let allowed = taylor(&[&detached], &[&x], &[&[&dir]], ALLOW).await?;
    compare(&allowed[0][0], &detached).await?;
    compare(&allowed[1][0], &scalar(dtype, 0.).await?).await?;
    let other = scalar(DType::F32, 1.).await?;
    assert!(taylor(&[&x], &[&x], &[&[&other]], REJECT).await.is_err());
    assert!(taylor(&[&x], &[&x, &y], &[&[&dir]], REJECT).await.is_err());
    assert!(taylor(&[&x], &[&x, &x], &[&[&dir], &[&dir]], REJECT).await.is_err());
    let rejected = taylor_graph(&[&x.tanh().await?], &[&x], &[&[&dir]], REJECT)
        .await
        .expect_err("default tanh variant has no Taylor rule");
    assert!(
        format!("{rejected:#}").contains("Tanh::new(TanhVariant::Accurate)"),
        "{rejected:#}"
    );
    let out = x.mul(&y).await?;
    let series = no_grad(async {
        let result = taylor_graph(&[&out], &[&x], &[&[&dir]], REJECT).await?;
        assert!(!x.sqr().await?.requires_grad());
        Ok::<_, clumsy_tensor::Error>(result)
    })
    .await?;
    assert!(x.sqr().await?.requires_grad());
    compare(&series[1][0], &scalar(dtype, 1.5).await?).await?;
    compare(&grad(&series[1][0], &[&dir, &y]).await?[0], &scalar(dtype, 3.).await?).await?;
    assert!(
        clumsy_tensor::capture::with_capture(async { taylor_graph(&[&out], &[&x], &[&[&dir]], REJECT).await })
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn callback_form_rows_and_direction_seeds() -> Result<()> {
    let dtype = DType::F64;
    let w = make(dtype, &[0.5, -0.25], &[2]).await?.with_grad()?;
    // A nonleaf expansion point: the callback form expands around w*w without detaching it.
    let point = w.sqr().await?;
    let direction = make(dtype, &[1., 2.], &[2]).await?;
    let seeds = direction_coefficients(&direction, 3).await?;
    assert_eq!(seeds.len(), 3);
    compare(&seeds[1], &creation::full_like(&direction, 0.).await?).await?;
    assert!(seeds[2].layout().is_contiguous() && !seeds[2].requires_grad());
    let refs = seeds.iter().collect::<Vec<_>>();
    let rows = TaylorRows::new(
        taylor_graph_with(&[&point], &[refs.as_slice()], REJECT, async |q| {
            Ok(vec![q[0].exp().await?])
        })
        .await?,
    )?;
    assert_eq!((rows.order(), rows.outputs()), (3, 1));
    // exp(p + d t) has c_k = exp(p) d^k / k!, so the k-th path derivative is exp(p) d^k.
    let (p, d) = ([0.25f64, 0.0625], [1f64, 2.]);
    for k in 0..=3 {
        let expected = make(
            dtype,
            &[p[0].exp() * d[0].powi(k as i32), p[1].exp() * d[1].powi(k as i32)],
            &[2],
        )
        .await?;
        compare(&rows.derivative(k, 0).await?, &expected).await?;
        compare(&rows[k][0], rows.coefficient(k, 0)?).await?;
    }
    // The primal kept its history: d/dw sum(c_1) = d/dw sum(exp(w^2) d) = 2 w exp(w^2) d.
    let gradient = grad(&rows.coefficient(1, 0)?.sum(.., false).await?, &[&w]).await?;
    compare(
        &gradient[0],
        &make(
            dtype,
            &[2. * 0.5 * p[0].exp() * d[0], 2. * -0.25 * p[1].exp() * d[1]],
            &[2],
        )
        .await?,
    )
    .await?;
    let detached = taylor_with(&[&point], &[refs.as_slice()], REJECT, async |q| {
        Ok(vec![q[0].exp().await?])
    })
    .await?;
    assert!(!detached[3][0].requires_grad());
    compare(&detached[3][0], rows.coefficient(3, 0)?).await?;
    assert!(TaylorRows::new(vec![vec![point.clone()], vec![]]).is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn nonleaf_inputs_are_independent_variables() -> Result<()> {
    let dtype = DType::F64;
    let w = make(dtype, &[0.5, -0.25], &[2]).await?.with_grad()?;
    // x has no Taylor rule of its own; as a selected input its producer is never visited.
    let x = unsupported::terminal_only(&w).await?;
    let dir = make(dtype, &[1., 2.], &[2]).await?;
    let y = x.exp().await?;
    let rows = taylor_graph(&[&y], &[&x], &[&[&dir, &dir]], REJECT).await?;
    let fresh = x.detach().with_grad()?;
    let reference = taylor(&[&fresh.exp().await?], &[&fresh], &[&[&dir, &dir]], REJECT).await?;
    for k in 0..=2 {
        compare(&rows[k][0], &reference[k][0]).await?;
    }
    // The expansion point keeps its history: d/dw sum(c_1) = exp(x) * dir with x = w.
    let gradient = grad(&rows[1][0].sum(.., false).await?, &[&w]).await?;
    compare(&gradient[0], &x.exp().await?.mul(&dir).await?).await?;
    assert!(
        taylor(&[&y], &[&w], &[&[&dir]], REJECT).await.is_err(),
        "the producer is on the active path from w"
    );
    let dependent = taylor(&[&y], &[&w, &x], &[&[&dir], &[&dir]], REJECT)
        .await
        .expect_err("x is computed from w");
    assert!(
        format!("{dependent:#}").contains("computed from another selected input"),
        "{dependent:#}"
    );
    // A view of a leaf is an ordinary nonleaf selection.
    let view = w.reshape(&[2, 1])?;
    let column = dir.reshape(&[2, 1])?;
    let rows = taylor(&[&view.sqr().await?], &[&view], &[&[&column]], REJECT).await?;
    compare(&rows[1][0], &view.mul(&column).await?.mul_scalar(2f64).await?).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn typed_fma_cat_slice_gather_and_multioutput_dag() -> Result<()> {
    use clumsy_compute::ops::Policy;
    use clumsy_tensor::operation::{
        self,
        fma::Fma,
    };
    for dtype in [DType::F32, DType::F64] {
        let x = make(dtype, &[0.1, 0.3, 0.5, 0.7, 0.9, 1.1], &[3, 2])
            .await?
            .with_grad()?;
        let y = make(dtype, &[0.7, 0.6, 0.5, 0.4, 0.3, 0.2], &[3, 2])
            .await?
            .with_grad()?;
        let u = make(dtype, &[0.01, 0.02, 0.03, 0.04, 0.05, 0.06], &[3, 2])
            .await?
            .with_grad()?;
        let v = make(dtype, &[-0.04, 0.02, 0.08, 0.01, 0.03, 0.05], &[3, 2])
            .await?
            .with_grad()?;
        let x1 = make(dtype, &[0., 0.01, 0.01, 0.02, 0.02, 0.03], &[3, 2]).await?;
        let zero = make(dtype, &[0.; 6], &[3, 2]).await?;
        let output = async |x: &Tensor, y: &Tensor| -> Result<Vec<Tensor>> {
            let a = shape::gather_rows(&x.narrow(0, 1, 2)?, &[1, 0, 1]).await?;
            let b = shape::gather_rows(&y.narrow(0, 0, 2)?, &[0, 1, 0]).await?;
            let c = shape::cat(&[&a, &b], 0).await?;
            let f = operation::invoke(Fma(Policy::Full), &[c.clone(), c.clone(), c.clone()]).await?;
            let q = reduction::sum_to_shape(&f.narrow(0, 1, 3)?, &[1, 2]).await?;
            Ok(vec![q.clone(), q.add(&q).await?])
        };
        let primal = output(&x, &y).await?;
        let refs = [&primal[0], &primal[1]];
        let actual = taylor_graph(&refs, &[&x, &y], &[&[&u, &x1, &zero], &[&v, &zero, &zero]], REJECT).await?;
        let expected = jet_graph(
            &[&x, &y],
            &[&[&u, &x1, &zero], &[&v, &zero, &zero]],
            REJECT,
            async |p| output(&p[0], &p[1]).await,
        )
        .await?;
        for k in 0..4 {
            for i in 0..2 {
                compare(&actual[k][i], &expected[k][i]).await?;
                for (g, h) in grad(&actual[k][i].sum(.., false).await?, &[&x, &y, &u, &v])
                    .await?
                    .iter()
                    .zip(grad(&expected[k][i].sum(.., false).await?, &[&x, &y, &u, &v]).await?)
                {
                    compare(g, &h).await?;
                }
            }
        }
    }
    Ok(())
}

// Manual-only timing comparison; --include-ignored must not select it.
// #[clumsy_compute_macros::test]
#[allow(dead_code)]
async fn measured_composed_neural_graph_against_jet_graph() -> Result<()> {
    use std::time::Instant;
    let dtype = DType::F64;
    let x = make(
        dtype,
        &[
            0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.6,
        ],
        &[4, 4],
    )
    .await?
    .with_grad()?;
    let w = make(
        dtype,
        &[
            0.1, 0.2, 0.3, 0.1, 0.4, 0.2, 0.1, 0.3, 0.2, 0.1, 0.5, 0.4, 0.3, 0.4, 0.1, 0.2,
        ],
        &[4, 4],
    )
    .await?;
    let bias = make(dtype, &[0.1, 0.2, 0.3, 0.4], &[4]).await?;
    let direction = make(
        dtype,
        &[
            0.02, 0.01, 0.03, 0.01, 0.03, 0.02, 0.01, 0.02, 0.02, 0.03, 0.01, 0.02, 0.01, 0.01, 0.02, 0.03,
        ],
        &[4, 4],
    )
    .await?;
    let zero = make(dtype, &[0.; 16], &[4, 4]).await?;
    let compute = async |t: &Tensor| -> Result<Tensor> {
        t.matmul(&w, None)
            .await?
            .add(&bias)
            .await?
            .apply(Tanh::new(TanhVariant::Accurate))
            .await?
            .matmul(&w, None)
            .await?
            .sum(.., false)
            .await
    };
    let y = compute(&x).await?;
    for order in [4, 6] {
        let series = (0..order)
            .map(|j| if j == 0 { &direction } else { &zero })
            .collect::<Vec<_>>();
        let path = async || taylor_graph(&[&y], &[&x], &[&series], REJECT).await;
        let reference = async || jet_graph(&[&x], &[&series], REJECT, async |p| Ok(vec![compute(&p[0]).await?])).await;
        let actual = path().await?;
        let oracle = reference().await?;
        for (a, b) in actual.iter().zip(&oracle) {
            compare(&a[0], &b[0]).await?;
        }
        let mut fast = Vec::new();
        let mut slow = Vec::new();
        for _ in 0..7 {
            let now = Instant::now();
            std::hint::black_box(path().await?);
            fast.push(now.elapsed().as_secs_f64());
            let now = Instant::now();
            std::hint::black_box(reference().await?);
            slow.push(now.elapsed().as_secs_f64());
        }
        fast.sort_by(f64::total_cmp);
        slow.sort_by(f64::total_cmp);
        eprintln!(
            "TAYLOR_BENCH P{order} automatic_ms={:0.6} repeated_jet_ms={:0.6} speedup={:0.3}x",
            fast[3] * 1000.,
            slow[3] * 1000.,
            slow[3] / fast[3]
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn analytic_log_recip_sqrt_and_numeric_zero() -> Result<()> {
    use clumsy_compute::ops::Policy;
    for dtype in [DType::F32, DType::F64] {
        let x = make(dtype, &[0.8, 2.2], &[2]).await?.with_grad()?;
        let u = make(dtype, &[0.1, 0.2], &[2]).await?.with_grad()?;
        let v = make(dtype, &[0., 0.03], &[2]).await?;
        let output = async |a: &Tensor| -> Result<Tensor> {
            a.log()
                .await?
                .add(&a.recip_with(Policy::Full).await?)
                .await?
                .add(&a.apply(Sqrt(Policy::Full)).await?)
                .await
        };
        let primal = output(&x).await?;
        let fast = taylor_graph(&[&primal], &[&x], &[&[&u, &v]], REJECT).await?;
        let oracle = jet_graph(&[&x], &[&[&u, &v]], REJECT, async |a| Ok(vec![output(&a[0]).await?])).await?;
        for (row, refrow) in fast.iter().zip(oracle) {
            compare(&row[0], &refrow[0]).await?;
            for (g, h) in grad(&row[0].sum(.., false).await?, &[&x, &u])
                .await?
                .iter()
                .zip(grad(&refrow[0].sum(.., false).await?, &[&x, &u]).await?)
            {
                compare(g, &h).await?;
            }
        }
        assert!(
            taylor(&[&x.recip_with(Policy::Approx).await?], &[&x], &[&[&u]], REJECT)
                .await
                .is_err()
        );
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn native_unary_coefficients(device: Device) -> Result<()> {
    use clumsy_compute::ops::Policy;
    for dtype in [DType::F32, DType::F64] {
        let x = scalar(dtype, 2.).await?.to_device(&device).await?.with_grad()?;
        let a = scalar(dtype, 3.).await?.to_device(&device).await?.with_grad()?;
        let b = scalar(dtype, 5.).await?.to_device(&device).await?.with_grad()?;
        let output = x.sqr().await?;
        for graph in [false, true] {
            let rows = if graph {
                taylor_graph(&[&output], &[&x], &[&[&a, &b]], REJECT).await?
            } else {
                taylor(&[&output], &[&x], &[&[&a, &b]], REJECT).await?
            };
            for (row, want) in rows.iter().zip([4., 12., 29.]) {
                if !graph {
                    assert!(!row[0].requires_grad());
                }
                compare(
                    &row[0].detach().to_device(&Device::Cpu).await?,
                    &scalar(dtype, want).await?,
                )
                .await?;
            }
            if graph {
                for (value, want) in grad(&rows[2][0], &[&x, &a, &b]).await?.iter().zip([10., 6., 4.]) {
                    compare(&value.to_device(&Device::Cpu).await?, &scalar(dtype, want).await?).await?;
                }
            }
        }
        assert!(
            taylor(&[&x.recip_with(Policy::Approx).await?], &[&x], &[&[&a]], REJECT)
                .await
                .is_err()
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA arity exports"]
async fn cuda_unary_coefficients_and_retained_history() -> Result<()> {
    native_unary_coefficients(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP arity exports"]
async fn hip_unary_coefficients_and_retained_history() -> Result<()> {
    native_unary_coefficients(Device::hip(0)?).await
}
