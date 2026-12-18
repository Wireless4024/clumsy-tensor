use clumsy_tensor::autograd::{
    ConstantOutputs,
    TanhSeries,
    TaylorSeries,
    grad,
    grad_graph,
    hvp,
    vjp,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    no_grad,
};
#[path = "common/unsupported.rs"]
mod unsupported;

async fn make(dtype: DType, data: &[f64], dims: &[usize]) -> Result<Tensor> {
    match dtype {
        DType::F32 => {
            Tensor::from_slice_on(&data.iter().map(|&v| v as f32).collect::<Vec<_>>(), dims, &Device::Cpu).await
        }
        DType::F64 => Tensor::from_slice_on(data, dims, &Device::Cpu).await,
        _ => unreachable!(),
    }
}
async fn scalar(dtype: DType, value: f64) -> Result<Tensor> {
    make(dtype, &[value], &[]).await
}
async fn check(value: &Tensor, dims: &[usize], expected: &[f64]) -> Result<()> {
    assert_eq!(value.layout().dims().collect::<Vec<_>>(), dims);
    let host = value.detach().to_dtype(DType::F64).await?.contiguous().await?;
    let actual = host.as_slice::<f64>()?;
    assert_eq!(actual.len(), expected.len());
    let tolerance = if value.dtype() == DType::F64 { 2e-10 } else { 3e-5 };
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(
            a.is_finite() && (a - b).abs() <= tolerance * b.abs().max(1.),
            "{a} != {b}"
        );
    }
    Ok(())
}
async fn later(value: &Tensor, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
    vjp(
        &[(value, &creation::ones_like(value).await?)],
        inputs,
        ConstantOutputs::Allow,
    )
    .await
}

#[clumsy_compute_macros::test]
async fn construction_and_transactional_append() -> Result<()> {
    assert!(TaylorSeries::new(vec![]).is_err());
    assert!(TaylorSeries::constant(Tensor::from_slice_on(&[1i64], &[], &Device::Cpu).await?).is_err());
    assert!(TaylorSeries::constant(scalar(DType::F32, 1.).await?.with_grad_dtype(DType::F64)?).is_err());
    for dtype in [DType::F32, DType::F64] {
        let leaf = scalar(dtype, 2.).await?.with_grad()?;
        let value = leaf.sqr().await?;
        let mut series = TaylorSeries::new(vec![value.clone()])?;
        assert_eq!(series.coefficients()[0].id(), value.id());
        assert!(series.push(make(dtype, &[1., 2.], &[2]).await?).is_err());
        let wrong = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
        assert!(series.push(scalar(wrong, 1.).await?).is_err());
        assert_eq!(series.order(), 0);
        assert_eq!(series.coefficients()[0].id(), value.id());
        series.push(leaf.clone())?;
        let cloned = series.clone();
        drop(series);
        check(&later(&cloned.coefficient(0).await?, &[&leaf]).await?[0], &[], &[4.]).await?;
        check(&cloned.coefficient(1).await?, &[], &[2.]).await?;
        check(&cloned.coefficient(usize::MAX).await?, &[], &[0.]).await?;
        let backing = make(dtype, &[9., 1., 8., 7., 2.], &[5]).await?;
        let strided = backing.view(DynLayout::strided(&[2, 1], &[3, 1])?, 1)?.with_grad()?;
        let series = TaylorSeries::constant(strided.clone())?;
        check(&series.mul_coefficient(&series, 0).await?, &[2, 1], &[1., 4.]).await?;
        let one = scalar(dtype, 1.).await?;
        let huge = one.broadcast_as(&[1usize << (usize::BITS - 3)])?;
        assert!(TaylorSeries::constant(huge).is_err());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn structural_zeros_numeric_zeros_and_aliases() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let mut leaves = Vec::new();
        for v in [2., 0., 3., 5.] {
            leaves.push(scalar(dtype, v).await?.with_grad()?);
        }
        let refs = leaves.iter().collect::<Vec<_>>();
        let a = TaylorSeries::new(leaves[..2].to_vec())?;
        let b = TaylorSeries::new(leaves[2..].to_vec())?;
        let expected = [
            (6., [3., 0., 2., 0.]),
            (10., [5., 3., 0., 2.]),
            (0., [0., 5., 0., 0.]),
            (0., [0., 0., 0., 0.]),
        ];
        for (k, (value, gradient)) in expected.into_iter().enumerate() {
            let c = a.mul_coefficient(&b, k).await?;
            check(&c, &[], &[value]).await?;
            for (g, want) in later(&c, &refs).await?.iter().zip(gradient) {
                check(g, &[], &[want]).await?;
            }
        }
        let mut direction = Vec::new();
        for v in [0., 0., 0., 1.] {
            direction.push(scalar(dtype, v).await?);
        }
        let h = hvp(
            &a.mul_coefficient(&b, 2).await?,
            &refs,
            &direction.iter().collect::<Vec<_>>(),
        )
        .await?;
        for (g, want) in h.iter().zip([0., 1., 0., 0.]) {
            check(g, &[], &[want]).await?;
        }
        check(&a.mul_coefficient(&b, usize::MAX).await?, &[], &[0.]).await?;
        let theta = scalar(dtype, 2.).await?.with_grad()?;
        let one = scalar(dtype, 1.).await?;
        let aliases = TaylorSeries::new(vec![theta.sqr().await?, theta.clone()])?;
        for (k, (value, g, h)) in [(16., 32., 48.), (16., 24., 24.), (4., 4., 2.)].into_iter().enumerate() {
            let c = aliases.mul_coefficient(&aliases, k).await?;
            check(&c, &[], &[value]).await?;
            check(&grad(&c, &[&theta]).await?[0], &[], &[g]).await?;
            check(&hvp(&c, &[&theta], &[&one]).await?[0], &[], &[h]).await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn ordered_matrix_convolution_and_varying_bias() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let a = TaylorSeries::new(vec![
            make(dtype, &[1., 2., 0., 1.], &[2, 2]).await?,
            make(dtype, &[0., 1., 1., 0.], &[2, 2]).await?,
        ])?;
        let b = TaylorSeries::new(vec![
            make(dtype, &[2., 0., 1., 3.], &[2, 2]).await?,
            make(dtype, &[1., 0., 0., 2.], &[2, 2]).await?,
        ])?;
        let mut coefficients = Vec::new();
        for v in [[10., 20.], [-1., 2.], [3., -4.], [7., 8.]] {
            coefficients.push(make(dtype, &v, &[2]).await?);
        }
        let bias = TaylorSeries::new(coefficients)?;
        for (k, want) in [[4., 6., 1., 3.], [2., 7., 2., 2.], [0., 2., 1., 0.]]
            .into_iter()
            .enumerate()
        {
            check(&a.matmul_coefficient(&b, k).await?, &[2, 2], &want).await?;
        }
        for (k, want) in [
            [14., 26., 11., 23.],
            [1., 9., 1., 4.],
            [3., -2., 4., -4.],
            [7., 8., 7., 8.],
        ]
        .into_iter()
        .enumerate()
        {
            check(&a.affine_coefficient(&b, &bias, k).await?, &[2, 2], &want).await?;
        }
        let constant = TaylorSeries::constant(bias.coefficient(0).await?)?;
        check(
            &a.affine_coefficient(&b, &constant, 1).await?,
            &[2, 2],
            &[2., 7., 2., 2.],
        )
        .await?;
        let wrong = TaylorSeries::constant(make(dtype, &[1., 2., 3.], &[3, 1]).await?)?;
        assert!(a.matmul_coefficient(&wrong, usize::MAX).await.is_err());
        let bad_bias = TaylorSeries::constant(make(dtype, &[1., 2., 3.], &[3]).await?)?;
        assert!(a.affine_coefficient(&b, &bad_bias, usize::MAX).await.is_err());
        let other = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
        assert!(
            a.mul_coefficient(&TaylorSeries::constant(scalar(other, 1.).await?)?, usize::MAX)
                .await
                .is_err()
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn shapes_unequal_support_and_empty_domains() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let leaf = make(dtype, &[3., 4.], &[2, 1]).await?.with_grad()?;
        let a = TaylorSeries::new(vec![make(dtype, &[1., 2.], &[2, 1]).await?, leaf.clone()])?;
        let expanded = a.broadcast_as(&[2, 3])?;
        check(&expanded.coefficient(0).await?, &[2, 3], &[1., 1., 1., 2., 2., 2.]).await?;
        check(
            &a.broadcast_coefficient(1, &[2, 3]).await?,
            &[2, 3],
            &[3., 3., 3., 4., 4., 4.],
        )
        .await?;
        let packed = TaylorSeries::constant(expanded.coefficient(1).await?.contiguous().await?)?;
        let flat = packed.reshape_coefficient(0, &[6]).await?;
        check(&flat, &[6], &[3., 3., 3., 4., 4., 4.]).await?;
        check(
            &grad(&flat.sum(.., false).await?, &[&leaf]).await?[0],
            &[2, 1],
            &[3., 3.],
        )
        .await?;
        let b = TaylorSeries::constant(make(dtype, &[5., 6.], &[2, 1]).await?)?;
        check(
            &TaylorSeries::cat_coefficient(&[&a, &b], 1, 0).await?,
            &[2, 2],
            &[1., 5., 2., 6.],
        )
        .await?;
        let cat = TaylorSeries::cat_coefficient(&[&a, &b], 1, 1).await?;
        check(&cat, &[2, 2], &[3., 0., 4., 0.]).await?;
        check(&later(&cat, &[&leaf]).await?[0], &[2, 1], &[1., 1.]).await?;
        assert!(TaylorSeries::cat_coefficient(&[], 0, 0).await.is_err());
        let row = TaylorSeries::constant(make(dtype, &[2., 3., 4.], &[1, 3]).await?)?;
        check(
            &a.mul_coefficient(&row, 1).await?,
            &[2, 3],
            &[6., 9., 12., 8., 12., 16.],
        )
        .await?;
        let empty = make(dtype, &[], &[0, 3]).await?.with_grad()?;
        let e = TaylorSeries::constant(empty.clone())?;
        let product = e.mul_coefficient(&e, 0).await?;
        check(&product, &[0, 3], &[]).await?;
        check(&later(&product, &[&empty]).await?[0], &[0, 3], &[]).await?;
        check(&e.reshape_coefficient(0, &[0]).await?, &[0], &[]).await?;
        check(&e.broadcast_coefficient(0, &[2, 0, 3]).await?, &[2, 0, 3], &[]).await?;
        check(&TaylorSeries::cat_coefficient(&[&e, &e], 1, 0).await?, &[0, 6], &[]).await?;
        let mut activation = TanhSeries::new(1)?;
        check(&activation.push(empty.clone()).await?, &[0, 3], &[]).await?;
        check(&activation.push(empty).await?, &[0, 3], &[]).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn incremental_tanh_values_histories_and_recovery() -> Result<()> {
    assert!(TanhSeries::new(usize::MAX).is_err());
    for dtype in [DType::F32, DType::F64] {
        let mut zero_order = TanhSeries::new(0)?;
        assert!(zero_order.coefficient(0).is_err());
        check(&zero_order.push(scalar(dtype, 0.).await?).await?, &[], &[0.]).await?;
        assert!(zero_order.push(scalar(dtype, 1.).await?).await.is_err());
        assert_eq!(zero_order.coefficients().len(), 1);
        let mut sequence = TanhSeries::new(5)?;
        for (k, want) in [0., 1., 0., -1. / 3., 0., 2. / 15.].into_iter().enumerate() {
            check(
                &sequence
                    .push(scalar(dtype, if k == 1 { 1. } else { 0. }).await?)
                    .await?,
                &[],
                &[want],
            )
            .await?;
            assert!(sequence.coefficient(k + 1).is_err());
        }
        let mut leaves = Vec::new();
        for v in [0., 1., 0.] {
            leaves.push(scalar(dtype, v).await?.with_grad()?);
        }
        let refs = leaves.iter().collect::<Vec<_>>();
        let mut recovered = TanhSeries::new(2)?;
        recovered.push(leaves[0].clone()).await?;
        assert!(recovered.push(make(dtype, &[1., 2.], &[2]).await?).await.is_err());
        assert_eq!(recovered.coefficients().len(), 1);
        recovered.push(leaves[1].clone()).await?;
        let y = recovered.push(leaves[2].clone()).await?;
        check(&y, &[], &[0.]).await?;
        for (g, want) in grad(&y, &refs).await?.iter().zip([-1., 0., 1.]) {
            check(g, &[], &[want]).await?;
        }
        let mut direction = Vec::new();
        for v in [0., 1., 0.] {
            direction.push(scalar(dtype, v).await?);
        }
        for (g, want) in hvp(&y, &refs, &direction.iter().collect::<Vec<_>>())
            .await?
            .iter()
            .zip([-2., 0., 0.])
        {
            check(g, &[], &[want]).await?;
        }
        let mut clean = TanhSeries::new(2)?;
        for leaf in &leaves {
            clean.push(leaf.clone()).await?;
        }
        for (a, b) in grad(&y, &refs)
            .await?
            .iter()
            .zip(grad(clean.coefficient(2)?, &refs).await?)
        {
            check(&a.sub(&b).await?, &[], &[0.]).await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn recording_restoration_and_unrecorded_history() -> Result<()> {
    let x = scalar(DType::F64, 2.).await?.with_grad()?;
    let series = TaylorSeries::constant(x.clone())?;
    let (product, tanh, unrecorded) = no_grad(async {
        let product = series.mul_coefficient(&series, 0).await?;
        assert!(!x.sqr().await?.requires_grad());
        let mut cache = TanhSeries::new(0)?;
        let tanh = cache.push(x.clone()).await?;
        assert!(!x.sqr().await?.requires_grad());
        let bad = TaylorSeries::constant(make(DType::F64, &[1., 2., 3.], &[3]).await?)?;
        let a = TaylorSeries::constant(make(DType::F64, &[1., 2.], &[2]).await?)?;
        assert!(a.mul_coefficient(&bad, 0).await.is_err());
        assert!(!x.sqr().await?.requires_grad());
        let unrecorded = TaylorSeries::constant(x.sqr().await?)?;
        Ok::<_, clumsy_tensor::Error>((product, tanh, unrecorded.mul_coefficient(&unrecorded, 0).await?))
    })
    .await?;
    assert!(x.sqr().await?.requires_grad());
    assert!(tanh.requires_grad());
    check(&grad(&product, &[&x]).await?[0], &[], &[4.]).await?;
    assert!(!unrecorded.requires_grad());
    check(&later(&unrecorded, &[&x]).await?[0], &[], &[0.]).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn explicit_capability_and_capture_boundaries() -> Result<()> {
    let x = scalar(DType::F64, 2.).await?.with_grad()?;
    let terminal = unsupported::terminal_only(&x).await?;
    let series = TaylorSeries::constant(terminal)?;
    let value = series.mul_coefficient(&series, 0).await?;
    check(&grad(&value, &[&x]).await?[0], &[], &[4.]).await?;
    assert!(grad_graph(&value, &[&x]).await.is_err());
    {
        assert!(
            clumsy_tensor::capture::with_capture(async {
                TaylorSeries::constant(x.clone()).map(TaylorSeries::into_coefficients)
            })
            .await
            .is_err()
        );
        assert!(
            clumsy_tensor::capture::with_capture(async { series.mul_coefficient(&series, 0).await })
                .await
                .is_err()
        );
        let mut cache = TanhSeries::new(1)?;
        assert!(
            clumsy_tensor::capture::with_capture(async { cache.push(x.clone()).await })
                .await
                .is_err()
        );
        assert!(cache.coefficients().is_empty());
        cache.push(x).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn polynomial_argument_gradients_hvp_and_aliases() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for h in [0.5, 0.] {
            let mut leaves = Vec::new();
            for v in [2., 3., 5., h] {
                leaves.push(scalar(dtype, v).await?.with_grad()?);
            }
            let refs = leaves.iter().collect::<Vec<_>>();
            let a = TaylorSeries::new(leaves[..3].to_vec())?;
            let value = a.evaluate(&leaves[3]).await?;
            check(&value, &[], &[2. + 3. * h + 5. * h * h]).await?;
            for (g, want) in grad(&value, &refs).await?.iter().zip([1., h, h * h, 3. + 10. * h]) {
                check(g, &[], &[want]).await?;
            }
            let (direction, expected) = if h == 0. {
                ([0., 0., 0., 1.], [0., 1., 0., 10.])
            } else {
                ([0., 2., -1., 0.25], [0., 0.25, 0.25, 3.5])
            };
            let mut tensors = Vec::new();
            for v in direction {
                tensors.push(scalar(dtype, v).await?);
            }
            let direction = tensors;
            for (g, want) in hvp(&value, &refs, &direction.iter().collect::<Vec<_>>())
                .await?
                .iter()
                .zip(expected)
            {
                check(g, &[], &[want]).await?;
            }
        }
        let theta = scalar(dtype, 2.).await?.with_grad()?;
        let a = TaylorSeries::new(vec![theta.sqr().await?, theta.clone()])?;
        let value = a.evaluate(&theta).await?;
        check(&value, &[], &[8.]).await?;
        check(&grad(&value, &[&theta]).await?[0], &[], &[8.]).await?;
        check(
            &hvp(&value, &[&theta], &[&scalar(dtype, 1.).await?]).await?[0],
            &[],
            &[4.],
        )
        .await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn polynomial_prefix_constant_identity_and_empty_values() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let mut leaves = Vec::new();
        for v in [1., 2., 3., 1000., 0.5] {
            leaves.push(scalar(dtype, v).await?.with_grad()?);
        }
        let refs = leaves.iter().collect::<Vec<_>>();
        let a = TaylorSeries::new(leaves[..4].to_vec())?;
        let prefix = a.evaluate_through(&leaves[4], 2).await?;
        let full = a.evaluate(&leaves[4]).await?;
        check(&prefix, &[], &[2.75]).await?;
        check(&full, &[], &[127.75]).await?;
        for (g, want) in grad(&prefix, &refs).await?.iter().zip([1., 0.5, 0.25, 0., 5.]) {
            check(g, &[], &[want]).await?;
        }
        check(&grad(&full, &[&leaves[4]]).await?[0], &[], &[755.]).await?;
        assert!(a.evaluate_through(&leaves[4], usize::MAX).await.is_err());
        let constant = a.evaluate_through(&leaves[4], 0).await?;
        assert_eq!(constant.id(), leaves[0].id());
        for (g, want) in later(&constant, &[&leaves[0], &leaves[4]]).await?.iter().zip([1., 0.]) {
            check(g, &[], &[want]).await?;
        }
        let empty = make(dtype, &[], &[0, 3]).await?.with_grad()?;
        let empty_series = TaylorSeries::new(vec![empty.clone(), empty.sqr().await?])?;
        let empty_value = empty_series.evaluate(&leaves[4]).await?;
        check(&empty_value, &[0, 3], &[]).await?;
        let g = later(&empty_value, &[&empty, &leaves[4]]).await?;
        check(&g[0], &[0, 3], &[]).await?;
        check(&g[1], &[], &[0.]).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn polynomial_argument_validation_recording_and_capture() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = scalar(dtype, 2.).await?.with_grad()?;
        let h = scalar(dtype, 0.5).await?.with_grad()?;
        let a = TaylorSeries::new(vec![x.sqr().await?, x.clone()])?;
        let bad_rank = make(dtype, &[0.5], &[1]).await?;
        let other = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
        for degree in [0, 1] {
            assert!(a.evaluate_through(&bad_rank, degree).await.is_err());
            assert!(a.evaluate_through(&scalar(other, 0.5).await?, degree).await.is_err());
            assert!(
                a.evaluate_through(&Tensor::from_slice_on(&[1i64], &[], &Device::Cpu).await?, degree)
                    .await
                    .is_err()
            );
        }
        if dtype == DType::F32 {
            assert!(
                a.evaluate_through(&h.detach().with_grad_dtype(DType::F64)?, 0)
                    .await
                    .is_err()
            );
        }
        let value = no_grad(async {
            assert!(!x.sqr().await?.requires_grad());
            let value = a.evaluate(&h).await?;
            assert!(a.evaluate(&bad_rank).await.is_err());
            assert!(!x.sqr().await?.requires_grad());
            Ok::<_, clumsy_tensor::Error>(value)
        })
        .await?;
        assert!(x.sqr().await?.requires_grad());
        for (g, want) in grad(&value, &[&x, &h]).await?.iter().zip([4.5, 2.]) {
            check(g, &[], &[want]).await?;
        }
        {
            assert!(
                clumsy_tensor::capture::with_capture(async { a.evaluate(&h).await })
                    .await
                    .is_err()
            );
            assert!(
                clumsy_tensor::capture::with_capture(async { a.evaluate_through(&h, 0).await })
                    .await
                    .is_err()
            );
        }
    }
    Ok(())
}
