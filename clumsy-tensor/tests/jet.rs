use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad,
    jet,
    jet_graph,
    vjp,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorError,
};
#[path = "jet/contracts.rs"]
mod contracts;
#[path = "common/unsupported.rs"]
mod unsupported;
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
const ALLOW: ConstantOutputs = ConstantOutputs::Allow;
async fn make(dtype: DType, device: &Device, data: &[f64], dims: &[usize]) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&data.iter().map(|&x| x as f32).collect::<Vec<_>>(), dims, device).await,
        DType::F64 => Tensor::from_slice_on(data, dims, device).await,
        _ => unreachable!(),
    }
}
async fn check(value: &Tensor, dims: &[usize], expected: &[f64]) -> Result<()> {
    assert_eq!(value.layout().dims().collect::<Vec<_>>(), dims);
    let host = value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?;
    let actual = host.as_slice::<f64>()?;
    assert_eq!(actual.len(), expected.len());
    let tolerance = if value.dtype() == DType::F64 { 2e-10 } else { 3e-5 };
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (a - b).abs() <= tolerance * b.abs().max(1.),
            "coefficient index {i}: {a} != {b}"
        );
    }
    Ok(())
}
async fn request(
    graph: bool,
    primals: &[&Tensor],
    series: &[&[&Tensor]],
    constants: ConstantOutputs,
    function: impl AsyncFnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<Vec<Vec<Tensor>>> {
    if graph {
        jet_graph(primals, series, constants, function).await
    } else {
        jet(primals, series, constants, function).await
    }
}
async fn later(value: &Tensor, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
    vjp(&[(value, &creation::ones_like(value).await?)], inputs, ALLOW).await
}
async fn polynomial(dtype: DType, device: &Device, all_orders: bool) -> Result<()> {
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let mut coefficients = Vec::new();
    for v in [3., 5., 7., 0.] {
        coefficients.push(make(dtype, device, &[v], &[]).await?);
    }
    let refs = coefficients.iter().collect::<Vec<_>>();
    let expected = [8., 36., 114., 291., 537.];
    let dx = [12., 36., 87., 174., 201.];
    let orders = if all_orders { vec![0, 1, 2, 3, 4] } else { vec![4] };
    for order in orders {
        for graph in [false, true] {
            let calls = std::cell::Cell::new(0);
            let result = clumsy_tensor::no_grad(async {
                let result = request(graph, &[&x], &[&refs[..order]], REJECT, async |paths| {
                    calls.set(calls.get() + 1);
                    assert_eq!(paths.len(), 1);
                    if order == 0 {
                        assert_eq!(paths[0].id(), x.id());
                        assert!(paths[0].shares_storage(&x));
                    }
                    Ok(vec![paths[0].cube().await?])
                })
                .await?;
                assert!(!x.sqr().await?.requires_grad());
                Ok::<_, clumsy_tensor::Error>(result)
            })
            .await?;
            assert_eq!(calls.get(), 1);
            assert_eq!(result.len(), order + 1);
            for (k, row) in result.iter().enumerate() {
                assert_eq!(row.len(), 1);
                check(&row[0], &[], &[expected[k]]).await?;
                if graph {
                    check(&later(&row[0], &[&x]).await?[0], &[], &[dx[k]]).await?;
                } else {
                    assert!(!row[0].requires_grad());
                }
            }
            assert!(x.sqr().await?.requires_grad());
            check(&x, &[], &[2.]).await?;
            for (coefficient, want) in coefficients.iter().zip([3., 5., 7., 0.]) {
                check(coefficient, &[], &[want]).await?;
            }
        }
    }
    Ok(())
}
async fn history(dtype: DType, device: &Device) -> Result<()> {
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let zero = make(dtype, device, &[0.], &[]).await?;
    for graph in [false, true] {
        let result = clumsy_tensor::no_grad(async {
            request(graph, &[&x], &[&[&x, &zero, &zero, &zero]], REJECT, async |p| {
                Ok(vec![p[0].cube().await?])
            })
            .await
        })
        .await?;
        for (k, (&want, &gradient)) in [8., 24., 24., 8., 0.].iter().zip(&[12., 36., 36., 12., 0.]).enumerate() {
            check(&result[k][0], &[], &[want]).await?;
            if graph {
                check(&later(&result[k][0], &[&x]).await?[0], &[], &[gradient]).await?;
            } else {
                assert!(!result[k][0].requires_grad());
            }
        }
        // Nonleaf/repeated primals are path values, not selected differentiation leaves.
        let dependent = x.sqr().await?;
        let one = make(dtype, device, &[1.], &[]).await?;
        let two = make(dtype, device, &[2.], &[]).await?;
        let retained = request(
            graph,
            &[&dependent, &dependent],
            &[&[&one, &zero], &[&two, &zero]],
            REJECT,
            async |p| Ok(vec![p[0].mul(&p[1]).await?]),
        )
        .await?;
        for (k, (&want, &gradient)) in [16., 12., 2.].iter().zip(&[32., 12., 0.]).enumerate() {
            check(&retained[k][0], &[], &[want]).await?;
            if graph {
                check(&later(&retained[k][0], &[&x]).await?[0], &[], &[gradient]).await?;
            }
        }
        // A later request and reverse traversal must not overwrite earlier coefficients.
        for (k, want) in [8., 24., 24., 8., 0.].into_iter().enumerate() {
            check(&result[k][0], &[], &[want]).await?;
        }
    }
    Ok(())
}
async fn tuples(dtype: DType, device: &Device) -> Result<()> {
    let x = make(dtype, device, &[2., -1.], &[2]).await?.with_grad()?;
    let z = make(dtype, device, &[3., 4.], &[2]).await?.with_grad()?;
    let u = make(dtype, device, &[1., 2.], &[2]).await?.with_grad()?;
    let w = make(dtype, device, &[2., -1.], &[2]).await?;
    let a = make(dtype, device, &[2., 0.], &[2]).await?;
    let b = make(dtype, device, &[-1., 3.], &[2]).await?.with_grad()?;
    let zero = make(dtype, device, &[0., 0.], &[2]).await?;
    let q = [[6., -4.], [7., 9.], [6., -5.], [3., 6.], [-2., 0.]];
    let s = [[7., 5.], [6., -5.], [8., 7.], [4., 0.], [4., 0.]];
    for graph in [false, true] {
        let result = clumsy_tensor::no_grad(async {
            request(
                graph,
                &[&x, &z],
                &[&[&u, &a, &zero, &zero], &[&w, &b, &zero, &zero]],
                REJECT,
                async |p| {
                    let q = p[0].mul(&p[1]).await?;
                    Ok(vec![q.clone(), p[0].sqr().await?.add(&p[1]).await?, q])
                },
            )
            .await
        })
        .await?;
        assert_eq!(result.len(), 5);
        for (k, row) in result.iter().enumerate() {
            assert_eq!(row.len(), 3);
            check(&row[0], &[2], &q[k]).await?;
            check(&row[1], &[2], &s[k]).await?;
            check(&row[2], &[2], &q[k]).await?;
            if !graph {
                assert!(row.iter().all(|v| !v.requires_grad()));
            }
        }
        if graph {
            let loss = result[2][0]
                .add(&result[2][1])
                .await?
                .add(&result[2][2])
                .await?
                .sum(.., false)
                .await?;
            let g = grad(&loss, &[&x, &z, &u, &b]).await?;
            for (v, want) in g.iter().zip([[2., 6.], [4., 0.], [6., 2.], [5., -1.]]) {
                check(v, &[2], &want).await?;
            }
        }
    }
    Ok(())
}
async fn structures(dtype: DType, device: &Device) -> Result<()> {
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let one = make(dtype, device, &[1.], &[]).await?;
    let zero = make(dtype, device, &[0.], &[]).await?;
    let constant = make(dtype, device, &[7.], &[]).await?;
    for graph in [false, true] {
        for order in [0, 4] {
            let row = [&one, &zero, &zero, &zero];
            assert!(
                request(graph, &[&x], &[&row[..order]], REJECT, async |_| Ok(vec![
                    constant.clone()
                ]))
                .await
                .is_err()
            );
            let result = request(graph, &[&x], &[&row[..order]], ALLOW, async |_| {
                Ok(vec![constant.clone()])
            })
            .await?;
            for (k, row) in result.iter().enumerate() {
                check(&row[0], &[], &[if k == 0 { 7. } else { 0. }]).await?;
                assert!(!row[0].requires_grad());
            }
        }
        let plain = x.detach();
        assert!(
            request(graph, &[&plain], &[&[]], REJECT, async |p| Ok(vec![p[0].clone()]))
                .await
                .is_err()
        );
        let result = request(graph, &[&plain], &[&[]], ALLOW, async |p| Ok(vec![p[0].clone()])).await?;
        check(&result[0][0], &[], &[2.]).await?;
        assert!(result[0][0].shares_storage(&plain));
        // A tracked captured root can be independent of the path and still pass Reject.
        let result = request(graph, &[&x], &[&[&one, &zero]], REJECT, async |_| {
            Ok(vec![x.sqr().await?])
        })
        .await?;
        for (k, want) in [4., 0., 0.].into_iter().enumerate() {
            check(&result[k][0], &[], &[want]).await?;
        }
        let result = request(graph, &[&x], &[&[&one, &zero, &zero, &zero]], REJECT, async |p| {
            Ok(vec![p[0].clone()])
        })
        .await?;
        for (k, want) in [2., 1., 0., 0., 0.].into_iter().enumerate() {
            check(&result[k][0], &[], &[want]).await?;
        }
        let result = request(graph, &[&x], &[&[]], REJECT, async |p| {
            Ok(vec![unsupported::terminal_only(&p[0]).await?])
        })
        .await?;
        check(&result[0][0], &[], &[2.]).await?;
    }
    Ok(())
}
async fn layouts(dtype: DType, device: &Device) -> Result<()> {
    let raw = make(dtype, device, &[99., 2., 99., 99., 3., 99.], &[6]).await?;
    let x = raw.view(DynLayout::strided(&[2, 1], &[3, 1])?, 1)?.with_grad()?;
    let raw_u = make(dtype, device, &[99., 5., 99., 99., -2., 99.], &[6]).await?;
    let u = raw_u.view(DynLayout::strided(&[2, 1], &[3, 1])?, 1)?.with_grad()?;
    let zero = make(dtype, device, &[0., 0.], &[2, 1]).await?;
    for graph in [false, true] {
        let result = request(graph, &[&x], &[&[&u, &zero, &zero]], REJECT, async |p| {
            Ok(vec![p[0].permute(&[1, 0])?.sqr().await?])
        })
        .await?;
        for (row, want) in result.iter().zip([[4., 9.], [20., -12.], [25., 4.], [0., 0.]]) {
            check(&row[0], &[1, 2], &want).await?;
        }
        if graph {
            let g = grad(&result[1][0].sum(.., false).await?, &[&x, &u]).await?;
            check(&g[0], &[2, 1], &[10., -4.]).await?;
            check(&g[1], &[2, 1], &[4., 6.]).await?;
        }
        let empty = make(dtype, device, &[], &[0, 3]).await?;
        let result = request(graph, &[&empty], &[&[&empty, &empty]], REJECT, async |p| {
            Ok(vec![p[0].permute(&[1, 0])?.sqr().await?])
        })
        .await?;
        assert_eq!(result.len(), 3);
        for row in result {
            check(&row[0], &[3, 0], &[]).await?;
        }
        check(&x, &[2, 1], &[2., 3.]).await?;
        check(&u, &[2, 1], &[5., -2.]).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_normalized_polynomials_orders_zero_through_four() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        polynomial(dtype, &Device::Cpu, true).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_coefficient_history_nonleaf_aliases_and_retention() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        history(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_joint_tuples_repeated_outputs_and_coefficient_gradients() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        tuples(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_order_zero_constants_and_constant_progression() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        structures(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_strided_offset_and_empty_logical_domains() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        layouts(dtype, &Device::Cpu).await?;
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn native_jet(device: Device) -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        polynomial(dtype, &device, true).await?;
        history(dtype, &device).await?;
        tuples(dtype, &device).await?;
        structures(dtype, &device).await?;
        layouts(dtype, &device).await?;
    }
    device.synchronize().await?;
    Ok(())
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA"]
async fn cuda_joint_jets() -> Result<()> {
    native_jet(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP"]
async fn hip_joint_jets() -> Result<()> {
    native_jet(Device::hip(0)?).await
}
