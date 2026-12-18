use clumsy_tensor::operation::shape;
#[path = "common/unsupported.rs"]
mod unsupported;
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad,
    grad_graph,
    jacfwd,
    jacfwd_graph,
    jacrev,
    jacrev_graph,
    jvp_many,
    vjp_many,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorError,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
const ALLOW: ConstantOutputs = ConstantOutputs::Allow;
async fn make(dtype: DType, device: &Device, values: &[f64], shape: &[usize]) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&values.iter().map(|&x| x as f32).collect::<Vec<_>>(), shape, device).await,
        DType::F64 => Tensor::from_slice_on(values, shape, device).await,
        _ => unreachable!(),
    }
}
async fn values(value: &Tensor) -> Result<Vec<f64>> {
    Ok(value
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
async fn strided(dtype: DType, device: &Device, values: &[f64]) -> Result<Tensor> {
    let backing = values.iter().flat_map(|&x| [99., x, 99.]).collect::<Vec<_>>();
    make(dtype, device, &backing, &[backing.len()]).await?.view(
        DynLayout::strided(&[values.len()], &[3])?,
        if values.is_empty() { 0 } else { 1 },
    )
}
async fn check(value: &Tensor, dims: &[usize], expected: &[f64]) -> Result<()> {
    assert_eq!(value.layout().dims().collect::<Vec<_>>(), dims);
    let actual = values(value).await?;
    assert_eq!(actual.len(), expected.len());
    let tolerance = if value.dtype() == DType::F64 { 1e-11 } else { 2e-5 };
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tolerance * b.abs().max(1.), "index {i}: {a} != {b}");
    }
    Ok(())
}
async fn jac(
    forward: bool,
    graph: bool,
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    constants: ConstantOutputs,
) -> Result<Vec<Vec<Tensor>>> {
    match (forward, graph) {
        (true, false) => jacfwd(outputs, inputs, constants).await,
        (true, true) => jacfwd_graph(outputs, inputs, constants).await,
        (false, false) => jacrev(outputs, inputs, constants).await,
        (false, true) => jacrev_graph(outputs, inputs, constants).await,
    }
}
async fn rectangular(dtype: DType, device: &Device) -> Result<()> {
    let x = strided(dtype, device, &[2., 3.]).await?.with_grad()?;
    let a = x.narrow(0, 0, 1)?.contiguous().await?.reshape(&[])?;
    let b = x.narrow(0, 1, 1)?.contiguous().await?.reshape(&[])?;
    let y = shape::cat(
        &[
            &a.sqr().await?.add(&b).await?.reshape(&[1])?,
            &a.mul(&b).await?.reshape(&[1])?,
            &b.cube().await?.reshape(&[1])?,
        ],
        0,
    )
    .await?;
    let expected = [4., 1., 3., 2., 0., 27.];
    let weights = make(dtype, device, &[1., 2., 3., 4., 5., 6.], &[3, 2]).await?;
    for forward in [true, false] {
        for graph in [false, true] {
            let result = clumsy_tensor::no_grad(async { jac(forward, graph, &[&y], &[&x], REJECT).await }).await?;
            assert_eq!(result.len(), 1);
            assert_eq!(result[0].len(), 1);
            let j = &result[0][0];
            check(j, &[3, 2], &expected).await?;
            assert_eq!(j.requires_grad(), graph);
            if graph {
                let g = grad_graph(&j.mul(&weights).await?.sum(.., false).await?, &[&x]).await?;
                check(&g[0], &[2], &[6., 111.]).await?;
                let h = jacrev(&[&g[0]], &[&x], ALLOW).await?;
                check(&h[0][0], &[2, 2], &[0., 0., 0., 36.]).await?;
                let dj = jacrev(&[j], &[&x], ALLOW).await?;
                check(
                    &dj[0][0],
                    &[3, 2, 2],
                    &[2., 0., 0., 0., 0., 1., 1., 0., 0., 0., 0., 18.],
                )
                .await?;
            }
            // Keep an earlier block alive across later basis construction.
            let identity = jac(forward, graph, &[&x], &[&x], REJECT).await?;
            check(&identity[0][0], &[2, 2], &[1., 0., 0., 1.]).await?;
            check(j, &[3, 2], &expected).await?;
        }
    }
    let u = make(dtype, device, &[5., -2.], &[2]).await?;
    let v = make(dtype, device, &[2., -1., 3.], &[3]).await?;
    check(
        &jvp_many(&[&y], &[&x], &[&[&u]], REJECT).await?[0][0],
        &[3],
        &[18., 11., -54.],
    )
    .await?;
    check(&vjp_many(&[&y], &[&x], &[&[&v]], REJECT).await?[0][0], &[2], &[5., 81.]).await?;
    Ok(())
}
async fn layouts(dtype: DType, device: &Device) -> Result<()> {
    let raw = make(dtype, device, &[99., 2., 99., 99., 3., 99.], &[6]).await?;
    let x = raw.view(DynLayout::strided(&[2, 1], &[3, 1])?, 1)?.with_grad()?;
    let k = make(dtype, device, &[1., 2., 4., 3., 5., 7.], &[2, 3]).await?;
    let y = x.sqr().await?.broadcast_as(&[2, 3])?.mul(&k).await?.permute(&[1, 0])?;
    let high = make(dtype, device, &[2., 3.], &[1, 1, 1, 1, 1, 1, 1, 2])
        .await?
        .with_grad()?;
    let high_y = high.sqr().await?;
    let high_dims = [1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2];
    for forward in [true, false] {
        for graph in [false, true] {
            let blocks = jac(forward, graph, &[&y], &[&x], REJECT).await?;
            check(
                &blocks[0][0],
                &[3, 2, 2, 1],
                &[4., 0., 0., 18., 8., 0., 0., 30., 16., 0., 0., 42.],
            )
            .await?;
            if graph {
                check(
                    &grad(&blocks[0][0].sum(.., false).await?, &[&x]).await?[0],
                    &[2, 1],
                    &[14., 30.],
                )
                .await?;
            }
            let blocks = jac(forward, graph, &[&high_y], &[&high], REJECT).await?;
            check(&blocks[0][0], &high_dims, &[4., 0., 0., 6.]).await?;
        }
    }
    Ok(())
}
async fn blocks_and_hessians(dtype: DType, device: &Device) -> Result<()> {
    let a = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let b = make(dtype, device, &[1., 3., 5., 7.], &[2, 2]).await?.with_grad()?;
    let loss = a.sqr().await?.add(&b.sqr().await?.sum(.., false).await?).await?;
    let p = a
        .broadcast_as(&[2])?
        .mul(&b.narrow(0, 0, 1)?.reshape(&[2])?)
        .await?
        .add(&b.narrow(0, 1, 1)?.reshape(&[2])?)
        .await?;
    let z = make(dtype, device, &[3.], &[]).await?.with_grad()?;
    let gradients = grad_graph(
        &a.cube()
            .await?
            .add(&a.sqr().await?.mul(&z).await?)
            .await?
            .add(&z.cube().await?)
            .await?,
        &[&a, &z],
    )
    .await?;
    for forward in [true, false] {
        for graph in [false, true] {
            let blocks = jac(forward, graph, &[&p, &loss], &[&b, &a], REJECT).await?;
            check(&blocks[0][0], &[2, 2, 2], &[2., 0., 1., 0., 0., 2., 0., 1.]).await?;
            check(&blocks[0][1], &[2], &[1., 3.]).await?;
            check(&blocks[1][0], &[2, 2], &[2., 6., 10., 14.]).await?;
            check(&blocks[1][1], &[], &[4.]).await?;
            let h = jac(forward, graph, &gradients.iter().collect::<Vec<_>>(), &[&a, &z], ALLOW).await?;
            for (row, wants) in h.iter().zip([[18., 4.], [4., 18.]]) {
                for (value, want) in row.iter().zip(wants) {
                    check(value, &[], &[want]).await?;
                }
            }
        }
    }
    for forward in [true, false] {
        let mut output = a.sqr().await?.sqr().await?;
        for expected in [32., 48., 48., 24., 0., 0.] {
            output = jac(forward, true, &[&output], &[&a], ALLOW).await?.remove(0).remove(0);
            check(&output, &[], &[expected]).await?;
        }
        assert!(!output.requires_grad());
    }
    Ok(())
}
async fn structures(dtype: DType, device: &Device) -> Result<()> {
    let x = strided(dtype, device, &[2., 3.]).await?.with_grad()?;
    let alias = x.detach().with_grad()?;
    let unrelated = x.detach().with_grad()?;
    assert!(x.shares_storage(&alias));
    assert_ne!(x.id(), alias.id());
    let y = x.mul(&alias).await?;
    let constant = y.detach();
    for forward in [true, false] {
        for graph in [false, true] {
            let blocks = jac(
                forward,
                graph,
                &[&y, &y, &x, &constant],
                &[&x, &alias, &unrelated],
                ALLOW,
            )
            .await?;
            for row in &blocks[..2] {
                for value in &row[..2] {
                    check(value, &[2, 2], &[2., 0., 0., 3.]).await?;
                }
                check(&row[2], &[2, 2], &[0.; 4]).await?;
            }
            check(&blocks[2][0], &[2, 2], &[1., 0., 0., 1.]).await?;
            for value in &blocks[2][1..3] {
                check(value, &[2, 2], &[0.; 4]).await?;
            }
            for value in &blocks[3] {
                check(value, &[2, 2], &[0.; 4]).await?;
            }
            if !graph {
                assert!(blocks.iter().flatten().all(|t| !t.requires_grad()));
            }
            let all_constant = jac(forward, graph, &[&constant], &[&x], ALLOW).await?;
            check(&all_constant[0][0], &[2, 2], &[0.; 4]).await?;
            assert!(!all_constant[0][0].requires_grad());
            let later = jacrev(&blocks[3].iter().collect::<Vec<_>>(), &[&x, &alias], ALLOW).await?;
            for value in later.iter().flatten() {
                check(value, &[2, 2, 2], &[0.; 8]).await?;
            }
        }
    }
    Ok(())
}
async fn empty_domains(dtype: DType, device: &Device) -> Result<()> {
    let empty = make(dtype, device, &[], &[0, 3]).await?.with_grad()?;
    let y = empty.sqr().await?;
    let sum = y.sum(.., false).await?;
    let x = make(dtype, device, &[2.], &[1]).await?.with_grad()?;
    let sliced = x.narrow(0, 0, 0)?;
    let square = x.sqr().await?;
    for forward in [true, false] {
        for graph in [false, true] {
            let both = jac(forward, graph, &[&y, &y], &[&empty], REJECT).await?;
            for row in both {
                check(&row[0], &[0, 3, 0, 3], &[]).await?;
                assert!(!row[0].requires_grad());
            }
            check(
                &jac(forward, graph, &[&sum], &[&empty], REJECT).await?[0][0],
                &[0, 3],
                &[],
            )
            .await?;
            check(
                &jac(forward, graph, &[&sliced], &[&x], REJECT).await?[0][0],
                &[0, 1],
                &[],
            )
            .await?;
            let mixed = jac(forward, graph, &[&y, &sum, &square], &[&empty, &x], REJECT).await?;
            check(&mixed[0][0], &[0, 3, 0, 3], &[]).await?;
            check(&mixed[0][1], &[0, 3, 1], &[]).await?;
            check(&mixed[1][0], &[0, 3], &[]).await?;
            check(&mixed[1][1], &[1], &[0.]).await?;
            check(&mixed[2][0], &[1, 0, 3], &[]).await?;
            check(&mixed[2][1], &[1, 1], &[4.]).await?;
            let detached = y.detach();
            assert!(jac(forward, graph, &[&detached], &[&empty], REJECT).await.is_err());
            check(
                &jac(forward, graph, &[&detached], &[&empty], ALLOW).await?[0][0],
                &[0, 3, 0, 3],
                &[],
            )
            .await?;
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_rectangular_orientation_graph_assembly_and_product_actions() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        rectangular(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_strided_transposed_multiaxis_and_runtime_rank_blocks() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        layouts(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_scalar_matrix_blocks_compositional_hessians_and_repeated_orders() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        blocks_and_hessians(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_repeated_outputs_aliases_constants_and_retained_bases() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        structures(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_empty_and_mixed_coordinate_domains() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        empty_domains(dtype, &Device::Cpu).await?;
    }
    Ok(())
}

#[path = "jacobian/contracts.rs"]
mod contracts;
