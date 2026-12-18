use clumsy_tensor::operation::creation;
#[path = "common/unsupported.rs"]
mod unsupported;
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad,
    grad_graph,
    hvp,
    hvp_forward_many,
    hvp_many,
    hvp_many_graph,
    jvp_many,
    vjp,
    vjp_many,
    vjp_many_graph,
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
async fn check(value: &Tensor, expected: &[f64]) -> Result<()> {
    let actual = values(value).await?;
    assert_eq!(actual.len(), expected.len());
    let tolerance = if value.dtype() == DType::F64 { 1e-11 } else { 2e-5 };
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tolerance * b.abs().max(1.), "index {i}: {a} != {b}");
    }
    Ok(())
}
async fn batch(
    graph: bool,
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    seeds: &[&[&Tensor]],
    constants: ConstantOutputs,
) -> Result<Vec<Vec<Tensor>>> {
    if graph {
        vjp_many_graph(outputs, inputs, seeds, constants).await
    } else {
        vjp_many(outputs, inputs, seeds, constants).await
    }
}
async fn products(
    graph: bool,
    loss: &Tensor,
    inputs: &[&Tensor],
    directions: &[&[&Tensor]],
) -> Result<Vec<Vec<Tensor>>> {
    if graph {
        hvp_many_graph(loss, inputs, directions).await
    } else {
        hvp_many(loss, inputs, directions).await
    }
}

async fn polynomial(dtype: DType, device: &Device) -> Result<()> {
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let z = make(dtype, device, &[3.], &[]).await?.with_grad()?;
    let f = x.sqr().await?.add(&z).await?;
    let g = x.mul(&z).await?;
    let mut seeds = Vec::new();
    for v in [1., 0., 0., 1., 2., -1.] {
        seeds.push(make(dtype, device, &[v], &[]).await?.with_grad()?);
    }
    let rows: [&[&Tensor]; 3] = [
        &[&seeds[0], &seeds[1]],
        &[&seeds[2], &seeds[3]],
        &[&seeds[4], &seeds[5]],
    ];
    let recorded = clumsy_tensor::no_grad(async { batch(true, &[&f, &g], &[&x, &z], &rows, REJECT).await }).await?;
    let detached = batch(false, &[&f, &g], &[&x, &z], &rows, REJECT).await?;
    for (lane, want) in [[4., 1.], [3., 2.], [5., 0.]].iter().enumerate() {
        let individual = vjp(&[(&f, rows[lane][0]), (&g, rows[lane][1])], &[&x, &z], REJECT).await?;
        for result in [&recorded[lane], &detached[lane], &individual] {
            assert_eq!(result.len(), 2);
            check(&result[0], &[want[0]]).await?;
            check(&result[1], &[want[1]]).await?;
        }
        assert!(detached[lane].iter().all(|v| !v.requires_grad()));
        assert!(recorded[lane].iter().all(Tensor::requires_grad));
    }
    let next = grad(&recorded[0][0], &seeds.iter().collect::<Vec<_>>()).await?;
    for (v, want) in next.iter().zip([4., 3., 0., 0., 0., 0.]) {
        check(v, &[want]).await?;
    }
    let three = make(dtype, device, &[3.], &[]).await?;
    for graph in [false, true] {
        let repeated = batch(
            graph,
            &[&f, &g, &f],
            &[&x, &z],
            &[&[&seeds[4], &seeds[5], &three]],
            REJECT,
        )
        .await?;
        check(&repeated[0][0], &[17.]).await?;
        check(&repeated[0][1], &[3.]).await?;
        let leaf = batch(
            graph,
            &[&x, &x, &z],
            &[&x, &z],
            &[&[&three, &three, &three], &[&seeds[5], &seeds[5], &seeds[5]]],
            REJECT,
        )
        .await?;
        check(&leaf[0][0], &[6.]).await?;
        check(&leaf[0][1], &[3.]).await?;
        check(&leaf[1][0], &[-2.]).await?;
        check(&leaf[1][1], &[-1.]).await?;
    }
    // Independent J=[[4,1],[3,2]] plus adjoint pairing, not parity alone.
    let a = make(dtype, device, &[5.], &[]).await?;
    let b = make(dtype, device, &[-7.], &[]).await?;
    let forward = jvp_many(&[&f, &g], &[&x, &z], &[&[&a, &b]], REJECT).await?;
    check(&forward[0][0], &[13.]).await?;
    check(&forward[0][1], &[1.]).await?;
    for (i, row) in rows.iter().enumerate() {
        let lhs = forward[0][0]
            .mul(row[0])
            .await?
            .add(&forward[0][1].mul(row[1]).await?)
            .await?;
        let rhs = detached[i][0]
            .mul(&a)
            .await?
            .add(&detached[i][1].mul(&b).await?)
            .await?;
        check(&lhs, &values(&rhs).await?).await?;
    }
    // Retained rows must survive later rows and a subsequent different request.
    batch(false, &[&f, &g], &[&x, &z], &[&[&three, &three]], REJECT).await?;
    for (row, want) in detached.iter().zip([[4., 1.], [3., 2.], [5., 0.]]) {
        for (v, n) in row.iter().zip(want) {
            check(v, &[n]).await?;
        }
    }
    check(&x, &[2.]).await?;
    check(&z, &[3.]).await?;
    assert!(x.sqr().await?.requires_grad());
    Ok(())
}

async fn hessians(dtype: DType, device: &Device) -> Result<()> {
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let z = make(dtype, device, &[3.], &[]).await?.with_grad()?;
    let disconnected = x.detach().with_grad()?;
    assert!(x.shares_storage(&disconnected));
    assert_ne!(x.id(), disconnected.id());
    let u = make(dtype, device, &[5.], &[]).await?.with_grad()?;
    let w = make(dtype, device, &[-7.], &[]).await?.with_grad()?;
    let dependent = x.sqr().await?;
    let zero = make(dtype, device, &[0.], &[]).await?.with_grad()?;
    let other_zero = make(dtype, device, &[0.], &[]).await?.with_grad()?;
    let unused = creation::ones_like(&x).await?;
    let loss = x
        .cube()
        .await?
        .add(&x.sqr().await?.mul(&z).await?)
        .await?
        .add(&z.cube().await?)
        .await?;
    let inputs = [&x, &z, &disconnected];
    let directions: [&[&Tensor]; 3] = [
        &[&u, &w, &unused],
        &[&dependent, &z, &unused],
        &[&zero, &other_zero, &unused],
    ];
    let graph = clumsy_tensor::no_grad(async { products(true, &loss, &inputs, &directions).await }).await?;
    let terminal = products(false, &loss, &inputs, &directions).await?;
    // H=[[18,4],[4,18]] independently, including both off-diagonal blocks.
    for (lane, want) in [[62., -106., 0.], [84., 70., 0.], [0., 0., 0.]].iter().enumerate() {
        assert_eq!(graph[lane].len(), 3);
        assert_eq!(terminal[lane].len(), 3);
        let individual = hvp(&loss, &inputs, directions[lane]).await?;
        for i in 0..3 {
            check(&graph[lane][i], &[want[i]]).await?;
            check(&terminal[lane][i], &[want[i]]).await?;
            check(&individual[i], &[want[i]]).await?;
            assert!(!terminal[lane][i].requires_grad());
        }
        assert!(!graph[lane][2].requires_grad());
    }
    let next = grad(&graph[0][0], &[&x, &z, &u, &w, &zero, &other_zero]).await?;
    for (value, want) in next.iter().zip([16., 10., 18., 4., 0., 0.]) {
        check(value, &[want]).await?;
    }
    let next = grad(&graph[1][0], &[&x, &z]).await?;
    check(&next[0], &[102.]).await?;
    check(&next[1], &[12.]).await?;
    let next = grad(&graph[2][0], &[&zero, &other_zero, &u, &w]).await?;
    for (value, want) in next.iter().zip([18., 4., 0., 0.]) {
        check(value, &[want]).await?;
    }
    for graph in [false, true] {
        let constant = products(graph, &x.add(&z).await?, &inputs, &directions).await?;
        for row in constant {
            for value in row {
                check(&value, &[0.]).await?;
                assert!(!value.requires_grad());
            }
        }
    }
    check(&terminal[0][0], &[62.]).await?;
    check(&terminal[0][1], &[-106.]).await?;
    Ok(())
}

async fn continuation(dtype: DType, device: &Device) -> Result<()> {
    let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
    let independent = make(dtype, device, &[3.], &[]).await?.with_grad()?;
    let dependent = x.sqr().await?;
    let zero = dependent.sub(&make(dtype, device, &[4.], &[]).await?).await?;
    let directions: [&[&Tensor]; 3] = [&[&independent], &[&dependent], &[&zero]];
    let reverse = batch(true, &[&x.cube().await?], &[&x], &directions, REJECT).await?;
    let hessian = products(true, &x.sqr().await?.sqr().await?, &[&x], &directions).await?;
    for (rows, wants, nexts, seed) in [
        (&reverse, [36., 48., 0.], [36., 96., 48.], 12.),
        (&hessian, [144., 192., 0.], [144., 384., 192.], 48.),
    ] {
        for lane in 0..3 {
            check(&rows[lane][0], &[wants[lane]]).await?;
            assert!(rows[lane][0].requires_grad());
            let next = grad_graph(&rows[lane][0], &[&x, &independent]).await?;
            check(&next[0], &[nexts[lane]]).await?;
            check(&next[1], &[if lane == 0 { seed } else { 0. }]).await?;
        }
    }
    let one = creation::ones_like(&x).await?;
    let two = make(dtype, device, &[2.], &[]).await?;
    let mut output = x.sqr().await?.sqr().await?;
    for expected in [32., 48., 48., 24., 0., 0.] {
        let mut rows = batch(true, &[&output], &[&x], &[&[&one], &[&two]], ALLOW).await?;
        check(&rows[0][0], &[expected]).await?;
        check(&rows[1][0], &[2. * expected]).await?;
        output = rows.remove(0).remove(0);
    }
    assert!(!output.requires_grad());
    Ok(())
}

async fn structures(dtype: DType, device: &Device) -> Result<()> {
    let x = strided(dtype, device, &[2., 3.]).await?.with_grad()?;
    let alias = x.detach().with_grad()?;
    let disconnected = x.detach().with_grad()?;
    let one = strided(dtype, device, &[1., 1.]).await?.with_grad()?;
    let zero = strided(dtype, device, &[0., 0.]).await?;
    let y = x.mul(&alias).await?;
    for graph in [false, true] {
        let rows = batch(
            graph,
            &[&y, &x, &alias, &y.detach()],
            &[&x, &alias, &disconnected],
            &[&[&one, &one, &zero, &one], &[&zero, &zero, &one, &one]],
            ALLOW,
        )
        .await?;
        check(&rows[0][0], &[3., 4.]).await?;
        check(&rows[0][1], &[2., 3.]).await?;
        check(&rows[1][0], &[0., 0.]).await?;
        check(&rows[1][1], &[1., 1.]).await?;
        for row in &rows {
            check(&row[2], &[0., 0.]).await?;
            assert!(!row[2].requires_grad());
        }
        let constants = batch(graph, &[&y.detach()], &[&x], &[&[&one], &[&zero]], ALLOW).await?;
        for row in constants {
            check(&row[0], &[0., 0.]).await?;
            assert!(!row[0].requires_grad());
        }
        let empty = make(dtype, device, &[], &[0, 3]).await?.with_grad()?;
        let d = creation::ones_like(&empty).await?.with_grad()?;
        let e = make(dtype, device, &[], &[0, 3]).await?;
        let y = empty.sqr().await?;
        let sum = y.sum(.., false).await?;
        let unit = creation::ones_like(&sum).await?;
        let rows = batch(graph, &[&y, &sum], &[&empty], &[&[&d, &unit], &[&e, &unit]], REJECT).await?;
        for row in rows {
            assert_eq!(row[0].layout().dims().collect::<Vec<_>>(), [0, 3]);
            check(&row[0], &[]).await?;
        }
        for row in products(graph, &sum, &[&empty], &[&[&d], &[&e]]).await? {
            assert_eq!(row[0].layout().dims().collect::<Vec<_>>(), [0, 3]);
        }
        let unrelated = make(dtype, device, &[-1.], &[]).await?.with_grad()?;
        let bad = unrelated.apply(clumsy_compute::ops::Log).await?;
        let rows = batch(graph, &[&bad], &[&x], &[&[&unit], &[&unit]], REJECT).await?;
        for row in rows {
            check(&row[0], &[0., 0.]).await?;
            assert!(!row[0].requires_grad());
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_joint_seeds_repeated_roots_adjoint_pairing_and_retained_rows() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        polynomial(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_joint_reverse_hessian_products() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        hessians(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_dependent_numerical_zeros_and_repeated_orders() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        continuation(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_aliases_strides_constants_disconnected_and_empty_domains() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        structures(dtype, &Device::Cpu).await?;
    }
    Ok(())
}

#[path = "vjp_many/contracts.rs"]
mod contracts;
