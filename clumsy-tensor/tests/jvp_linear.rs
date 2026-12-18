//! Direct tangents through fixed linear maps and their recorded adjoints.
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad_graph,
    hvp,
    jvp,
    jvp_graph,
    vjp,
    vjp_graph,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::sorting;
use clumsy_tensor::operation::{
    creation,
    shape,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Sort,
    SortOrder,
    SortStability,
    Tensor,
    TensorMut,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
const ALLOW: ConstantOutputs = ConstantOutputs::Allow;

async fn make(dtype: DType, data: &[f64], shape: &[usize], device: &Device) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&data.iter().map(|v| *v as f32).collect::<Vec<_>>(), shape, device).await,
        DType::F64 => Tensor::from_slice_on(data, shape, device).await,
        _ => unreachable!(),
    }
}
fn sort() -> Sort {
    Sort {
        order: SortOrder::Asc,
        stability: SortStability::Stable,
    }
}
#[clumsy_compute_macros::test]
async fn family_direct_jvp_admission() -> Result<()> {
    admission(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn admission(device: &Device, dtypes: &[DType]) -> Result<()> {
    let mut missing = Vec::new();
    for &dtype in dtypes {
        let x = make(dtype, &[3., 1., 2., 6., 4., 5.], &[2, 3], device)
            .await?
            .with_grad()?;
        let source = make(dtype, &[1., 2., 3., 4., 5., 6., 7., 8.], &[2, 4], device)
            .await?
            .with_grad()?;
        let vector = Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX], &[4], device).await?;
        let partial = vector.reshape(&[1, 4])?;
        let indices = Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX, 1, 1, u32::MAX, 0], &[2, 4], device).await?;
        let dx = creation::ones_like(&x).await?;
        let ds = creation::ones_like(&source).await?;
        for (name, y) in [
            ("narrow", x.narrow(1, 1, 2)?),
            ("cat", shape::cat(&[&x, &x], 0).await?),
            ("rows", shape::gather_rows(&x, &[1, 0, 1]).await?),
            ("index_select", x.index_select(&vector, 1).await?),
            ("index_add", x.index_add(&vector, &source, 1).await?),
            ("gather", x.gather(&partial, 1).await?),
            ("scatter", x.scatter(&indices, &source, 1).await?),
            ("scatter_add", x.scatter_add(&indices, &source, 1).await?),
            ("sort_pair", sorting::sort(&x, -1, sort()).await?.0),
            ("sort_values", sorting::sort_values(&x, -1, sort()).await?),
        ] {
            for graph in [false, true] {
                let result = if graph {
                    jvp_graph(&[&y], &[&x, &source], &[&dx, &ds], REJECT).await
                } else {
                    jvp(&[&y], &[&x, &source], &[&dx, &ds], REJECT).await
                };
                if let Err(error) = result {
                    missing.push(format!("{dtype:?} {name} graph={graph}: {error:#}"));
                }
            }
        }
        for (name, y, inputs) in [
            ("gather_adjoint", x.gather(&partial, 1).await?, vec![&x]),
            (
                "scatter_adjoints",
                x.scatter(&indices, &source, 1).await?,
                vec![&source, &x],
            ),
        ] {
            let seed = creation::ones_like(&y).await?.with_grad()?;
            let direction = creation::ones_like(&seed).await?;
            let gradients = vjp_graph(&[(&y, &seed)], &inputs, REJECT).await?;
            for (slot, value) in gradients.iter().enumerate() {
                for graph in [false, true] {
                    let result = if graph {
                        jvp_graph(&[value], &[&seed], &[&direction], REJECT).await
                    } else {
                        jvp(&[value], &[&seed], &[&direction], REJECT).await
                    };
                    if let Err(error) = result {
                        missing.push(format!("{dtype:?} {name}[{slot}] graph={graph}: {error:#}"));
                    }
                }
            }
        }
    }
    assert!(
        missing.is_empty(),
        "missing direct linear JVP rules ({}): {missing:#?}",
        missing.len()
    );
    Ok(())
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
fn close(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tol * b.abs().max(1.), "element {i}: {a} != {b}");
    }
}
fn exact(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "NaN class at {i}");
        } else {
            assert_eq!(a.to_bits(), b.to_bits(), "bits at {i}: {a} != {b}");
        }
    }
}
fn metadata(actual: &Tensor, reference: &Tensor) {
    assert_eq!(actual.dtype(), reference.dtype());
    assert!(actual.layout().dims().eq(reference.layout().dims()));
    assert!(actual.device().same_device(&reference.device()));
}
async fn strided(dtype: DType, data: &[f64], shape: &[usize], device: &Device, step: usize) -> Result<Tensor> {
    let mut backing = vec![99.; data.len() * step];
    for (i, &value) in data.iter().enumerate() {
        backing[i * step + 1] = value;
    }
    let strides = DynLayout::contiguous(shape)?
        .strides()
        .map(|s| step * s)
        .collect::<Vec<_>>();
    make(dtype, &backing, &[backing.len()], device).await?.view(
        DynLayout::strided(shape, &strides)?,
        if data.is_empty() { 0 } else { 1 },
    )
}
async fn index(data: &[u32], shape: &[usize], device: &Device) -> Result<Tensor> {
    let backing = data.iter().flat_map(|&v| [99, v, 99, 99]).collect::<Vec<_>>();
    let strides = DynLayout::contiguous(shape)?
        .strides()
        .map(|s| 4 * s)
        .collect::<Vec<_>>();
    Tensor::from_slice_on(&backing, &[backing.len()], device).await?.view(
        DynLayout::strided(shape, &strides)?,
        if data.is_empty() { 0 } else { 1 },
    )
}
async fn flat(inputs: &[Tensor]) -> Result<Vec<f64>> {
    let mut result = Vec::new();
    for input in inputs {
        result.extend(values(input).await?);
    }
    Ok(result)
}
async fn pieces(data: &[f64], inputs: &[Tensor], tracked: bool) -> Result<Vec<Tensor>> {
    let mut at = 0;
    let mut result = Vec::new();
    for input in inputs {
        let value = strided(
            input.dtype(),
            &data[at..at + input.numel()],
            &input.layout().dims().collect::<Vec<_>>(),
            &input.device().to_owned(),
            3,
        )
        .await?;
        result.push(if tracked { value.with_grad()? } else { value });
        at += input.numel();
    }
    assert_eq!(at, data.len());
    Ok(result)
}
fn project(map: &[Vec<usize>], data: &[f64]) -> Vec<f64> {
    map.iter().map(|row| row.iter().map(|&i| data[i]).sum()).collect()
}
fn transpose(map: &[Vec<usize>], seed: &[f64], len: usize) -> Vec<f64> {
    assert_eq!(map.len(), seed.len());
    let mut out = vec![0.; len];
    for (row, &value) in map.iter().zip(seed) {
        for &i in row {
            out[i] += value;
        }
    }
    out
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
async fn apply(kind: usize, inputs: &[Tensor]) -> Result<Tensor> {
    let x = &inputs[0];
    let device = x.device().to_owned();
    match kind {
        0 => x.narrow(1, 1, 2),
        1 => shape::cat(&[x, &inputs[1], x], 1).await,
        2 => shape::gather_rows(x, &[1, 0, 1]).await,
        3 => {
            x.index_select(&index(&[2, 0, 2, u32::MAX], &[4], &device).await?, 1)
                .await
        }
        4 => x.gather(&index(&[2, 0, 2, u32::MAX], &[1, 4], &device).await?, 1).await,
        5 => {
            x.index_add(&index(&[2, 0, 2, u32::MAX], &[4], &device).await?, &inputs[1], 1)
                .await
        }
        6 => {
            x.scatter(
                &index(&[2, 0, 2, u32::MAX, 1, 1, u32::MAX, 0], &[2, 4], &device).await?,
                &inputs[1],
                1,
            )
            .await
        }
        7 => {
            x.scatter_add(
                &index(&[2, 0, 2, u32::MAX, 1, 1, u32::MAX, 0], &[2, 4], &device).await?,
                &inputs[1],
                1,
            )
            .await
        }
        8 => Ok(sorting::sort(x, -1, sort()).await?.0),
        9 => sorting::sort_values(x, -1, sort()).await,
        _ => unreachable!(),
    }
}
// Independent sparse maps over flattened [x, optional second input].
async fn fixture(kind: usize, dtype: DType, device: &Device) -> Result<(Vec<Tensor>, Vec<Vec<usize>>)> {
    let mut inputs = vec![
        strided(dtype, &[0.75, -0.5, 1.5, 2., -1., 0.25], &[2, 3], device, 2)
            .await?
            .with_grad()?,
    ];
    if kind == 1 {
        inputs.push(make(dtype, &[-0.25, 0.5], &[2, 1], device).await?.with_grad()?);
    }
    if (5..8).contains(&kind) {
        inputs.push(
            strided(dtype, &[0.5, -1., 1.5, 2., -0.25, 0.75, 4., 1.25], &[2, 4], device, 2)
                .await?
                .with_grad()?,
        );
    }
    let singles = |indices: &[usize]| indices.iter().map(|&i| vec![i]).collect::<Vec<_>>();
    let map = match kind {
        0 => singles(&[1, 2, 4, 5]),
        1 => singles(&[0, 1, 2, 6, 0, 1, 2, 3, 4, 5, 7, 3, 4, 5]),
        2 => singles(&[3, 4, 5, 0, 1, 2, 3, 4, 5]),
        3 => vec![vec![2], vec![0], vec![2], vec![], vec![5], vec![3], vec![5], vec![]],
        4 => vec![vec![2], vec![0], vec![2], vec![]],
        5 => vec![
            vec![0, 7],
            vec![1],
            vec![2, 6, 8],
            vec![3, 11],
            vec![4],
            vec![5, 10, 12],
        ],
        6 => singles(&[7, 1, 8, 13, 11, 5]),
        7 => vec![
            vec![0, 7],
            vec![1],
            vec![2, 6, 8],
            vec![3, 13],
            vec![4, 10, 11],
            vec![5],
        ],
        8 | 9 => singles(&[1, 0, 2, 4, 5, 3]),
        _ => unreachable!(),
    };
    Ok((inputs, map))
}
#[clumsy_compute_macros::test]
async fn cpu_sparse_maps_finite_difference_and_adjoint() -> Result<()> {
    linear_maps(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn linear_maps(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for kind in 0..10 {
            let (inputs, map) = fixture(kind, dtype, device).await?;
            let refs = inputs.iter().collect::<Vec<_>>();
            let data = flat(&inputs).await?;
            let vd = (0..data.len())
                .map(|i| ((i % 7) as f64 - 3.) * 0.25)
                .collect::<Vec<_>>();
            let directions = pieces(&vd, &inputs, true).await?;
            let dr = directions.iter().collect::<Vec<_>>();
            let y = apply(kind, &inputs).await?;
            close(&values(&y).await?, &project(&map, &data), 0.);
            let plain = jvp(&[&y], &refs, &dr, REJECT).await?.remove(0);
            assert!(!plain.requires_grad());
            let graph = clumsy_tensor::no_grad(async { jvp_graph(&[&y], &refs, &dr, REJECT).await })
                .await?
                .remove(0);
            assert!(graph.requires_grad());
            metadata(&plain, &y);
            metadata(&graph, &y);
            close(&values(&plain).await?, &project(&map, &vd), 0.);
            close(&values(&graph).await?, &values(&plain).await?, 0.);
            let ones = creation::ones_like(&graph).await?;
            let history = vjp(&[(&graph, &ones)], &dr, REJECT).await?;
            close(
                &flat(&history).await?,
                &transpose(&map, &vec![1.; y.numel()], data.len()),
                0.,
            );
            close(
                &flat(&vjp(&[(&graph, &ones)], &refs, ALLOW).await?).await?,
                &vec![0.; data.len()],
                0.,
            );
            let epsilon = 1. / 64.;
            let displaced = async |sign: f64| {
                let data = data
                    .iter()
                    .zip(&vd)
                    .map(|(x, v)| x + sign * epsilon * v)
                    .collect::<Vec<_>>();
                apply(kind, &pieces(&data, &inputs, false).await?).await
            };
            let plus = values(&displaced(1.).await?).await?;
            let minus = values(&displaced(-1.).await?).await?;
            close(
                &values(&plain).await?,
                &plus
                    .iter()
                    .zip(minus)
                    .map(|(a, b)| (a - b) / (2. * epsilon))
                    .collect::<Vec<_>>(),
                0.,
            );
            let seed_data = (0..y.numel()).map(|i| (i as f64 - 2.) * 0.125).collect::<Vec<_>>();
            let seed = make(dtype, &seed_data, &y.layout().dims().collect::<Vec<_>>(), device).await?;
            let reverse = vjp(&[(&y, &seed)], &refs, REJECT).await?;
            close(
                &[dot(&values(&plain).await?, &seed_data)],
                &[dot(&flat(&reverse).await?, &vd)],
                0.,
            );
        }
    }
    Ok(())
}

async fn widths(device: &Device) -> Result<Vec<Tensor>> {
    Ok(vec![
        Tensor::from_slice_on(&[2u8, 2, u8::MAX, 0], &[4], device).await?,
        Tensor::from_slice_on(&[2u16, 2, u16::MAX, 0], &[4], device).await?,
        Tensor::from_slice_on(&[2u32, 2, u32::MAX, 0], &[4], device).await?,
        Tensor::from_slice_on(&[2i64, 2, i64::MAX, 0], &[4], device).await?,
    ])
}
#[clumsy_compute_macros::test]
async fn cpu_branch_semantics_and_all_index_widths() -> Result<()> {
    branches(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn branches(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let base = make(dtype, &[1., 2., 3., 4.], &[4], device).await?.with_grad()?;
        let source = make(dtype, &[4., 3., 2., 1.], &[4], device).await?.with_grad()?;
        let ds = strided(dtype, &[f64::NAN, 23., f64::NAN, -0.], &[4], device, 3)
            .await?
            .with_grad()?;
        let db = strided(dtype, &[-0., 11., f64::NAN, -0.], &[4], device, 2)
            .await?
            .with_grad()?;
        for ids in widths(device).await? {
            let y = base.scatter(&ids, &source, 0).await?;
            for (inputs, directions, expected) in [
                (vec![&source, &base], vec![&ds, &db], vec![-0., 11., 23., -0.]),
                (vec![&source], vec![&ds], vec![-0., 0., 23., 0.]),
                (vec![&base], vec![&db], vec![0., 11., 0., -0.]),
            ] {
                for graph in [false, true] {
                    let result = if graph {
                        jvp_graph(&[&y], &inputs, &directions, REJECT).await?
                    } else {
                        jvp(&[&y], &inputs, &directions, REJECT).await?
                    };
                    exact(&values(&result[0]).await?, &expected);
                }
            }
            let seed = creation::ones_like(&y).await?.with_grad()?;
            let q = strided(dtype, &[11., 19., f64::NAN, 17.], &[4], device, 3)
                .await?
                .with_grad()?;
            let adjoints = vjp_graph(&[(&y, &seed)], &[&source, &base], REJECT).await?;
            let replay = jvp_graph(&adjoints.iter().collect::<Vec<_>>(), &[&seed], &[&q], REJECT).await?;
            exact(&values(&replay[0]).await?, &[0., f64::NAN, 0., 11.]);
            exact(&values(&replay[1]).await?, &[0., 19., 0., 17.]);
            assert!(replay.iter().all(Tensor::requires_grad));
            let again = jvp(
                &replay.iter().collect::<Vec<_>>(),
                &[&q],
                &[&creation::ones_like(&q).await?],
                REJECT,
            )
            .await?;
            exact(&values(&again[0]).await?, &[0., 1., 0., 1.]);
            exact(&values(&again[1]).await?, &[0., 1., 0., 1.]);
            let gather = base.gather(&ids, 0).await?;
            let select = base.index_select(&ids, 0).await?;
            for output in [&gather, &select] {
                exact(
                    &values(&jvp(&[output], &[&base], &[&q], REJECT).await?[0]).await?,
                    &[f64::NAN, f64::NAN, 0., 11.],
                );
            }
            let adjoint = vjp_graph(&[(&gather, &seed)], &[&base], REJECT).await?.remove(0);
            exact(
                &values(&jvp_graph(&[&adjoint], &[&seed], &[&q], REJECT).await?[0]).await?,
                &[17., 0., 30., 0.],
            );
            let da = make(dtype, &[10., 20., f64::NAN, 40.], &[4], device).await?;
            let db = make(dtype, &[1., 2., 3., 4.], &[4], device).await?;
            for output in [
                base.index_add(&ids, &source, 0).await?,
                base.scatter_add(&ids, &source, 0).await?,
            ] {
                exact(
                    &values(&jvp_graph(&[&output], &[&source, &base], &[&da, &db], REJECT).await?[0]).await?,
                    &[41., 2., 33., 4.],
                );
                let identity = make(dtype, &[-0., f64::NAN, f64::INFINITY, -0.], &[4], device)
                    .await?
                    .with_grad()?;
                let tangent = jvp_graph(&[&output], &[&base], &[&identity], REJECT).await?.remove(0);
                exact(&values(&tangent).await?, &values(&identity).await?);
                assert!(tangent.requires_grad());
            }
        }
        let b = make(dtype, &[0.], &[1], device).await?.with_grad()?;
        let s = make(dtype, &[0., 0.], &[2], device).await?.with_grad()?;
        let ids = Tensor::from_slice_on(&[0u32, 0], &[2], device).await?;
        let magnitude = if dtype == DType::F32 {
            33554432.
        } else {
            18014398509481984.
        };
        let ds = make(dtype, &[magnitude, -magnitude], &[2], device).await?;
        let db = creation::ones_like(&b).await?;
        for y in [b.index_add(&ids, &s, 0).await?, b.scatter_add(&ids, &s, 0).await?] {
            exact(
                &values(&jvp(&[&y], &[&s, &b], &[&ds, &db], REJECT).await?[0]).await?,
                &[0.],
            );
        }
        let x = make(dtype, &[1., 2., 3.], &[3], device).await?.with_grad()?;
        let v = make(dtype, &[2., 3., 5.], &[3], device).await?;
        let ids = Tensor::from_slice_on(&[1u32, 1, u32::MAX], &[3], device).await?;
        let y = x.scatter_add(&ids, &x, 0).await?;
        exact(
            &values(&jvp(&[&y], &[&x], &[&v], REJECT).await?[0]).await?,
            &[2., 8., 5.],
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_partial_gather_and_private_adjoint_history() -> Result<()> {
    partial_adjoint(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn partial_adjoint(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let data = (1..=12).map(|i| i as f64).collect::<Vec<_>>();
        let x = strided(dtype, &data, &[3, 4], device, 2).await?.with_grad()?;
        let v = strided(dtype, &data, &[3, 4], device, 3).await?.with_grad()?;
        let ids = index(&[3, 1, 1, 0, 2, u32::MAX], &[2, 3], device).await?;
        let y = x.gather(&ids, 1).await?;
        exact(
            &values(&jvp(&[&y], &[&x], &[&v], REJECT).await?[0]).await?,
            &[4., 2., 2., 5., 7., 0.],
        );
        let seed = creation::ones_like(&y).await?.with_grad()?;
        let q = strided(dtype, &[10., 20., 30., 40., 50., f64::NAN], &[2, 3], device, 3)
            .await?
            .with_grad()?;
        let g = vjp_graph(&[(&y, &seed)], &[&x], REJECT).await?.remove(0);
        for graph in [false, true] {
            let tangent = if graph {
                jvp_graph(&[&g], &[&seed], &[&q], REJECT).await?
            } else {
                jvp(&[&g], &[&seed], &[&q], REJECT).await?
            };
            metadata(&tangent[0], &x);
            exact(
                &values(&tangent[0]).await?,
                &[0., 50., 0., 10., 40., 0., 50., 0., 0., 0., 0., 0.],
            );
            if graph {
                let next = vjp(&[(&tangent[0], &v)], &[&q], REJECT).await?;
                exact(&values(&next[0]).await?, &[4., 2., 2., 5., 7., 0.]);
                let replay = jvp(&[&tangent[0]], &[&q], &[&creation::ones_like(&q).await?], REJECT).await?;
                exact(
                    &values(&replay[0]).await?,
                    &[0., 2., 0., 1., 1., 0., 1., 0., 0., 0., 0., 0.],
                );
            }
        }
        // The same partial domain with the indexed dimension in every position.
        let x0 = make(
            dtype,
            &(0..24).map(|i| i as f64).collect::<Vec<_>>(),
            &[2, 3, 4],
            device,
        )
        .await?;
        let i0 = index(&[2, 0, 1, 2, 2, u32::MAX, 0, 1], &[1, 4, 2], device).await?;
        for (axis, order) in [(0, [1, 0, 2]), (1, [0, 1, 2]), (2, [0, 2, 1])] {
            let x = x0.permute(&order)?.with_grad()?;
            let direction = x.detach();
            let ids = i0.permute(&order)?;
            let y = x.gather(&ids, axis).await?;
            let actual = jvp(&[&y], &[&x], &[&direction], REJECT)
                .await?
                .remove(0)
                .permute(&order)?;
            exact(&values(&actual).await?, &[8., 1., 4., 9., 8., 0., 0., 5.]);
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_joint_hessian_and_direction_history() -> Result<()> {
    higher_orders(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn higher_orders(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let a = make(dtype, &[1., 2., 3.], &[3], device).await?.with_grad()?;
        let b = make(dtype, &[4., 5., 6., 7.], &[4], device).await?.with_grad()?;
        let va = strided(dtype, &[2., 3., 5.], &[3], device, 3).await?;
        let vb = strided(dtype, &[7., 11., 13., 17.], &[4], device, 2).await?;
        let ids = Tensor::from_slice_on(&[2u32, 2, 0], &[3], device).await?;
        let loss = b.scatter(&ids, &a, 0).await?.sum(.., false).await?.cube().await?;
        let inputs = [&a, &b];
        let directions = [&va, &vb];
        let mut derivatives = grad_graph(&loss, &inputs).await?;
        close(&flat(&derivatives).await?, &[0., 867., 867., 0., 867., 0., 867.], 0.);
        for coefficient in [3672., 7776., 0., 0.] {
            derivatives = jvp_graph(&derivatives.iter().collect::<Vec<_>>(), &inputs, &directions, ALLOW).await?;
            close(
                &flat(&derivatives).await?,
                &[0., coefficient, coefficient, 0., coefficient, 0., coefficient],
                0.,
            );
            if coefficient == 3672. {
                close(
                    &flat(&derivatives).await?,
                    &flat(&hvp(&loss, &inputs, &directions).await?).await?,
                    0.,
                );
            }
        }
        assert!(derivatives.iter().all(|v| !v.requires_grad()));
        let x = make(dtype, &[2., 3., 5.], &[3], device).await?.with_grad()?;
        let ids = Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX], &[4], device).await?;
        let y = x.index_select(&ids, 0).await?;
        for (direction, expected, gradient) in [
            (x.sqr().await?, vec![25., 4., 25., 0.], vec![4., 0., 20.]),
            (x.sub(&x.detach()).await?, vec![0.; 4], vec![1., 0., 2.]),
        ] {
            let actual = jvp_graph(&[&y], &[&x], &[&direction], REJECT).await?.remove(0);
            close(&values(&actual).await?, &expected, 0.);
            let derivative = vjp(&[(&actual, &creation::ones_like(&actual).await?)], &[&x], REJECT).await?;
            close(&values(&derivative[0]).await?, &gradient, 0.);
            assert!(!jvp(&[&y], &[&x], &[&direction], REJECT).await?[0].requires_grad());
        }
        let x = make(dtype, &[1., 2.], &[2], device).await?.with_grad()?;
        let v = make(dtype, &[5., 7.], &[2], device).await?.with_grad()?;
        let constant = make(dtype, &[f64::NAN, -0.], &[2], device).await?;
        let y = shape::cat(&[&x, &constant, &x], 0).await?;
        let tangent = jvp_graph(&[&y], &[&x], &[&v], REJECT).await?.remove(0);
        exact(&values(&tangent).await?, &[5., 7., 0., 0., 5., 7.]);
        exact(
            &values(&vjp(&[(&tangent, &creation::ones_like(&tangent).await?)], &[&v], REJECT).await?[0]).await?,
            &[2., 2.],
        );
    }
    Ok(())
}

fn invalid(result: Result<Vec<Tensor>>) {
    let error = format!("{:#}", result.unwrap_err());
    assert!(error.contains("negative or outside"), "{error}");
}
#[clumsy_compute_macros::test]
async fn cpu_saved_index_revalidation() -> Result<()> {
    saved_indices(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn saved_indices(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for kind in 0..5 {
            let x = make(dtype, &[1., 2., 3., 4.], &[4], device).await?.with_grad()?;
            let source = x.detach().with_grad()?;
            let mut ids = TensorMut::from_slice_on(&[2u32, 2, u32::MAX, 0], &[4], device).await?;
            let y = match kind {
                0 => x.index_select(&ids, 0).await?,
                1 => x.gather(&ids, 0).await?,
                2 => x.index_add(&ids, &source, 0).await?,
                3 => x.scatter(&ids, &source, 0).await?,
                _ => x.scatter_add(&ids, &source, 0).await?,
            };
            let seed = creation::ones_like(&y).await?.with_grad()?;
            let gradients = vjp_graph(&[(&y, &seed)], &[&source, &x], REJECT).await?;
            let dx = creation::ones_like(&x).await?;
            let ds = creation::ones_like(&source).await?;
            ids.fill(99u32).await?;
            let selected = if kind < 2 {
                vec![(vec![&x], vec![&dx])]
            } else {
                vec![
                    (vec![&source], vec![&ds]),
                    (vec![&x], vec![&dx]),
                    (vec![&source, &x], vec![&ds, &dx]),
                ]
            };
            for (inputs, directions) in selected {
                invalid(jvp(&[&y], &inputs, &directions, REJECT).await);
                invalid(jvp_graph(&[&y], &inputs, &directions, REJECT).await);
            }
            // Private gather and both overwrite adjoints revalidate their saved map.
            if kind == 1 || kind == 3 {
                let selected = if kind == 1 {
                    vec![&gradients[1]]
                } else {
                    gradients.iter().collect()
                };
                invalid(jvp(&selected, &[&seed], &[&creation::ones_like(&seed).await?], REJECT).await);
                invalid(jvp_graph(&selected, &[&seed], &[&creation::ones_like(&seed).await?], REJECT).await);
            }
        }
        let x = make(dtype, &[1., 2.], &[2], device).await?.with_grad()?;
        let mut ids = TensorMut::from_slice_on(&[0i64, 1], &[2], device).await?;
        let y = x.index_select(&ids, 0).await?;
        ids.fill(-1i64).await?;
        invalid(jvp(&[&y], &[&x], &[&creation::ones_like(&x).await?], REJECT).await);
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_sort_saved_permutations() -> Result<()> {
    sort_maps(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn sort_maps(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for order in [SortOrder::Asc, SortOrder::Desc] {
            for stability in [SortStability::Stable, SortStability::Unstable] {
                for keys in [false, true] {
                    // Keys-only unstable calls have distinct total-order keys; pair calls
                    // check unstable ties against their actual returned permutation.
                    let data = [
                        2.,
                        1.,
                        if keys && stability == SortStability::Unstable {
                            3.
                        } else {
                            2.
                        },
                        -0.,
                        0.,
                        f64::NAN,
                        f64::NEG_INFINITY,
                        f64::INFINITY,
                    ];
                    let direction = [11., 17., 23., 31., 41., 53., 67., 79.];
                    let x = strided(dtype, &data, &[1, 8], device, 2).await?.with_grad()?;
                    let v = strided(dtype, &direction, &[1, 8], device, 3).await?.with_grad()?;
                    let options = Sort { order, stability };
                    let (pair, ids) = sorting::sort(&x, -1, options).await?;
                    assert!(!ids.requires_grad());
                    let y = if keys {
                        sorting::sort_values(&x, -1, options).await?
                    } else {
                        pair
                    };
                    let map = if stability == SortStability::Stable || keys {
                        let mut map = (0..8).collect::<Vec<_>>();
                        map.sort_by(|&a, &b| {
                            if order == SortOrder::Asc {
                                data[a].total_cmp(&data[b])
                            } else {
                                data[b].total_cmp(&data[a])
                            }
                        });
                        map
                    } else {
                        ids.to_device(&Device::Cpu)
                            .await?
                            .contiguous()
                            .await?
                            .as_slice::<u32>()?
                            .iter()
                            .map(|&i| i as usize)
                            .collect()
                    };
                    let expected = map.iter().map(|&i| direction[i]).collect::<Vec<_>>();
                    for graph in [false, true] {
                        let tangent = if graph {
                            jvp_graph(&[&y], &[&x], &[&v], REJECT).await?
                        } else {
                            jvp(&[&y], &[&x], &[&v], REJECT).await?
                        };
                        exact(&values(&tangent[0]).await?, &expected);
                        if graph {
                            exact(
                                &values(
                                    &vjp(
                                        &[(&tangent[0], &creation::ones_like(&tangent[0]).await?)],
                                        &[&v],
                                        REJECT,
                                    )
                                    .await?[0],
                                )
                                .await?,
                                &[1.; 8],
                            );
                        }
                    }
                }
            }
        }
        for keys in [false, true] {
            let mut x = TensorMut::copy(&make(dtype, &[3., 1., 2.], &[3], device).await?)
                .await?
                .with_grad()?;
            let y = if keys {
                sorting::sort_values(&x, -1, sort()).await?
            } else {
                sorting::sort(&x, -1, sort()).await?.0
            };
            let before = to_le_bytes(&y).await?;
            // Controlled linear-map witness; no derivative here reads primal
            // values. General nonlinear saved-value mutation remains invalid.
            x.set(&make(dtype, &[0., 9., -9.], &[3], device).await?).await?;
            assert_eq!(to_le_bytes(&y).await?, before);
            let v = make(dtype, &[5., 6., 7.], &[3], device).await?;
            exact(
                &values(&jvp_graph(&[&y], &[x.as_tensor()], &[&v], REJECT).await?[0]).await?,
                &[6., 7., 5.],
            );
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_empty_broadcast_and_domain_boundaries() -> Result<()> {
    boundaries(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn boundaries(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for shape in [[2, 0], [0, 3]] {
            let x = make(dtype, &[], &shape, device).await?.with_grad()?;
            let ids = Tensor::from_slice_on::<u32>(&[], &shape, device).await?;
            let v = creation::ones_like(&x).await?.with_grad()?;
            for y in [
                x.gather(&ids, 1).await?,
                x.scatter(&ids, &x, 1).await?,
                x.scatter_add(&ids, &x, 1).await?,
                x.narrow(1, 0, 0)?,
                shape::cat(&[&x, &x], 0).await?,
                shape::gather_rows(&x, &[]).await?,
                sorting::sort(&x, -1, sort()).await?.0,
                sorting::sort_values(&x, -1, sort()).await?,
            ] {
                let tangent = jvp_graph(&[&y], &[&x], &[&v], REJECT).await?.remove(0);
                metadata(&tangent, &y);
                assert_eq!(tangent.numel(), 0);
                let seed = creation::ones_like(&y).await?.with_grad()?;
                let g = vjp_graph(&[(&y, &seed)], &[&x], REJECT).await?.remove(0);
                let replay = jvp(&[&g], &[&seed], &[&creation::ones_like(&seed).await?], ALLOW)
                    .await?
                    .remove(0);
                metadata(&replay, &x);
                assert_eq!(replay.numel(), 0);
            }
        }
        let empty = make(dtype, &[], &[2, 0], device).await?.with_grad()?;
        let ids = Tensor::from_slice_on(&[u32::MAX; 4], &[2, 2], device).await?;
        let y = empty.gather(&ids, 1).await?;
        exact(
            &values(&jvp(&[&y], &[&empty], &[&creation::ones_like(&empty).await?], REJECT).await?[0]).await?,
            &[0.; 4],
        );
        let source = make(dtype, &[f64::NAN; 4], &[2, 2], device).await?.with_grad()?;
        for y in [
            empty.scatter(&ids, &source, 1).await?,
            empty.scatter_add(&ids, &source, 1).await?,
        ] {
            let tangent = jvp_graph(
                &[&y],
                &[&source, &empty],
                &[&source, &creation::ones_like(&empty).await?],
                REJECT,
            )
            .await?
            .remove(0);
            metadata(&tangent, &empty);
            assert_eq!(tangent.numel(), 0);
            let seed = creation::ones_like(&y).await?.with_grad()?;
            let g = vjp_graph(&[(&y, &seed)], &[&source], REJECT).await?.remove(0);
            exact(
                &values(&jvp_graph(&[&g], &[&seed], &[&creation::ones_like(&seed).await?], REJECT).await?[0]).await?,
                &[0.; 4],
            );
        }
        let x = make(dtype, &[1., 2., 3.], &[1, 3], device)
            .await?
            .broadcast_as(&[2, 3])?
            .with_grad()?;
        let v = make(dtype, &[5.], &[], device)
            .await?
            .broadcast_as(&[2, 3])?
            .with_grad()?;
        let rows = shape::gather_rows(&x, &[1, 0, 1]).await?;
        let y = shape::cat(&[&rows.narrow(1, 1, 2)?, &rows.narrow(1, 0, 1)?], 1).await?;
        exact(
            &values(&jvp_graph(&[&y], &[&x], &[&v], REJECT).await?[0]).await?,
            &[5.; 9],
        );
        let other = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
        if matches!(device, Device::Cpu) {
            let mixed = x.detach().with_grad_dtype(other)?;
            let output = mixed.narrow(1, 0, 1)?;
            let error = jvp(&[&output], &[&mixed], &[&creation::ones_like(&mixed).await?], REJECT)
                .await
                .unwrap_err();
            assert_eq!(
                error.to_string(),
                "functional derivatives require matching primal and cotangent dtypes"
            );
        }
        {
            assert!(
                clumsy_tensor::capture::with_capture(async { jvp(&[&y], &[&x], &[&v], REJECT).await })
                    .await
                    .is_err()
            );
        }
    }
    Ok(())
}
