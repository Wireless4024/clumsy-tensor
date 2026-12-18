//! Higher-order logical mappings and their vector-index adjoint pair.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad_graph,
    hvp_graph,
    vjp,
    vjp_graph,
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
    TensorMut,
};

async fn make(dtype: DType, data: &[f64], shape: &[usize], device: &Device) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&data.iter().map(|v| *v as f32).collect::<Vec<_>>(), shape, device).await,
        DType::F64 => Tensor::from_slice_on(data, shape, device).await,
        _ => unreachable!(),
    }
}
#[clumsy_compute_macros::test]
async fn family_graph_admission() -> Result<()> {
    graph_admission(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn graph_admission(device: &Device, dtypes: &[DType]) -> Result<()> {
    let mut missing = Vec::new();
    for &dtype in dtypes {
        let x = make(dtype, &[1., 2., 3., 4., 5., 6.], &[3, 2], device)
            .await?
            .with_grad()?;
        let ids = Tensor::from_slice_on(&[2u32, 0, 2], &[3], device).await?;
        for (name, y) in [
            ("narrow", x.narrow(0, 1, 2)?),
            ("cat", shape::cat(&[&x, &x], 0).await?),
            ("gather_rows", shape::gather_rows(&x, &[2, 0, 2]).await?),
            ("index_select", x.index_select(&ids, 0).await?),
            ("index_add", x.index_add(&ids, &x, 0).await?),
        ] {
            if let Err(error) = backward(&y, None, BackwardMode::Recorded).await {
                missing.push(format!("{dtype:?} {name}: {error:#}"));
            }
        }
    }
    assert!(missing.is_empty(), "missing graph rules: {missing:#?}");
    Ok(())
}
async fn index_values(dtype: DType, data: &[i64], shape: &[usize], device: &Device) -> Result<Tensor> {
    match dtype {
        DType::U8 => Tensor::from_slice_on(&data.iter().map(|v| *v as u8).collect::<Vec<_>>(), shape, device).await,
        DType::U16 => Tensor::from_slice_on(&data.iter().map(|v| *v as u16).collect::<Vec<_>>(), shape, device).await,
        DType::U32 => Tensor::from_slice_on(&data.iter().map(|v| *v as u32).collect::<Vec<_>>(), shape, device).await,
        DType::I64 => Tensor::from_slice_on(data, shape, device).await,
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
fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tolerance * b.abs().max(1.), "element {i}: {a} != {b}");
    }
}
fn tolerance(dtype: DType) -> f64 {
    if dtype == DType::F32 { 2e-5 } else { 1e-12 }
}
fn metadata(value: &Tensor, reference: &Tensor) {
    assert_eq!(value.dtype(), reference.dtype());
    assert!(value.layout().dims().eq(reference.layout().dims()));
    assert!(value.device().same_device(&reference.device()));
}
async fn parity(actual: &Tensor, expected: &Tensor) -> Result<()> {
    metadata(actual, expected);
    for (i, (a, b)) in values(actual)
        .await?
        .into_iter()
        .zip(values(expected).await?)
        .enumerate()
    {
        if b.is_nan() {
            assert!(a.is_nan(), "NaN class at {i}");
        } else {
            assert_eq!(a.to_bits(), b.to_bits(), "VJP bits at {i}: {a} != {b}");
        }
    }
    Ok(())
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
// Independent sparse maps: each output lists its contributing logical inputs.
fn mapping(kind: usize) -> Vec<Vec<usize>> {
    match kind {
        0 => (2..6).map(|i| vec![i]).collect(),
        1 => (0..12).map(|i| vec![i % 6]).collect(),
        2 | 3 => [4, 5, 0, 1, 4, 5].into_iter().map(|i| vec![i]).collect(),
        4 => vec![vec![2], vec![3], vec![], vec![], vec![0, 4], vec![1, 5]],
        _ => unreachable!(),
    }
}
fn project(map: &[Vec<usize>], x: &[f64]) -> Vec<f64> {
    map.iter().map(|row| row.iter().map(|&i| x[i]).sum()).collect()
}
fn transpose(map: &[Vec<usize>], x: &[f64], len: usize) -> Vec<f64> {
    assert_eq!(map.len(), x.len());
    let mut out = vec![0.; len];
    for (row, &value) in map.iter().zip(x) {
        for &i in row {
            out[i] += value;
        }
    }
    out
}
async fn mapped(kind: usize, x: &Tensor) -> Result<Tensor> {
    match kind {
        0 => x.narrow(0, 1, 2),
        1 => shape::cat(&[x, x], 0).await,
        2 => shape::gather_rows(x, &[2, 0, 2]).await,
        3 => {
            x.index_select(
                &Tensor::from_slice_on(&[2u32, 0, 2], &[3], &x.device().to_owned()).await?,
                0,
            )
            .await
        }
        4 => {
            make(x.dtype(), &[0.; 6], &[3, 2], &x.device().to_owned())
                .await?
                .index_add(
                    &Tensor::from_slice_on(&[2u32, 0, 2], &[3], &x.device().to_owned()).await?,
                    x,
                    0,
                )
                .await
        }
        _ => unreachable!(),
    }
}
#[clumsy_compute_macros::test]
async fn cpu_mapping_seed_history() -> Result<()> {
    mapping_seed_history(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn mapping_seed_history(device: &Device, dtypes: &[DType]) -> Result<()> {
    let data = [0.5, -1., 1.5, 2., -0.25, 0.75];
    let direction = [1., -0.5, 2., -1., 0.25, 0.5];
    let other = [-0.5, 0.25, 1., 2., -1., 0.75];
    for &dtype in dtypes {
        for kind in 0..5 {
            let x = make(dtype, &data, &[3, 2], device).await?.with_grad()?;
            let y = mapped(kind, &x).await?;
            let map = mapping(kind);
            let shape = y.layout().dims().collect::<Vec<_>>();
            close(&values(&y).await?, &project(&map, &data), 0.);
            assert_eq!(y.shares_storage(&x), kind == 0);
            let v = make(dtype, &direction, &[3, 2], device).await?.with_grad()?;
            for payload in [0.75, 0., f64::NAN, f64::INFINITY] {
                let seed = make(dtype, &vec![payload; y.numel()], &shape, device)
                    .await?
                    .with_grad()?;
                let first = clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await })
                    .await?
                    .get(&x)?
                    .unwrap()
                    .clone();
                metadata(&first, &x);
                assert!(first.requires_grad());
                parity(
                    &first,
                    backward(&y, Some(&seed), BackwardMode::Detached)
                        .await?
                        .get(&x)?
                        .unwrap(),
                )
                .await?;
                let next = vjp_graph(&[(&first, &v)], &[&seed, &x], ConstantOutputs::Allow).await?;
                close(&values(&next[0]).await?, &project(&map, &direction), 0.);
                close(&values(&next[1]).await?, &[0.; 6], 0.);
                assert!(next[0].requires_grad());
                metadata(&next[0], &seed);
                let incoming = (0..y.numel()).map(|i| (i as f64 - 3.) * 0.25).collect::<Vec<_>>();
                let u = make(dtype, &incoming, &shape, device).await?;
                let again = vjp(&[(&next[0], &u)], &[&v, &seed, &x], ConstantOutputs::Allow).await?;
                close(&values(&again[0]).await?, &transpose(&map, &incoming, 6), 0.);
                close(&values(&again[1]).await?, &vec![0.; y.numel()], 0.);
                close(&values(&again[2]).await?, &[0.; 6], 0.);
            }
            let seed = y.mul(&y).await?;
            let first = backward(&y, Some(&seed), BackwardMode::Recorded)
                .await?
                .get(&x)?
                .unwrap()
                .clone();
            let py = project(&map, &data);
            let pv = project(&map, &direction);
            let pu = project(&map, &other);
            close(
                &values(&first).await?,
                &transpose(&map, &py.iter().map(|y| y * y).collect::<Vec<_>>(), 6),
                tolerance(dtype),
            );
            let second = vjp_graph(&[(&first, &v)], &[&x], ConstantOutputs::Allow)
                .await?
                .remove(0);
            let u = make(dtype, &other, &[3, 2], device).await?;
            let third = vjp(&[(&second, &u)], &[&x], ConstantOutputs::Allow).await?.remove(0);
            close(
                &values(&second).await?,
                &transpose(
                    &map,
                    &py.iter().zip(&pv).map(|(y, v)| 2. * y * v).collect::<Vec<_>>(),
                    6,
                ),
                tolerance(dtype),
            );
            close(
                &values(&third).await?,
                &transpose(
                    &map,
                    &pv.iter().zip(&pu).map(|(v, u)| 2. * v * u).collect::<Vec<_>>(),
                    6,
                ),
                tolerance(dtype),
            );
        }
    }
    Ok(())
}
async fn composed(x: &Tensor) -> Result<Tensor> {
    let tail = x.narrow(0, 1, 2)?;
    let head = x.narrow(0, 0, 1)?;
    shape::gather_rows(&shape::cat(&[&tail, &head, &tail], 0).await?, &[4, 0, 2, 4]).await
}
#[clumsy_compute_macros::test]
async fn cpu_composed_polynomial() -> Result<()> {
    composed_polynomial(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn composed_polynomial(device: &Device, dtypes: &[DType]) -> Result<()> {
    let data = [0.5, -1., 1.5, 2., -0.25, 0.75];
    let direction = [1., -0.5, 2., -1., 0.25, 0.5];
    let other = [-0.5, 0.25, 1., 2., -1., 0.75];
    let multiplicity = [1., 1., 1., 1., 2., 2.];
    for &dtype in dtypes {
        let x = make(dtype, &data, &[3, 2], device).await?.with_grad()?;
        let v = make(dtype, &direction, &[3, 2], device).await?.with_grad()?;
        let u = make(dtype, &other, &[3, 2], device).await?;
        let y = composed(&x).await?;
        let constant = backward(&y, None, BackwardMode::Recorded)
            .await?
            .get(&x)?
            .unwrap()
            .clone();
        close(&values(&constant).await?, &multiplicity, 0.);
        assert!(!constant.requires_grad());
        assert!(vjp(&[(&constant, &v)], &[&x], ConstantOutputs::Reject).await.is_err());
        let zero = vjp_graph(&[(&constant, &v)], &[&x], ConstantOutputs::Allow)
            .await?
            .remove(0);
        close(
            &values(&vjp(&[(&zero, &u)], &[&x], ConstantOutputs::Allow).await?[0]).await?,
            &[0.; 6],
            0.,
        );
        let loss = y.mul(&y).await?.mul(&y).await?.sum(.., false).await?;
        let first = grad_graph(&loss, &[&x]).await?.remove(0);
        let h = hvp_graph(&loss, &[&x], &[&v]).await?.remove(0);
        let third = vjp_graph(&[(&h, &u)], &[&x], ConstantOutputs::Allow).await?.remove(0);
        close(
            &values(&first).await?,
            &(0..6)
                .map(|i| 3. * multiplicity[i] * data[i] * data[i])
                .collect::<Vec<_>>(),
            tolerance(dtype),
        );
        close(
            &values(&h).await?,
            &(0..6)
                .map(|i| 6. * multiplicity[i] * data[i] * direction[i])
                .collect::<Vec<_>>(),
            tolerance(dtype),
        );
        close(
            &values(&third).await?,
            &(0..6)
                .map(|i| 6. * multiplicity[i] * direction[i] * other[i])
                .collect::<Vec<_>>(),
            tolerance(dtype),
        );
        close(
            &values(&vjp(&[(&third, &u)], &[&x], ConstantOutputs::Allow).await?[0]).await?,
            &[0.; 6],
            0.,
        );
        let origin = make(dtype, &[0.; 6], &[3, 2], device).await?.with_grad()?;
        let y = composed(&origin).await?;
        let loss = y.mul(&y).await?.sum(.., false).await?;
        let h = hvp_graph(&loss, &[&origin], &[&origin]).await?.remove(0);
        assert!(h.requires_grad());
        close(&values(&h).await?, &[0.; 6], 0.);
        close(
            &values(&vjp(&[(&h, &u)], &[&origin], ConstantOutputs::Allow).await?[0]).await?,
            &(0..6).map(|i| 2. * multiplicity[i] * other[i]).collect::<Vec<_>>(),
            tolerance(dtype),
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_joint_leaves() -> Result<()> {
    joint_leaves(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn joint_leaves(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let av = [0.5, -1.];
        let bv = [1.5, 0.25, 0.75];
        let ad = [0.25, -0.5];
        let bd = [1., 2., -1.];
        let a = make(dtype, &av, &[2], device).await?.with_grad()?;
        let b = make(dtype, &bv, &[3], device).await?.with_grad()?;
        let da = make(dtype, &ad, &[2], device).await?.with_grad()?;
        let db = make(dtype, &bd, &[3], device).await?.with_grad()?;
        let total = shape::cat(&[&a, &b, &a], 0).await?.sum(.., false).await?;
        let loss = total.mul(&total).await?.mul(&total).await?;
        let s = 2. * av.iter().sum::<f64>() + bv.iter().sum::<f64>();
        let t = 2. * ad.iter().sum::<f64>() + bd.iter().sum::<f64>();
        let g = grad_graph(&loss, &[&a, &b]).await?;
        let h = hvp_graph(&loss, &[&a, &b], &[&da, &db]).await?;
        close(&values(&g[0]).await?, &[6. * s * s; 2], tolerance(dtype));
        close(&values(&g[1]).await?, &[3. * s * s; 3], tolerance(dtype));
        close(&values(&h[0]).await?, &[12. * s * t; 2], tolerance(dtype));
        close(&values(&h[1]).await?, &[6. * s * t; 3], tolerance(dtype));
        let ab = vjp(&[(&g[0], &da)], &[&b], ConstantOutputs::Allow).await?.remove(0);
        let ba = vjp(&[(&g[1], &db)], &[&a], ConstantOutputs::Allow).await?.remove(0);
        close(
            &values(&ab).await?,
            &[12. * s * ad.iter().sum::<f64>(); 3],
            tolerance(dtype),
        );
        close(
            &values(&ba).await?,
            &[12. * s * bd.iter().sum::<f64>(); 2],
            tolerance(dtype),
        );
        close(
            &[dot(&values(&ab).await?, &bd)],
            &[dot(&values(&ba).await?, &ad)],
            tolerance(dtype),
        );
        let history = vjp(&[(&h[0], &da), (&h[1], &db)], &[&da, &db], ConstantOutputs::Allow).await?;
        parity(&history[0], &h[0]).await?;
        parity(&history[1], &h[1]).await?;
        let frozen = b.detach();
        let joined = shape::cat(&[&a, &frozen, &a], 0).await?;
        let gradients = backward(&joined, None, BackwardMode::Recorded).await?;
        close(&values(gradients.get(&a)?.unwrap()).await?, &[2.; 2], 0.);
        assert!(gradients.get(&frozen)?.is_none());

        let av = [0.5, -1., 1.5, 9.];
        let bv = [1., 2., -0.25];
        let ad = [0.25, -0.5, 1., 7.];
        let bd = [1., -0.25, 0.5];
        let a = make(dtype, &av, &[4], device).await?.with_grad()?;
        let b = make(dtype, &bv, &[3], device).await?.with_grad()?;
        let da = make(dtype, &ad, &[4], device).await?.with_grad()?;
        let db = make(dtype, &bd, &[3], device).await?.with_grad()?;
        let ids = Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX], &[4], device).await?;
        let y = b.index_add(&ids, &a, 0).await?;
        let loss = y.mul(&y).await?.mul(&y).await?.sum(.., false).await?;
        let g = grad_graph(&loss, &[&a, &b]).await?;
        let h = hvp_graph(&loss, &[&a, &b], &[&da, &db]).await?;
        let z = [bv[0] + av[1], bv[1], bv[2] + av[0] + av[2]];
        let dz = [bd[0] + ad[1], bd[1], bd[2] + ad[0] + ad[2]];
        let gb = z.map(|z| 3. * z * z);
        let hb = [6. * z[0] * dz[0], 6. * z[1] * dz[1], 6. * z[2] * dz[2]];
        close(&values(&g[0]).await?, &[gb[2], gb[0], gb[2], 0.], tolerance(dtype));
        close(&values(&g[1]).await?, &gb, tolerance(dtype));
        close(&values(&h[0]).await?, &[hb[2], hb[0], hb[2], 0.], tolerance(dtype));
        close(&values(&h[1]).await?, &hb, tolerance(dtype));
        let ab = vjp(&[(&g[0], &da)], &[&b], ConstantOutputs::Allow).await?.remove(0);
        let ba = vjp(&[(&g[1], &db)], &[&a], ConstantOutputs::Allow).await?.remove(0);
        close(
            &values(&ab).await?,
            &[6. * z[0] * ad[1], 0., 6. * z[2] * (ad[0] + ad[2])],
            tolerance(dtype),
        );
        close(
            &values(&ba).await?,
            &[6. * z[2] * bd[2], 6. * z[0] * bd[0], 6. * z[2] * bd[2], 0.],
            tolerance(dtype),
        );
        close(
            &[dot(&values(&ab).await?, &bd)],
            &[dot(&values(&ba).await?, &ad)],
            tolerance(dtype),
        );
        let history = vjp(&[(&h[0], &da), (&h[1], &db)], &[&da, &db], ConstantOutputs::Allow).await?;
        parity(&history[0], &h[0]).await?;
        parity(&history[1], &h[1]).await?;
    }
    Ok(())
}
fn coordinates(mut at: usize, shape: &[usize]) -> Vec<usize> {
    let mut out = vec![0; shape.len()];
    for i in (0..shape.len()).rev() {
        out[i] = at % shape[i];
        at /= shape[i];
    }
    out
}
#[clumsy_compute_macros::test]
async fn cpu_layouts() -> Result<()> {
    layouts(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn layouts(device: &Device, dtypes: &[DType]) -> Result<()> {
    let shape = [2, 3, 4];
    let strides = [1, 8, 2];
    let backing = (0..25).map(|i| i as f64 - 7.).collect::<Vec<_>>();
    let direction = (0..24).map(|i| (i as f64 % 5. - 2.) * 0.25).collect::<Vec<_>>();
    for &dtype in dtypes {
        for axis in 0..3 {
            let x = make(dtype, &backing, &[25], device)
                .await?
                .view(DynLayout::strided(&shape, &strides)?, 1)?
                .with_grad()?;
            let tail = x.narrow(axis, 1, shape[axis] - 1)?;
            let head = x.narrow(axis, 0, 1)?;
            let y = shape::cat(&[&tail, &head, &tail], axis).await?;
            let mut output_shape = shape;
            output_shape[axis] = 2 * shape[axis] - 1;
            let map = (0..y.numel())
                .map(|at| {
                    let mut c = coordinates(at, &output_shape);
                    let p = c[axis];
                    let n = shape[axis] - 1;
                    c[axis] = if p < n {
                        p + 1
                    } else if p == n {
                        0
                    } else {
                        p - n
                    };
                    vec![(c[0] * 3 + c[1]) * 4 + c[2]]
                })
                .collect::<Vec<_>>();
            let logical = (0..24)
                .map(|i| {
                    let c = coordinates(i, &shape);
                    backing[1 + c.iter().zip(strides).map(|(a, b)| a * b).sum::<usize>()]
                })
                .collect::<Vec<_>>();
            close(&values(&y).await?, &project(&map, &logical), 0.);
            let incoming = (0..y.numel()).map(|i| (i as f64 % 7. - 3.) * 0.25).collect::<Vec<_>>();
            let mut storage = vec![99.; 2 * y.numel() + 1];
            for (i, &v) in incoming.iter().enumerate() {
                storage[1 + 2 * i] = v;
            }
            let seed_strides = DynLayout::contiguous(&output_shape)?
                .strides()
                .map(|s| 2 * s)
                .collect::<Vec<_>>();
            let seed = make(dtype, &storage, &[storage.len()], device)
                .await?
                .view(DynLayout::strided(&output_shape, &seed_strides)?, 1)?
                .with_grad()?;
            let v = make(dtype, &direction, &shape, device).await?.with_grad()?;
            let first = backward(&y, Some(&seed), BackwardMode::Recorded)
                .await?
                .get(&x)?
                .unwrap()
                .clone();
            metadata(&first, &x);
            parity(
                &first,
                backward(&y, Some(&seed), BackwardMode::Detached)
                    .await?
                    .get(&x)?
                    .unwrap(),
            )
            .await?;
            close(&values(&first).await?, &transpose(&map, &incoming, 24), 0.);
            let ds = vjp_graph(&[(&first, &v)], &[&seed], ConstantOutputs::Allow)
                .await?
                .remove(0);
            metadata(&ds, &seed);
            close(&values(&ds).await?, &project(&map, &direction), 0.);
            close(
                &values(
                    &vjp(
                        &[(&ds, &creation::ones_like(&seed).await?)],
                        &[&v],
                        ConstantOutputs::Allow,
                    )
                    .await?[0],
                )
                .await?,
                &transpose(&map, &vec![1.; y.numel()], 24),
                0.,
            );
        }
        let root = make(dtype, &[0.5, -1., 1.5, 2., -0.25, 0.75], &[3, 2], device)
            .await?
            .with_grad()?;
        let x = root.permute(&[1, 0])?;
        let y = shape::cat(&[&x.narrow(1, 1, 2)?, &x.narrow(1, 0, 1)?], 1).await?;
        let incoming = [1., 2., 3., 4., 5., 6.];
        let direction = [0.5, -1., 0.25, 0.75, -0.5, 2.];
        let seed_root = make(dtype, &incoming, &[3, 2], device).await?.with_grad()?;
        let seed = seed_root.permute(&[1, 0])?;
        let v = make(dtype, &direction, &[3, 2], device).await?.with_grad()?;
        let first = backward(&y, Some(&seed), BackwardMode::Recorded)
            .await?
            .get(&root)?
            .unwrap()
            .clone();
        let mut expected = [0.; 6];
        let mut expected_seed = [0.; 6];
        for r in 0..2 {
            for c in 0..3 {
                let input = [1, 2, 0][c] * 2 + r;
                expected[input] = incoming[c * 2 + r];
                expected_seed[c * 2 + r] = direction[input];
            }
        }
        close(&values(&first).await?, &expected, 0.);
        let ds = vjp(&[(&first, &v)], &[&seed_root], ConstantOutputs::Allow)
            .await?
            .remove(0);
        close(&values(&ds).await?, &expected_seed, 0.);
        let a = make(dtype, &[0.5, -1.], &[1, 2], device).await?.with_grad()?;
        let v = make(dtype, &[0.25, 0.75], &[1, 2], device).await?.with_grad()?;
        let slice = a.broadcast_as(&[3, 2])?.narrow(0, 1, 2)?;
        let y = shape::cat(&[&slice, &slice], 0).await?;
        let loss = y.mul(&y).await?.sum(.., false).await?;
        let g = grad_graph(&loss, &[&a]).await?.remove(0);
        let h = hvp_graph(&loss, &[&a], &[&v]).await?.remove(0);
        close(&values(&g).await?, &[4., -8.], 0.);
        close(&values(&h).await?, &[2., 6.], 0.);
        close(
            &values(&vjp(&[(&h, &creation::ones_like(&a).await?)], &[&v], ConstantOutputs::Allow).await?[0]).await?,
            &[8.; 2],
            0.,
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_index_contract() -> Result<()> {
    index_contract(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn index_contract(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for idtype in [DType::U8, DType::U16, DType::U32, DType::I64] {
            let max = match idtype {
                DType::U8 => u8::MAX as i64,
                DType::U16 => u16::MAX as i64,
                DType::U32 => u32::MAX as i64,
                _ => i64::MAX,
            };
            let ids = index_values(idtype, &[99i64, 2, 99, 0, 99, 2, 99, max, 99], &[9], device)
                .await?
                .view(DynLayout::strided(&[4], &[2])?, 1)?;
            let x = make(dtype, &[1., 2., 3., 4., 5., 6.], &[3, 2], device)
                .await?
                .with_grad()?;
            let seed = make(
                dtype,
                &[1., 2., 3., 4., 5., 6., f64::NAN, f64::INFINITY],
                &[4, 2],
                device,
            )
            .await?
            .with_grad()?;
            let y = x.index_select(&ids, 0).await?;
            let first = backward(&y, Some(&seed), BackwardMode::Recorded)
                .await?
                .get(&x)?
                .unwrap()
                .clone();
            parity(
                &first,
                backward(&y, Some(&seed), BackwardMode::Detached)
                    .await?
                    .get(&x)?
                    .unwrap(),
            )
            .await?;
            close(&values(&first).await?, &[3., 4., 0., 0., 6., 8.], 0.);
            let v = make(dtype, &[0.5, -1., 2., 3., -0.25, 0.75], &[3, 2], device)
                .await?
                .with_grad()?;
            let ds = vjp_graph(&[(&first, &v)], &[&seed], ConstantOutputs::Allow)
                .await?
                .remove(0);
            close(&values(&ds).await?, &[-0.25, 0.75, 0.5, -1., -0.25, 0.75, 0., 0.], 0.);
            for value in &values(&ds).await?[6..] {
                assert_eq!(value.to_bits(), 0, "sentinel +0");
            }
            let source = make(
                dtype,
                &[1., 2., 3., 4., 5., 6., f64::NAN, f64::INFINITY],
                &[4, 2],
                device,
            )
            .await?
            .with_grad()?;
            let added = x.index_add(&ids, &source, 0).await?;
            close(&values(&added).await?, &[4., 6., 3., 4., 11., 14.], 0.);
            let seed = make(
                dtype,
                &[f64::NAN, f64::INFINITY, 0., -0., f64::NEG_INFINITY, -0.],
                &[3, 2],
                device,
            )
            .await?
            .with_grad()?;
            let graph = backward(&added, Some(&seed), BackwardMode::Recorded).await?;
            let terminal = backward(&added, Some(&seed), BackwardMode::Detached).await?;
            parity(graph.get(&source)?.unwrap(), terminal.get(&source)?.unwrap()).await?;
            parity(graph.get(&x)?.unwrap(), &seed).await?;
            for value in &values(graph.get(&source)?.unwrap()).await?[6..] {
                assert_eq!(value.to_bits(), 0, "sentinel +0");
            }
            let empty = make(dtype, &[], &[0, 2], device).await?.with_grad()?;
            let sentinels = index_values(idtype, &[max, max], &[2], device).await?;
            let out = empty.index_select(&sentinels, 0).await?;
            close(&values(&out).await?, &[0.; 4], 0.);
            let seed = make(dtype, &[f64::NAN; 4], &[2, 2], device).await?.with_grad()?;
            let g = backward(&out, Some(&seed), BackwardMode::Recorded)
                .await?
                .get(&empty)?
                .unwrap()
                .clone();
            assert_eq!(g.numel(), 0);
            close(
                &values(
                    &vjp(
                        &[(&g, &creation::ones_like(&g).await?)],
                        &[&seed],
                        ConstantOutputs::Allow,
                    )
                    .await?[0],
                )
                .await?,
                &[0.; 4],
                0.,
            );
        }
        // Rounded cancellation exposes the source-axis accumulation order.
        let large = if dtype == DType::F32 {
            2f64.powi(30)
        } else {
            2f64.powi(60)
        };
        let x = make(dtype, &[2.], &[1], device).await?.with_grad()?;
        let ids = Tensor::from_slice_on(&[0u32; 4], &[4], device).await?;
        let seed = make(dtype, &[large, 1., -large, 3.], &[4], device).await?.with_grad()?;
        let y = x.index_select(&ids, 0).await?;
        let graph = backward(&y, Some(&seed), BackwardMode::Recorded)
            .await?
            .get(&x)?
            .unwrap()
            .clone();
        parity(
            &graph,
            backward(&y, Some(&seed), BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap(),
        )
        .await?;
        close(&values(&graph).await?, &[3.], 0.);
        close(
            &values(
                &make(dtype, &[0.], &[1], device)
                    .await?
                    .index_add(&ids, &seed, 0)
                    .await?,
            )
            .await?,
            &[3.],
            0.,
        );
        let negative_zero = make(dtype, &[-0.], &[1], device).await?.with_grad()?;
        let source = make(dtype, &[1.], &[1], device).await?.with_grad()?;
        let y = x
            .index_add(&Tensor::from_slice_on(&[0u32], &[1], device).await?, &source, 0)
            .await?;
        parity(
            backward(&y, Some(&negative_zero), BackwardMode::Recorded)
                .await?
                .get(&source)?
                .unwrap(),
            &negative_zero,
        )
        .await?;
    }
    Ok(())
}
fn invalid_index(error: anyhow::Error) {
    assert!(format!("{error:#}").contains("negative or outside"), "{error:#}");
}
#[clumsy_compute_macros::test]
async fn cpu_saved_mapping_validation() -> Result<()> {
    saved_mapping_validation(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn saved_mapping_validation(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let x = make(dtype, &[1., 2., 3., 4., 5., 6.], &[3, 2], device)
            .await?
            .with_grad()?;
        let seed = make(dtype, &[1.; 6], &[3, 2], device).await?.with_grad()?;
        let mut ids = TensorMut::from_slice_on(&[2u32, 0, 2], &[3], device).await?;
        let y = x.index_select(ids.as_tensor(), 0).await?;
        ids.fill(99u32).await?;
        invalid_index(backward(&y, Some(&seed), BackwardMode::Recorded).await.unwrap_err());
        let mut ids = TensorMut::from_slice_on(&[2u32, 0, 2], &[3], device).await?;
        let y = x.index_add(ids.as_tensor(), &x.detach(), 0).await?;
        ids.fill(99u32).await?;
        invalid_index(backward(&y, Some(&seed), BackwardMode::Recorded).await.unwrap_err());
        let mut ids = TensorMut::from_slice_on(&[2u32, 0, 2], &[3], device).await?;
        let y = x.index_select(ids.as_tensor(), 0).await?;
        let g = backward(&y, Some(&seed), BackwardMode::Recorded)
            .await?
            .get(&x)?
            .unwrap()
            .clone();
        ids.fill(99u32).await?;
        invalid_index(
            vjp(
                &[(&g, &creation::ones_like(&x).await?)],
                &[&seed],
                ConstantOutputs::Allow,
            )
            .await
            .unwrap_err(),
        );
        let mut rows = vec![2, 0, 2];
        let y = shape::gather_rows(&x, &rows).await?;
        rows.fill(99);
        let g = backward(&y, Some(&seed), BackwardMode::Recorded)
            .await?
            .get(&x)?
            .unwrap()
            .clone();
        close(&values(&g).await?, &[1., 1., 0., 0., 2., 2.], 0.);
        close(
            &values(&vjp(&[(&g, &x)], &[&seed], ConstantOutputs::Allow).await?[0]).await?,
            &[5., 6., 1., 2., 5., 6.],
            0.,
        );
    }
    Ok(())
}
async fn zero_continuation(x: &Tensor, y: &Tensor) -> Result<()> {
    let first = grad_graph(&y.sum(.., false).await?, &[x]).await?.remove(0);
    let second = vjp_graph(
        &[(&first, &creation::ones_like(&first).await?)],
        &[x],
        ConstantOutputs::Allow,
    )
    .await?
    .remove(0);
    let third = vjp(
        &[(&second, &creation::ones_like(&second).await?)],
        &[x],
        ConstantOutputs::Allow,
    )
    .await?
    .remove(0);
    for value in [first, second, third] {
        metadata(&value, x);
        close(&values(&value).await?, &vec![0.; x.numel()], 0.);
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_empty_continuation() -> Result<()> {
    empty_continuation(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn empty_continuation(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let x = make(dtype, &[1., 2., 3., 4., 5., 6.], &[3, 2], device)
            .await?
            .with_grad()?;
        let empty = x.narrow(0, 3, 0)?;
        for y in [
            empty.clone(),
            shape::gather_rows(&x, &[]).await?,
            shape::cat(&[&empty, &empty], 0).await?,
        ] {
            zero_continuation(&x, &y).await?;
        }
        for shape in [[3, 0], [0, 2]] {
            let x = make(dtype, &[], &shape, device).await?.with_grad()?;
            let rows = if shape[0] == 0 { vec![] } else { vec![2, 0, 2] };
            for y in [
                x.narrow(0, 0, 0)?,
                shape::gather_rows(&x, &rows).await?,
                shape::cat(&[&x, &x], 0).await?,
            ] {
                zero_continuation(&x, &y).await?;
            }
            assert!(shape::gather_rows(&x, &[shape[0]]).await.is_err());
            assert!(x.narrow(0, shape[0], 1).is_err());
        }
        let a = make(dtype, &[1., 2.], &[1, 2], device).await?.with_grad()?;
        let e = make(dtype, &[], &[0, 2], device).await?.with_grad()?;
        let b = make(dtype, &[3., 4.], &[1, 2], device).await?.with_grad()?;
        let y = shape::cat(&[&a, &e, &b], 0).await?;
        let loss = y.mul(&y).await?.sum(.., false).await?;
        let g = grad_graph(&loss, &[&a, &e, &b]).await?;
        close(&values(&g[0]).await?, &[2., 4.], 0.);
        metadata(&g[1], &e);
        assert_eq!(g[1].numel(), 0);
        close(&values(&g[2]).await?, &[6., 8.], 0.);
        let h = hvp_graph(
            &loss,
            &[&a, &e, &b],
            &[
                &creation::ones_like(&a).await?,
                &creation::ones_like(&e).await?,
                &creation::ones_like(&b).await?,
            ],
        )
        .await?;
        close(&values(&h[0]).await?, &[2.; 2], 0.);
        assert_eq!(h[1].numel(), 0);
        close(&values(&h[2]).await?, &[2.; 2], 0.);
        let ids = Tensor::from_slice_on::<u32>(&[], &[0], device).await?;
        let y = a.index_add(&ids, &e, 0).await?;
        let seed = creation::ones_like(&a).await?.with_grad()?;
        let g = backward(&y, Some(&seed), BackwardMode::Recorded).await?;
        parity(g.get(&a)?.unwrap(), &seed).await?;
        metadata(g.get(&e)?.unwrap(), &e);
        close(
            &values(
                &vjp(
                    &[(g.get(&a)?.unwrap(), &creation::ones_like(&a).await?)],
                    &[&seed],
                    ConstantOutputs::Allow,
                )
                .await?[0],
            )
            .await?,
            &[1.; 2],
            0.,
        );
    }
    Ok(())
}
fn unsupported_seed(error: anyhow::Error) {
    assert!(
        error.chain().any(|cause| matches!(
            cause.downcast_ref::<clumsy_tensor::TensorError>(),
            Some(clumsy_tensor::TensorError::UnsupportedGradient { .. })
        )),
        "{error:#}"
    );
}
#[clumsy_compute_macros::test]
async fn cpu_admission_boundaries() -> Result<()> {
    let device = &Device::Cpu;
    for dtype in [DType::F32, DType::F64] {
        let other = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
        let mixed = make(dtype, &[1., 2., 3., 4., 5., 6.], &[3, 2], device)
            .await?
            .with_grad_dtype(other)?;
        let x = mixed.detach().with_grad()?;
        for kind in 0..3 {
            let y = mapped(kind, &mixed).await?;
            let terminal = backward(&y, None, BackwardMode::Detached)
                .await?
                .get(&mixed)?
                .unwrap()
                .clone();
            assert_eq!(terminal.dtype(), other);
            close(
                &values(&terminal).await?,
                &transpose(&mapping(kind), &vec![1.; y.numel()], 6),
                0.,
            );
            assert!(backward(&y, None, BackwardMode::Recorded).await.is_err());
            let y = mapped(kind, &x).await?;
            let dims = y.layout().dims().collect::<Vec<_>>();
            let seed = make(dtype, &vec![0.5; y.numel()], &dims, device)
                .await?
                .with_grad_dtype(other)?;
            parity(
                backward(&y, Some(&seed), BackwardMode::Detached)
                    .await?
                    .get(&x)?
                    .unwrap(),
                backward(&y, Some(&seed.detach()), BackwardMode::Detached)
                    .await?
                    .get(&x)?
                    .unwrap(),
            )
            .await?;
            unsupported_seed(
                clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await })
                    .await
                    .unwrap_err(),
            );
        }
        let empty = x.narrow(0, 3, 0)?;
        for y in [
            empty.clone(),
            shape::gather_rows(&x, &[]).await?,
            shape::cat(&[&empty, &empty], 0).await?,
        ] {
            let seed = make(dtype, &[], &y.layout().dims().collect::<Vec<_>>(), device)
                .await?
                .with_grad_dtype(other)?;
            unsupported_seed(
                clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await })
                    .await
                    .unwrap_err(),
            );
        }
        for kind in 3..5 {
            assert!(mapped(kind, &mixed).await.is_err());
            let y = mapped(kind, &x).await?;
            let seed = make(
                dtype,
                &vec![1.; y.numel()],
                &y.layout().dims().collect::<Vec<_>>(),
                device,
            )
            .await?
            .with_grad_dtype(other)?;
            backward(&y, Some(&seed), BackwardMode::Detached).await?;
            unsupported_seed(
                clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await })
                    .await
                    .unwrap_err(),
            );
        }
        let ids = Tensor::from_slice(&[2u32, 0, 2], &[3])?;
        let y = x.index_add(&ids, &x.detach(), 0).await?;
        let seed = x.detach().with_grad_dtype(other)?;
        unsupported_seed(
            clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await })
                .await
                .unwrap_err(),
        );
        assert!(shape::cat(&[&x, &mixed], 0).await.is_err());
        assert!(x.view(x.layout().clone(), x.start_offset()).is_err());
        let matrix = Tensor::from_slice(&[2u32, 0, 2, 0, 2, 0], &[3, 2])?;
        for y in [
            x.gather(&matrix, 0).await?,
            x.scatter(&matrix, &x, 0).await?,
            x.scatter_add(&matrix, &x, 0).await?,
        ] {
            parity(
                backward(&y, None, BackwardMode::Recorded).await?.get(&x)?.unwrap(),
                backward(&y, None, BackwardMode::Detached).await?.get(&x)?.unwrap(),
            )
            .await?;
        }
        let mut target = TensorMut::from_slice(&[0f32; 6], &[3, 2])?.with_grad()?;
        assert!(
            target
                .set_rows(&[0], &target.as_tensor().narrow(0, 0, 1)?)
                .await
                .is_err()
        );
    }
    for dtype in [DType::F16, DType::BF16] {
        let x = make(DType::F32, &[1., 2., 3., 4., 5., 6.], &[3, 2], device)
            .await?
            .to_dtype(dtype)
            .await?
            .with_grad()?;
        for kind in 0..3 {
            let y = mapped(kind, &x).await?;
            let g = backward(&y, None, BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap()
                .clone();
            assert_eq!(g.dtype(), DType::F32);
            close(
                &values(&g).await?,
                &transpose(&mapping(kind), &vec![1.; y.numel()], 6),
                0.,
            );
            assert!(backward(&y, None, BackwardMode::Recorded).await.is_err());
        }
    }
    Ok(())
}
