//! Fixed-index graph maps, including partial gather domains and last-writer scatter.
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
use clumsy_tensor::operation::creation;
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
        let x = make(dtype, &[1., 2., 3., 4., 5., 6.], &[2, 3], device)
            .await?
            .with_grad()?;
        let ids = Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX], &[1, 4], device).await?;
        let source = make(dtype, &[1., 2., 3., 4., 5., 6., 7., 8.], &[2, 4], device)
            .await?
            .with_grad()?;
        let updates = Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX, 1, 1, u32::MAX, 0], &[2, 4], device).await?;
        for (name, y) in [
            ("gather", x.gather(&ids, 1).await?),
            ("scatter", x.scatter(&updates, &source, 1).await?),
            ("scatter_add", x.scatter_add(&updates, &source, 1).await?),
        ] {
            if let Err(error) = backward(&y, None, BackwardMode::Recorded).await {
                missing.push(format!("{dtype:?} {name}: {error:#}"));
            }
        }
    }
    assert!(missing.is_empty(), "missing graph rules: {missing:#?}");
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
fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tolerance * b.abs().max(1.), "element {i}: {a} != {b}");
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
fn metadata(value: &Tensor, reference: &Tensor) {
    assert_eq!(value.dtype(), reference.dtype());
    assert!(value.layout().dims().eq(reference.layout().dims()));
    assert!(value.device().same_device(&reference.device()));
}
async fn parity(actual: &Tensor, expected: &Tensor) -> Result<()> {
    metadata(actual, expected);
    exact(&values(actual).await?, &values(expected).await?);
    Ok(())
}
fn tolerance(dtype: DType) -> f64 {
    if dtype == DType::F32 { 3e-5 } else { 2e-12 }
}
async fn flat(inputs: &[Tensor]) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    for input in inputs {
        out.extend(values(input).await?);
    }
    Ok(out)
}
async fn pieces(data: &[f64], inputs: &[Tensor], tracked: bool) -> Result<Vec<Tensor>> {
    let mut at = 0;
    let mut out = Vec::new();
    for input in inputs {
        let value = make(
            input.dtype(),
            &data[at..at + input.numel()],
            &input.layout().dims().collect::<Vec<_>>(),
            &input.device().to_owned(),
        )
        .await?;
        out.push(if tracked { value.with_grad()? } else { value });
        at += input.numel();
    }
    assert_eq!(at, data.len());
    Ok(out)
}
// Independent sparse logical maps; update inputs are [source, base].
async fn fixture(kind: usize, dtype: DType, device: &Device) -> Result<(Vec<Tensor>, Tensor, Vec<Vec<usize>>)> {
    if kind == 0 {
        let x = make(dtype, &[0.5, -1., 1.5, 2., -0.25, 0.75], &[2, 3], device)
            .await?
            .with_grad()?;
        let y = x
            .gather(
                &Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX], &[1, 4], device).await?,
                1,
            )
            .await?;
        return Ok((vec![x], y, vec![vec![2], vec![0], vec![2], vec![]]));
    }
    let source = make(dtype, &[0.5, -1., 1.5, 2., -0.25, 0.75, 4., 1.25], &[2, 4], device)
        .await?
        .with_grad()?;
    let base = make(dtype, &[0.25, -0.5, 1., -1.5, 2., 2.5], &[2, 3], device)
        .await?
        .with_grad()?;
    let ids = Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX, 1, 1, u32::MAX, 0], &[2, 4], device).await?;
    let (y, map) = if kind == 1 {
        (
            base.scatter(&ids, &source, 1).await?,
            vec![vec![1], vec![9], vec![2], vec![7], vec![5], vec![13]],
        )
    } else {
        (
            base.scatter_add(&ids, &source, 1).await?,
            vec![
                vec![8, 1],
                vec![9],
                vec![10, 0, 2],
                vec![11, 7],
                vec![12, 4, 5],
                vec![13],
            ],
        )
    };
    Ok((vec![source, base], y, map))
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
#[clumsy_compute_macros::test]
async fn cpu_seed_history() -> Result<()> {
    seed_history(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn seed_history(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for kind in 0..3 {
            let (inputs, y, map) = fixture(kind, dtype, device).await?;
            let refs = inputs.iter().collect::<Vec<_>>();
            let data = flat(&inputs).await?;
            close(&values(&y).await?, &project(&map, &data), 0.);
            let vd = (0..data.len()).map(|i| (i as f64 % 7. - 3.) * 0.25).collect::<Vec<_>>();
            let v = pieces(&vd, &inputs, true).await?;
            let vr = v.iter().collect::<Vec<_>>();
            let shape = y.layout().dims().collect::<Vec<_>>();
            for payload in [0.75, 0., f64::NAN, f64::INFINITY] {
                let seed = make(dtype, &vec![payload; y.numel()], &shape, device)
                    .await?
                    .with_grad()?;
                let first =
                    clumsy_tensor::no_grad(async { vjp_graph(&[(&y, &seed)], &refs, ConstantOutputs::Reject).await })
                        .await?;
                let terminal = backward(&y, Some(&seed), BackwardMode::Detached).await?;
                for (g, input) in first.iter().zip(&inputs) {
                    assert!(g.requires_grad());
                    parity(g, terminal.get(input)?.unwrap()).await?;
                }
                let roots = first.iter().zip(&v).collect::<Vec<_>>();
                let next = vjp_graph(&roots, &[&seed], ConstantOutputs::Allow).await?.remove(0);
                close(&values(&next).await?, &project(&map, &vd), 0.);
                assert!(next.requires_grad());
                close(
                    &flat(&vjp(&roots, &refs, ConstantOutputs::Allow).await?).await?,
                    &vec![0.; data.len()],
                    0.,
                );
                let incoming = (0..y.numel()).map(|i| (i as f64 - 2.) * 0.5).collect::<Vec<_>>();
                let u = make(dtype, &incoming, &shape, device).await?;
                let again = vjp(&[(&next, &u)], &vr, ConstantOutputs::Allow).await?;
                close(&flat(&again).await?, &transpose(&map, &incoming, data.len()), 0.);
            }
            let linear = y.sum(.., false).await?;
            let constant = grad_graph(&linear, &refs).await?;
            assert!(constant.iter().all(|g| !g.requires_grad()));
            let roots = constant.iter().zip(&v).collect::<Vec<_>>();
            assert!(vjp_graph(&roots, &refs, ConstantOutputs::Reject).await.is_err());
            close(
                &flat(&vjp_graph(&roots, &refs, ConstantOutputs::Allow).await?).await?,
                &vec![0.; data.len()],
                0.,
            );
            close(
                &flat(&hvp_graph(&linear, &refs, &vr).await?).await?,
                &vec![0.; data.len()],
                0.,
            );
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_dependent_seeds() -> Result<()> {
    dependent_seeds(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn dependent_seeds(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for kind in 0..3 {
            let (inputs, y, map) = fixture(kind, dtype, device).await?;
            let refs = inputs.iter().collect::<Vec<_>>();
            let data = flat(&inputs).await?;
            let vd = (0..data.len()).map(|i| (i as f64 % 5. - 2.) * 0.25).collect::<Vec<_>>();
            let ud = (0..data.len()).map(|i| (i as f64 % 3. - 1.) * 0.5).collect::<Vec<_>>();
            let v = pieces(&vd, &inputs, true).await?;
            let u = pieces(&ud, &inputs, true).await?;
            let py = project(&map, &data);
            let pv = project(&map, &vd);
            let pu = project(&map, &ud);
            let first = vjp_graph(&[(&y, &y.mul(&y).await?)], &refs, ConstantOutputs::Reject).await?;
            close(
                &flat(&first).await?,
                &transpose(&map, &py.iter().map(|a| a * a).collect::<Vec<_>>(), data.len()),
                tolerance(dtype),
            );
            let second = vjp_graph(&first.iter().zip(&v).collect::<Vec<_>>(), &refs, ConstantOutputs::Allow).await?;
            close(
                &flat(&second).await?,
                &transpose(
                    &map,
                    &py.iter().zip(&pv).map(|(a, b)| 2. * a * b).collect::<Vec<_>>(),
                    data.len(),
                ),
                tolerance(dtype),
            );
            let third = vjp_graph(
                &second.iter().zip(&u).collect::<Vec<_>>(),
                &refs,
                ConstantOutputs::Allow,
            )
            .await?;
            close(
                &flat(&third).await?,
                &transpose(
                    &map,
                    &pv.iter().zip(&pu).map(|(a, b)| 2. * a * b).collect::<Vec<_>>(),
                    data.len(),
                ),
                tolerance(dtype),
            );
            let fourth = vjp(&third.iter().zip(&v).collect::<Vec<_>>(), &refs, ConstantOutputs::Allow).await?;
            close(&flat(&fourth).await?, &vec![0.; data.len()], 0.);
            // A direction depending on the input is held fixed for HVP, then its
            // history participates in the following reverse request.
            let sum = y.sum(.., false).await?;
            let loss = sum.mul(&sum).await?.mul(&sum).await?;
            let mut directions = Vec::with_capacity(inputs.len());
            for x in &inputs {
                directions.push(x.mul(x).await?);
            }
            let h = hvp_graph(&loss, &refs, &directions.iter().collect::<Vec<_>>()).await?;
            let weights = transpose(&map, &vec![1.; y.numel()], data.len());
            let s = py.iter().sum::<f64>();
            let t = weights.iter().zip(&data).map(|(w, x)| w * x * x).sum::<f64>();
            let q = weights.iter().zip(&vd).map(|(w, v)| w * v).sum::<f64>();
            close(
                &flat(&h).await?,
                &weights.iter().map(|w| 6. * s * t * w).collect::<Vec<_>>(),
                tolerance(dtype),
            );
            let next = vjp(&h.iter().zip(&v).collect::<Vec<_>>(), &refs, ConstantOutputs::Allow).await?;
            close(
                &flat(&next).await?,
                &weights
                    .iter()
                    .zip(&data)
                    .map(|(w, x)| 6. * q * w * (t + 2. * s * x))
                    .collect::<Vec<_>>(),
                tolerance(dtype),
            );
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_joint_hessians() -> Result<()> {
    joint_hessians(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn joint_hessians(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for add in [false, true] {
            let source = make(dtype, &[2., 3., 4., 9.], &[4], device).await?.with_grad()?;
            let base = make(dtype, &[0.5, 1., 1.5], &[3], device).await?.with_grad()?;
            let ids = Tensor::from_slice_on(&[2u32, 0, 2, u32::MAX], &[4], device).await?;
            let y = if add {
                base.scatter_add(&ids, &source, 0).await?
            } else {
                base.scatter(&ids, &source, 0).await?
            };
            let sum = y.sum(.., false).await?;
            let loss = sum.mul(&sum).await?.mul(&sum).await?;
            let inputs = [&source, &base];
            let vs = make(dtype, &[0.25, -0.5, 1., 7.], &[4], device).await?.with_grad()?;
            let vb = make(dtype, &[1., -0.25, 0.5], &[3], device).await?.with_grad()?;
            let us = make(dtype, &[1., 2., 3., 4.], &[4], device).await?;
            let ub = make(dtype, &[5., 6., 7.], &[3], device).await?;
            let weights = if add {
                [1., 1., 1., 0., 1., 1., 1.]
            } else {
                [0., 1., 1., 0., 0., 1., 0.]
            };
            let factors = if add {
                [432., 144., 288., 1728.]
            } else {
                [192., 12., 16.5, 528.]
            };
            let g = grad_graph(&loss, &inputs).await?;
            let h = hvp_graph(&loss, &inputs, &[&vs, &vb]).await?;
            let third = vjp_graph(&[(&h[0], &us), (&h[1], &ub)], &inputs, ConstantOutputs::Allow).await?;
            let history = vjp(&[(&h[0], &us), (&h[1], &ub)], &[&vs, &vb], ConstantOutputs::Allow).await?;
            for (actual, factor) in [&g, &h, &third, &history].into_iter().zip(factors) {
                close(&flat(actual).await?, &weights.map(|w| w * factor), tolerance(dtype));
            }
            let ab = vjp(&[(&g[0], &vs)], &[&base], ConstantOutputs::Allow).await?.remove(0);
            let ba = vjp(&[(&g[1], &vb)], &[&source], ConstantOutputs::Allow)
                .await?
                .remove(0);
            let (af, bf) = if add { (54., 90.) } else { (24., -12.) };
            close(
                &values(&ab).await?,
                &weights[4..].iter().map(|w| w * af).collect::<Vec<_>>(),
                tolerance(dtype),
            );
            close(
                &values(&ba).await?,
                &weights[..4].iter().map(|w| w * bf).collect::<Vec<_>>(),
                tolerance(dtype),
            );
            let left = values(&ab)
                .await?
                .iter()
                .zip(values(&vb).await?)
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let right = values(&ba)
                .await?
                .iter()
                .zip(values(&vs).await?)
                .map(|(a, b)| a * b)
                .sum::<f64>();
            close(&[left], &[right], tolerance(dtype));
            let fourth = vjp(&[(&third[0], &us), (&third[1], &ub)], &inputs, ConstantOutputs::Allow).await?;
            close(&flat(&fourth).await?, &[0.; 7], 0.);
            let same = make(dtype, &[1., 2., 3.], &[3], device).await?.with_grad()?;
            let ids = Tensor::from_slice_on(&[2u32, 0, 2], &[3], device).await?;
            let y = if add {
                same.scatter_add(&ids, &same, 0).await?
            } else {
                same.scatter(&ids, &same, 0).await?
            };
            let g = backward(&y, None, BackwardMode::Recorded)
                .await?
                .get(&same)?
                .unwrap()
                .clone();
            close(&values(&g).await?, &if add { [2., 2., 2.] } else { [0., 2., 1.] }, 0.);
            println!("FIXED_INDEX_JOINT {dtype:?} add={add}: factors {factors:?}, cross {left}");
        }
    }
    Ok(())
}
async fn strided(dtype: DType, data: &[f64], shape: &[usize], device: &Device) -> Result<Tensor> {
    let mut backing = vec![99.; data.len() * 2 + 1];
    for (i, &v) in data.iter().enumerate() {
        backing[1 + 2 * i] = v;
    }
    let strides = DynLayout::contiguous(shape)?
        .strides()
        .map(|s| s * 2)
        .collect::<Vec<_>>();
    make(dtype, &backing, &[backing.len()], device)
        .await?
        .view(DynLayout::strided(shape, &strides)?, 1)
}
async fn ids_strided(data: &[u32], shape: &[usize], device: &Device) -> Result<Tensor> {
    let mut backing = vec![99; data.len() * 3 + 1];
    for (i, &v) in data.iter().enumerate() {
        backing[1 + 3 * i] = v;
    }
    let strides = DynLayout::contiguous(shape)?
        .strides()
        .map(|s| s * 3)
        .collect::<Vec<_>>();
    Tensor::from_slice_on(&backing, &[backing.len()], device)
        .await?
        .view(DynLayout::strided(shape, &strides)?, 1)
}
#[clumsy_compute_macros::test]
async fn cpu_layouts_and_partial_domains() -> Result<()> {
    layouts(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn layouts(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let data = (0..24).map(|i| i as f64 - 5.).collect::<Vec<_>>();
        let x = strided(dtype, &data, &[2, 3, 4], device).await?.with_grad()?;
        let ids = ids_strided(&[2, 0, 1, 2, 2, u32::MAX, 0, 1], &[1, 4, 2], device).await?;
        let y = x.gather(&ids, 1).await?;
        let offsets = [Some(8), Some(1), Some(4), Some(9), Some(8), None, Some(0), Some(5)];
        close(&values(&y).await?, &offsets.map(|p| p.map_or(0., |i| data[i])), 0.);
        let seed = strided(dtype, &[1., 2., 3., 4., 5., f64::NAN, 7., 8.], &[1, 4, 2], device)
            .await?
            .with_grad()?;
        let g = backward(&y, Some(&seed), BackwardMode::Recorded)
            .await?
            .get(&x)?
            .unwrap()
            .clone();
        let mut expected = [0.; 24];
        for (i, slot) in offsets.into_iter().enumerate() {
            if let Some(p) = slot {
                expected[p] += (i + 1) as f64;
            }
        }
        exact(&values(&g).await?, &expected);
        parity(
            &g,
            backward(&y, Some(&seed), BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap(),
        )
        .await?;
        let v = strided(dtype, &data, &[2, 3, 4], device).await?.with_grad()?;
        let next = vjp_graph(&[(&g, &v)], &[&seed], ConstantOutputs::Allow)
            .await?
            .remove(0);
        parity(&next, &y.detach()).await?;
        let again = vjp(&[(&next, &seed)], &[&v], ConstantOutputs::Allow).await?.remove(0);
        exact(&values(&again).await?, &expected);
        for axis in 0..3 {
            let order = match axis {
                0 => [1, 0, 2],
                1 => [0, 1, 2],
                _ => [0, 2, 1],
            };
            let xp = x.permute(&order)?;
            let ip = ids.permute(&order)?;
            let sp = seed.permute(&order)?;
            let yp = xp.gather(&ip, axis).await?;
            let graph = backward(&yp, Some(&sp), BackwardMode::Recorded)
                .await?
                .get(&x)?
                .unwrap()
                .clone();
            exact(&values(&graph).await?, &expected);
        }
        let scalar = make(dtype, &[2.], &[1, 1], device).await?.with_grad()?;
        let x = scalar.broadcast_as(&[2, 3])?;
        let seed_scalar = make(dtype, &[0.5], &[1, 1], device).await?.with_grad()?;
        let ids = Tensor::from_slice_on(&[1u32], &[1, 1], device)
            .await?
            .broadcast_as(&[1, 4])?;
        let y = x.gather(&ids, 1).await?;
        let seed = seed_scalar.broadcast_as(&[1, 4])?;
        let g = backward(&y, Some(&seed), BackwardMode::Recorded)
            .await?
            .get(&scalar)?
            .unwrap()
            .clone();
        close(&values(&g).await?, &[2.], 0.);
        close(
            &values(
                &vjp(
                    &[(&g, &creation::ones_like(&scalar).await?)],
                    &[&seed_scalar],
                    ConstantOutputs::Allow,
                )
                .await?[0],
            )
            .await?,
            &[4.],
            0.,
        );
        let source = strided(dtype, &[1., 2., 3., 4., 5., 6., 7., 8.], &[2, 4], device)
            .await?
            .with_grad()?;
        let base = strided(dtype, &[1., 2., 3., 4., 5., 6.], &[2, 3], device)
            .await?
            .with_grad()?;
        let ids = ids_strided(&[2, 0, 2, u32::MAX, 1, 1, u32::MAX, 0], &[2, 4], device).await?;
        for add in [false, true] {
            for axis in [0, 1] {
                let (b, s, i) = if axis == 1 {
                    (base.clone(), source.clone(), ids.clone())
                } else {
                    (base.permute(&[1, 0])?, source.permute(&[1, 0])?, ids.permute(&[1, 0])?)
                };
                let y = if add {
                    b.scatter_add(&i, &s, axis).await?
                } else {
                    b.scatter(&i, &s, axis).await?
                };
                let seed = creation::ones_like(&y).await?.with_grad()?;
                let graph = backward(&y, Some(&seed), BackwardMode::Recorded).await?;
                let terminal = backward(&y, Some(&seed), BackwardMode::Detached).await?;
                for input in [&source, &base] {
                    parity(graph.get(input)?.unwrap(), terminal.get(input)?.unwrap()).await?;
                }
            }
        }
    }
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
#[clumsy_compute_macros::test]
async fn cpu_index_contracts() -> Result<()> {
    index_contracts(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn index_contracts(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for idtype in [DType::U8, DType::U16, DType::U32, DType::I64] {
            let max = match idtype {
                DType::U8 => u8::MAX as i64,
                DType::U16 => u16::MAX as i64,
                DType::U32 => u32::MAX as i64,
                _ => i64::MAX,
            };
            let ids = index_values(idtype, &[2, 0, 2, max, 1, 1, max, 0], &[2, 4], device).await?;
            let source = make(
                dtype,
                &[f64::NAN, 20., 30., f64::INFINITY, f64::NAN, 60., f64::NAN, 80.],
                &[2, 4],
                device,
            )
            .await?
            .with_grad()?;
            let base = make(dtype, &[1., 2., 3., 4., 5., 6.], &[2, 3], device)
                .await?
                .with_grad()?;
            let seed = make(dtype, &[-0., f64::INFINITY, f64::NAN, 4., -0., 6.], &[2, 3], device)
                .await?
                .with_grad()?;
            for add in [false, true] {
                let y = if add {
                    base.scatter_add(&ids, &source, 1).await?
                } else {
                    base.scatter(&ids, &source, 1).await?
                };
                if !add {
                    exact(&values(&y).await?, &[20., 2., 30., 80., 60., 6.]);
                }
                let g = backward(&y, Some(&seed), BackwardMode::Recorded).await?;
                let terminal = backward(&y, Some(&seed), BackwardMode::Detached).await?;
                for input in [&source, &base] {
                    parity(g.get(input)?.unwrap(), terminal.get(input)?.unwrap()).await?;
                }
                exact(
                    &values(g.get(&source)?.unwrap()).await?,
                    &if add {
                        [f64::NAN, -0., f64::NAN, 0., -0., -0., 0., 4.]
                    } else {
                        [0., -0., f64::NAN, 0., 0., -0., 0., 4.]
                    },
                );
                exact(
                    &values(g.get(&base)?.unwrap()).await?,
                    &if add {
                        [-0., f64::INFINITY, f64::NAN, 4., -0., 6.]
                    } else {
                        [0., f64::INFINITY, 0., 0., 0., 6.]
                    },
                );
                let incoming = make(
                    dtype,
                    &[f64::NAN, 2., 3., f64::INFINITY, f64::NAN, 6., f64::NAN, 8.],
                    &[2, 4],
                    device,
                )
                .await?
                .with_grad()?;
                let next = vjp_graph(
                    &[(g.get(&source)?.unwrap(), &incoming)],
                    &[&seed],
                    ConstantOutputs::Allow,
                )
                .await?
                .remove(0);
                exact(
                    &values(&next).await?,
                    &if add {
                        [2., 0., f64::NAN, 8., f64::NAN, 0.]
                    } else {
                        [2., 0., 3., 8., 6., 0.]
                    },
                );
                let base_in = make(
                    dtype,
                    &[f64::NAN, -0., f64::INFINITY, f64::NAN, f64::INFINITY, -0.],
                    &[2, 3],
                    device,
                )
                .await?
                .with_grad()?;
                let next = vjp_graph(&[(g.get(&base)?.unwrap(), &base_in)], &[&seed], ConstantOutputs::Allow)
                    .await?
                    .remove(0);
                exact(
                    &values(&next).await?,
                    &if add {
                        [f64::NAN, -0., f64::INFINITY, f64::NAN, f64::INFINITY, -0.]
                    } else {
                        [0., -0., 0., 0., 0., -0.]
                    },
                );
            }
            let large = if dtype == DType::F32 {
                2f64.powi(30)
            } else {
                2f64.powi(60)
            };
            let ids = index_values(idtype, &[0, 0, 0, 0], &[1, 4], device).await?;
            let x = make(dtype, &[1., 2.], &[2, 1], device).await?.with_grad()?;
            let seed = make(dtype, &[large, 1., -large, 3.], &[1, 4], device)
                .await?
                .with_grad()?;
            let y = x.gather(&ids, 1).await?;
            let g = backward(&y, Some(&seed), BackwardMode::Recorded)
                .await?
                .get(&x)?
                .unwrap()
                .clone();
            exact(&values(&g).await?, &[3., 0.]);
            parity(
                &g,
                backward(&y, Some(&seed), BackwardMode::Detached)
                    .await?
                    .get(&x)?
                    .unwrap(),
            )
            .await?;
            let mask = index_values(idtype, &[max, max], &[1, 2], device).await?;
            let y = x.gather(&mask, 1).await?;
            let seed = make(dtype, &[f64::NAN, f64::INFINITY], &[1, 2], device)
                .await?
                .with_grad()?;
            let g = backward(&y, Some(&seed), BackwardMode::Recorded)
                .await?
                .get(&x)?
                .unwrap()
                .clone();
            exact(&values(&g).await?, &[0., 0.]);
            let v = make(dtype, &[f64::INFINITY, f64::NAN], &[2, 1], device).await?;
            exact(
                &values(&vjp(&[(&g, &v)], &[&seed], ConstantOutputs::Allow).await?[0]).await?,
                &[0., 0.],
            );
        }
    }
    Ok(())
}
fn invalid(error: anyhow::Error) {
    assert!(format!("{error:#}").contains("negative or outside"), "{error:#}");
}
#[clumsy_compute_macros::test]
async fn cpu_saved_indices() -> Result<()> {
    saved_indices(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn saved_indices(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for kind in 0..3 {
            for base_only in [false, true] {
                let x = make(dtype, &[1., 2., 3.], &[1, 3], device).await?.with_grad()?;
                let source = if base_only { x.detach() } else { x.clone() };
                let mut ids = TensorMut::from_slice_on(&[2u32, 0, 2], &[1, 3], device).await?;
                let y = match kind {
                    0 => x.gather(&ids, 1).await?,
                    1 => x.scatter(&ids, &source, 1).await?,
                    _ => x.scatter_add(&ids, &source, 1).await?,
                };
                ids.fill(99u32).await?;
                invalid(backward(&y, None, BackwardMode::Recorded).await.unwrap_err());
                invalid(backward(&y, None, BackwardMode::Detached).await.unwrap_err());
                let mut ids = TensorMut::from_slice_on(&[2u32, 0, 2], &[1, 3], device).await?;
                let y = match kind {
                    0 => x.gather(&ids, 1).await?,
                    1 => x.scatter(&ids, &source, 1).await?,
                    _ => x.scatter_add(&ids, &source, 1).await?,
                };
                let seed = creation::ones_like(&x).await?.with_grad()?;
                let g = backward(&y, Some(&seed), BackwardMode::Recorded)
                    .await?
                    .get(&x)?
                    .unwrap()
                    .clone();
                // Additive base-only derivatives are the seed identity and need no later
                // index reads; every retained indexing map must revalidate its aliases.
                if kind != 2 || !base_only {
                    ids.fill(99u32).await?;
                    invalid(
                        vjp(
                            &[(&g, &creation::ones_like(&x).await?)],
                            &[&seed],
                            ConstantOutputs::Allow,
                        )
                        .await
                        .unwrap_err(),
                    );
                }
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_empty_and_admission() -> Result<()> {
    empty_and_admission(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn empty_and_admission(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for shape in [[2, 0], [0, 3]] {
            let x = make(dtype, &[], &shape, device).await?.with_grad()?;
            let ids = Tensor::from_slice_on::<u32>(&[], &shape, device).await?;
            for y in [
                x.gather(&ids, 1).await?,
                x.scatter(&ids, &x, 1).await?,
                x.scatter_add(&ids, &x, 1).await?,
            ] {
                let seed = creation::ones_like(&y).await?.with_grad()?;
                let g = backward(&y, Some(&seed), BackwardMode::Recorded)
                    .await?
                    .get(&x)?
                    .unwrap()
                    .clone();
                metadata(&g, &x);
                let second = vjp_graph(
                    &[(&g, &creation::ones_like(&x).await?)],
                    &[&seed, &x],
                    ConstantOutputs::Allow,
                )
                .await?;
                for value in second {
                    assert_eq!(value.numel(), 0);
                }
            }
        }
        let empty = make(dtype, &[], &[2, 0], device).await?.with_grad()?;
        let source = make(dtype, &[f64::NAN; 4], &[2, 2], device).await?.with_grad()?;
        let ids = Tensor::from_slice_on(&[u32::MAX; 4], &[2, 2], device).await?;
        for y in [
            empty.scatter(&ids, &source, 1).await?,
            empty.scatter_add(&ids, &source, 1).await?,
        ] {
            let seed = creation::ones_like(&y).await?.with_grad()?;
            let g = backward(&y, Some(&seed), BackwardMode::Recorded).await?;
            exact(&values(g.get(&source)?.unwrap()).await?, &[0.; 4]);
            assert_eq!(g.get(&empty)?.unwrap().numel(), 0);
            let second = vjp_graph(&[(g.get(&source)?.unwrap(), &source)], &[&seed], ConstantOutputs::Allow).await?;
            assert_eq!(second[0].numel(), 0);
        }
        let y = empty.gather(&ids, 1).await?;
        exact(&values(&y).await?, &[0.; 4]);
        let seed = source.detach().with_grad()?;
        let g = backward(&y, Some(&seed), BackwardMode::Recorded)
            .await?
            .get(&empty)?
            .unwrap()
            .clone();
        exact(
            &values(
                &vjp(
                    &[(&g, &creation::ones_like(&empty).await?)],
                    &[&seed],
                    ConstantOutputs::Allow,
                )
                .await?[0],
            )
            .await?,
            &[0.; 4],
        );
        let base = make(dtype, &[1., 2., 3., 4., 5., 6.], &[2, 3], device)
            .await?
            .with_grad()?;
        let empty_ids = Tensor::from_slice_on::<u32>(&[], &[2, 0], device).await?;
        for y in [
            base.scatter(&empty_ids, &empty, 1).await?,
            base.scatter_add(&empty_ids, &empty, 1).await?,
        ] {
            let seed = creation::ones_like(&base).await?.with_grad()?;
            let g = backward(&y, Some(&seed), BackwardMode::Recorded).await?;
            parity(g.get(&base)?.unwrap(), &seed).await?;
            parity(
                &vjp(&[(g.get(&base)?.unwrap(), &base)], &[&seed], ConstantOutputs::Allow).await?[0],
                &base,
            )
            .await?;
        }
        let other = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
        for kind in 0..3 {
            let (_, y, _) = fixture(kind, dtype, device).await?;
            let seed = y.detach().with_grad_dtype(other)?;
            backward(&y, Some(&seed), BackwardMode::Detached).await?;
            let error = clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await })
                .await
                .unwrap_err();
            assert!(
                error.chain().any(|e| matches!(
                    e.downcast_ref::<clumsy_tensor::TensorError>(),
                    Some(clumsy_tensor::TensorError::UnsupportedGradient { .. })
                )),
                "{error:#}"
            );
            let x = empty.detach().with_grad_dtype(other)?;
            let y = match kind {
                0 => empty.gather(&empty_ids, 1).await?,
                1 => empty.scatter(&empty_ids, &empty, 1).await?,
                _ => empty.scatter_add(&empty_ids, &empty, 1).await?,
            };
            assert!(
                clumsy_tensor::no_grad(async { backward(&y, Some(&x), BackwardMode::Recorded).await })
                    .await
                    .is_err()
            );
        }
        for narrow in [DType::F16, DType::BF16] {
            let x = base.detach().to_dtype(narrow).await?.with_grad()?;
            let ids = Tensor::from_slice_on(&[0u32; 6], &[2, 3], device).await?;
            let supported = narrow == DType::BF16;
            for result in [
                x.gather(&ids, 1).await,
                x.scatter(&ids, &x, 1).await,
                x.scatter_add(&ids, &x, 1).await,
            ] {
                if supported {
                    let y = result?;
                    backward(&y, None, BackwardMode::Detached).await?;
                    assert!(backward(&y, None, BackwardMode::Recorded).await.is_err());
                } else {
                    assert!(result.is_err());
                }
            }
        }
        {
            let ids = Tensor::from_slice_on(&[0u32; 6], &[2, 3], device).await?;
            assert!(
                clumsy_tensor::capture::with_capture(async { base.gather(&ids, 1).await })
                    .await
                    .is_err()
            );
            assert!(
                clumsy_tensor::capture::with_capture(async { base.scatter(&ids, &base, 1).await })
                    .await
                    .is_err()
            );
            assert!(
                clumsy_tensor::capture::with_capture(async { base.scatter_add(&ids, &base, 1).await })
                    .await
                    .is_err()
            );
        }
    }
    Ok(())
}
