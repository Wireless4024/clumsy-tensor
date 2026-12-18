//! Sorted-value graphs inherit checked gather's fixed-permutation adjoint.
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
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::sorting;
use clumsy_tensor::{
    BF16,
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

async fn make(dtype: DType, data: &[f64], shape: &[usize]) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice(&data.iter().map(|v| *v as f32).collect::<Vec<_>>(), shape),
        DType::F64 => Tensor::from_slice(data, shape),
        _ => unreachable!(),
    }
}
fn options() -> [Sort; 4] {
    [
        Sort {
            order: SortOrder::Asc,
            stability: SortStability::Stable,
        },
        Sort {
            order: SortOrder::Desc,
            stability: SortStability::Stable,
        },
        Sort {
            order: SortOrder::Asc,
            stability: SortStability::Unstable,
        },
        Sort {
            order: SortOrder::Desc,
            stability: SortStability::Unstable,
        },
    ]
}
async fn sorted(x: &Tensor, sort: Sort, keys: bool) -> Result<Tensor> {
    if keys {
        sorting::sort_values(x, -1, sort).await
    } else {
        let (y, ids) = sorting::sort(x, -1, sort).await?;
        assert_eq!(ids.dtype(), DType::U32);
        assert!(!ids.requires_grad());
        Ok(y)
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
    if dtype == DType::F32 { 3e-5 } else { 2e-12 }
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
            assert_eq!(a.to_bits(), b.to_bits(), "VJP bits at {i}");
        }
    }
    Ok(())
}
// Independent host comparison and scalar permutation algebra, never a tensor gather oracle.
fn permutation(data: &[f64], cols: usize, sort: Sort) -> Vec<usize> {
    if data.is_empty() {
        return Vec::new();
    }
    (0..data.len() / cols)
        .flat_map(|row| {
            let mut ids = (row * cols..(row + 1) * cols).collect::<Vec<_>>();
            ids.sort_by(|&a, &b| {
                if sort.order == SortOrder::Asc {
                    data[a].total_cmp(&data[b])
                } else {
                    data[b].total_cmp(&data[a])
                }
            });
            ids
        })
        .collect()
}
fn project(map: &[usize], data: &[f64]) -> Vec<f64> {
    map.iter().map(|&i| data[i]).collect()
}
fn transpose(map: &[usize], seed: &[f64], len: usize) -> Vec<f64> {
    assert_eq!(map.len(), seed.len());
    let mut out = vec![0.; len];
    for (&i, &v) in map.iter().zip(seed) {
        out[i] += v;
    }
    out
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[clumsy_compute_macros::test]
async fn family_graph_admission() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for sort in options() {
            for keys in [false, true] {
                let x = make(dtype, &[3., 1., 2., -1., -3., -2.], &[2, 3]).await?.with_grad()?;
                assert!(!sorting::argsort(&x, -1, sort).await?.requires_grad());
                let y = sorted(&x, sort, keys).await?;
                assert!(y.requires_grad());
                assert!(!y.shares_storage(&x));
                assert!(y.layout().is_contiguous());
                let g = backward(&y, None, BackwardMode::Recorded)
                    .await?
                    .get(&x)?
                    .unwrap()
                    .clone();
                metadata(&g, &x);
                close(&values(&g).await?, &[1.; 6], 0.);
                assert!(!g.requires_grad());
                let direction = creation::ones_like(&x).await?;
                assert!(vjp(&[(&g, &direction)], &[&x], ConstantOutputs::Reject).await.is_err());
                let h = vjp_graph(&[(&g, &direction)], &[&x], ConstantOutputs::Allow)
                    .await?
                    .remove(0);
                close(&values(&h).await?, &[0.; 6], 0.);
                close(
                    &values(&vjp(&[(&h, &direction)], &[&x], ConstantOutputs::Allow).await?[0]).await?,
                    &[0.; 6],
                    0.,
                );
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_seed_and_direction_history() -> Result<()> {
    seed_and_direction_history(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn seed_and_direction_history(device: &Device, dtypes: &[DType]) -> Result<()> {
    let make =
        async |dtype, data: &[f64], shape: &[usize]| self::make(dtype, data, shape).await?.to_device(device).await;
    let data = [3., 1., 2., -1., -3., -2.];
    let direction = [1., -0.5, 2., -1., 0.25, 0.5];
    let incoming = [-0.5, 0.25, 1., 2., -1., 0.75];
    for &dtype in dtypes {
        for sort in options() {
            for keys in [false, true] {
                let x = make(dtype, &data, &[2, 3]).await?.with_grad()?;
                let y = sorted(&x, sort, keys).await?;
                let map = permutation(&data, 3, sort);
                close(&values(&y).await?, &project(&map, &data), 0.);
                let v = make(dtype, &direction, &[2, 3]).await?.with_grad()?;
                for payload in [0.75, 0., f64::NAN, f64::INFINITY] {
                    let seed = make(dtype, &[payload; 6], &[2, 3]).await?.with_grad()?;
                    let first =
                        clumsy_tensor::no_grad(async { backward(&y, Some(&seed), BackwardMode::Recorded).await })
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
                    metadata(&next[0], &seed);
                    assert!(next[0].requires_grad());
                    close(&values(&next[0]).await?, &project(&map, &direction), 0.);
                    close(&values(&next[1]).await?, &[0.; 6], 0.);
                    let u = make(dtype, &incoming, &[2, 3]).await?;
                    let again = vjp(&[(&next[0], &u)], &[&v, &seed, &x], ConstantOutputs::Allow).await?;
                    close(&values(&again[0]).await?, &transpose(&map, &incoming, 6), 0.);
                    close(&values(&again[1]).await?, &[0.; 6], 0.);
                    close(&values(&again[2]).await?, &[0.; 6], 0.);
                }
                let seed = make(
                    dtype,
                    &[-0., 0., f64::NEG_INFINITY, f64::INFINITY, f64::NAN, 1.],
                    &[2, 3],
                )
                .await?
                .with_grad()?;
                parity(
                    backward(&y, Some(&seed), BackwardMode::Recorded)
                        .await?
                        .get(&x)?
                        .unwrap(),
                    backward(&y, Some(&seed), BackwardMode::Detached)
                        .await?
                        .get(&x)?
                        .unwrap(),
                )
                .await?;
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_dependent_seeds() -> Result<()> {
    dependent_seeds(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn dependent_seeds(device: &Device, dtypes: &[DType]) -> Result<()> {
    let make =
        async |dtype, data: &[f64], shape: &[usize]| self::make(dtype, data, shape).await?.to_device(device).await;
    let data = [1.5, -1., 0.5, 2., -0.25, 0.75];
    let direction = [1., -0.5, 2., -1., 0.25, 0.5];
    let other = [-0.5, 0.25, 1., 2., -1., 0.75];
    let weights = [1., 2., -1., 0.5, -2., 3.];
    for &dtype in dtypes {
        for sort in options() {
            for keys in [false, true] {
                let x = make(dtype, &data, &[2, 3]).await?.with_grad()?;
                let y = sorted(&x, sort, keys).await?;
                let map = permutation(&data, 3, sort);
                let c = make(dtype, &weights, &[2, 3]).await?;
                let seed = y.mul(&y).await?.mul(&c).await?;
                let g = backward(&y, Some(&seed), BackwardMode::Recorded)
                    .await?
                    .get(&x)?
                    .unwrap()
                    .clone();
                parity(
                    &g,
                    backward(&y, Some(&seed), BackwardMode::Detached)
                        .await?
                        .get(&x)?
                        .unwrap(),
                )
                .await?;
                let v = make(dtype, &direction, &[2, 3]).await?.with_grad()?;
                let u = make(dtype, &other, &[2, 3]).await?;
                let h = vjp_graph(&[(&g, &v)], &[&x], ConstantOutputs::Allow).await?.remove(0);
                let third = vjp_graph(&[(&h, &u)], &[&x], ConstantOutputs::Allow).await?.remove(0);
                let py = project(&map, &data);
                let pv = project(&map, &direction);
                let pu = project(&map, &other);
                for (actual, expected) in [
                    (&g, (0..6).map(|i| weights[i] * py[i] * py[i]).collect::<Vec<_>>()),
                    (&h, (0..6).map(|i| 2. * weights[i] * py[i] * pv[i]).collect()),
                    (&third, (0..6).map(|i| 2. * weights[i] * pv[i] * pu[i]).collect()),
                ] {
                    metadata(actual, &x);
                    close(&values(actual).await?, &transpose(&map, &expected, 6), tolerance(dtype));
                }
                close(
                    &values(&vjp(&[(&third, &u)], &[&x], ConstantOutputs::Allow).await?[0]).await?,
                    &[0.; 6],
                    0.,
                );
                close(
                    &values(&vjp(&[(&h, &u)], &[&v], ConstantOutputs::Allow).await?[0]).await?,
                    &transpose(
                        &map,
                        &(0..6).map(|i| 2. * weights[i] * py[i] * pu[i]).collect::<Vec<_>>(),
                        6,
                    ),
                    tolerance(dtype),
                );
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_joint_hessians() -> Result<()> {
    joint_hessians(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn joint_hessians(device: &Device, dtypes: &[DType]) -> Result<()> {
    let make =
        async |dtype, data: &[f64], shape: &[usize]| self::make(dtype, data, shape).await?.to_device(device).await;
    let a = [1., -2., 0.5, 1.5, -0.25, 0.75];
    let b = [0.5, 1., 0.25, 0.5, -1., 0.5];
    let da = [0.25, -0.5, 1., 2., -1., 0.5];
    let db = [1., 0.25, -0.5, -1., 0.5, 0.75];
    let weights = [1., 2., -1., 0.5, -2., 3.];
    let z = (0..6).map(|i| a[i] + b[i]).collect::<Vec<_>>();
    let dz = (0..6).map(|i| da[i] + db[i]).collect::<Vec<_>>();
    for &dtype in dtypes {
        for sort in options() {
            for keys in [false, true] {
                let x = make(dtype, &a, &[2, 3]).await?.with_grad()?;
                let w = make(dtype, &b, &[2, 3]).await?.with_grad()?;
                let v = make(dtype, &da, &[2, 3]).await?.with_grad()?;
                let u = make(dtype, &db, &[2, 3]).await?.with_grad()?;
                let y = sorted(&x.add(&w).await?, sort, keys).await?;
                let loss = y
                    .mul(&y)
                    .await?
                    .mul(&y)
                    .await?
                    .mul(&make(dtype, &weights, &[2, 3]).await?)
                    .await?
                    .sum(.., false)
                    .await?;
                let map = permutation(&z, 3, sort);
                let py = project(&map, &z);
                let pd = project(&map, &dz);
                let pa = project(&map, &da);
                let pb = project(&map, &db);
                let g = grad_graph(&loss, &[&x, &w]).await?;
                let h = hvp_graph(&loss, &[&x, &w], &[&v, &u]).await?;
                let expected_g = transpose(
                    &map,
                    &(0..6).map(|i| 3. * weights[i] * py[i] * py[i]).collect::<Vec<_>>(),
                    6,
                );
                let expected_h = transpose(
                    &map,
                    &(0..6).map(|i| 6. * weights[i] * py[i] * pd[i]).collect::<Vec<_>>(),
                    6,
                );
                for i in 0..2 {
                    close(&values(&g[i]).await?, &expected_g, tolerance(dtype));
                    close(&values(&h[i]).await?, &expected_h, tolerance(dtype));
                }
                let ab = vjp(&[(&g[0], &v)], &[&w], ConstantOutputs::Allow).await?.remove(0);
                let ba = vjp(&[(&g[1], &u)], &[&x], ConstantOutputs::Allow).await?.remove(0);
                close(
                    &values(&ab).await?,
                    &transpose(
                        &map,
                        &(0..6).map(|i| 6. * weights[i] * py[i] * pa[i]).collect::<Vec<_>>(),
                        6,
                    ),
                    tolerance(dtype),
                );
                close(
                    &values(&ba).await?,
                    &transpose(
                        &map,
                        &(0..6).map(|i| 6. * weights[i] * py[i] * pb[i]).collect::<Vec<_>>(),
                        6,
                    ),
                    tolerance(dtype),
                );
                close(
                    &[dot(&values(&ab).await?, &db)],
                    &[dot(&values(&ba).await?, &da)],
                    tolerance(dtype),
                );
                let history = vjp(&[(&h[0], &v), (&h[1], &u)], &[&v, &u], ConstantOutputs::Allow).await?;
                let third = vjp_graph(&[(&h[0], &v), (&h[1], &u)], &[&x, &w], ConstantOutputs::Allow).await?;
                let expected_third = transpose(
                    &map,
                    &(0..6).map(|i| 6. * weights[i] * pd[i] * pd[i]).collect::<Vec<_>>(),
                    6,
                );
                for i in 0..2 {
                    close(&values(&history[i]).await?, &expected_h, tolerance(dtype));
                    close(&values(&third[i]).await?, &expected_third, tolerance(dtype));
                }
                for value in vjp(&[(&third[0], &v), (&third[1], &u)], &[&x, &w], ConstantOutputs::Allow).await? {
                    close(&values(&value).await?, &[0.; 6], 0.);
                }
            }
        }
    }
    Ok(())
}
async fn strided(dtype: DType, data: &[f64], shape: &[usize]) -> Result<Tensor> {
    let mut storage = vec![99.];
    for &value in data {
        storage.extend([value, 77.]);
    }
    let layout = DynLayout::contiguous(shape)?;
    let strides = layout.strides().map(|v| v * 2).collect::<Vec<_>>();
    make(dtype, &storage, &[storage.len()])
        .await?
        .view(DynLayout::strided(shape, &strides)?, 1)
}
#[clumsy_compute_macros::test]
async fn cpu_layouts_and_broadcast() -> Result<()> {
    let data = [3., 1., 2., 8., 6., 7., -1., -3., -2., 0.5, -0.5, 0.];
    for dtype in [DType::F32, DType::F64] {
        for sort in options() {
            for keys in [false, true] {
                for shape in [&[2, 2, 3][..], &[1, 1, 2, 1, 2, 1, 3][..]] {
                    let x = strided(dtype, &data, shape).await?.with_grad()?;
                    let y = sorted(&x, sort, keys).await?;
                    let map = permutation(&data, 3, sort);
                    let seed_data = (0..12).map(|i| i as f64 - 5.).collect::<Vec<_>>();
                    let seed = strided(dtype, &seed_data, shape).await?.with_grad()?;
                    let g = backward(&y, Some(&seed), BackwardMode::Recorded)
                        .await?
                        .get(&x)?
                        .unwrap()
                        .clone();
                    metadata(&g, &x);
                    assert!(g.layout().is_contiguous());
                    close(&values(&g).await?, &transpose(&map, &seed_data, 12), 0.);
                    let v = strided(dtype, &data, shape).await?.with_grad()?;
                    let reverse = vjp_graph(&[(&g, &v)], &[&seed], ConstantOutputs::Allow)
                        .await?
                        .remove(0);
                    close(&values(&reverse).await?, &project(&map, &data), 0.);
                    close(
                        &values(&vjp(&[(&reverse, &seed)], &[&v], ConstantOutputs::Allow).await?[0]).await?,
                        &transpose(&map, &seed_data, 12),
                        0.,
                    );
                }
                let x = make(dtype, &data[..6], &[2, 3]).await?.with_grad()?;
                let y = sorted(&x.permute(&[1, 0])?, sort, keys).await?;
                let before = [0, 3, 1, 4, 2, 5];
                let logical = project(&before, &data[..6]);
                let map = permutation(&logical, 2, sort)
                    .iter()
                    .map(|&i| before[i])
                    .collect::<Vec<_>>();
                let seed = make(dtype, &[1., 2., 3., 4., 5., 6.], &[3, 2]).await?.with_grad()?;
                let g = backward(&y, Some(&seed), BackwardMode::Recorded)
                    .await?
                    .get(&x)?
                    .unwrap()
                    .clone();
                close(&values(&g).await?, &transpose(&map, &values(&seed).await?, 6), 0.);
                close(
                    &values(&vjp(&[(&g, &x)], &[&seed], ConstantOutputs::Allow).await?[0]).await?,
                    &project(&map, &data[..6]),
                    0.,
                );
                let x = make(dtype, &[1.5, -0.5], &[2, 1]).await?.with_grad()?;
                let v = make(dtype, &[0.25, -1.], &[2, 1]).await?.with_grad()?;
                let y = sorted(&x.broadcast_as(&[2, 3])?, sort, keys).await?;
                let loss = y
                    .mul(&y)
                    .await?
                    .mul(&y)
                    .await?
                    .mul(&make(dtype, &[1., 2., 3., 4., 5., 6.], &[2, 3]).await?)
                    .await?
                    .sum(.., false)
                    .await?;
                close(
                    &values(&grad_graph(&loss, &[&x]).await?[0]).await?,
                    &[3. * 1.5 * 1.5 * 6., 3. * 0.25 * 15.],
                    tolerance(dtype),
                );
                let h = hvp_graph(&loss, &[&x], &[&v]).await?.remove(0);
                close(
                    &values(&h).await?,
                    &[6. * 1.5 * 0.25 * 6., 6. * 0.5 * 15.],
                    tolerance(dtype),
                );
                close(
                    &values(&vjp(&[(&h, &creation::ones_like(&x).await?)], &[&x], ConstantOutputs::Allow).await?[0])
                        .await?,
                    &[6. * 0.25 * 6., -6. * 15.],
                    tolerance(dtype),
                );
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_ties_and_exceptional_bits() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for sort in options() {
            let x = match dtype {
                DType::F32 => Tensor::from_slice(
                    &[
                        0x7fc12345u32,
                        0x80000000,
                        0,
                        0xff800000,
                        0x7f800000,
                        0xffc12345,
                        0x7f800001,
                        0xff800001,
                        1,
                        0x80000001,
                        0,
                        0x7fc12345,
                    ]
                    .map(f32::from_bits),
                    &[12],
                )?,
                DType::F64 => Tensor::from_slice(
                    &[
                        0x7ff8000000001234u64,
                        0x8000000000000000,
                        0,
                        0xfff0000000000000,
                        0x7ff0000000000000,
                        0xfff8000000001234,
                        0x7ff0000000000001,
                        0xfff0000000000001,
                        1,
                        0x8000000000000001,
                        0,
                        0x7ff8000000001234,
                    ]
                    .map(f64::from_bits),
                    &[12],
                )?,
                _ => unreachable!(),
            }
            .with_grad()?;
            let original = to_le_bytes(&x).await?;
            let width = original.len() / 12;
            let (y, ids) = sorting::sort(&x, -1, sort).await?;
            assert!(!ids.requires_grad());
            let map = ids.as_slice::<u32>()?.iter().map(|&i| i as usize).collect::<Vec<_>>();
            let mut all = map.clone();
            all.sort_unstable();
            assert_eq!(all, (0..12).collect::<Vec<_>>());
            let expected = map
                .iter()
                .flat_map(|&i| original[i * width..(i + 1) * width].iter().copied())
                .collect::<Vec<_>>();
            assert_eq!(to_le_bytes(&y).await?, expected);
            assert_eq!(to_le_bytes(&sorting::sort_values(&x, -1, sort).await?).await?, expected);
            let mut ordered = (0..12).collect::<Vec<_>>();
            ordered.sort_by(|&a, &b| {
                let order = if dtype == DType::F32 {
                    x.as_slice::<f32>().unwrap()[a].total_cmp(&x.as_slice::<f32>().unwrap()[b])
                } else {
                    x.as_slice::<f64>().unwrap()[a].total_cmp(&x.as_slice::<f64>().unwrap()[b])
                };
                if sort.order == SortOrder::Asc {
                    order
                } else {
                    order.reverse()
                }
            });
            if sort.stability == SortStability::Stable {
                assert_eq!(map, ordered);
            }
            let ordered_bytes = ordered
                .iter()
                .flat_map(|&i| original[i * width..(i + 1) * width].iter().copied())
                .collect::<Vec<_>>();
            assert_eq!(expected, ordered_bytes);
            let seed_data = (1..=12).map(|i| i as f64).collect::<Vec<_>>();
            let direction = (0..12).map(|i| i as f64 - 4.).collect::<Vec<_>>();
            let seed = make(dtype, &seed_data, &[12]).await?.with_grad()?;
            let v = make(dtype, &direction, &[12]).await?.with_grad()?;
            let g = backward(&y, Some(&seed), BackwardMode::Recorded)
                .await?
                .get(&x)?
                .unwrap()
                .clone();
            close(&values(&g).await?, &transpose(&map, &seed_data, 12), 0.);
            let reverse = vjp_graph(&[(&g, &v)], &[&seed, &x], ConstantOutputs::Allow).await?;
            close(&values(&reverse[0]).await?, &project(&map, &direction), 0.);
            close(&values(&reverse[1]).await?, &[0.; 12], 0.);
            // Keys-only unstable ties have no observable index order: compare terminal parity,
            // not a second argsort's incidental tie permutation.
            let keys = sorting::sort_values(&x, -1, sort).await?;
            parity(
                backward(&keys, Some(&seed), BackwardMode::Recorded)
                    .await?
                    .get(&x)?
                    .unwrap(),
                backward(&keys, Some(&seed), BackwardMode::Detached)
                    .await?
                    .get(&x)?
                    .unwrap(),
            )
            .await?;
            assert_eq!(to_le_bytes(&x).await?, original);
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_saved_permutation() -> Result<()> {
    let data = [3., 1., 2.];
    let seed_data = [1., 2., 4.];
    let direction = [5., 6., 7.];
    for dtype in [DType::F32, DType::F64] {
        for sort in options() {
            for keys in [false, true] {
                let mut x = TensorMut::copy(&make(dtype, &data, &[3]).await?).await?.with_grad()?;
                let (pair, ids) = sorting::sort(&x, -1, sort).await?;
                let y = if keys {
                    sorting::sort_values(&x, -1, sort).await?
                } else {
                    pair
                };
                let map = permutation(&data, 3, sort);
                let before = to_le_bytes(&y).await?;
                let mut copy = TensorMut::copy(&ids).await?;
                copy.fill(u32::MAX).await?;
                // Controlled linear-map witness: no derivative reads primal values. This
                // does not authorize mutation of saved values in general nonlinear graphs.
                x.set(&make(dtype, &[0., 9., -9.], &[3]).await?).await?;
                assert_eq!(to_le_bytes(&y).await?, before);
                let seed = make(dtype, &seed_data, &[3]).await?.with_grad()?;
                let v = make(dtype, &direction, &[3]).await?.with_grad()?;
                let g = backward(&y, Some(&seed), BackwardMode::Recorded)
                    .await?
                    .get(x.as_tensor())?
                    .unwrap()
                    .clone();
                close(&values(&g).await?, &transpose(&map, &seed_data, 3), 0.);
                let reverse = vjp_graph(&[(&g, &v)], &[&seed], ConstantOutputs::Allow)
                    .await?
                    .remove(0);
                close(&values(&reverse).await?, &project(&map, &direction), 0.);
                close(
                    &values(&vjp(&[(&reverse, &seed)], &[&v], ConstantOutputs::Allow).await?[0]).await?,
                    &transpose(&map, &seed_data, 3),
                    0.,
                );
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_sorted_values_first_order() -> Result<()> {
    let device = Device::from_env()?;
    let shape = [3, 2];
    let input = Tensor::from_slice_on(&[3., 2., 1., 2., 3., 1.].map(BF16::from_f32), &shape, &device).await?;
    let seeds = [0.101f32, 0.205, 0.407, 0.509, 0.613, 0.719];
    // Gradients at the stable ties must follow the actual forward column order.
    let inverse = [2, 3, 0, 5, 4, 1];
    let sort = Sort::default();

    for (x, dtype) in [
        (input.with_grad()?, DType::F32),
        (input.with_grad_dtype(DType::BF16)?, DType::BF16),
    ] {
        let (seed, expected) = if dtype == DType::BF16 {
            let seeds = seeds.map(BF16::from_f32);
            (
                Tensor::from_slice_on(&seeds, &shape, &device).await?,
                inverse.map(|i| f64::from(seeds[i].to_f32())),
            )
        } else {
            (
                Tensor::from_slice_on(&seeds, &shape, &device).await?,
                inverse.map(|i| f64::from(seeds[i])),
            )
        };
        let (sorted, indices) = sorting::sort(&x, 0, sort).await?;
        assert_eq!(indices.dtype(), DType::U32);
        assert!(!indices.requires_grad());
        let indices = indices.to_device(&Device::Cpu).await?.contiguous().await?;
        assert_eq!(indices.as_slice::<u32>()?, [1, 2, 0, 0, 2, 1]);

        for y in [sorted, sorting::sort_values(&x, 0, sort).await?] {
            metadata(&y, &x);
            assert_eq!(y.gradient_spec().unwrap().dtype(), dtype);
            assert_eq!(values(&y).await?, [1., 1., 3., 2., 3., 2.]);
            let gradients = backward(&y, Some(&seed), BackwardMode::Detached).await?;
            let dx = gradients.get(&x)?.unwrap();
            metadata(dx, &seed);
            assert_eq!(values(dx).await?, expected);
            assert!(backward(&y, Some(&seed), BackwardMode::Recorded).await.is_err());
            assert!(
                clumsy_tensor::autograd::jvp(&[&y], &[&x], &[&input], ConstantOutputs::Reject)
                    .await
                    .is_err()
            );
        }
    }
    device.synchronize().await
}

#[clumsy_compute_macros::test]
async fn cpu_empty_and_admission_boundaries() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        for sort in options() {
            for keys in [false, true] {
                for shape in [&[0][..], &[2, 0][..], &[0, 3][..]] {
                    let x = make(dtype, &[], shape).await?.with_grad()?;
                    let y = sorted(&x, sort, keys).await?;
                    metadata(&y, &x);
                    let seed = creation::ones_like(&y).await?.with_grad()?;
                    let first = backward(&y, Some(&seed), BackwardMode::Recorded)
                        .await?
                        .get(&x)?
                        .unwrap()
                        .clone();
                    metadata(&first, &x);
                    let second = vjp_graph(
                        &[(&first, &creation::ones_like(&x).await?)],
                        &[&seed, &x],
                        ConstantOutputs::Allow,
                    )
                    .await?;
                    for value in second {
                        assert_eq!(value.numel(), 0);
                    }
                    let other = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
                    let bad = seed.detach().with_grad_dtype(other)?;
                    assert!(
                        clumsy_tensor::no_grad(async { backward(&y, Some(&bad), BackwardMode::Recorded).await })
                            .await
                            .is_err()
                    );
                }
                let x = make(dtype, &[1., 2.], &[2, 1]).await?.with_grad()?;
                let y = sorted(&x, sort, keys).await?;
                let seed = x.detach().with_grad()?;
                let g = backward(&y, Some(&seed), BackwardMode::Recorded)
                    .await?
                    .get(&x)?
                    .unwrap()
                    .clone();
                parity(&g, &seed).await?;
                parity(&vjp(&[(&g, &x)], &[&seed], ConstantOutputs::Allow).await?[0], &x).await?;
                assert!(!sorted(&x.detach(), sort, keys).await?.requires_grad());
                assert!(
                    !clumsy_tensor::no_grad(async { sorted(&x, sort, keys).await })
                        .await?
                        .requires_grad()
                );
                let other = if dtype == DType::F32 { DType::F64 } else { DType::F32 };
                let mixed = x.detach().with_grad_dtype(other)?;
                assert!(sorted(&mixed, sort, keys).await.is_err());
                assert!(!sorting::argsort(&mixed, -1, sort).await?.requires_grad());
                let bad = seed.detach().with_grad_dtype(other)?;
                backward(&y, Some(&bad), BackwardMode::Detached).await?;
                assert!(
                    clumsy_tensor::no_grad(async { backward(&y, Some(&bad), BackwardMode::Recorded).await })
                        .await
                        .is_err()
                );
                {
                    assert!(
                        clumsy_tensor::capture::with_capture(async { sorted(&x, sort, keys).await })
                            .await
                            .is_err()
                    );
                    assert!(
                        clumsy_tensor::capture::with_capture(async { sorting::argsort(&x, -1, sort).await })
                            .await
                            .is_err()
                    );
                }
            }
        }
    }
    let x = make(DType::F32, &[3., 1., 2.], &[3])
        .await?
        .to_dtype(DType::F16)
        .await?
        .with_grad()?;
    assert!(!sorting::argsort(&x, -1, Sort::default()).await?.requires_grad());
    assert!(sorting::sort_values(&x, -1, Sort::default()).await.is_err());
    assert!(sorting::sort(&x, -1, Sort::default()).await.is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires rebuilt CUDA data/arity/reduce/indexing images"]
async fn cuda_sorted_value_graphs() -> Result<()> {
    seed_and_direction_history(&Device::cuda(0)?, &[DType::F32, DType::F64]).await
}
