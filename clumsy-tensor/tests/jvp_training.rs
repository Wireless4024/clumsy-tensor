//! Direct tangents through row normalization, fixed dropout and class loss.
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad,
    grad_graph,
    hvp_graph,
    jvp,
    jvp_graph,
    vjp,
    vjp_graph,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::normalization::{
    layer_norm,
    rms_norm,
};
use clumsy_tensor::{
    DType,
    Device,
    DropoutReplay,
    DynLayout,
    Result,
    Rng,
    Tensor,
    TensorMut,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;

async fn make(dtype: DType, data: &[f64], shape: &[usize], device: &Device) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&data.iter().map(|v| *v as f32).collect::<Vec<_>>(), shape, device).await,
        DType::F64 => Tensor::from_slice_on(data, shape, device).await,
        _ => unreachable!(),
    }
}
#[clumsy_compute_macros::test]
async fn family_direct_jvp_admission() -> Result<()> {
    admission(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn admission(device: &Device, dtypes: &[DType]) -> Result<()> {
    let mut failures = Vec::new();
    for &dtype in dtypes {
        let x = make(dtype, &[0.25, -0.5, 1.25, 1., -0.25, 0.5], &[2, 3], device)
            .await?
            .with_grad()?;
        let w = make(dtype, &[1.5, -0.75, 2.], &[3], device).await?.with_grad()?;
        let b = w.detach().with_grad()?;
        let labels = Tensor::from_slice_on(&[1u32, 2], &[2], device).await?;
        let replay = DropoutReplay::new(73, 1, 6, 0.3)?;
        let dx = creation::ones_like(&x).await?;
        let dw = creation::ones_like(&w).await?;
        let db = creation::ones_like(&b).await?;
        for (name, y) in [
            ("softmax", x.softmax(-1).await?),
            ("layer_norm", layer_norm(&x, &w, &b, 0.25).await?),
            ("rms_norm", rms_norm(&x, &w, 0.25).await?),
            ("dropout", replay.apply(&x).await?),
            ("class_loss", cross_entropy(&x, &labels, -1, Reduction::None).await?),
            ("mean_loss", cross_entropy(&x, &labels, -1, Reduction::Mean).await?),
        ] {
            for graph in [false, true] {
                let result = if graph {
                    jvp_graph(&[&y], &[&x, &w, &b], &[&dx, &dw, &db], REJECT).await
                } else {
                    jvp(&[&y], &[&x, &w, &b], &[&dx, &dw, &db], REJECT).await
                };
                if let Err(error) = result {
                    failures.push(format!("{dtype:?} {name} graph={graph}: {error:#}"));
                }
            }
        }
        for (name, y) in [
            ("dropout_adjoint", replay.apply(&x).await?),
            (
                "class_loss_adjoint",
                cross_entropy(&x, &labels, -1, Reduction::None).await?,
            ),
        ] {
            let seed = creation::ones_like(&y).await?.with_grad()?;
            let ds = creation::ones_like(&seed).await?;
            let g = vjp_graph(&[(&y, &seed)], &[&x], REJECT).await?.remove(0);
            let cases = if name == "dropout_adjoint" {
                vec![("seed", vec![&seed], vec![&ds])]
            } else {
                vec![
                    ("logits", vec![&x], vec![&dx]),
                    ("seed", vec![&seed], vec![&ds]),
                    ("both", vec![&x, &seed], vec![&dx, &ds]),
                ]
            };
            for (selected, inputs, directions) in cases {
                for graph in [false, true] {
                    let result = if graph {
                        jvp_graph(&[&g], &inputs, &directions, REJECT).await
                    } else {
                        jvp(&[&g], &inputs, &directions, REJECT).await
                    };
                    if let Err(error) = result {
                        failures.push(format!("{dtype:?} {name}/{selected} graph={graph}: {error:#}"));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "missing training JVP rules ({}): {failures:#?}",
        failures.len()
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
fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tolerance * b.abs().max(1.), "element {i}: {a} != {b}");
    }
}
fn tol(dtype: DType) -> f64 {
    if dtype == DType::F32 { 1e-4 } else { 2e-11 }
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
async fn modes(y: &Tensor, inputs: &[&Tensor], directions: &[&Tensor], expected: &[f64]) -> Result<Tensor> {
    let plain = jvp(&[y], inputs, directions, REJECT).await?.remove(0);
    let graph = clumsy_tensor::no_grad(async { jvp_graph(&[y], inputs, directions, REJECT).await })
        .await?
        .remove(0);
    assert!(!plain.requires_grad());
    for actual in [&plain, &graph] {
        assert_eq!(actual.dtype(), y.dtype());
        assert!(actual.device().same_device(&y.device()));
        assert!(actual.layout().dims().eq(y.layout().dims()));
        close(&values(actual).await?, expected, tol(y.dtype()));
    }
    Ok(graph)
}
async fn strided(dtype: DType, data: &[f64], shape: &[usize], device: &Device) -> Result<Tensor> {
    let mut backing = vec![99.; data.len() * 2 + 1];
    for (i, &v) in data.iter().enumerate() {
        backing[1 + 2 * i] = v;
    }
    let mut stride = 2;
    let mut strides = Vec::new();
    for dim in shape.iter().rev() {
        strides.push(stride);
        stride *= dim;
    }
    strides.reverse();
    make(dtype, &backing, &[backing.len()], device)
        .await?
        .view(DynLayout::strided(shape, &strides)?, 1)
}
fn replay_reference(dtype: DType, replay: DropoutReplay, input: &[f64]) -> Vec<f64> {
    input
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if replay.probability() == 0. {
                return x;
            }
            let word = clumsy_compute::rng::block(replay.seed(), replay.stream(), i as u64 / 4)[i % 4];
            if word as f64 / 4_294_967_296. < replay.probability() {
                0.
            } else if dtype == DType::F32 {
                ((x as f32) * ((1. / (1. - replay.probability())) as f32)) as f64
            } else {
                x / (1. - replay.probability())
            }
        })
        .collect()
}
async fn classes(actual: &Tensor, expected: &[f64]) -> Result<()> {
    let got = values(actual).await?;
    assert_eq!(got.len(), expected.len());
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "NaN at {i}: {a}");
        } else if b == 0. && matches!(actual.device(), clumsy_tensor::DeviceRef::Cpu) {
            assert_eq!(a.to_bits(), b.to_bits(), "zero sign at {i}");
        } else {
            assert_eq!(a, b, "class/value at {i}");
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_dropout_replay_and_higher_orders() -> Result<()> {
    dropout(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn dropout(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let data = [f64::NAN, 1., f64::INFINITY, -0., 0., -1., f64::NEG_INFINITY, 2., -2.];
        let x = make(dtype, &data, &[9], device).await?.with_grad()?;
        let v = strided(dtype, &data, &[9], device).await?.with_grad()?;
        for p in [0., 0.3, 1. - 2f64.powi(-40), 1.] {
            let replay = DropoutReplay::new(0x12345678_9abcdef0, 0xfedcba98_76543210, 9, p)?;
            let y = replay.apply(&x).await?;
            let expected = replay_reference(dtype, replay, &data);
            classes(&jvp(&[&y], &[&x], &[&v], REJECT).await?.remove(0), &expected).await?;
            classes(&jvp_graph(&[&y], &[&x], &[&v], REJECT).await?.remove(0), &expected).await?;
        }
        let data = [0.25, -0.5, 1.25, -1.5, 0.75, 2.];
        let direction = [1., -2., 0.5, 0.25, -0.75, 1.5];
        let x = make(dtype, &data, &[2, 3], device).await?.with_grad()?;
        let v = strided(dtype, &direction, &[2, 3], device).await?.with_grad()?;
        let rng = Rng::new(73);
        let shared = rng.clone();
        shared.dropout(&x.detach(), 0.3).await?;
        let (y, replay) = rng.dropout(&x, 0.3).await?;
        shared.dropout(&x.detach(), 0.3).await?;
        assert_eq!(replay.stream(), 1);
        assert_eq!(rng.position(), 3);
        let expected = replay_reference(dtype, replay, &direction);
        let c = replay_reference(dtype, replay, &[1.; 6]);
        let tangent = modes(&y, &[&x], &[&v], &expected).await?;
        close(
            &values(
                &vjp(&[(&tangent, &creation::ones_like(&tangent).await?)], &[&v], REJECT)
                    .await?
                    .remove(0),
            )
            .await?,
            &c,
            tol(dtype),
        );
        for old in [0., f64::NAN, f64::INFINITY] {
            let seed = make(dtype, &[old; 6], &[2, 3], device).await?.with_grad()?;
            let backward = vjp_graph(&[(&y, &seed)], &[&x], REJECT).await?.remove(0);
            modes(&backward, &[&seed], &[&v], &expected).await?;
        }
        let zero = x.sub(&x.detach()).await?;
        let tangent = modes(&y, &[&x], &[&zero], &[0.; 6]).await?;
        close(
            &values(
                &vjp(&[(&tangent, &creation::ones_like(&tangent).await?)], &[&x], REJECT)
                    .await?
                    .remove(0),
            )
            .await?,
            &c,
            tol(dtype),
        );
        let mut current = y.mul(&y).await?.mul(&y).await?.sum(.., false).await?;
        for order in 1..=4 {
            current = jvp_graph(&[&current], &[&x], &[&v], ConstantOutputs::Allow)
                .await?
                .remove(0);
            let expected = (0..6)
                .map(|i| match order {
                    1 => 3. * c[i].powi(3) * data[i] * data[i] * direction[i],
                    2 => 6. * c[i].powi(3) * data[i] * direction[i] * direction[i],
                    3 => 6. * c[i].powi(3) * direction[i].powi(3),
                    _ => 0.,
                })
                .sum::<f64>();
            close(&values(&current).await?, &[expected], tol(dtype) * 6.);
        }
        assert_eq!(rng.position(), 3);
        assert_eq!(shared.position(), 3);
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_composed_training_hvp_and_fourth_order() -> Result<()> {
    composition(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn composition(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let x = make(dtype, &[0.; 3], &[3], device).await?.with_grad()?;
        let v = make(dtype, &[1., -2., 1.], &[3], device).await?;
        let w = creation::ones_like(&x).await?;
        let b = make(dtype, &[0.; 3], &[3], device).await?;
        let label = Tensor::from_slice_on(&[1u32], &[], device).await?;
        let rng = Rng::new(0);
        let (y, replay) = rng.dropout(&layer_norm(&x, &w, &b, 1.).await?, 0.5).await?;
        close(&replay_reference(dtype, replay, &[1.; 3]), &[0., 2., 2.], 0.);
        let mut current = cross_entropy(&y, &label, -1, Reduction::Mean).await?;
        for expected in [10. / 3., 56. / 9., -700. / 27., -5600. / 27.] {
            current = jvp_graph(&[&current], &[&x], &[&v], REJECT).await?.remove(0);
            close(&values(&current).await?, &[expected], tol(dtype) * 6.);
        }
        assert_eq!(rng.position(), 1);
        let data = [0.25, -0.5, 1.25, -1.5, 0.75, 2.];
        let weights = [1.5, -0.75, 2.];
        let bias = [0.125, -0.25, 0.5];
        let direction = [0.25, -0.5, 1.5, 0.75, -1., 0.5];
        let wz = [-0.25, 0.5, 1.];
        let bz = [1., 2., -1.];
        let x = make(dtype, &data, &[2, 3], device).await?.with_grad()?;
        let w = make(dtype, &weights, &[3], device).await?.with_grad()?;
        let b = make(dtype, &bias, &[3], device).await?.with_grad()?;
        let v = make(dtype, &direction, &[2, 3], device).await?;
        let z = make(dtype, &wz, &[3], device).await?;
        let bv = make(dtype, &bz, &[3], device).await?;
        let labels = Tensor::from_slice_on(&[1u32, 2], &[2], device).await?;
        let replay = DropoutReplay::new(73, 1, 6, 0.3)?;
        let model = async |x: &Tensor, w: &Tensor, b: &Tensor| {
            cross_entropy(
                &replay.apply(&layer_norm(x, w, b, 0.25).await?).await?,
                &labels,
                -1,
                Reduction::Mean,
            )
            .await
        };
        let loss = model(&x, &w, &b).await?;
        let inputs = [&x, &w, &b];
        let dirs = [&v, &z, &bv];
        let gradients = grad_graph(&loss, &inputs).await?;
        let forward = jvp_graph(&gradients.iter().collect::<Vec<_>>(), &inputs, &dirs, REJECT).await?;
        let reverse = hvp_graph(&loss, &inputs, &dirs).await?;
        for (a, b) in forward.iter().zip(reverse) {
            close(&values(a).await?, &values(&b).await?, tol(dtype) * 5.);
        }
        let step = if dtype == DType::F32 { 1. / 256. } else { 1e-5 };
        let shifted = async |sign: f64| -> Result<Vec<Vec<f64>>> {
            let shift = |a: &[f64], d: &[f64]| a.iter().zip(d).map(|(a, d)| a + sign * step * d).collect::<Vec<_>>();
            let x = make(dtype, &shift(&data, &direction), &[2, 3], device)
                .await?
                .with_grad()?;
            let w = make(dtype, &shift(&weights, &wz), &[3], device).await?.with_grad()?;
            let b = make(dtype, &shift(&bias, &bz), &[3], device).await?.with_grad()?;
            let mut result = Vec::new();
            for value in grad(&model(&x, &w, &b).await?, &[&x, &w, &b]).await? {
                result.push(values(&value).await?);
            }
            Ok(result)
        };
        let plus = shifted(1.).await?;
        let minus = shifted(-1.).await?;
        for (i, (plus, minus)) in plus.iter().zip(minus).enumerate() {
            let finite: Vec<_> = plus.iter().zip(minus).map(|(a, b)| (a - b) / (2. * step)).collect();
            close(
                &values(&forward[i]).await?,
                &finite,
                if dtype == DType::F32 { 4e-3 } else { 3e-8 },
            );
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_empty_singleton_saved_labels_and_admission_boundaries() -> Result<()> {
    boundaries(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn boundaries(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        for shape in [[0, 3], [2, 0], [0, 0]] {
            let x = make(dtype, &[], &shape, device).await?.with_grad()?;
            let w = make(dtype, &vec![1.; shape[1]], &[shape[1]], device)
                .await?
                .with_grad()?;
            let b = w.detach().with_grad()?;
            let v = creation::ones_like(&x).await?;
            let z = creation::ones_like(&w).await?;
            for y in [
                x.softmax(-1).await?,
                layer_norm(&x, &w, &b, 0.25).await?,
                rms_norm(&x, &w, 0.25).await?,
                DropoutReplay::new(73, 0, 0, 0.3)?.apply(&x).await?,
            ] {
                modes(&y, &[&x, &w, &b], &[&v, &z, &z], &[]).await?;
            }
            if shape[0] == 0 {
                let label = Tensor::from_slice_on(&[] as &[u32], &[0], device).await?;
                modes(
                    &cross_entropy(&x, &label, -1, Reduction::None).await?,
                    &[&x],
                    &[&v],
                    &[],
                )
                .await?;
                let loss = cross_entropy(&x, &label, -1, Reduction::Mean).await?;
                for value in [
                    jvp(&[&loss], &[&x], &[&v], REJECT).await?.remove(0),
                    jvp_graph(&[&loss], &[&x], &[&v], REJECT).await?.remove(0),
                ] {
                    assert!(values(&value).await?[0].is_nan());
                }
            }
        }
        let x = make(dtype, &[2., -3.], &[2, 1], device).await?.with_grad()?;
        let v = make(dtype, &[-0., -0.], &[2, 1], device).await?;
        let labels = Tensor::from_slice_on(&[0u32, 0], &[2], device).await?;
        for graph in [false, true] {
            let run = async |y: &Tensor| {
                if graph {
                    jvp_graph(&[y], &[&x], &[&v], REJECT).await
                } else {
                    jvp(&[y], &[&x], &[&v], REJECT).await
                }
            };
            classes(&run(&x.softmax(-1).await?).await?.remove(0), &[-0., -0.]).await?;
            classes(
                &run(&cross_entropy(&x, &labels, -1, Reduction::None).await?)
                    .await?
                    .remove(0),
                &[0., 0.],
            )
            .await?;
        }
        let w = make(dtype, &[3.], &[1], device).await?.with_grad()?;
        let b = w.detach().with_grad()?;
        let db = creation::ones_like(&w).await?;
        modes(
            &layer_norm(&x, &w, &b, 0.25).await?,
            &[&x, &w, &b],
            &[&creation::ones_like(&x).await?, &db, &db],
            &[1., 1.],
        )
        .await?;
        // Saved labels stay live: the fused kernels turn an invalid class into
        // NaN rows, while the second-order input tangent revalidates the labels
        // it masks with and rejects a class changed after recording.
        let x = make(dtype, &[0.; 3], &[3], device).await?.with_grad()?;
        let v = make(dtype, &[1., -2., 1.], &[3], device).await?;
        let mut label = TensorMut::from_slice_on(&[1u32], &[], device).await?;
        let y = cross_entropy(&x, &label, -1, Reduction::Mean).await?;
        let seed = creation::ones_like(&y).await?.with_grad()?;
        let k = vjp_graph(&[(&y, &seed)], &[&x], REJECT).await?.remove(0);
        for graph in [false, true] {
            let run = async |output: &Tensor, inputs: &[&Tensor], dirs: &[&Tensor]| {
                if graph {
                    jvp_graph(&[output], inputs, dirs, REJECT).await
                } else {
                    jvp(&[output], inputs, dirs, REJECT).await
                }
            };
            close(
                &values(&run(&k, &[&x], &[&v]).await?.remove(0)).await?,
                &[1. / 3., -2. / 3., 1. / 3.],
                tol(dtype),
            );
        }
        label.fill(99u32).await?;
        for graph in [false, true] {
            let run = async |output: &Tensor, inputs: &[&Tensor], dirs: &[&Tensor]| {
                if graph {
                    jvp_graph(&[output], inputs, dirs, REJECT).await
                } else {
                    jvp(&[output], inputs, dirs, REJECT).await
                }
            };
            assert!(values(&run(&y, &[&x], &[&v]).await?.remove(0)).await?[0].is_nan());
            assert!(
                values(
                    &run(&k, &[&seed], &[&creation::ones_like(&seed).await?])
                        .await?
                        .remove(0)
                )
                .await?
                .iter()
                .all(|x| x.is_nan())
            );
            let error = run(&k, &[&x], &[&v]).await.unwrap_err();
            assert!(format!("{error:#}").contains("index_select"), "{error:#}");
        }
        let wrong =
            creation::ones_like(&x)
                .await?
                .with_grad_dtype(if dtype == DType::F32 { DType::F64 } else { DType::F32 });
        if matches!(device, Device::Cpu) {
            let wrong = wrong?;
            let error = jvp_graph(&[&x.softmax(-1).await?], &[&x], &[&wrong], REJECT)
                .await
                .unwrap_err();
            assert!(format!("{error:#}").contains("matching primal and cotangent dtypes"));
        } else {
            assert!(format!("{:#}", wrong.unwrap_err()).contains("gradient leaf is not implemented for F64"));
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

fn probabilities(row: &[f64]) -> Vec<f64> {
    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let p: Vec<_> = row.iter().map(|x| (x - max).exp()).collect();
    let sum = p.iter().sum::<f64>();
    p.iter().map(|p| p / sum).collect()
}
#[clumsy_compute_macros::test]
async fn cpu_wide_softmax_derivatives() -> Result<()> {
    let device = &Device::Cpu;
    for dtype in [DType::F32, DType::F64] {
        let persistent = if dtype == DType::F32 { 2048 } else { 1024 };
        for cols in [persistent, persistent + 1, 4096, 4097, 9216, 9217, 16384, 16385] {
            let shape = [3, cols];
            let data: Vec<_> = (0..3 * cols)
                .map(|i| {
                    let row = i / cols;
                    let col = i % cols;
                    if row == 0 {
                        0.
                    } else {
                        ((col * (17 + row * 12) + row) % 127) as f64 / 16. - 4.
                    }
                })
                .collect();
            // Different inactive rows test isolation; width-scaled seeds keep
            // nonzero derivatives large enough to exercise the existing tolerance.
            let incoming: Vec<_> = (0..3 * cols)
                .map(|i| {
                    if i / cols == 0 {
                        0.
                    } else {
                        ((i % cols * 7 + i / cols) % 17) as f64 * cols as f64 / 8. - cols as f64
                    }
                })
                .collect();
            let direction: Vec<_> = (0..3 * cols)
                .map(|i| {
                    if i / cols == 2 {
                        0.
                    } else {
                        (((i % cols * 11 + i / cols) % 19) as f64 - 9.) * cols as f64 / 8.
                    }
                })
                .collect();
            let x = make(dtype, &data, &shape, device).await?.with_grad()?;
            let g = strided(dtype, &incoming, &shape, device).await?;
            let v = strided(dtype, &direction, &shape, device).await?;
            let y = x.softmax(-1).await?;
            let mut reverse = Vec::new();
            let mut forward = Vec::new();
            for ((row, g), v) in data.chunks(cols).zip(incoming.chunks(cols)).zip(direction.chunks(cols)) {
                let p = probabilities(row);
                let gm = dot(&p, g);
                let vm = dot(&p, v);
                reverse.extend(p.iter().zip(g).map(|(p, g)| p * (g - gm)));
                forward.extend(p.iter().zip(v).map(|(p, v)| p * (v - vm)));
            }
            println!("SOFTMAX_WIDE {dtype:?} cols={cols}: strided seeds, independent VJP/JVP and row isolation");
            modes(&y, &[&x], &[&v], &forward).await?;
            for actual in [
                vjp(&[(&y, &g)], &[&x], REJECT).await?.remove(0),
                vjp_graph(&[(&y, &g)], &[&x], REJECT).await?.remove(0),
            ] {
                assert_eq!(actual.dtype(), dtype);
                assert!(actual.device().same_device(&x.device()));
                assert!(actual.layout().dims().eq(shape));
                close(&values(&actual).await?, &reverse, tol(dtype));
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_softmax_and_class_loss_calculus() -> Result<()> {
    softmax_loss(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn softmax_loss(device: &Device, dtypes: &[DType]) -> Result<()> {
    let data = [0.25, -0.5, 1.25, -1.5, 0.75, 2.];
    let direction = [0.5, -1., 2., 0.25, -0.75, 1.5];
    for &dtype in dtypes {
        let x = strided(dtype, &data, &[2, 3], device).await?.with_grad()?;
        let v = strided(dtype, &direction, &[2, 3], device).await?.with_grad()?;
        let mut soft = Vec::new();
        let mut loss = Vec::new();
        for (row, target) in [1usize, 2].into_iter().enumerate() {
            let p = probabilities(&data[row * 3..row * 3 + 3]);
            let d = &direction[row * 3..row * 3 + 3];
            let mean = dot(&p, d);
            soft.extend(p.iter().zip(d).map(|(p, d)| p * (d - mean)));
            loss.push(mean - d[target]);
        }
        modes(&x.softmax(-1).await?, &[&x], &[&v], &soft).await?;
        let labels = [
            Tensor::from_slice_on(&[1u8, 2], &[2], device).await?,
            Tensor::from_slice_on(&[1u16, 2], &[2], device).await?,
            Tensor::from_slice_on(&[1u32, 2], &[2], device).await?,
            Tensor::from_slice_on(&[1i64, 2], &[2], device).await?,
        ];
        let total = loss.iter().sum::<f64>();
        for label in &labels {
            let y = cross_entropy(&x, label, -1, Reduction::None).await?;
            let tangent = modes(&y, &[&x], &[&v], &loss).await?;
            for (reduction, expected) in [(Reduction::Mean, total / 2.), (Reduction::Sum, total)] {
                let reduced = cross_entropy(&x, label, -1, reduction).await?;
                modes(&reduced, &[&x], &[&v], &[expected]).await?;
            }
            let g = make(dtype, &[0.5, -1.25], &[2], device).await?;
            let reverse = vjp(&[(&y, &g)], &[&x], REJECT).await?.remove(0);
            close(
                &[dot(&values(&reverse).await?, &direction)],
                &[dot(&loss, &[0.5, -1.25])],
                tol(dtype),
            );
            close(
                &values(&vjp(&[(&tangent, &g)], &[&v], REJECT).await?.remove(0)).await?,
                &values(&reverse).await?,
                tol(dtype),
            );
        }
        let step = if dtype == DType::F32 { 1. / 256. } else { 1e-5 };
        let shifted = async |sign: f64| -> Result<Vec<f64>> {
            let data: Vec<_> = data.iter().zip(direction).map(|(x, v)| x + sign * step * v).collect();
            values(
                &cross_entropy(
                    &make(dtype, &data, &[2, 3], device).await?,
                    &labels[2],
                    -1,
                    Reduction::None,
                )
                .await?,
            )
            .await
        };
        let plus = shifted(1.).await?;
        let minus = shifted(-1.).await?;
        close(
            &plus
                .iter()
                .zip(minus)
                .map(|(a, b)| (a - b) / (2. * step))
                .collect::<Vec<_>>(),
            &loss,
            if dtype == DType::F32 { 5e-4 } else { 2e-9 },
        );
        let x = make(dtype, &[0.; 3], &[3], device).await?.with_grad()?;
        let v = make(dtype, &[1., -2., 1.], &[3], device).await?;
        let label = Tensor::from_slice_on(&[1u32], &[], device).await?;
        let mut soft = x.softmax(-1).await?;
        let mut loss = cross_entropy(&x, &label, -1, Reduction::Mean).await?;
        for expected in [
            [1. / 3., -2. / 3., 1. / 3.],
            [-1. / 3., 2. / 3., -1. / 3.],
            [-1., 2., -1.],
        ] {
            soft = jvp_graph(&[&soft], &[&x], &[&v], REJECT).await?.remove(0);
            close(&values(&soft).await?, &expected, tol(dtype) * 3.);
        }
        for expected in [2., 2., -2., -6.] {
            loss = jvp_graph(&[&loss], &[&x], &[&v], REJECT).await?.remove(0);
            close(&values(&loss).await?, &[expected], tol(dtype) * 4.);
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_private_loss_joint_and_actual_seed_history() -> Result<()> {
    private_loss(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn private_loss(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let x = make(dtype, &[0.; 3], &[3], device).await?.with_grad()?;
        let v = make(dtype, &[1., -2., 1.], &[3], device).await?.with_grad()?;
        let label = Tensor::from_slice_on(&[1u32], &[], device).await?;
        let y = cross_entropy(&x, &label, -1, Reduction::Mean).await?;
        let seed = make(dtype, &[2.], &[], device).await?.with_grad()?;
        let ds = make(dtype, &[3.], &[], device).await?.with_grad()?;
        let k = vjp_graph(&[(&y, &seed)], &[&x], REJECT).await?.remove(0);
        modes(&k, &[&x], &[&v], &[2. / 3., -4. / 3., 2. / 3.]).await?;
        modes(&k, &[&seed], &[&ds], &[1., -2., 1.]).await?;
        let first = modes(&k, &[&x, &seed], &[&v, &ds], &[5. / 3., -10. / 3., 5. / 3.]).await?;
        let second = jvp_graph(&[&first], &[&x, &seed], &[&v, &ds], REJECT).await?.remove(0);
        close(&values(&second).await?, &[4. / 3., -8. / 3., 4. / 3.], tol(dtype) * 3.);
        for old in [0., f64::NAN, f64::INFINITY] {
            let seed = make(dtype, &[old], &[], device).await?.with_grad()?;
            let k = vjp_graph(&[(&y, &seed)], &[&x], REJECT).await?.remove(0);
            let first = modes(&k, &[&seed], &[&ds], &[1., -2., 1.]).await?;
            close(
                &values(&jvp_graph(&[&first], &[&x], &[&v], REJECT).await?.remove(0)).await?,
                &[1., -2., 1.],
                tol(dtype),
            );
            close(
                &values(&vjp(&[(&first, &v)], &[&ds], REJECT).await?.remove(0)).await?,
                &[2.],
                tol(dtype),
            );
        }
        let dependent = x
            .sum(.., false)
            .await?
            .add(&make(dtype, &[2.], &[], device).await?)
            .await?;
        let k = vjp_graph(&[(&y, &dependent)], &[&x], REJECT).await?.remove(0);
        let axis = make(dtype, &[1., 0., 0.], &[3], device).await?;
        modes(&k, &[&x], &[&axis], &[7. / 9., -8. / 9., 1. / 9.]).await?;
        let zero = modes(&y, &[&x], &[&x], &[0.]).await?;
        close(
            &values(&grad(&zero, &[&x]).await?.remove(0)).await?,
            &[1. / 3., -2. / 3., 1. / 3.],
            tol(dtype),
        );
    }
    Ok(())
}
async fn norm(layer: bool, x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    if layer {
        layer_norm(x, w, b, 0.25).await
    } else {
        rms_norm(x, w, 0.25).await
    }
}
// Independent projector calculus using powers of the denominator, not row recipes.
#[allow(clippy::too_many_arguments)] // Keep the independent oracle's primal, seed and direction inputs explicit.
fn norm_reference(
    layer: bool,
    x: &[f64],
    w: &[f64],
    g: &[f64],
    v: &[f64],
    z: &[f64],
    bv: &[f64],
    eps: f64,
) -> (Vec<f64>, [Vec<f64>; 3]) {
    let n = w.len();
    let count = n as f64;
    let mut tangent = vec![0.; x.len()];
    let mut hessian = [vec![0.; x.len()], vec![0.; n], vec![0.; n]];
    for at in (0..x.len()).step_by(n) {
        let xs = &x[at..at + n];
        let vs = &v[at..at + n];
        let gs = &g[at..at + n];
        let mean = if layer { xs.iter().sum::<f64>() / count } else { 0. };
        let vmean = if layer { vs.iter().sum::<f64>() / count } else { 0. };
        let c: Vec<_> = xs.iter().map(|x| x - mean).collect();
        let u: Vec<_> = vs.iter().map(|v| v - vmean).collect();
        let a: Vec<_> = gs.iter().zip(w).map(|(g, w)| g * w).collect();
        let az: Vec<_> = gs.iter().zip(z).map(|(g, z)| g * z).collect();
        let amean = if layer { a.iter().sum::<f64>() / count } else { 0. };
        let zmean = if layer { az.iter().sum::<f64>() / count } else { 0. };
        let r = (dot(&c, &c) / count + eps).sqrt();
        let r3 = r * r * r;
        let r5 = r3 * r * r;
        let s = dot(&c, &a);
        let t = dot(&c, &u);
        let ua = dot(&u, &a);
        let sz = dot(&c, &az);
        for i in 0..n {
            let q = a[i] - amean;
            let jac = u[i] / r - c[i] * t / (count * r3);
            tangent[at + i] = w[i] * jac + z[i] * c[i] / r + if layer { bv[i] } else { 0. };
            hessian[0][at + i] = -(q * t + u[i] * s + c[i] * ua) / (count * r3)
                + 3. * c[i] * s * t / (count * count * r5)
                + (az[i] - zmean) / r
                - c[i] * sz / (count * r3);
            hessian[1][i] += gs[i] * jac;
        }
    }
    (tangent, hessian)
}
#[clumsy_compute_macros::test]
async fn cpu_normalization_joint_calculus() -> Result<()> {
    normalization(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn normalization(device: &Device, dtypes: &[DType]) -> Result<()> {
    let data = [0.25, -0.5, 1.25, -1.5, 0.75, 2.];
    let weights = [1.5, -0.75, 2.];
    let bias = [0.125, -0.25, 0.5];
    let incoming = [0.5, -1., 2., -0.75, 1.25, -0.5];
    let direction = [0.25, -0.5, 1.5, 0.75, -1., 0.5];
    let wz = [-0.25, 0.5, 1.];
    let bz = [1., 2., -1.];
    for &dtype in dtypes {
        let x = strided(dtype, &data, &[2, 3], device).await?.with_grad()?;
        let w = make(dtype, &weights, &[3], device).await?.with_grad()?;
        let b = make(dtype, &bias, &[3], device).await?.with_grad()?;
        let v = strided(dtype, &direction, &[2, 3], device).await?.with_grad()?;
        let z = make(dtype, &wz, &[3], device).await?.with_grad()?;
        let bv = make(dtype, &bz, &[3], device).await?.with_grad()?;
        let g = make(dtype, &incoming, &[2, 3], device).await?;
        for layer in [false, true] {
            let inputs = if layer { vec![&x, &w, &b] } else { vec![&x, &w] };
            let dirs = if layer { vec![&v, &z, &bv] } else { vec![&v, &z] };
            let y = norm(layer, &x, &w, &b).await?;
            let (expected, hessian) = norm_reference(layer, &data, &weights, &incoming, &direction, &wz, &bz, 0.25);
            let tangent = modes(&y, &inputs, &dirs, &expected).await?;
            let reverse = vjp(&[(&y, &g)], &inputs, REJECT).await?;
            let mut paired = 0.;
            for (r, d) in reverse.iter().zip(&dirs) {
                paired += dot(&values(r).await?, &values(d).await?);
            }
            close(&[dot(&expected, &incoming)], &[paired], tol(dtype));
            let direction_reverse = vjp(&[(&tangent, &g)], &dirs, REJECT).await?;
            for (a, b) in direction_reverse.iter().zip(&reverse) {
                close(&values(a).await?, &values(b).await?, tol(dtype));
            }
            let loss = y.mul(&g).await?.sum(.., false).await?;
            let gradients = grad_graph(&loss, &inputs).await?;
            let forward = jvp_graph(
                &gradients.iter().collect::<Vec<_>>(),
                &inputs,
                &dirs,
                ConstantOutputs::Allow,
            )
            .await?;
            let reverse_hvp = hvp_graph(&loss, &inputs, &dirs).await?;
            for (i, (a, b)) in forward.iter().zip(&reverse_hvp).enumerate() {
                close(&values(a).await?, &hessian[i], tol(dtype) * 3.);
                close(&values(a).await?, &values(b).await?, tol(dtype) * 3.);
            }
            let step = if dtype == DType::F32 { 1. / 256. } else { 1e-5 };
            let shifted = async |sign: f64| -> Result<Vec<f64>> {
                let shift =
                    |a: &[f64], d: &[f64]| a.iter().zip(d).map(|(a, d)| a + sign * step * d).collect::<Vec<_>>();
                values(
                    &norm(
                        layer,
                        &make(dtype, &shift(&data, &direction), &[2, 3], device).await?,
                        &make(dtype, &shift(&weights, &wz), &[3], device).await?,
                        &make(dtype, &shift(&bias, &bz), &[3], device).await?,
                    )
                    .await?,
                )
                .await
            };
            let plus = shifted(1.).await?;
            let minus = shifted(-1.).await?;
            close(
                &plus
                    .iter()
                    .zip(minus)
                    .map(|(a, b)| (a - b) / (2. * step))
                    .collect::<Vec<_>>(),
                &expected,
                if dtype == DType::F32 { 8e-4 } else { 2e-9 },
            );
            // A numerical-zero incoming direction still carries its own derivative.
            let zero = x.sub(&x.detach()).await?;
            let tangent = modes(&y, &[&x], &[&zero], &[0.; 6]).await?;
            let actual = vjp(&[(&tangent, &g)], &[&x], REJECT).await?.remove(0);
            close(&values(&actual).await?, &values(&reverse[0]).await?, tol(dtype) * 3.);
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_normalization_isolation_and_zero_hessian() -> Result<()> {
    norm_history(&Device::Cpu, &[DType::F32, DType::F64]).await
}
async fn norm_history(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let w = make(dtype, &[2., 3.], &[2], device).await?;
        let b = make(dtype, &[0.; 2], &[2], device).await?;
        let v = make(dtype, &[1., 0.], &[2], device).await?;
        for (layer, data, eps, expected) in [
            (true, [1., 1.], 1., [1., -1.5]),
            (false, [1., 2.], 1.5, [0.875, -0.375]),
        ] {
            let x = make(dtype, &data, &[2], device).await?.with_grad()?;
            let y = if layer {
                layer_norm(&x, &w, &b, eps).await?
            } else {
                rms_norm(&x, &w, eps).await?
            };
            modes(&y, &[&x], &[&v], &expected).await?;
        }
        let bad = make(dtype, &[f64::NAN; 6], &[2, 3], device).await?.with_grad()?;
        let w = make(dtype, &[f64::NAN; 3], &[3], device).await?.with_grad()?;
        let b = w.detach().with_grad()?;
        let db = make(dtype, &[1., -2., 3.], &[3], device).await?.with_grad()?;
        let y = layer_norm(&bad, &w, &b, f64::NAN).await?;
        let tangent = modes(&y, &[&b], &[&db], &[1., -2., 3., 1., -2., 3.]).await?;
        close(
            &values(
                &vjp(&[(&tangent, &creation::ones_like(&tangent).await?)], &[&db], REJECT)
                    .await?
                    .remove(0),
            )
            .await?,
            &[2.; 3],
            0.,
        );
        let x = make(dtype, &[1., 2., 3., 2., 3., 4.], &[2, 3], device)
            .await?
            .with_grad()?;
        for layer in [false, true] {
            let y = norm(layer, &x, &w, &b).await?;
            let expected = norm_reference(
                layer,
                &values(&x).await?,
                &[0.; 3],
                &[0.; 6],
                &[0.; 6],
                &[1., -2., 3.],
                &[0.; 3],
                0.25,
            )
            .0;
            modes(&y, &[&w], &[&db], &expected).await?;
        }
        let w = make(dtype, &[1.5, -0.75, 2.], &[3], device).await?;
        let b = make(dtype, &[0.; 3], &[3], device).await?;
        let g = make(dtype, &[1., -2., 0.5], &[3], device).await?;
        let v = make(dtype, &[1., -2., 1.], &[3], device).await?;
        for layer in [false, true] {
            let x = make(dtype, &[if layer { 2. } else { 0. }; 3], &[3], device)
                .await?
                .with_grad()?;
            let mut current = norm(layer, &x, &w, &b).await?.mul(&g).await?.sum(.., false).await?;
            for (order, expected) in [-1., 0., 24.].into_iter().enumerate() {
                current = jvp_graph(&[&current], &[&x], &[&v], REJECT).await?.remove(0);
                close(&values(&current).await?, &[expected], tol(dtype) * 3.);
                if order == 1 {
                    assert!(current.requires_grad(), "zero Hessian must retain third-order history");
                }
            }
        }
    }
    Ok(())
}
