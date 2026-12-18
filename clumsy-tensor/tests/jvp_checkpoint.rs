use clumsy_tensor::operation::creation;
#[path = "common/unsupported.rs"]
mod unsupported;
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad,
    grad_graph,
    hvp,
    jvp,
    jvp_graph,
    vjp_graph,
};
use clumsy_tensor::operation::checkpoint::region;
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    Conv2dConfig,
    DType,
    Device,
    DynLayout,
    GradientSpec,
    OutputSpec,
    Pool2dConfig,
    Result,
    Tensor,
    ValueSpec,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;

async fn make(dtype: DType, device: &Device, values: &[f64], shape: &[usize]) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&values.iter().map(|&x| x as f32).collect::<Vec<_>>(), shape, device).await,
        DType::F64 => Tensor::from_slice_on(values, shape, device).await,
        _ => unreachable!(),
    }
}
fn spec(dtype: DType, device: &Device, shape: &[usize]) -> Result<OutputSpec> {
    Ok(match dtype {
        DType::F32 => OutputSpec {
            value: ValueSpec::dense::<f32>(shape, device.clone())?,
            cotangent: Some(GradientSpec::dense::<f32>(shape, device.clone())?),
        },
        DType::F64 => OutputSpec {
            value: ValueSpec::dense::<f64>(shape, device.clone())?,
            cotangent: Some(GradientSpec::dense::<f64>(shape, device.clone())?),
        },
        _ => unreachable!(),
    })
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

async fn admission(device: &Device, dtypes: &[DType]) -> Result<()> {
    let mut failures = Vec::new();
    for &dtype in dtypes {
        let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
        let a = x.sqr().await?;
        let one = creation::ones_like(&x).await?;
        let [nonleaf] = region(&[a], [spec(dtype, device, &[])?], async |[a]: &[Tensor; 1]| {
            Ok([a.sqr().await?])
        })
        .await?;
        let [repeated] = region(
            &[x.clone(), x.clone()],
            [spec(dtype, device, &[])?],
            async |[a, b]: &[Tensor; 2]| Ok([a.mul(b).await?]),
        )
        .await?;
        for (name, y, first, second) in [("nonleaf", &nonleaf, 32., 48.), ("repeated", &repeated, 4., 2.)] {
            for mode in 0..3 {
                let result = match mode {
                    0 => grad_graph(y, &[&x]).await,
                    1 => jvp(&[y], &[&x], &[&one], REJECT).await,
                    _ => jvp_graph(&[y], &[&x], &[&one], REJECT).await,
                };
                match result {
                    Ok(result) => {
                        assert_eq!(values(&result[0]).await?, [first]);
                        if mode == 1 {
                            assert!(!result[0].requires_grad());
                        } else {
                            assert_eq!(values(&grad(&result[0], &[&x]).await?[0]).await?, [second]);
                        }
                    }
                    Err(error) => {
                        let error = format!("{dtype:?}/{name}/mode{mode}: {error:#}");
                        eprintln!("{error}");
                        failures.push(error);
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} checkpoint derivative capability failures",
        failures.len()
    );
    Ok(())
}

const ALLOW: ConstantOutputs = ConstantOutputs::Allow;
async fn modes(y: &Tensor, inputs: &[&Tensor], directions: &[&Tensor], want: &[f64]) -> Result<Tensor> {
    let plain = jvp(&[y], inputs, directions, REJECT).await?.remove(0);
    let graph = clumsy_tensor::no_grad(async { jvp_graph(&[y], inputs, directions, REJECT).await })
        .await?
        .remove(0);
    assert!(!plain.requires_grad());
    assert!(plain.device().same_device(&y.device()) && graph.device().same_device(&y.device()));
    assert_eq!(values(&plain).await?, want);
    assert_eq!(values(&graph).await?, want);
    Ok(graph)
}

async fn history(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
        let one = creation::ones_like(&x).await?;
        let [y] = region(
            std::array::from_ref(&x),
            [spec(dtype, device, &[])?],
            async |[x]: &[Tensor; 1]| Ok([x.cube().await?]),
        )
        .await?;
        let dependent = x.sqr().await?;
        let t = modes(&y, &[&x], &[&dependent], &[48.]).await?;
        assert_eq!(values(&grad(&t, &[&x]).await?[0]).await?, [96.]);
        let g = clumsy_tensor::no_grad(async { vjp_graph(&[(&y, &dependent)], &[&x], REJECT).await })
            .await?
            .remove(0);
        assert_eq!(values(&g).await?, [48.]);
        assert_eq!(values(&grad(&g, &[&x]).await?[0]).await?, [96.]);
        let g = vjp_graph(&[(&y, &y.sqr().await?)], &[&x], REJECT).await?.remove(0);
        assert_eq!(values(&g).await?, [768.]);
        assert_eq!(values(&grad(&g, &[&x]).await?[0]).await?, [3072.]);
        let t = modes(&y, &[&x], &[&y], &[96.]).await?;
        assert_eq!(values(&grad(&t, &[&x]).await?[0]).await?, [240.]);
        let zero = x.sub(&x.detach()).await?;
        let t = modes(&y, &[&x], &[&zero], &[0.]).await?;
        assert_eq!(values(&grad(&t, &[&x]).await?[0]).await?, [12.]);
        let s = make(dtype, device, &[3.], &[]).await?.with_grad()?;
        let g = vjp_graph(&[(&y, &s.sqr().await?)], &[&x], REJECT).await?.remove(0);
        assert_eq!(values(&g).await?, [108.]);
        assert_eq!(values(&grad(&g, &[&s]).await?[0]).await?, [72.]);
        let g = vjp_graph(&[(&y, &s.sub(&s.detach()).await?)], &[&x], REJECT)
            .await?
            .remove(0);
        assert_eq!(values(&g).await?, [0.]);
        assert_eq!(values(&grad(&g, &[&s]).await?[0]).await?, [12.]);
        let v = make(dtype, device, &[5.], &[]).await?.with_grad()?;
        let t = modes(&y, &[&x], &[&v], &[60.]).await?;
        let g = grad(&t, &[&x, &v]).await?;
        assert_eq!(values(&g[0]).await?, [60.]);
        assert_eq!(values(&g[1]).await?, [12.]);
        let [mut y] = region(
            std::array::from_ref(&x),
            [spec(dtype, device, &[])?],
            async |[x]: &[Tensor; 1]| Ok([x.sqr().await?.sqr().await?]),
        )
        .await?;
        for expected in [32., 48., 48., 24., 0., 0.] {
            y = jvp_graph(&[&y], &[&x], &[&one], ALLOW).await?.remove(0);
            assert_eq!(values(&y).await?, [expected]);
        }
        assert!(!y.requires_grad());
    }
    Ok(())
}

async fn ports(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let x = make(dtype, device, &[2.], &[]).await?.with_grad()?;
        let a = x.sqr().await?;
        let d = make(dtype, device, &[3.], &[]).await?;
        let [y] = region(
            &[x.clone(), a.clone()],
            [spec(dtype, device, &[])?],
            async |[a, b]: &[Tensor; 2]| Ok([a.mul(b).await?]),
        )
        .await?;
        let g = grad_graph(&y, &[&x]).await?.remove(0);
        assert_eq!(values(&g).await?, [12.]);
        assert_eq!(values(&grad(&g, &[&x]).await?[0]).await?, [12.]);
        let t = modes(&y, &[&x], &[&d], &[36.]).await?;
        assert_eq!(values(&grad(&t, &[&x]).await?[0]).await?, [36.]);
        let alias = x.detach().with_grad()?;
        assert!(x.shares_storage(&alias));
        assert_ne!(x.id(), alias.id());
        let [y] = region(
            &[x.clone(), alias.clone()],
            [spec(dtype, device, &[])?],
            async |[a, b]: &[Tensor; 2]| Ok([a.mul(b).await?]),
        )
        .await?;
        let g = grad_graph(&y, &[&x, &alias]).await?;
        for g in &g {
            assert_eq!(values(g).await?, [2.]);
        }
        assert_eq!(values(&grad(&g[0], &[&alias]).await?[0]).await?, [1.]);
        modes(&y, &[&x], &[&d], &[6.]).await?;
        let [y] = region(
            &[x.clone(), x.detach()],
            [spec(dtype, device, &[])?],
            async |[a, b]: &[Tensor; 2]| Ok([a.mul(b).await?]),
        )
        .await?;
        let g = grad_graph(&y, &[&x]).await?.remove(0);
        assert_eq!(values(&g).await?, [2.]);
        assert_eq!(values(&vjp_graph(&[(&g, &d)], &[&x], ALLOW).await?[0]).await?, [0.]);
        let [y] = region(
            &[x.clone(), x.clone()],
            [spec(dtype, device, &[])?],
            async |[a, _]: &[Tensor; 2]| Ok([a.sqr().await?]),
        )
        .await?;
        assert_eq!(values(&grad_graph(&y, &[&x]).await?[0]).await?, [4.]);
        modes(&y, &[&x], &[&d], &[12.]).await?;
        let [p, q] = region(
            &[a],
            [spec(dtype, device, &[])?, spec(dtype, device, &[])?],
            async |[a]: &[Tensor; 1]| Ok([a.clone(), a.clone()]),
        )
        .await?;
        let s = make(dtype, device, &[3.], &[]).await?.with_grad()?;
        let g = vjp_graph(&[(&p, &s.sqr().await?), (&q, &s)], &[&x], REJECT)
            .await?
            .remove(0);
        assert_eq!(values(&g).await?, [48.]);
        let next = grad(&g, &[&x, &s]).await?;
        assert_eq!(values(&next[0]).await?, [24.]);
        assert_eq!(values(&next[1]).await?, [28.]);
        for t in jvp_graph(&[&p, &q], &[&x], &[&d], REJECT).await? {
            assert_eq!(values(&t).await?, [12.]);
        }
        // A replay port selected as its own input is an independent variable; duplicate
        // selections are still rejected.
        assert_eq!(
            values(&jvp(&[&p], &[&p], &[&d], REJECT).await?[0]).await?,
            values(&d).await?
        );
        assert!(vjp_graph(&[(&p, &d)], &[&x, &x], REJECT).await.is_err());
        // One slot selected while its sibling still feeds the loss, in either operand
        // order: the sibling's cotangent replays the region, the selected one does not.
        for (lhs, rhs) in [(&p, &q), (&q, &p)] {
            let loss = lhs.mul(rhs).await?;
            for slot in [&p, &q] {
                assert_eq!(values(&grad(&loss, &[slot]).await?[0]).await?, [4.]);
                assert_eq!(values(&grad_graph(&loss, &[slot]).await?[0]).await?, [4.]);
                assert_eq!(values(&hvp(&loss, &[slot], &[&d]).await?[0]).await?, [0.]);
                assert_eq!(values(&jvp(&[&loss], &[slot], &[&d], REJECT).await?[0]).await?, [12.]);
            }
            let both = grad(&loss, &[&p, &q]).await?;
            assert_eq!(values(&both[0]).await?, [4.]);
            assert_eq!(values(&both[1]).await?, [4.]);
        }
    }
    Ok(())
}

async fn domains(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let nan = make(dtype, device, &[f64::NAN], &[]).await?.with_grad()?;
        let finite = make(dtype, device, &[3.], &[]).await?.with_grad()?;
        let d = make(dtype, device, &[2.], &[]).await?.with_grad()?;
        let [y] = region(
            &[nan.clone(), finite],
            [spec(dtype, device, &[])?],
            async |[a, b]: &[Tensor; 2]| Ok([a.mul(b).await?]),
        )
        .await?;
        modes(&y, &[&nan], &[&d], &[6.]).await?;
        let x = make(dtype, device, &[99., 2., 99., 3., 99.], &[5])
            .await?
            .view(DynLayout::strided(&[2], &[2])?, 1)?
            .with_grad()?;
        let description = OutputSpec {
            value: ValueSpec::of(&x),
            cotangent: x.gradient_spec(),
        };
        let [y] = region(std::array::from_ref(&x), [description], async |[x]: &[Tensor; 1]| {
            Ok([x.clone()])
        })
        .await?;
        assert_eq!(y.layout(), x.layout());
        assert_eq!(y.start_offset(), 1);
        assert!(y.shares_storage(&x));
        let s = make(dtype, device, &[4., 5.], &[2]).await?.with_grad()?;
        let direction = s.sqr().await?;
        let t = modes(&y, &[&x], &[&direction], &[16., 25.]).await?;
        assert_eq!(
            values(&grad(&t.sum(.., false).await?, &[&s]).await?[0]).await?,
            [8., 10.]
        );
        let g = vjp_graph(&[(&y, &direction)], &[&x], REJECT).await?.remove(0);
        assert_eq!(
            values(&grad(&g.sum(.., false).await?, &[&s]).await?[0]).await?,
            [8., 10.]
        );
        let empty = make(dtype, device, &[], &[2, 0, 3]).await?.with_grad()?;
        let [y] = region(
            std::array::from_ref(&empty),
            [spec(dtype, device, &[2, 0, 3])?],
            async |[x]: &[Tensor; 1]| Ok([x.sqr().await?]),
        )
        .await?;
        let t = modes(&y, &[&empty], &[&creation::ones_like(&empty).await?], &[]).await?;
        assert!(t.requires_grad());
        assert_eq!(grad_graph(&y.sum(.., false).await?, &[&empty]).await?[0].numel(), 0);
        let scalar = make(dtype, device, &[2.], &[]).await?.with_grad()?;
        let [y] = region(
            std::array::from_ref(&scalar),
            [spec(dtype, device, &[0, 3])?],
            async |[x]: &[Tensor; 1]| x.broadcast_as(&[0, 3]).map(|y| [y]),
        )
        .await?;
        modes(&y, &[&scalar], &[&d], &[]).await?;
        assert_eq!(
            values(&grad_graph(&y.sum(.., false).await?, &[&scalar]).await?[0]).await?,
            [0.]
        );
        let [y] = region(
            &[x.clone(), scalar.clone()],
            [spec(dtype, device, &[2])?],
            async |[x, _]: &[Tensor; 2]| Ok([x.sqr().await?]),
        )
        .await?;
        let g = grad_graph(&y.sum(.., false).await?, &[&x, &scalar]).await?;
        assert_eq!(values(&g[1]).await?, [0.]);
        assert!(!g[1].requires_grad());
        let mask = Tensor::from_slice_on(&[1u8, 0], &[2], device).await?;
        let descriptions = [
            OutputSpec {
                value: ValueSpec::of(&mask),
                cotangent: None,
            },
            spec(dtype, device, &[2])?,
        ];
        let [discrete, y] = region(&[x.clone(), mask], descriptions, async |[x, mask]: &[Tensor; 2]| {
            Ok([mask.clone(), x.sqr().await?])
        })
        .await?;
        assert!(!discrete.requires_grad());
        modes(&y, &[&x], &[&creation::ones_like(&x).await?], &[4., 6.]).await?;
    }
    Ok(())
}

async fn spatial_model(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    spatial::avg_pool2d(
        &spatial::conv2d(x, w, Conv2dConfig::default()).await?.sqr().await?,
        Pool2dConfig {
            kernel: [2, 2],
            stride: [1, 1],
        },
    )
    .await?
    .sqr()
    .await?
    .sum(.., false)
    .await
}
async fn close(a: &Tensor, b: &Tensor) -> Result<()> {
    let tolerance = if a.dtype() == DType::F32 { 1e-4 } else { 1e-10 };
    assert!(a.layout().dims().eq(b.layout().dims()));
    for (a, b) in values(a).await?.into_iter().zip(values(b).await?) {
        assert!((a - b).abs() <= tolerance * b.abs().max(1.), "{a} != {b}");
    }
    Ok(())
}
async fn composition(device: &Device, dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let x = make(
            dtype,
            device,
            &[0.5, -1., 2., 1.5, -0.5, 0.25, 1., -2., 0.75],
            &[1, 1, 3, 3],
        )
        .await?
        .with_grad()?;
        let w = make(dtype, device, &[0.25, -0.5, 0.125, 0.75], &[1, 1, 2, 2])
            .await?
            .with_grad()?;
        let dx = x.sqr().await?;
        let dw = creation::ones_like(&w).await?.with_grad()?;
        let ordinary = spatial_model(&x, &w).await?;
        let [checkpoint] = region(
            &[x.clone(), w.clone()],
            [spec(dtype, device, &[])?],
            async |[x, w]: &[Tensor; 2]| Ok([spatial_model(x, w).await?]),
        )
        .await?;
        close(&checkpoint, &ordinary).await?;
        let inputs = [&x, &w];
        let directions = [&dx, &dw];
        for graph in [false, true] {
            let derivative = async |y: &Tensor| {
                if graph {
                    jvp_graph(&[y], &inputs, &directions, REJECT).await
                } else {
                    jvp(&[y], &inputs, &directions, REJECT).await
                }
            };
            close(&derivative(&checkpoint).await?[0], &derivative(&ordinary).await?[0]).await?;
        }
        let g = grad_graph(&checkpoint, &inputs).await?;
        let reference = grad_graph(&ordinary, &inputs).await?;
        for (a, b) in g.iter().zip(&reference) {
            close(a, b).await?;
        }
        let forward = jvp_graph(&g.iter().collect::<Vec<_>>(), &inputs, &directions, ALLOW).await?;
        let reverse = hvp(&ordinary, &inputs, &directions).await?;
        for (a, b) in forward.iter().zip(&reverse) {
            close(a, b).await?;
        }
        let reverse = hvp(&checkpoint, &inputs, &directions).await?;
        for (a, b) in forward.iter().zip(&reverse) {
            close(a, b).await?;
        }
        if !matches!(device, Device::Cpu) {
            let a = x.detach().to_device(&Device::Cpu).await?.with_grad()?;
            let b = w.detach().to_device(&Device::Cpu).await?.with_grad()?;
            let cpu = spatial_model(&a, &b).await?;
            let da = a.sqr().await?;
            let db = creation::ones_like(&b).await?;
            let selected = [&a, &b];
            let directions_cpu = [&da, &db];
            close(&checkpoint, &cpu).await?;
            let cpu_g = grad_graph(&cpu, &selected).await?;
            for (value, want) in g.iter().zip(&cpu_g) {
                close(value, want).await?;
            }
            for graph in [false, true] {
                let native = if graph {
                    jvp_graph(&[&checkpoint], &inputs, &directions, REJECT).await
                } else {
                    jvp(&[&checkpoint], &inputs, &directions, REJECT).await
                }?;
                let host = if graph {
                    jvp_graph(&[&cpu], &selected, &directions_cpu, REJECT).await
                } else {
                    jvp(&[&cpu], &selected, &directions_cpu, REJECT).await
                }?;
                close(&native[0], &host[0]).await?;
            }
            let cpu_h = hvp(&cpu, &selected, &directions_cpu).await?;
            for (value, want) in forward.iter().zip(&cpu_h) {
                close(value, want).await?;
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn checkpoint_graph_and_jvp_admission_preserve_boundary_history() -> Result<()> {
    admission(&Device::Cpu, &[DType::F32, DType::F64]).await
}
#[clumsy_compute_macros::test]
async fn actual_seed_direction_and_further_derivative_histories() -> Result<()> {
    history(&Device::Cpu, &[DType::F32, DType::F64]).await
}
#[clumsy_compute_macros::test]
async fn dependent_repeated_alias_frozen_and_identity_ports() -> Result<()> {
    ports(&Device::Cpu, &[DType::F32, DType::F64]).await
}
#[clumsy_compute_macros::test]
async fn absent_tangents_views_empty_and_nondifferentiable_slots() -> Result<()> {
    domains(&Device::Cpu, &[DType::F32, DType::F64]).await
}
#[clumsy_compute_macros::test]
async fn convolution_spatial_composition_matches_ordinary_hessian_products() -> Result<()> {
    composition(&Device::Cpu, &[DType::F32, DType::F64]).await
}

#[path = "jvp_checkpoint/replay.rs"]
mod replay;

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn native_checkpoint(device: Device) -> Result<()> {
    let dtypes = [DType::F32, DType::F64];
    admission(&device, &dtypes).await?;
    history(&device, &dtypes).await?;
    ports(&device, &dtypes).await?;
    domains(&device, &dtypes).await?;
    composition(&device, &dtypes).await?;
    replay::shared(&device, &dtypes).await?;
    replay::nested(&device, DType::F64).await?;
    replay::unsupported(&device, DType::F64).await?;
    replay::failures(&device, DType::F64).await?;
    device.synchronize().await?;
    Ok(())
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA"]
async fn cuda_checkpoint_graph_jvp() -> Result<()> {
    native_checkpoint(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP"]
async fn hip_checkpoint_graph_jvp() -> Result<()> {
    native_checkpoint(Device::hip(0)?).await
}
