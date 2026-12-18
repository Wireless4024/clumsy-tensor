//! Nonlinear order-four Taylor closure with independent power-series oracles.
use clumsy_compute::ops::{
    Policy,
    Sqrt,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    jet,
    jet_graph,
    vjp,
};
use clumsy_tensor::operation::checkpoint::region;
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::{
    DType,
    Device,
    GradientSpec,
    OutputSpec,
    Result,
    Tensor,
    ValueSpec,
};
use std::{
    cell::Cell,
    rc::Rc,
    time::{
        Duration,
        Instant,
    },
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
const ALLOW: ConstantOutputs = ConstantOutputs::Allow;
async fn make(dtype: DType, device: &Device, values: &[f64], dims: &[usize]) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&values.iter().map(|&x| x as f32).collect::<Vec<_>>(), dims, device).await,
        DType::F64 => Tensor::from_slice_on(values, dims, device).await,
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
    let tolerance = if value.dtype() == DType::F32 { 8e-5 } else { 3e-10 };
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (a - b).abs() <= tolerance * b.abs().max(1.),
            "coefficient element {i}: {a} != {b}"
        );
    }
    Ok(())
}
async fn later(value: &Tensor, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
    vjp(&[(value, &creation::ones_like(value).await?)], inputs, ALLOW).await
}
async fn request(
    graph: bool,
    primals: &[&Tensor],
    coefficients: &[&[&Tensor]],
    function: impl AsyncFnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
) -> Result<Vec<Vec<Tensor>>> {
    clumsy_tensor::no_grad(async {
        let result = if graph {
            jet_graph(primals, coefficients, REJECT, function).await
        } else {
            jet(primals, coefficients, REJECT, function).await
        }?;
        assert!(!primals[0].sqr().await?.requires_grad(), "ambient no_grad restored");
        Ok(result)
    })
    .await
}
const SCALARS: [[f64; 5]; 7] = [
    [1., 1., 1.5, 7. / 6., 25. / 24.],
    [0., 1., 0.5, -2. / 3., 0.25],
    [1., 0.5, 3. / 8., -3. / 16., 3. / 128.],
    [1., -0.5, -1. / 8., 7. / 16., -37. / 128.],
    [1., -1., 0., 1., -1.],
    [0., 1., 1., -1. / 6., -0.5],
    [1., 0., -0.5, -1., -11. / 24.],
];
async fn scalar_tuple(dtype: DType, device: &Device, graph: bool) -> Result<()> {
    let x = make(dtype, device, &[0.], &[]).await?.with_grad()?;
    let a = make(dtype, device, &[1.], &[]).await?.with_grad()?;
    let b = make(dtype, device, &[1.], &[]).await?.with_grad()?;
    let zero = make(dtype, device, &[0.], &[]).await?;
    let calls = Cell::new(0);
    let result = request(graph, &[&x], &[&[&a, &b, &zero, &zero]], async |p| {
        calls.set(calls.get() + 1);
        let positive = p[0].add(&creation::ones_like(&p[0]).await?).await?;
        Ok(vec![
            p[0].exp().await?,
            positive.log().await?,
            positive.apply(Sqrt(Policy::Full)).await?,
            positive.rsqrt().await?,
            positive.recip_with(Policy::Full).await?,
            p[0].sin().await?,
            p[0].cos().await?,
        ])
    })
    .await?;
    assert_eq!(calls.get(), 1);
    assert_eq!(result.len(), 5);
    assert!(x.sqr().await?.requires_grad());
    let da = [0., 1., 1., 1.5, 7. / 6.];
    let db = [0., 0., 1., 1., 1.5];
    for (k, row) in result.iter().enumerate() {
        assert_eq!(row.len(), 7);
        for (output, expected) in row.iter().zip(SCALARS) {
            check(output, &[], &[expected[k]]).await?;
            if !graph {
                assert!(!output.requires_grad());
            }
        }
        if graph {
            let g = later(&row[0], &[&x, &a, &b]).await?;
            for (value, want) in g.iter().zip([SCALARS[0][k], da[k], db[k]]) {
                check(value, &[], &[want]).await?;
            }
        }
    }
    for (k, row) in result.iter().enumerate() {
        for (output, expected) in row.iter().zip(SCALARS) {
            check(output, &[], &[expected[k]]).await?;
        }
    }
    check(&x, &[], &[0.]).await?;
    check(&a, &[], &[1.]).await?;
    check(&b, &[], &[1.]).await?;
    Ok(())
}
#[derive(Default)]
struct Calls {
    callback: Cell<usize>,
    outer: Cell<usize>,
    inner: Cell<usize>,
}
impl Calls {
    fn counts(&self) -> [usize; 3] {
        [self.callback.get(), self.outer.get(), self.inner.get()]
    }
}
fn spec(dtype: DType, device: &Device, dims: &[usize]) -> Result<OutputSpec> {
    Ok(match dtype {
        DType::F32 => OutputSpec {
            value: ValueSpec::dense::<f32>(dims, device.clone())?,
            cotangent: Some(GradientSpec::dense::<f32>(dims, device.clone())?),
        },
        DType::F64 => OutputSpec {
            value: ValueSpec::dense::<f64>(dims, device.clone())?,
            cotangent: Some(GradientSpec::dense::<f64>(dims, device.clone())?),
        },
        _ => unreachable!(),
    })
}
async fn normalize(inputs: &[Tensor; 3], layer: bool) -> Result<Tensor> {
    use clumsy_tensor::operation::normalization::{
        layer_norm,
        rms_norm,
    };
    let s = &inputs[0];
    let device = s.device().to_owned();
    let row = s
        .mul(&make(s.dtype(), &device, &[1., -1.], &[2]).await?)
        .await?
        .add(&inputs[2])
        .await?;
    let weight = inputs[1].broadcast_as(&[2])?;
    if layer {
        layer_norm(&row, &weight, &make(s.dtype(), &device, &[0., 0.], &[2]).await?, 1.).await
    } else {
        rms_norm(&row, &weight, 1.).await
    }
}
async fn classifier(inputs: &[Tensor; 3], layer: bool, nested: bool, calls: Rc<Calls>) -> Result<[Tensor; 3]> {
    let device = inputs[0].device().to_owned();
    let dtype = inputs[0].dtype();
    let normalized = if nested {
        let [output] = region(inputs, [spec(dtype, &device, &[2])?], async move |ports| {
            calls.inner.set(calls.inner.get() + 1);
            Ok([normalize(ports, layer).await?])
        })
        .await?;
        output
    } else {
        normalize(inputs, layer).await?
    };
    // Class-index loss consumes logits, not the separately returned probabilities.
    let labels = Tensor::from_slice_on(&[0u32], &[], &device).await?;
    let probability = normalized.softmax(-1).await?;
    let loss = cross_entropy(&normalized, &labels, -1, Reduction::None).await?;
    Ok([normalized, probability, loss])
}
async fn model(dtype: DType, device: &Device, graph: bool, layer: bool, nested: bool) -> Result<()> {
    let x = make(dtype, device, &[0.], &[]).await?.with_grad()?;
    let a = make(dtype, device, &[1.], &[]).await?.with_grad()?;
    let b = make(dtype, device, &[1.], &[]).await?.with_grad()?;
    let gamma = make(dtype, device, &[1.], &[]).await?.with_grad()?;
    let zero = make(dtype, device, &[0.], &[]).await?;
    let offset = zero.with_grad()?;
    let fixed_offset = offset.clone();
    let calls = Rc::new(Calls::default());
    let inside = calls.clone();
    let result = request(
        graph,
        &[&x, &gamma],
        &[&[&a, &b, &zero, &zero], &[&zero, &zero, &zero, &zero]],
        async move |p| {
            inside.callback.set(inside.callback.get() + 1);
            let inputs = [p[0].clone(), p[1].clone(), fixed_offset.clone()];
            let outputs = if nested {
                let description = [
                    spec(dtype, device, &[2])?,
                    spec(dtype, device, &[2])?,
                    spec(dtype, device, &[])?,
                ];
                let inside = inside.clone();
                region(&inputs, description, async move |ports| {
                    inside.outer.set(inside.outer.get() + 1);
                    classifier(ports, layer, true, inside.clone()).await
                })
                .await?
            } else {
                classifier(&inputs, layer, false, inside.clone()).await?
            };
            Ok(outputs.into_iter().collect())
        },
    )
    .await?;
    assert_eq!(calls.callback.get(), 1);
    assert!(x.sqr().await?.requires_grad());
    assert_eq!(result.len(), 5);
    let before = calls.counts();
    if nested {
        assert!(before[1] > 1 && before[2] > before[1], "nested replay must execute");
    } else {
        assert_eq!(before, [1, 0, 0]);
    }
    let normalized = [0., 1., 1., -0.5, -1.5];
    let probability = [0.5, 0.5, 0.5, -5. / 12., -1.25];
    let loss = [2f64.ln(), -1., -0.5, 1.5, 17. / 12.];
    let dg = [0., -1., 0., 2.5, 7. / 6.];
    for (k, row) in result.iter().enumerate() {
        assert_eq!(row.len(), 3);
        check(&row[0], &[2], &[normalized[k], -normalized[k]]).await?;
        check(
            &row[1],
            &[2],
            &[probability[k], if k == 0 { 0.5 } else { -probability[k] }],
        )
        .await?;
        check(&row[2], &[], &[loss[k]]).await?;
        if graph {
            check(&later(&row[2], &[&gamma]).await?[0], &[], &[dg[k]]).await?;
        } else {
            assert!(row.iter().all(|v| !v.requires_grad()));
        }
    }
    if graph {
        let g = later(&result[4][2], &[&x, &a, &b, &gamma]).await?;
        for (value, want) in g.iter().zip([-59. / 8., 2. / 3., 2.5, 7. / 6.]) {
            check(value, &[], &[want]).await?;
        }
        // Equal coefficient values on [s,-s] alone cannot distinguish LN from RMS.
        check(
            &later(&result[0][0].sum(.., false).await?, &[&offset]).await?[0],
            &[],
            &[if layer { 0. } else { 2. }],
        )
        .await?;
    }
    // These later traversals and input reads must not overwrite retained coefficients.
    for (k, row) in result.iter().enumerate() {
        check(&row[2], &[], &[loss[k]]).await?;
    }
    for (value, want) in [(&x, 0.), (&a, 1.), (&b, 1.), (&gamma, 1.), (&offset, 0.)] {
        check(value, &[], &[want]).await?;
    }
    println!(
        "TAYLOR_MODEL_COUNTS {dtype:?} graph={graph} layer={layer} nested={nested}: generation={before:?} after_reverse={:?}",
        calls.counts()
    );
    Ok(())
}
async fn run_group(dtype: DType, device: &Device, start: Instant, budget: Duration) -> Result<bool> {
    let mut requests = 0;
    for case in 0..4 {
        for graph in [false, true] {
            if start.elapsed() >= budget {
                println!(
                    "TAYLOR_MODEL_FINISH {dtype:?} complete=false requests={requests} next_case={case} graph={graph}"
                );
                return Ok(false);
            }
            let now = Instant::now();
            match case {
                0 => scalar_tuple(dtype, device, graph).await?,
                1 => model(dtype, device, graph, true, false).await?,
                2 => model(dtype, device, graph, false, false).await?,
                _ => model(dtype, device, graph, true, true).await?,
            }
            device.synchronize().await?;
            requests += 1;
            println!(
                "TAYLOR_MODEL_REQUEST {dtype:?} case={case} graph={graph}: passed elapsed_ms={} total_ms={}",
                now.elapsed().as_millis(),
                start.elapsed().as_millis()
            );
        }
    }
    println!(
        "TAYLOR_MODEL_FINISH {dtype:?} complete=true requests={requests} elapsed_ms={}",
        start.elapsed().as_millis()
    );
    Ok(true)
}
fn budget() -> Result<Duration> {
    Ok(Duration::from_millis(
        std::env::var("CLUMSY_TAYLOR_MODEL_BUDGET_MS")
            .unwrap_or_else(|_| "480000".into())
            .parse()?,
    ))
}
#[clumsy_compute_macros::test]
async fn cpu_nonlinear_taylor_group() -> Result<()> {
    let start = Instant::now();
    let budget = budget()?;
    for dtype in [DType::F32, DType::F64] {
        if !run_group(dtype, &Device::Cpu, start, budget).await? {
            return Ok(());
        }
    }
    println!("TAYLOR_MODEL_CPU_COMPLETE requests=16");
    Ok(())
}
