use anyhow::Context;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::reduction;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
};

async fn composition(input: &Tensor) -> Result<Tensor> {
    input.to_dtype(DType::F64).await?.sqr().await?.sum(.., false).await
}
async fn same(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.dtype(), expected.dtype());
    assert!(actual.layout().dims().eq(expected.layout().dims()));
    assert!(actual.device().same_device(&expected.device()));
    let a = actual
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?;
    let e = expected
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?;
    for (index, (&a, &e)) in a.as_slice::<f64>()?.iter().zip(e.as_slice::<f64>()?.iter()).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "element {index}");
        } else {
            assert_eq!(a.to_bits(), e.to_bits(), "element {index}: {a} vs {e}");
        }
    }
    Ok(())
}
async fn check(input: &Tensor) -> Result<()> {
    let expected = composition(input).await?;
    let actual = reduction::sum_squares_f64(input).await?;
    assert_eq!(actual.dtype(), DType::F64);
    assert_eq!(actual.layout().rank(), 0);
    assert!(!actual.requires_grad());
    same(&actual, &expected).await
}

#[clumsy_compute_macros::test]
async fn sum_squares_f64_matches_materialized_values_on_selected_device() -> Result<()> {
    let device = Device::from_env()?;
    for dtype in [DType::F32, DType::BF16] {
        for len in [
            0usize, 1, 2, 3, 31, 32, 63, 64, 127, 128, 129, 131, 511, 512, 513, 2047, 2048, 130560, 130561, 131072,
            131073,
        ] {
            let offsets = if dtype == DType::F32 { 5 } else { 9 };
            let data: Vec<f32> = (0..len + offsets)
                .map(|i| match i % 19 {
                    0 => 8192.5,
                    1 => -0.,
                    _ => ((i % 37) as f32 - 18.) / 7.3,
                })
                .collect();
            let base = Tensor::from_slice_on(&data, &[data.len()], &device)
                .await?
                .to_dtype(dtype)
                .await?;
            for offset in 0..offsets {
                let input = base.view(DynLayout::contiguous(&[len])?, offset)?;
                check(&input)
                    .await
                    .with_context(|| format!("{dtype:?}, len={len}, offset={offset}"))?;
            }
        }
        let data: Vec<f32> = (0..800).map(|i| ((i % 37) as f32 - 18.) / 7.3).collect();
        let base = Tensor::from_slice_on(&data, &[data.len()], &device)
            .await?
            .to_dtype(dtype)
            .await?;
        for (dims, strides, origin) in [
            ([17, 19], [39, 2], 1),
            ([17, 19], [1, 20], 3),
            ([17, 19], [0, 1], 2),
            ([17, 19], [1, 0], 1),
        ] {
            check(&base.view(DynLayout::strided(&dims, &strides)?, origin)?).await?;
        }
        check(&base.view(DynLayout::contiguous(&[])?, 1)?).await?;
        for len in [129usize, 131073] {
            for exceptional in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for position in [0, len - 1] {
                    let mut data = vec![0.3f32; len];
                    data[position] = exceptional;
                    let input = Tensor::from_slice_on(&data, &[len], &device)
                        .await?
                        .to_dtype(dtype)
                        .await?;
                    check(&input).await?;
                }
            }
        }
        let values = if dtype == DType::F32 {
            vec![f32::MAX, f32::from_bits(1), -0., 0.]
        } else {
            vec![
                clumsy_tensor::BF16::from_bits(0x7f7f).to_f32(),
                clumsy_tensor::BF16::from_bits(1).to_f32(),
                -0.,
                0.,
            ]
        };
        check(
            &Tensor::from_slice_on(&values, &[4], &device)
                .await?
                .to_dtype(dtype)
                .await?,
        )
        .await?;
    }
    for values in [
        vec![f64::MAX, 1.],
        vec![f64::from_bits(1), -0.],
        vec![f64::NAN, 0.],
        vec![1e-200, 1e200],
    ] {
        check(&Tensor::from_slice_on(&values, &[values.len()], &device).await?).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn sum_squares_f64_preserves_derivative_composition() -> Result<()> {
    use clumsy_tensor::autograd::{
        ConstantOutputs,
        grad,
        jvp,
        jvp_graph,
        taylor_with,
    };
    let device = Device::from_env()?;
    let x = Tensor::from_slice_on(&[1f32, 2.], &[2], &device).await?.with_grad()?;
    let v = Tensor::from_slice_on(&[3f32, 4.], &[2], &device).await?.with_grad()?;
    let y = reduction::sum_squares_f64(&x).await?;
    same(&y, &composition(&x).await?).await?;
    same(
        &grad(&y, &[&x]).await?[0],
        &Tensor::from_slice_on(&[2f32, 4.], &[2], &device).await?,
    )
    .await?;
    let tangent = jvp(&[&y], &[&x], &[&v], ConstantOutputs::Reject).await?;
    let expected = Tensor::from_slice_on(&[22f64], &[], &device).await?;
    same(&tangent[0], &expected).await?;
    assert!(!tangent[0].requires_grad());
    let tangent = clumsy_tensor::no_grad(jvp_graph(&[&y], &[&x], &[&v], ConstantOutputs::Reject)).await?;
    same(&tangent[0], &expected).await?;
    assert!(tangent[0].requires_grad());
    let gradients = grad(&tangent[0], &[&x, &v]).await?;
    same(&gradients[0], &Tensor::from_slice_on(&[6f32, 8.], &[2], &device).await?).await?;
    same(&gradients[1], &Tensor::from_slice_on(&[2f32, 4.], &[2], &device).await?).await?;
    let point = x.detach();
    let a1 = v.detach();
    let a2 = Tensor::from_slice_on(&[5f32, 6.], &[2], &device).await?;
    let rows = clumsy_tensor::no_grad(taylor_with(
        &[&point],
        &[&[&a1, &a2]],
        ConstantOutputs::Reject,
        async |path| {
            assert!(path[0].requires_grad());
            Ok(vec![reduction::sum_squares_f64(&path[0]).await?])
        },
    ))
    .await?;
    for (degree, value) in [5f64, 22., 59.].into_iter().enumerate() {
        same(&rows[degree][0], &Tensor::from_slice_on(&[value], &[], &device).await?).await?;
        assert!(!rows[degree][0].requires_grad());
    }
    for gradient_dtype in [DType::F32, DType::BF16] {
        let x = point.to_dtype(DType::BF16).await?.with_grad_dtype(gradient_dtype)?;
        let actual = backward(&reduction::sum_squares_f64(&x).await?, None, BackwardMode::Detached).await?;
        let expected = backward(&composition(&x).await?, None, BackwardMode::Detached).await?;
        same(actual.get(&x)?.unwrap(), expected.get(&x)?.unwrap()).await?;
        let direction = Tensor::from_slice_on(&[1f32, 1.], &[2], &device)
            .await?
            .to_dtype(gradient_dtype)
            .await?;
        assert!(
            jvp(
                &[&reduction::sum_squares_f64(&x).await?],
                &[&x],
                &[&direction],
                ConstantOutputs::Reject
            )
            .await
            .is_err()
        );
        assert!(
            jvp(
                &[&composition(&x).await?],
                &[&x],
                &[&direction],
                ConstantOutputs::Reject
            )
            .await
            .is_err()
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn sum_squares_f64_preserves_isolated_subnormal_squares() -> Result<()> {
    let device = Device::from_env()?;
    for (dtype, tiny) in [
        (DType::F32, f32::from_bits(1)),
        (DType::BF16, clumsy_tensor::BF16::from_bits(1).to_f32()),
    ] {
        for mode in 0..3 {
            let mut values = vec![0f32; 129];
            let count = if mode == 2 {
                values.fill(tiny);
                129f64
            } else {
                values[mode * 128] = -tiny;
                1f64
            };
            let input = Tensor::from_slice_on(&values, &[129], &device)
                .await?
                .to_dtype(dtype)
                .await?;
            check(&input).await?;
            let actual = reduction::sum_squares_f64(&input)
                .await?
                .to_device(&Device::Cpu)
                .await?;
            let expected = f64::from(tiny) * f64::from(tiny) * count;
            assert_ne!(expected, 0.);
            assert_eq!(
                actual.as_slice::<f64>()?[0].to_bits(),
                expected.to_bits(),
                "{dtype:?}/{mode}"
            );
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn sum_squares_f64_preserves_forward_capture_and_description_guard() -> Result<()> {
    use clumsy_tensor::capture;
    use std::{
        future::Future,
        pin::pin,
        task::{
            Context,
            Poll,
            Waker,
        },
    };
    let device = Device::from_env()?;
    let input = Tensor::from_slice_on(&[1f32, 2.], &[2], &device).await?;
    let captured = capture::with_capture(async {
        capture::input("input", &input)?;
        reduction::sum_squares_f64(&input).await
    })
    .await?;
    let reference = capture::with_capture(async {
        capture::input("input", &input)?;
        composition(&input).await
    })
    .await?;
    same(&captured.output, &reference.output).await?;
    let kinds: Vec<_> = captured
        .trace
        .nodes
        .iter()
        .map(|node| node.operation.kind.as_str())
        .collect();
    let expected: Vec<_> = reference
        .trace
        .nodes
        .iter()
        .map(|node| node.operation.kind.as_str())
        .collect();
    assert_eq!(kinds, expected);
    assert_eq!(kinds.len(), 3);
    assert!(kinds.contains(&"clumsy.math.sqr"));
    assert!(kinds.contains(&"clumsy.view.sum_to"));
    let poisoned = capture::with_capture(async {
        capture::input("input", &input)?;
        capture::if_capture(|| {
            let mut work = pin!(reduction::sum_squares_f64(&input));
            let Poll::Ready(result) = work.as_mut().poll(&mut Context::from_waker(Waker::noop())) else {
                panic!("description guard must fail before executing device work")
            };
            let error = result.unwrap_err();
            assert!(format!("{error:#}").contains("capture description must not execute Tensor operations"));
            Ok(())
        })?;
        Ok(input.clone())
    })
    .await;
    assert!(poisoned.is_err(), "caught description error must still poison capture");
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
async fn sum_squares_f64_preserves_native_graph_resource_sequence() -> Result<()> {
    use clumsy_tensor::NativeGraphCapture;
    let device = Device::from_env()?;
    if matches!(device, Device::Cpu) {
        return Ok(());
    }
    let data: Vec<f32> = (0..131073).map(|i| ((i % 37) as f32 - 18.) / 7.3).collect();
    let input = Tensor::from_slice_on(&data, &[data.len()], &device).await?;
    let expected = composition(&input).await?;
    device.synchronize().await?;
    let mut frame = NativeGraphCapture::record(&device)?;
    drop(reduction::sum_squares_f64(&input).await?);
    // SAFETY: the exclusive stream repeats the same recorded operation and
    // unchanged initialized source; output and source outlive graph replay.
    unsafe {
        frame.begin_capture()?;
    }
    let output = reduction::sum_squares_f64(&input).await;
    let graph = frame.finish();
    let output = output?;
    let mut graph = graph?;
    // SAFETY: the recorded source and output remain live through execution.
    unsafe {
        graph.launch()?;
    }
    same(&output, &expected).await?;
    drop(graph);
    Ok(())
}
