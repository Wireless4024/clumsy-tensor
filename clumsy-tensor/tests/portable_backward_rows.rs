//! Cross-entropy backward ownership, raw row contracts and recorded seed tangents.
//! The raw row contracts run against the device images only.
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_compute::{
    TypedKernel,
    launch::{
        LaunchContext,
        LaunchDecision,
        PlanResult,
    },
    memory::Global,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_kernels::reduce::cross_entropy::{
    CrossEntropyArgs,
    CrossEntropyKernel,
    backward_plan,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Tensor,
    autograd::{
        ConstantOutputs,
        jvp,
    },
};
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_tensor::{
    TensorMut,
    operation::kernel::Kernel,
};

#[cfg(any(feature = "cuda", feature = "hip"))]
fn limited_grid<T, I>(args: &CrossEntropyArgs<T, I>, work: &(), context: &LaunchContext<'_>) -> PlanResult {
    let mut decision = backward_plan(args, work, context)?;
    if let LaunchDecision::Run(plan) = &mut decision {
        plan.config.workgroup_count[0] = plan.config.workgroup_count[0].min(2);
    }
    Ok(decision)
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn raw_backward(device: &Device) -> Result<()> {
    macro_rules! check {
        ($ty:ty, $atol:expr, $rtol:expr) => {{
            for (cols, reuse_grid) in [
                (17usize, false),
                (4096, false),
                (16383, false),
                (16384, false),
                (16385, true),
                (131073, false),
            ] {
                let rows = 8;
                let labels = [0i64, cols as i64 - 1, i64::MAX, 1, 0, 0, -1, cols as i64];
                let seeds = [
                    0.75 as $ty,
                    -1.125 as $ty,
                    <$ty>::NAN,
                    1.,
                    1.,
                    1.,
                    <$ty>::NAN,
                    <$ty>::NAN,
                ];
                let values = (0..rows * cols)
                    .map(|i| match i / cols {
                        2 | 6 | 7 => <$ty>::NAN,
                        3 if i % cols == 0 => <$ty>::NAN,
                        4 if i % cols == 0 => <$ty>::INFINITY,
                        5 => <$ty>::NEG_INFINITY,
                        _ => ((i % 101) as $ty - 50.) / 16.,
                    })
                    .collect::<Vec<_>>();
                let mut expected = vec![37 as $ty; rows * cols];
                // The shared CPU worker supplies the same selected partition.
                unsafe {
                    <$ty as CrossEntropyKernel<i64>>::BACKWARD.dispatch(CrossEntropyArgs {
                        logits: Global::new(values.as_ptr()),
                        labels: Global::new(labels.as_ptr()),
                        grad: Global::new(seeds.as_ptr()),
                        output: Global::new_mut(expected.as_mut_ptr()),
                        rows: rows as u64,
                        cols: cols as u64,
                    });
                }
                let backing = std::iter::once(37 as $ty)
                    .chain(values.iter().copied())
                    .chain([37 as $ty])
                    .collect::<Vec<_>>();
                let input = Tensor::from_slice_on(&backing, &[backing.len()], device)
                    .await?
                    .view(DynLayout::contiguous(&[rows, cols])?, 1)?;
                let labels = Tensor::from_slice_on(&labels, &[rows], device).await?;
                let seeds = Tensor::from_slice_on(&seeds, &[rows], device).await?;
                let original = <$ty as CrossEntropyKernel<i64>>::BACKWARD;
                let entry = if reuse_grid {
                    // Complete waves and the original block width are retained;
                    // each row worker must handle multiple grid-stride iterations.
                    unsafe { TypedKernel::from_raw(original.code(), Some(limited_grid::<$ty, i64>)) }
                } else {
                    original
                };
                let kernel = Kernel::new(device, &clumsy_kernels::REDUCE, &entry);
                let mut output = TensorMut::full(37 as $ty, &[rows * cols + 2], device).await?;
                let mut outputs = [&mut output];
                let mut prepared = unsafe {
                    kernel
                        .prepare_into(
                            &[&input, &labels, &seeds],
                            &mut outputs,
                            &[],
                            &(),
                            |inputs, outputs, _| {
                                Ok(CrossEntropyArgs {
                                    logits: Global::new(inputs[0].dense::<$ty>()?),
                                    labels: Global::new(inputs[1].dense::<i64>()?),
                                    grad: Global::new(inputs[2].dense::<$ty>()?),
                                    output: Global::new_mut(outputs[0].dense::<$ty>()?.add(1)),
                                    rows: rows as u64,
                                    cols: cols as u64,
                                })
                            },
                        )
                        .await?
                };
                prepared.run()?;
                prepared.time(2)?;
                drop(prepared);
                let host = output.as_tensor().to_device(&Device::Cpu).await?;
                let actual = host.as_slice::<$ty>()?;
                assert_eq!((actual[0], actual[rows * cols + 1]), (37 as $ty, 37 as $ty));
                for (index, (&actual, &expected)) in actual[1..1 + rows * cols].iter().zip(expected.iter()).enumerate()
                {
                    if expected.is_nan() {
                        assert!(actual.is_nan(), "{} {cols} index={index}", stringify!($ty));
                    } else {
                        assert!(
                            actual.is_finite()
                                && (actual as f64 - expected as f64).abs() <= $atol + $rtol * (expected as f64).abs(),
                            "{} {cols} index={index}: {actual} != {expected}",
                            stringify!($ty)
                        );
                        if index / cols == 2 {
                            assert_eq!(actual.to_bits(), (0 as $ty).to_bits());
                        }
                    }
                }
                let after = input.to_device(&Device::Cpu).await?;
                assert!(
                    after
                        .as_slice::<$ty>()?
                        .iter()
                        .zip(values.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }};
    }
    check!(f32, 1e-6, 1e-5);
    check!(f64, 1e-11, 1e-12);
    Ok(())
}

async fn recorded_seed(device: &Device) -> Result<()> {
    let (rows, cols) = (3usize, 16385usize);
    let row_stride = cols * 2 + 3;
    let mut backing = vec![-99f32; rows * row_stride + 1];
    for row in 0..rows {
        for col in 0..cols {
            backing[1 + row * row_stride + col * 2] = ((col % 127) as f32 - 63.) / 16.;
        }
    }
    let input = Tensor::from_slice_on(&backing, &[backing.len()], device)
        .await?
        .view(DynLayout::strided(&[rows, cols], &[row_stride, 2])?, 1)?
        .with_grad()?;
    let labels = Tensor::from_slice_on(&[0i64, -1, i64::MAX, -1, cols as i64 - 1], &[5], device)
        .await?
        .view(DynLayout::strided(&[rows], &[2])?, 0)?;
    let seed = Tensor::from_slice_on(&[f32::NAN, 99., f32::NAN, 99., 0.], &[5], device)
        .await?
        .view(DynLayout::strided(&[rows], &[2])?, 0)?
        .with_grad()?;
    let loss = cross_entropy(&input, &labels, -1, Reduction::None).await?;
    let ordinary = backward(&loss, Some(&seed), BackwardMode::Detached).await?;
    let recorded = backward(&loss, Some(&seed), BackwardMode::Recorded).await?;
    let first = recorded.get(&input)?.unwrap();
    let ordinary_host = ordinary.get(&input)?.unwrap().to_device(&Device::Cpu).await?;
    let recorded_host = first.to_device(&Device::Cpu).await?;
    assert!(
        ordinary_host
            .as_slice::<f32>()?
            .iter()
            .zip(recorded_host.as_slice::<f32>()?.iter())
            .all(|(a, b)| (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits())
    );
    assert!(
        recorded_host.as_slice::<f32>()?[cols..2 * cols]
            .iter()
            .all(|&x| x.to_bits() == 0)
    );
    let direction = Tensor::from_slice_on(&[0.75f32, -2., -1.125], &[rows], device).await?;
    // The recorded seed tangent must use its direction, even when the original
    // seed was zero or nonfinite, and retain exact masking of the ignored row.
    let tangent = jvp(&[first], &[&seed], &[&direction], ConstantOutputs::Reject)
        .await?
        .remove(0);
    let expected = backward(&loss, Some(&direction), BackwardMode::Detached).await?;
    let tangent_host = tangent.to_device(&Device::Cpu).await?;
    let expected_host = expected.get(&input)?.unwrap().to_device(&Device::Cpu).await?;
    assert!(
        tangent_host
            .as_slice::<f32>()?
            .iter()
            .zip(expected_host.as_slice::<f32>()?.iter())
            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits())
    );
    Ok(())
}

#[clumsy_tensor::test]
async fn cpu_recorded_seed_preserves_wide_rows() -> Result<()> {
    recorded_seed(&Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_tensor::test]
#[ignore = "requires current CUDA reduce and data images"]
async fn cuda_backward_rows() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Cuda(_)));
    raw_backward(&device).await?;
    recorded_seed(&device).await
}

#[cfg(feature = "hip")]
#[clumsy_tensor::test]
#[ignore = "requires current HIP reduce and data images"]
async fn hip_backward_rows() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Hip(_)));
    raw_backward(&device).await?;
    recorded_seed(&device).await
}
