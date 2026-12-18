use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::normalization::{
    layer_norm,
    rms_norm,
};
use clumsy_tensor::operation::reduction::{
    self,
    Extremum,
    extreme_index,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    LayoutError,
    Result,
    Tensor,
    TensorError,
};

#[clumsy_compute_macros::test]
async fn bf16_softmax_uses_stored_probabilities() -> Result<()> {
    let device = Device::Cpu;
    let logits = creation::full(clumsy_tensor::BF16::from_f32(0.), &[2, 3], &device).await?;
    let seed = Tensor::from_slice_on(&[1f32, 1., 1., 0.75, -1.125, 0.5], &[2, 3], &device).await?;
    for dtype in [DType::BF16, DType::F32] {
        let x = logits.with_grad_dtype(dtype)?;
        let p = x.softmax(-1).await?;
        assert_eq!(p.to_dtype(DType::F32).await?.as_slice::<f32>()?, &[171. / 512.; 6]);
        let grads = backward(&p, Some(&seed.to_dtype(dtype).await?), BackwardMode::Detached).await?;
        let dx = grads.get(&x)?.unwrap();
        assert_eq!(dx.dtype(), dtype);
        // PyTorch CUDA's BF16 result includes a nonzero residual for the all-ones seed.
        let residual = -171. / 262144.;
        let want = if dtype == DType::BF16 {
            [residual, residual, residual, 121. / 512., -199. / 512., 157. / 1024.]
        } else {
            let prob = 171f32 / 512.;
            let dot = prob * (0.75 - 1.125 + 0.5);
            [
                residual,
                residual,
                residual,
                prob * (0.75 - dot),
                prob * (-1.125 - dot),
                prob * (0.5 - dot),
            ]
        };
        assert_eq!(dx.to_dtype(DType::F32).await?.as_slice::<f32>()?, &want);
    }
    Ok(())
}

async fn reference(device: &Device, f64: bool) -> Result<()> {
    macro_rules! check {
        ($ty:ty) => {{
            let input = Tensor::from_slice_on(&[1 as $ty, 2., 3., 4., 5., 6.], &[2, 3], device).await?;
            for (shape, expected) in [
                (vec![3], vec![5 as $ty, 7., 9.]),
                (vec![2, 1], vec![6., 15.]),
                (vec![], vec![21.]),
                (vec![1, 1], vec![21.]),
            ] {
                let output = reduction::sum_to_shape(&input, &shape).await?;
                assert!(output.device().same_device(&input.device()));
                assert_eq!(
                    output.detach().to_device(&Device::Cpu).await?.as_slice::<$ty>()?,
                    expected
                );
            }
            assert!(reduction::sum_to_shape(&input, &[2, 3]).await?.shares_storage(&input));
            let singleton = input.view(DynLayout::strided(&[1, 2, 1, 3, 1], &[99, 3, 99, 1, 99])?, 0)?;
            assert_eq!(
                reduction::sum_to_shape(&singleton, &[1, 2, 1, 1, 1])
                    .await?
                    .detach()
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<$ty>()?,
                [6., 15.]
            );
            assert_eq!(
                singleton
                    .argmax(3)
                    .await?
                    .detach()
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<u32>()?,
                [2, 2]
            );
            let scalar = Tensor::from_slice_on(&[7 as $ty], &[1, 1, 1], device).await?;
            assert_eq!(
                scalar
                    .sum(.., false)
                    .await?
                    .detach()
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<$ty>()?,
                [7.]
            );
            for (shape, target) in [(&[0, 3][..], &[1usize, 3][..]), (&[0, 3], &[]), (&[2, 0, 3], &[0, 3])] {
                let output = reduction::sum_to_shape(&Tensor::from_slice_on::<$ty>(&[], shape, device).await?, target)
                    .await?
                    .detach()
                    .to_device(&Device::Cpu)
                    .await?;
                assert!(output.as_slice::<$ty>()?.iter().all(|value| value.to_bits() == 0));
            }
            let broadcast = Tensor::from_slice_on(&[1 as $ty, 2., 3.], &[3], device)
                .await?
                .view(DynLayout::strided(&[2, 3], &[0, 1])?, 0)?;
            assert_eq!(
                reduction::sum_to_shape(&broadcast, &[3])
                    .await?
                    .detach()
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<$ty>()?,
                [2., 4., 6.]
            );
            let wide = Tensor::from_slice_on(&[1 as $ty; 128], &[2; 7], device).await?;
            assert_eq!(
                reduction::sum_to_shape(&wide, &[1, 2, 1, 2, 1, 2, 1])
                    .await?
                    .detach()
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<$ty>()?,
                [16.; 8]
            );
            let data: Vec<$ty> = (1..=514).map(|i| i as $ty).collect();
            let expected: Vec<$ty> = (0..257).map(|i| (2 * i + 259) as $ty).collect();
            let output =
                reduction::sum_to_shape(&Tensor::from_slice_on(&data, &[2, 257], device).await?, &[257]).await?;
            assert_eq!(
                output.detach().to_device(&Device::Cpu).await?.as_slice::<$ty>()?,
                expected
            );
            // Select the transposed view, excluding both backing-store guards.
            // Addition order is a reduction policy, not a layout contract.
            let input = Tensor::from_slice_on(&[91 as $ty, 2., -3., 5., 7., 93.], &[6], device).await?;
            let view = input.view(DynLayout::strided(&[2, 2], &[1, 2])?, 1)?;
            assert_eq!(
                view.sum(.., false)
                    .await?
                    .detach()
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<$ty>()?,
                [11.]
            );
            // Cross vectorization and multi-workgroup boundaries with an unaligned
            // origin. Dense head/tail values and padding must be handled once.
            for len in [127, 128, 131073] {
                for stride in [1, 2] {
                    let values: Vec<$ty> = (0..len * 2 + 1).map(|i| (i % 17) as $ty - 8.).collect();
                    let expected: $ty = (0..len).map(|i| values[1 + i * stride]).sum();
                    let input = Tensor::from_slice_on(&values, &[values.len()], device)
                        .await?
                        .view(DynLayout::strided(&[len], &[stride])?, 1)?;
                    assert_eq!(
                        input
                            .sum(.., false)
                            .await?
                            .detach()
                            .to_device(&Device::Cpu)
                            .await?
                            .as_slice::<$ty>()?,
                        [expected]
                    );
                }
            }
            let broadcast = scalar.view(DynLayout::strided(&[8193], &[0])?, 0)?;
            assert_eq!(
                broadcast
                    .sum(.., false)
                    .await?
                    .detach()
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<$ty>()?,
                [7. * 8193.]
            );
            let input = Tensor::from_slice_on(&[<$ty>::INFINITY, 0., -<$ty>::INFINITY, 1.], &[2, 2], device).await?;
            assert!(
                input
                    .sum(.., false)
                    .await?
                    .detach()
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<$ty>()?[0]
                    .is_nan()
            );
            let output = reduction::sum_to_shape(&input, &[2])
                .await?
                .detach()
                .to_device(&Device::Cpu)
                .await?;
            assert!(output.as_slice::<$ty>()?[0].is_nan());
            assert_eq!(output.as_slice::<$ty>()?[1], 1.);
        }};
    }
    check!(f32);
    if f64 {
        check!(f64);
    }
    macro_rules! extended {
        ($ty:ty, $tolerance:expr) => {{
            let values = async |tensor: Tensor| -> Result<Vec<$ty>> {
                Ok(tensor
                    .detach()
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<$ty>()?
                    .to_vec())
            };
            let indices = async |tensor: Tensor| -> Result<Vec<u32>> {
                Ok(tensor
                    .detach()
                    .to_device(&Device::Cpu)
                    .await?
                    .as_slice::<u32>()?
                    .to_vec())
            };
            let close = |actual: Vec<$ty>, expected: &[f64]| {
                assert_eq!(actual.len(), expected.len());
                for (got, want) in actual.iter().zip(expected) {
                    assert!((*got as f64 - want).abs() < $tolerance, "{got} vs {want}");
                }
            };
            let input = Tensor::from_slice_on(&[3 as $ty, 1., 2., 6., 5., 4.], &[2, 3], device).await?;
            assert_eq!(
                values(reduction::max_to_shape(&input, &[3]).await?).await?,
                [6., 5., 4.]
            );
            assert_eq!(
                values(reduction::min_to_shape(&input, &[3]).await?).await?,
                [3., 1., 2.]
            );
            assert_eq!(values(reduction::max_to_shape(&input, &[2, 1]).await?).await?, [3., 6.]);
            assert_eq!(values(reduction::min_to_shape(&input, &[2, 1]).await?).await?, [1., 4.]);
            assert_eq!(values(input.max(.., false).await?).await?, [6.]);
            assert_eq!(values(input.min(.., false).await?).await?, [1.]);
            let argmax = input.argmax(1).await?;
            assert!(argmax.layout().dims().eq([2, 1]));
            assert_eq!(argmax.dtype(), DType::U32);
            assert_eq!(indices(argmax).await?, [0, 0]);
            assert_eq!(indices(input.argmin(1).await?).await?, [1, 2]);
            assert_eq!(indices(input.argmax(0).await?).await?, [1, 1, 1]);
            assert_eq!(indices(input.argmin(0).await?).await?, [0, 0, 0]);
            // Explicit strict mode takes the first tie/NaN in logical order.
            assert_eq!(
                indices(extreme_index(
                    &Tensor::from_slice_on(&[2 as $ty, 7., 7., 1.], &[4], device).await?,
                    0,
                    Extremum::Max,
                    true
                )?)
                .await?,
                [1]
            );
            // NaNs win over infinities; all-NaN blocks select their first NaN.
            for (values, min, max) in [
                ([<$ty>::NAN, <$ty>::INFINITY, <$ty>::INFINITY], 0, 0),
                ([<$ty>::NAN, <$ty>::NEG_INFINITY, <$ty>::NEG_INFINITY], 0, 0),
                ([1., <$ty>::NAN, <$ty>::NAN], 1, 1),
                ([<$ty>::NAN, <$ty>::NAN, <$ty>::NAN], 0, 0),
                ([<$ty>::INFINITY, <$ty>::INFINITY, <$ty>::NEG_INFINITY], 2, 0),
            ] {
                let dense = Tensor::from_slice_on(&values, &[3], device).await?;
                let strided =
                    Tensor::from_slice_on(&[99 as $ty, values[0], 99., values[1], 99., values[2]], &[6], device)
                        .await?
                        .view(DynLayout::strided(&[3], &[2])?, 1)?;
                for source in [dense, strided] {
                    assert_eq!(indices(extreme_index(&source, 0, Extremum::Min, true)?).await?, [min]);
                    assert_eq!(indices(extreme_index(&source, 0, Extremum::Max, true)?).await?, [max]);
                }
            }
            assert!(
                values(
                    Tensor::from_slice_on(&[<$ty>::NAN, 1., 2.], &[3], device)
                        .await?
                        .max(.., false)
                        .await?
                )
                .await?[0]
                    .is_nan()
            );
            assert!(
                values(
                    Tensor::from_slice_on(&[<$ty>::NAN; 2], &[2], device)
                        .await?
                        .min(.., false)
                        .await?
                )
                .await?[0]
                    .is_nan()
            );
            let zeros = Tensor::from_slice_on(&[0 as $ty, -0., 0.], &[3], device).await?;
            assert_eq!(values(zeros.min(.., false).await?).await?, [0.]);
            assert_eq!(values(zeros.max(.., false).await?).await?, [0.]);
            assert_eq!(indices(extreme_index(&zeros, 0, Extremum::Min, true)?).await?, [0]);
            assert_eq!(indices(extreme_index(&zeros, 0, Extremum::Max, true)?).await?, [0]);
            let empty = Tensor::from_slice_on::<$ty>(&[], &[0, 3], device).await?;
            assert_eq!(
                values(reduction::max_to_shape(&empty, &[1, 3]).await?).await?,
                [<$ty>::NEG_INFINITY; 3]
            );
            assert_eq!(
                values(reduction::min_to_shape(&empty, &[1, 3]).await?).await?,
                [<$ty>::INFINITY; 3]
            );
            assert_eq!(indices(empty.argmax(0).await?).await?, [0; 3]);
            assert_eq!(
                values(reduction::max_to_shape(&input.permute(&[1, 0])?, &[2]).await?).await?,
                [3., 6.]
            );
            let input = Tensor::from_slice_on(&[1 as $ty, 2., 3., 4., 5., 6.], &[2, 3], device).await?;
            assert_eq!(
                values(reduction::mean_to_shape(&input, &[3]).await?).await?,
                [2.5, 3.5, 4.5]
            );
            assert_eq!(values(input.mean(.., false).await?).await?, [3.5]);
            assert!(
                values(reduction::mean_to_shape(&empty, &[1, 3]).await?)
                    .await?
                    .iter()
                    .all(|value| value.is_nan())
            );
            let rows = Tensor::from_slice_on(&[1 as $ty, 2., 3., 0., 0., 0.], &[2, 3], device).await?;
            close(
                values(rows.softmax(-1).await?).await?,
                &[
                    0.09003057317038046,
                    0.24472847105479764,
                    0.6652409557748219,
                    1. / 3.,
                    1. / 3.,
                    1. / 3.,
                ],
            );
            // A transposed view is normalised through its dense copy: rows [1,0], [2,0], [3,0].
            close(
                values(rows.permute(&[1, 0])?.softmax(-1).await?).await?,
                &[
                    0.7310585786300049,
                    0.2689414213699951,
                    0.8807970779778823,
                    0.11920292202211755,
                    0.9525741268224334,
                    0.04742587317756678,
                ],
            );
            let x = Tensor::from_slice_on(&[1 as $ty, 2., 3., 4.], &[1, 4], device).await?;
            let ones = Tensor::from_slice_on(&[1 as $ty; 4], &[4], device).await?;
            let zeros = Tensor::from_slice_on(&[0 as $ty; 4], &[4], device).await?;
            let twos = Tensor::from_slice_on(&[2 as $ty; 4], &[4], device).await?;
            let unit = [
                -1.3416407864998738,
                -0.4472135954999579,
                0.4472135954999579,
                1.3416407864998738,
            ];
            close(values(layer_norm(&x, &ones, &zeros, 0.).await?).await?, &unit);
            close(
                values(layer_norm(&x, &twos, &ones, 0.).await?).await?,
                &unit.map(|value| 2. * value + 1.),
            );
            let x = Tensor::from_slice_on(&[3 as $ty, 4.], &[1, 2], device).await?;
            let weight = Tensor::from_slice_on(&[1 as $ty, 1.], &[2], device).await?;
            close(
                values(rms_norm(&x, &weight, 0.).await?).await?,
                &[0.848528137423857, 1.1313708498984762],
            );
            close(
                values(rms_norm(&x, &weight, 37.5).await?).await?,
                &[0.42426406871192845, 0.565685424949238],
            );
        }};
    }
    {
        extended!(f32, 1e-6);
        if f64 {
            extended!(f64, 1e-12);
        }
    }
    device.synchronize().await
}

#[clumsy_compute_macros::test]
async fn cpu_reductions_preserve_layout_order_empty_sums_and_dtype() -> Result<()> {
    reference(&Device::Cpu, true).await?;
    let input = Tensor::from_slice(&[1f32; 6], &[2, 3])?;
    for shape in [&[2usize][..], &[1, 2, 3]] {
        assert_eq!(
            reduction::sum_to_shape(&input, shape)
                .await
                .unwrap_err()
                .downcast_ref::<TensorError>(),
            Some(&TensorError::ShapeMismatch)
        );
    }
    assert!(matches!(
        Tensor::from_slice(&[1u32], &[1])?
            .sum(.., false)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::UnsupportedOperation {
            operation: "sum_to_shape",
            ..
        })
    ));
    assert!(matches!(
        Tensor::from_slice(&[1u32], &[1])?
            .max(.., false)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::UnsupportedOperation {
            operation: "max_to_shape",
            ..
        })
    ));
    assert_eq!(
        input.argmax(2).await.unwrap_err().downcast_ref::<TensorError>(),
        Some(&TensorError::Layout(LayoutError::AxisOutOfBounds))
    );
    let (weight, bias) = (
        Tensor::from_slice(&[1f32; 2], &[2])?,
        Tensor::from_slice(&[0f32; 3], &[3])?,
    );
    assert_eq!(
        layer_norm(&input, &weight, &bias, 1e-5)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::ShapeMismatch)
    );
    let wide = Tensor::from_slice(&[1f64; 3], &[3])?;
    assert!(matches!(
        rms_norm(&input, &wide, 1e-5)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(TensorError::DType { .. })
    ));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_normalization_returns_canonical_layouts_for_contiguous_views() -> Result<()> {
    let x = Tensor::from_slice(&[-1f32, -1., 1., 1.], &[4, 1])?.transpose(-2, -1)?;
    let weight = Tensor::from_slice(&[1f32; 4], &[4])?;
    let bias = Tensor::from_slice(&[0f32; 4], &[4])?;
    let canonical = DynLayout::contiguous(&[1, 4])?;
    assert!(x.layout().is_contiguous());
    assert_ne!(x.layout(), &canonical);
    let dense = x.view(canonical.clone(), 0)?;
    for (output, reference) in [
        (
            layer_norm(&x, &weight, &bias, 0.).await?,
            layer_norm(&dense, &weight, &bias, 0.).await?,
        ),
        (rms_norm(&x, &weight, 0.).await?, rms_norm(&dense, &weight, 0.).await?),
    ] {
        assert_eq!(output.layout(), &canonical);
        assert_eq!(to_le_bytes(&output).await?, to_le_bytes(&reference).await?);
    }
    let empty = x.view(DynLayout::strided(&[0, 4], &[4, 1])?, 0)?;
    assert_eq!(
        layer_norm(&empty, &weight, &bias, 0.).await?.layout(),
        &DynLayout::contiguous(&[0, 4])?
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_extrema_multi_partition_tensor_and_prepared_replay() -> Result<()> {
    use clumsy_kernels::reduce::PreparedReduce;
    use clumsy_tensor::{
        TensorMut,
        operation::kernel::Kernel,
    };
    let mut values = vec![2f32; 1048579];
    values[712345] = -7.;
    values[1048578] = -7.;
    let source = Tensor::from_slice(&values, &[values.len()])?;
    assert_eq!(source.min(.., false).await?.as_slice::<f32>()?, [-7.]);
    assert_eq!(
        extreme_index(&source, 0, Extremum::Min, true)?.as_slice::<u32>()?,
        [712345]
    );
    let recipe = PreparedReduce::new(source.layout(), &[])?;
    let plan = recipe.extreme_plan::<f32>(None, false)?;
    assert!(plan.scratch_bytes() > 0);
    let axes = Tensor::from_slice(plan.metadata(), &[plan.metadata().len()])?;
    let mut output = TensorMut::full(f32::NAN, &[], &Device::Cpu).await?;
    let module = clumsy_kernels::Module::new("reduce");
    let entry = plan.kernel(false, true);
    let kernel = Kernel::new(&Device::Cpu, &module, &entry);
    let mut outputs = [&mut output];
    let mut prepared = unsafe {
        kernel.prepare_dispatches_into(
            &[&source, &axes],
            &mut outputs,
            &[plan.scratch_bytes()],
            &(),
            |inputs, outputs, scratch| {
                Ok(plan.bind(
                    inputs[0].dense()?,
                    outputs[0].dense::<f32>()?.cast(),
                    inputs[1].dense()?,
                    scratch[0].pointer()?,
                    false,
                    true,
                ))
            },
        )?
    };
    prepared.run()?;
    prepared.run()?;
    drop(prepared);
    assert_eq!(output.as_tensor().as_slice::<f32>()?, [-7.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_mean_rows_and_extreme_values_have_gradients() -> Result<()> {
    let input = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[2, 3])?.with_grad()?;
    let gradients = backward(&input.mean(.., false).await?, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&input).unwrap().unwrap().as_slice::<f32>()?, [1. / 6.; 6]);
    let weight = Tensor::from_slice(&[1f32; 3], &[3])?;
    assert_eq!(
        backward(&input.max(.., false).await?, None, BackwardMode::Detached)
            .await?
            .get(&input)
            .unwrap()
            .unwrap()
            .as_slice::<f32>()?,
        [0., 0., 0., 0., 0., 1.]
    );
    assert!(!input.argmin(1).await?.requires_grad());
    assert!(
        backward(&input.softmax(-1).await?, None, BackwardMode::Detached)
            .await?
            .get(&input)
            .unwrap()
            .is_some()
    );
    assert!(
        backward(&rms_norm(&input, &weight, 1e-5).await?, None, BackwardMode::Detached)
            .await?
            .get(&input)
            .unwrap()
            .is_some()
    );
    Ok(())
}

async fn extreme_modes(device: &Device) -> Result<()> {
    macro_rules! check {
        ($ty:ty) => {{
            for (len, stride) in [(2048, 1), (131073, 2)] {
                for which in [Extremum::Min, Extremum::Max] {
                    let maximum = which == Extremum::Max;
                    let winner = if maximum { 9 as $ty } else { -9 as $ty };
                    let mut values = vec![0 as $ty; len * stride + 1];
                    values[1 + stride] = winner;
                    values[1 + 1024 * stride] = winner;
                    let source = Tensor::from_slice_on(&values, &[values.len()], device)
                        .await?
                        .view(DynLayout::strided(&[len], &[stride])?, 1)?;
                    for strict in [false, true] {
                        let actual = extreme_index(&source, 0, which, strict)?
                            .to_device(&Device::Cpu)
                            .await?;
                        let index = actual.as_slice::<u32>()?[0] as usize;
                        assert!(index < len);
                        assert_eq!(values[1 + index * stride], winner);
                        if strict {
                            assert_eq!(index, 1);
                        }
                    }
                    let default = if maximum {
                        source.argmax(0).await?
                    } else {
                        source.argmin(0).await?
                    };
                    assert_eq!(
                        default.to_device(&Device::Cpu).await?.as_slice::<u32>()?,
                        extreme_index(&source, 0, which, clumsy_compute::math::STRICT_MATH)?
                            .to_device(&Device::Cpu)
                            .await?
                            .as_slice::<u32>()?
                    );
                    values[1 + 17 * stride] = <$ty>::NAN;
                    let source = Tensor::from_slice_on(&values, &[values.len()], device)
                        .await?
                        .view(DynLayout::strided(&[len], &[stride])?, 1)?;
                    assert_eq!(
                        extreme_index(&source, 0, which, true)?
                            .to_device(&Device::Cpu)
                            .await?
                            .as_slice::<u32>()?,
                        [17]
                    );
                    assert!(
                        (extreme_index(&source, 0, which, false)?
                            .to_device(&Device::Cpu)
                            .await?
                            .as_slice::<u32>()?[0] as usize)
                            < len
                    );
                }
            }
            for values in [
                [<$ty>::NAN; 3],
                [<$ty>::INFINITY; 3],
                [<$ty>::NEG_INFINITY; 3],
                [0 as $ty, -0., 0.],
            ] {
                let source = Tensor::from_slice_on(&values, &[3], device).await?;
                for which in [Extremum::Min, Extremum::Max] {
                    let actual = extreme_index(&source, 0, which, false)?.to_device(&Device::Cpu).await?;
                    assert!(actual.as_slice::<u32>()?[0] < 3);
                }
            }
        }};
    }
    check!(f32);
    check!(f64);
    for strict in [false, true] {
        for which in [Extremum::Min, Extremum::Max] {
            let maximum = which == Extremum::Max;
            let source = Tensor::from_slice_on(&[1f32, 7., 7., f32::NAN], &[4], device).await?;
            let captured = clumsy_tensor::capture::with_capture(async {
                clumsy_tensor::capture::input("source", &source)?;
                extreme_index(&source, 0, which, strict)
            })
            .await?;
            assert_eq!(
                captured.trace.nodes[0].operation.config,
                serde_json::json!({"axis":0,"strict":strict})
            );
            assert_eq!(
                captured.trace.nodes[0].operation.kind,
                if maximum {
                    "clumsy.view.argmax"
                } else {
                    "clumsy.view.argmin"
                }
            );
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_extreme_modes_and_default() -> Result<()> {
    extreme_modes(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_extreme_modes_and_default() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    extreme_modes(&Device::cuda_with_images(0, images)?).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn gradients(device: &Device) -> Result<()> {
    use clumsy_compute::ops::{
        UAdd,
        UMul,
    };
    use clumsy_tensor::{
        GradStore,
        TensorMut,
    };
    let input = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[2, 3], device)
        .await?
        .with_grad()?;
    let loss = input
        .apply(UAdd(1f32))
        .await?
        .apply(UMul(2f32))
        .await?
        .sum(.., false)
        .await?;
    let graph = backward(&loss, None, BackwardMode::Recorded).await?;
    assert_eq!(
        graph
            .get(&input)?
            .unwrap()
            .detach()
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [2.; 6]
    );
    let mut store = GradStore::new();
    store.accumulate(&loss, None).await?;
    let held = store.get(&input).unwrap().unwrap().clone();
    store.accumulate(&loss, None).await?;
    assert_eq!(held.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?, [4.; 6]);
    store.reset();
    store.accumulate(&loss, None).await?;
    assert!(held.shares_storage(store.get(&input).unwrap().unwrap()));
    assert_eq!(held.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?, [2.; 6]);
    let repeated = backward(
        &input.mul(&input).await?.sum(.., false).await?,
        None,
        BackwardMode::Detached,
    )
    .await?;
    assert_eq!(
        repeated
            .get(&input)
            .unwrap()
            .unwrap()
            .detach()
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [2., 4., 6., 8., 10., 12.]
    );
    let mut value = TensorMut::from_slice_on(&[1f32, 2., 3., 4.], &[2, 2], device)
        .await?
        .with_grad()?;
    let alias = value.to_tensor();
    let transpose = alias.permute(&[1, 0])?;
    assert_eq!(
        value
            .add_assign(&transpose)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::AliasedMutation)
    );
    value.add_assign(&alias).await?;
    assert_eq!(
        alias.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [2., 4., 6., 8.]
    );
    assert_eq!(value.id(), alias.id());
    let empty = Tensor::from_slice_on::<f32>(&[], &[0, 3], device).await?.with_grad()?;
    assert_eq!(
        backward(&empty.sum(.., false).await?, None, BackwardMode::Detached)
            .await?
            .get(&empty)
            .unwrap()
            .unwrap()
            .numel(),
        0
    );
    let large = Tensor::from_slice_on(&[1f32; 8193], &[8193], device)
        .await?
        .with_grad()?;
    let gradient = backward(&large.sum(.., false).await?, None, BackwardMode::Detached)
        .await?
        .get(&large)
        .unwrap()
        .unwrap()
        .detach()
        .to_device(&Device::Cpu)
        .await?;
    assert_eq!(gradient.as_slice::<f32>()?, [1.; 8193]);
    device.synchronize().await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn full_sum_replay(device: &Device) -> Result<()> {
    use clumsy_compute::launch::LaunchDecision;
    use clumsy_kernels::reduce::{
        PreparedReduce,
        arguments::ReduceKernel,
    };
    use clumsy_tensor::{
        TensorMut,
        operation::kernel::Kernel,
    };
    let source = Tensor::from_slice_on(&vec![1f32; 131073], &[131073], device).await?;
    let recipe = PreparedReduce::new(source.layout(), &[])?;
    let plan = match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => recipe.full_sum_plan(device.gpu()).unwrap(),
        #[cfg(feature = "hip")]
        Device::Hip(device) => recipe.full_sum_plan(device.gpu()).unwrap(),
        _ => unreachable!(),
    };
    assert!(plan.scratch_len() > 1);
    let axes = Tensor::from_slice_on(plan.metadata(), &[plan.metadata().len()], device).await?;
    let mut output = TensorMut::full(f32::NAN, &[], device).await?;
    let entry = <f32 as ReduceKernel>::FULL_SUM;
    let kernel = Kernel::new(device, &clumsy_kernels::REDUCE, &entry);
    let mut outputs = [&mut output];
    let mut prepared = unsafe {
        kernel.prepare_pair_into(
            &[&source, &axes],
            &mut outputs,
            &[plan.scratch_len() * size_of::<f32>()],
            &(),
            |inputs, outputs, scratch| {
                Ok(plan.bind(
                    inputs[0].dense()?,
                    outputs[0].dense()?,
                    if plan.metadata().is_empty() {
                        core::ptr::null()
                    } else {
                        inputs[1].dense()?
                    },
                    scratch[0].pointer()?,
                ))
            },
        )?
    };
    assert!(matches!(
        prepared.second_launch_decision(),
        Some(LaunchDecision::Run(_))
    ));
    #[cfg(feature = "fastrace")]
    let discovery = clumsy_kernels::profiling::discovery_counters();
    prepared.run()?;
    assert!(prepared.time(2)?.elapsed_ms > 0.);
    assert!(prepared.time(3)?.elapsed_ms > 0.);
    #[cfg(feature = "fastrace")]
    assert_eq!(clumsy_kernels::profiling::discovery_counters(), discovery);
    drop(prepared);
    assert_eq!(
        output.as_tensor().to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [131073.]
    );
    {
        let captured = clumsy_tensor::capture::with_capture(async {
            clumsy_tensor::capture::input("source", &source)?;
            source.sum(.., false).await
        })
        .await?;
        assert_eq!(
            captured.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            [131073.]
        );
    }
    Ok(())
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_reductions_and_gradients() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::hip_with_images(0, images)?;
    reference(&device, true).await?;
    full_sum_replay(&device).await?;
    column_sum_replay(&device).await?;
    gradients(&device).await?;
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn column_sum_replay(device: &Device) -> Result<()> {
    use clumsy_compute::launch::LaunchDecision;
    use clumsy_kernels::reduce::{
        PreparedReduce,
        arguments::ReduceKernel,
    };
    use clumsy_tensor::{
        TensorMut,
        operation::kernel::Kernel,
    };
    macro_rules! check {
        ($ty:ty) => {{
            for (rows, columns, strides, origin, axis) in [
                (4096, 256, [256, 1], 0, 0),
                (4096, 256, [256, 1], 1, 0),
                (4096, 256, [256, 1], 2, 0),
                (4096, 256, [512, 2], 1, 0),
                (4096, 256, [1, 4096], 0, 0),
                (4099, 129, [1, 4101], 1, 0),
                (4097, 129, [301, 1], 1, 0),
                (4096, 256, [256, 1], 0, 1),
                (4096, 256, [1, 4096], 0, 1),
                (4096, 256, [512, 2], 1, 1),
                (128, 257, [257, 1], 1, 1),
                (128, 257, [1, 128], 0, 1),
                (128, 257, [514, 2], 1, 1),
                (32, 128, [128, 1], 0, 1),
            ] {
                let data: Vec<$ty> = (0..origin + (rows - 1) * strides[0] + (columns - 1) * strides[1] + 1)
                    .map(|i| (i % 17) as $ty - 8.)
                    .collect();
                let source = Tensor::from_slice_on(&data, &[data.len()], device)
                    .await?
                    .view(clumsy_tensor::DynLayout::strided(&[rows, columns], &strides)?, origin)?;
                let mut target = [rows, columns];
                let reduced = target[axis];
                target[axis] = 1;
                let expected: Vec<$ty> = (0..target[1 - axis])
                    .map(|column| {
                        (0..reduced)
                            .map(|row| data[origin + row * strides[axis] + column * strides[1 - axis]])
                            .sum()
                    })
                    .collect();
                assert_eq!(
                    reduction::sum_to_shape(&source, &target)
                        .await?
                        .to_device(&Device::Cpu)
                        .await?
                        .as_slice::<$ty>()?,
                    expected
                );
                let recipe = PreparedReduce::new(source.layout(), &target)?;
                let gpu = match device {
                    #[cfg(feature = "cuda")]
                    Device::Cuda(device) => device.gpu(),
                    #[cfg(feature = "hip")]
                    Device::Hip(device) => device.gpu(),
                    _ => unreachable!(),
                };
                let Some(plan) = recipe.column_sum_plan::<$ty>(gpu) else {
                    assert_eq!(size_of::<$ty>(), 8);
                    assert!(axis == 1 || strides[0] == 1);
                    continue;
                };
                let mut output = TensorMut::full(<$ty>::NAN, &target, device).await?;
                let entry = <$ty as ReduceKernel>::COLUMN_SUM;
                let mut host = vec![<$ty>::NAN; expected.len() + 2];
                let mut host_scratch = vec![<$ty>::NAN; plan.scratch_len() + 2];
                let passes = plan.bind(
                    unsafe { data.as_ptr().add(origin) },
                    unsafe { host.as_mut_ptr().add(1) },
                    unsafe { host_scratch.as_mut_ptr().add(1) },
                );
                for _ in 0..2 {
                    host_scratch.fill(<$ty>::NAN);
                    unsafe {
                        for args in &passes {
                            entry.dispatch(*args);
                        }
                    }
                    assert_eq!(&host[1..host.len() - 1], expected);
                    assert!(host[0].is_nan() && host[host.len() - 1].is_nan());
                    assert!(host_scratch[0].is_nan() && host_scratch[host_scratch.len() - 1].is_nan());
                }
                let kernel = Kernel::new(device, &clumsy_kernels::REDUCE, &entry);
                let scratch = if plan.scratch_len() == 0 {
                    vec![]
                } else {
                    vec![plan.scratch_len() * size_of::<$ty>()]
                };
                let mut outputs = [&mut output];
                let mut prepared = unsafe {
                    kernel.prepare_pair_into(&[&source], &mut outputs, &scratch, &(), |inputs, outputs, scratch| {
                        Ok(plan.bind(
                            inputs[0].dense()?,
                            outputs[0].dense()?,
                            if scratch.is_empty() {
                                core::ptr::null_mut()
                            } else {
                                scratch[0].pointer()?
                            },
                        ))
                    })?
                };
                assert_eq!(
                    matches!(prepared.second_launch_decision(), Some(LaunchDecision::Run(_))),
                    plan.scratch_len() > 0
                );
                prepared.run()?;
                assert!(prepared.time(2)?.elapsed_ms > 0.);
                assert!(prepared.time(3)?.elapsed_ms > 0.);
                drop(prepared);
                assert_eq!(
                    output.as_tensor().to_device(&Device::Cpu).await?.as_slice::<$ty>()?,
                    expected
                );
                {
                    let captured = clumsy_tensor::capture::with_capture(async {
                        clumsy_tensor::capture::input("source", &source)?;
                        reduction::sum_to_shape(&source, &target).await
                    })
                    .await?;
                    assert_eq!(
                        captured.output.to_device(&Device::Cpu).await?.as_slice::<$ty>()?,
                        expected
                    );
                }
            }
            for (rows, origin) in [(128, 0), (128, 1), (128, 2), (4096, 1)] {
                let columns = 128;
                let batches = 3;
                let batch_stride = rows * columns + 4;
                let data: Vec<$ty> = (0..batches * batch_stride + 4).map(|i| (i % 31) as $ty - 15.).collect();
                let source = Tensor::from_slice_on(&data, &[data.len()], device).await?.view(
                    DynLayout::strided(&[1, batches, rows, columns], &[0, batch_stride, columns, 1])?,
                    origin,
                )?;
                let expected: Vec<$ty> = (0..batches * columns)
                    .map(|i| {
                        (0..rows)
                            .map(|row| data[origin + i / columns * batch_stride + row * columns + i % columns])
                            .sum()
                    })
                    .collect();
                let actual = reduction::sum_to_shape(&source, &[1, batches, 1, columns])
                    .await?
                    .to_device(&Device::Cpu)
                    .await?;
                assert_eq!(actual.as_slice::<$ty>()?, expected);
            }
        }};
    }
    check!(f32);
    check!(f64);
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA reduction/data images"]
async fn cuda_column_sums() -> Result<()> {
    column_sum_replay(&Device::cuda(0)?).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires the current CUDA reduce image in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_extrema_replay() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = &Device::cuda_with_images(0, images)?;
    macro_rules! check {
        ($ty:ty) => {{
            for (rows, columns, strides) in [
                (3, 7, [9, 1]),
                (1, 8193, [0, 1]),
                (129, 1025, [1, 131]),
                (4097, 33, [67, 2]),
            ] {
                let mut data: Vec<$ty> = (0..(rows - 1) * strides[0] + (columns - 1) * strides[1] + 3)
                    .map(|i| (i % 29) as $ty - 14.)
                    .collect();
                // Logical and physical order disagree for the transposed NaN pair.
                if rows > 3 {
                    data[1 + strides[0] + (columns - 2) * strides[1]] = <$ty>::NAN;
                    data[1 + (rows - 2) * strides[0] + strides[1]] = <$ty>::NAN;
                }
                let source = Tensor::from_slice_on(&data, &[data.len()], device)
                    .await?
                    .view(DynLayout::strided(&[rows, columns], &strides)?, 1)?;
                for (axis, target) in [(None, vec![]), (Some(0), vec![1, columns]), (Some(1), vec![rows, 1])] {
                    let count = target.iter().product();
                    for which in [Extremum::Min, Extremum::Max] {
                        let maximum = which == Extremum::Max;
                        let mut expected = vec![0 as $ty; count];
                        let mut expected_indices = vec![u32::MAX; count];
                        // Enumerate logical coordinates independently of the plan's coalescing and traversal.
                        for r in 0..rows {
                            for c in 0..columns {
                                let (bucket, pos) = match axis {
                                    Some(0) => (c, r),
                                    Some(1) => (r, c),
                                    None => (0, r * columns + c),
                                    _ => unreachable!(),
                                };
                                let x = data[1 + r * strides[0] + c * strides[1]];
                                let best = expected[bucket];
                                if expected_indices[bucket] == u32::MAX
                                    || (!best.is_nan() && (x.is_nan() || if maximum { x > best } else { x < best }))
                                {
                                    expected[bucket] = x;
                                    expected_indices[bucket] = pos as u32;
                                }
                            }
                        }
                        let actual = if maximum {
                            reduction::max_to_shape(&source, &target).await?
                        } else {
                            reduction::min_to_shape(&source, &target).await?
                        };
                        let actual = actual.to_device(&Device::Cpu).await?;
                        for (a, b) in actual.as_slice::<$ty>()?.iter().zip(&expected) {
                            assert!(a == b || (a.is_nan() && b.is_nan()));
                        }
                        if let Some(axis) = axis {
                            let actual = extreme_index(&source, axis, which, true)?;
                            assert_eq!(
                                actual.to_device(&Device::Cpu).await?.as_slice::<u32>()?,
                                expected_indices
                            );
                        }
                    }
                }
            }
        }};
    }
    check!(f32);
    check!(f64);
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA images in CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_reductions_and_gradients() -> Result<()> {
    let images =
        clumsy_kernels::Image::from_directory(std::path::Path::new(&std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?))?;
    let device = Device::cuda_with_images(0, images)?;
    reference(&device, true).await?;
    full_sum_replay(&device).await?;
    column_sum_replay(&device).await?;
    gradients(&device).await?;
    Ok(())
}
