use clumsy_compute::{
    element::packet::Axes,
    memory::Global,
};
use clumsy_kernels::indexing::{
    arguments::IndexValue,
    backward::{
        IndexBackwardArgs,
        flat::{
            FlatArgs,
            FlatKernel,
        },
    },
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorElement,
    TensorMut,
    U24,
    operation::kernel::Kernel,
};

#[path = "../../clumsy-kernels/indexing/tests/fixtures/mod.rs"]
mod fixtures;

fn bytes<T>(values: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

async fn raw<I, T, O>(device: &Device, case: fixtures::Case<I, T, O>) -> Result<()>
where
    I: TensorElement + FlatKernel<T, O>,
    T: TensorElement + IndexValue,
    O: TensorElement + IndexValue,
{
    let ids = Tensor::from_slice_on(&case.indices, &[case.indices.len()], device).await?;
    let gradient = Tensor::from_slice_on(&case.gradient, &[case.gradient.len()], device).await?;
    let axes = Tensor::from_slice_on(&case.axes, &[8], device).await?;
    let len = case.expected.len();
    let mut expected = vec![case.guard];
    expected.extend_from_slice(&case.expected);
    expected.push(case.guard);
    for flat in [false, true] {
        if flat && (case.mode != 0 || !case.vector) {
            continue;
        }
        for replay in [false, true] {
            if replay && matches!(device, Device::Cpu) {
                continue;
            }
            let mut output = TensorMut::full(case.guard, &[len + 2], device).await?;
            let mut outputs = [&mut output];
            let bind = |i: &[clumsy_tensor::operation::kernel::Input<'_>],
                        o: &[clumsy_tensor::operation::kernel::Output<'_>]|
             -> Result<_> {
                Ok(IndexBackwardArgs {
                    indices: Global::new(unsafe { i[0].dense::<I>()?.add(case.index_offset) }),
                    gradient: Global::new(unsafe { i[1].dense::<T>()?.add(case.gradient_offset) }),
                    output: Global::new_mut(unsafe { o[0].dense::<O>()?.add(1) }),
                    axes: Axes::external(Global::new(i[2].dense::<u64>()?), 2),
                    len: len as u64,
                    axis: case.axis as u64,
                    index_count: case.count as u64,
                    mode: case.mode,
                    vector_indices: u32::from(case.vector),
                })
            };
            if flat {
                let entry = I::FLAT;
                let kernel = Kernel::new(device, &clumsy_kernels::INDEXING, &entry);
                let mut prepared = unsafe {
                    kernel
                        .prepare_into(&[&ids, &gradient, &axes], &mut outputs, &[], &(), |i, o, _| {
                            Ok(FlatArgs {
                                selection: bind(i, o)?,
                                destinations: case.target[case.axis] as u64,
                            })
                        })
                        .await?
                };
                if replay {
                    prepared.time(2)?;
                } else {
                    prepared.run()?;
                }
            } else {
                let entry = I::BACKWARD;
                let kernel = Kernel::new(device, &clumsy_kernels::INDEXING, &entry);
                let mut prepared = unsafe {
                    kernel
                        .prepare_into(&[&ids, &gradient, &axes], &mut outputs, &[], &(), |i, o, _| bind(i, o))
                        .await?
                };
                if replay {
                    prepared.time(2)?;
                } else {
                    prepared.run()?;
                }
            }
            assert_eq!(
                to_le_bytes(output.as_tensor()).await?,
                bytes(&expected),
                "{} flat={flat} replay={replay}",
                case.name
            );
            assert_eq!(to_le_bytes(&ids).await?, bytes(&case.indices));
            assert_eq!(to_le_bytes(&gradient).await?, bytes(&case.gradient));
        }
    }
    Ok(())
}

// Independent source-order oracle: quantize the actual input first, then use
// its contractual accumulator. F64 features separately expose reassociation
// and an accidental F32 accumulator; the other types expose early rounding.
fn large_case(dtype: DType, hot: bool) -> fixtures::Case<i64, f64, f64> {
    let (destinations, columns, count) = (257usize, 33usize, 16129usize);
    let stride = columns * 2 + 1;
    let mut indices = vec![0i64; count * 2 + 1];
    let mut gradient = vec![37f64; count * stride + 1];
    let mut expected = vec![0f64; destinations * columns];
    for j in 0..count {
        let id = if j % 251 == 17 {
            i64::MAX
        } else if hot {
            37
        } else {
            ((j * 17 + 3) % destinations) as i64
        };
        indices[1 + j * 2] = id;
        for c in 0..columns {
            let scale = match dtype {
                DType::BF16 => 256.,
                DType::F64 if c.is_multiple_of(2) => 9007199254740992.,
                _ => 16777216.,
            };
            let value = if id == i64::MAX {
                f64::NAN
            } else {
                [scale, 1., -scale, 3.][j % 4]
            };
            let value = match dtype {
                DType::BF16 => f64::from(BF16::from_f32(value as f32).to_f32()),
                DType::F32 => f64::from(value as f32),
                _ => value,
            };
            gradient[1 + j * stride + c * 2] = value;
            if id != i64::MAX {
                let sum = &mut expected[id as usize * columns + c];
                *sum = if dtype == DType::F64 {
                    *sum + value
                } else {
                    f64::from(*sum as f32 + value as f32)
                };
            }
        }
    }
    fixtures::Case {
        name: if hot {
            "large_strided_repeated"
        } else {
            "large_strided_distributed"
        },
        indices,
        gradient,
        index_offset: 1,
        gradient_offset: 1,
        target: [destinations, columns],
        axes: [
            destinations as u64,
            columns as u64,
            count as u64,
            columns as u64,
            stride as u64,
            2,
            2,
            0,
        ],
        axis: 0,
        count,
        mode: 0,
        vector: true,
        guard: 37.,
        expected,
    }
}

fn convert_case<T, O>(
    case: fixtures::Case<i64, f64, f64>,
    input: impl Fn(f64) -> T,
    output: impl Fn(f64) -> O,
) -> fixtures::Case<i64, T, O> {
    fixtures::Case {
        name: case.name,
        indices: case.indices,
        gradient: case.gradient.into_iter().map(input).collect(),
        index_offset: case.index_offset,
        gradient_offset: case.gradient_offset,
        target: case.target,
        axes: case.axes,
        axis: case.axis,
        count: case.count,
        mode: case.mode,
        vector: case.vector,
        guard: output(case.guard),
        expected: case.expected.into_iter().map(output).collect(),
    }
}

async fn raw_contracts(device: &Device) -> Result<()> {
    macro_rules! values {
        ($zero:expr,$sentinel:expr) => {{
            raw(
                device,
                fixtures::ordered_vector($zero, $sentinel, |v| v as f32, |v| v as f32),
            )
            .await?;
            raw(device, fixtures::ordered_vector($zero, $sentinel, |v| v, |v| v)).await?;
            raw(
                device,
                fixtures::ordered_vector(
                    $zero,
                    $sentinel,
                    |v| BF16::from_f32(v as f32),
                    |v| BF16::from_f32(v as f32),
                ),
            )
            .await?;
            raw(
                device,
                fixtures::ordered_vector($zero, $sentinel, |v| BF16::from_f32(v as f32), |v| v as f32),
            )
            .await?;
            raw(
                device,
                fixtures::ordered_vector($zero, $sentinel, |v| v as f32, |v| BF16::from_f32(v as f32)),
            )
            .await?;
        }};
    }
    values!(0u8, u8::MAX);
    values!(0u16, u16::MAX);
    values!(0u32, u32::MAX);
    values!(0i64, i64::MAX);
    values!(U24::new(0), U24::new(U24::MAX));
    raw(device, fixtures::empty_selection()).await?;
    raw(device, fixtures::oversized_selection()).await?;
    raw(device, fixtures::cropped_gather(false)).await?;
    raw(device, fixtures::cropped_gather(true)).await?;
    let mut cropped = fixtures::ordered_vector(0i64, i64::MAX, |v| v as f32, |v| v as f32);
    cropped.axes[3] = 1;
    cropped.expected[1] = 0.;
    raw(device, cropped).await?;
    for mode in 0..4 {
        raw(device, fixtures::modes(mode)).await?;
    }
    for case in fixtures::overwrite_columns() {
        raw(device, case).await?;
    }
    for hot in [false, true] {
        raw(
            device,
            convert_case(large_case(DType::F32, hot), |v| v as f32, |v| v as f32),
        )
        .await?;
        raw(device, large_case(DType::F64, hot)).await?;
        raw(
            device,
            convert_case(
                large_case(DType::BF16, hot),
                |v| BF16::from_f32(v as f32),
                |v| BF16::from_f32(v as f32),
            ),
        )
        .await?;
    }
    Ok(())
}

async fn checked(device: &Device) -> Result<()> {
    for dtype in [DType::F32, DType::F64, DType::BF16] {
        for hot in [false, true] {
            let case = large_case(dtype, hot);
            let [destinations, columns] = case.target;
            let ids = Tensor::from_slice_on(&case.indices, &[case.indices.len()], device).await?;
            let vector = ids.view(DynLayout::strided(&[case.count], &[2])?, 1)?;
            let source = Tensor::from_slice_on(&vec![0f64; destinations * columns], &case.target, device)
                .await?
                .to_dtype(dtype)
                .await?
                .with_grad_dtype(dtype)?;
            let seed = Tensor::from_slice_on(&case.gradient, &[case.gradient.len()], device)
                .await?
                .to_dtype(dtype)
                .await?
                .view(DynLayout::strided(&[case.count, columns], &[columns * 2 + 1, 2])?, 1)?;
            let selected = source.index_select(&vector, 0).await?;
            let gradients = backward(&selected, Some(&seed), BackwardMode::Detached).await?;
            let expected = Tensor::from_slice_on(&case.expected, &case.target, &Device::Cpu)
                .await?
                .to_dtype(dtype)
                .await?;
            assert_eq!(
                to_le_bytes(gradients.get(&source)?.unwrap()).await?,
                to_le_bytes(&expected).await?,
                "checked {dtype:?} hot={hot}"
            );
        }
    }
    let case = large_case(DType::F32, true);
    let [destinations, columns] = case.target;
    let mut ids = TensorMut::from_slice_on(&case.indices, &[case.indices.len()], device).await?;
    let vector = ids.as_tensor().view(DynLayout::strided(&[case.count], &[2])?, 1)?;
    let source = Tensor::from_slice_on(&vec![0f32; destinations * columns], &case.target, device)
        .await?
        .with_grad()?;
    let selected = source.index_select(&vector, 0).await?;
    let seed = Tensor::from_slice_on(&vec![1f32; case.count * columns], &[case.count, columns], device).await?;
    let before = backward(&selected, Some(&seed), BackwardMode::Detached).await?;
    let prior = to_le_bytes(before.get(&source)?.unwrap()).await?;
    ids.fill(destinations as i64).await?;
    let error = backward(&selected, Some(&seed), BackwardMode::Detached)
        .await
        .unwrap_err();
    assert!(format!("{error:#}").contains("logical position 0"), "{error:#}");
    assert_eq!(to_le_bytes(before.get(&source)?.unwrap()).await?, prior);
    device.synchronize().await
}

#[clumsy_tensor::test]
async fn cpu_storage_backward() -> Result<()> {
    raw_contracts(&Device::Cpu).await?;
    checked(&Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_tensor::test]
#[ignore = "requires current indexing/data images in CLUMSY_KERNEL_IMAGES"]
async fn cuda_storage_backward() -> Result<()> {
    let device = clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images()?;
    raw_contracts(&device).await?;
    checked(&device).await
}

#[cfg(feature = "hip")]
#[clumsy_tensor::test]
#[ignore = "requires current indexing/data images in CLUMSY_KERNEL_IMAGES"]
async fn hip_storage_backward() -> Result<()> {
    let device = clumsy_tensor::DeviceSelector::Hip(0).open_with_env_images()?;
    raw_contracts(&device).await?;
    checked(&device).await
}
