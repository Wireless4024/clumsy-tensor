//! Weight metadata selects FP8 compute; explicit scale overrides retain bias and dense output precision.
use clumsy_nn::{
    DType,
    Device,
    Fp8Scale,
    Module,
    Result,
    Tensor,
    TensorMut,
    VarBuilder,
    VarStore,
    linear_b,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    BF16,
    F16,
    QuantizedFormat,
};

fn round(value: f32, dtype: DType) -> f32 {
    match dtype {
        DType::F32 => value,
        DType::F16 => F16::from_f32(value).to_f32(),
        DType::BF16 => BF16::from_f32(value).to_f32(),
        _ => unreachable!(),
    }
}
async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .as_slice::<f32>()?
        .to_vec())
}
async fn bias(dtype: DType, device: &Device) -> Result<TensorMut> {
    let values = [0.3f32, -0.2, 0.7];
    match dtype {
        DType::F32 => TensorMut::from_slice_on(&values, &[3], device).await,
        DType::F16 => TensorMut::from_slice_on(&values.map(F16::from_f32), &[3], device).await,
        DType::BF16 => TensorMut::from_slice_on(&values.map(BF16::from_f32), &[3], device).await,
        _ => unreachable!(),
    }
}

async fn run(device: &Device) -> Result<()> {
    let weights = [
        [1f32, -2., 0.5, 4., -0.25],
        [0.5, 1., -4., 2., 0.25],
        [-1., 0.25, 2., -0.5, 4.],
    ];
    let source = [0.53f32, -1.07, 2.18, 0.28, -0.41];
    let mut maximum = 0f32;
    for (format, codes, quantized) in [
        (
            QuantizedFormat::ScaledF8E4M3FN,
            [
                0x38u8, 0xc0, 0x30, 0x48, 0xa8, 0x30, 0x38, 0xc8, 0x40, 0x28, 0xb8, 0x28, 0x40, 0xb0, 0x48,
            ],
            [1f32, -2.25, 4.5, 0.5625, -0.8125],
        ),
        (
            QuantizedFormat::ScaledF8E5M2,
            [
                0x3cu8, 0xc0, 0x38, 0x44, 0xb4, 0x38, 0x3c, 0xc4, 0x40, 0x34, 0xbc, 0x34, 0x40, 0xb8, 0x44,
            ],
            [1f32, -2., 4., 0.5, -0.875],
        ),
    ] {
        let mut raw = 0.7f32.to_le_bytes().to_vec();
        raw.resize(16, 0);
        raw.extend(codes);
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let store = VarStore::new();
            store.insert_quantized_parameter(
                "proj.weight",
                clumsy_tensor::quantized::from_encoded_format(format, &raw, device)
                    .await?
                    .reshape(&[3, 5])?
                    .with_dequant_dtype(dtype)?,
            )?;
            store.insert_parameter("proj.bias", bias(dtype, device).await?)?;
            let ordinary = linear_b(
                5,
                3,
                true,
                VarBuilder::from_store(store.clone(), dtype, device.clone()).pp("proj"),
            )
            .await?;
            assert!(
                ordinary
                    .clone()
                    .with_fp8_training(format, Fp8Scale::AbsMax, Fp8Scale::AbsMax)
                    .is_err()
            );
            assert!(
                linear_b(
                    5,
                    3,
                    true,
                    VarBuilder::from_store(store.clone(), dtype, device.clone())
                        .with_fp8_training(format, Fp8Scale::AbsMax, Fp8Scale::AbsMax)?
                        .pp("proj")
                )
                .await
                .is_err()
            );
            for scale in [0., -1., f32::NAN, f32::INFINITY] {
                assert!(ordinary.clone().with_fp8_compute(Fp8Scale::Value(scale)).is_err());
                assert!(
                    VarBuilder::from_store(store.clone(), dtype, device.clone())
                        .with_fp8_compute(Fp8Scale::Value(scale))
                        .is_err()
                );
            }
            let layer = ordinary.clone().with_fp8_compute(Fp8Scale::Value(0.5))?;
            let builder_layer = linear_b(
                5,
                3,
                true,
                VarBuilder::from_store(store.clone(), dtype, device.clone())
                    .with_fp8_compute(Fp8Scale::Value(0.5))?
                    .pp("unused")
                    .root()
                    .with_dtype(dtype)
                    .with_device(device.clone())
                    .pp("proj"),
            )
            .await?;
            assert!(layer.weight().quantization().is_some());
            assert_eq!(layer.weight().quantization(), Some(format));
            for shape in [&[5][..], &[2, 2, 5][..]] {
                let rows = shape.iter().product::<usize>() / 5;
                let factors = [1f32, -1., 2., -2.];
                let input_values = (0..rows)
                    .flat_map(|row| source.map(|x| x * factors[row]))
                    .collect::<Vec<_>>();
                let input = Tensor::from_slice_on(&input_values, shape, device)
                    .await?
                    .to_dtype(dtype)
                    .await?;
                let output = layer.forward_single(&input).await?;
                assert_eq!(output.dtype(), dtype);
                let mut expected_shape = shape.to_vec();
                *expected_shape.last_mut().unwrap() = 3;
                assert_eq!(output.layout().dims().collect::<Vec<_>>(), expected_shape);
                let got = values(&output).await?;
                assert_eq!(
                    values(&builder_layer.forward_single(&input).await?).await?,
                    got,
                    "derived builders must retain the explicit compute policy"
                );
                for row in 0..rows {
                    for column in 0..3 {
                        // These nearest FP8 values and weight bytes are hand specified.
                        // Bias follows the cast of the matrix result, in the dense dtype.
                        let dot = (0..5)
                            .map(|i| quantized[i] * factors[row] * weights[column][i])
                            .sum::<f32>();
                        let matmul = round((dot * 0.5) * 0.7, dtype);
                        let expected = round(matmul + round([0.3, -0.2, 0.7][column], dtype), dtype);
                        let error = (got[row * 3 + column] - expected).abs() / expected.abs().max(1.);
                        maximum = maximum.max(error);
                        assert!(
                            error <= 2e-5,
                            "{format:?} {dtype:?} {shape:?} [{row},{column}]: {} vs {expected}",
                            got[row * 3 + column]
                        );
                    }
                }
                let automatic = ordinary.forward_single(&input).await?;
                let matrix = if shape.len() == 1 {
                    input.reshape(&[1, 5])?
                } else {
                    input.clone()
                };
                let expected = clumsy_tensor::operation::linalg::scaled_mm(
                    &matrix,
                    &store.get("proj.weight")?.permute(&[1, 0])?,
                    Fp8Scale::AbsMax,
                )
                .await?;
                let expected = expected.reshape(&expected_shape)?.add(&store.get("proj.bias")?).await?;
                assert_eq!(
                    values(&automatic).await?,
                    values(&expected).await?,
                    "scaled FP8 weights must select FP8 compute without a policy"
                );
            }
            assert_eq!(
                clumsy_tensor::quantized::encoded_bytes(&store.get("proj.weight")?).await?,
                raw
            );
            assert_eq!(store.get("proj.bias")?.dtype(), dtype);
            // Default AbsMax handles zero input without changing the bias.
            let automatic = ordinary;
            let zero = Tensor::from_slice_on(&[0f32; 5], &[5], device)
                .await?
                .to_dtype(dtype)
                .await?;
            assert_eq!(
                values(&automatic.forward_single(&zero).await?).await?,
                [0.3, -0.2, 0.7].map(|x| round(x, dtype))
            );
        }
    }
    let store = VarStore::new();
    store.insert_parameter(
        "dense.weight",
        TensorMut::from_slice_on(&[1f32; 15], &[3, 5], device).await?,
    )?;
    let dense = linear_b(
        5,
        3,
        false,
        VarBuilder::from_store(store.clone(), DType::F32, device.clone()).pp("dense"),
    )
    .await?;
    let dense_policy = linear_b(
        5,
        3,
        false,
        VarBuilder::from_store(store, DType::F32, device.clone())
            .with_fp8_compute(Fp8Scale::AbsMax)?
            .pp("dense"),
    )
    .await?;
    let input = Tensor::from_slice_on(&source, &[1, 5], device).await?;
    assert_eq!(
        values(&dense.forward_single(&input).await?).await?,
        values(&dense_policy.forward_single(&input).await?).await?
    );
    assert!(dense.with_fp8_compute(Fp8Scale::AbsMax).is_err());
    #[cfg(feature = "ggml")]
    {
        let store = VarStore::new();
        store.insert_quantized_parameter(
            "q8.weight",
            clumsy_tensor::quantized::from_blocks(
                &[clumsy_compute::encoding::Q8_0 {
                    scale: clumsy_tensor::F16::ONE,
                    codes: [1; 32],
                }],
                device,
            )
            .await?
            .reshape(&[1, 32])?,
        )?;
        let q8 = linear_b(
            32,
            1,
            false,
            VarBuilder::from_store(store.clone(), DType::F32, device.clone()).pp("q8"),
        )
        .await?;
        let q8_policy = linear_b(
            32,
            1,
            false,
            VarBuilder::from_store(store, DType::F32, device.clone())
                .with_fp8_compute(Fp8Scale::AbsMax)?
                .pp("q8"),
        )
        .await?;
        let input = Tensor::from_slice_on(&[0.53f32; 32], &[1, 32], device).await?;
        assert_eq!(
            values(&q8.forward_single(&input).await?).await?,
            values(&q8_policy.forward_single(&input).await?).await?
        );
        assert!(q8.with_fp8_compute(Fp8Scale::AbsMax).is_err());
    }
    training_policy(device).await?;
    println!(
        "FP8_LINEAR_PASS {device:?}: automatic and explicit scales, both formats, three output dtypes, vector/batch+bias, unchanged weights; maximum normalized error {maximum:e}"
    );
    Ok(())
}

async fn training_policy(device: &Device) -> Result<()> {
    let weights = [
        1f32, -2., 0.5, 4., -0.25, 0.5, 1., -4., 2., 0.25, -1., 0.25, 2., -0.5, 4.,
    ];
    for format in [QuantizedFormat::ScaledF8E4M3FN, QuantizedFormat::ScaledF8E5M2] {
        for dtype in [DType::BF16, DType::F32] {
            let store = VarStore::new();
            let source = Tensor::from_slice_on(&weights, &[3, 5], device)
                .await?
                .to_dtype(dtype)
                .await?;
            let canonical = store.insert_parameter("proj.weight", TensorMut::copy(&source).await?)?;
            let variables = VarBuilder::from_existing(store.clone(), dtype, device.clone());
            let ordinary = linear_b(5, 3, false, variables.pp("proj")).await?;
            let selected = ordinary
                .clone()
                .with_fp8_training(format, Fp8Scale::AbsMax, Fp8Scale::AbsMax)?;
            let built = linear_b(
                5,
                3,
                false,
                variables
                    .clone()
                    .with_fp8_compute(Fp8Scale::Value(0.5))?
                    .with_fp8_training(format, Fp8Scale::AbsMax, Fp8Scale::AbsMax)?
                    .pp("unused")
                    .root()
                    .pp("proj"),
            )
            .await?;
            let replaced = linear_b(
                5,
                3,
                false,
                variables
                    .clone()
                    .with_fp8_training(format, Fp8Scale::AbsMax, Fp8Scale::AbsMax)?
                    .with_fp8_compute(Fp8Scale::AbsMax)?
                    .pp("proj"),
            )
            .await?;
            assert!(selected.weight().as_tensor()?.shares_storage(&canonical));
            assert!(built.weight().as_tensor()?.shares_storage(&canonical));
            assert_eq!(store.parameters().len(), 1);
            let input = Tensor::from_slice_on(&[0.53f32, -1.07, 2.18, 0.28, -0.41], &[1, 5], device)
                .await?
                .to_dtype(dtype)
                .await?;
            let mut previous = None;
            for factor in [1f32, 1.5] {
                let updated = Tensor::from_slice_on(&weights.map(|value| value * factor), &[3, 5], device)
                    .await?
                    .to_dtype(dtype)
                    .await?;
                store.set("proj.weight", &updated).await?;
                let current = store.get("proj.weight")?;
                let packed = match format {
                    QuantizedFormat::ScaledF8E4M3FN => {
                        clumsy_tensor::quantized::quantize_with::<clumsy_compute::encoding::ScaledF8E4M3FN>(
                            &current,
                            Fp8Scale::AbsMax,
                        )
                        .await?
                    }
                    QuantizedFormat::ScaledF8E5M2 => {
                        clumsy_tensor::quantized::quantize_with::<clumsy_compute::encoding::ScaledF8E5M2>(
                            &current,
                            Fp8Scale::AbsMax,
                        )
                        .await?
                    }
                    _ => unreachable!(),
                };
                let expected =
                    clumsy_tensor::operation::linalg::scaled_mm(&input, &packed.permute(&[1, 0])?, Fp8Scale::AbsMax)
                        .await?;
                let actual = selected.forward_single(&input).await?;
                assert_eq!(actual.dtype(), dtype);
                let actual = values(&actual).await?;
                assert_eq!(actual, values(&expected).await?);
                assert_eq!(actual, values(&built.forward_single(&input).await?).await?);
                assert_eq!(
                    values(&replaced.forward_single(&input).await?).await?,
                    values(&ordinary.forward_single(&input).await?).await?,
                    "the last builder policy must replace the earlier policy"
                );
                if let Some(previous) = previous {
                    assert_ne!(
                        actual, previous,
                        "training policy must prepare the current weight every forward"
                    );
                }
                previous = Some(actual);
                assert!(current.quantization().is_none() && current.shares_storage(&canonical));
                assert_eq!(values(&current).await?, values(&updated).await?);
            }
            for scale in [0., -1., f32::NAN, f32::INFINITY] {
                assert!(
                    ordinary
                        .clone()
                        .with_fp8_training(format, Fp8Scale::Value(scale), Fp8Scale::AbsMax)
                        .is_err()
                );
                assert!(
                    ordinary
                        .clone()
                        .with_fp8_training(format, Fp8Scale::AbsMax, Fp8Scale::Value(scale))
                        .is_err()
                );
                assert!(
                    variables
                        .clone()
                        .with_fp8_training(format, Fp8Scale::Value(scale), Fp8Scale::AbsMax)
                        .is_err()
                );
                assert!(
                    variables
                        .clone()
                        .with_fp8_training(format, Fp8Scale::AbsMax, Fp8Scale::Value(scale))
                        .is_err()
                );
            }
            assert!(
                ordinary
                    .clone()
                    .with_fp8_training(QuantizedFormat::Q8_0, Fp8Scale::AbsMax, Fp8Scale::AbsMax)
                    .is_err()
            );
            assert!(
                variables
                    .with_fp8_training(QuantizedFormat::Q8_0, Fp8Scale::AbsMax, Fp8Scale::AbsMax)
                    .is_err()
            );
        }
    }
    let store = VarStore::new();
    store.insert_parameter(
        "proj.weight",
        TensorMut::from_slice_on(&[1f64; 15], &[3, 5], device).await?,
    )?;
    let variables = VarBuilder::from_existing(store, DType::F64, device.clone());
    let ordinary = linear_b(5, 3, false, variables.pp("proj")).await?;
    assert!(
        ordinary
            .with_fp8_training(QuantizedFormat::ScaledF8E4M3FN, Fp8Scale::AbsMax, Fp8Scale::AbsMax)
            .is_err()
    );
    assert!(
        linear_b(
            5,
            3,
            false,
            variables
                .with_fp8_training(QuantizedFormat::ScaledF8E4M3FN, Fp8Scale::AbsMax, Fp8Scale::AbsMax)?
                .pp("proj")
        )
        .await
        .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_fp8_linear() -> Result<()> {
    run(&Device::Cpu).await
}

async fn block_training_optimizer(device: &Device) -> Result<()> {
    use clumsy_nn::{
        Sgd,
        SgdConfig,
    };
    const N: usize = 128;
    const K: usize = 128;
    for (dtype, gradient_dtype) in [
        (DType::F32, DType::F32),
        (DType::BF16, DType::F32),
        (DType::BF16, DType::BF16),
    ] {
        let store = VarStore::for_training()?;
        let source = Tensor::from_slice_on(&vec![0.5f32; N * K], &[N, K], device)
            .await?
            .to_dtype(dtype)
            .await?;
        let canonical = store.insert_parameter(
            "proj.weight",
            TensorMut::copy(&source).await?.with_grad_dtype(gradient_dtype)?,
        )?;
        store.alias("tied.weight", "proj.weight")?;
        let variables = VarBuilder::from_existing(store.clone(), dtype, device.clone());
        let layer = linear_b(K, N, false, variables.pp("proj"))
            .await?
            .with_fp8_block_training()?;
        let tied = linear_b(
            K,
            N,
            false,
            variables.with_fp8_block_training()?.pp("unused").root().pp("tied"),
        )
        .await?;
        let canonical_id = canonical.id();
        assert_eq!(store.get("tied.weight")?.id(), canonical_id);
        assert_eq!(layer.weight().as_tensor()?.id(), canonical_id);
        assert_eq!(tied.weight().as_tensor()?.id(), canonical_id);
        assert!(layer.weight().as_tensor()?.shares_storage(&canonical));
        assert!(tied.weight().as_tensor()?.shares_storage(&canonical));
        assert!(canonical.quantization().is_none());
        assert_eq!(canonical.dtype(), dtype);
        assert_eq!(canonical.gradient_spec().unwrap().dtype(), gradient_dtype);
        assert_eq!(
            store
                .parameters()
                .iter()
                .map(|parameter| parameter.name().to_owned())
                .collect::<Vec<_>>(),
            ["proj.weight".to_owned()]
        );
        let input_values = (0..2 * K)
            .map(|index| {
                let factor = (index / K + 1) as f32;
                if index % K == K - 1 {
                    448.0 * factor
                } else {
                    1.0625 * factor
                }
            })
            .collect::<Vec<_>>();
        let input = Tensor::from_slice_on(&input_values, &[2, K], device)
            .await?
            .to_dtype(dtype)
            .await?
            .with_grad_dtype(gradient_dtype)?;
        let input_before = to_le_bytes(&input).await?;
        let canonical_before = to_le_bytes(&canonical).await?;
        let seed = Tensor::from_slice_on(&vec![1f32; 2 * N], &[2, N], device).await?;
        let old = layer.forward_single(&input).await?;
        assert_eq!(old.dtype(), dtype);
        assert_eq!(old.gradient_spec().unwrap().dtype(), DType::F32);
        let mut expected_output = vec![round(287.5, dtype); N];
        expected_output.extend(vec![round(575.0, dtype); N]);
        let old_values = values(&old).await?;
        assert_eq!(old_values, expected_output);
        assert_eq!(values(&tied.forward_single(&input).await?).await?, expected_output);
        assert_eq!(to_le_bytes(&canonical).await?, canonical_before);
        let gradients = backward(&old, Some(&seed), BackwardMode::Detached).await?;
        let da = gradients.get(&input)?.expect("original activation gradient");
        let dw = gradients.get(&canonical)?.expect("canonical weight gradient");
        assert_eq!(da.dtype(), gradient_dtype);
        assert_eq!(dw.dtype(), gradient_dtype);
        assert!(da.device().same_device(&input.device()));
        assert!(dw.device().same_device(&canonical.device()));
        assert_eq!(da.layout().dims().collect::<Vec<_>>(), [2, K]);
        assert_eq!(dw.layout().dims().collect::<Vec<_>>(), [N, K]);
        let expected_da = vec![64f32; 2 * K];
        let expected_dw = (0..N * K)
            .map(|index| if index % K == K - 1 { 1344f32 } else { 3f32 })
            .collect::<Vec<_>>();
        assert_eq!(values(da).await?, expected_da);
        assert_eq!(values(dw).await?, expected_dw);
        assert_eq!(
            values(gradients.get(&store.get("tied.weight")?)?.expect("alias gradient")).await?,
            expected_dw
        );
        let optimizer_state = VarStore::new();
        let mut optimizer = Sgd::new(
            store.parameters(),
            SgdConfig {
                learning_rate: 1.0 / 16.0,
                momentum: 0.0,
                weight_decay: 0.0,
            },
            VarBuilder::from_store(optimizer_state.clone(), DType::F32, device.clone()).pp("optimizer"),
        )
        .await?;
        assert_eq!(optimizer.step(&gradients).await?, 1);
        assert_eq!(optimizer.step_count()?, 1);
        assert_eq!(optimizer.parameter_update_count("proj.weight")?, 1);
        assert_eq!(optimizer.velocity("proj.weight")?.dtype(), DType::F32);
        assert!(
            optimizer
                .velocity("tied.weight")?
                .shares_storage(optimizer.velocity("proj.weight")?)
        );
        drop(gradients);
        let current = store.get("proj.weight")?;
        let expected_updated = (0..N * K)
            .map(|index| if index % K == K - 1 { -83.5f32 } else { 0.3125f32 })
            .collect::<Vec<_>>();
        assert_eq!(values(&current).await?, expected_updated);
        assert_eq!(current.id(), canonical_id);
        assert_eq!(store.get("tied.weight")?.id(), canonical_id);
        assert!(current.shares_storage(&canonical));
        assert!(current.quantization().is_none());
        assert_eq!(current.dtype(), dtype);
        let fresh = layer.forward_single(&input).await?;
        let fresh_values = values(&fresh).await?;
        assert_ne!(fresh_values, old_values);
        assert_eq!(values(&tied.forward_single(&input).await?).await?, fresh_values);
        drop(layer);
        drop(tied);
        let replay = backward(&old, Some(&seed), BackwardMode::Detached).await?;
        assert_eq!(
            values(replay.get(&input)?.expect("retained activation gradient")).await?,
            expected_da
        );
        assert_eq!(
            values(replay.get(&canonical)?.expect("retained weight gradient")).await?,
            expected_dw
        );
        assert_eq!(values(&old).await?, old_values);
        let fresh_gradients = backward(&fresh, Some(&seed), BackwardMode::Detached).await?;
        assert_ne!(
            values(fresh_gradients.get(&input)?.expect("fresh activation gradient")).await?,
            expected_da
        );
        assert_eq!(to_le_bytes(&input).await?, input_before);
        assert_eq!(store.parameters().len(), 1);
        let info = store.info();
        assert_eq!(info.len(), 1);
        assert_eq!(info[0].name.to_string(), "proj.weight");
        assert_eq!(info[0].dtype, dtype);
        assert!(info[0].encoding.is_none());
        assert!(store.get("proj.weight_scale_inv").is_err());
        assert_eq!(optimizer_state.parameters().len(), 0);
        println!(
            "FP8_BLOCK_LINEAR_TRAINING_PASS {device:?} canonical={dtype:?} gradient={gradient_dtype:?}: tied identity, exact SGD update, retained backward, fresh encoding"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_fp8_block_training() -> Result<()> {
    block_training_optimizer(&Device::Cpu).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA DATA/NN/OPTIM and support images"]
async fn cuda_fp8_block_training() -> Result<()> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES").expect("current kernel images");
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?;
    block_training_optimizer(&Device::cuda_with_images(0, images)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP DATA/NN/OPTIM and support images"]
async fn hip_fp8_block_training() -> Result<()> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES").expect("current kernel images");
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?;
    block_training_optimizer(&Device::hip_with_images(0, images)?).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA NN/DATA/UNARY/REDUCE/BINARY built-ins or CLUMSY_TEST_KERNEL_IMAGES"]
async fn cuda_fp8_linear() -> Result<()> {
    let device = if let Some(path) = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES") {
        let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?;
        Device::cuda_with_images(0, images)?
    } else {
        Device::cuda(0)?
    };
    run(&device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP NN/DATA/UNARY/REDUCE/BINARY built-ins or CLUMSY_TEST_KERNEL_IMAGES"]
async fn hip_fp8_linear() -> Result<()> {
    let device = if let Some(path) = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES") {
        let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?;
        Device::hip_with_images(0, images)?
    } else {
        Device::hip(0)?
    };
    run(&device).await
}
