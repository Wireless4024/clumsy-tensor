use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use serde_json::Value;

fn builder(state: &VarStore, device: &Device) -> VarBuilder {
    VarBuilder::from_store(state.clone(), DType::F32, device.clone()).pp("optimizer")
}
fn config(nesterov: bool) -> AdamWConfig {
    AdamWConfig {
        nesterov,
        learning_rate: 0.01,
        beta1: 0.5,
        beta2: 0.25,
        epsilon: 1.,
        weight_decay: 0.2,
    }
}
fn options(master_weights: MasterWeights) -> AdamWOptions {
    AdamWOptions {
        moments: MomentPolicy::Bnb8 { min_elements: 0 },
        master_weights,
    }
}
fn selection(model: &VarStore, dtype: DType) -> Result<Parameters> {
    let mut parameters = model.parameters();
    for (_, options) in parameters.options_mut() {
        options.gradient_dtype = Some(dtype);
    }
    Ok(parameters)
}
async fn gradient(len: usize, step: usize, dtype: DType, device: &Device) -> Result<Tensor> {
    let values: Vec<f32> = (0..len).map(|i| ((i + step) % 17) as f32 * 0.1 - 0.8).collect();
    Tensor::from_slice_on(&values, &[len], device)
        .await?
        .to_dtype(dtype)
        .await
}
async fn advance(adam: &mut AdamW, begin: usize, end: usize, len: usize, dtype: DType, device: &Device) -> Result<()> {
    for step in begin..end {
        let gradient = gradient(len, step, dtype, device).await?;
        let before = to_le_bytes(&gradient).await?;
        assert_eq!(adam.step_with(async |_| Ok(Some(gradient.clone()))).await?, 1);
        assert_eq!(to_le_bytes(&gradient).await?, before);
    }
    Ok(())
}
async fn trajectories(device: &Device) -> Result<()> {
    let lengths: &[usize] = if matches!(device, Device::Cpu) {
        &[0, 1, 255, 256, 257, 1025]
    } else {
        &[0, 1, 255, 256, 257, 1025, 262145]
    };
    for parameter_dtype in [DType::F32, DType::BF16] {
        for gradient_dtype in [DType::F32, DType::BF16] {
            for master in [MasterWeights::Parameter, MasterWeights::Working] {
                for nesterov in [false, true] {
                    for &len in lengths {
                        let model = VarStore::new();
                        let original = TensorMut::full(2f32, &[len], device)
                            .await?
                            .to_dtype(parameter_dtype)
                            .await?;
                        model.insert_parameter("p", TensorMut::copy(&original).await?)?;
                        model.alias("tied", "p")?;
                        let state = VarStore::new();
                        let mut adam = if master == MasterWeights::Parameter {
                            AdamW::new(
                                selection(&model, gradient_dtype)?,
                                config(nesterov),
                                builder(&state, device),
                            )
                            .await?
                        } else {
                            AdamW::new_with_options(
                                selection(&model, gradient_dtype)?,
                                config(nesterov),
                                StepSchedules::default(),
                                options(master),
                                builder(&state, device),
                            )
                            .await?
                        };
                        assert_eq!(adam.options()?.master_weights, master);
                        assert_eq!(adam.master_weight("p")?.is_some(), master == MasterWeights::Working);
                        assert!(adam.moments("p").is_err());
                        assert!(matches!(
                            adam.moment_format("tied")?,
                            MomentFormat::Bnb8 { block_size: 256, .. }
                        ));
                        let encoded = adam.encoded_moments("p")?;
                        assert_eq!(encoded.first.dtype(), DType::U8);
                        assert_eq!(encoded.first.numel(), len);
                        assert_eq!(encoded.first_scale.numel(), len.div_ceil(256));
                        assert_eq!(state.len(), if master == MasterWeights::Working { 5 } else { 4 });
                        let dense_model = VarStore::new();
                        dense_model.insert_parameter("p", TensorMut::copy(&original).await?)?;
                        let mut dense = AdamW::new_with_options(
                            selection(&dense_model, gradient_dtype)?,
                            config(nesterov),
                            StepSchedules::default(),
                            AdamWOptions {
                                moments: MomentPolicy::Dense,
                                master_weights: master,
                            },
                            builder(&VarStore::new(), device),
                        )
                        .await?;
                        advance(&mut adam, 0, 1, len, gradient_dtype, device).await?;
                        advance(&mut dense, 0, 1, len, gradient_dtype, device).await?;
                        let actual = model
                            .get("p")?
                            .to_dtype(DType::F32)
                            .await?
                            .to_device(&Device::Cpu)
                            .await?;
                        let expected = dense_model
                            .get("p")?
                            .to_dtype(DType::F32)
                            .await?
                            .to_device(&Device::Cpu)
                            .await?;
                        for (&a, &b) in actual.as_slice::<f32>()?.iter().zip(expected.as_slice::<f32>()?.iter()) {
                            assert!(
                                (a - b).abs() < 2e-6,
                                "first update must use fresh unquantized moments: {a} != {b}"
                            );
                        }
                        let saved_model = model.to_safetensors().await?;
                        let saved_state = state.to_safetensors().await?;
                        assert_eq!(adam.step_with(async |_| Ok(None)).await?, 0);
                        assert_eq!(state.to_safetensors().await?, saved_state);
                        advance(&mut adam, 1, 4, len, gradient_dtype, device).await?;
                        let loaded =
                            VarStore::from_safetensors(&saved_model, device.clone(), LoadMode::Inference).await?;
                        let loaded_state =
                            VarStore::from_safetensors(&saved_state, device.clone(), LoadMode::Inference).await?;
                        let mut resumed = AdamW::new(
                            selection(&loaded, gradient_dtype)?,
                            config(nesterov),
                            builder(&loaded_state, device),
                        )
                        .await?;
                        advance(&mut resumed, 1, 4, len, gradient_dtype, device).await?;
                        assert_eq!(loaded.to_safetensors().await?, model.to_safetensors().await?);
                        assert_eq!(loaded_state.to_safetensors().await?, state.to_safetensors().await?);
                        assert_eq!(adam.parameter_update_count("tied")?, 4);
                        model.restore_safetensors(&saved_model).await?;
                        state.restore_safetensors(&saved_state).await?;
                        advance(&mut adam, 1, 4, len, gradient_dtype, device).await?;
                        assert_eq!(model.to_safetensors().await?, loaded.to_safetensors().await?);
                        let decoded = adam.encoded_moments("p")?.decode().await?;
                        assert_eq!(decoded.0.numel(), len);
                        assert_eq!(decoded.1.dtype(), DType::F32);
                    }
                }
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_native_bnb8_api_and_exact_physical_resume() -> Result<()> {
    trajectories(&Device::Cpu).await
}

#[clumsy_compute_macros::test]
async fn automatic_moments_resolve_each_parameter_without_master_weights() -> Result<()> {
    let device = Device::Cpu;
    let model = VarStore::new();
    for (name, dtype) in [("f32", DType::F32), ("bf16", DType::BF16), ("f16", DType::F16)] {
        let value = TensorMut::full(2f32, &[257], &device).await?.to_dtype(dtype).await?;
        model.insert_parameter(name, TensorMut::copy(&value).await?)?;
    }
    let state = VarStore::new();
    let mut adam = AdamW::new(model.parameters(), config(true), builder(&state, &device)).await?;
    assert_eq!(adam.options()?, AdamWOptions::default());
    for name in ["f32", "bf16"] {
        assert!(matches!(adam.moment_format(name)?, MomentFormat::Bnb8 { .. }));
        assert!(adam.master_weight(name)?.is_none());
    }
    assert_eq!(adam.moment_format("f16")?, &MomentFormat::Dense);
    assert!(adam.master_weight("f16")?.is_none());
    let gradient = gradient(257, 0, DType::F32, &device).await?;
    assert_eq!(adam.step_with(async |_| Ok(Some(gradient.clone()))).await?, 3);
    let saved = state.to_safetensors().await?;
    let loaded = VarStore::from_safetensors(&saved, device.clone(), LoadMode::Inference).await?;
    let resumed = AdamW::new(model.parameters(), config(true), builder(&loaded, &device)).await?;
    for name in ["f32", "bf16", "f16"] {
        assert_eq!(resumed.moment_format(name)?, adam.moment_format(name)?);
    }
    assert_eq!(loaded.to_safetensors().await?, saved);
    assert!(
        AdamW::new_with_options(
            model.parameters(),
            config(true),
            StepSchedules::default(),
            AdamWOptions {
                moments: MomentPolicy::Dense,
                ..Default::default()
            },
            builder(&loaded, &device),
        )
        .await
        .is_err()
    );
    assert_eq!(loaded.to_safetensors().await?, saved);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn resolved_threshold_and_failed_updates_preserve_the_checkpoint_contract() -> Result<()> {
    let model = VarStore::new();
    for (name, len) in [("large", 257usize), ("small", 1)] {
        model.insert_parameter(name, TensorMut::full(2f32, &[len], &Device::Cpu).await?)?;
    }
    let state = VarStore::new();
    let options = AdamWOptions {
        moments: MomentPolicy::Bnb8 { min_elements: 256 },
        master_weights: MasterWeights::Working,
    };
    let schedules = StepSchedules {
        learning_rate: Some(Schedule::Linear {
            start: 0.01,
            end: 0.02,
            start_step: 0,
            transition_steps: 1,
        }),
        weight_decay: None,
    };
    let mut adam = AdamW::new_with_options(
        model.parameters(),
        config(true),
        schedules.clone(),
        options,
        builder(&state, &Device::Cpu),
    )
    .await?;
    assert!(matches!(adam.moment_format("large")?, MomentFormat::Bnb8 { .. }));
    assert_eq!(adam.moment_format("small")?, &MomentFormat::Dense);
    let saved_model = model.to_safetensors().await?;
    let saved_state = state.to_safetensors().await?;
    let bad = Tensor::from_slice(&[1f32, 2.], &[2])?;
    assert!(
        adam.step_with(async |p| Ok(Some(if p.name() == "small" {
            bad.clone()
        } else {
            gradient(257, 0, DType::F32, &Device::Cpu).await?
        })))
        .await
        .is_err()
    );
    assert_eq!(state.to_safetensors().await?, saved_state);
    assert_eq!(model.to_safetensors().await?, saved_model);
    let alias = adam.master_weight("large")?.unwrap().clone();
    assert!(
        adam.step_with(async |p| Ok((p.name() == "large").then(|| alias.clone())))
            .await
            .is_err()
    );
    assert_eq!(state.to_safetensors().await?, saved_state);
    let nonfinite = TensorMut::full(f32::NAN, &[257], &Device::Cpu).await?.into_tensor();
    assert!(
        adam.step_with(async |p| Ok((p.name() == "large").then(|| nonfinite.clone())))
            .await
            .is_err()
    );
    assert!(adam.step_count().is_err());
    model.restore_safetensors(&saved_model).await?;
    state.restore_safetensors(&saved_state).await?;
    let finite = gradient(257, 0, DType::F32, &Device::Cpu).await?;
    adam.step_with(async |p| Ok((p.name() == "large").then(|| finite.clone())))
        .await?;
    assert_eq!(adam.step_count()?, 1);
    assert_eq!(adam.parameter_update_count("small")?, 0);
    assert_eq!(adam.next_controls().await?.learning_rate, 0.02);
    let vb = builder(&state, &Device::Cpu);
    let mut metadata: Value = vb.get_metadata("adamw")?.unwrap();
    metadata["parameters"][0]["moment_format"]["codebook_sha256"] = "different".into();
    vb.set_metadata("adamw", &metadata)?;
    assert!(adam.step_count().is_err());
    assert!(
        AdamW::new_with_options(model.parameters(), config(true), schedules, options, vb)
            .await
            .is_err()
    );
    Ok(())
}
#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_DEVICE to a Vulkan adapter and CLUMSY_AUTO_TRANSFER=0"]
async fn wgpu_bnb8() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(&device, Device::Dynamic(d) if d.erased().backend().name() == "wgpu"));
    assert!(!clumsy_tensor::transfer::auto_transfer_enabled());
    native_physical_reference(&device).await
}

#[cfg(any(feature = "cuda", feature = "hip", feature = "wgpu"))]
async fn native_physical_reference(device: &Device) -> Result<()> {
    use clumsy_compute::{
        BF16,
        Cast,
    };
    use clumsy_kernels::optim::bnb8::{
        BLOCK,
        decode_signed,
        decode_unsigned,
        encode_signed,
        encode_unsigned,
    };
    for len in [257usize, 262145] {
        for nesterov in [false, true] {
            let model = VarStore::new();
            model.insert_parameter("p", TensorMut::full(2f32.conv::<BF16>(), &[len], device).await?)?;
            let state = VarStore::new();
            let cfg = AdamWConfig {
                nesterov,
                learning_rate: 0.1,
                beta1: 0.5,
                beta2: 0.25,
                epsilon: 1.,
                weight_decay: 0.2,
            };
            let mut adam = AdamW::new_with_options(
                selection(&model, DType::BF16)?,
                cfg,
                StepSchedules::default(),
                options(MasterWeights::Working),
                builder(&state, device),
            )
            .await?;
            let blocks = len.div_ceil(BLOCK);
            let mut m = vec![127u8; len];
            let mut v = vec![0u8; len];
            let mut sm = vec![0f32; blocks];
            let mut sv = vec![0f32; blocks];
            let mut weights = vec![2f32; len];
            for step in 1..=3u64 {
                let g: Vec<f32> = (0..len).map(|i| ((i + step as usize * 3) % 31) as f32 - 15.).collect();
                let gradient = Tensor::from_slice_on(&g, &[len], device)
                    .await?
                    .to_dtype(DType::BF16)
                    .await?;
                let c = cfg.prepare(step)?;
                let mut next_m = vec![0f32; len];
                let mut next_v = vec![0f32; len];
                // Independent scalar oracle for the common prepared arithmetic;
                // reduction is a host slice max, with no kernel/phase invocation.
                for i in 0..len {
                    next_m[i] = (-0.5f32).mul_add(g[i] - decode_signed(m[i], sm[i / BLOCK]), g[i]);
                    next_v[i] = (0.75 * g[i]).mul_add(g[i], 0.25 * decode_unsigned(v[i], sv[i / BLOCK]));
                    let direction = if nesterov {
                        c.momentum_scale * next_m[i] + 0.5 * g[i]
                    } else {
                        next_m[i]
                    };
                    weights[i] = (-c.step_size).mul_add(
                        direction / (next_v[i].sqrt() * c.correction2_recip_sqrt + 1.),
                        weights[i] * c.decay,
                    );
                }
                for block in 0..blocks {
                    let range = block * BLOCK..((block + 1) * BLOCK).min(len);
                    sm[block] = next_m[range.clone()].iter().fold(0f32, |a, b| a.max(b.abs()));
                    sv[block] = next_v[range.clone()].iter().fold(0f32, |a, b| a.max(b.abs()));
                    for i in range {
                        m[i] = encode_signed(next_m[i], sm[block]);
                        v[i] = encode_unsigned(next_v[i], sv[block]);
                    }
                }
                adam.step_with(async |_| Ok(Some(gradient.clone()))).await?;
                let physical = adam.encoded_moments("p")?;
                for (name, tensor, expected) in [
                    ("first", physical.first.as_tensor(), &m),
                    ("second", physical.second.as_tensor(), &v),
                ] {
                    let cpu = tensor.to_device(&Device::Cpu).await?;
                    let values = cpu.as_slice::<u8>()?;
                    for i in 0..len {
                        assert_eq!(values[i], expected[i], "{name} code n={len} step={step} i={i}");
                    }
                }
                for (name, tensor, expected) in [
                    ("first", physical.first_scale.as_tensor(), &sm),
                    ("second", physical.second_scale.as_tensor(), &sv),
                ] {
                    let cpu = tensor.to_device(&Device::Cpu).await?;
                    let values = cpu.as_slice::<f32>()?;
                    for i in 0..blocks {
                        assert_eq!(
                            values[i].to_bits(),
                            expected[i].to_bits(),
                            "{name} scale n={len} step={step} block={i}"
                        );
                    }
                }
                let master = adam.master_weight("p")?.unwrap().to_device(&Device::Cpu).await?;
                let master = master.as_slice::<f32>()?;
                let shadow = model
                    .get("p")?
                    .to_dtype(DType::F32)
                    .await?
                    .to_device(&Device::Cpu)
                    .await?;
                let shadow = shadow.as_slice::<f32>()?;
                for i in 0..len {
                    assert!(
                        (master[i] - weights[i]).abs() < 2e-6,
                        "master n={len} step={step} i={i}: {} != {}",
                        master[i],
                        weights[i]
                    );
                    assert_eq!(
                        shadow[i],
                        weights[i].conv::<BF16>().conv::<f32>(),
                        "shadow n={len} step={step} i={i}"
                    );
                }
            }
            let saved_model = model.to_safetensors().await?;
            let saved_state = state.to_safetensors().await?;
            let gradient = TensorMut::full(1f32.conv::<BF16>(), &[len], device)
                .await?
                .into_tensor();
            adam.encoded_moments("p")?.first_scale.clone().fill(f32::NAN).await?;
            assert!(adam.step_with(async |_| Ok(Some(gradient.clone()))).await.is_err());
            assert!(adam.step_count().is_err());
            model.restore_safetensors(&saved_model).await?;
            state.restore_safetensors(&saved_state).await?;
            assert_eq!(adam.step_count()?, 3);
            let gradient = TensorMut::full(f32::NAN.conv::<BF16>(), &[len], device)
                .await?
                .into_tensor();
            assert!(adam.step_with(async |_| Ok(Some(gradient.clone()))).await.is_err());
            assert!(adam.step_count().is_err());
        }
    }
    Ok(())
}
#[cfg(any(feature = "cuda", feature = "hip"))]
async fn native(device: Device) -> Result<()> {
    use sha2::{
        Digest,
        Sha256,
    };
    let hash = |bytes: &[u8]| {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    match &device {
        #[cfg(feature = "cuda")]
        Device::Cuda(owner) => owner.inspect_image(&clumsy_kernels::OPTIM, |source, bytes| {
            println!("BNB8_IMAGE source={source:?} sha256={}", hash(bytes))
        })?,
        #[cfg(feature = "hip")]
        Device::Hip(owner) => owner.inspect_image(&clumsy_kernels::OPTIM, |bytes| {
            println!("BNB8_IMAGE source=Hip sha256={}", hash(bytes))
        })?,
        _ => {}
    }
    trajectories(&device).await?;
    native_physical_reference(&device).await?;
    device.synchronize().await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA images and a device"]
async fn cuda_bnb8() -> Result<()> {
    let path = std::env::var_os("CLUMSY_KERNEL_IMAGES").expect("explicit image directory");
    native(Device::cuda_with_images(
        0,
        clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?,
    )?)
    .await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP images and a device"]
async fn hip_bnb8() -> Result<()> {
    let path = std::env::var_os("CLUMSY_KERNEL_IMAGES").expect("explicit image directory");
    native(Device::hip_with_images(
        0,
        clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?,
    )?)
    .await
}
