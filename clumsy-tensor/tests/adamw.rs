use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorError,
    TensorMut,
    optim::{
        AdamWConfig,
        AdamWUpdate,
    },
};

async fn values(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}
async fn reference(device: &Device, sizes: &[usize]) -> Result<()> {
    let config = AdamWConfig {
        nesterov: false,
        learning_rate: 0.07,
        beta1: 0.5,
        beta2: 0.25,
        epsilon: 0.3,
        weight_decay: 0.2,
    };
    for &len in sizes {
        let initial: Vec<f32> = (0..len).map(|i| (i % 17) as f32 / 8. - 1.).collect();
        let mut p = TensorMut::from_slice_on(&initial, &[len], device).await?;
        let held = p.to_tensor();
        let mut m = TensorMut::full(0f32, &[len], device).await?;
        let mut v = TensorMut::full(0f32, &[len], device).await?;
        let mut expected: Vec<[f64; 3]> = initial.iter().map(|&x| [f64::from(x), 0., 0.]).collect();
        for step in 1..=3 {
            // Offset gradient with guards; independent host oracle uses F64 equations.
            let mut input = vec![91f32; len + 2];
            for (i, g) in input[1..len + 1].iter_mut().enumerate() {
                *g = ((i % 13) as i32 - 6 + step as i32) as f32 / 4.;
            }
            let backing = Tensor::from_slice_on(&input, &[len + 2], device).await?;
            let gradient = backing.view(DynLayout::contiguous(&[len])?, 1)?.with_grad()?;
            for (expected, &g) in expected.iter_mut().zip(&input[1..len + 1]) {
                expected[1] = 0.5 * expected[1] + 0.5 * f64::from(g);
                expected[2] = 0.25 * expected[2] + 0.75 * f64::from(g).powi(2);
                let mh = expected[1] / (1. - 0.5f64.powi(step as i32));
                let vh = expected[2] / (1. - 0.25f64.powi(step as i32));
                expected[0] = expected[0] * (1. - f64::from(config.learning_rate) * f64::from(config.weight_decay))
                    - f64::from(config.learning_rate) * mh / (vh.sqrt() + f64::from(config.epsilon));
            }
            AdamWUpdate::new(&config, step)?
                .apply(&mut p, &mut m, &mut v, &gradient)
                .await?;
            assert!(gradient.requires_grad());
            assert_eq!(values(&backing).await?, input);
        }
        for (role, tensor) in [p.as_tensor(), m.as_tensor(), v.as_tensor()].into_iter().enumerate() {
            for (actual, expected) in values(tensor).await?.iter().zip(&expected) {
                assert!(
                    (f64::from(*actual) - expected[role]).abs() <= 2e-6 * (1. + expected[role].abs()),
                    "len={len} role={role}: {actual} != {}",
                    expected[role]
                );
            }
        }
        assert!(held.shares_storage(p.as_tensor()));
        assert_eq!(values(&held).await?, values(p.as_tensor()).await?);
    }
    let mut p = TensorMut::full(1f32, &[1], device).await?;
    let mut m = TensorMut::full(0f32, &[1], device).await?;
    let mut v = TensorMut::copy(&m).await?;
    AdamWUpdate::new(&config, 1)?
        .apply(
            &mut p,
            &mut m,
            &mut v,
            &Tensor::from_slice_on(&[f32::INFINITY], &[1], device).await?,
        )
        .await?;
    assert!(values(p.as_tensor()).await?[0].is_nan());
    assert!(values(m.as_tensor()).await?[0].is_nan());
    Ok(())
}

async fn pytorch_reference(device: &Device) -> Result<()> {
    // The pinned CPU reference scales before squaring. Compare its outputs
    // tolerantly on every backend; the common recurrence also uses fused updates.
    stable_second_moment(device).await?;
    let fixture: serde_json::Value = serde_json::from_str(include_str!("fixtures/adamw-pytorch.json"))?;
    let decode = |value: &serde_json::Value| {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|bits| f32::from_bits(bits.as_u64().unwrap() as u32))
            .collect::<Vec<_>>()
    };
    for case in fixture["cases"].as_array().unwrap() {
        let c = &case["config"];
        let config = AdamWConfig {
            nesterov: false,
            learning_rate: c["learning_rate"].as_f64().unwrap() as f32,
            beta1: c["beta1"].as_f64().unwrap() as f32,
            beta2: c["beta2"].as_f64().unwrap() as f32,
            epsilon: c["epsilon"].as_f64().unwrap() as f32,
            weight_decay: c["weight_decay"].as_f64().unwrap() as f32,
        };
        let input = &case["inputs"];
        let len = input["parameter"].as_array().unwrap().len();
        let mut p = TensorMut::from_slice_on(&decode(&input["parameter"]), &[len], device).await?;
        let mut m = TensorMut::from_slice_on(&decode(&input["first"]), &[len], device).await?;
        let mut v = TensorMut::from_slice_on(&decode(&input["second"]), &[len], device).await?;
        let g = Tensor::from_slice_on(&decode(&input["gradient"]), &[len], device).await?;
        for (step, expected) in case["steps"]
            .as_array()
            .unwrap()
            .iter()
            .zip(case["expected"]["cpu"].as_array().unwrap())
        {
            let step = step.as_u64().unwrap();
            AdamWUpdate::new(&config, step)?
                .apply(&mut p, &mut m, &mut v, &g)
                .await?;
            for (role, tensor) in [p.as_tensor(), m.as_tensor(), v.as_tensor()].into_iter().enumerate() {
                for (index, (actual, expected)) in values(tensor)
                    .await?
                    .into_iter()
                    .zip(decode(&expected[role]))
                    .enumerate()
                {
                    let matches = if expected.is_finite() {
                        (f64::from(actual) - f64::from(expected)).abs() <= 2e-6 * (1. + f64::from(expected).abs())
                    } else if expected.is_nan() {
                        actual.is_nan()
                    } else {
                        actual == expected
                    };
                    assert!(
                        matches,
                        "{} {device:?} step={step} role={role} index={index}: {actual} != {expected}",
                        case["name"]
                    );
                }
            }
        }
    }
    Ok(())
}

async fn stable_second_moment(device: &Device) -> Result<()> {
    // g=2^64, beta=1/2 gives exact m=2^63 and v=2^127. Both fit F32,
    // although the unweighted square 2^128 would overflow.
    let config = AdamWConfig {
        nesterov: false,
        learning_rate: 0.125,
        beta1: 0.5,
        beta2: 0.5,
        epsilon: 1.,
        weight_decay: 0.,
    };
    let mut p = TensorMut::full(1f32, &[1], device).await?;
    let mut m = TensorMut::full(0f32, &[1], device).await?;
    let mut v = TensorMut::copy(&m).await?;
    let g = Tensor::from_slice_on(&[2f32.powi(64)], &[1], device).await?;
    AdamWUpdate::new(&config, 1)?.apply(&mut p, &mut m, &mut v, &g).await?;
    assert_eq!(values(m.as_tensor()).await?, [2f32.powi(63)]);
    assert_eq!(values(v.as_tensor()).await?, [2f32.powi(127)]);
    assert!((values(p.as_tensor()).await?[0] - 0.875).abs() <= f32::EPSILON);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_adamw_matches_independent_f64_oracle_across_tails_and_steps() -> Result<()> {
    reference(&Device::Cpu, &[0, 1, 17, 31, 32, 33, 255, 256, 257, 4095, 4096, 4097]).await?;
    pytorch_reference(&Device::Cpu).await
}

#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "requires a WGPU adapter and the optim shader family"]
async fn wgpu_adamw_updates_offset_gradients_and_moments() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(&device, Device::Dynamic(d) if d.erased().backend().name() == "wgpu"));
    assert!(!clumsy_tensor::transfer::auto_transfer_enabled());
    reference(&device, &[0, 1, 63, 64, 65, 4097]).await?;
    pytorch_reference(&device).await
}

#[clumsy_compute_macros::test]
async fn invalid_roles_and_borrows_fail_before_mutation() -> Result<()> {
    let update = AdamWUpdate::new(&AdamWConfig::default(), 1)?;
    let mut p = TensorMut::full(2f32, &[2, 2], &Device::Cpu).await?;
    let mut m = TensorMut::full(0f32, &[2, 2], &Device::Cpu).await?;
    let mut v = TensorMut::copy(&m).await?;
    for gradient in [
        Tensor::from_slice(&[1f32; 4], &[4])?,
        Tensor::from_slice(&[1f64; 4], &[2, 2])?,
        Tensor::from_slice(&[1f32; 4], &[2, 2])?.permute(&[1, 0])?,
        p.to_tensor(),
        m.to_tensor(),
        v.to_tensor(),
    ] {
        assert!(update.apply(&mut p, &mut m, &mut v, &gradient).await.is_err());
        assert_eq!(values(p.as_tensor()).await?, [2.; 4]);
        assert_eq!(values(m.as_tensor()).await?, [0.; 4]);
        assert_eq!(values(v.as_tensor()).await?, [0.; 4]);
    }
    let gradient = Tensor::from_slice(&[1f32; 4], &[2, 2])?;
    let mut alias = m.clone();
    assert_eq!(
        update
            .apply(&mut p, &mut m, &mut alias, &gradient)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::AliasedMutation)
    );
    let alias = p.to_tensor();
    let held = alias.as_slice::<f32>()?;
    assert_eq!(
        update
            .apply(&mut p, &mut m, &mut v, &gradient)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::StorageBorrow)
    );
    drop(held);
    update.apply(&mut p, &mut m, &mut v, &gradient).await?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA driver/device; run explicitly with --ignored"]
async fn cuda_adamw_executes_the_reference_family_with_ordered_writes() -> Result<()> {
    let device = Device::cuda(0)?;
    reference(
        &device,
        &[0, 1, 17, 31, 32, 33, 255, 256, 257, 4095, 4096, 4097, 262145],
    )
    .await?;
    pytorch_reference(&device).await?;
    let mut p = TensorMut::full(1f32, &[1], &device).await?;
    let mut m = TensorMut::full(0f32, &[1], &device).await?;
    let mut v = TensorMut::copy(&m).await?;
    let cpu = Tensor::from_slice(&[1f32], &[1])?;
    assert_eq!(
        AdamWUpdate::new(&AdamWConfig::default(), 1)?
            .apply(&mut p, &mut m, &mut v, &cpu)
            .await
            .unwrap_err()
            .downcast_ref::<TensorError>(),
        Some(&TensorError::BackendMismatch)
    );
    device.synchronize().await?;
    Ok(())
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP optimizer family"]
async fn hip_adamw_matches_independent_oracle() -> Result<()> {
    let device = Device::hip(0)?;
    reference(
        &device,
        &[0, 1, 17, 31, 32, 33, 255, 256, 257, 4095, 4096, 4097, 262145],
    )
    .await?;
    device.synchronize().await
}
