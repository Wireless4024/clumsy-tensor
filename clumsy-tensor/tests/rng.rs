#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_compute::memory::Global;
#[cfg(any(feature = "cuda", feature = "hip", feature = "wgpu"))]
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    BF16,
    Cast,
    DType,
    Device,
    Result,
    Rng,
};

#[cfg(any(feature = "cuda", feature = "hip"))]
fn images() -> Result<Vec<clumsy_tensor::Image>> {
    let path = std::env::var_os("CLUMSY_RNG_IMAGES")
        .ok_or_else(|| anyhow::anyhow!("set CLUMSY_RNG_IMAGES to the exact DATA images under test"))?;
    clumsy_tensor::Image::from_directory(std::path::Path::new(&path))
}

#[clumsy_compute_macros::test]
async fn explicit_sequences_share_clones_replay_and_do_not_consume_on_empty_or_invalid_requests() -> Result<()> {
    let rng = Rng::new(17);
    let shared = rng.clone();
    let replay = Rng::new(17);
    let first = rng.uniform(&[19], DType::F32, &Device::Cpu, -2., 3.).await?;
    let second = shared.uniform(&[19], DType::F32, &Device::Cpu, -2., 3.).await?;
    assert_eq!(
        first.as_slice::<f32>()?,
        replay
            .uniform(&[19], DType::F32, &Device::Cpu, -2., 3.)
            .await?
            .as_slice::<f32>()?
    );
    assert_eq!(
        second.as_slice::<f32>()?,
        replay
            .uniform(&[19], DType::F32, &Device::Cpu, -2., 3.)
            .await?
            .as_slice::<f32>()?
    );
    assert_ne!(first.as_slice::<f32>()?, second.as_slice::<f32>()?);
    assert_eq!(rng.position(), 2);
    assert_eq!(rng.normal(&[0, 3], DType::F64, &Device::Cpu, 0., 1.).await?.numel(), 0);
    assert_eq!(
        rng.normal(&[7], DType::F32, &Device::Cpu, 3., 0.)
            .await?
            .as_slice::<f32>()?,
        [3.; 7]
    );
    assert!(
        rng.uniform(&[7], DType::F32, &Device::Cpu, 1., 1. + f64::EPSILON)
            .await
            .is_err()
    );
    assert!(
        rng.normal(&[7], DType::F32, &Device::Cpu, 0., f64::MIN_POSITIVE)
            .await
            .is_err()
    );
    assert!(
        rng.normal(&[7], DType::F32, &Device::Cpu, f64::INFINITY, 1.)
            .await
            .is_err()
    );
    assert!(rng.normal(&[7], DType::U32, &Device::Cpu, 0., 1.).await.is_err());
    assert!(
        rng.uniform(&[usize::MAX], DType::F64, &Device::Cpu, 0., 1.)
            .await
            .is_err()
    );
    assert_eq!(rng.position(), 2);
    assert_eq!(rng.uniform(&[], DType::F32, &Device::Cpu, 0., 1.).await?.numel(), 1);
    assert_eq!(rng.position(), 3);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_is_the_final_rounding_of_f32_for_both_distributions() -> Result<()> {
    for normal in [false, true] {
        let a = Rng::new(91);
        let b = Rng::new(91);
        let f32 = if normal {
            a.normal(&[4099], DType::F32, &Device::Cpu, 0., 1.).await?
        } else {
            a.uniform(&[4099], DType::F32, &Device::Cpu, -1., 1.).await?
        };
        let bf16 = if normal {
            b.normal(&[4099], DType::BF16, &Device::Cpu, 0., 1.).await?
        } else {
            b.uniform(&[4099], DType::BF16, &Device::Cpu, -1., 1.).await?
        };
        assert_eq!(bf16.storage().num_bytes(), 4099 * 2);
        assert!(!bf16.requires_grad());
        for (&wide, &narrow) in f32.as_slice::<f32>()?.iter().zip(bf16.as_slice::<BF16>()?.iter()) {
            assert_eq!(wide.conv::<BF16>().to_bits(), narrow.to_bits());
        }
    }
    Ok(())
}

fn moments(values: &[f64], mean: f64, variance: f64) {
    let n = values.len() as f64;
    let actual_mean = values.iter().sum::<f64>() / n;
    let actual_variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
    assert!((actual_mean - mean).abs() < 0.025, "mean {actual_mean}");
    assert!((actual_variance - variance).abs() < 0.06, "variance {actual_variance}");
}

#[clumsy_compute_macros::test]
async fn uniform_and_normal_have_expected_moments_in_both_working_types() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let rng = Rng::new(0x1020304050607080);
        let uniform = rng.uniform(&[131072], dtype, &Device::Cpu, -2., 4.).await?;
        let normal = rng.normal(&[131072], dtype, &Device::Cpu, 1., 2.).await?;
        let values = |x: &clumsy_tensor::TensorMut| -> Result<Vec<f64>> {
            Ok(if dtype == DType::F32 {
                x.as_slice::<f32>()?.iter().map(|&v| v as f64).collect()
            } else {
                x.as_slice::<f64>()?.to_vec()
            })
        };
        let u = values(&uniform)?;
        assert!(u.iter().all(|&v| (-2. ..4.).contains(&v)));
        moments(&u, 1., 3.);
        let n = values(&normal)?;
        assert!(n.iter().all(|v| v.is_finite()));
        moments(&n, 1., 4.);
        assert!(n.iter().any(|&v| v > 7.) && n.iter().any(|&v| v < -5.));
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn capture_rejects_rng_advancement_even_when_caught_or_inside_opaque_work() -> Result<()> {
    use clumsy_tensor::{
        Tensor,
        capture,
    };
    let rng = Rng::new(81);
    let input = Tensor::from_slice(&[1f32], &[1])?;
    for opaque in [false, true] {
        for normal in [false, true] {
            let captured = capture::with_capture(async {
                capture::input("input", &input)?;
                let work = async {
                    let result = if normal {
                        rng.normal(&[17], DType::BF16, &Device::Cpu, 0., 1.).await
                    } else {
                        rng.uniform(&[17], DType::F32, &Device::Cpu, 0., 1.).await
                    };
                    assert!(result.is_err());
                    Ok(input.clone())
                };
                if opaque {
                    capture::opaque(
                        || {
                            Ok(capture::Description::new(
                                "test.random.opaque",
                                1,
                                serde_json::json!({}),
                                &["input"],
                                &["output"],
                            ))
                        },
                        std::slice::from_ref(&input),
                        work,
                    )
                    .await
                } else {
                    work.await
                }
            })
            .await;
            assert!(captured.is_err());
            assert_eq!(rng.position(), 0);
        }
    }
    capture::with_capture(async {
        capture::input("input", &input)?;
        rng.normal(&[0], DType::F32, &Device::Cpu, 0., 1.).await?;
        rng.normal(&[17], DType::F32, &Device::Cpu, 2., 0.).await?;
        Ok(input.clone())
    })
    .await?;
    assert_eq!(rng.position(), 0);
    rng.normal(&[17], DType::F32, &Device::Cpu, 0., 1.).await?;
    assert_eq!(rng.position(), 1);
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA driver/device; run explicitly with --ignored"]
async fn cuda_all_six_fills_match_cpu_and_bf16_stores_round_f32() -> Result<()> {
    check_distributions(Device::Cuda(clumsy_tensor::CudaDevice::with_images(0, images()?)?)).await
}

#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=wgpu with the optional F64 DATA shaders"]
async fn wgpu_all_six_fills_and_f64_dropout_match_cpu() -> Result<()> {
    let device = Device::from_env()?;
    clumsy_tensor::transfer::set_auto_transfer(false);
    let Device::Dynamic(owner) = &device else {
        anyhow::bail!("select the WGPU provider");
    };
    let adapter = clumsy_wgpu_backend::adapter_info(owner.erased()).expect("WGPU adapter");
    eprintln!("WGPU_RNG_ADAPTER {adapter:?}");
    check_distributions(device).await
}

#[cfg(any(feature = "cuda", feature = "hip", feature = "wgpu"))]
async fn check_distributions(device: Device) -> Result<()> {
    for dtype in [DType::F32, DType::F64, DType::BF16] {
        for len in [0, 1, 2, 3, 4, 17, 32, 256, 257, 4096, 4099, 131072, 131075] {
            for normal in [false, true] {
                let host_rng = Rng::new(123);
                let device_rng = Rng::new(123);
                let fill = async |rng: &Rng, dtype, device: &Device| {
                    if normal {
                        rng.normal(&[len], dtype, device, 0., 1.).await
                    } else {
                        rng.uniform(&[len], dtype, device, 0., 1.).await
                    }
                };
                let cpu = fill(&host_rng, dtype, &Device::Cpu).await?;
                let gpu = fill(&device_rng, dtype, &device).await?;
                assert!(gpu.device().same_device(&device.as_ref()));
                assert_eq!(gpu.storage().num_bytes(), len * dtype.size_in_bytes());
                let host = gpu.to_device(&Device::Cpu).await?;
                if !normal {
                    assert_eq!(to_le_bytes(&cpu).await?, to_le_bytes(&host).await?);
                } else {
                    match dtype {
                        // Standard normals permit bounded native GPU trig error; raw uniforms stay exact.
                        DType::F32 => {
                            for (&a, &b) in cpu.as_slice::<f32>()?.iter().zip(host.as_slice::<f32>()?.iter()) {
                                assert!((a - b).abs() < 1e-5);
                            }
                        }
                        DType::F64 => {
                            for (&a, &b) in cpu.as_slice::<f64>()?.iter().zip(host.as_slice::<f64>()?.iter()) {
                                assert!((a - b).abs() < 2e-12);
                            }
                        }
                        DType::BF16 => {
                            for (&a, &b) in cpu.as_slice::<BF16>()?.iter().zip(host.as_slice::<BF16>()?.iter()) {
                                assert!((a.conv::<f32>() - b.conv::<f32>()).abs() <= 0.03125);
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                if dtype == DType::BF16 {
                    let wide = fill(&Rng::new(123), DType::F32, &device)
                        .await?
                        .to_device(&Device::Cpu)
                        .await?;
                    for (&a, &b) in wide.as_slice::<f32>()?.iter().zip(host.as_slice::<BF16>()?.iter()) {
                        assert_eq!(a.conv::<BF16>().to_bits(), b.to_bits());
                    }
                }
                assert_eq!(device_rng.position(), u64::from(len != 0));
            }
        }
    }
    let rng = Rng::new(123);
    let input = rng.uniform(&[259], DType::F64, &device, -1., 1.).await?;
    let (dropped, replay) = rng.dropout(&input, 0.5).await?;
    let host = replay.apply(&input.to_device(&Device::Cpu).await?).await?;
    assert_eq!(replay.stream(), 1);
    assert_eq!(to_le_bytes(&dropped).await?, to_le_bytes(&host).await?);
    device.synchronize().await?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA driver/device; run explicitly with --ignored"]
async fn cuda_f64_unit_and_scaled_uniform_keep_the_same_bits() -> Result<()> {
    f64_unit_and_scaled_uniform(Device::Cuda(clumsy_tensor::CudaDevice::with_images(0, images()?)?)).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP data family"]
async fn hip_f64_unit_and_scaled_uniform_keep_the_same_bits() -> Result<()> {
    f64_unit_and_scaled_uniform(Device::Hip(clumsy_tensor::HipDevice::with_images(0, images()?)?)).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn f64_unit_and_scaled_uniform(device: Device) -> Result<()> {
    for (min, max) in [
        (0f64, 1.),
        (-0., 1.),
        (-2., 3.),
        (0., f64::MIN_POSITIVE),
        (1., 1. + f64::EPSILON),
    ] {
        for len in [512, 515] {
            let cpu = Rng::new(91).uniform(&[len], DType::F64, &Device::Cpu, min, max).await?;
            let gpu = Rng::new(91)
                .uniform(&[len], DType::F64, &device, min, max)
                .await?
                .to_device(&Device::Cpu)
                .await?;
            assert_eq!(
                to_le_bytes(&cpu).await?,
                to_le_bytes(&gpu).await?,
                "len={len} bounds={min},{max}"
            );
        }
    }
    device.synchronize().await?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA driver/device; run explicitly with --ignored"]
async fn cuda_normal_math_checks_forced_quadrants_and_radial_endpoints() -> Result<()> {
    use clumsy_compute::rng;
    use clumsy_kernels::{
        Modules,
        data::arguments::NormalArgs,
    };
    use clumsy_tensor::{
        CudaAllocation,
        CudaDevice,
    };
    // Philox is bijective. Invert its odd multiplications to exercise chosen
    // input words through the real exported kernels, including rare tails.
    // https://github.com/DEShawResearch/random123/blob/9545ff6413f258be2f04c1d319d99aaef7521150/include/Random123/philox.h
    fn input_for(words: [u32; 4], lanes: u64) -> (u64, u64, u64) {
        let inverse = |m: u32| {
            let mut x = 1u32;
            for _ in 0..5 {
                x = x.wrapping_mul(2u32.wrapping_sub(m.wrapping_mul(x)));
            }
            x
        };
        let (m0, m1) = (0xd251_1f53u32, 0xcd9e_8d57u32);
        let (i0, i1) = (inverse(m0), inverse(m1));
        for seed in 0..1024u64 {
            let mut c = words;
            for round in (0..10u32).rev() {
                let x = c[3].wrapping_mul(i0);
                let z = c[1].wrapping_mul(i1);
                let k0 = (seed as u32).wrapping_add(0x9e37_79b9u32.wrapping_mul(round));
                let k1 = ((seed >> 32) as u32).wrapping_add(0xbb67_ae85u32.wrapping_mul(round));
                c = [
                    x,
                    c[0] ^ ((m1 as u64 * z as u64) >> 32) as u32 ^ k0,
                    z,
                    c[2] ^ ((m0 as u64 * x as u64) >> 32) as u32 ^ k1,
                ];
            }
            let index = rng::join(c[1], c[0]);
            let stream = rng::join(c[3], c[2]);
            if index <= u64::MAX / lanes {
                assert_eq!(rng::block(seed, stream, index), words);
                return (seed, stream, index * lanes);
            }
        }
        panic!("could not place the test counter in the sample range");
    }
    let device = CudaDevice::with_images(0, images()?)?;
    let mut modules = Modules::with_images(device.context().clone(), images()?)?;
    let mut output = CudaAllocation::new(16, &device)?;
    for wide in [false, true] {
        let max = if wide { u64::MAX } else { u32::MAX as u64 };
        let angles = [0, 1, max / 8, max / 4, max / 2, max / 2 + 1, max];
        let radii = [0, 1, max / 2, max - if wide { 1024 } else { 128 }, max - 4096, max];
        for angle in angles {
            for radius in radii {
                let words = if wide {
                    [(angle >> 32) as u32, angle as u32, (radius >> 32) as u32, radius as u32]
                } else {
                    [angle as u32, radius as u32, angle as u32, radius as u32]
                };
                let (seed, stream, offset) = input_for(words, if wide { 2 } else { 4 });
                let (pointer, guard) = output.write();
                if wide {
                    let args = NormalArgs::<f64, _> {
                        output: Global::new_mut(pointer as *mut f64),
                        len: 2,
                        seed,
                        stream,
                        offset,
                        mean: 0.,
                        std: 1.,
                    };
                    unsafe {
                        modules.launch(&clumsy_kernels::DATA, device.stream(), &args.kernel(), &args, &())?;
                    }
                } else {
                    let args = NormalArgs::<f32, _> {
                        output: Global::new_mut(pointer as *mut f32),
                        len: 4,
                        seed,
                        stream,
                        offset,
                        mean: 0.,
                        std: 1.,
                    };
                    unsafe {
                        modules.launch(&clumsy_kernels::DATA, device.stream(), &args.kernel(), &args, &())?;
                    }
                }
                drop(guard);
                let host = unsafe { output.download().await? };
                let got = if wide {
                    unsafe { host.slice::<f64>() }.to_vec()
                } else {
                    unsafe { host.slice::<f32>() }.iter().map(|&x| x as f64).collect()
                };
                let (a, radial) = if wide {
                    (
                        (angle as i64) as f64 * 2f64.powi(-63) + 2f64.powi(-64),
                        rng::radial_f64(radius),
                    )
                } else {
                    (
                        ((angle as u32 as i32) as f32 * 2f32.powi(-31) + 2f32.powi(-32)) as f64,
                        rng::radial_f32(radius as u32) as f64,
                    )
                };
                let r = (-2. * radial.ln()).sqrt();
                let (s, c) = (std::f64::consts::PI * a).sin_cos();
                for (i, value) in got.into_iter().enumerate() {
                    let expected = r * if i % 2 == 0 { s } else { c };
                    let tolerance = if wide { 8. * f64::EPSILON * r.max(1.) } else { 1e-5 };
                    assert!(
                        value.is_finite() && (value - expected).abs() <= tolerance,
                        "wide={wide}, angle={angle:x}, radius={radius:x}, got={value}, expected={expected}"
                    );
                }
            }
        }
    }
    device.synchronize().await?;
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
macro_rules! native_ranges {
    ($feature:literal,$device:ty,$allocation:ty,$modules:ty,$name:ident) => {
        #[cfg(feature = $feature)]
        #[clumsy_compute_macros::test]
        #[ignore = "requires the exact DATA images in CLUMSY_RNG_IMAGES"]
        async fn $name() -> Result<()> {
            use clumsy_compute::launch::{
                LaunchDecision,
                LaunchError,
            };
            use clumsy_kernels::data::arguments::{
                NormalArgs,
                RandomKernel,
                UniformArgs,
            };
            use clumsy_tensor::TensorElement;
            async fn check<T: TensorElement + RandomKernel>(
                device: &$device,
                modules: &mut $modules,
                zero: T::Compute,
                one: T::Compute,
            ) -> Result<()> {
                for len in [19usize, 32, 33, 256, 257] {
                    for physical in [0usize, 1, 2, 3, 4] {
                        let initial = vec![0x5au8; (physical + len + 1) * size_of::<T>()];
                        for offset in [
                            0,
                            1,
                            3,
                            T::LANES * u32::MAX as u64 - 1,
                            u64::MAX - (len - 1) as u64,
                        ] {
                            for normal in [false, true] {
                                let mut whole = <$allocation>::copy(&initial, device)?;
                                let mut split = <$allocation>::copy(&initial, device)?;
                                let mut fill = |output: &mut $allocation,
                                                physical: usize,
                                                len: usize,
                                                offset: u64|
                                 -> Result<()> {
                                    let (address, _guard) = output.write();
                                    let pointer = (address + (physical * size_of::<T>()) as u64) as *mut T;
                                    if normal {
                                        let args = NormalArgs::<T, _> {
                                            output: Global::new_mut(pointer),
                                            len: len as u64,
                                            seed: 73,
                                            stream: 0x100000001,
                                            offset,
                                            mean: zero,
                                            std: one,
                                        };
                                        unsafe {
                                            modules.launch(
                                                &clumsy_kernels::DATA,
                                                device.stream(),
                                                &args.kernel(),
                                                &args,
                                                &(),
                                            )?;
                                        }
                                    } else {
                                        let args = UniformArgs::<T, _> {
                                            output: Global::new_mut(pointer),
                                            len: len as u64,
                                            seed: 73,
                                            stream: 0x100000001,
                                            offset,
                                            min: zero,
                                            max: one,
                                        };
                                        unsafe {
                                            modules.launch(
                                                &clumsy_kernels::DATA,
                                                device.stream(),
                                                &args.kernel(),
                                                &args,
                                                &(),
                                            )?;
                                        }
                                    }
                                    Ok(())
                                };
                                fill(&mut whole, physical, len, offset)?;
                                fill(&mut split, physical, 7, offset)?;
                                fill(&mut split, physical + 7, len - 7, offset + 7)?;
                                let whole = unsafe { whole.download().await? };
                                let split = unsafe { split.download().await? };
                                let whole = unsafe { whole.slice::<u8>() };
                                let split = unsafe { split.slice::<u8>() };
                                assert_eq!(whole, split);
                                assert_eq!(
                                    &whole[..physical * size_of::<T>()],
                                    &initial[..physical * size_of::<T>()]
                                );
                                assert_eq!(
                                    &whole[(physical + len) * size_of::<T>()..],
                                    &initial[(physical + len) * size_of::<T>()..]
                                );
                            }
                        }
                    }
                }
                let empty = UniformArgs::<T, _> {
                    output: Global::new_mut(core::ptr::null_mut()),
                    len: 0,
                    seed: 0,
                    stream: 0,
                    offset: u64::MAX,
                    min: zero,
                    max: one,
                };
                assert_eq!(
                    unsafe {
                        modules.launch(
                            &clumsy_kernels::DATA,
                            device.stream(),
                            &empty.kernel(),
                            &empty,
                            &(),
                        )?
                    },
                    LaunchDecision::Skip
                );
                let invalid = UniformArgs { len: 2, ..empty };
                let error = modules
                    .plan(&clumsy_kernels::DATA, &invalid.kernel(), &invalid, &())
                    .unwrap_err();
                assert_eq!(
                    error.downcast_ref::<LaunchError>(),
                    Some(&LaunchError::ArithmeticOverflow)
                );
                Ok(())
            }
            let device = <$device>::with_images(0, images()?)?;
            let mut modules = <$modules>::with_images(device.context().clone(), images()?)?;
            check::<f32>(&device, &mut modules, 0., 1.).await?;
            check::<f64>(&device, &mut modules, 0., 1.).await?;
            check::<BF16>(&device, &mut modules, 0., 1.).await?;
            println!(
                "RNG_NATIVE_RANGES_PASS backend={} six_exports=true odd_offsets=true counter_carry=true canaries=true",
                $feature
            );
            Ok(())
        }
    };
}
#[cfg(any(feature = "cuda", feature = "hip"))]
native_ranges!(
    "cuda",
    clumsy_tensor::CudaDevice,
    clumsy_tensor::CudaAllocation,
    clumsy_kernels::Modules<clumsy_gpu_driver::Cuda>,
    cuda_partitioned_ranges_preserve_pair_numbering_canaries_and_counter_carry
);
#[cfg(any(feature = "cuda", feature = "hip"))]
native_ranges!(
    "hip",
    clumsy_tensor::HipDevice,
    clumsy_tensor::HipAllocation,
    clumsy_kernels::Modules<clumsy_gpu_driver::Hip>,
    hip_partitioned_ranges_preserve_pair_numbering_canaries_and_counter_carry
);

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP data family"]
async fn hip_all_six_fills_match_cpu() -> Result<()> {
    check_distributions(Device::Hip(clumsy_tensor::HipDevice::with_images(0, images()?)?)).await
}
