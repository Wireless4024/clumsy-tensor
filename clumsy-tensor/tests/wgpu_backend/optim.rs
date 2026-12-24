//! Optimizer mutations consume gradients; they do not record a backward pass.
use super::*;
use clumsy_compute::Entry;
use clumsy_kernels::optim::{
    bnb8::Bnb8Args,
    exports::clumsy_adamw_f32,
};
use clumsy_tensor::optim::{
    AdamWConfig,
    AdamWUpdate,
    Bnb8AdamWUpdate,
    Bnb8Moments,
};
use coverage::{
    Routes,
    exact,
};

#[test]
#[ignore = "requires the all-generated optim inventory and embedded bundle"]
fn inventory() -> Result<()> {
    let routes = Routes::from([
        (clumsy_adamw_f32::TYPED.name(), "AdamWUpdate"),
        (Bnb8Args::<f32>::KERNEL.name(), "Bnb8AdamWUpdate"),
        (Bnb8Args::<BF16>::KERNEL.name(), "Bnb8AdamWUpdate"),
    ]);
    coverage::verify(&clumsy_kernels::OPTIM, routes, &[], Routes::new())
}

async fn weights(cpu: &Tensor, gpu: &Tensor, owner: &Device) -> Result<()> {
    if cpu.dtype() == DType::BF16 {
        return exact(cpu, gpu, owner).await;
    }
    assert!(gpu.device().same_device(&owner.as_ref()));
    assert_eq!(cpu.shape(), gpu.shape());
    for (&expected, actual) in cpu.as_slice::<f32>()?.iter().zip(f32_values(gpu).await?) {
        assert!((actual - expected).abs() < 2e-6, "{actual} != {expected}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V optim and data"]
async fn dense() -> Result<()> {
    let owner = vulkan(&["optim", "data"])?;
    let mut cpu = [
        TensorMut::from_slice(&[2f32; 65], &[65])?,
        TensorMut::from_slice(&[0f32; 65], &[65])?,
        TensorMut::from_slice(&[0f32; 65], &[65])?,
    ];
    let mut gpu = [
        TensorMut::full(2f32, &[65], &owner).await?,
        TensorMut::full(0f32, &[65], &owner).await?,
        TensorMut::full(0f32, &[65], &owner).await?,
    ];
    for step in 1..=3 {
        let config = AdamWConfig {
            nesterov: true,
            ..Default::default()
        };
        let update = AdamWUpdate::new(&config, step)?;
        let gradient = Tensor::from_vec((0..67).map(|i| (i + step) as f32 / 32. - 1.).collect(), &[67])?;
        for (device, [p, m, v]) in [(&Device::Cpu, &mut cpu), (&owner, &mut gpu)] {
            let g = gradient
                .to_device(device)
                .await?
                .view(DynLayout::contiguous(&[65])?, 1)?;
            update.apply(p, m, v, &g).await?;
        }
        for (expected, actual) in cpu.iter().zip(&gpu) {
            weights(expected, actual, &owner).await?;
        }
    }
    Ok(())
}

async fn parameter(owner: &Device, len: usize, dtype: DType) -> Result<TensorMut> {
    let value = match dtype {
        DType::F32 => TensorMut::full(2f32, &[len], owner).await?,
        DType::BF16 => TensorMut::full(BF16::from_f32(2.), &[len], owner).await?,
        _ => unreachable!(),
    };
    value.with_grad()
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V optim and data"]
async fn bnb8() -> Result<()> {
    let owner = vulkan(&["optim", "data"])?;
    for dtype in [DType::F32, DType::BF16] {
        for grad in [DType::F32, DType::BF16] {
            for master in [false, true] {
                for (len, nesterov) in [(255, false), (256, true), (513, false)] {
                    let config = AdamWConfig {
                        nesterov,
                        learning_rate: 0.1f32,
                        beta1: 0.5,
                        beta2: 0.25,
                        epsilon: 1.,
                        weight_decay: 0.2,
                    };
                    let mut p = parameter(&Device::Cpu, len, dtype).await?;
                    let mut q = parameter(&owner, len, dtype).await?;
                    let held = q.to_tensor();
                    let mut cpu = Bnb8Moments::zeros(len, &Device::Cpu).await?;
                    let mut gpu = Bnb8Moments::zeros(len, &owner).await?;
                    let (mut m, mut n) = if master {
                        // Distinct from the parameter so treating it as a write-only shadow fails.
                        (
                            Some(TensorMut::full(1.75f32, &[len], &Device::Cpu).await?),
                            Some(TensorMut::full(1.75f32, &[len], &owner).await?),
                        )
                    } else {
                        (None, None)
                    };
                    for step in 1..=3 {
                        let mut values = vec![91f32; len + 2];
                        for (i, g) in values[1..=len].iter_mut().enumerate() {
                            *g = ((i + step as usize * 3) % 31) as f32 - 15.;
                        }
                        let backing = Tensor::from_vec(values, &[len + 2])?.to_dtype(grad).await?;
                        let copy = backing.to_device(&owner).await?;
                        let view = |t: &Tensor| t.view(DynLayout::contiguous(&[len])?, 1)?.with_grad();
                        let update = Bnb8AdamWUpdate::new(&config, step)?;
                        update.apply(&mut p, m.as_mut(), &mut cpu, &view(&backing)?).await?;
                        update.apply(&mut q, n.as_mut(), &mut gpu, &view(&copy)?).await?;
                        assert!(q.requires_grad() && q.shares_storage(&held));
                        exact(&backing, &copy, &owner).await?;
                        weights(&p, &held, &owner).await?;
                        if let (Some(a), Some(b)) = (&m, &n) {
                            weights(a, b, &owner).await?;
                        }
                        for (a, b) in cpu.components().into_iter().zip(gpu.components()) {
                            exact(a, b, &owner).await?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V optim and data"]
async fn boundaries() -> Result<()> {
    let owner = vulkan(&["optim", "data"])?;
    let update = Bnb8AdamWUpdate::new(&AdamWConfig::<f32>::default(), 1)?;
    let mut p = parameter(&owner, 257, DType::F32).await?;
    let mut state = Bnb8Moments::zeros(257, &owner).await?;
    for invalid in [
        p.to_tensor(),
        Tensor::from_slice_on(&[0u8; 257], &[257], &owner).await?,
        Tensor::from_slice_on(&[0f32; 514], &[514], &owner)
            .await?
            .view(DynLayout::strided(&[257], &[2])?, 0)?,
    ] {
        assert!(update.apply(&mut p, None, &mut state, &invalid).await.is_err());
    }
    assert_eq!(f32_values(&p).await?, vec![2.; 257]);
    let mut values = [1f32; 257];
    values[256] = f32::NAN;
    let gradient = Tensor::from_slice_on(&values, &[257], &owner).await?;
    let error = update.apply(&mut p, None, &mut state, &gradient).await.unwrap_err();
    assert!(error.to_string().contains("nonfinite"), "{error:#}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires the dense-only optim archive and data"]
async fn filtered_bnb8() -> Result<()> {
    let owner = vulkan(&["optim", "data"])?;
    let update = Bnb8AdamWUpdate::new(&AdamWConfig::<f32>::default(), 1)?;
    for (dtype, entry) in [
        (DType::F32, Bnb8Args::<f32>::KERNEL.name()),
        (DType::BF16, Bnb8Args::<BF16>::KERNEL.name()),
    ] {
        for len in [0, 1] {
            let mut p = parameter(&owner, len, dtype).await?;
            let mut state = Bnb8Moments::zeros(len, &owner).await?;
            let g = TensorMut::full(1f32, &[len], &owner).await?;
            if len == 0 {
                update.apply(&mut p, None, &mut state, &g).await?;
            } else {
                let error = update.validate(&p, None, &state, &g).unwrap_err();
                assert!(error.to_string().contains(entry), "{error:#}");
            }
        }
    }
    Ok(())
}
