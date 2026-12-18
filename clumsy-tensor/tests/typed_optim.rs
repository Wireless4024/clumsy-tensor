use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::optim::{
    AdamWConfig,
    Bnb8AdamWUpdate,
    Bnb8Moments,
    TypedAdamWUpdate,
};
use clumsy_tensor::{
    DType,
    DTypeCapabilities,
    Device,
    OptimizerStateFormat,
    Result,
    Tensor,
    TensorMut,
};
use core::num::NonZeroU32;

#[clumsy_compute_macros::test]
async fn bnb8_capability_and_dispatch_follow_registered_packet_entries() -> Result<()> {
    let update = Bnb8AdamWUpdate::new(
        &AdamWConfig {
            nesterov: false,
            learning_rate: 0.125f32,
            beta1: 0.,
            beta2: 0.,
            epsilon: 1.,
            weight_decay: 0.25,
        },
        1,
    )?;
    let gradient = Tensor::from_slice(&[1f32], &[1])?;
    for dtype in [DType::F32, DType::BF16] {
        assert!(dtype.supports_optimizer_state(DType::F32, OptimizerStateFormat::Bnb8));
        assert!(!dtype.supports_optimizer_state(DType::F64, OptimizerStateFormat::Bnb8));
        let mut parameter = if dtype == DType::F32 {
            TensorMut::from_slice(&[2f32], &[1])?
        } else {
            TensorMut::from_slice(&[clumsy_tensor::BF16::from_f32(2.)], &[1])?
        };
        let mut moments = Bnb8Moments::zeros(1, &Device::Cpu).await?;
        update.apply(&mut parameter, None, &mut moments, &gradient).await?;
        let actual = parameter.as_tensor().to_dtype(DType::F32).await?;
        assert_eq!(actual.as_slice::<f32>()?, &[15. / 8.]);
        assert_eq!(moments.first.as_slice::<u8>()?, &[255]);
        assert_eq!(moments.second.as_slice::<u8>()?, &[255]);
        assert_eq!(moments.first_scale.as_slice::<f32>()?, &[1.]);
        assert_eq!(moments.second_scale.as_slice::<f32>()?, &[1.]);
        assert_eq!(gradient.as_slice::<f32>()?, &[1.]);
    }
    for dtype in [DType::F16, DType::F64] {
        assert!(!dtype.supports_optimizer_state(DType::F32, OptimizerStateFormat::Bnb8));
    }
    let mut unsupported = TensorMut::from_slice(&[2f64], &[1])?;
    let mut moments = Bnb8Moments::zeros(1, &Device::Cpu).await?;
    assert!(
        update
            .apply(&mut unsupported, None, &mut moments, &gradient)
            .await
            .is_err()
    );
    assert_eq!(unsupported.as_slice::<f64>()?, &[2.]);
    assert_eq!(moments.first.as_slice::<u8>()?, &[127]);
    assert_eq!(moments.second.as_slice::<u8>()?, &[0]);
    assert_eq!(moments.first_scale.as_slice::<f32>()?, &[0.]);
    assert_eq!(moments.second_scale.as_slice::<f32>()?, &[0.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_gradient_uses_f32_optimizer_arithmetic() -> Result<()> {
    let mut p = TensorMut::from_slice(&[2f32], &[1])?;
    let mut m = TensorMut::full(0f32, &[1], &Device::Cpu).await?;
    let mut v = TensorMut::full(0f32, &[1], &Device::Cpu).await?;
    let g = Tensor::from_slice(&[3f32], &[1])?.to_dtype(DType::BF16).await?;
    let before = to_le_bytes(&g).await?;
    let update = TypedAdamWUpdate::new(
        &AdamWConfig {
            nesterov: false,
            learning_rate: 1f32,
            beta1: 0.,
            beta2: 0.,
            epsilon: 1.,
            weight_decay: 0.,
        },
        1,
    )?;
    update.apply(&mut p, &mut m, &mut v, &g).await?;
    assert_eq!(p.as_slice::<f32>()?, &[1.25]);
    assert_eq!(m.as_slice::<f32>()?, &[3.]);
    assert_eq!(v.as_slice::<f32>()?, &[9.]);
    assert_eq!(to_le_bytes(&g).await?, before);
    Ok(())
}

#[test]
fn dtype_capabilities_distinguish_storage_working_precision_and_unsupported_domains() {
    for dtype in [DType::F32, DType::F16, DType::BF16, DType::F8E4M3FN, DType::F8E5M2] {
        assert_eq!(dtype.default_gradient_dtype(), Some(DType::F32));
        assert_eq!(dtype.default_optimizer_dtype(), Some(DType::F32));
        assert!(dtype.supports_gradient_dtype(DType::BF16));
        assert!(dtype.supports_gradient_dtype(DType::F32));
        assert!(dtype.supports_optimizer_dtype(DType::F32));
        assert!(dtype.supports_optimizer_dtype(DType::F64));
    }
    for dtype in [DType::F64, DType::DECIMAL128, DType::DECIMAL512] {
        assert_eq!(dtype.default_gradient_dtype(), Some(dtype));
        assert_eq!(dtype.default_optimizer_dtype(), Some(dtype));
    }
    for dtype in [
        DType::I32,
        DType::F8E8M0FNU,
        DType::F4E2M1FN,
        DType::FloatExpansion64 {
            limbs: NonZeroU32::new(4).unwrap(),
        },
        DType::BigDecimal {
            limbs: NonZeroU32::new(7).unwrap(),
        },
    ] {
        assert_eq!(dtype.default_gradient_dtype(), None);
        assert_eq!(dtype.default_optimizer_dtype(), None);
        assert!(!dtype.supports_gradient_dtype(DType::F32));
        assert!(!dtype.supports_optimizer_dtype(DType::F32));
    }
}
#[clumsy_compute_macros::test]
async fn f64_second_moment_scales_before_square_to_avoid_spurious_overflow() -> Result<()> {
    let mut p = TensorMut::from_slice(&[2f64], &[1])?;
    let mut m = TensorMut::full(0f64, &[1], &Device::Cpu).await?;
    let mut v = TensorMut::full(0f64, &[1], &Device::Cpu).await?;
    let g = Tensor::from_slice(&[1e155f64], &[1])?;
    let update = TypedAdamWUpdate::new(
        &AdamWConfig {
            nesterov: false,
            learning_rate: 0.1f64,
            beta1: 0.,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.,
        },
        1,
    )?;
    update.apply(&mut p, &mut m, &mut v, &g).await?;
    assert!(v.as_slice::<f64>()?[0].is_finite());
    assert!((p.as_slice::<f64>()?[0] - 1.9).abs() < 1e-14);
    Ok(())
}
