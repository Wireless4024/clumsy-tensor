use clumsy_compute::{
    BigDecimal,
    BigInteger,
    Scalar,
};
use clumsy_nn::*;
use clumsy_tensor::DynLayout;
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::optim::OptimizerElement;
use serde::{
    Serialize,
    de::DeserializeOwned,
};
use serde_json::Value;

trait Number: OptimizerElement + Serialize + DeserializeOwned {
    const REFERENCE: &'static str;
    fn parts(coefficient: &str, scale: i32) -> Self;
    fn close(actual: Self, expected: Self);
}
impl Number for f32 {
    const REFERENCE: &'static str = "f64";
    fn parts(c: &str, s: i32) -> Self {
        c.parse::<f32>().unwrap() * 10f32.powi(-s)
    }
    fn close(a: Self, b: Self) {
        assert!((a - b).abs() <= 5e-6 * b.abs().max(1.), "{a:e} != {b:e}");
    }
}
impl Number for f64 {
    const REFERENCE: &'static str = "f64";
    fn parts(c: &str, s: i32) -> Self {
        c.parse::<f64>().unwrap() * 10f64.powi(-s)
    }
    fn close(a: Self, b: Self) {
        assert!((a - b).abs() <= 5e-13 * b.abs().max(1.), "{a:e} != {b:e}");
    }
}
fn decimal<const N: usize>(text: &str, scale: i32) -> BigDecimal<N> {
    let value = text.parse::<BigInteger<N>>().unwrap();
    assert_eq!(value.to_string(), text);
    BigDecimal::from_parts(value, scale)
}
macro_rules! number {
    ($n:literal,$key:literal) => {
        impl Number for BigDecimal<$n> {
            const REFERENCE: &'static str = $key;
            fn parts(c: &str, s: i32) -> Self {
                decimal(c, s)
            }
            fn close(a: Self, b: Self) {
                let tolerance = Self::from_parts(BigInteger::from(5i32), Self::max_precision() as i32 - 2);
                let scale = if b.abs() > Self::ONE { b.abs() } else { Self::ONE };
                assert!((a - b).abs() <= tolerance * scale, "{a:e} != {b:e}");
            }
        }
    };
}
number!(3, "28");
number!(15, "144");
#[clumsy_compute_macros::test]
async fn f64_configuration_and_exact_decay_preserve_every_input_bit() -> Result<()> {
    for value in [
        51.248178375505404f64,
        2.0030397744267762e-253,
        f64::from_bits(1),
        f64::MAX,
    ] {
        let config = AdamWConfig::<f64> {
            learning_rate: value,
            weight_decay: 0.,
            ..Default::default()
        };
        let decoded: AdamWConfig<f64> = serde_json::from_str(&serde_json::to_string(&config)?)?;
        assert_eq!(
            decoded.learning_rate.to_bits(),
            value.to_bits(),
            "F64 config changed: {value:e}"
        );
        assert_eq!(
            ParameterDecay::exact(value)?.resolve_typed(1f64)?.to_bits(),
            value.to_bits(),
            "F64 decay changed: {value:e}"
        );
        let model = VarStore::new();
        model.insert_parameter("p", TensorMut::from_slice(&[1f64], &[1])?)?;
        let state = VarStore::new();
        let adam = AdamW::new_typed(model.parameters(), config, builder::<f64>(&state, &Device::Cpu)).await?;
        assert_eq!(adam.config()?.learning_rate.to_bits(), value.to_bits());
        let restored =
            VarStore::from_safetensors(&state.to_safetensors().await?, Device::Cpu, LoadMode::Inference).await?;
        let resumed = AdamW::new_typed(model.parameters(), config, builder::<f64>(&restored, &Device::Cpu)).await?;
        assert_eq!(resumed.config()?.learning_rate.to_bits(), value.to_bits());
        let config = SgdConfig::<f64> {
            learning_rate: value,
            ..Default::default()
        };
        let state = VarStore::new();
        let sgd = Sgd::new_typed(model.parameters(), config, builder::<f64>(&state, &Device::Cpu)).await?;
        assert_eq!(sgd.config()?.learning_rate.to_bits(), value.to_bits());
        let restored =
            VarStore::from_safetensors(&state.to_safetensors().await?, Device::Cpu, LoadMode::Inference).await?;
        let resumed = Sgd::new_typed(model.parameters(), config, builder::<f64>(&restored, &Device::Cpu)).await?;
        assert_eq!(resumed.config()?.learning_rate.to_bits(), value.to_bits());
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn inherited_decay_preserves_extra_stored_coefficient_digit() -> Result<()> {
    type D = BigDecimal<3>;
    let decay = decimal::<3>("10000000000000000000000000005", 29);
    let inherited = ParameterDecay::Inherit.resolve_typed(decay)?;
    assert_eq!(inherited.coefficient(), decay.coefficient());
    assert_eq!(inherited.scale(), decay.scale());
    let model = VarStore::new();
    model.insert_parameter("p", TensorMut::from_slice(&[D::ONE], &[1])?)?;
    let state = VarStore::new();
    let config = AdamWConfig {
        nesterov: false,
        learning_rate: decimal("3", 0),
        beta1: D::ZERO,
        beta2: D::ZERO,
        epsilon: D::ONE,
        weight_decay: decay,
    };
    let mut adam = AdamW::new_typed(model.parameters(), config, builder::<D>(&state, &Device::Cpu)).await?;
    let g = Tensor::from_slice(&[D::ZERO], &[1])?;
    adam.step_with(async |_| Ok(Some(g.clone()))).await?;
    assert_eq!(
        model.get("p")?.as_slice::<D>()?[0],
        decimal::<3>("6999999999999999999999999998", 28)
    );
    Ok(())
}
fn n<T: Number>(coefficient: i32, scale: i32) -> T {
    T::parts(&coefficient.to_string(), scale)
}
fn expected<T: Number>(parts: &Value) -> T {
    T::parts(
        parts[0].as_str().unwrap(),
        parts[1].as_i64().unwrap().try_into().unwrap(),
    )
}
fn reference<T: Number>() -> Value {
    serde_json::from_str::<Value>(include_str!("fixtures/typed_optim.json")).unwrap()["cases"][T::REFERENCE].clone()
}
fn builder<T: Scalar>(state: &VarStore, device: &Device) -> VarBuilder {
    VarBuilder::from_store(state.clone(), T::DTYPE, device.clone()).pp("optimizer")
}
fn adam_config<T: Number>() -> AdamWConfig<T> {
    AdamWConfig {
        nesterov: false,
        learning_rate: n(1, 1),
        beta1: n(5, 1),
        beta2: n(25, 2),
        epsilon: T::ONE,
        weight_decay: n(2, 1),
    }
}
fn sgd_config<T: Number>() -> SgdConfig<T> {
    SgdConfig {
        learning_rate: n(1, 1),
        momentum: n(5, 1),
        weight_decay: n(2, 1),
    }
}
async fn gradient<T: Number>(value: i32, count: usize, device: &Device) -> Result<Tensor> {
    Tensor::from_slice_on(&vec![n::<T>(value, 0); count + 1], &[count + 1], device)
        .await?
        .view(DynLayout::contiguous(&[count])?, 1)
}
async fn values<T: Number>(value: &Tensor) -> Result<Vec<T>> {
    Ok(value.to_device(&Device::Cpu).await?.as_slice::<T>()?.to_vec())
}
async fn compare(a: &VarStore, b: &VarStore) -> Result<()> {
    assert_eq!(a.info(), b.info());
    assert_eq!(a.aliases(), b.aliases());
    assert_eq!(*a.metadata(), *b.metadata());
    for info in a.info() {
        assert_eq!(
            to_le_bytes(&a.get(&info.name)?).await?,
            to_le_bytes(&b.get(&info.name)?).await?
        );
    }
    Ok(())
}
async fn make_model<T: Number>(count: usize, device: &Device) -> Result<VarStore> {
    let model = VarStore::new();
    model.insert_parameter("p", TensorMut::full(n::<T>(2, 0), &[count], device).await?)?;
    model.alias("tied", "p")?;
    Ok(model)
}
async fn trajectory<T: Number>(device: &Device) -> Result<()> {
    let fixture = reference::<T>();
    for count in [0, 1, 17, 257] {
        for nesterov in [false, true] {
            let config = AdamWConfig {
                nesterov,
                ..adam_config::<T>()
            };
            let model = make_model::<T>(count, device).await?;
            let state = VarStore::new();
            let mut adam = AdamW::new_with_options(
                model.parameters(),
                config,
                StepSchedules::default(),
                AdamWOptions {
                    moments: MomentPolicy::Dense,
                    ..Default::default()
                },
                builder::<T>(&state, device),
            )
            .await?;
            let retained = model.get("p")?;
            assert!(values::<T>(adam.moments("p")?.0).await?.iter().all(|&v| v == T::ZERO));
            // A checkpoint made before any step must be immediately usable.
            let fresh_model =
                VarStore::from_safetensors(&model.to_safetensors().await?, device.clone(), LoadMode::Inference).await?;
            let fresh_state =
                VarStore::from_safetensors(&state.to_safetensors().await?, device.clone(), LoadMode::Inference).await?;
            let fresh = AdamW::new_typed(fresh_model.parameters(), config, builder::<T>(&fresh_state, device)).await?;
            assert_eq!(fresh.step_count()?, 0);
            let mut split = None;
            for (step, g) in [3, -1, 0, 2].into_iter().enumerate() {
                let g = gradient::<T>(g, count, device).await?;
                let before = to_le_bytes(&g).await?;
                adam.step_with(async |_| Ok(Some(g.clone()))).await?;
                assert_eq!(to_le_bytes(&g).await?, before);
                let key = if nesterov { "nadam" } else { "adam" };
                for (tensor, reference) in [
                    (&model.get("p")?, &fixture[key][step][0]),
                    (adam.moments("p")?.0, &fixture[key][step][1]),
                    (adam.moments("p")?.1, &fixture[key][step][2]),
                ] {
                    for value in values::<T>(tensor).await? {
                        T::close(value, expected(reference));
                    }
                }
                if step == 1 {
                    let m =
                        VarStore::from_safetensors(&model.to_safetensors().await?, device.clone(), LoadMode::Inference)
                            .await?;
                    let s =
                        VarStore::from_safetensors(&state.to_safetensors().await?, device.clone(), LoadMode::Inference)
                            .await?;
                    let optimizer = AdamW::new_typed(m.parameters(), config, builder::<T>(&s, device)).await?;
                    split = Some((m, s, optimizer));
                } else if step > 1 {
                    split
                        .as_mut()
                        .unwrap()
                        .2
                        .step_with(async |_| Ok(Some(g.clone())))
                        .await?;
                }
            }
            let (resumed_model, resumed_state, _) = split.unwrap();
            compare(&model, &resumed_model).await?;
            compare(&state, &resumed_state).await?;
            assert!(retained.shares_storage(&model.get("tied")?));
            assert_eq!(adam.parameter_update_count("tied")?, 4);
            let before = state.to_safetensors().await?;
            assert_eq!(adam.step_with(async |_| Ok(None)).await?, 0);
            assert_eq!(state.to_safetensors().await?, before);
            // Live restoration must also update the already retained optimizer.
            model.restore_safetensors(&fresh_model.to_safetensors().await?).await?;
            state.restore_safetensors(&fresh_state.to_safetensors().await?).await?;
            assert_eq!(adam.step_count()?, 0);
            assert!(retained.shares_storage(&model.get("p")?));
        }

        let model = make_model::<T>(count, device).await?;
        let state = VarStore::new();
        let mut sgd = Sgd::new_typed(model.parameters(), sgd_config::<T>(), builder::<T>(&state, device)).await?;
        let retained = model.get("p")?;
        let mut split = None;
        let initial = state.to_safetensors().await?;
        let initial_state = VarStore::from_safetensors(&initial, device.clone(), LoadMode::Inference).await?;
        let initial_sgd = Sgd::new_typed(
            model.parameters(),
            sgd_config::<T>(),
            builder::<T>(&initial_state, device),
        )
        .await?;
        assert_eq!(initial_sgd.step_count()?, 0);
        for (step, g) in [3, -1, 0, 2].into_iter().enumerate() {
            let g = gradient::<T>(g, count, device).await?;
            sgd.step_with(async |_| Ok(Some(g.clone()))).await?;
            for (tensor, reference) in [
                (&model.get("p")?, &fixture["sgd"][step][0]),
                (sgd.velocity("tied")?, &fixture["sgd"][step][1]),
            ] {
                for value in values::<T>(tensor).await? {
                    T::close(value, expected(reference));
                }
            }
            if step == 1 {
                let m = VarStore::from_safetensors(&model.to_safetensors().await?, device.clone(), LoadMode::Inference)
                    .await?;
                let s = VarStore::from_safetensors(&state.to_safetensors().await?, device.clone(), LoadMode::Inference)
                    .await?;
                let optimizer = Sgd::new_typed(m.parameters(), sgd_config::<T>(), builder::<T>(&s, device)).await?;
                split = Some((m, s, optimizer));
            } else if step > 1 {
                split
                    .as_mut()
                    .unwrap()
                    .2
                    .step_with(async |_| Ok(Some(g.clone())))
                    .await?;
            }
        }
        let (resumed_model, resumed_state, _) = split.unwrap();
        compare(&model, &resumed_model).await?;
        compare(&state, &resumed_state).await?;
        assert!(retained.shares_storage(&model.get("tied")?));
        assert_eq!(sgd.parameter_update_count("tied")?, 4);
        let before = state.to_safetensors().await?;
        assert_eq!(sgd.step_with(async |_| Ok(None)).await?, 0);
        assert_eq!(state.to_safetensors().await?, before);
        state.restore_safetensors(&initial).await?;
        assert_eq!(sgd.step_count()?, 0);
    }
    Ok(())
}
fn coefficients<T: Number>() -> Result<()> {
    let fixture = reference::<T>();
    let gap = fixture["gap_scale"].as_i64().unwrap() as i32;
    let beta = T::ONE - n::<T>(1, gap);
    let config = AdamWConfig {
        nesterov: false,
        learning_rate: T::ONE,
        beta1: beta,
        beta2: beta,
        epsilon: T::ONE,
        weight_decay: T::ZERO,
    };
    for case in fixture["corrections"].as_array().unwrap() {
        let c = config.prepare_typed(case["count"].as_u64().unwrap())?;
        T::close(c.step_size, expected(&case["step_size"]));
        T::close(c.correction2_sqrt / expected::<T>(&case["root"]), T::ONE);
        let n = AdamWConfig {
            nesterov: true,
            ..config
        }
        .prepare_typed(case["count"].as_u64().unwrap())?;
        T::close(n.momentum_scale, expected(&case["momentum_scale"]));
    }
    assert!(config.prepare_typed(0).is_err());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_trajectories_and_exact_resume() -> Result<()> {
    trajectory::<f32>(&Device::Cpu).await?;
    trajectory::<f64>(&Device::Cpu).await?;
    trajectory::<BigDecimal<3>>(&Device::Cpu).await?;
    trajectory::<BigDecimal<15>>(&Device::Cpu).await
}
#[test]
fn exact_integer_bias_correction_matches_independent_power_reference() -> Result<()> {
    coefficients::<f64>()?;
    coefficients::<BigDecimal<3>>()?;
    coefficients::<BigDecimal<15>>()
}

macro_rules! tails {
    ($name:ident,$n:literal,$scale:literal) => {
        #[clumsy_compute_macros::test]
        async fn $name() -> Result<()> {
            type D = BigDecimal<$n>;
            let one = D::ONE;
            let zero = D::ZERO;
            let delta = decimal::<$n>("1", $scale);
            let model = VarStore::new();
            model.insert_parameter("p", TensorMut::from_slice(&[zero], &[1])?)?;
            let state = VarStore::new();
            let config = AdamWConfig {
                nesterov: false,
                learning_rate: decimal("1", 1) + delta,
                beta1: zero,
                beta2: zero,
                epsilon: one,
                weight_decay: zero,
            };
            let mut adam = AdamW::new_typed(model.parameters(), config, builder::<D>(&state, &Device::Cpu)).await?;
            let g = Tensor::from_slice(&[one], &[1])?;
            adam.step_with(async |_| Ok(Some(g.clone()))).await?;
            assert_eq!(
                model.get("p")?.as_slice::<D>()?[0],
                -decimal::<$n>("5", 2) - delta / D::TWO
            );
            let loaded =
                VarStore::from_safetensors(&state.to_safetensors().await?, Device::Cpu, LoadMode::Inference).await?;
            let restored = AdamW::new_typed(model.parameters(), config, builder::<D>(&loaded, &Device::Cpu)).await?;
            assert_eq!(
                serde_json::to_string(&restored.config()?)?,
                serde_json::to_string(&config)?
            );
            let model = VarStore::new();
            model.insert_parameter("p", TensorMut::from_slice(&[zero], &[1])?)?;
            let state = VarStore::new();
            let mut sgd = Sgd::new_typed(
                model.parameters(),
                SgdConfig {
                    learning_rate: one,
                    momentum: decimal("5", 1) + delta,
                    weight_decay: zero,
                },
                builder::<D>(&state, &Device::Cpu),
            )
            .await?;
            for value in [D::TWO, zero] {
                let g = Tensor::from_slice(&[value], &[1])?;
                sgd.step_with(async |_| Ok(Some(g.clone()))).await?;
            }
            assert_eq!(sgd.velocity("p")?.as_slice::<D>()?[0], one + D::TWO * delta);
            assert_eq!(
                model.get("p")?.as_slice::<D>()?[0],
                -decimal::<$n>("3", 0) - D::TWO * delta
            );
            let model = VarStore::new();
            model.insert_parameter("p", TensorMut::from_slice(&[one], &[1])?)?;
            model.declare_parameter_policy(
                "p",
                ParameterPolicy {
                    decay: ParameterDecay::exact(one + delta)?,
                    ..Default::default()
                },
            )?;
            let state = VarStore::new();
            let mut adam = AdamW::new_typed(
                model.parameters(),
                AdamWConfig {
                    nesterov: false,
                    learning_rate: one,
                    beta1: zero,
                    beta2: zero,
                    epsilon: one,
                    weight_decay: decimal("25", 2),
                },
                builder::<D>(&state, &Device::Cpu),
            )
            .await?;
            let g = Tensor::from_slice(&[zero], &[1])?;
            adam.step_with(async |_| Ok(Some(g.clone()))).await?;
            assert_eq!(
                model.get("p")?.as_slice::<D>()?[0],
                decimal::<$n>("75", 2) - delta / decimal("4", 0)
            );
            Ok(())
        }
    };
}
tails!(decimal128_preserves_exact_configuration_tails, 3, 20);
tails!(decimal512_preserves_exact_configuration_tails, 15, 100);

#[test]
fn decimal_metadata_and_decay_are_exact_bounded_and_width_generic() -> Result<()> {
    type D = BigDecimal<7>;
    let zero = D::from_parts(BigInteger::ZERO, i32::MIN);
    let encoded = serde_json::to_string(&zero)?;
    let decoded: D = serde_json::from_str(&encoded)?;
    assert_eq!(decoded.coefficient(), zero.coefficient());
    assert_eq!(decoded.scale(), i32::MIN);
    let policy = ParameterDecay::exact(decimal::<7>(
        "1000000000000000000000000000000000000000000000000000000000001",
        60,
    ))?;
    assert_eq!(
        serde_json::from_str::<ParameterDecay>(&serde_json::to_string(&policy)?)?,
        policy
    );
    assert_ne!(
        ParameterDecay::exact(decimal::<7>("10", 1))?,
        ParameterDecay::exact(decimal::<7>("1", 0))?
    );
    for text in [
        r#"{"coefficient":[1,2],"scale":0}"#,
        r#"{"coefficient":[1,2,3],"scale":2147483648}"#,
        r#"{"coefficient":[1,2,3],"scale":0,"extra":0}"#,
    ] {
        assert!(serde_json::from_str::<BigDecimal<3>>(text).is_err());
    }
    assert!(serde_json::from_str::<BigDecimal<0>>(r#"{"coefficient":[],"scale":0}"#).is_err());
    for value in [f64::NAN, f64::INFINITY, -1.] {
        assert!(ParameterDecay::exact(value).is_err());
    }
    assert!(ParameterDecay::exact(decimal::<7>("-1", 0)).is_err());
    assert!(ParameterDecay::exact(2f64)?.resolve(1f32).is_err());
    let mut value = serde_json::to_value(&policy)?;
    value["value"]["value"] = Value::String(r#"{"coefficient":[1],"scale":0}"#.into());
    assert!(serde_json::from_value::<ParameterDecay>(value).is_err());
    Ok(())
}

async fn narrow(device: &Device) -> Result<()> {
    for dtype in [DType::F32, DType::F16, DType::BF16, DType::F8E4M3FN, DType::F8E5M2] {
        let original = Tensor::from_slice_on(&[2f32], &[1], device)
            .await?
            .to_dtype(dtype)
            .await?;
        let model = VarStore::new();
        model.insert_parameter("p", TensorMut::copy(&original).await?)?;
        let owner = model.get("p")?;
        let state = VarStore::new();
        let config = SgdConfig {
            learning_rate: 0.5,
            momentum: 0.5,
            weight_decay: 0.,
        };
        let mut sgd = Sgd::new(model.parameters(), config, builder::<f32>(&state, device)).await?;
        for value in [2f32, 0.] {
            let g = Tensor::from_slice_on(&[value], &[1], device).await?;
            sgd.step_with(async |_| Ok(Some(g.clone()))).await?;
        }
        assert_eq!(model.get("p")?.dtype(), dtype);
        assert!(owner.shares_storage(&model.get("p")?));
        assert_eq!(sgd.velocity("p")?.dtype(), DType::F32);
        assert_eq!(
            model
                .get("p")?
                .to_dtype(DType::F32)
                .await?
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?,
            [0.5]
        );
        let resumed_model =
            VarStore::from_safetensors(&model.to_safetensors().await?, device.clone(), LoadMode::Inference).await?;
        let resumed_state =
            VarStore::from_safetensors(&state.to_safetensors().await?, device.clone(), LoadMode::Inference).await?;
        let mut resumed = Sgd::new(
            resumed_model.parameters(),
            config,
            builder::<f32>(&resumed_state, device),
        )
        .await?;
        let g = Tensor::from_slice_on(&[0f32], &[1], device).await?;
        sgd.step_with(async |_| Ok(Some(g.clone()))).await?;
        resumed.step_with(async |_| Ok(Some(g.clone()))).await?;
        compare(&model, &resumed_model).await?;
        compare(&state, &resumed_state).await?;
        let model = VarStore::new();
        model.insert_parameter("p", TensorMut::copy(&original).await?)?;
        let state = VarStore::new();
        let mut adam = AdamW::new(
            model.parameters(),
            AdamWConfig {
                nesterov: false,
                learning_rate: 1.,
                beta1: 0.,
                beta2: 0.,
                epsilon: 1.,
                weight_decay: 0.,
            },
            builder::<f32>(&state, device),
        )
        .await?;
        let g = Tensor::from_slice_on(&[1f32], &[1], device).await?;
        adam.step_with(async |_| Ok(Some(g.clone()))).await?;
        assert_eq!(
            model
                .get("p")?
                .to_dtype(DType::F32)
                .await?
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?,
            [1.5]
        );
        if matches!(original.dtype(), DType::F32 | DType::BF16) {
            assert_eq!(adam.encoded_moments("p")?.first.dtype(), DType::U8);
        } else {
            assert_eq!(adam.moments("p")?.0.dtype(), DType::F32);
        }
        assert!(adam.master_weight("p")?.is_none());
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn narrow_parameters_share_f32_state_and_keep_their_owners() -> Result<()> {
    narrow(&Device::Cpu).await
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
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    for (family, module) in [
        ("unary", &clumsy_kernels::UNARY),
        ("binary", &clumsy_kernels::BINARY),
        ("data", &clumsy_kernels::DATA),
        ("optim", &clumsy_kernels::OPTIM),
    ] {
        match &device {
            #[cfg(feature = "cuda")]
            Device::Cuda(owner) => owner.inspect_image(module, |source, bytes| {
                println!(
                    "TYPED_OPTIM_IMAGE family={family} source={source:?} sha256={}",
                    hash(bytes)
                )
            })?,
            #[cfg(feature = "hip")]
            Device::Hip(owner) => owner.inspect_image(module, |bytes| {
                println!("TYPED_OPTIM_IMAGE family={family} source=Hip sha256={}", hash(bytes))
            })?,
            _ => {}
        }
    }
    println!("TYPED_OPTIM_OWNER {device:?}");
    trajectory::<f32>(&device).await?;
    trajectory::<f64>(&device).await?;
    narrow(&device).await?;
    println!("TYPED_OPTIM_PASS {device:?}");
    Ok(())
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires selected CUDA optimizer arithmetic images"]
async fn cuda() -> Result<()> {
    let path = std::env::var_os("CLUMSY_KERNEL_IMAGES").expect("explicit selected image directory");
    native(Device::cuda_with_images(
        0,
        clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?,
    )?)
    .await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires selected HIP optimizer arithmetic images"]
async fn hip() -> Result<()> {
    let path = std::env::var_os("CLUMSY_KERNEL_IMAGES").expect("explicit selected image directory");
    native(Device::hip_with_images(
        0,
        clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?,
    )?)
    .await
}
