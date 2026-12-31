use clumsy_compute::{
    BigDecimal,
    BigInteger,
    Scalar,
};
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::optim::OptimizerElement;
use serde::{
    Serialize,
    de::DeserializeOwned,
};
use serde_json::Value;

trait Number: OptimizerElement + Serialize + DeserializeOwned {
    fn parts(coefficient: &str, scale: i32) -> Self;
    fn close(actual: Self, expected: Self);
}
impl Number for f32 {
    fn parts(c: &str, s: i32) -> Self {
        (c.parse::<f64>().unwrap() * 10f64.powi(-s)) as f32
    }
    fn close(a: Self, b: Self) {
        assert!((a - b).abs() <= 3e-5 * b.abs().max(1.), "{a:e} != {b:e}");
    }
}
impl Number for f64 {
    fn parts(c: &str, s: i32) -> Self {
        c.parse::<f64>().unwrap() * 10f64.powi(-s)
    }
    fn close(a: Self, b: Self) {
        assert!((a - b).abs() <= 3e-13 * b.abs().max(1.), "{a:e} != {b:e}");
    }
}
macro_rules! number {
    ($n:literal) => {
        impl Number for BigDecimal<$n> {
            fn parts(c: &str, s: i32) -> Self {
                let digits = c.strip_prefix('-').unwrap_or(c);
                let dropped = digits.len().saturating_sub(Self::max_precision() as usize);
                let coefficient = c[..c.len() - dropped].parse::<BigInteger<$n>>().unwrap();
                Self::from_parts(coefficient, s - dropped as i32)
            }
            fn close(a: Self, b: Self) {
                let tolerance = Self::from_parts(BigInteger::ONE, Self::max_precision() as i32 - 5);
                let scale = if b.abs() > Self::ONE { b.abs() } else { Self::ONE };
                assert!((a - b).abs() <= tolerance * scale, "{a:e} != {b:e}");
            }
        }
    };
}
number!(3);
number!(15);
fn n<T: Number>(c: &str, s: i32) -> T {
    T::parts(c, s)
}
fn expected<T: Number>(p: &Value) -> T {
    T::parts(p[0].as_str().unwrap(), p[1].as_i64().unwrap() as i32)
}
fn builder<T: Scalar>(state: &VarStore, device: &Device) -> VarBuilder {
    VarBuilder::from_store(state.clone(), T::DTYPE, device.clone()).pp("optimizer")
}
fn policy() -> ParameterPolicy {
    ParameterPolicy {
        geometry: ParameterGeometry::DenseMatrix,
        ..Default::default()
    }
}
async fn advance<T: Number>(optimizer: &mut Muon<T>, trace: &[Value], device: &Device) -> Result<()> {
    for row in trace {
        let values: Vec<T> = row["gradient"].as_array().unwrap().iter().map(expected).collect();
        let shape: Vec<_> = optimizer
            .parameters()
            .get("matrix")?
            .variable()
            .tensor()
            .layout()
            .dims()
            .collect();
        let gradient = Tensor::from_slice_on(&values, &shape, device).await?;
        let original = to_le_bytes(&gradient).await?;
        assert_eq!(
            optimizer
                .step_with(async |p| {
                    assert_eq!(p.name(), "matrix");
                    Ok(Some(gradient.clone()))
                })
                .await?,
            1
        );
        assert_eq!(to_le_bytes(&gradient).await?, original);
        let value = optimizer
            .parameters()
            .get("matrix")?
            .variable()
            .tensor()
            .to_device(&Device::Cpu)
            .await?;
        for (&actual, reference) in value.as_slice::<T>()?.iter().zip(row["parameter"].as_array().unwrap()) {
            T::close(actual, expected::<T>(reference));
        }
        let momentum = optimizer.momentum("matrix")?.to_device(&Device::Cpu).await?;
        for (&actual, reference) in momentum
            .as_slice::<T>()?
            .iter()
            .zip(row["momentum"].as_array().unwrap())
        {
            T::close(actual, expected::<T>(reference));
        }
    }
    Ok(())
}
async fn trajectory<T: Number>(device: &Device) -> Result<()> {
    let cases: Vec<Value> = serde_json::from_str(include_str!("fixtures/muon.json"))?;
    for case in cases {
        let shape: Vec<usize> = case["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_u64().unwrap() as usize)
            .collect();
        let model = VarStore::new();
        model.insert_parameter("matrix", TensorMut::full(n::<T>("2", 0), &shape, device).await?)?;
        model.declare_parameter_policy("matrix", policy())?;
        model.alias("tied", "matrix")?;
        model.insert_parameter("head", TensorMut::full(T::ONE, &shape, device).await?)?;
        let head = to_le_bytes(&model.get("head")?).await?;
        let state = VarStore::new();
        let config = MuonConfig::<T> {
            learning_rate: n("1", 1),
            momentum: n("5", 1),
            weight_decay: n("2", 1),
            nesterov: case["nesterov"].as_bool().unwrap(),
            ..Default::default()
        };
        let mut optimizer = Muon::new_typed(model.parameters(), config, builder::<T>(&state, device)).await?;
        assert_eq!(state.len(), 1);
        assert_eq!(optimizer.parameters().len(), 1);
        let trace = case["trace"].as_array().unwrap();
        advance(&mut optimizer, &trace[..2], device).await?;
        let model_bytes = model.to_safetensors().await?;
        let state_bytes = state.to_safetensors().await?;
        assert_eq!(optimizer.step_with(async |_| Ok(None)).await?, 0);
        assert_eq!(state.to_safetensors().await?, state_bytes);
        advance(&mut optimizer, &trace[2..], device).await?;
        let loaded = VarStore::from_safetensors(&model_bytes, device.clone(), LoadMode::Inference).await?;
        let loaded_state = VarStore::from_safetensors(&state_bytes, device.clone(), LoadMode::Inference).await?;
        let mut resumed = Muon::new_typed(loaded.parameters(), config, builder::<T>(&loaded_state, device)).await?;
        advance(&mut resumed, &trace[2..], device).await?;
        assert_eq!(loaded.to_safetensors().await?, model.to_safetensors().await?);
        assert_eq!(loaded_state.to_safetensors().await?, state.to_safetensors().await?);
        assert_eq!(optimizer.parameter_update_count("tied")?, 4);
        assert_eq!(to_le_bytes(&model.get("head")?).await?, head);
        model.restore_safetensors(&model_bytes).await?;
        state.restore_safetensors(&state_bytes).await?;
        assert_eq!(optimizer.step_count()?, 2);
        advance(&mut optimizer, &trace[2..], device).await?;
        assert_eq!(model.to_safetensors().await?, loaded.to_safetensors().await?);
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_working_precision_muon_and_exact_resume() -> Result<()> {
    trajectory::<f32>(&Device::Cpu).await?;
    trajectory::<f64>(&Device::Cpu).await?;
    trajectory::<BigDecimal<3>>(&Device::Cpu).await?;
    trajectory::<BigDecimal<15>>(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn geometry_schedule_preflight_and_empty_matrix() -> Result<()> {
    let model = VarStore::new();
    for name in ["a", "b"] {
        model.insert_parameter(name, TensorMut::from_slice(&[1f64], &[1, 1])?)?;
    }
    assert!(
        Muon::new_typed(
            model.parameters(),
            MuonConfig::<f64>::default(),
            builder::<f64>(&VarStore::new(), &Device::Cpu)
        )
        .await
        .is_err()
    );
    for name in ["a", "b"] {
        model.declare_parameter_policy(name, policy())?;
    }
    let state = VarStore::new();
    let schedules = StepSchedules {
        learning_rate: Some(Schedule::Linear {
            start: 0.1,
            end: 0.2,
            start_step: 0,
            transition_steps: 1,
        }),
        weight_decay: Some(Schedule::Constant(0.3)),
    };
    let mut optimizer = Muon::new_scheduled(
        model.parameters(),
        MuonConfig::<f64>::default(),
        schedules,
        builder::<f64>(&state, &Device::Cpu),
    )
    .await?;
    let before = model.to_safetensors().await?;
    let saved = state.to_safetensors().await?;
    let gradient = Tensor::from_slice(&[1f64], &[1, 1])?;
    assert!(
        optimizer
            .step_with(async |p| Ok(Some(if p.name() == "a" {
                gradient.clone()
            } else {
                Tensor::from_slice(&[1f64, 2.], &[1, 2])?
            })))
            .await
            .is_err()
    );
    assert_eq!(model.to_safetensors().await?, before);
    assert_eq!(state.to_safetensors().await?, saved);
    let alias = model.get("a")?;
    assert!(optimizer.step_with(async |_| Ok(Some(alias.clone()))).await.is_err());
    assert_eq!(state.to_safetensors().await?, saved);
    optimizer
        .step_with(async |p| Ok((p.name() == "a").then(|| gradient.clone())))
        .await?;
    assert_eq!(optimizer.last_controls()?.unwrap().learning_rate, 0.1);
    assert_eq!(optimizer.next_controls().await?.learning_rate, 0.2);
    assert_eq!(optimizer.parameter_update_count("b")?, 0);
    let empty = VarStore::new();
    empty.insert_parameter("matrix", TensorMut::from_slice(&[] as &[f64], &[0, 3])?)?;
    empty.declare_parameter_policy("matrix", policy())?;
    let mut optimizer = Muon::new_typed(
        empty.parameters(),
        MuonConfig::<f64>::default(),
        builder::<f64>(&VarStore::new(), &Device::Cpu),
    )
    .await?;
    let gradient = Tensor::from_slice(&[] as &[f64], &[0, 3])?;
    assert_eq!(optimizer.step_with(async |_| Ok(Some(gradient.clone()))).await?, 1);
    assert_eq!(optimizer.step_count()?, 1);
    Ok(())
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA images and a device"]
async fn cuda_working_precision_muon() -> Result<()> {
    let path = std::env::var_os("CLUMSY_KERNEL_IMAGES").expect("explicit image directory");
    native(Device::cuda_with_images(
        0,
        clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?,
    )?)
    .await
}
#[clumsy_compute_macros::test]
async fn supplied_non_muon_owners_cannot_alias_momentum() -> Result<()> {
    let model = VarStore::new();
    for name in ["matrix", "head"] {
        model.insert_parameter(name, TensorMut::from_slice(&[0f32], &[1, 1])?)?;
    }
    model.declare_parameter_policy("matrix", policy())?;
    let state = VarStore::new();
    let config = MuonConfig::<f32>::default();
    Muon::new(model.parameters(), config, builder::<f32>(&state, &Device::Cpu)).await?;
    let record: Value = builder::<f32>(&state, &Device::Cpu).get_metadata("muon")?.unwrap();
    assert_eq!(record["algorithm"], "clumsy.optim.muon.working");
    assert_eq!(record["version"], 1);
    assert!(record.get("options").is_none());
    assert_eq!(
        record["parameters"][0]["momentum"],
        "optimizer.parameters.matrix.momentum"
    );
    let conflicting = VarStore::new();
    conflicting.insert_buffer("head", model.get_mutable("head")?)?;
    conflicting.alias("optimizer.parameters.matrix.momentum", "head")?;
    for (key, value) in state.metadata().iter() {
        conflicting.put_metadata(key.clone(), value.to_string())?;
    }
    let error = Muon::new(model.parameters(), config, builder::<f32>(&conflicting, &Device::Cpu))
        .await
        .err()
        .expect("aliased momentum");
    assert!(error.to_string().contains("Muon momentum aliases writable state"));
    assert_eq!(model.get("head")?.as_slice::<f32>()?, [0.]);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn unspecified_model_gradient_resumes_after_training_then_inference() -> Result<()> {
    let source = VarStore::new();
    source.insert_parameter("matrix", TensorMut::from_slice(&[2f32], &[1, 1])?)?;
    source.declare_parameter_policy("matrix", policy())?;
    let model = VarStore::from_safetensors(&source.to_safetensors().await?, Device::Cpu, LoadMode::Training).await?;
    let state = VarStore::new();
    let config = MuonConfig::<f32>::default();
    let mut muon = Muon::new(model.parameters(), config, builder::<f32>(&state, &Device::Cpu)).await?;
    let gradient = Tensor::from_slice(&[1f32], &[1, 1])?;
    muon.step_with(async |_| Ok(Some(gradient.clone()))).await?;
    let loaded = VarStore::from_safetensors(&model.to_safetensors().await?, Device::Cpu, LoadMode::Inference).await?;
    let loaded_state =
        VarStore::from_safetensors(&state.to_safetensors().await?, Device::Cpu, LoadMode::Inference).await?;
    let mut resumed = Muon::new(loaded.parameters(), config, builder::<f32>(&loaded_state, &Device::Cpu)).await?;
    muon.step_with(async |_| Ok(Some(gradient.clone()))).await?;
    resumed.step_with(async |_| Ok(Some(gradient.clone()))).await?;
    assert_eq!(model.to_safetensors().await?, loaded.to_safetensors().await?);
    assert_eq!(state.to_safetensors().await?, loaded_state.to_safetensors().await?);
    Ok(())
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP images and a device"]
async fn hip_working_precision_muon() -> Result<()> {
    let path = std::env::var_os("CLUMSY_KERNEL_IMAGES").expect("explicit image directory");
    native(Device::hip_with_images(
        0,
        clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?,
    )?)
    .await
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
        ("nn", &clumsy_kernels::NN),
        ("reduce", &clumsy_kernels::REDUCE),
    ] {
        match &device {
            #[cfg(feature = "cuda")]
            Device::Cuda(owner) => owner.inspect_image(module, |source, bytes| {
                println!("MUON_IMAGE family={family} source={source:?} sha256={}", hash(bytes))
            })?,
            #[cfg(feature = "hip")]
            Device::Hip(owner) => owner.inspect_image(module, |bytes| {
                println!("MUON_IMAGE family={family} source=Hip sha256={}", hash(bytes))
            })?,
            _ => {}
        }
    }
    trajectory::<f32>(&device).await?;
    trajectory::<f64>(&device).await?;
    device.synchronize().await
}
