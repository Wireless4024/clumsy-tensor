use clumsy_nn::*;
use clumsy_tensor::GradStore;
use clumsy_tensor::bytes::to_le_bytes;

fn config() -> LinearConfig {
    LinearConfig {
        in_features: 2,
        out_features: 1,
        bias: true,
        activation: Default::default(),
    }
}
fn optimizer_config() -> AdamWConfig {
    AdamWConfig {
        learning_rate: 0.05,
        weight_decay: 0.,
        ..Default::default()
    }
}
async fn construct(store: &VarStore, vb: VarBuilder) -> Result<(Linear, AdamW)> {
    let layer = linear(2, 1, vb.pp("linear")).await?;
    let optimizer = AdamW::new(store.parameters(), optimizer_config(), vb.pp("optimizer")).await?;
    Ok((layer, optimizer))
}
const INPUTS: [f32; 12] = [1., 0., -1., 0., 0., 1., 0., -1., 1., 1., -1., -1.];
fn data() -> Result<(Tensor, Tensor)> {
    // y = 2*x0 - 3*x1 + 0.5, with independent bias and full-rank design.
    Ok((
        Tensor::from_slice(&INPUTS, &[6, 2])?,
        Tensor::from_slice(&[2.5f32, -1.5, -2.5, 3.5, -0.5, 1.5], &[6, 1])?,
    ))
}
async fn loss(layer: &Linear, input: &Tensor, target: &Tensor) -> Result<Tensor> {
    let difference = layer
        .forward(std::slice::from_ref(input))
        .await?
        .sub_same_shape(target)
        .await?;
    difference.mul_same_shape(&difference).await?.sum(.., false).await
}
async fn run(layer: &Linear, optimizer: &mut AdamW, gradients: &mut GradStore, steps: usize) -> Result<()> {
    let (input, target) = data()?;
    for _ in 0..steps {
        gradients.reset();
        let objective = loss(layer, &input, &target).await?;
        gradients.accumulate(&objective, None).await?;
        drop(objective);
        assert_eq!(optimizer.step(gradients).await?, 2);
    }
    Ok(())
}
async fn same(a: &VarStore, b: &VarStore) -> Result<()> {
    assert_eq!(a.info(), b.info());
    assert_eq!(*a.metadata(), *b.metadata());
    for info in a.info() {
        assert_eq!(
            to_le_bytes(&a.get(&info.name)?).await?,
            to_le_bytes(&b.get(&info.name)?).await?
        );
    }
    Ok(())
}

async fn dense_adam(store: &VarStore, vb: &VarBuilder, config: AdamWConfig) -> Result<AdamW> {
    AdamW::new_with_options(
        store.parameters(),
        config,
        StepSchedules::default(),
        AdamWOptions {
            moments: MomentPolicy::Dense,
            ..Default::default()
        },
        vb.pp("optimizer"),
    )
    .await
}

async fn accumulated_linear_step(device: Device) -> Result<()> {
    let store = VarStore::for_training()?;
    let vb = VarBuilder::from_store(store.clone(), DType::F32, device.clone()).with_init(Init::Zeros);
    let layer = linear(2, 1, vb.pp("linear")).await?;
    let config = AdamWConfig {
        beta1: 0.5,
        beta2: 0.75,
        epsilon: 0.25,
        ..optimizer_config()
    };
    let mut adam = dense_adam(&store, &vb, config).await?;
    let (input, target) = data()?;
    let input = input.to_device(&device).await?;
    let target = target.to_device(&device).await?;
    let mut gradients = GradStore::new();
    for start in [0, 3] {
        let objective = loss(&layer, &input.narrow(0, start, 3)?, &target.narrow(0, start, 3)?).await?;
        assert!(objective.device().same_device(&device.as_ref()));
        gradients.accumulate(&objective, None).await?;
    }
    assert_eq!(adam.step(&gradients).await?, 2);
    assert_eq!(adam.step_count()?, 1);

    // At zero, dL/dW = -2 Xᵀy and dL/db = -2 sum(y) over both microbatches.
    for (name, expected) in [("linear.weight", &[-4f32, 16.][..]), ("linear.bias", &[-6.][..])] {
        let parameter = store.get(name)?;
        let gradient = gradients.get(&parameter)?.unwrap();
        let (first, second) = adam.moments(name)?;
        for (role, value) in [gradient, first, second, &parameter].into_iter().enumerate() {
            assert!(value.device().same_device(&device.as_ref()));
            let host = value.to_device(&Device::Cpu).await?;
            let actual = host.as_slice::<f32>()?;
            assert_eq!(actual.len(), expected.len());
            for (&x, &g) in actual.iter().zip(expected) {
                let want = [
                    g,
                    0.5 * g,
                    0.25 * g * g,
                    -config.learning_rate * g / (g.abs() + config.epsilon),
                ];
                assert!(
                    (x - want[role]).abs() <= f32::EPSILON,
                    "{name} role {role}: {x} != {}",
                    want[role]
                );
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_accumulated_linear_adamw() -> Result<()> {
    accumulated_linear_step(Device::Cpu).await
}

#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_DEVICE to a WGPU adapter and CLUMSY_AUTO_TRANSFER=0"]
async fn wgpu_accumulated_linear_adamw() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(&device, Device::Dynamic(d) if d.erased().backend().name() == "wgpu"));
    assert!(!clumsy_tensor::transfer::auto_transfer_enabled());
    accumulated_linear_step(device).await
}

async fn classifier_step(device: &Device, batch: usize) -> Result<(f32, VarStore, GradStore, AdamW)> {
    use clumsy_tensor::operation::loss::{
        Reduction,
        cross_entropy,
    };

    let store = VarStore::for_training()?;
    let vb = VarBuilder::from_store(store.clone(), DType::F32, device.clone()).with_init(Init::Zeros);
    let model = seq()
        .add(linear(2, 4, vb.pp("hidden")).await?.with_activation(Activation::Silu))
        .add(linear(4, 3, vb.pp("output")).await?);
    // Distinct rows keep the hidden gradient from cancelling across classes.
    for (name, shape) in [("hidden.weight", [4, 2]), ("output.weight", [3, 4])] {
        let weights: Vec<_> = (0..shape[0] * shape[1])
            .map(|i| ((7 * i % 13) as f32 - 6.) / 8.)
            .collect();
        store
            .set(name, &Tensor::from_slice_on(&weights, &shape, device).await?)
            .await?;
    }
    let mut adam = dense_adam(&store, &vb, optimizer_config()).await?;
    let inputs = Tensor::from_slice_on(&INPUTS, &[6, 2], device).await?;
    let labels = Tensor::from_slice_on(&[0u32, 2, 1, 2, 1, u32::MAX], &[6], device).await?;
    let mut gradients = GradStore::new();
    let mut total = 0.;
    for start in (0..6).step_by(batch) {
        let logits = model.forward_t(&[inputs.narrow(0, start, batch)?], true).await?;
        assert!(logits.device().same_device(&device.as_ref()));
        let loss = cross_entropy(&logits, &labels.narrow(0, start, batch)?, -1, Reduction::Sum).await?;
        assert!(loss.device().same_device(&device.as_ref()));
        gradients.accumulate(&loss, None).await?;
        total += loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
    }
    assert_eq!(adam.step(&gradients).await?, 4);
    assert_eq!(adam.step_count()?, 1);
    Ok((total, store, gradients, adam))
}

async fn accumulated_classifier_step(device: &Device) -> Result<()> {
    // A single CPU batch is independent of how GradStore combines the two backwards.
    let (expected, reference, cpu_grad, cpu_adam) = classifier_step(&Device::Cpu, 6).await?;
    let (loss, store, gradients, adam) = classifier_step(device, 3).await?;
    assert!(
        (loss - expected).abs() <= 1e-6 + 1e-5 * expected.abs(),
        "{loss} vs {expected}"
    );
    eprintln!("F32 classifier sum loss: {loss} vs CPU {expected}");
    for p in &reference.parameters() {
        let name = p.name();
        let cpu = p.variable().tensor();
        let parameter = store.get(name)?;
        let (m, v) = adam.moments(name)?;
        let (cpu_m, cpu_v) = cpu_adam.moments(name)?;
        let gradient = cpu_grad.get(cpu)?.unwrap();
        assert!(gradient.as_slice::<f32>()?.iter().any(|&g| g != 0.), "{name}");
        for (role, actual, expected) in [
            ("gradient", gradients.get(&parameter)?.unwrap(), gradient),
            ("parameter", &parameter, cpu),
            ("first", m, cpu_m),
            ("second", v, cpu_v),
        ] {
            assert!(actual.device().same_device(&device.as_ref()));
            assert_eq!(actual.shape(), expected.shape());
            let host = actual.detach().to_device(&Device::Cpu).await?;
            for (&a, &b) in host.as_slice::<f32>()?.iter().zip(expected.as_slice::<f32>()?.iter()) {
                assert!((a - b).abs() <= 1e-6 * (1. + b.abs()), "{name} {role}: {a} vs {b}");
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_accumulated_classifier_adamw() -> Result<()> {
    accumulated_classifier_step(&Device::Cpu).await
}

#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V, CLUMSY_DEVICE=wgpu and CLUMSY_AUTO_TRANSFER=0"]
async fn wgpu_accumulated_classifier_adamw() -> Result<()> {
    use sha2::{
        Digest,
        Sha256,
    };
    let device = Device::from_env()?;
    let Device::Dynamic(owner) = &device else {
        panic!("select WGPU")
    };
    let owner = owner.erased();
    assert_eq!(owner.backend().name(), "wgpu");
    assert!(!clumsy_tensor::transfer::auto_transfer_enabled());
    eprintln!("WGPU classifier PCI domain: {:x?}", owner.memory_domain());
    for family in ["data", "nn", "binary", "unary", "reduce", "optim"] {
        let module = clumsy_kernels::Module::registered(family);
        let shaders = clumsy_kernels::catalogue::with_variant(&module, owner.backend(), |_, v| {
            v.and_then(clumsy_kernels::Variant::shaders)
        })
        .expect("embedded shaders");
        eprintln!(
            "{family} spirv_sha256={:02x?} wgsl={}",
            &Sha256::digest(shaders.spirv.expect("Vulkan classifier requires SPIR-V"))[..],
            shaders.wgsl.is_some()
        );
    }
    accumulated_classifier_step(&device).await
}

#[clumsy_compute_macros::test]
async fn linear_learns_known_weights_and_combined_checkpoint_continues_bit_exactly() -> Result<()> {
    let store = VarStore::for_training()?;
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu).with_init(Init::Const(0.1f32.into()));
    let (layer, mut adam) = construct(&store, vb).await?;
    let (input, target) = data()?;
    let initial = loss(&layer, &input, &target).await?.as_slice::<f32>()?[0];
    let mut gradients = GradStore::new();
    run(&layer, &mut adam, &mut gradients, 1).await?;
    let gradient_backing = gradients.get(layer.weight().as_tensor()?).unwrap().unwrap().clone();
    let weight_id = layer.weight().as_tensor()?.id();
    let moment = adam.encoded_moments("linear.weight")?.first.clone();
    run(&layer, &mut adam, &mut gradients, 112).await?;
    assert!(
        gradients
            .get(layer.weight().as_tensor()?)
            .unwrap()
            .unwrap()
            .shares_storage(&gradient_backing)
    );
    assert_eq!(adam.step_count()?, 113);
    assert_eq!(store.parameters().len(), 2);
    assert_eq!(store.len(), 10);
    for info in store.info().into_iter().filter(|i| i.role == Role::Buffer) {
        assert!(!store.get(&info.name)?.requires_grad());
    }
    let registry = ModuleRegistry::with_builtins()?;
    let spec = ModelSpec::new(ModuleSpec::typed::<Linear>(config())?.scoped("linear"), DType::F32);
    let model = Model::build(spec, store.clone(), Device::Cpu, &registry, clumsy_nn::Rng::new(0)).await?;
    let checkpoint = model.to_safetensors().await?;
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/adamw-test");
    std::fs::create_dir_all(&directory)?;
    let path = directory.join(format!("linear-{}.safetensors", std::process::id()));
    model.save(&path).await?;
    let loaded = Model::load(&path, Device::Cpu, LoadMode::Training, &registry).await?;
    std::fs::remove_file(&path)?;
    let (loaded_layer, mut resumed) = construct(
        loaded.store(),
        VarBuilder::from_store(loaded.store().clone(), DType::F32, Device::Cpu),
    )
    .await?;
    run(&layer, &mut adam, &mut gradients, 187).await?;
    run(&loaded_layer, &mut resumed, &mut GradStore::new(), 187).await?;
    same(&store, loaded.store()).await?;
    let final_loss = loss(&layer, &input, &target).await?.as_slice::<f32>()?[0];
    assert!(
        final_loss < 1e-6 && final_loss < initial * 1e-6,
        "loss {initial} -> {final_loss}"
    );
    let weight = layer.weight().as_tensor()?.as_slice::<f32>()?;
    assert!((weight[0] - 2.).abs() < 1e-3 && (weight[1] + 3.).abs() < 1e-3);
    drop(weight);
    assert!((layer.bias().unwrap().as_tensor()?.as_slice::<f32>()?[0] - 0.5).abs() < 1e-3);
    // Existing model/optimizer owners must observe both tensor and host restore.
    model.restore_safetensors(&checkpoint).await?;
    assert_eq!(adam.step_count()?, 113);
    assert_eq!(layer.weight().as_tensor()?.id(), weight_id);
    assert!(adam.encoded_moments("linear.weight")?.first.shares_storage(&moment));
    run(&layer, &mut adam, &mut gradients, 187).await?;
    same(&store, loaded.store()).await?;
    println!(
        "ADAMW_LINEAR_PASS initial_loss={initial} final_loss={final_loss} steps=300 split=113 exact_resume=true live_restore=true"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cleared_gradients_are_absent_and_do_not_apply_stale_updates() -> Result<()> {
    let store = VarStore::for_training()?;
    let (layer, mut adam) = construct(&store, VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu)).await?;
    let mut gradients = GradStore::new();
    run(&layer, &mut adam, &mut gradients, 1).await?;
    let snapshot = store.to_safetensors().await?;
    gradients.reset();
    assert_eq!(adam.step(&gradients).await?, 0);
    assert_eq!(store.to_safetensors().await?, snapshot);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn invalid_backward_window_never_reaches_optimizer_state() -> Result<()> {
    use clumsy_compute::ops::{
        UnaryBackward,
        UnaryOp,
    };
    use std::{
        cell::Cell,
        rc::Rc,
    };
    struct Fails {
        calls: Rc<Cell<usize>>,
    }
    impl UnaryOp<f32> for Fails {
        type Output = f32;
        fn scalar(&self, x: f32) -> f32 {
            x * 2.
        }
    }
    impl UnaryBackward<f32> for Fails {
        type InputGrad = f32;
        type OutputGrad = f32;
        fn backward(&self, _: f32, _: f32, g: f32) -> f32 {
            let count = self.calls.get() + 1;
            self.calls.set(count);
            assert!(count != 2, "injected partial gradient failure");
            2. * g
        }
    }
    let model = VarStore::for_training()?;
    let (layer, mut adam) = construct(&model, VarBuilder::from_store(model.clone(), DType::F32, Device::Cpu)).await?;
    let weight = layer.weight().as_tensor()?;
    let root = weight
        .apply(Fails {
            calls: Rc::new(Cell::new(0)),
        })
        .await?;
    let mut gradients = GradStore::new();
    let snapshot = model.to_safetensors().await?;
    let result = {
        use std::future::Future;
        let mut work = std::pin::pin!(async { gradients.accumulate(&root, None).await });
        std::future::poll_fn(|cx| {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work.as_mut().poll(cx))) {
                Ok(poll) => poll.map(Ok),
                Err(error) => std::task::Poll::Ready(Err(error)),
            }
        })
        .await
    };
    assert!(result.is_err());
    assert!(gradients.get(weight).is_err());
    assert!(adam.step(&gradients).await.is_err());
    assert_eq!(model.to_safetensors().await?, snapshot);
    assert_eq!(adam.step_count()?, 0);
    gradients.reset();
    assert_eq!(adam.step(&gradients).await?, 0);
    gradients.accumulate(weight, None).await?;
    assert_eq!(adam.step(&gradients).await?, 1);
    assert_eq!(adam.parameter_update_count("linear.bias")?, 0);
    Ok(())
}
