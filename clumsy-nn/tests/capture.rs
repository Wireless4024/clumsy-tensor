use clumsy_compute::ops::{
    UAdd,
    UMul,
    UPowi,
};
use clumsy_nn::{
    capture,
    *,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::reduction;
use std::cell::Cell;
#[path = "support/panic.rs"]
mod panic;

async fn forward(x: &Tensor, gain: &Tensor) -> Result<Tensor> {
    capture::scope("block", async {
        x.mul(gain)
            .await?
            .apply(UAdd(0.5f32))
            .await?
            .apply(UPowi(2))
            .await?
            .add(x)
            .await
    })
    .await
}
async fn state() -> Result<VarStore> {
    let store = VarStore::new();
    store.insert_parameter("gain", TensorMut::full(3f32, &[], &Device::Cpu).await?)?;
    store.alias("tied", "gain")?;
    Ok(store)
}
#[clumsy_compute_macros::test]
async fn ambient_forward_captures_untracked_ops_and_packages_later_weights() -> Result<()> {
    let store = state().await?;
    store.insert_parameter("unused", TensorMut::from_slice(&[1f32], &[])?)?;
    let gain = store.get("gain")?;
    let x = Tensor::from_slice(&[2f32], &[])?;
    let calls = Cell::new(0);
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        calls.set(calls.get() + 1);
        let y = forward(&x, &gain).await?;
        capture::output("prediction", &y)?;
        Ok(y)
    })
    .await?;
    assert_eq!(calls.get(), 1);
    assert_eq!(captured.output.as_slice::<f32>()?, [44.25]);
    assert!(!capture::is_active());
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    assert_eq!(graph.nodes.len(), 4);
    assert_eq!(graph.state.len(), 1);
    assert_eq!(graph.state[0].name, "gain");
    assert!(graph.nodes.iter().all(|node| node.name.starts_with("block/")));
    assert_eq!(graph.output_names, ["prediction"]);
    // JSON has references, not a snapshot of the gain. Update after exporting it.
    let json = captured.spec.to_json()?;
    store.get_mutable("gain")?.fill(4f32).await?;
    let spec = ModelSpec::from_json(&json)?;
    let path = std::env::temp_dir().join(format!("clumsy-capture-later-{}.safetensors", std::process::id()));
    struct Remove(std::path::PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _remove = Remove(path.clone());
    // No capture session, registry, factory or forward is required to package values.
    spec.save_with_state(&store, &path).await?;
    let registry = ModuleRegistry::with_builtins()?;
    let loaded = Model::load(&path, Device::Cpu, LoadMode::Inference, &registry).await?;
    assert_eq!(&loaded.signature().inputs[0], "x");
    assert_eq!(&loaded.signature().outputs[0], "prediction");
    assert_eq!(
        loaded.forward(std::slice::from_ref(&x)).await?[0].as_slice::<f32>()?,
        [74.25]
    );
    assert!(loaded.store().get("gain")?.shares_storage(&loaded.store().get("tied")?));
    assert!(loaded.forward_t(std::slice::from_ref(&x), true).await.is_err());
    assert!(loaded.forward(&[Tensor::from_slice(&[2f32; 2], &[2])?]).await.is_err());
    assert!(loaded.forward(&[Tensor::from_slice(&[2f64], &[])?]).await.is_err());
    assert_eq!(captured.output.as_slice::<f32>()?, [44.25]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn captures_integer_values_views_and_recycled_headers_without_autograd() -> Result<()> {
    let x = Tensor::from_slice(&[1u32, 2, 3, 4], &[2, 2])?;
    let captured = capture::with_capture(async {
        capture::input("values", &x)?;
        let mut y = x.permute(&[1, 0])?.copy().await?.reshape(&[4])?;
        for _ in 0..128 {
            y = y.apply(UAdd(1u32)).await?;
        }
        Ok(y)
    })
    .await?;
    let registry = ModuleRegistry::with_builtins()?;
    let model = Model::build(
        captured.spec,
        VarStore::new(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert_eq!(
        model.forward(std::slice::from_ref(&x)).await?[0].as_slice::<u32>()?,
        [129, 131, 130, 132]
    );
    let other = x.permute(&[1, 0])?;
    assert!(
        model.forward(&[other]).await.is_err(),
        "observed layout requirements must be enforced"
    );
    // A value from an earlier session is external state in a later capture.
    let later = capture::with_capture(async { captured.output.apply(UAdd(1u32)).await }).await?;
    assert_eq!(later.unnamed_state().len(), 1);
    let replay = later
        .into_model(VarStore::new(), Device::Cpu, &registry, Rng::new(0))
        .await?;
    assert_eq!(replay.forward(&[]).await?[0].as_slice::<u32>()?, [130, 132, 131, 133]);
    let next = capture::with_capture(async {
        capture::input("new_input", &captured.output)?;
        Ok(captured.output.clone())
    })
    .await?;
    assert_eq!(next.output.as_slice::<u32>()?, [129, 131, 130, 132]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn direct_recipes_round_trip_axes_casts_and_extrema_on_new_values() -> Result<()> {
    async fn run(x: &Tensor) -> Result<[Tensor; 7]> {
        Ok([
            x.softmax(0).await?,
            x.to_dtype(DType::BF16).await?.softmax(1).await?,
            x.to_dtype(DType::F64).await?,
            x.max(1, true).await?,
            x.min(0, true).await?,
            reduction::extreme_index(x, 1, reduction::Extremum::Max, true)?,
            reduction::extreme_index(x, 0, reduction::Extremum::Min, false)?,
        ])
    }
    let x = Tensor::from_slice(&[0f32; 6], &[2, 3])?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        run(&x).await
    })
    .await?;
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    for (kind, config) in [
        ("clumsy.view.softmax", serde_json::json!({})),
        ("clumsy.view.cast", serde_json::json!({"dtype": "BF16"})),
        ("clumsy.view.max_to", serde_json::json!({"dims": [2, 1]})),
        ("clumsy.view.min_to", serde_json::json!({"dims": [1, 3]})),
        ("clumsy.view.argmax", serde_json::json!({"axis": 1, "strict": true})),
        ("clumsy.view.argmin", serde_json::json!({"axis": 0, "strict": false})),
    ] {
        let node = graph.nodes.iter().find(|n| n.module.kind == kind).unwrap();
        assert_eq!(node.module.version, 1);
        assert_eq!(node.module.config, config, "{kind}");
    }
    let model = Model::from_json(
        &captured.spec.to_json()?,
        VarStore::new(),
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        Rng::new(0),
    )
    .await?;
    let other = Tensor::from_slice(&[2f32, 4., 4., -1., 6., 3.], &[2, 3])?;
    let actual = model.forward_single(&other).await?;
    let expected = run(&other).await?;
    assert_eq!(actual.len(), expected.len());
    for (value, direct) in actual.iter().zip(expected) {
        assert_eq!(value.dtype(), direct.dtype());
        assert_eq!(value.shape(), direct.shape());
        assert_eq!(
            to_le_bytes(&value.contiguous().await?).await?,
            to_le_bytes(&direct.contiguous().await?).await?
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn captured_broadcast_and_reductions_replay_without_an_autograd_requirement() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[2, 3])?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        reduction::sum_to_shape(&x, &[2, 1])
            .await?
            .broadcast_as(&[2, 3])?
            .sum(.., false)
            .await
    })
    .await?;
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    assert_eq!(
        graph
            .nodes
            .iter()
            .map(|node| node.module.kind.as_str())
            .collect::<Vec<_>>(),
        ["clumsy.view.sum_to", "clumsy.view.broadcast", "clumsy.view.sum_to"]
    );
    let registry = ModuleRegistry::with_builtins()?;
    let model = Model::build(
        captured.spec,
        VarStore::new(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let replay = Model::from_safetensors(
        &model.to_safetensors().await?,
        Device::Cpu,
        LoadMode::Inference,
        &registry,
    )
    .await?;
    assert_eq!(replay.forward_single(&x).await?.remove(0).as_slice::<f32>()?, [63.]);
    let other = Tensor::from_slice(&[2f32; 6], &[2, 3])?;
    assert_eq!(replay.forward_single(&other).await?.remove(0).as_slice::<f32>()?, [36.]);
    assert!(
        capture::with_capture(async {
            capture::input("x", &x)?;
            let _ = creation::ones_like(&x).await;
            Ok(x.clone())
        })
        .await
        .is_err(),
        "scalar construction has no capture producer and cannot be silently omitted"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn captured_gradients_match_direct_and_preserve_detach_and_no_grad() -> Result<()> {
    let store = VarStore::for_training()?;
    let gain = store.insert_parameter("gain", TensorMut::full(3f32, &[], &Device::Cpu).await?)?;
    let x = Tensor::from_slice(&[2f32], &[])?.with_grad()?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        forward(&x, &gain).await
    })
    .await?;
    let eager_grad = backward(&captured.output, None, BackwardMode::Detached).await?;
    let loaded = Model::build(
        captured.spec,
        store,
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let y = loaded.forward(std::slice::from_ref(&x)).await?.remove(0);
    let gradient = backward(&y, None, BackwardMode::Detached).await?;
    for (value, expected) in [(&x, 40.), (&gain, 26.)] {
        assert_eq!(eager_grad.get(value).unwrap().unwrap().as_slice::<f32>()?, [expected]);
        assert_eq!(gradient.get(value).unwrap().unwrap().as_slice::<f32>()?, [expected]);
    }
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        let a = x.apply(UMul(3f32)).await?;
        let b = clumsy_tensor::no_grad(async { x.apply(UMul(4f32)).await }).await?;
        let c = x.detach().apply(UMul(5f32)).await?;
        a.add(&b).await?.add(&c).await
    })
    .await?;
    assert_eq!(
        backward(&captured.output, None, BackwardMode::Detached)
            .await?
            .get(&x)
            .unwrap()
            .unwrap()
            .as_slice::<f32>()?,
        [3.]
    );
    let loaded = Model::build(
        captured.spec,
        VarStore::new(),
        Device::Cpu,
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let y = loaded.forward(std::slice::from_ref(&x)).await?.remove(0);
    assert_eq!(y.as_slice::<f32>()?, [24.]);
    assert_eq!(
        backward(&y, None, BackwardMode::Detached)
            .await?
            .get(&x)
            .unwrap()
            .unwrap()
            .as_slice::<f32>()?,
        [3.]
    );
    assert!(
        capture::with_capture(async {
            capture::input("x", &x)?;
            let _ = backward(&x, None, BackwardMode::Detached).await;
            Ok(x.clone())
        })
        .await
        .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn lazy_hooks_do_no_description_work_outside_capture() -> Result<()> {
    let called = Cell::new(0);
    let value = capture::if_capture(|| {
        called.set(called.get() + 1);
        Ok(7)
    })?;
    assert_eq!(value, None);
    assert_eq!(called.get(), 0);
    let x = Tensor::from_slice(&[2f32], &[])?;
    let result = capture::with_capture(async {
        capture::input("x", &x)?;
        assert_eq!(
            capture::if_capture(|| {
                called.set(called.get() + 1);
                Ok(7)
            })?,
            Some(7)
        );
        Ok(x.clone())
    })
    .await?;
    assert_eq!(called.get(), 1);
    assert_eq!(result.output.as_slice::<f32>()?, [2.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn explicit_no_grad_regions_survive_exports_with_or_without_autograd() -> Result<()> {
    let x = Tensor::from_slice(&[2f32], &[])?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        let quiet =
            clumsy_tensor::no_grad(async { clumsy_tensor::no_grad(async { x.apply(UMul(3f32)).await }).await }).await?;
        quiet.add(&x).await
    })
    .await?;
    assert_eq!(captured.output.as_slice::<f32>()?, [8.]);
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config)?;
    assert_eq!(graph.nodes[0].module.kind, "clumsy.control.no_grad");
    assert_eq!(graph.nodes[0].module.config["kind"], "clumsy.math.umul");
    assert_eq!(
        graph.nodes[1].module.kind, "clumsy.math.add",
        "nested guards restore their previous mode"
    );
    let outside = clumsy_tensor::no_grad(async {
        capture::with_capture(async {
            capture::input("x", &x)?;
            x.apply(UMul(3f32)).await
        })
        .await
    })
    .await?;
    let graph: GraphConfig = serde_json::from_value(outside.spec.root.config)?;
    assert_eq!(graph.nodes[0].module.kind, "clumsy.control.no_grad");
    assert!(
        panic::catch(clumsy_tensor::no_grad(async { panic!("restore gradient mode") }))
            .await
            .is_err()
    );
    let clean = capture::with_capture(async {
        capture::input("x", &x)?;
        x.apply(UMul(3f32)).await
    })
    .await?;
    let graph: GraphConfig = serde_json::from_value(clean.spec.root.config)?;
    assert_eq!(graph.nodes[0].module.kind, "clumsy.math.umul");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn caught_unsupported_access_and_effects_still_invalidate_export() -> Result<()> {
    let mut value = TensorMut::from_slice(&[2f32], &[])?;
    let x = value.to_tensor();
    for action in 0..7 {
        let captured = capture::with_capture(async {
            capture::input("x", &x)?;
            match action {
                0 => {
                    let _ = x.as_slice::<f32>();
                }
                1 => {
                    let _ = x.get::<f32>(&[]);
                }
                2 => {
                    let _ = to_le_bytes(&x).await;
                }
                3 => {
                    let _ = value.fill(9f32).await;
                }
                4 => {
                    let _ = value.set(&x).await;
                }
                5 => {
                    let _ = x.apply(|v: f32| v + 1.).await;
                }
                _ => {
                    let _ = capture::if_capture(|| {
                        let _ = x.as_slice::<f32>();
                        Ok(())
                    });
                }
            }
            Ok(x.clone())
        })
        .await;
        assert!(captured.is_err(), "action {action} must poison capture");
        assert!(!capture::is_active());
        assert_eq!(x.as_slice::<f32>()?, [2.]);
    }
    assert!(
        capture::with_capture(async {
            capture::input("x", &x)?;
            let unknown = Tensor::from_slice(&[3f32], &[])?;
            let _ = x.add(&unknown).await;
            Ok(x.clone())
        })
        .await
        .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn stack_scopes_restore_after_errors_panics_and_reject_nested_sessions() -> Result<()> {
    let x = Tensor::from_slice(&[2f32], &[])?;
    let panic = panic::catch(async {
        capture::with_capture::<Tensor>(async {
            capture::input("x", &x)?;
            capture::scope("outer", capture::scope("inner", async { panic!("test unwind") })).await
        })
        .await
    })
    .await;
    assert!(panic.is_err());
    assert!(!capture::is_active());
    assert!(
        capture::with_capture(async {
            capture::input("x", &x)?;
            let _ = panic::catch(capture::scope::<Tensor>("inner", async { panic!("caught") })).await;
            Ok(x.clone())
        })
        .await
        .is_err()
    );
    assert!(
        capture::with_capture(async {
            capture::input("x", &x)?;
            let _ = capture::with_capture(async { Ok(x.clone()) }).await;
            Ok(x.clone())
        })
        .await
        .is_err()
    );
    assert!(
        capture::with_capture(async {
            capture::input("x", &x)?;
            let _ = panic::catch(async { x.apply(|_: f32| -> f32 { panic!("numeric callback") }).await }).await;
            Ok(x.clone())
        })
        .await
        .is_err(),
        "a caught numerical panic must not hide an unrecorded branch"
    );
    let clean = capture::with_capture(async {
        capture::input("x", &x)?;
        let a = capture::scope("first", async { x.apply(UAdd(1f32)).await }).await?;
        capture::scope("second", async { a.apply(UMul(2f32)).await }).await
    })
    .await?;
    let graph: GraphConfig = serde_json::from_value(clean.spec.root.config)?;
    assert_eq!(graph.nodes[0].name, "first/n0");
    assert_eq!(graph.nodes[1].name, "second/n1");
    assert_eq!(clean.output.as_slice::<f32>()?, [6.]);
    Ok(())
}

struct Ones;
impl Module for Ones {
    type Output = Vec<Tensor>;
    fn signature(&self) -> Signature {
        Signature::named(&["input"], &["ones"])
    }
    async fn forward_into(&self, x: &[Tensor], outputs: &mut Vec<Tensor>, _: bool) -> Result<()> {
        outputs.push(creation::ones_like(&x[0]).await?);
        Ok(())
    }
}
impl SerializableModule for Ones {
    type Config = builtin::Empty;
    const KEY: &'static str = "test.capture.ones";
    fn config(&self) -> &Self::Config {
        &builtin::Empty {}
    }
    async fn load(_: Self::Config, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> {
        Ok(Self)
    }
}
#[clumsy_compute_macros::test]
async fn opaque_ones_like_construction_replays_as_a_registered_node() -> Result<()> {
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Ones>()?;
    let spec = ModuleSpec::typed::<Ones>(builtin::Empty {})?;
    let module = registry
        .load(&spec, VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu))
        .await?;
    let x = Tensor::from_slice(&[2f32, 3.], &[2])?;
    let x = x.with_grad()?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        capture::opaque(&spec, &module, std::slice::from_ref(&x), false).await
    })
    .await?;
    assert!(!captured.output[0].requires_grad());
    assert!(!captured.output[0].shares_storage(&x));
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    assert_eq!(graph.nodes.len(), 1);
    assert_eq!(graph.nodes[0].module.kind, Ones::KEY);
    let model = Model::build(
        captured.spec,
        VarStore::new(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let loaded = Model::from_safetensors(
        &model.to_safetensors().await?,
        Device::Cpu,
        LoadMode::Inference,
        &registry,
    )
    .await?;
    let other = Tensor::from_slice(&[f32::NAN, f32::INFINITY], &[2])?;
    let output = loaded.forward_single(&other).await?.remove(0);
    assert!(!output.shares_storage(&other));
    assert_eq!(output.storage().len(), 1);
    assert_eq!(output.copy().await?.as_slice::<f32>()?, [1., 1.]);
    Ok(())
}

struct Pair;
impl Module for Pair {
    type Output = Vec<Tensor>;
    fn signature(&self) -> Signature {
        Signature::named(&["lhs", "rhs"], &["identity", "sum"])
    }
    async fn forward_into(&self, x: &[Tensor], outputs: &mut Vec<Tensor>, _: bool) -> Result<()> {
        outputs.push(x[0].clone());
        outputs.push(x[0].add(&x[1]).await?);
        Ok(())
    }
}
impl SerializableModule for Pair {
    type Config = builtin::Empty;
    const KEY: &'static str = "test.capture.pair";
    fn config(&self) -> &Self::Config {
        &builtin::Empty {}
    }
    async fn load(_: Self::Config, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> {
        Ok(Self)
    }
}
#[clumsy_compute_macros::test]
async fn opaque_named_outputs_suppress_internals_without_overwriting_input_provenance() -> Result<()> {
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Pair>()?;
    let spec = ModuleSpec::typed::<Pair>(builtin::Empty {})?;
    let module = registry
        .load(&spec, VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu))
        .await?;
    let x = Tensor::from_slice(&[2f32], &[])?;
    let z = Tensor::from_slice(&[3f32], &[])?;
    let x = x.with_grad()?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        capture::input("z", &z)?;
        let pair = capture::opaque(&spec, &module, &[x.clone(), z.clone()], false).await?;
        let doubled = pair[0].add(&x).await?;
        capture::output("doubled", &doubled)?;
        capture::output("sum", &pair[1])?;
        Ok((doubled, pair[1].clone()))
    })
    .await?;
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    assert_eq!(graph.nodes.len(), 2);
    assert_eq!(graph.nodes[0].module.kind, Pair::KEY);
    let loaded = Model::build(
        captured.spec,
        VarStore::new(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let values = loaded.forward(&[x.clone(), z]).await?;
    assert_eq!(values[0].as_slice::<f32>()?, [4.]);
    assert_eq!(values[1].as_slice::<f32>()?, [5.]);
    assert_eq!(&loaded.signature().outputs[0], "doubled");
    {
        assert_eq!(
            backward(&captured.output.0, None, BackwardMode::Detached)
                .await?
                .get(&x)
                .unwrap()
                .unwrap()
                .as_slice::<f32>()?,
            [2.]
        );
        assert_eq!(
            backward(&values[0], None, BackwardMode::Detached)
                .await?
                .get(&x)
                .unwrap()
                .unwrap()
                .as_slice::<f32>()?,
            [2.]
        );
    }
    Ok(())
}

thread_local! { static CONFIG_CALLS:Cell<usize>=const{Cell::new(0)}; }
#[derive(Clone, Copy)]
struct Counted;
impl clumsy_compute::ops::UnaryOp<f32> for Counted {
    type Output = f32;
    fn scalar(&self, x: f32) -> f32 {
        x + 1.
    }
}
impl clumsy_compute::ops::Operation for Counted {
    const KEY: &'static str = "test.capture.counted";
    const INPUTS: &'static [&'static str] = &["input"];
}
impl clumsy_compute::ops::OperationConfig for Counted {
    type Config = builtin::Empty;
    type Error = core::convert::Infallible;
    fn config(&self) -> Self::Config {
        CONFIG_CALLS.with(|n| n.set(n.get() + 1));
        builtin::Empty {}
    }
    fn from_config(_: Self::Config) -> std::result::Result<Self, Self::Error> {
        Ok(Self)
    }
}
#[clumsy_compute_macros::test]
async fn ordinary_forward_does_not_call_operation_config_until_a_session_is_active() -> Result<()> {
    CONFIG_CALLS.with(|n| n.set(0));
    let x = Tensor::from_slice(&[2f32], &[])?;
    for _ in 0..100 {
        drop(x.apply(Counted).await?);
    }
    assert_eq!(CONFIG_CALLS.with(Cell::get), 0);
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        x.apply(Counted).await
    })
    .await?;
    assert_eq!(CONFIG_CALLS.with(Cell::get), 1);
    assert_eq!(captured.output.as_slice::<f32>()?, [3.]);
    Ok(())
}

struct Choose;
impl Module for Choose {
    type Output = Vec<Tensor>;
    fn signature(&self) -> Signature {
        Signature::named(&["input"], &["scaled"])
    }
    async fn forward_into(&self, x: &[Tensor], out: &mut Vec<Tensor>, _: bool) -> Result<()> {
        let scale = if x[0].as_slice::<f32>()?[0] >= 0. { 2f32 } else { 3f32 };
        out.push(x[0].apply(UMul(scale)).await?);
        Ok(())
    }
}
impl SerializableModule for Choose {
    type Config = builtin::Empty;
    const KEY: &'static str = "test.capture.choose";
    fn config(&self) -> &Self::Config {
        &builtin::Empty {}
    }
    async fn load(_: Self::Config, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> {
        Ok(Self)
    }
}
#[clumsy_compute_macros::test]
async fn explicit_opaque_native_boundary_replays_its_real_value_dependent_control_flow() -> Result<()> {
    let x = Tensor::from_slice(&[2f32], &[])?;
    assert!(
        capture::with_capture(async {
            capture::input("input", &x)?;
            Choose.forward_single(&x).await
        })
        .await
        .is_err(),
        "transparent value-dependent branching is rejected"
    );
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Choose>()?;
    let spec = ModuleSpec::typed::<Choose>(builtin::Empty {})?;
    let module = registry
        .load(&spec, VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu))
        .await?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        capture::opaque(&spec, &module, std::slice::from_ref(&x), false).await
    })
    .await?;
    let loaded = Model::build(
        captured.spec,
        VarStore::new(),
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert_eq!(
        loaded.forward(&[Tensor::from_slice(&[-2f32], &[])?]).await?[0].as_slice::<f32>()?,
        [-6.]
    );
    Ok(())
}

struct CaptureFile(std::path::PathBuf);
impl CaptureFile {
    fn new(label: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "clumsy-anonymous-capture-{}-{label}.safetensors",
            std::process::id()
        )))
    }
}
impl Drop for CaptureFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[clumsy_compute_macros::test]
async fn packaging_checks_the_same_bound_state_as_graph_construction() -> Result<()> {
    let file = CaptureFile::new("bound-state");
    let store = state().await?;
    let mut input = InputSpec::new("local");
    input.dtype = Some(DType::F32);
    let graph = GraphConfig {
        state: vec![input],
        outputs: vec![ValueRef::state("local")],
        ..Default::default()
    };
    let root = ModuleSpec::typed::<Graph>(graph)?.scoped("block").bind("local", "gain");
    let spec = ModelSpec::new(root, DType::F32);
    spec.save_with_state(&store, &file.0).await?;
    let wrong = VarStore::new();
    wrong.insert_parameter("gain", TensorMut::full(1f64, &[], &Device::Cpu).await?)?;
    assert!(spec.save_with_state(&wrong, &file.0).await.is_err());
    let registry = ModuleRegistry::with_builtins()?;
    let loaded = Model::load(&file.0, Device::Cpu, LoadMode::Inference, &registry).await?;
    assert_eq!(loaded.forward(&[]).await?[0].as_slice::<f32>()?, [3.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn anonymous_constants_snapshot_once_and_preserve_the_source_store() -> Result<()> {
    let store = VarStore::for_training()?;
    let gain = store.insert_parameter(
        "gain",
        TensorMut::from_slice(&[3f32], &[])?.with_grad_dtype(DType::BF16)?,
    )?;
    store.alias("tied", "gain")?;
    store.declare_parameter_policy(
        "gain",
        ParameterPolicy {
            decay: ParameterDecay::Disabled,
            ..Default::default()
        },
    )?;
    store.put_metadata("owner", "source")?;
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
    vb.with_group("source", async |group| {
        group.get_existing("gain").await?;
        Ok(())
    })
    .await?;
    let mut bias_owner = TensorMut::from_slice(&[5f32], &[])?;
    let bias = bias_owner.to_tensor();
    let direct = Tensor::from_slice(&[9f32], &[])?;
    let x = Tensor::from_slice(&[2f32], &[])?;
    let captured = no_grad(capture::with_capture(async {
        capture::input("x", &x)?;
        let shifted = x.add(&bias).await?.add(&bias.clone()).await?;
        Ok((shifted.mul(&gain).await?, direct.clone()))
    }))
    .await?;
    assert_eq!(captured.output.0.as_slice::<f32>()?, [36.]);
    assert_eq!(
        captured
            .unnamed_state()
            .iter()
            .map(|value| value.name.as_str())
            .collect::<Vec<_>>(),
        ["unnamed.0", "unnamed.1"]
    );
    assert!(
        captured
            .unnamed_state()
            .iter()
            .all(|value| !value.tensor.requires_grad())
    );
    assert!(!captured.unnamed_state()[0].tensor.shares_storage(&bias));
    store.get_mutable("gain")?.fill(4f32).await?;
    bias_owner.fill(99f32).await?;
    let original_info = store.info();
    let original_aliases = store.aliases();
    let original_metadata = store.metadata().clone();
    let original_groups = store.residency_groups()?;
    let original_checkpoint = store.to_safetensors().await?;
    let path = CaptureFile::new("snapshot");
    captured.save_with_state(&store, &path.0).await?;
    let registry = ModuleRegistry::with_builtins()?;
    let loaded = Model::load(&path.0, Device::Cpu, LoadMode::Inference, &registry).await?;
    let output = loaded.forward_single(&x).await?;
    assert_eq!(output[0].as_slice::<f32>()?, [48.]);
    assert_eq!(output[1].as_slice::<f32>()?, [9.]);
    assert_eq!(
        loaded
            .store()
            .info()
            .iter()
            .filter(|info| info.role == Role::Constant)
            .count(),
        2
    );
    assert_eq!(loaded.store().info()[0], original_info[0]);
    assert_eq!(loaded.store().aliases(), original_aliases);
    assert_eq!(*loaded.store().metadata(), original_metadata);
    assert!(loaded.store().get("gain")?.shares_storage(&loaded.store().get("tied")?));
    assert!(
        captured
            .unnamed_state()
            .iter()
            .all(|value| { clumsy_tensor::capture::state_name(&value.tensor).is_none() })
    );
    assert!(clumsy_tensor::capture::state_name(&bias).is_none());
    assert!(clumsy_tensor::capture::state_name(&direct).is_none());
    let recaptured = capture::with_capture(async {
        capture::input("x", &x)?;
        Ok((x.add(&bias).await?, direct.clone()))
    })
    .await?;
    assert_eq!(recaptured.unnamed_state().len(), 2);
    assert_eq!(recaptured.unnamed_state()[0].tensor.as_slice::<f32>()?, [99.]);
    let replay = captured
        .into_model(store.clone(), Device::Cpu, &registry, Rng::new(0))
        .await?;
    assert!(replay.store().get("gain")?.shares_storage(&gain));
    assert_eq!(replay.store().info()[0], original_info[0]);
    assert_eq!(replay.parameters().len(), 1);
    replay.store().put_metadata("owner", "replay")?;
    replay
        .store()
        .insert_constant("replay.only", Tensor::from_slice(&[1f32], &[])?)?;
    VarBuilder::from_store(replay.store().clone(), DType::F32, Device::Cpu)
        .with_group("replay", async |group| {
            group.get_existing("gain").await?;
            Ok(())
        })
        .await?;
    assert_eq!(store.info(), original_info);
    assert_eq!(store.aliases(), original_aliases);
    assert_eq!(*store.metadata(), original_metadata);
    assert_eq!(store.residency_groups()?, original_groups);
    assert_eq!(store.to_safetensors().await?, original_checkpoint);
    assert!(!store.contains("replay.only")?);
    store.get_mutable("gain")?.fill(6f32).await?;
    assert_eq!(replay.forward_single(&x).await?[0].as_slice::<f32>()?, [72.]);
    Ok(())
}

struct CapturedGain(Tensor);
impl ModuleImpl for CapturedGain {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, _: bool) -> Result<Tensor> {
        input.mul(&self.0).await
    }
}
impl SerializableModule for CapturedGain {
    type Config = builtin::Empty;
    const KEY: &'static str = "test.capture.gain";
    fn config(&self) -> &Self::Config {
        &builtin::Empty {}
    }
    async fn load(_: Self::Config, _: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        Ok(Self(variables.get_existing("gain").await?))
    }
}

#[clumsy_compute_macros::test]
async fn repeated_anonymous_packaging_avoids_unused_names_and_preserves_opaque_bindings() -> Result<()> {
    let store = VarStore::new();
    store.insert_parameter("unnamed.0", TensorMut::from_slice(&[4f32], &[])?)?;
    store.insert_parameter("unnamed.2", TensorMut::from_slice(&[100f32], &[])?)?;
    store.alias("unnamed.1", "unnamed.0")?;
    let original_info = store.info();
    let original_aliases = store.aliases();
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<CapturedGain>()?;
    let mut module_spec = ModuleSpec::typed::<CapturedGain>(builtin::Empty {})?;
    module_spec.bindings.insert("gain".into(), "unnamed.1".into());
    let module = registry
        .load(
            &module_spec,
            VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu),
        )
        .await?;
    let x = Tensor::from_slice(&[1f32], &[])?;
    let addend = Tensor::from_slice(&[2f32], &[])?;
    let direct = Tensor::from_slice(&[7f32], &[])?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        let shifted = x.add(&addend).await?;
        let output = capture::opaque(&module_spec, &module, &[shifted], false).await?;
        Ok((output[0].clone(), direct.clone()))
    })
    .await?;
    let original_spec = captured.spec.clone();
    assert_eq!(
        captured
            .unnamed_state()
            .iter()
            .map(|value| value.name.as_str())
            .collect::<Vec<_>>(),
        ["unnamed.0", "unnamed.1"]
    );
    let path = CaptureFile::new("collisions");
    captured.save_with_state(&store, &path.0).await?;
    let loaded = Model::load(&path.0, Device::Cpu, LoadMode::Inference, &registry).await?;
    let graph: GraphConfig = serde_json::from_value(loaded.spec().root.config.clone())?;
    assert_eq!(graph.nodes[1].module.bindings, module_spec.bindings);
    assert_eq!(graph.outputs[1], ValueRef::state("unnamed.4"));
    assert_eq!(
        loaded
            .store()
            .info()
            .iter()
            .filter(|info| info.role == Role::Constant)
            .map(|info| info.name.to_string())
            .collect::<Vec<_>>(),
        ["unnamed.3", "unnamed.4"]
    );
    let output = loaded.forward_single(&x).await?;
    assert_eq!(output[0].as_slice::<f32>()?, [12.]);
    assert_eq!(output[1].as_slice::<f32>()?, [7.]);
    let later = VarStore::new();
    later.insert_parameter("gain", TensorMut::from_slice(&[10f32], &[])?)?;
    later.alias("unnamed.1", "gain")?;
    let later_info = later.info();
    captured.save_with_state(&later, &path.0).await?;
    let loaded = Model::load(&path.0, Device::Cpu, LoadMode::Inference, &registry).await?;
    let graph: GraphConfig = serde_json::from_value(loaded.spec().root.config.clone())?;
    assert_eq!(graph.nodes[1].module.bindings, module_spec.bindings);
    assert_eq!(graph.outputs[1], ValueRef::state("unnamed.2"));
    let output = loaded.forward_single(&x).await?;
    assert_eq!(output[0].as_slice::<f32>()?, [30.]);
    assert_eq!(output[1].as_slice::<f32>()?, [7.]);
    assert_eq!(captured.spec, original_spec);
    assert!(
        captured
            .unnamed_state()
            .iter()
            .all(|value| { clumsy_tensor::capture::state_name(&value.tensor).is_none() })
    );
    assert_eq!(store.info(), original_info);
    assert_eq!(store.aliases(), original_aliases);
    assert_eq!(later.info(), later_info);
    assert!(
        captured
            .into_model(VarStore::new(), Device::Cpu, &registry, Rng::new(0))
            .await
            .is_err(),
        "an anonymous constant cannot fill a missing explicit module binding"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn anonymous_strided_offset_views_roundtrip_as_independent_logical_constants() -> Result<()> {
    let mut owner = TensorMut::from_slice(&[10f32, 1., 20., 2., 30., 3., 40., 4.], &[8])?;
    let store = VarStore::new();
    let source = store.insert_parameter("source", owner.clone())?;
    let external = source.view(clumsy_tensor::DynLayout::strided(&[2, 2], &[4, 2])?, 1)?;
    let x = Tensor::from_slice(&[10f32; 4], &[4])?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        let output = external.permute(&[1, 0])?.copy().await?.reshape(&[4])?.add(&x).await?;
        Ok((output, external.clone()))
    })
    .await?;
    assert_eq!(captured.unnamed_state().len(), 1);
    assert_eq!(captured.unnamed_state()[0].tensor.as_slice::<f32>()?, [1., 2., 3., 4.]);
    assert!(!captured.unnamed_state()[0].tensor.shares_storage(&source));
    let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    assert_eq!(graph.state[0].strides, Some(vec![2, 1]));
    assert_eq!(graph.state[0].offset, Some(0));
    let explicit = capture::with_capture(async {
        capture::state("explicit.view", &external)?;
        Ok(external.clone())
    })
    .await?;
    assert!(explicit.unnamed_state().is_empty());
    let explicit_graph: GraphConfig = serde_json::from_value(explicit.spec.root.config)?;
    assert_eq!(explicit_graph.state[0].strides, Some(vec![4, 2]));
    assert_eq!(explicit_graph.state[0].offset, Some(1));
    owner.fill(99f32).await?;
    let registry = ModuleRegistry::with_builtins()?;
    let replay = captured
        .into_model(store.clone(), Device::Cpu, &registry, Rng::new(0))
        .await?;
    let loaded = Model::from_safetensors(
        &replay.to_safetensors().await?,
        Device::Cpu,
        LoadMode::Inference,
        &registry,
    )
    .await?;
    let output = loaded.forward_single(&x).await?;
    assert_eq!(output[0].as_slice::<f32>()?, [11., 13., 12., 14.]);
    assert_eq!(output[1].as_slice::<f32>()?, [1., 2., 3., 4.]);
    assert_eq!(store.len(), 1);
    assert!(clumsy_tensor::capture::state_name(&external).is_none());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn anonymous_names_cannot_supply_missing_state_inside_opaque_graphs() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    for (scoped, declared) in [(false, false), (true, true)] {
        let store = VarStore::new();
        store.insert_parameter("unnamed.0", TensorMut::from_slice(&[4f32], &[])?)?;
        let original_info = store.info();
        let name = if scoped { "0" } else { "unnamed.0" };
        let inner = ModuleSpec::typed::<Graph>(GraphConfig {
            inputs: vec![],
            nodes: vec![],
            outputs: vec![ValueRef::state(name)],
            output_names: vec!["value".into()],
            state: if declared { vec![InputSpec::new(name)] } else { vec![] },
            evaluation_only: true,
        })?
        .scoped(if scoped { "unnamed" } else { "" });
        let spec = ModuleSpec::typed::<builtin::WithoutGrad>(ModuleSpec::typed::<Graph>(GraphConfig {
            inputs: vec![],
            nodes: vec![GraphNode {
                name: "inner".into(),
                module: inner,
                inputs: vec![],
            }],
            outputs: vec![ValueRef::node("inner")],
            output_names: vec!["value".into()],
            state: vec![],
            evaluation_only: true,
        })?)?;
        let module = registry
            .load(&spec, VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu))
            .await?;
        let external = Tensor::from_slice(&[2f32], &[])?;
        let captured = capture::with_capture(async {
            let output = capture::opaque(&spec, &module, &[], false).await?;
            Ok((external.clone(), output[0].clone()))
        })
        .await?;
        assert_eq!(captured.output.0.as_slice::<f32>()?, [2.]);
        assert_eq!(captured.output.1.as_slice::<f32>()?, [4.]);
        let file = CaptureFile::new("nested-state");
        captured.save_with_state(&store, &file.0).await?;
        let complete = Model::load(&file.0, Device::Cpu, LoadMode::Inference, &registry).await?;
        let output = complete.forward(&[]).await?;
        assert_eq!(output[0].as_slice::<f32>()?, [2.]);
        assert_eq!(output[1].as_slice::<f32>()?, [4.]);
        let graph: GraphConfig = serde_json::from_value(complete.spec().root.config.clone())?;
        assert_eq!(graph.nodes[0].module, spec);
        assert_eq!(store.info(), original_info);

        let incomplete = VarStore::new();
        captured.save_with_state(&incomplete, &file.0).await?;
        if let Ok(incorrect) = Model::load(&file.0, Device::Cpu, LoadMode::Inference, &registry).await {
            let output = incorrect.forward(&[]).await?;
            panic!(
                "missing explicit state was replaced: {:?}, {:?}",
                output[0].as_slice::<f32>()?,
                output[1].as_slice::<f32>()?
            );
        }
        assert!(
            captured
                .into_model(incomplete, Device::Cpu, &registry, Rng::new(0))
                .await
                .is_err()
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn anonymous_permute_reshape_replays_after_layout_canonicalization() -> Result<()> {
    let device = Device::from_env()?;
    let base = Tensor::from_slice_on(&[1f32, 2., 3., 4.], &[2, 2], &device).await?;
    let external = base.permute(&[1, 0])?;
    let registry = ModuleRegistry::with_builtins()?;
    for explicit_contiguous in [false, true] {
        let captured = capture::with_capture(async {
            let restored = external.permute(&[1, 0])?;
            // This request is a no-op in the observed forward, but the saved
            // constant's canonical layout changes the replayed permutation.
            let restored = if explicit_contiguous {
                restored.contiguous().await?
            } else {
                restored
            };
            restored.reshape(&[4])
        })
        .await?;
        assert_eq!(
            captured.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
            [1., 2., 3., 4.]
        );
        let replay = captured
            .into_model(VarStore::new(), device.clone(), &registry, Rng::new(0))
            .await?;
        assert_eq!(
            replay.forward(&[]).await?[0]
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?,
            [1., 2., 3., 4.]
        );
        let loaded = Model::from_safetensors(
            &replay.to_safetensors().await?,
            device.clone(),
            LoadMode::Inference,
            &registry,
        )
        .await?;
        assert_eq!(
            loaded.forward(&[]).await?[0]
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?,
            [1., 2., 3., 4.]
        );
    }
    device.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn anonymous_encoded_constants_preserve_format_bytes_and_decode_dtype() -> Result<()> {
    let mut bytes = 2f32.to_le_bytes().to_vec();
    bytes.resize(16, 0);
    bytes.extend_from_slice(&[0x38, 0x40, 0xb8, 0]);
    let format = clumsy_compute::encoding::QuantizedFormat::ScaledF8E4M3FN;
    let external = clumsy_tensor::quantized::from_encoded_format(format, &bytes, &Device::Cpu)
        .await?
        .reshape(&[2, 2])?
        .with_dequant_dtype(DType::BF16)?;
    let captured = capture::with_capture(async { Ok(external.clone()) }).await?;
    assert_eq!(captured.unnamed_state().len(), 1);
    assert!(!captured.unnamed_state()[0].tensor.shares_storage(&external));
    let registry = ModuleRegistry::with_builtins()?;
    let replay = captured
        .into_model(VarStore::new(), Device::Cpu, &registry, Rng::new(0))
        .await?;
    let loaded = Model::from_safetensors(
        &replay.to_safetensors().await?,
        Device::Cpu,
        LoadMode::Inference,
        &registry,
    )
    .await?;
    let output = loaded.forward(&[]).await?.remove(0);
    assert_eq!(output.quantization(), Some(format));
    assert_eq!(output.dtype(), DType::BF16);
    assert_eq!(output.layout().dims().collect::<Vec<_>>(), [2, 2]);
    assert_eq!(clumsy_tensor::quantized::encoded_bytes(&output).await?, bytes);
    assert_eq!(loaded.store().info()[0].role, Role::Constant);
    assert!(clumsy_tensor::capture::state_name(&external).is_none());
    Ok(())
}
