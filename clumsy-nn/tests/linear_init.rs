use clumsy_nn::*;
use clumsy_runtime::{
    block_on,
    yield_now,
};
use clumsy_tensor::bytes::to_le_bytes;
use std::{
    future::Future,
    pin::pin,
    task::{
        Context,
        Waker,
    },
};

#[path = "support/panic.rs"]
mod panic;

const DEFAULT: Init = Init::KaimingNormal {
    fan: Fan::In,
    gain: std::f64::consts::SQRT_2,
};
const UNIFORM: Init = Init::Uniform { min: 2., max: 3. };

fn builder() -> VarBuilder {
    VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu).with_rng(Rng::new(71))
}

async fn check(init: Init) -> Result<()> {
    let vb = builder();
    let sequence = vb.rng().clone();
    let layer = linear(4, 8, vb).await?;
    let expected_rng = Rng::new(71);
    let weight = init.tensor(&[8, 4], DType::F32, &Device::Cpu, &expected_rng).await?;
    let bias = Init::Uniform { min: -0.5, max: 0.5 }
        .tensor(&[8], DType::F32, &Device::Cpu, &expected_rng)
        .await?;
    assert_eq!(
        to_le_bytes(layer.weight().as_tensor()?).await?,
        to_le_bytes(&weight).await?
    );
    assert_eq!(
        to_le_bytes(layer.bias().unwrap().as_tensor()?).await?,
        to_le_bytes(&bias).await?
    );
    assert_eq!(sequence.position(), expected_rng.position());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn unscoped_default_is_kaiming_normal_in_both_working_types() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let rng = Rng::new(71);
        let layer = linear(
            4,
            8,
            VarBuilder::from_store(VarStore::new(), dtype, Device::Cpu).with_rng(rng.clone()),
        )
        .await?;
        let expected_rng = Rng::new(71);
        let weight = DEFAULT.tensor(&[8, 4], dtype, &Device::Cpu, &expected_rng).await?;
        let bias = Init::Uniform { min: -0.5, max: 0.5 }
            .tensor(&[8], dtype, &Device::Cpu, &expected_rng)
            .await?;
        assert_eq!(
            to_le_bytes(layer.weight().as_tensor()?).await?,
            to_le_bytes(&weight).await?
        );
        assert_eq!(
            to_le_bytes(layer.bias().unwrap().as_tensor()?).await?,
            to_le_bytes(&bias).await?
        );
        assert_eq!(rng.position(), 2);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn layer_recipes_bind_named_parameters_without_changing_the_checkpoint_config() -> Result<()> {
    let config = LinearConfig::new(2, 3).with_activation(Activation::Relu);
    let layer = config
        .clone()
        .builder()
        .with_weight_init(Init::Const(2f32.into()))
        .with_bias_init(Init::Const((-1f32).into()));
    let store = VarStore::for_training()?;
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
    let model = with_linear_init(Init::Zeros, layer.clone().load(vb.clone())).await?;
    assert_eq!(model.config(), &config);
    assert!(model.spec().is_ok());
    assert!(store.get("weight")?.layout().dims().eq([3, 2]));
    let x = Tensor::from_slice(&[1f32, 1., -1., 0.], &[2, 2])?;
    assert_eq!(
        model.forward_single(&x).await?.as_slice::<f32>()?,
        [3., 3., 3., 0., 0., 0.]
    );
    let bias = store
        .parameters()
        .active()
        .find(|p| p.name() == "bias")
        .unwrap()
        .policy();
    assert_eq!(bias.decay, ParameterDecay::Disabled);
    assert_eq!(vb.rng().position(), 0);

    let overridden = layer.load(vb.pp("other").with_init(Init::Zeros)).await?;
    assert_eq!(overridden.weight().as_tensor()?.as_slice::<f32>()?, [0.; 6]);
    assert_eq!(overridden.bias().unwrap().as_tensor()?.as_slice::<f32>()?, [0.; 3]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn matmul_order_uses_logical_fans_and_respects_strict_lookup() -> Result<()> {
    let mut config = LinearConfig::new(4, 8);
    config.bias = false;
    let layer = config.builder().in_matmul_order().with_bias_init(UNIFORM);
    let store = VarStore::new();
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu).with_rng(Rng::new(71));
    let input = layer.clone().load(vb.pp("input")).await?;
    let output = layer
        .clone()
        .load(vb.pp("output").with_init(Init::KaimingUniform {
            fan: Fan::Out,
            gain: 1.,
        }))
        .await?;
    let rng = Rng::new(71);
    let expected_input = DEFAULT.tensor(&[8, 4], DType::F32, &Device::Cpu, &rng).await?;
    let expected_output = Init::KaimingUniform {
        fan: Fan::Out,
        gain: 1.,
    }
    .tensor(&[8, 4], DType::F32, &Device::Cpu, &rng)
    .await?;
    for (model, expected) in [(&input, expected_input), (&output, expected_output)] {
        assert!(model.weight().layout().dims().eq([4, 8]));
        assert_eq!(
            to_le_bytes(model.weight().as_tensor()?).await?,
            to_le_bytes(&expected).await?
        );
        assert!(model.bias().is_none());
        assert!(model.spec().is_err());
    }
    assert_eq!(vb.rng().position(), 2);
    let encoded = vb.pp("encoded").with_fp8_block_training()?;
    assert!(layer.clone().load(encoded).await.is_err());
    let strict = VarBuilder::from_existing(store.clone(), DType::F32, Device::Cpu);
    let reloaded = layer.clone().load(strict.pp("input")).await?;
    assert!(
        reloaded
            .weight()
            .as_tensor()?
            .shares_storage(input.weight().as_tensor()?)
    );
    assert!(layer.load(strict.pp("missing")).await.is_err());
    assert_eq!(store.len(), 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn nested_scopes_restore_enclosing_recipe_then_default() -> Result<()> {
    check(DEFAULT).await?;
    with_linear_init(UNIFORM, async {
        check(UNIFORM).await?;
        with_linear_init(Init::KaimingUniform { fan: Fan::In, gain: 1. }, async {
            check(Init::KaimingUniform { fan: Fan::In, gain: 1. }).await
        })
        .await?;
        check(UNIFORM).await
    })
    .await?;
    check(DEFAULT).await?;
    assert_eq!(Init::default(), Init::Zeros);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn interleaved_scopes_restore_the_caller_after_cancellation() -> Result<()> {
    async fn work(init: Init) -> Result<()> {
        check(init).await?;
        yield_now().await;
        check(init).await
    }
    let mut cancelled = Box::pin(with_linear_init(UNIFORM, work(UNIFORM)));
    let mut survivor = pin!(with_linear_init(Init::Zeros, work(Init::Zeros)));
    let unpolled = with_linear_init(
        Init::Normal { mean: 3., std: 0. },
        work(Init::Normal { mean: 3., std: 0. }),
    );
    check(DEFAULT).await?;
    let mut cx = Context::from_waker(Waker::noop());
    assert!(cancelled.as_mut().poll(&mut cx).is_pending());
    check(DEFAULT).await?;
    assert!(survivor.as_mut().poll(&mut cx).is_pending());
    check(DEFAULT).await?;
    with_linear_init(Init::Const(2f32.into()), async {
        check(Init::Const(2f32.into())).await?;
        drop(unpolled);
        drop(cancelled);
        check(Init::Const(2f32.into())).await
    })
    .await?;
    check(DEFAULT).await?;
    survivor.await?;
    check(DEFAULT).await
}

#[clumsy_compute_macros::test]
async fn errors_and_unwinding_restore_the_enclosing_scope() -> Result<()> {
    with_linear_init(UNIFORM, async {
        let failure = with_linear_init(Init::Normal { mean: 0., std: -1. }, async {
            linear(4, 8, builder()).await?;
            Ok::<_, Error>(())
        })
        .await;
        assert!(failure.is_err());
        check(UNIFORM).await?;
        let panic = panic::catch(with_linear_init(Init::Zeros, async {
            yield_now().await;
            check(Init::Zeros).await.unwrap();
            panic!("intentional initializer-scope unwind");
        }))
        .await
        .unwrap_err();
        assert_eq!(
            panic.downcast_ref::<&str>(),
            Some(&"intentional initializer-scope unwind")
        );
        check(UNIFORM).await
    })
    .await?;
    check(DEFAULT).await
}

#[clumsy_compute_macros::test]
async fn new_threads_start_at_default_and_do_not_change_the_callers_scope() -> Result<()> {
    with_linear_init(UNIFORM, async {
        std::thread::spawn(|| {
            block_on(async {
                check(DEFAULT).await?;
                with_linear_init(Init::Zeros, async { check(Init::Zeros).await }).await?;
                check(DEFAULT).await
            })
        })
        .join()
        .expect("worker failed")?;
        check(UNIFORM).await
    })
    .await
}

#[clumsy_compute_macros::test]
async fn factory_reads_scope_when_executed_and_does_not_change_existing_layers() -> Result<()> {
    let vb = builder();
    let rng = vb.rng().clone();
    let construction = async { linear_b(2, 1, false, vb.pp("inside")).await };
    let scoped = with_linear_init(Init::Const(2f32.into()), construction);
    check(DEFAULT).await?;
    let layer = scoped.await?;
    assert_eq!(rng.position(), 0);
    let input = Tensor::from_slice(&[1f32, 1.], &[2])?;
    assert_eq!(layer.forward_single(&input).await?.as_slice::<f32>()?, [4.]);
    let after = linear_b(2, 1, false, vb.pp("after")).await?;
    let expected = DEFAULT.tensor(&[1, 2], DType::F32, &Device::Cpu, &Rng::new(71)).await?;
    assert_eq!(
        to_le_bytes(after.weight().as_tensor()?).await?,
        to_le_bytes(&expected).await?
    );
    assert_eq!(rng.position(), 1);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn matrix_scope_does_not_override_bias_other_parameters_or_buffers() -> Result<()> {
    with_linear_init(Init::KaimingUniform { fan: Fan::In, gain: 1. }, async {
        check(Init::KaimingUniform { fan: Fan::In, gain: 1. }).await?;
        let vb = builder();
        assert_eq!(
            vb.get(&[3], "scale", Init::Const(2f32.into()).into())
                .await?
                .as_slice::<f32>()?,
            [2.; 3]
        );
        assert_eq!(
            vb.get_buffer_mut(&[3], "moment", Init::Zeros)
                .await?
                .as_slice::<f32>()?,
            [0.; 3]
        );
        assert_eq!(vb.rng().position(), 0);
        Ok(())
    })
    .await
}

#[clumsy_compute_macros::test]
async fn explicit_builder_recipe_wins_and_lookup_never_consumes_scoped_rng() -> Result<()> {
    with_linear_init(
        Init::Normal {
            mean: f64::NAN,
            std: -1.,
        },
        async {
            let store = VarStore::new();
            let rng = Rng::new(9);
            let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu).with_rng(rng.clone());
            let layer = linear(2, 1, vb.clone().with_init(Init::Const(2f32.into()))).await?;
            assert_eq!(layer.weight().as_tensor()?.as_slice::<f32>()?, [2.; 2]);
            assert_eq!(layer.bias().unwrap().as_tensor()?.as_slice::<f32>()?, [2.]);
            assert!(
                linear(2, 1, vb.clone())
                    .await?
                    .weight()
                    .as_tensor()?
                    .shares_storage(layer.weight().as_tensor()?)
            );
            let bindings =
                std::collections::BTreeMap::from([("weight".into(), "weight".into()), ("bias".into(), "bias".into())]);
            assert!(
                linear(2, 1, vb.pp("alias").with_bindings(&bindings)?)
                    .await?
                    .weight()
                    .as_tensor()?
                    .shares_storage(layer.weight().as_tensor()?)
            );
            assert_eq!(rng.position(), 0);
            let loaded =
                VarStore::from_safetensors(&store.to_safetensors().await?, Device::Cpu, LoadMode::Inference).await?;
            let loaded_vb = VarBuilder::from_store(loaded.clone(), DType::F32, Device::Cpu).with_rng(rng.clone());
            linear(2, 1, loaded_vb.clone()).await?;
            assert!(linear(2, 1, loaded_vb.pp("missing")).await.is_err());
            assert_eq!(loaded.len(), 2);
            assert_eq!(rng.position(), 0);
            Ok(())
        },
    )
    .await
}

#[clumsy_compute_macros::test]
async fn native_model_factory_and_checkpoint_loading_share_the_same_scope_contract() -> Result<()> {
    let registry = ModuleRegistry::with_builtins()?;
    let spec = ModelSpec::new(
        ModuleSpec::typed::<Linear>(LinearConfig {
            in_features: 2,
            out_features: 1,
            bias: false,
            activation: Default::default(),
        })?,
        DType::F32,
    );
    let model = with_linear_init(Init::Const(3f32.into()), async {
        Model::from_json(&spec.to_json()?, VarStore::new(), Device::Cpu, &registry, Rng::new(7)).await
    })
    .await?;
    let input = Tensor::from_slice(&[1f32, 1.], &[2])?;
    assert_eq!(model.forward_single(&input).await?[0].as_slice::<f32>()?, [6.]);
    with_linear_init(
        Init::Normal {
            mean: f64::NAN,
            std: -1.,
        },
        async {
            let loaded = Model::from_safetensors(
                &model.to_safetensors().await?,
                Device::Cpu,
                LoadMode::Inference,
                &registry,
            )
            .await?;
            assert_eq!(loaded.forward_single(&input).await?[0].as_slice::<f32>()?, [6.]);
            {
                let captured = capture::with_capture(async { loaded.forward_single(&input).await }).await?;
                assert_eq!(captured.output[0].as_slice::<f32>()?, [6.]);
            }
            Ok(())
        },
    )
    .await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA driver/device; run explicitly with --ignored"]
async fn cuda_factory_resolves_host_scope_and_rounds_at_the_existing_storage_boundary() -> Result<()> {
    let device = Device::cuda(0)?;
    for dtype in [DType::F32, DType::F64] {
        for init in [UNIFORM, Init::KaimingNormal { fan: Fan::In, gain: 1. }] {
            let rng = Rng::new(71);
            let vb = VarBuilder::from_store(VarStore::new(), dtype, device.clone()).with_rng(rng.clone());
            let layer = with_linear_init(init, async { linear(4, 8, vb).await }).await?;
            let expected_rng = Rng::new(71);
            let weight = init.tensor(&[8, 4], dtype, &device, &expected_rng).await?;
            let bias = Init::Uniform { min: -0.5, max: 0.5 }
                .tensor(&[8], dtype, &device, &expected_rng)
                .await?;
            assert_eq!(
                to_le_bytes(layer.weight().as_tensor()?).await?,
                to_le_bytes(&weight).await?
            );
            assert_eq!(
                to_le_bytes(layer.bias().unwrap().as_tensor()?).await?,
                to_le_bytes(&bias).await?
            );
            assert_eq!(rng.position(), expected_rng.position());
        }
    }
    device.synchronize().await?;
    Ok(())
}
