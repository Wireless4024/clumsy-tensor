use clumsy_nn::*;
use clumsy_runtime::block_on;
use std::{
    future::{
        Future,
        poll_fn,
    },
    pin::pin,
    task::{
        Context,
        Poll,
        Waker,
    },
};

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
        layer.weight().as_tensor()?.to_le_bytes().await?,
        weight.to_le_bytes().await?
    );
    assert_eq!(
        layer.bias().unwrap().as_tensor()?.to_le_bytes().await?,
        bias.to_le_bytes().await?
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
            layer.weight().as_tensor()?.to_le_bytes().await?,
            weight.to_le_bytes().await?
        );
        assert_eq!(
            layer.bias().unwrap().as_tensor()?.to_le_bytes().await?,
            bias.to_le_bytes().await?
        );
        assert_eq!(rng.position(), 2);
    }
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
        let mut yielded = false;
        poll_fn(|cx| {
            if yielded {
                return Poll::Ready(());
            }
            yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        })
        .await;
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
    let Poll::Ready(result) = survivor.as_mut().poll(&mut cx) else {
        panic!("initializer scope did not resume");
    };
    result?;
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
        assert!(
            std::panic::catch_unwind(|| {
                let mut panicking = pin!(with_linear_init(Init::Zeros, async {
                    check(Init::Zeros).await.unwrap();
                    panic!("intentional initializer-scope unwind");
                }));
                let _ = panicking.as_mut().poll(&mut Context::from_waker(Waker::noop()));
            })
            .is_err()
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
        after.weight().as_tensor()?.to_le_bytes().await?,
        expected.to_le_bytes().await?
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
            vb.get_with_hints(&[3], "scale", Init::Const(2f32.into()))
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
                layer.weight().as_tensor()?.to_le_bytes().await?,
                weight.to_le_bytes().await?
            );
            assert_eq!(
                layer.bias().unwrap().as_tensor()?.to_le_bytes().await?,
                bias.to_le_bytes().await?
            );
            assert_eq!(rng.position(), expected_rng.position());
        }
    }
    device.synchronize().await?;
    Ok(())
}
