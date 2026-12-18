#![cfg(feature = "cuda")]
use clumsy_nn::builtin;
use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;

fn specification() -> Result<ModelSpec> {
    let nodes = vec![
        GraphNode {
            name: "scale".into(),
            module: builtin::Mul::default().spec()?,
            inputs: vec![ValueRef::input(0), ValueRef::state("gain")],
        },
        GraphNode {
            name: "shift".into(),
            module: builtin::uadd(0.5f32)?,
            inputs: vec![ValueRef::node("scale")],
        },
        GraphNode {
            name: "power".into(),
            module: builtin::upowi(2)?,
            inputs: vec![ValueRef::node("shift")],
        },
        GraphNode {
            name: "result".into(),
            module: builtin::Add::default().spec()?,
            inputs: vec![ValueRef::node("power"), ValueRef::input(0)],
        },
    ];
    Ok(ModelSpec::new(
        ModuleSpec::typed::<Graph>(GraphConfig {
            output_names: vec![],
            state: vec![],
            evaluation_only: false,
            inputs: vec![InputSpec::new("x")],
            nodes,
            outputs: vec![ValueRef::node("result")],
        })?,
        DType::F32,
    ))
}
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn native_graph_checkpoint_and_restore_use_the_requested_execution_owner() -> Result<()> {
    let device = Device::cuda(0)?;
    let registry = ModuleRegistry::with_builtins()?;
    let store = VarStore::new();
    let gain = store.insert_parameter("gain", TensorMut::full(3f32, &[], &device).await?)?;
    let model = Model::build(
        specification()?,
        store.clone(),
        device.clone(),
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let bytes = model.to_safetensors().await?;
    let loaded = Model::from_safetensors(&bytes, device.clone(), LoadMode::Inference, &registry).await?;
    let cpu = Model::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference, &registry).await?;
    let mut comparisons = 0;
    for n in [0, 1, 17, 257, 4099] {
        let data: Vec<_> = (0..n).map(|i| (i % 11) as f32 * 0.25).collect();
        let input = Tensor::from_slice_on(&data, &[n], &device).await?;
        let result = loaded.forward(&[input]).await?.remove(0);
        let expected = cpu.forward(&[Tensor::from_slice(&data, &[n])?]).await?.remove(0);
        assert_eq!(to_le_bytes(&result).await?, to_le_bytes(&expected).await?);
        comparisons += n;
    }
    store.get_mutable("gain")?.fill(4f32).await?;
    let input = Tensor::from_slice_on(&[2f32], &[], &device).await?;
    assert_eq!(
        model.forward(std::slice::from_ref(&input)).await?[0]
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [74.25]
    );
    model.restore_safetensors(&bytes).await?;
    assert!(gain.shares_storage(&store.get("gain")?));
    assert_eq!(
        model.forward(std::slice::from_ref(&input)).await?[0]
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [44.25]
    );
    let other = Device::cuda(0)?;
    let wrong = Tensor::from_slice_on(&[2f32], &[], &other).await?;
    assert!(model.forward(&[wrong]).await.is_err());
    assert!(
        Model::from_safetensors(&bytes, device.clone(), LoadMode::Training, &registry)
            .await
            .is_ok()
    );
    device.synchronize().await?;
    other.synchronize().await?;
    println!("MODEL_CUDA_PASS logical_comparisons={comparisons} restore_identity=true owner_mismatch_rejected=true");
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn direct_fill_and_byte_io_preserve_narrow_and_wide_bits_on_cuda() -> Result<()> {
    let device = Device::cuda(0)?;
    for dtype in DType::ALL {
        if matches!(
            dtype,
            DType::FloatExpansion32 { .. }
                | DType::FloatExpansion64 { .. }
                | DType::BigInteger { .. }
                | DType::UBigInteger { .. }
                | DType::BigDecimal { .. }
        ) {
            continue;
        }
        let bytes: Vec<_> = (0..dtype.size_in_bytes() * 17)
            .map(|i| {
                if dtype == DType::F4E2M1FN {
                    (i % 16) as u8
                } else {
                    [0, 0xff, 0x80, 0x7f][i % 4]
                }
            })
            .collect();
        let value = TensorMut::from_le_bytes(&bytes, dtype, &[17], &device).await?;
        assert_eq!(to_le_bytes(&value).await?, bytes);
    }
    let value = TensorMut::full(-0f64, &[17], &device).await?;
    assert!(
        value
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f64>()?
            .iter()
            .all(|v| v.to_bits() == (-0f64).to_bits())
    );
    device.synchronize().await?;
    Ok(())
}
