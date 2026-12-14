#![cfg(feature = "cuda")]
use clumsy_compute::ops::{
    UAdd,
    UPowf,
    UPowi,
};
use clumsy_nn::{
    capture,
    *,
};

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn cuda_capture_has_no_host_value_reads_and_replays_with_later_weights() -> Result<()> {
    let device = Device::cuda(0)?;
    let registry = ModuleRegistry::with_builtins()?;
    let store = VarStore::new();
    let gain = store.insert_parameter("gain", TensorMut::full(3f32, &[], &device).await?)?;
    let mut comparisons = 0;
    for n in [0, 1, 17, 257, 4099] {
        store.get_mutable("gain")?.fill(3f32).await?;
        let data: Vec<_> = (0..n).map(|i| (i % 17) as f32 * 0.125).collect();
        let x = Tensor::from_slice_on(&data, &[n], &device).await?;
        let captured = capture::with_capture(async {
            capture::input("x", &x)?;
            capture::variables(&store)?;
            let y = x
                .mul(&gain)
                .await?
                .apply(UAdd(0.5f32))
                .await?
                .apply(UPowi(2))
                .await?
                .add(&x)
                .await?;
            capture::output("prediction", &y)?;
            Ok(y)
        })
        .await?;
        let graph: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
        assert_eq!(graph.nodes.len(), 4);
        let expected: Vec<_> = data
            .iter()
            .map(|&x| {
                let a = 3. * x + 0.5;
                a * a + x
            })
            .collect();
        assert_eq!(
            captured
                .output
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?
                .as_ref(),
            expected
        );
        store.get_mutable("gain")?.fill(4f32).await?;
        let model = Model::build(
            captured.spec,
            store.clone(),
            device.clone(),
            &registry,
            clumsy_nn::Rng::new(0),
        )
        .await?;
        let loaded = Model::from_safetensors(
            &model.to_safetensors().await?,
            device.clone(),
            LoadMode::Inference,
            &registry,
        )
        .await?;
        let y = loaded.forward(&[x]).await?.remove(0);
        let expected: Vec<_> = data
            .iter()
            .map(|&x| {
                let a = 4. * x + 0.5;
                a * a + x
            })
            .collect();
        assert_eq!(y.to_device(&Device::Cpu).await?.as_slice::<f32>()?.as_ref(), expected);
        comparisons += 2 * n;
    }
    let values = [1f32, 4., 9., 16.].map(clumsy_tensor::F16::from_f32);
    let x = Tensor::from_slice_on(&values, &[4], &device).await?;
    let captured = capture::with_capture(async {
        capture::input("base", &x)?;
        x.apply(UPowf(0.5f32)).await
    })
    .await?;
    let model = Model::build(
        captured.spec,
        VarStore::new(),
        device.clone(),
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert_eq!(
        model.forward(&[x]).await?[0]
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<clumsy_tensor::F16>()?
            .iter()
            .map(|x| x.to_f32())
            .collect::<Vec<_>>(),
        [1., 2., 3., 4.]
    );
    comparisons += 4;
    device.synchronize().await?;
    println!("CAPTURE_CUDA_PASS comparisons={comparisons} typed_scalar_capture=true");
    Ok(())
}
