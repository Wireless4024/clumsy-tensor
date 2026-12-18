use clumsy_compute::{
    Cast,
    CastImpl,
    F8E4M3FN,
};
use clumsy_nn::{
    Device,
    Linear,
    LinearConfig,
    LoadMode,
    Model,
    ModelSpec,
    Module,
    ModuleRegistry,
    ModuleSpec,
    Rng,
    Tensor,
    TensorMut,
    VarBuilder,
    VarStore,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    BF16,
    F16,
    TensorElement,
};
async fn typed<X: TensorElement + CastImpl<f32> + std::fmt::Debug>(device: &Device)
where
    f32: CastImpl<X>,
{
    let weight = clumsy_tensor::quantized::with_fp8_scale(
        &Tensor::from_slice_on(&[F8E4M3FN::from_f32(8.); 64], &[2, 32], device)
            .await
            .unwrap(),
        0.125,
    )
    .await
    .unwrap()
    .with_dequant_dtype(X::DTYPE)
    .unwrap();
    let store = VarStore::new();
    store.insert_quantized_parameter("proj.weight", weight).unwrap();
    let bias = [1f32.conv::<X>(), 2f32.conv::<X>()];
    store
        .insert_parameter(
            "proj.bias",
            TensorMut::from_slice_on(&bias, &[2], device).await.unwrap(),
        )
        .unwrap();
    let layer = clumsy_nn::linear_b(
        32,
        2,
        true,
        VarBuilder::from_store(store.clone(), X::DTYPE, device.clone()).pp("proj"),
    )
    .await
    .unwrap();
    let input = Tensor::from_slice_on(&[0.25f32.conv::<X>(); 32], &[1, 32], device)
        .await
        .unwrap();
    let expected = layer.forward_single(&input).await.unwrap();
    let values = expected.to_device(&Device::Cpu).await.unwrap();
    assert_eq!(
        values
            .as_slice::<X>()
            .unwrap()
            .iter()
            .map(|x| (*x).conv::<f32>())
            .collect::<Vec<_>>(),
        [9., 10.]
    );
    let registry = ModuleRegistry::with_builtins().unwrap();
    let spec = ModelSpec::new(
        ModuleSpec::typed::<Linear>(LinearConfig {
            in_features: 32,
            out_features: 2,
            bias: true,
            activation: Default::default(),
        })
        .unwrap()
        .scoped("proj"),
        X::DTYPE,
    );
    let model = Model::build(spec, store, device.clone(), &registry, Rng::new(0))
        .await
        .unwrap();
    let bytes = model.to_safetensors().await.unwrap();
    drop(model);
    drop(layer);
    let model = Model::from_safetensors(&bytes, device.clone(), LoadMode::Inference, &registry)
        .await
        .unwrap();
    assert_eq!(model.store().get("proj.weight").unwrap().dtype(), X::DTYPE);
    assert_eq!(
        to_le_bytes(&model.forward_single(&input).await.unwrap()[0])
            .await
            .unwrap(),
        to_le_bytes(&expected).await.unwrap()
    );
}
async fn run(device: &Device) {
    typed::<F16>(device).await;
    typed::<BF16>(device).await;
}
#[clumsy_compute_macros::test]
async fn cpu_narrow_linear() {
    run(&Device::Cpu).await;
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and current NN image"]
async fn cuda_narrow_linear() {
    run(&Device::cuda(0).unwrap()).await;
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and current NN image"]
async fn hip_narrow_linear() {
    run(&Device::hip(0).unwrap()).await;
}
