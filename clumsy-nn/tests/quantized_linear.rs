#[cfg(feature = "ggml")]
use clumsy_compute::encoding::Q8_0;
use clumsy_compute::encoding::ScaledF8E4M3FN;
use clumsy_nn::{
    DType,
    Device,
    Fp8Scale,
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
    linear_b,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn bf16_strided_linear_uses_encoded_weights() -> clumsy_nn::Result<()> {
    use clumsy_compute::{
        BF16,
        F16,
    };
    let blocks = [
        Q8_0 {
            scale: F16::from_f32(0.5),
            codes: [1; 32],
        },
        Q8_0 {
            scale: F16::from_f32(0.25),
            codes: [-4; 32],
        },
    ];
    let weight = clumsy_tensor::quantized::from_blocks(&blocks, &Device::Cpu)
        .await?
        .reshape(&[2, 32])?
        .with_dequant_dtype(DType::BF16)?;
    let store = VarStore::new();
    store.insert_quantized_parameter("weight", weight)?;
    let layer = linear_b(32, 2, false, VarBuilder::from_store(store, DType::BF16, Device::Cpu)).await?;
    let input = Tensor::from_slice(&[BF16::from_f32(0.25); 32], &[1, 32])?.broadcast_as(&[2, 32])?;
    let out = layer.forward_single(&input).await?;
    assert!(out.layout().dims().eq([2, 2]));
    assert_eq!(out.as_slice::<BF16>()?, [4., -8., 4., -8.].map(BF16::from_f32));
    Ok(())
}

async fn run(device: Device) {
    let values: Vec<_> = (0..3 * 64)
        .map(|i| if i % 32 == 0 { 127. } else { (i % 31) as f32 - 15. })
        .collect();
    let source = Tensor::from_slice(&values, &[3, 64]).unwrap();
    // Exactly representable activation scales keep byte equality with the dense oracle.
    #[cfg(feature = "ggml")]
    let (encoded, byte_len, activation) = (
        clumsy_tensor::quantized::quantize::<Q8_0>(&source).await.unwrap(),
        204,
        127f32,
    );
    #[cfg(not(feature = "ggml"))]
    let (encoded, byte_len, activation) = (
        clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&source, Fp8Scale::Value(1.))
            .await
            .unwrap(),
        16 + 3 * 64,
        7f32,
    );
    drop(source);
    let format = encoded.quantization().unwrap();
    let codes = clumsy_tensor::quantized::encoded_bytes(&encoded).await.unwrap();
    assert_eq!(codes.len(), byte_len);
    drop(encoded);
    let quant = clumsy_tensor::quantized::from_encoded_format(format, &codes, &device)
        .await
        .unwrap()
        .reshape(&[3, 64])
        .unwrap();
    let reference = clumsy_tensor::quantized::dequantize::<f32>(&quant).await.unwrap();
    let store = VarStore::new();
    store.insert_quantized_parameter("proj.weight", quant).unwrap();
    store
        .insert_parameter(
            "proj.bias",
            TensorMut::from_slice_on(&[1f32, 2., 3.], &[3], &device).await.unwrap(),
        )
        .unwrap();
    store.alias("tied.weight", "proj.weight").unwrap();
    assert!(
        store
            .get("tied.weight")
            .unwrap()
            .shares_storage(&store.get("proj.weight").unwrap())
    );
    assert_eq!(
        store.parameters().len(),
        1,
        "only the dense bias is a mutable optimizer parameter"
    );
    assert!(store.get_mutable("proj.weight").is_err());
    let layer = linear_b(
        64,
        3,
        true,
        VarBuilder::from_store(store.clone(), DType::F32, device.clone()).pp("proj"),
    )
    .await
    .unwrap();
    assert!(layer.weight().quantization().is_some());
    // The second row leaves just the bias, where SiLU differs from identity.
    let mut inputs = [0f32; 2 * 64];
    inputs[..64].fill(activation);
    let x = Tensor::from_slice_on(&inputs, &[2, 64], &device).await.unwrap();
    let expected = x
        .matmul(&reference.permute(&[1, 0]).unwrap(), None)
        .await
        .unwrap()
        .add(&store.get("proj.bias").unwrap())
        .await
        .unwrap();
    let output = layer.forward_single(&x).await.unwrap();
    let activated = layer.clone().with_activation(clumsy_nn::Activation::Silu);
    assert_eq!(
        to_le_bytes(&activated.forward_single(&x).await.unwrap()).await.unwrap(),
        to_le_bytes(&expected.silu().await.unwrap()).await.unwrap()
    );
    let scoped = clumsy_nn::amp::autocast_bf16(layer.forward_single(&x)).await.unwrap();
    assert_eq!(scoped.dtype(), x.dtype());
    assert_eq!(to_le_bytes(&scoped).await.unwrap(), to_le_bytes(&output).await.unwrap());
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&store.get("proj.weight").unwrap())
            .await
            .unwrap(),
        codes
    );
    assert_eq!(
        to_le_bytes(&output).await.unwrap(),
        to_le_bytes(&expected).await.unwrap()
    );
    let one = Tensor::from_slice_on(&[activation; 64], &[64], &device).await.unwrap();
    assert_eq!(
        layer
            .forward_single(&one)
            .await
            .unwrap()
            .layout()
            .dims()
            .collect::<Vec<_>>(),
        [3]
    );
    let bytes = store.to_safetensors().await.unwrap();
    let physical = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let weight = physical.tensor("proj.weight").unwrap();
    assert_eq!(weight.dtype(), safetensors::Dtype::U8);
    assert_eq!(weight.shape(), [byte_len]);
    assert_eq!(weight.data(), codes);
    let restored = VarStore::from_safetensors(&bytes, device.clone(), LoadMode::Inference)
        .await
        .unwrap();
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&restored.get("proj.weight").unwrap())
            .await
            .unwrap(),
        codes
    );
    assert!(
        restored
            .get("tied.weight")
            .unwrap()
            .shares_storage(&restored.get("proj.weight").unwrap())
    );
    assert!(
        VarStore::from_safetensors(&bytes, device.clone(), LoadMode::Training)
            .await
            .is_err()
    );
    restored.restore_safetensors(&bytes).await.unwrap();
    let registry = ModuleRegistry::with_builtins().unwrap();
    let spec = ModelSpec::new(
        ModuleSpec::typed::<Linear>(LinearConfig {
            in_features: 64,
            out_features: 3,
            bias: true,
            activation: Default::default(),
        })
        .unwrap()
        .scoped("proj"),
        DType::F32,
    );
    let model = Model::build(spec, restored, device.clone(), &registry, Rng::new(0))
        .await
        .unwrap();
    let archive = model.to_safetensors().await.unwrap();
    drop(model);
    drop(layer);
    drop(store);
    let reloaded = Model::from_safetensors(&archive, device, LoadMode::Inference, &registry)
        .await
        .unwrap();
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&reloaded.store().get("proj.weight").unwrap())
            .await
            .unwrap(),
        codes
    );
    assert_eq!(
        to_le_bytes(&reloaded.forward_single(&x).await.unwrap()[0])
            .await
            .unwrap(),
        to_le_bytes(&expected).await.unwrap()
    );
}
#[clumsy_compute_macros::test]
async fn encoded_linear_cpu_roundtrip() {
    run(Device::Cpu).await;
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and the current NN artifact"]
async fn encoded_linear_cuda_roundtrip() {
    run(clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images().unwrap()).await;
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and the current NN artifact"]
async fn encoded_linear_hip_roundtrip() {
    run(Device::hip(0).unwrap()).await;
}

#[clumsy_compute_macros::test]
async fn encoded_metadata_cannot_relabel_dense_bytes() {
    let store = VarStore::new();
    store
        .insert_quantized_parameter(
            "weight",
            clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
                &Tensor::from_slice(&[1f32; 32], &[1, 32]).unwrap(),
                Fp8Scale::Value(1.),
            )
            .await
            .unwrap(),
        )
        .unwrap();
    let original = store.to_safetensors().await.unwrap();
    let n = u64::from_le_bytes(original[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&original[8..8 + n]).unwrap();
    let key = clumsy_nn::STATE_METADATA_KEY;
    let manifest: serde_json::Value = serde_json::from_str(header["__metadata__"][key].as_str().unwrap()).unwrap();
    for (field, value) in [
        ("encoding", serde_json::json!("unknown.codec.v9")),
        ("dtype", serde_json::json!("u8")),
        ("shape", serde_json::json!([1, 64])),
    ] {
        let mut manifest = manifest.clone();
        manifest["state"][0][field] = value;
        header["__metadata__"][key] = serde_json::Value::String(serde_json::to_string(&manifest).unwrap());
        let h = serde_json::to_vec(&header).unwrap();
        let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
        bytes.extend(h);
        bytes.extend_from_slice(&original[8 + n..]);
        assert!(
            VarStore::from_safetensors(&bytes, Device::Cpu, LoadMode::Inference)
                .await
                .is_err()
        );
    }
}

async fn tracked_linear(device: Device) {
    for dtype in [DType::BF16, DType::F32] {
        let weight = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
            &Tensor::from_slice_on(&[0.25f32; 64], &[2, 32], &device).await.unwrap(),
            Fp8Scale::Value(1.),
        )
        .await
        .unwrap()
        .with_grad_dtype(dtype)
        .unwrap();
        let before = clumsy_tensor::quantized::encoded_bytes(&weight).await.unwrap();
        assert!(
            VarStore::new()
                .insert_quantized_parameter("weight", weight.clone())
                .is_err()
        );
        let store = VarStore::for_training().unwrap();
        store.insert_quantized_parameter("proj.weight", weight.clone()).unwrap();
        let bias = store
            .insert_parameter(
                "proj.bias",
                TensorMut::from_slice_on(&[0f32; 2], &[2], &device).await.unwrap(),
            )
            .unwrap();
        store.alias("tied.weight", "proj.weight").unwrap();
        assert_eq!(store.get("tied.weight").unwrap().id(), weight.id());
        assert_eq!(store.parameters().len(), 1);
        assert!(store.get_mutable("proj.weight").is_err());
        let frozen = clumsy_tensor::quantized::from_encoded::<ScaledF8E4M3FN>(&before, &device)
            .await
            .unwrap()
            .reshape(&[2, 32])
            .unwrap();
        store.insert_quantized_parameter("frozen", frozen).unwrap();
        assert!(!store.get("frozen").unwrap().requires_grad());
        let layer = linear_b(
            32,
            2,
            true,
            VarBuilder::from_store(store.clone(), DType::F32, device.clone()).pp("proj"),
        )
        .await
        .unwrap();
        let x = Tensor::from_slice_on(&[0.5f32; 96], &[3, 32], &device).await.unwrap();
        let gradients = backward(&layer.forward_single(&x).await.unwrap(), None, BackwardMode::Detached)
            .await
            .unwrap();
        let dw = gradients.get(&weight).unwrap().unwrap();
        assert_eq!(dw.dtype(), dtype);
        assert_eq!(dw.storage().num_bytes(), 64 * dtype.size_in_bytes());
        assert_eq!(
            dw.to_device(&Device::Cpu)
                .await
                .unwrap()
                .to_dtype(DType::F32)
                .await
                .unwrap()
                .as_slice::<f32>()
                .unwrap(),
            [1.5; 64]
        );
        assert_eq!(
            gradients
                .get(&bias)
                .unwrap()
                .unwrap()
                .to_device(&Device::Cpu)
                .await
                .unwrap()
                .as_slice::<f32>()
                .unwrap(),
            [3.; 2]
        );
        assert_eq!(clumsy_tensor::quantized::encoded_bytes(&weight).await.unwrap(), before);
    }
}
#[clumsy_compute_macros::test]
async fn encoded_linear_cpu_logical_weight_gradient() {
    tracked_linear(Device::Cpu).await;
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and current NN/DATA/UNARY/BINARY artifacts"]
async fn encoded_linear_cuda_logical_weight_gradient() {
    tracked_linear(Device::cuda(0).unwrap()).await;
}
