#[cfg(feature = "ggml")]
use clumsy_compute::encoding::Q8_0;
use clumsy_compute::encoding::ScaledF8E4M3FN;
#[cfg(feature = "ggml")]
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
#[cfg(feature = "ggml")]
use clumsy_tensor::{
    BF16,
    F16,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    QuantizedFormat,
    StorageFormat,
    Tensor,
    TensorMut,
};

fn fp8_fixture(len: usize) -> (Vec<u8>, Vec<f32>) {
    // Wire bytes and corresponding unscaled E4M3FN values, independent of the decoder.
    const VALUES: [(u8, f32); 5] = [(0x38, 1.), (0xc0, -2.), (0x30, 0.5), (0x00, 0.), (0x44, 3.)];
    let scale = 2f32;
    let mut bytes = vec![0; 16];
    bytes[..4].copy_from_slice(&scale.to_le_bytes());
    let mut decoded = Vec::with_capacity(len);
    for &(code, value) in VALUES.iter().cycle().take(len) {
        bytes.push(code);
        decoded.push(scale * value);
    }
    (bytes, decoded)
}

async fn compare(expected: &Tensor, actual: &Tensor) {
    let actual = actual.to_device(&Device::Cpu).await.unwrap();
    assert!(actual.layout().dims().eq(expected.layout().dims()));
    assert_eq!(actual.format(), StorageFormat::Dense(DType::F32));
    let got = actual.as_slice::<f32>().unwrap();
    let want = expected.as_slice::<f32>().unwrap();
    for (got, want) in got.iter().zip(want.iter()) {
        assert!((got - want).abs() <= 2e-4 * want.abs().max(1.), "{got} vs {want}");
    }
}
async fn run(device: &Device) {
    for (n, k, m) in [(3, 32, 1), (5, 64, 7), (17, 96, 19), (0, 32, 2), (3, 0, 2)] {
        let (payload, decoded) = fp8_fixture(n * k);
        let mut unaligned = vec![0u8; payload.len() + 1];
        unaligned[1..].copy_from_slice(&payload);
        let flat = clumsy_tensor::quantized::from_encoded::<ScaledF8E4M3FN>(&unaligned[1..], device)
            .await
            .unwrap();
        assert_eq!(flat.storage().num_bytes(), 16 + n * k);
        assert_eq!(flat.storage().len(), n * k);
        assert_eq!(flat.format(), StorageFormat::Encoded(QuantizedFormat::ScaledF8E4M3FN));
        assert!(flat.layout().dims().eq([n * k]));
        assert!(flat.device().same_device(&device.as_ref()));
        assert_eq!(clumsy_tensor::quantized::encoded_bytes(&flat).await.unwrap(), payload);
        drop(unaligned);
        let q = flat.reshape(&[n, k]).unwrap();
        assert!(q.shares_storage(&flat));
        drop(flat);
        let dense = Tensor::from_vec(decoded, &[n, k]).unwrap();
        let transposed = q.permute(&[1, 0]).unwrap();
        assert!(q.shares_storage(&transposed));
        let dense_t = dense.permute(&[1, 0]).unwrap();
        let values: Vec<_> = (0..2 * m * k).map(|i| ((i % 31) as f32 - 15.) / 4.).collect();
        let x = Tensor::from_slice(&values, &[2, m, k]).unwrap();
        let output = x
            .to_device(device)
            .await
            .unwrap()
            .matmul(&transposed, None)
            .await
            .unwrap();
        compare(&x.matmul(&dense_t, None).await.unwrap(), &output).await;
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&q).await.unwrap(),
            payload,
            "matmul changed codes"
        );
        compare(&dense, &clumsy_tensor::quantized::dequantize::<f32>(&q).await.unwrap()).await;
        if n > 0 && k > 0 {
            let view = DynLayout::strided(&[k - 1, n], &[1, k]).unwrap();
            let qview = q.view(view.clone(), 1).unwrap();
            let dview = dense.view(view, 1).unwrap();
            let x = Tensor::from_slice(&vec![0.25f32; 2 * (k - 1)], &[2, k - 1]).unwrap();
            compare(
                &x.matmul(&dview, None).await.unwrap(),
                &x.to_device(device).await.unwrap().matmul(&qview, None).await.unwrap(),
            )
            .await;
            assert!(clumsy_tensor::quantized::encoded_bytes(&qview).await.is_err());
        }
        assert!(q.add(&q).await.is_err());
        assert!(q.identity().await.is_err());
        assert!(q.copy().await.is_err());
        assert!(to_le_bytes(&q).await.is_err());
        assert!(q.as_slice::<f32>().is_err());
        assert!(q.as_slice::<u8>().is_err());
        assert!(TensorMut::copy(&q).await.is_err());
        assert!(format!("{q:?}").contains("ScaledF8E4M3FN"));
    }
    // Preserve arbitrary batch broadcasting and RHS logical offsets, not byte offsets.
    let (bytes, decoded) = fp8_fixture(2 * 3 * 64);
    let q = clumsy_tensor::quantized::from_encoded::<ScaledF8E4M3FN>(&bytes, device)
        .await
        .unwrap()
        .reshape(&[2, 3, 64])
        .unwrap()
        .permute(&[0, 2, 1])
        .unwrap();
    let dense = Tensor::from_vec(decoded, &[2, 3, 64])
        .unwrap()
        .permute(&[0, 2, 1])
        .unwrap();
    let x = Tensor::from_slice(&vec![0.125f32; 4 * 64], &[1, 4, 64]).unwrap();
    compare(
        &x.matmul(&dense, None).await.unwrap(),
        &x.to_device(device).await.unwrap().matmul(&q, None).await.unwrap(),
    )
    .await;
}
#[clumsy_compute_macros::test]
async fn encoded_cpu_matmul_and_storage() {
    run(&Device::Cpu).await;
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and the current NN artifact"]
async fn encoded_cuda_matmul_and_storage() {
    run(&Device::cuda(0).unwrap()).await;
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and the current NN artifact"]
async fn encoded_hip_matmul_and_storage() {
    run(&Device::hip(0).unwrap()).await;
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn q8_import_and_quantization_are_checked() {
    assert!(
        clumsy_tensor::quantized::from_encoded::<Q8_0>(&[0; 34], &Device::Cpu)
            .await
            .unwrap()
            .reshape(&[1, 31])
            .is_err()
    );
    assert!(
        clumsy_tensor::quantized::from_encoded::<Q8_0>(&[0; 33], &Device::Cpu)
            .await
            .is_err()
    );
    assert!(QuantizedFormat::Q8_0.bytes_for_shape(&[usize::MAX, 32]).is_err());
    let mut bad = [0; 34];
    bad[..2].copy_from_slice(&F16::from_f32(f32::INFINITY).to_bits().to_le_bytes());
    assert!(
        clumsy_tensor::quantized::from_encoded::<Q8_0>(&bad, &Device::Cpu)
            .await
            .is_err()
    );
    let values: Vec<_> = (0..128).map(|i| ((i % 29) as f32 - 14.) / 8.).collect();
    for source in [
        Tensor::from_slice(&values, &[2, 64]).unwrap(),
        Tensor::from_vec(values.iter().map(|x| F16::from_f32(*x)).collect(), &[2, 64]).unwrap(),
        Tensor::from_vec(values.iter().map(|x| BF16::from_f32(*x)).collect(), &[2, 64]).unwrap(),
    ] {
        let q = clumsy_tensor::quantized::quantize::<Q8_0>(&source).await.unwrap();
        drop(source);
        assert_eq!(q.storage().num_bytes(), 136);
        let copy = clumsy_tensor::quantized::quantize::<Q8_0>(&q).await.unwrap();
        assert!(q.shares_storage(&copy));
        let output = clumsy_tensor::quantized::dequantize::<f32>(&q).await.unwrap();
        for (got, want) in output.as_slice::<f32>().unwrap().iter().zip(&values) {
            assert!((got - want).abs() < 0.02);
        }
        assert!(q.view(DynLayout::contiguous(&[1]).unwrap(), 128).is_err());
    }
    assert!(
        clumsy_tensor::quantized::quantize::<Q8_0>(&Tensor::from_slice(&[f32::INFINITY; 32], &[1, 32]).unwrap())
            .await
            .is_err()
    );
}
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
async fn q8_does_not_silently_drop_gradients() {
    let q = clumsy_tensor::quantized::from_blocks(&[Q8_0::default()], &Device::Cpu)
        .await
        .unwrap()
        .reshape(&[1, 32])
        .unwrap();
    let x = Tensor::from_slice(&[1f32; 32], &[1, 32]).unwrap().with_grad().unwrap();
    let gradients = backward(
        &x.matmul(&q.permute(&[1, 0]).unwrap(), None).await.unwrap(),
        None,
        BackwardMode::Detached,
    )
    .await
    .unwrap();
    assert_eq!(gradients.get(&x).unwrap().unwrap().as_slice::<f32>().unwrap(), [0.; 32]);
    assert!(gradients.get(&q).unwrap().is_none());
    assert!(clumsy_tensor::quantized::quantize::<Q8_0>(&x).await.is_err());
}
