use anyhow::ensure;
use clumsy_tensor::autograd::{
    ConstantOutputs,
    jvp,
    jvp_graph,
    vjp,
    vjp_graph,
};
use clumsy_tensor::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    Result,
    Tensor,
};
use safetensors::{
    Dtype,
    SafeTensors,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    name: String,
    shape: [usize; 4],
    size: [usize; 2],
    strided: bool,
    reference_device: String,
    cuda_limitation: Option<String>,
}
#[derive(Deserialize)]
struct Reference {
    tensor_file: String,
    cases: Vec<Case>,
}
async fn load(tensors: &SafeTensors<'_>, key: &str, device: &Device) -> Result<Tensor> {
    let tensor = tensors.tensor(key)?;
    let dtype = match tensor.dtype() {
        Dtype::U8 => DType::U8,
        Dtype::F32 => DType::F32,
        Dtype::F64 => DType::F64,
        _ => anyhow::bail!("unexpected reference dtype"),
    };
    from_le_bytes(tensor.data(), dtype, tensor.shape(), device).await
}
async fn compare(actual: &Tensor, expected: &Tensor, label: &str) -> Result<()> {
    ensure!(
        actual.layout().dims().eq(expected.layout().dims()),
        "{label}: shape mismatch"
    );
    if actual.dtype() == DType::U8 {
        ensure!(
            to_le_bytes(actual).await? == to_le_bytes(expected).await?,
            "{label}: integer mismatch"
        );
        return Ok(());
    }
    let tolerance = if actual.dtype() == DType::F64 { 4e-11 } else { 3e-5 };
    let a = actual
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?;
    let b = expected.to_device(&Device::Cpu).await?.to_dtype(DType::F64).await?;
    for (i, (&a, &b)) in a.as_slice::<f64>()?.iter().zip(b.as_slice::<f64>()?.iter()).enumerate() {
        ensure!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance + tolerance * b.abs(),
            "{label}[{i}]: {a} != {b}"
        );
    }
    Ok(())
}
async fn reference(device: Device, backend: &str) -> Result<()> {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/bicubic");
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(directory.join(format!("reference-{backend}.json")))?)?;
    let bytes = std::fs::read(directory.join(&reference.tensor_file))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    for case in reference.cases {
        let mut source = load(&tensors, &format!("{}.source", case.name), &device).await?;
        if case.strided {
            source = source.narrow(2, 1, case.shape[2])?.narrow(3, 2, case.shape[3])?;
        }
        if source.dtype() != DType::U8 {
            source = source.with_grad()?;
        }
        let before = to_le_bytes(&source).await?;
        let output = spatial::resize_bicubic2d_aa(&source, case.size).await?;
        assert!(!output.shares_storage(&source));
        let expected = load(&tensors, &format!("{}.output", case.name), &Device::Cpu).await?;
        compare(&output, &expected, &case.name).await?;
        if source.dtype() != DType::U8 {
            let seed = load(&tensors, &format!("{}.seed", case.name), &device)
                .await?
                .with_grad()?;
            let gradient = vjp_graph(&[(&output, &seed)], &[&source], ConstantOutputs::Reject).await?;
            compare(
                &gradient[0],
                &load(&tensors, &format!("{}.gradient", case.name), &Device::Cpu).await?,
                &format!("{}.gradient", case.name),
            )
            .await?;
            let tangent = if source.dtype() == DType::F32 {
                source.detach().mul_scalar(0.375f32).await?
            } else {
                source.detach().mul_scalar(0.375f64).await?
            }
            .with_grad()?;
            let forward = spatial::resize_bicubic2d_aa(&tangent, case.size).await?;
            let direct = jvp(&[&output], &[&source], &[&tangent], ConstantOutputs::Reject).await?;
            compare(&direct[0], &forward, "direct JVP").await?;
            let recorded = jvp_graph(&[&output], &[&source], &[&tangent], ConstantOutputs::Reject).await?;
            compare(&recorded[0], &forward, "recorded JVP").await?;
            let reverse = vjp(&[(&recorded[0], &seed)], &[&tangent], ConstantOutputs::Reject).await?;
            compare(&reverse[0], &gradient[0], "VJP through recorded JVP").await?;
            let retained = vjp(&[(&gradient[0], &tangent)], &[&seed], ConstantOutputs::Reject).await?;
            compare(&retained[0], &forward, "adjoint of adjoint").await?;
        }
        assert_eq!(to_le_bytes(&source).await?, before);
        println!("BICUBIC_PASS {backend} {} oracle={}", case.name, case.reference_device);
        if let Some(limitation) = case.cuda_limitation {
            println!("BICUBIC_REFERENCE_LIMIT {}: {limitation}", case.name);
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "run tests/bicubic_reference.py tests/fixtures/generated/bicubic first"]
async fn cpu_reference() -> Result<()> {
    reference(Device::Cpu, "cpu").await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA references and current native conv image"]
async fn cuda_reference() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected CUDA");
    reference(device, "cuda").await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires CPU references and current native HIP images"]
async fn hip_against_cpu_reference() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected HIP");
    reference(device, "cpu").await
}

#[clumsy_compute_macros::test]
async fn recorded_adjoint_uses_the_transposed_rows_for_a_new_tangent() -> Result<()> {
    fn dot(a: &Tensor, b: &Tensor) -> Result<f64> {
        let a = a.as_slice::<f64>()?;
        let b = b.as_slice::<f64>()?;
        assert_eq!(a.len(), b.len());
        Ok(a.iter().zip(b.iter()).map(|(a, b)| a * b).sum())
    }

    // Matching just one endpoint is not enough to share the two axis filters.
    for (w, ow) in [(3, 2), (3, 5), (5, 2)] {
        let x = Tensor::from_vec((0..3 * w).map(|i| i as f64 - 4.).collect(), &[1, 1, 3, w])?;
        let expected = spatial::resize_bicubic2d_aa(&x, [2, ow]).await?;
        let x = x.with_grad()?;
        let y = spatial::resize_bicubic2d_aa(&x, [2, ow]).await?;
        compare(&y, &expected, "recorded forward").await?;

        let seed = creation::full(0f64, &[1, 1, 2, ow], &Device::Cpu).await?.with_grad()?;
        let adjoint = vjp_graph(&[(&y, &seed)], &[&x], ConstantOutputs::Reject).await?;
        let tangent = Tensor::from_vec((0..2 * ow).map(|i| 3. - i as f64).collect(), &[1, 1, 2, ow])?;
        let applied = jvp(&[&adjoint[0]], &[&seed], &[&tangent], ConstantOutputs::Reject).await?;
        let lhs = dot(&x, &applied[0])?;
        let rhs = dot(&expected, &tangent)?;
        assert!((lhs - rhs).abs() < 1e-12, "width {w} -> {ow}: {lhs} != {rhs}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bounds_empty_and_constant_contract() -> Result<()> {
    let source = Tensor::from_vec(vec![7u8; 3 * 7 * 11], &[1, 3, 7, 11])?;
    let output = spatial::resize_bicubic2d_aa(&source, [13, 5]).await?;
    assert_eq!(&*output.as_slice::<u8>()?, &[7u8; 3 * 13 * 5]);
    let source = creation::full(0f32, &[0, 3, 4, 5], &Device::Cpu).await?;
    let output = spatial::resize_bicubic2d_aa(&source, [9, 7]).await?;
    assert!(output.layout().dims().eq([0, 3, 9, 7]));
    let source = creation::full(1f32, &[1, 1, 2, 3], &Device::Cpu).await?.with_grad()?;
    let output = spatial::resize_bicubic2d_aa(&source, [0, 5]).await?;
    let seed = creation::full(0f32, &[1, 1, 0, 5], &Device::Cpu).await?;
    let gradient = vjp(&[(&output, &seed)], &[&source], ConstantOutputs::Reject).await?;
    assert_eq!(&*gradient[0].as_slice::<f32>()?, &[0.; 6]);
    assert!(
        spatial::resize_bicubic2d_aa(&Tensor::from_vec(vec![BF16::from_f32(1.0)], &[1; 4])?, [2, 2])
            .await
            .is_err()
    );
    assert!(spatial::resize_bicubic2d_aa(&source, [usize::MAX, 2]).await.is_err());
    #[cfg(target_pointer_width = "64")]
    {
        let scalar = creation::full(1f64, &[1; 4], &Device::Cpu).await?;
        // Individually valid axes whose F64 output bytes overflow isize.
        assert!(spatial::resize_bicubic2d_aa(&scalar, [1 << 30, 1 << 30]).await.is_err());
        // A broadcast input and valid final byte count can still require an
        // unrepresentable width-pass intermediate; reject before preparing taps.
        let tall = scalar.broadcast_as(&[1, 1, 1 << 31, 1])?;
        assert!(spatial::resize_bicubic2d_aa(&tall, [1, 1 << 29]).await.is_err());
    }
    assert!(
        spatial::resize_bicubic2d_aa(&creation::full(0f32, &[1, 1, 0, 2], &Device::Cpu).await?, [2, 2])
            .await
            .is_err()
    );
    Ok(())
}
