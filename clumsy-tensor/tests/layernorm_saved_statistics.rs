//! Affine identities expose derivative statistics that differ from forward.
use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Tensor,
    autograd::{
        ConstantOutputs,
        jvp,
        jvp_graph,
        vjp,
        vjp_graph,
    },
    operation::normalization::layer_norm,
};

async fn offset(values: &[f32], shape: &[usize], origin: usize, device: &Device) -> Result<Tensor> {
    let mut storage = vec![-99f32; origin];
    storage.extend_from_slice(values);
    Tensor::from_slice_on(&storage, &[storage.len()], device)
        .await?
        .view(DynLayout::contiguous(shape)?, origin)
}

async fn values(value: &Tensor) -> Result<Vec<f32>> {
    Ok(value.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}

fn close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= atol.max(rtol * expected.abs()),
            "element {i}: {actual} != {expected}"
        );
    }
}

const ORIGINS: &[[usize; 3]] = &[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]];

async fn check(device: Device, offsets: &[[usize; 3]]) -> Result<()> {
    for (rows, cols) in [(1, 2048), (3, 513)] {
        for origins in offsets {
            let input = (0..rows * cols)
                .map(|i| {
                    let row = i / cols;
                    4096. + row as f32 * 16. + (((i % cols + row * 3) % 8) as f32 - 3.5) * 0.25
                })
                .collect::<Vec<_>>();
            let x = offset(&input, &[rows, cols], origins[0], &device).await?.with_grad()?;
            let w = offset(&vec![1.; cols], &[cols], origins[1], &device)
                .await?
                .with_grad()?;
            let b = offset(&vec![0.; cols], &[cols], origins[2], &device)
                .await?
                .with_grad()?;
            let seed = Tensor::from_slice_on(&vec![1f32; rows * cols], &[rows, cols], &device).await?;
            let direction = Tensor::from_slice_on(&vec![1f32; cols], &[cols], &device).await?;
            let y = layer_norm(&x, &w, &b, 1e-5).await?;
            let output = values(&y).await?;
            let expected = (0..cols)
                .map(|col| (0..rows).map(|row| output[row * cols + col]).sum::<f32>())
                .collect::<Vec<_>>();
            let direct = vjp(&[(&y, &seed)], &[&x, &w, &b], ConstantOutputs::Reject).await?;
            let graph = vjp_graph(&[(&y, &seed)], &[&x, &w, &b], ConstantOutputs::Reject).await?;
            for gradient in [&direct[1], &graph[1]] {
                let actual = values(gradient).await?;
                if rows == 1 {
                    assert_eq!(actual, output, "{device:?} origins={origins:?}");
                } else {
                    close(&actual, &expected, 1e-6, 1e-5);
                }
            }
            for tangent in [
                jvp(&[&y], &[&w], &[&direction], ConstantOutputs::Reject).await?,
                jvp_graph(&[&y], &[&w], &[&direction], ConstantOutputs::Reject).await?,
            ] {
                assert_eq!(values(&tangent[0]).await?, output, "{device:?} origins={origins:?}");
            }
            // d/dx sum(dw) equals d/dx sum(y) at unit affine weights. Detached
            // saved statistics would give a nonzero constant gradient instead.
            let mixed = vjp(&[(&graph[1], &direction)], &[&x], ConstantOutputs::Reject).await?;
            // The existing F32 higher-order normalization gate allows 5e-5
            // for cancellation in analytic derivatives. Affine identities above
            // remain exact for a single row and for every weight-only tangent.
            close(&values(&mixed[0]).await?, &values(&direct[0]).await?, 5e-5, 5e-5);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_layernorm_saved_statistics() -> Result<()> {
    check(Device::Cpu, ORIGINS).await
}

#[cfg(feature = "wgpu")]
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_layernorm_saved_statistics() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(&device, Device::Dynamic(value) if value.erased().backend().name() == "wgpu"));
    clumsy_tensor::transfer::set_auto_transfer(false);
    // One aligned vector dispatch and one two-pass dispatch with a scalar tail.
    check(device, &[[0, 0, 0]]).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current CUDA reduction and arithmetic artifacts"]
async fn cuda_layernorm_saved_statistics() -> Result<()> {
    check(Device::cuda(0)?, ORIGINS).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current HIP reduction and arithmetic artifacts"]
async fn hip_layernorm_saved_statistics() -> Result<()> {
    check(Device::hip(0)?, ORIGINS).await
}
