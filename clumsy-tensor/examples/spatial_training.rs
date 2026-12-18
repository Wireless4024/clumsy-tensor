//! Train convolution weights through ELU, bilinear resizing, overlap folding,
//! pooling and class loss. Select CPU/CUDA/HIP with CLUMSY_DEVICE.
use clumsy_compute::ops::UMul;
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::spatial;
use clumsy_tensor::{
    Conv2dConfig,
    Device,
    GradStore,
    Patch2dConfig,
    Pool2dConfig,
    Result,
    Tensor,
    TensorMut,
};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let data = [1f32, 2., -1., -2.]
        .into_iter()
        .flat_map(|v| [v; 9])
        .collect::<Vec<_>>();
    let input = Tensor::from_slice_on(&data, &[4, 1, 3, 3], &device).await?;
    let labels = Tensor::from_slice_on(&[0u32, 0, 1, 1], &[4], &device).await?;
    let mut weight = TensorMut::from_slice_on(&[0.01f32; 8], &[2, 1, 2, 2], &device)
        .await?
        .with_grad()?;
    let patches = Patch2dConfig {
        kernel: [2, 2],
        stride: [1, 1],
        dilation: [1, 1],
        padding: [[0, 0], [0, 0]],
    };
    let loss = async |weight: &Tensor| -> Result<Tensor> {
        let features = spatial::conv2d(&input, weight, Conv2dConfig::default())
            .await?
            .elu(1f32)
            .await?;
        let image = spatial::upsample_bilinear2d(&features, [3, 3], false).await?;
        let columns = spatial::unfold2d(&image, patches).await?;
        let sums = spatial::fold2d(&columns, [3, 3], patches).await?;
        let logits = spatial::avg_pool2d(
            &sums,
            Pool2dConfig {
                kernel: [3, 3],
                stride: [1, 1],
            },
        )
        .await?
        .reshape(&[4, 2])?;
        cross_entropy(&logits, &labels, -1, Reduction::Mean).await
    };
    let number =
        async |t: &Tensor| -> Result<f32> { Ok(t.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0]) };
    let initial = number(&loss(&weight).await?).await?;
    let mut gradients = GradStore::new();
    for _ in 0..30 {
        gradients.reset();
        loss(&weight).await?.backward_into(None, &mut gradients).await?;
        let update = gradients
            .get(&weight)?
            .expect("tracked convolution weight")
            .apply(UMul(-0.05f32))
            .await?;
        weight.add_assign(&update).await?;
    }
    let final_loss = number(&loss(&weight).await?).await?;
    assert!(
        final_loss.is_finite() && final_loss < initial * 0.4,
        "training did not improve: {initial} -> {final_loss}"
    );
    println!("Spatial training loss: {initial:.6} -> {final_loss:.6}");
    Ok(())
}
