//! Small resident classifier: normalization, replayable dropout and class loss.
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::normalization::layer_norm;
use clumsy_tensor::{
    Device,
    GradStore,
    Result,
    Rng,
    Tensor,
    TensorMut,
    no_grad,
};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let input = Tensor::from_slice_on(
        &[1f32, 2., -1., -1., -2., 1., 2., 1., -1., -2., -1., 1.],
        &[4, 3],
        &device,
    )
    .await?;
    let labels = Tensor::from_slice_on(&[0u32, 1, 0, 1], &[4], &device).await?;
    let mut gamma = TensorMut::from_slice_on(&[1f32; 3], &[3], &device).await?.with_grad()?;
    let mut beta = TensorMut::from_slice_on(&[0f32; 3], &[3], &device).await?.with_grad()?;
    let mut weight = TensorMut::from_slice_on(&[0.1f32, -0.1, 0.2, -0.2, -0.1, 0.1], &[3, 2], &device)
        .await?
        .with_grad()?;
    let evaluate = async |gamma: &Tensor, beta: &Tensor, weight: &Tensor| -> Result<f32> {
        no_grad(async {
            let logits = layer_norm(&input, gamma, beta, 0.03)
                .await?
                .matmul(weight, None)
                .await?;
            Ok(cross_entropy(&logits, &labels, -1, Reduction::Mean)
                .await?
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?[0])
        })
        .await
    };
    let before = evaluate(&gamma, &beta, &weight).await?;
    let rng = Rng::new(42);
    let mut gradients = GradStore::new();
    for _ in 0..24 {
        let normalized = layer_norm(&input, &gamma, &beta, 0.03).await?;
        let (training, _replay) = rng.dropout(&normalized, 0.25).await?;
        let loss = cross_entropy(&training.matmul(&weight, None).await?, &labels, -1, Reduction::Mean).await?;
        gradients.reset();
        loss.backward_into(None, &mut gradients).await?;
        no_grad(async {
            for parameter in [&mut gamma, &mut beta, &mut weight] {
                let update = gradients
                    .get(parameter)?
                    .expect("trained parameter gradient")
                    .mul_scalar(-0.1f32)
                    .await?;
                parameter.add_assign(&update).await?;
            }
            Ok::<_, clumsy_tensor::Error>(())
        })
        .await?;
    }
    let after = evaluate(&gamma, &beta, &weight).await?;
    anyhow::ensure!(
        before.is_finite() && after.is_finite() && after < before,
        "classification loss did not decrease"
    );
    println!(
        "Evaluation loss: {before:.6} -> {after:.6}; dropout streams: {}",
        rng.position()
    );
    Ok(())
}
