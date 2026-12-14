//! Small executable example, not an optimizer implementation or benchmark.
use clumsy_tensor::{
    GradStore,
    Result,
    Tensor,
    TensorMut,
};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let mut weight = TensorMut::from_slice(&[0f64], &[])?.with_grad()?;
    let readable = weight.to_tensor();
    let snapshot = readable.copy().await?;
    let address = readable.as_slice::<f64>()?.as_ptr();
    let input = Tensor::from_slice(&[2f64], &[])?;
    let target = Tensor::from_slice(&[6f64], &[])?;
    let step = Tensor::from_slice(&[-0.1f64], &[])?;
    let mut gradients = GradStore::new();
    for _ in 0..12 {
        gradients.reset();
        let residual = readable.mul(&input).await?.sub(&target).await?;
        let loss = residual.mul(&residual).await?;
        loss.backward_into(None, &mut gradients).await?;
        let update = gradients
            .get(&readable)?
            .expect("tracked weight gradient")
            .mul(&step)
            .await?;
        // Backward has finished. Do not rerun this old forward after updating its
        // saved parameter values; to_tensor is a live alias, not a snapshot.
        weight.add_assign(&update).await?;
    }
    let learned = readable.get::<f64>(&[])?;
    assert!((learned - 3.).abs() < 1e-7);
    assert_eq!(readable.as_slice::<f64>()?.as_ptr(), address);
    assert_eq!(snapshot.get::<f64>(&[])?, 0.);
    println!("TRAINING_BOOTSTRAP_PASS weight={learned:.9} shared_values=true parameter_allocation_reused=true");
    Ok(())
}
