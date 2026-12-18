//! Existing affine training, with activations and parameters on selected owners.
//! Run `-- cpu cpu`, `-- cuda hip`, or another compiled CPU/CUDA/HIP pair.
use clumsy_tensor::{
    Device,
    GradStore,
    Result,
    Tensor,
    TensorMut,
    transfer,
};

fn owner(name: &str) -> Result<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        #[cfg(feature = "hip")]
        "hip" => Device::hip(0),
        _ => anyhow::bail!("unknown or disabled owner {name}; use cpu, cuda or hip with the corresponding feature"),
    }
}
#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let compute = owner(args.first().map_or("cpu", String::as_str))?;
    let parameters = owner(args.get(1).map_or("cpu", String::as_str))?;
    let x = Tensor::from_slice(&[1f32, 2., 2., 1., 1., -1., -1., 1.], &[4, 2])?
        .to_device(&compute)
        .await?;
    let truth = Tensor::from_slice(&[0.25f32, 3.25, 3.25, -2.75], &[4, 1])?
        .to_device(&compute)
        .await?;
    let mut weight = TensorMut::from_slice_on(&[0f32; 2], &[2, 1], &parameters)
        .await?
        .with_grad()?;
    let mut bias = TensorMut::from_slice(&[0f32], &[])?.with_grad()?;
    let mut gradients = GradStore::new();
    let mut first = 0f32;
    let mut last = 0f32;
    for step in 0..100 {
        gradients.reset();
        transfer::set_auto_transfer(true);
        let prediction = x.matmul(&weight, None).await?.add(&bias).await?;
        transfer::set_auto_transfer(false); // Existing graph edges need no permission.
        let loss = prediction.sub(&truth).await?.sqr().await?.mean(.., false).await?;
        last = loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
        if step == 0 {
            first = last;
        }
        loss.backward_into(None, &mut gradients).await?;
        let dw = gradients.get(&weight)?.expect("weight gradient");
        let db = gradients.get(&bias)?.expect("bias gradient");
        assert!(dw.device().same_device(&parameters.as_ref()));
        assert!(db.device().same_device(&Device::Cpu.as_ref()));
        clumsy_tensor::no_grad(async {
            weight.set(&weight.sub(&dw.mul_scalar(0.04f32).await?).await?).await?;
            bias.set(&bias.sub(&db.mul_scalar(0.04f32).await?).await?).await?;
            Ok::<_, clumsy_tensor::Error>(())
        })
        .await?;
    }
    assert!(
        last.is_finite() && last < first * 0.03,
        "training did not converge: {first} -> {last}"
    );
    println!("MIXED_TRAINING_PASS compute={compute:?} parameters={parameters:?} bias=CPU loss={first:.6}->{last:.6}");
    Ok(())
}
