use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
    operation,
};
use custom_mlp_example::{
    Mlp,
    reference,
};

fn owner(name: &str) -> Result<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        #[cfg(feature = "hip")]
        "hip" => Device::hip(0),
        _ => anyhow::bail!("unknown/disabled backend {name}; enable cuda or hip explicitly"),
    }
}
fn main() -> Result<()> {
    clumsy_runtime::block_on(run())
}
async fn run() -> Result<()> {
    let backend = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    let device = owner(&backend)?;
    let inputs = [
        Tensor::from_slice_on(&[0.2f64, -0.4, 0.7, 0.1], &[2, 2], &device).await?,
        Tensor::from_slice_on(&[0.3f64, -0.1, 0.5, 0.2], &[2, 2], &device).await?,
        Tensor::from_slice_on(&[0.05f64, -0.02], &[2], &device).await?,
        Tensor::from_slice_on(&[-0.2f64, 0.4, 0.6, -0.3], &[2, 2], &device).await?,
        Tensor::from_slice_on(&[0.1f64, -0.1], &[2], &device).await?,
    ];
    let inputs: [Tensor; 5] = inputs
        .map(|x| x.with_grad())
        .into_iter()
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| anyhow::anyhow!("five inputs"))?;
    let operation = Mlp::default();
    let calls = operation.calls.clone();
    // Preceding operations remain outside the custom boundary.
    let mut prepared = inputs.clone();
    prepared[0] = inputs[0].sqr().await?;
    let output = operation::invoke(operation, &prepared).await?;
    let expected = reference(&prepared).await?;
    let read = async |x: &Tensor| -> Result<Vec<f64>> {
        Ok(x.detach().to_device(&Device::Cpu).await?.as_slice::<f64>()?.to_vec())
    };
    assert_eq!(read(&output).await?, read(&expected).await?);
    {
        let seed = Tensor::from_slice_on(&[1f64, -2., 0.5, 3.], &[2, 2], &device).await?;
        // The caller does not evaluate the VJP manually. A scalar loss reaches it.
        let loss = output.mul(&seed).await?.sum(.., false).await?;
        let reference_loss = expected.mul(&seed).await?.sum(.., false).await?;
        let gradients = backward(&loss, None, BackwardMode::Detached).await?;
        let reference_gradients = backward(&reference_loss, None, BackwardMode::Detached).await?;
        assert_eq!(calls.backward.get(), 1);
        assert_eq!(calls.saved.get(), 1);
        for input in &inputs {
            let actual = gradients.get(input)?.expect("original leaf gradient");
            let expected = reference_gradients.get(input)?.expect("reference leaf gradient");
            assert!(actual.device().same_device(&input.device()));
            for (a, b) in read(actual).await?.into_iter().zip(read(expected).await?) {
                assert!((a - b).abs() <= 2e-11 * (1. + b.abs()));
            }
        }
        println!(
            "MLP_BACKWARD_PASS backend={backend} original_leaf_gradients=5 forward_calls={} vjp_calls={}",
            calls.forward.get(),
            calls.backward.get()
        );
    }
    device.synchronize().await
}
