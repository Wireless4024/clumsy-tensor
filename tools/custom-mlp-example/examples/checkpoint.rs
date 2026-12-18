//! The same custom MLP, replayed to reconstruct its backward saves.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
};
use custom_mlp_example::{
    Mlp,
    checkpoint,
};

#[clumsy_compute_macros::main]
async fn main() -> Result<()> {
    let backend = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    let device = match backend.as_str() {
        "cpu" => Device::Cpu,
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0)?,
        #[cfg(feature = "hip")]
        "hip" => Device::hip(0)?,
        _ => anyhow::bail!("backend is disabled or unknown"),
    };
    let inputs = [
        Tensor::from_slice_on(&[0.2f64, 0.3, 0.4, 0.1], &[2, 2], &device).await?,
        Tensor::from_slice_on(&[0.1f64, 0.2, 0.3, 0.4, 0.2, 0.1], &[3, 2], &device).await?,
        Tensor::from_slice_on(&[0.1f64; 3], &[3], &device).await?,
        Tensor::from_slice_on(&[0.1f64, 0.2, 0.3, 0.4, 0.3, 0.1], &[2, 3], &device).await?,
        Tensor::from_slice_on(&[0.1f64; 2], &[2], &device).await?,
    ];
    let inputs: [Tensor; 5] = inputs
        .into_iter()
        .map(|x| x.with_grad())
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| anyhow::anyhow!("input arity"))?;
    let original = Mlp::default();
    let calls = original.calls.clone();
    let reference = clumsy_tensor::operation::invoke(original, &inputs).await?;
    let replay_calls = std::rc::Rc::new(custom_mlp_example::Calls::default());
    let output = checkpoint::mlp(&inputs, replay_calls.clone()).await?;
    assert_eq!(to_le_bytes(&reference).await?, to_le_bytes(&output).await?);
    assert_eq!(replay_calls.forward.get(), 1);
    assert_eq!(replay_calls.saved.get(), 0);
    {
        let seed = Tensor::from_slice_on(&[1f64, -2., 3., 0.5], &[2, 2], &device).await?;
        let expected = backward(&reference, Some(&seed), BackwardMode::Detached).await?;
        let actual = backward(&output, Some(&seed), BackwardMode::Detached).await?;
        for input in &inputs {
            assert_eq!(
                to_le_bytes(expected.get(input)?.unwrap()).await?,
                to_le_bytes(actual.get(input)?.unwrap()).await?
            );
        }
        assert_eq!(calls.backward.get(), 1);
        assert_eq!(replay_calls.forward.get(), 2);
        assert_eq!(replay_calls.saved.get(), 1);
        assert_eq!(replay_calls.backward.get(), 1);
    }
    println!(
        "CHECKPOINT_MLP_PASS backend={backend} replayed=true original_VJP_calls={} checkpoint_VJP_calls={}",
        calls.backward.get(),
        replay_calls.backward.get()
    );
    Ok(())
}
