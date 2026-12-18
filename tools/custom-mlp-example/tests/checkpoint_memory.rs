//! Allocator/driver observation fixture. The debugger observes real allocation
//! and release APIs; these markers only bound phases, not count memory themselves.
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
    operation,
};
use custom_mlp_example::{
    Mlp,
    checkpoint,
};

#[inline(never)]
pub extern "C" fn phase(number: usize, output_bytes: usize) {
    std::hint::black_box((number, output_bytes));
}
async fn value(shape: &[usize], device: &Device) -> Result<Tensor> {
    let n = shape.iter().product();
    Tensor::from_slice_on(&vec![0.03f32; n], shape, device)
        .await?
        .with_grad()
}
async fn model(inputs: &[Tensor; 5], checked: bool) -> Result<Tensor> {
    let mut x = inputs[0].clone();
    for _ in 0..6 {
        let batch = [
            x,
            inputs[1].clone(),
            inputs[2].clone(),
            inputs[3].clone(),
            inputs[4].clone(),
        ];
        x = if checked {
            checkpoint::mlp(&batch, Default::default()).await?
        } else {
            operation::invoke(Mlp::default(), &batch).await?
        };
    }
    Ok(x)
}

#[clumsy_compute_macros::test]
#[ignore = "explicit allocator/native-memory qualification, no timing claim"]
async fn retained_and_peak_checkpoint_payloads() -> Result<()> {
    let backend = std::env::var("CLUMSY_CHECKPOINT_BACKEND").unwrap_or_else(|_| "cpu".into());
    let checked = std::env::var("CLUMSY_CHECKPOINT_MODE").as_deref() == Ok("checkpoint");
    let device = match backend.as_str() {
        "cpu" => Device::Cpu,
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0)?,
        #[cfg(feature = "hip")]
        "hip" => Device::hip(0)?,
        _ => anyhow::bail!("unsupported fixture owner"),
    };
    let inputs = [
        value(&[17, 13], &device).await?,
        value(&[127, 13], &device).await?,
        value(&[127], &device).await?,
        value(&[13, 127], &device).await?,
        value(&[13], &device).await?,
    ];
    let seed = Tensor::from_slice_on(&vec![1f32; 17 * 13], &[17, 13], &device).await?;
    // Warm numerical images and allocator/header caches before observation.
    let expected = backward(&model(&inputs, false).await?, Some(&seed), BackwardMode::Detached).await?;
    phase(1, 17 * 13 * 4);
    let output = model(&inputs, checked).await?;
    phase(2, 17 * 13 * 4);
    let actual = backward(&output, Some(&seed), BackwardMode::Detached).await?;
    phase(3, 17 * 13 * 4);
    for input in &inputs {
        assert_eq!(
            to_le_bytes(actual.get(input)?.unwrap()).await?,
            to_le_bytes(expected.get(input)?.unwrap()).await?
        );
    }
    drop(output);
    drop(actual);
    phase(4, 17 * 13 * 4);
    println!(
        "CHECKPOINT_MEMORY_FIXTURE_PASS backend={backend} checkpoint={checked} blocks=6 batch=17 width=13 hidden=127"
    );
    Ok(())
}
