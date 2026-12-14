//! A two-page causal attention example; no checkpoint or reference files required.
use clumsy_tensor::{
    BF16,
    Device,
    Result,
    Tensor,
    paged::{
        Bf16PagedKv,
        KvSequence,
    },
};

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let mut cache = Bf16PagedKv::new(1, 4, 2, 1, 8, &device).await?;
    let storage = cache.storage();
    let blocks = [2, 0];
    let query = Tensor::from_slice_on(&[BF16::ZERO; 32], &[2, 2, 8], &device).await?;
    let key = Tensor::from_slice_on(&[BF16::ZERO; 16], &[2, 1, 8], &device).await?;
    let values = [vec![BF16::from_f32(2.); 8], vec![BF16::from_f32(6.); 8]].concat();
    let value = Tensor::from_slice_on(&values, &[2, 1, 8], &device).await?;
    let batch = cache
        .prepare(&[KvSequence {
            position: 0,
            count: 2,
            blocks: &blocks,
        }])
        .await?;
    let output = cache
        .append_attention(0, &batch, &query, &key, &value, 1.)
        .await?
        .to_device(&Device::Cpu)
        .await?;
    let output = output.as_slice::<BF16>()?;
    assert!(output[..16].iter().all(|v| v.to_f32() == 2.));
    assert!(output[16..].iter().all(|v| v.to_f32() == 4.));
    drop(output);

    let query = Tensor::from_slice_on(&[BF16::ZERO; 16], &[1, 2, 8], &device).await?;
    let key = Tensor::from_slice_on(&[BF16::ZERO; 8], &[1, 1, 8], &device).await?;
    let value = Tensor::from_slice_on(&[BF16::from_f32(10.); 8], &[1, 1, 8], &device).await?;
    let batch = cache
        .prepare(&[KvSequence {
            position: 2,
            count: 1,
            blocks: &blocks,
        }])
        .await?;
    let output = cache
        .append_attention(0, &batch, &query, &key, &value, 1.)
        .await?
        .to_device(&Device::Cpu)
        .await?;
    assert!(output.as_slice::<BF16>()?.iter().all(|v| v.to_f32() == 6.));
    assert!(storage.shares_storage(&cache.storage()));
    println!("PAGED_KV_EXAMPLE_PASS prefill=[2,4] decode=6 pages=[2,0] storage_reused=true");
    Ok(())
}
