use clumsy_tensor::{
    Device,
    Result,
    TensorError,
    TensorMut,
    Upload,
    upload_many,
};

#[path = "upload_many/timing.rs"]
mod timing;

#[clumsy_tensor::test]
async fn heterogeneous_uploads_and_joined_setters_preserve_existing_storage() -> Result<()> {
    let device = Device::from_env()?;
    // Two full scatter regions and a byte tail. Vary bytes across region
    // boundaries so repeating the first region cannot pass as a correct copy.
    const LEN: usize = 2 * 64 * 1024 + 15;
    let mut bytes = TensorMut::from_slice_on(&vec![0u8; LEN], &[LEN], &device).await?;
    let mut indices = TensorMut::from_slice_on(&[0u32; 67], &[67], &device).await?;
    let mut weights = TensorMut::from_slice_on(&[0f32; 19], &[19], &device)
        .await?
        .with_grad()?;
    let mut empty = TensorMut::from_slice_on::<u8>(&[], &[0], &device).await?;
    let aliases = [bytes.to_tensor(), indices.to_tensor(), weights.to_tensor()];
    let source = (0..LEN)
        .map(|i| ((i ^ (i >> 16)) as u8).wrapping_mul(29))
        .collect::<Vec<_>>();
    let integers = core::array::from_fn::<_, 67, _>(|i| (i * 37) as u32);
    let floats = core::array::from_fn::<_, 19, _>(|i| i as f32 * 0.25 - 3.0);
    upload_many(&mut [
        Upload::new(&mut bytes, &source)?,
        Upload::new::<u8>(&mut empty, &[])?,
        Upload::new(&mut indices, &integers)?,
        Upload::new(&mut weights, &floats)?,
    ])
    .await?;
    assert!(bytes.shares_storage(&aliases[0]));
    assert!(indices.shares_storage(&aliases[1]));
    assert!(weights.shares_storage(&aliases[2]));
    assert!(weights.requires_grad() && aliases[2].requires_grad());
    assert_eq!(aliases[0].to_device(&Device::Cpu).await?.as_slice::<u8>()?, source);
    assert_eq!(aliases[1].to_device(&Device::Cpu).await?.as_slice::<u32>()?, integers);
    assert_eq!(aliases[2].to_device(&Device::Cpu).await?.as_slice::<f32>()?, floats);
    // The native pending-work fixture separately forces staging-cache exhaustion.
    let replacement = vec![91u8; source.len()];
    futures_util::future::try_join3(
        bytes.set_slice(&replacement),
        indices.set_slice(&[17u32; 67]),
        weights.set_slice(&[2.5f32; 19]),
    )
    .await?;
    assert_eq!(aliases[0].to_device(&Device::Cpu).await?.as_slice::<u8>()?, replacement);
    assert_eq!(aliases[1].to_device(&Device::Cpu).await?.as_slice::<u32>()?, [17; 67]);
    assert_eq!(aliases[2].to_device(&Device::Cpu).await?.as_slice::<f32>()?, [2.5; 19]);
    upload_many(&mut []).await?;
    upload_many(&mut [Upload::new::<u8>(&mut empty, &[])?]).await?;
    upload_many(&mut [Upload::new(&mut indices, &integers)?]).await?;
    assert_eq!(indices.to_device(&Device::Cpu).await?.as_slice::<u32>()?, integers);
    if !matches!(device, Device::Cpu) {
        let mut cpu = TensorMut::from_slice(&[11u32; 67], &[67])?;
        assert!(
            upload_many(&mut [
                Upload::new(&mut cpu, &[99u32; 67])?,
                Upload::new(&mut indices, &[88u32; 67])?
            ])
            .await
            .is_err()
        );
        assert_eq!(cpu.as_slice::<u32>()?, [11; 67]);
        assert_eq!(indices.to_device(&Device::Cpu).await?.as_slice::<u32>()?, integers);
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn invalid_batches_reject_before_overwriting_any_destination() -> Result<()> {
    let mut first = TensorMut::from_slice(&[1u32, 2], &[2])?;
    let mut second = TensorMut::from_slice(&[3f32, 4.], &[2])?;
    assert!(Upload::new(&mut first, &[9f32, 8.]).is_err());
    assert!(Upload::new(&mut first, &[9u32]).is_err());
    let alias = second.to_tensor();
    let read = alias.as_slice::<f32>()?;
    let error = upload_many(&mut [
        Upload::new(&mut first, &[9u32, 8])?,
        Upload::new(&mut second, &[7f32, 6.])?,
    ])
    .await
    .unwrap_err();
    assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
    assert_eq!(first.as_slice::<u32>()?, [1, 2]);
    assert_eq!(read, [3., 4.]);
    drop(read);
    let mut shared = first.clone();
    let error = upload_many(&mut [
        Upload::new(&mut first, &[9u32, 8])?,
        Upload::new(&mut shared, &[7u32, 6])?,
    ])
    .await
    .unwrap_err();
    assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::AliasedMutation));
    assert_eq!(first.as_slice::<u32>()?, [1, 2]);
    assert!(
        clumsy_tensor::capture::with_capture(async {
            upload_many(&mut [
                Upload::new(&mut first, &[9u32, 8])?,
                Upload::new(&mut second, &[7f32, 6.])?,
            ])
            .await?;
            Ok(first.to_tensor())
        })
        .await
        .is_err()
    );
    assert_eq!(first.as_slice::<u32>()?, [1, 2]);
    Ok(())
}
