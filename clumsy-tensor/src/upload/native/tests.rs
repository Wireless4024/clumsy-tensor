use super::*;
use crate::{
    Device,
    TensorMut,
    TensorPool,
};
use clumsy_gpu_driver::{
    CompletionMode,
    Module,
};
use std::task::{
    Context,
    Waker,
};

type PendingWork<B> = Completion<B, (Buffer<B, u32>, Module<B>)>;
enum Transfer {
    #[cfg(feature = "cuda")]
    Cuda(OwnedTransfer<clumsy_gpu_driver::Cuda>),
    #[cfg(feature = "hip")]
    Hip(OwnedTransfer<clumsy_gpu_driver::Hip>),
}
impl Transfer {
    fn discard(self, forget: bool) {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(work) => {
                if forget {
                    core::mem::forget(work)
                } else {
                    drop(work)
                }
            }
            #[cfg(feature = "hip")]
            Self::Hip(work) => {
                if forget {
                    core::mem::forget(work)
                } else {
                    drop(work)
                }
            }
        }
    }
}
pub(crate) enum Delay {
    #[cfg(feature = "cuda")]
    Cuda(PendingWork<clumsy_gpu_driver::Cuda>),
    #[cfg(feature = "hip")]
    Hip(PendingWork<clumsy_gpu_driver::Hip>),
}
impl Delay {
    pub(crate) async fn complete(self) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(work) => drop(work.await?),
            #[cfg(feature = "hip")]
            Self::Hip(work) => drop(work.await?),
        }
        Ok(())
    }
}

// This uses the existing bounded-integer completion fixture. It proves that a
// transfer was submitted while work was pending without relying on DMA timing.
pub(crate) fn delay(device: &Device) -> Result<Delay> {
    anyhow::ensure!(
        device.completion_mode() == Some(CompletionMode::Cooperative),
        "test requires cooperative completion"
    );
    macro_rules! submit {
        ($device:expr, $backend:ty, $variable:literal, $api:ident, $variant:ident) => {{
            let stream = $device.stream();
            let image = std::fs::read(std::env::var($variable)?)?;
            // SAFETY: the explicitly supplied fixture has the signature of
            // clumsy-gpu-driver/tests/completion_kernel.cpp.
            let module = unsafe { Module::<$backend>::load(stream.context(), image)? };
            let function = module.function(c"completion_work")?;
            // SAFETY: completion_work initializes the only element before read.
            let mut output = unsafe { stream.alloc::<u32>(1)? };
            let (mut pointer, access) = output.device_ptr_mut(stream)?;
            let mut iterations = 40_000_000u32;
            let mut seed = 17u32;
            let mut args = [
                (&mut pointer as *mut u64).cast(),
                (&mut iterations as *mut u32).cast(),
                (&mut seed as *mut u32).cast(),
            ];
            // SAFETY: the fixture ABI is pointer,U32,U32, with one worker and
            // its output/module retained by the completion returned below.
            let code = unsafe {
                stream.context().api().$api(
                    function,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    stream.raw(),
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                )
            };
            anyhow::ensure!(code == 0, "completion fixture submission failed: {code}");
            drop(access);
            Ok(Delay::$variant(stream.completion()?.retain((output, module))))
        }};
    }
    match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => submit!(
            device,
            clumsy_gpu_driver::Cuda,
            "CLUMSY_COMPLETION_CUDA_IMAGE",
            cuLaunchKernel,
            Cuda
        ),
        #[cfg(feature = "hip")]
        Device::Hip(device) => submit!(
            device,
            clumsy_gpu_driver::Hip,
            "CLUMSY_COMPLETION_HIP_IMAGE",
            hipModuleLaunchKernel,
            Hip
        ),
        _ => anyhow::bail!("native test requires CUDA or HIP"),
    }
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA or HIP DATA image"]
async fn native_packet_crosses_64k_in_one_cached_region() -> Result<()> {
    let device = Device::from_env()?;
    let mut left = TensorMut::from_slice_on(&[0u8; 16], &[16], &device).await?;
    let payload = vec![17u8; 65473];
    let mut right = TensorMut::from_slice_on(&payload, &[payload.len()], &device).await?;
    let packet = PacketLayout::new([16, payload.len()].into_iter()).unwrap();
    assert_eq!(packet.bytes, 65552);
    // Hold a neighbor so a temporary fallback would miss the new high-water
    // mark. Check before any readback can use the cache itself.
    macro_rules! check {
        ($owner:expr) => {{
            let mut neighbors = Vec::new();
            let pool = $owner.staging_slot(16)?.unwrap().pool();
            assert_eq!(pool.stats().peak_checked_out, 1);
            for byte in [7u8, 29] {
                neighbors.push(pool.acquire(16)?);
                let source = vec![byte; payload.len()];
                crate::upload_many(&mut [
                    crate::Upload::new(&mut left, &[byte; 16])?,
                    crate::Upload::new(&mut right, &source)?,
                ])
                .await?;
                assert_eq!(pool.stats().peak_checked_out, neighbors.len() + 1);
                assert_eq!(pool.stats().checked_out, neighbors.len());
                assert_eq!(right.to_device(&Device::Cpu).await?.as_slice::<u8>()?, source);
            }
        }};
    }
    match &device {
        #[cfg(feature = "cuda")]
        Device::Cuda(owner) => check!(owner),
        #[cfg(feature = "hip")]
        Device::Hip(owner) => check!(owner),
        _ => anyhow::bail!("native test requires CUDA or HIP"),
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires native DATA image and explicit completion fixture"]
async fn native_joined_setters_submit_past_the_cached_slot_limit() -> Result<()> {
    let device = Device::from_env()?;
    let mut first = TensorMut::from_slice_on(&[0u8; 64], &[64], &device).await?;
    let mut second = TensorMut::from_slice_on(&[0u8; 64], &[64], &device).await?;
    let mut third = TensorMut::from_slice_on(&[0u8; 64], &[64], &device).await?;
    first.set_slice(&[1u8; 64]).await?;
    // Reserve every unit except two without depending on GPU duration or the
    // number of children a large try_join_all polls before yielding.
    let reserved = device.transfer_staging_bytes() as usize / 2 - clumsy_runtime::buf::ReadBuffers::REGION_BYTES;
    #[cfg(feature = "cuda")]
    let _cuda_slots = if let Device::Cuda(owner) = &device {
        Some([
            owner.staging_slot(reserved)?.unwrap(),
            owner.staging_slot(reserved)?.unwrap(),
        ])
    } else {
        None
    };
    #[cfg(feature = "hip")]
    let _hip_slots = if let Device::Hip(owner) = &device {
        Some([
            owner.staging_slot(reserved)?.unwrap(),
            owner.staging_slot(reserved)?.unwrap(),
        ])
    } else {
        None
    };
    let work = delay(&device)?;
    let mut joined = Box::pin(futures_util::future::try_join3(
        first.set_slice(&[11u8; 64]),
        second.set_slice(&[22u8; 64]),
        third.set_slice(&[33u8; 64]),
    ));
    assert!(
        joined
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending()
    );
    match &device {
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => assert!(device.staging_slot(64)?.is_none(), "all cached slots are held"),
        #[cfg(feature = "hip")]
        Device::Hip(device) => assert!(device.staging_slot(64)?.is_none(), "all cached slots are held"),
        _ => anyhow::bail!("native test requires CUDA or HIP"),
    }
    joined.await?;
    work.complete().await?;
    assert_eq!(first.to_device(&Device::Cpu).await?.as_slice::<u8>()?, [11; 64]);
    assert_eq!(second.to_device(&Device::Cpu).await?.as_slice::<u8>()?, [22; 64]);
    assert_eq!(third.to_device(&Device::Cpu).await?.as_slice::<u8>()?, [33; 64]);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires native DATA image and explicit completion fixture"]
async fn native_setter_cancellation_and_logical_pool_ownership() -> Result<()> {
    let device = Device::from_env()?;
    let pool = TensorPool::new(256);
    let mut tensor = TensorMut::full_in(0u8, &[64], &device, Some(&pool)).await?;
    tensor.set_slice(&[1u8; 64]).await?; // warm registered staging
    let alias = tensor.to_tensor();
    let work = delay(&device)?;
    let mut writing = Box::pin(tensor.set_slice(&[23u8; 64]));
    assert!(
        writing
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending(),
        "qualify a submitted pending write"
    );
    assert!(
        alias.to_device(&Device::Cpu).await.is_err(),
        "pending storage grant excludes readback"
    );
    drop(writing); // drains the submitted copy before its borrowed source expires
    work.complete().await?;
    assert_eq!(alias.to_device(&Device::Cpu).await?.as_slice::<u8>()?, [23; 64]);
    drop(alias);
    drop(tensor);
    assert_eq!(pool.stats().cached_blocks, 1);

    for forget in [false, true] {
        let tensor = TensorMut::full_in(0u8, &[64], &device, Some(&pool)).await?;
        let owner = tensor.to_tensor();
        let completion = {
            let allocation = tensor.storage().read()?;
            match &*allocation {
                #[cfg(feature = "cuda")]
                crate::storage::Allocation::Cuda(data) => Transfer::Cuda(write(
                    data.data.as_ref().unwrap(),
                    owner,
                    &[91u8; 64],
                    data.device.staging_slot(64)?,
                )?),
                #[cfg(feature = "hip")]
                crate::storage::Allocation::Hip(data) => Transfer::Hip(write(
                    data.data.as_ref().unwrap(),
                    owner,
                    &[91u8; 64],
                    data.device.staging_slot(64)?,
                )?),
                _ => anyhow::bail!("native test requires CUDA or HIP"),
            }
        };
        drop(tensor);
        assert_eq!(
            pool.stats().cached_blocks,
            0,
            "an unobserved transfer retains the logical owner"
        );
        completion.discard(forget);
        device.synchronize().await?;
        assert_eq!(
            pool.stats().cached_blocks,
            usize::from(!forget),
            "only a proved completion may recycle the Tensor"
        );
    }
    Ok(())
}
