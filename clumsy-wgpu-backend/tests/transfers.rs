//! Native SDK byte writes which Tensor's whole-allocation uploads do not cover.
use anyhow::{
    Context,
    Result,
};
use clumsy_compute::DType;
use clumsy_kernels::backend::{
    Access,
    BufferSpec,
    Format,
    Initialization,
    ResourceView,
    initialize,
};
use std::task::{
    Context as TaskContext,
    Poll,
    Waker,
};

#[test]
#[ignore = "requires a reserved hardware adapter"]
fn unaligned_partial_uploads_preserve_canaries_and_queue_order() -> Result<()> {
    clumsy_runtime::block_on_bare(async {
        let device = initialize(clumsy_wgpu_backend::KEY.name(), "")?.context("WGPU registration missing")?;
        let info = clumsy_wgpu_backend::adapter_info(device.as_ref()).context("not WGPU")?;
        eprintln!("WGPU_SDK_ADAPTER {info:?} domain={:?}", device.memory_domain());
        assert_eq!(device.memory_domain().is_some(), !info.device_pci_bus_id.is_empty());
        assert_eq!(device.memory_info()?, None);
        let oversized = BufferSpec::new(Format::Dense(DType::U8), isize::MAX as usize, 1)?;
        let error = device
            .allocate(oversized)
            .await
            .err()
            .context("unexpected oversized buffer")?;
        assert!(!error.is::<clumsy_kernels::backend::AllocationPressure>());
        assert!(
            (clumsy_wgpu_backend::SHADER_PASSTHROUGH
                | clumsy_wgpu_backend::OPTIONAL_SHADER_FEATURES
                | clumsy_wgpu_backend::TIMESTAMP_QUERY)
                .contains(clumsy_wgpu_backend::device_features(device.as_ref()).context("not WGPU")?)
        );
        let mut expected: Vec<u8> = (0..31).map(|at| at as u8 ^ 0xa5).collect();
        let spec = BufferSpec::new(Format::Dense(DType::U8), expected.len(), 1)?;
        let buffer = device.upload(spec, expected.clone()).await?;
        assert_eq!(buffer.spec(), spec);
        for offset in 1..=3 {
            let bytes: Vec<u8> = (0..9).map(|at| (offset * 20 + at) as u8).collect();
            let output = ResourceView::new(
                buffer.as_ref(),
                offset,
                bytes.len(),
                Access::Write,
                Initialization::Initialized,
            )?;
            // SAFETY: this test owns the allocation and serializes every writer.
            unsafe {
                device.write(output, bytes.clone()).await?;
            }
            expected[offset..offset + bytes.len()].copy_from_slice(&bytes);
            let input = ResourceView::new(
                buffer.as_ref(),
                0,
                expected.len(),
                Access::Read,
                Initialization::Initialized,
            )?;
            // SAFETY: every byte is initialized and no writer is outstanding.
            assert_eq!(
                unsafe { device.readback(input).await? },
                expected,
                "partial origin {offset}"
            );
        }
        // Submit three updates to different bytes of the same physical word.
        // Each future is polled once: submission precedes its first await. If
        // completion is pending, dropping the future must retain queued work.
        let mut context = TaskContext::from_waker(Waker::noop());
        for offset in 1..=3 {
            let value = 0xe0 + offset as u8;
            let output = ResourceView::new(buffer.as_ref(), offset, 1, Access::Write, Initialization::Initialized)?;
            // SAFETY: this test owns these distinct byte ranges; every later
            // command is ordered on the same initialized execution owner.
            let mut write = unsafe { device.write(output, vec![value]) };
            let completion = match write.as_mut().poll(&mut context) {
                Poll::Pending => "pending",
                Poll::Ready(result) => {
                    result?;
                    "ready"
                }
            };
            eprintln!("WGPU_SDK_QUEUED_BYTE offset={offset} completion={completion}");
            drop(write);
            expected[offset] = value;
        }
        let all = ResourceView::new(
            buffer.as_ref(),
            0,
            expected.len(),
            Access::Read,
            Initialization::Initialized,
        )?;
        // SAFETY: this readback is enqueued after all three writes, on their owner.
        assert_eq!(
            unsafe { device.readback(all).await? },
            expected,
            "queued adjacent byte writes"
        );
        // An unaligned readback must expose exactly its view, not aligned padding.
        let view = ResourceView::new(buffer.as_ref(), 2, 17, Access::Read, Initialization::Initialized)?;
        // SAFETY: no writer is outstanding; the complete allocation is initialized.
        assert_eq!(unsafe { device.readback(view).await? }, expected[2..19]);
        device.synchronize().await?;
        // End with a submitted write whose completion future may be pending.
        // Dropping the final SDK owners must finish native shutdown before this
        // test returns and the harness enters process exit handlers.
        let output = ResourceView::new(buffer.as_ref(), 1, 1, Access::Write, Initialization::Initialized)?;
        // SAFETY: previous work completed and this test exclusively owns output.
        let mut final_write = unsafe { device.write(output, vec![0xf4]) };
        let completion = match final_write.as_mut().poll(&mut context) {
            Poll::Pending => "pending",
            Poll::Ready(result) => {
                result?;
                "ready"
            }
        };
        eprintln!("WGPU_SDK_FINAL_WRITE completion={completion}");
        drop(final_write);
        drop(buffer);
        drop(device);
        eprintln!("WGPU_SDK_FINAL_OWNER_DROPPED");
        Ok(())
    })
}
