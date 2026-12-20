//! Owned staging and cancellation-safe asynchronous transfer completion.
use crate::{
    device::{
        Buffer,
        Device,
    },
    dispatch::Dispatch,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::DType;
use clumsy_kernels::backend::{
    BufferSpec,
    Format,
};
use futures_channel::oneshot;
use std::{
    ops::Range,
    rc::Rc,
};

/// The SDK caller holds a write grant through this transfer or safe cancellation.
pub(crate) async unsafe fn write(
    device: Rc<Device>,
    buffer: Rc<Buffer>,
    offset: usize,
    mut bytes: Vec<u8>,
) -> Result<()> {
    device.check_error()?;
    ensure!(
        offset
            .checked_add(bytes.len())
            .is_some_and(|end| end <= buffer.spec.bytes()),
        "WGPU upload exceeds allocation"
    );
    if bytes.is_empty() {
        return Ok(());
    }
    if offset % 4 == 0 && bytes.len() % 4 == 0 {
        // WGPU copies borrowed bytes into its owned upload staging immediately.
        device.queue.write_buffer(&buffer.raw, offset as u64, &bytes);
        device.submit([]);
    } else if offset == 0 && bytes.len() == buffer.spec.bytes() {
        // Padding belongs to the provider, outside the exact exposed byte range.
        // A full upload may initialize it without touching any other logical view.
        bytes.resize(buffer.padded as usize, 0);
        device.queue.write_buffer(&buffer.raw, 0, &bytes);
        device.submit([]);
    } else {
        // No host read/modify/write: separate byte writes may share a physical
        // word. The built-in byte copy preserves neighbours atomically.
        let staging = device
            .allocate(BufferSpec::new(Format::Dense(DType::U8), bytes.len(), 1)?)
            .await?;
        let len = bytes.len();
        bytes.resize(staging.padded as usize, 0);
        let dispatch = byte_copy(&device, &staging.raw, &buffer.raw, len, 0, offset).await?;
        // Finish all fallible async preparation before staging any queue work;
        // cancellation must not leave an upload waiting for a later submission.
        device.queue.write_buffer(&staging.raw, 0, &bytes);
        dispatch
            .enqueue(&device)?
            .context("nonempty upload produced no dispatch")?;
    }
    device.complete().await
}

/// Prepare the built-in byte copy of `len` bytes from byte `src` of `input` to
/// byte `dst` of `output`. Both ranges end below 2^31 and lie inside their
/// buffers' padded words, and the buffers are distinct.
pub(crate) async fn byte_copy(
    device: &Device,
    input: &wgpu::Buffer,
    output: &wgpu::Buffer,
    len: usize,
    src: usize,
    dst: usize,
) -> Result<Dispatch> {
    let end = |origin: usize| origin.checked_add(len).filter(|&end| end <= i32::MAX as usize);
    ensure!(
        end(src).is_some_and(|end| end as u64 <= input.size())
            && end(dst).is_some_and(|end| end as u64 <= output.size()),
        "WGPU byte copy exceeds its buffers or the 2^31-byte limit"
    );
    let words = if len == 0 { 0 } else { (dst + len - 1) / 4 - dst / 4 + 1 };
    let mut packet = [0u8; 12];
    for (at, value) in [len, src, dst].into_iter().enumerate() {
        packet[at * 4..][..4].copy_from_slice(&(value as u32).to_le_bytes());
    }
    Dispatch::new(
        device,
        device.byte_copy().await?,
        &[input, output],
        &packet,
        words as u64,
    )
    .await
}

/// Unmapping also cancels a pending map request. WGPU retains command resources,
/// and the runtime registry retains the native device until submitted work ends.
/// Without a runtime, final-owner destruction drains on this same thread.
struct Readback(wgpu::Buffer);
impl Drop for Readback {
    fn drop(&mut self) {
        self.0.unmap();
    }
}

/// The SDK caller holds an initialized read grant until completion/cancellation.
pub(crate) async unsafe fn read(device: Rc<Device>, buffer: Rc<Buffer>, range: Range<usize>) -> Result<Vec<u8>> {
    device.check_error()?;
    ensure!(
        range.start <= range.end && range.end <= buffer.spec.bytes(),
        "WGPU readback exceeds allocation"
    );
    if range.is_empty() {
        return Ok(Vec::new());
    }
    let encoder = device.raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("clumsy readback"),
    });
    readback(&device, encoder, &buffer.raw, range).await
}

/// Submit the producer and the copy together, then map at that queue boundary.
pub(crate) async fn readback(
    device: &Device,
    mut encoder: wgpu::CommandEncoder,
    source: &wgpu::Buffer,
    range: Range<usize>,
) -> Result<Vec<u8>> {
    let start = range.start & !3;
    let end = range.end.checked_add(3).context("WGPU readback extent overflows")? & !3;
    let size = (end - start) as u64;
    ensure!(
        end as u64 <= source.size(),
        "WGPU aligned readback exceeds physical allocation"
    );
    let readback = Readback(
        device
            .checked(|| {
                device.raw.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("clumsy readback"),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            })
            .await?,
    );
    encoder.copy_buffer_to_buffer(source, start as u64, &readback.0, 0, size);
    device.submit([encoder.finish()]);
    let (reply, mapped) = oneshot::channel();
    readback.0.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        let _ = reply.send(result);
    });
    device.complete().await?;
    mapped
        .await
        .context("WGPU mapping callback dropped its reply")?
        .context("map WGPU readback")?;
    let result = {
        let view = readback
            .0
            .slice(..)
            .get_mapped_range()
            .context("access WGPU mapped readback")?;
        view[range.start - start..range.end - start].to_vec()
    };
    Ok(result)
}
