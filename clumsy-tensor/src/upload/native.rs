//! Native staging and completion ownership for existing-allocation host writes.
use super::PacketLayout;
use crate::{
    Result,
    Tensor,
};
use clumsy_compute::memory::Global;
use clumsy_gpu_driver::{
    Buffer,
    Completion,
    GpuBackend,
    OwnedTransfer,
    PinnedHost,
    Stream,
    TransferPool,
    WriteLease,
};
use clumsy_kernels::{
    Modules,
    NativeLoader,
    data::upload_many::{
        UploadManyArgs,
        UploadManyWork,
        clumsy_upload_many,
    },
};
use std::{
    cell::RefCell,
    rc::Rc,
};

#[cfg(test)]
pub(crate) mod tests;

fn pool<B: GpuBackend>(
    stream: &Rc<Stream<B>>,
    bytes: usize,
    cached: Option<TransferPool<B>>,
) -> Result<TransferPool<B>> {
    Ok(match cached {
        Some(pool) => pool,
        None => TransferPool::new(stream.clone(), bytes, 1)?,
    })
}

pub(super) fn write<B: GpuBackend>(
    buffer: &Buffer<B, u8>,
    owner: Tensor,
    bytes: &[u8],
    cached: Option<TransferPool<B>>,
) -> Result<OwnedTransfer<B>> {
    let destination = buffer.lease_write(0..bytes.len())?.keep_alive(owner);
    let pool = pool(buffer.stream(), bytes.len(), cached)?;
    let mut host = pool.acquire(bytes.len())?;
    host.as_bytes_mut().copy_from_slice(bytes);
    Ok(pool.upload_leased(host, destination)?)
}

type PacketTransfer<B> = Completion<B, (PinnedHost<B>, Buffer<B, u8>)>;

// Installed before the first enqueue; an error after a native submit may still
// leave work in flight. Failed drain retains every pointer owner and permission.
struct Submitted<B: GpuBackend, T> {
    stream: Rc<Stream<B>>,
    value: Option<T>,
}
impl<B: GpuBackend, T> Drop for Submitted<B, T> {
    fn drop(&mut self) {
        if self.value.is_some()
            && let Err(error) = self.stream.synchronize_raw()
        {
            self.stream.context().record_err::<()>(Err(error));
            core::mem::forget(self.value.take());
        }
    }
}

pub(super) async fn scatter<B: NativeLoader>(
    stream: &Rc<Stream<B>>,
    modules: &RefCell<Modules<B>>,
    cached: Option<TransferPool<B>>,
    layout: PacketLayout,
    sources: &[&[u8]],
    destinations: Box<[WriteLease<B>]>,
) -> Result<()> {
    let work = UploadManyWork {
        regions: u64::from(layout.regions),
    };
    let entry = modules
        .borrow_mut()
        .resolve(&clumsy_kernels::DATA, &clumsy_upload_many::TYPED)?;
    modules.borrow_mut().plan_resolved(
        &entry,
        &UploadManyArgs {
            packet: Global::new(core::ptr::null()),
        },
        &work,
    )?;
    let addresses = destinations
        .iter()
        .map(|lease| Ok(lease.device_ptr(stream)?))
        .collect::<Result<Box<[_]>>>()?;
    let pool = pool(stream, layout.bytes, cached)?;
    let mut host = pool.acquire(layout.bytes)?;
    let bytes = host.as_bytes_mut();
    // SAFETY: MaybeUninit<u8> has the same layout. This exclusive reborrow
    // covers the initialized staging slice; encode only writes initialized
    // bytes, so even unwinding cannot invalidate its backing storage.
    let packet_bytes = unsafe { core::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast(), bytes.len()) };
    layout.encode(packet_bytes, sources, &addresses);
    // SAFETY: the complete packet allocation is initialized by the staged upload
    // before any scatter read on this stream; it stays owned through completion.
    let packet = unsafe { stream.alloc::<u8>(layout.bytes)? };
    let mut submitted = Submitted {
        stream: stream.clone(),
        value: Some((packet, None::<PacketTransfer<B>>, destinations)),
    };
    let retained = submitted.value.as_mut().expect("submitted packet owner");
    // Same-stream pinned upload releases the packet write permission after
    // enqueue, while the completion retains its immutable registered staging.
    retained.1 = Some(host.freeze().upload(retained.0.clone())?);
    {
        let (pointer, _read) = retained.0.device_ptr(stream)?;
        let args = UploadManyArgs {
            packet: Global::new(pointer as *const u8),
        };
        // SAFETY: the checked wire table names the exclusive destination leases;
        // packet upload precedes this read on the same stream. Submitted owns
        // the staging, packet and Tensor recycler owners through errors/cancel.
        unsafe { modules.borrow_mut().launch_resolved(stream, &entry, &args, &work)? };
    }
    let completion = stream.completion()?;
    let retained = submitted.value.take().expect("submitted packet owner");
    let (packet, upload, destinations) = completion.retain(retained).await?;
    // Observe the earlier transfer's successful completion too. Dropping an
    // unpolled completion would invoke its cancellation drain despite this later
    // fence already proving the upload finished.
    drop(upload.expect("submitted upload").await?);
    drop((packet, destinations));
    Ok(())
}
