//! Blocking upload from retained host bytes without a second host payload copy.
//! <https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html>
use super::{
    Buffer,
    Error,
    GpuBackend,
    Result,
    Stream,
};
use alloc::rc::Rc;
use core::ops::Range;

struct Submitted<B: GpuBackend, S: ?Sized> {
    stream: Rc<Stream<B>>,
    value: Option<(Rc<S>, Buffer<B, u8>)>,
    pending: bool,
}
impl<B: GpuBackend, S: ?Sized> Drop for Submitted<B, S> {
    fn drop(&mut self) {
        if self.pending
            && let Err(error) = self.stream.synchronize_raw()
        {
            self.stream.context().record_err::<()>(Err(error));
            core::mem::forget(self.value.take());
        }
    }
}
impl<B: GpuBackend> Stream<B> {
    /// Copy a range of stable, Rc-owned host bytes into an existing device view.
    /// Unlike borrowed uploads this does not allocate/copy a host staging buffer:
    /// the already-allocated Rc owner survives completion and is retained if that proof
    /// fails. Pageable sources may page-fault or be internally staged by the
    /// vendor. This method BLOCKS; it is not an async/direct-DMA claim.
    ///
    /// Source and destination owners are consumed so a failed/partial copy never returns a
    /// successfully initialized destination. Existing aliases retain their usual
    /// stream-ordering contract. Transfer completion uses the existing stream
    /// without allocating a completion event or device allocator. Sampled
    /// fastrace instrumentation may allocate separate timing events.
    /// No source boxing/copy is performed here. Rc keeps even an inline payload
    /// in stable allocated storage. A bare inline value is not accepted:
    /// Forgetting an inline array does not keep its stack address alive.
    /// ```compile_fail
    /// use clumsy_gpu_driver::{Buffer,GpuBackend,Stream};
    /// use std::rc::Rc;
    /// fn inline_source_is_not_retained<B:GpuBackend>(stream:&Rc<Stream<B>>,destination:Buffer<B,u8>) {
    ///     let _=stream.memcpy_htod_owned([0u8;16],0..16,destination);
    /// }
    /// ```
    pub fn memcpy_htod_owned<S: AsRef<[u8]> + ?Sized + 'static>(
        self: &Rc<Self>,
        source: Rc<S>,
        range: Range<usize>,
        destination: Buffer<B, u8>,
    ) -> Result<Buffer<B, u8>> {
        destination.check_stream(self)?;
        if self.is_capturing()? {
            return Err(Error::Unsupported("owned host upload during capture"));
        }
        let mut submitted = Submitted {
            stream: self.clone(),
            value: Some((source, destination)),
            pending: false,
        };
        let (source, destination) = submitted.value.as_ref().expect("owned upload");
        // User-provided AsRef is invoked exactly once, before any work is submitted.
        let bytes = source
            .as_ref()
            .as_ref()
            .get(range)
            .ok_or(Error::Invalid("owned host upload range exceeds source"))?;
        if bytes.len() != destination.len() {
            return Err(Error::Invalid("owned host upload extent differs from destination"));
        }
        // AsRef is user code and may acquire a lease through a destination alias.
        // Check after that callback, immediately before the synchronous enqueue.
        destination
            .allocation
            .access
            .check(clumsy_runtime::buf::Access::Write, &[destination.byte_range()])?;
        if !bytes.is_empty() {
            submitted.pending = true;
            let copied = crate::profiling::copy(self, crate::profiling::Direction::H2D, bytes.len(), || unsafe {
                B::htod(
                    &self.device.native,
                    self.raw,
                    destination.address(),
                    bytes.as_ptr().cast(),
                    bytes.len(),
                )
            });
            if let Err(error) = self.synchronize_raw() {
                self.context().record_err::<()>(Err(error.clone()));
                core::mem::forget(submitted.value.take());
                submitted.pending = false;
                return Err(error);
            }
            submitted.pending = false;
            copied?;
            self.device.check_err()?;
        }
        Ok(submitted.value.take().expect("completed owned upload").1)
    }
}
