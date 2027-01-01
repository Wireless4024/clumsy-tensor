use crate::{
    AllocationKind,
    Capabilities,
    CompletionMode,
    DeviceOptions,
    Error,
    GpuBackend,
    Result,
};
use alloc::{
    borrow::Cow,
    rc::Rc,
    vec::Vec,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
use alloc::{
    collections::VecDeque,
    vec,
};
use clumsy_compute::memory::MemoryValue;
use clumsy_runtime::buf::{
    Access,
    EnqueueGuard,
    RangeAccess,
};
use core::{
    cell::{
        Cell,
        RefCell,
    },
    ffi::CStr,
    fmt,
    marker::PhantomData,
    mem::ManuallyDrop,
    ops::Range,
};
mod capture;
#[cfg(all(test, any(feature = "cuda", feature = "hip")))]
mod event_pool_tests;
mod host_upload;
#[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
mod lend;
mod ranges;
pub use capture::{
    CaptureFrame,
    CapturedGraph,
};
#[cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]
pub use lend::Lent;
#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) use ranges::TransferPermission;
pub use ranges::{
    ReadLease,
    WriteLease,
};

/// Local execution identity. Construct once and retain with Rc; no Arc or
/// thread-safe wrapper is hidden underneath it. No global context resets.
/// ```compile_fail
/// use clumsy_gpu_driver::{Device,GpuBackend};
/// fn require_send<T:Send>() {}
/// fn invalid<B:GpuBackend>() { require_send::<Device<B>>(); }
/// ```
pub struct Device<B: GpuBackend> {
    pub(crate) native: B::Native,
    ordinal: usize,
    capabilities: Capabilities,
    gpu: clumsy_compute::launch::Gpu,
    options: DeviceOptions,
    error: Cell<Option<Error>>,
    live_bytes: Cell<usize>,
    peak_bytes: Cell<usize>,
    // Only observed-complete handles; storing Event here would retain this Device.
    idle_events: RefCell<Vec<B::RawEvent>>,
    #[cfg(feature = "fastrace")]
    pub(crate) trace_id: u64,
    _local: PhantomData<Rc<()>>,
    reservation: Option<crate::DeviceReservation>,
}
impl<B: GpuBackend> fmt::Debug for Device<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(B::BACKEND.name())
            .field("ordinal", &self.ordinal)
            .field("completion", &self.options.completion)
            .finish_non_exhaustive()
    }
}
impl<B: GpuBackend> Device<B> {
    /// Largest total byte extent of live device allocations on this execution
    /// owner since it was opened or this method was last called. The next
    /// interval starts with the allocations that are still live.
    ///
    /// Counts backing once across streams, views and capture replay. Includes
    /// lent allocations while held here, not mappings borrowed from a peer.
    /// This is not physical VRAM use: a successful stream-ordered free ends
    /// the count at submission, and driver overhead and idle native pool
    /// reserves are not allocations. Does not synchronize the device.
    pub fn take_allocation_peak(&self) -> usize {
        self.peak_bytes.replace(self.live_bytes.get())
    }

    /// Enumerate this backend without creating contexts, streams or modules.
    pub fn list() -> Result<Vec<crate::DeviceInfo<usize>>> {
        B::list()
    }
    /// Create an owner using `CLUMSY_GPU_COMPLETION`, read once at initialization.
    /// An unset value selects cooperative completion; invalid values are errors.
    pub fn new(ordinal: usize) -> Result<Rc<Self>> {
        let options = DeviceOptions::from_env()?;
        Self::with_options(ordinal, options)
    }
    /// Create an owner with explicit, immutable completion behavior, without
    /// reading `CLUMSY_GPU_COMPLETION`.
    /// Both constructors honor `CLUMSY_DEVICE_LOCK` before opening the driver;
    /// native resources retain the reservation through their execution owner.
    ///
    /// Retain the default pool's memory when supported, unless CLUMSY_MEMPOOL_RETAIN=0.
    /// Best-effort tuning leaves allocation policy unchanged; opt-out preserves the existing threshold.
    pub fn with_options(ordinal: usize, options: DeviceOptions) -> Result<Rc<Self>> {
        let index = i32::try_from(ordinal).map_err(|_| Error::Invalid("GPU ordinal exceeds i32"))?;
        let reservation = crate::DeviceReservation::from_env(B::BACKEND.name(), index)?;
        let native = B::open(index)?;
        let (capabilities, gpu) = match B::device_properties(&native) {
            Ok(v) => v,
            Err(e) => {
                let _ = unsafe { B::close(&native) };
                return Err(e);
            }
        };
        #[cfg(any(feature = "hip", feature = "cuda"))]
        if capabilities.memory_pools
            && std::env::var_os("CLUMSY_MEMPOOL_RETAIN").as_deref() != Some(std::ffi::OsStr::new("0"))
        {
            let _ = unsafe { B::retain_mempool_memory(&native) };
        }
        #[cfg(clumsy_gpu_activity)]
        crate::profiling::activity::counters::open::<B>(&native, ordinal);
        Ok(Rc::new(Self {
            native,
            ordinal,
            capabilities,
            gpu,
            options,
            error: Cell::new(None),
            live_bytes: Cell::new(0),
            peak_bytes: Cell::new(0),
            idle_events: RefCell::new(Vec::new()),
            #[cfg(feature = "fastrace")]
            trace_id: crate::profiling::gpu::next_id(),
            _local: PhantomData,
            reservation,
        }))
    }
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }
    pub fn options(&self) -> DeviceOptions {
        self.options
    }
    pub fn completion_mode(&self) -> CompletionMode {
        self.options.completion
    }
    pub fn api(&self) -> &'static B::Api {
        B::api(&self.native)
    }
    pub fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }
    /// Device-wide launch facts, probed once when this context opens. Reading
    /// them neither binds a thread nor loads or inspects any kernel image.
    pub fn gpu(&self) -> &clumsy_compute::launch::Gpu {
        &self.gpu
    }
    pub fn attribute(&self, attribute: B::Attribute) -> Result<i32> {
        self.bind_to_thread()?;
        unsafe { B::attribute(&self.native, attribute) }
    }
    pub fn bind_to_thread(&self) -> Result<()> {
        self.check_err()?;
        self.bind_raw()
    }
    /// Cleanup binds even when an earlier destructor left an error to report.
    pub fn bind_raw(&self) -> Result<()> {
        unsafe { B::bind(&self.native) }
    }
    pub fn record_err<T>(&self, result: Result<T>) {
        if let Err(error) = result {
            let previous = self.error.take();
            self.error.set(Some(previous.unwrap_or(error)));
        }
    }
    pub fn check_err(&self) -> Result<()> {
        match self.error.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
    pub fn synchronize_raw(&self) -> Result<()> {
        self.bind_raw()?;
        unsafe { B::device_sync(&self.native) }
    }
    pub fn synchronize(&self) -> Result<()> {
        let done = self.synchronize_raw();
        let deferred = self.check_err();
        done?;
        deferred
    }
    pub fn new_stream(self: &Rc<Self>) -> Result<Rc<Stream<B>>> {
        self.bind_to_thread()?;
        let raw = unsafe { B::stream_create(&self.native)? };
        let stream = Rc::new(Stream {
            raw,
            device: self.clone(),
            owned: true,
            capture_frame: RefCell::new(None),
            queued: RefCell::default(),
            #[cfg(feature = "fastrace")]
            trace: RefCell::new(crate::profiling::gpu::GpuState::new(
                B::BACKEND.name(),
                self.ordinal,
                self.trace_id,
            )),
        });
        #[cfg(feature = "fastrace")]
        crate::profiling::gpu::register(&stream);
        Ok(stream)
    }
    pub fn default_stream(self: &Rc<Self>) -> Rc<Stream<B>> {
        let stream = Rc::new(Stream {
            raw: B::default_stream(),
            device: self.clone(),
            owned: false,
            capture_frame: RefCell::new(None),
            queued: RefCell::default(),
            #[cfg(feature = "fastrace")]
            trace: RefCell::new(crate::profiling::gpu::GpuState::new(
                B::BACKEND.name(),
                self.ordinal,
                self.trace_id,
            )),
        });
        #[cfg(feature = "fastrace")]
        crate::profiling::gpu::register(&stream);
        stream
    }
    /// Acquire before a transfer is enqueued, so allocation cannot fail after
    /// native code takes ownership of its buffers.
    pub(crate) fn acquire_completion_event(self: &Rc<Self>) -> Result<Event<B>> {
        self.bind_to_thread()?;
        let raw = match self.idle_events.borrow_mut().pop() {
            Some(raw) => raw,
            None => unsafe { B::event_create(&self.native, false)? },
        };
        Ok(Event {
            raw,
            device: self.clone(),
            stream: None,
            timing: false,
            reuse: Cell::new(Reuse::Unconfirmed),
        })
    }
    /// Create a dedicated reusable event. For elapsed-time measurements, see [`Self::timing_event`].
    pub fn new_event(self: &Rc<Self>, timing: bool) -> Result<Event<B>> {
        self.bind_to_thread()?;
        let raw = unsafe { B::event_create(&self.native, timing)? };
        Ok(Event {
            raw,
            device: self.clone(),
            stream: None,
            timing,
            reuse: Cell::new(Reuse::Dedicated),
        })
    }
    /// Create a reusable, unrecorded event with timing enabled.
    /// Record two events around work on a stream, then use [`Event::elapsed_ms`]
    /// to wait for the interval or [`Event::try_elapsed_ms`] to poll it.
    pub fn timing_event(self: &Rc<Self>) -> Result<Event<B>> {
        self.new_event(true)
    }
    fn destroy_idle_events(&mut self) -> Result<()> {
        if self.idle_events.get_mut().is_empty() {
            return Ok(());
        }
        self.bind_raw()?;
        let mut result = Ok(());
        for raw in self.idle_events.get_mut().drain(..) {
            result = result.and(unsafe { B::event_destroy(&self.native, raw) });
        }
        result
    }
}
impl<B: GpuBackend> Drop for Device<B> {
    fn drop(&mut self) {
        // Every resource retains this owner. Its release is last, and never a reset.
        if self.reservation.is_some() {
            // A stream destructor need not wait for already-submitted work.
            self.record_err(self.synchronize_raw());
        }
        #[cfg(clumsy_gpu_activity)]
        crate::profiling::activity::counters::close(B::BACKEND, self.ordinal);
        match self.destroy_idle_events() {
            Ok(()) => self.record_err(unsafe { B::close(&self.native) }),
            Err(error) => {
                // An idle handle may still exist. Keep its native context and reservation.
                core::mem::forget(self.reservation.take());
                self.record_err::<()>(Err(error));
            }
        }
        if let Some(error) = self.error.take() {
            #[cfg(any(feature = "hip", feature = "cuda"))]
            std::eprintln!("clumsy GPU unobserved cleanup error: {error}");
            let _ = error;
        }
    }
}

pub(crate) trait QueuedCleanup {
    fn finish(&self);
}

/// One stream and its local execution owner. Buffer accesses require its current
/// stream; exclusive whole buffers can change streams through explicit handoff.
pub struct Stream<B: GpuBackend> {
    raw: B::RawStream,
    device: Rc<Device<B>>,
    owned: bool,
    capture_frame: RefCell<Option<alloc::rc::Weak<RefCell<capture::State<B>>>>>,
    // The task owns its event (and hence this stream), never the reverse.
    queued: RefCell<Vec<alloc::rc::Weak<dyn QueuedCleanup>>>,
    // Raw timing handles belong to this stream. They must not retain Rc owners
    // here: Event -> Stream -> Event would keep the entire device alive.
    #[cfg(feature = "fastrace")]
    pub(crate) trace: RefCell<crate::profiling::gpu::GpuState<B::RawEvent>>,
}
impl<B: GpuBackend> fmt::Debug for Stream<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Stream")
            .field("device", &self.device)
            .field("raw", &self.raw)
            .finish()
    }
}
impl<B: GpuBackend> Stream<B> {
    pub(crate) fn finish_queued(&self) {
        // Payload destructors may themselves queue work. Finish each batch
        // outside the borrow, before allowing any native capture to begin.
        while !self.queued.borrow().is_empty() {
            for cleanup in self.queued.take().into_iter().filter_map(|entry| entry.upgrade()) {
                cleanup.finish();
            }
        }
    }
    pub fn context(&self) -> &Rc<Device<B>> {
        &self.device
    }
    /// Raw handles do not authorize calls outside the backend's unsafe contract.
    pub fn raw(&self) -> B::RawStream {
        self.raw
    }
    pub fn synchronize_raw(&self) -> Result<()> {
        self.device.bind_raw()?;
        unsafe { B::stream_sync(&self.device.native, self.raw) }
    }
    pub fn synchronize(&self) -> Result<()> {
        let done = self.synchronize_raw();
        let deferred = self.device.check_err();
        done?;
        deferred
    }
    pub fn is_capturing(&self) -> Result<bool> {
        self.device.bind_to_thread()?;
        unsafe { B::capturing(&self.device.native, self.raw) }
    }
    /// Allocate an uninitialized typed extent using the owner's fixed policy.
    /// # Safety
    /// Before readback, initialize the requested values with valid T encodings.
    /// Raw GPU use must be submitted on this stream before its owners are dropped.
    pub unsafe fn alloc<T: MemoryValue>(self: &Rc<Self>, len: usize) -> Result<Buffer<B, T>> {
        unsafe { self.alloc_with_kind(len, self.device.capabilities.allocation) }
    }
    /// Explicit stream-ordered allocation. Disabled HIP policy is an error, never
    /// silently changed to synchronous allocation.
    /// # Safety
    /// Same initialization and lifetime requirements as alloc.
    pub unsafe fn alloc_async<T: MemoryValue>(self: &Rc<Self>, len: usize) -> Result<Buffer<B, T>> {
        if self.device.capabilities.allocation != AllocationKind::StreamOrdered {
            return Err(Error::Unsupported(
                "stream-ordered allocation is disabled for this backend/device; see docs/src/backends/hip.md",
            ));
        }
        unsafe { self.alloc_with_kind(len, AllocationKind::StreamOrdered) }
    }
    unsafe fn alloc_with_kind<T: MemoryValue>(
        self: &Rc<Self>,
        len: usize,
        kind: AllocationKind,
    ) -> Result<Buffer<B, T>> {
        self.device.bind_to_thread()?;
        let bytes = extent::<T>(len)?;
        if let Some(allocation) = self.capture_allocation(bytes, align_of::<T>(), kind)? {
            return Ok(Buffer {
                allocation,
                offset: 0,
                len,
                _type: PhantomData,
            });
        }
        if self.is_capturing()? {
            return Err(Error::Unsupported(
                "owned allocations during native graph capture are not supported",
            ));
        }
        let base = if bytes == 0 {
            0
        } else {
            unsafe { B::malloc(&self.device.native, self.raw, bytes, kind)? }
        };
        let allocation = Allocation {
            access: RangeAccess::default(),
            captured: Cell::new(false),
            base,
            bytes,
            kind,
            borrowed: false,
            #[cfg(target_os = "linux")]
            mapping: None,
            stream: self.clone(),
        }
        .share();
        if bytes != 0 && (base % align_of::<T>() as u64 != 0 || base.checked_add(bytes as u64).is_none()) {
            return Err(Error::Invalid(
                "native allocation cannot represent the requested aligned extent",
            ));
        }
        self.record_allocation(&allocation, align_of::<T>());
        Ok(Buffer {
            allocation,
            offset: 0,
            len,
            _type: PhantomData,
        })
    }
    /// Upload borrowed host data. DMA uses an owned staging region, then
    /// completes before returning; no borrowed slice escapes into a queued copy.
    pub fn clone_htod<T: MemoryValue>(self: &Rc<Self>, values: &[T]) -> Result<Buffer<B, T>> {
        let output = unsafe { self.alloc::<T>(values.len())? };
        let mut output = output;
        self.memcpy_htod(&mut output, values)?;
        Ok(output)
    }
    /// Upload borrowed values through owned staging and await their completion.
    /// Values longer than the staging registered for them are uploaded an extent
    /// at a time. The execution owner's completion policy controls the wait. Allocation and
    /// host registration/unregistration can block; pending drop drains submitted work.
    /// Captured static uploads retain the synchronous API's record/replay order.
    /// Retain a [`crate::TransferPool`] and use its equivalent method to reuse
    /// registered staging across calls.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub async fn clone_htod_async<T: MemoryValue>(self: &Rc<Self>, values: &[T]) -> Result<Buffer<B, T>> {
        self.clone_htod_staged(values, |_| Ok(None)).await
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    fn staging(
        self: &Rc<Self>,
        bytes: usize,
        slot: Option<crate::HostSlot<B>>,
    ) -> Result<(crate::TransferPool<B>, Vec<crate::HostSlot<B>>)> {
        if let Some(slot) = slot {
            return Ok((slot.pool(), vec![slot]));
        }
        let pool = crate::TransferPool::temporary(self.clone(), bytes)?;
        let lanes = pool.lanes()?;
        Ok((pool, lanes))
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) async fn clone_htod_staged<T: MemoryValue>(
        self: &Rc<Self>,
        values: &[T],
        reserve: impl FnOnce(usize) -> Result<Option<crate::HostSlot<B>>>,
    ) -> Result<Buffer<B, T>> {
        // SAFETY: the allocation is not published until all bytes are initialized
        // by this upload, or a matching captured static upload is reused.
        let output = unsafe { self.alloc::<T>(values.len())? };
        if self.capture_upload(output.address(), values)? {
            return Ok(output);
        }
        if self.is_capturing()? {
            return Err(Error::Unsupported(
                "host upload during native graph capture is not supported",
            ));
        }
        let bytes = size_of_val(values);
        if bytes != 0 {
            let (pool, mut idle) = self.staging(bytes, reserve(bytes)?)?;
            // SAFETY: valid MemoryValue values have no padding or uninitialized bytes;
            // this view covers exactly the borrowed input, which DMA never reads:
            // each extent is copied into an owned slot before its upload is submitted.
            let source = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), bytes) };
            // SAFETY: u8 can represent every byte and the view spans the complete
            // allocation. The completions own it until initialization finishes.
            let destination = unsafe { output.reinterpret::<u8>()? };
            // One slot's extent is uploaded at a time. With a second slot the
            // next extent is copied into it while this one's upload runs.
            let extent = idle[0].len();
            let mut writing = VecDeque::with_capacity(idle.len());
            let mut next = 0;
            loop {
                while next < bytes
                    && let Some(mut slot) = idle.pop()
                {
                    let range = next..bytes.min(next + extent);
                    slot.truncate(range.len());
                    slot.as_bytes_mut().copy_from_slice(&source[range.clone()]);
                    writing.push_back(pool.upload(slot, destination.slice(range.clone())?)?);
                    next = range.end;
                }
                let Some(written) = writing.pop_front() else {
                    break;
                };
                let (slot, _destination) = written.await?;
                idle.push(slot);
            }
            self.device.check_err()?;
        }
        Ok(output)
    }
    /// Copy borrowed host values into an existing same-stream allocation. The
    /// source is no longer accessed when this call returns successfully.
    pub fn memcpy_htod<T: MemoryValue>(self: &Rc<Self>, output: &mut Buffer<B, T>, values: &[T]) -> Result<()> {
        output.check_stream(self)?;
        self.device.bind_to_thread()?;
        if values.len() > output.len {
            return Err(Error::Invalid("GPU upload exceeds the destination view"));
        }
        output.allocation.access.check(
            Access::Write,
            core::slice::from_ref(&(output.offset..output.offset + size_of_val(values))),
        )?;
        if self.capture_upload(output.address(), values)? {
            return Ok(());
        }
        if self.is_capturing()? {
            return Err(Error::Unsupported(
                "host upload during native graph capture is not supported",
            ));
        }
        let bytes = size_of_val(values);
        if bytes != 0 {
            let mut stage = ManuallyDrop::new(HostStage::<B, T>::new(&self.device, values.len())?);
            // Copy the representation without calling user Clone code after the access check.
            let src = stage.values.spare_capacity_mut()[..values.len()]
                .write_copy_of_slice(values)
                .as_ptr()
                .cast();
            let copied = crate::profiling::copy(self, crate::profiling::Direction::H2D, bytes, || unsafe {
                B::htod(&self.device.native, self.raw, output.address(), src, bytes)
            });
            let completed = self.synchronize_raw();
            if completed.is_ok() {
                drop(ManuallyDrop::into_inner(stage));
            }
            copied?;
            completed?;
            self.device.check_err()?;
        }
        Ok(())
    }
    fn readback_address<T: MemoryValue>(self: &Rc<Self>, source: &Buffer<B, T>, len: usize) -> Result<u64> {
        source.check_stream(self)?;
        if len > source.len {
            return Err(Error::Invalid("GPU readback exceeds the source view"));
        }
        source.allocation.access.check(
            Access::Read,
            core::slice::from_ref(&(source.offset..source.offset + len * size_of::<T>())),
        )?;
        Ok(source.address())
    }
    /// Read initialized device values, completing the host destination before return.
    pub fn memcpy_dtoh<T: MemoryValue>(self: &Rc<Self>, source: &Buffer<B, T>, output: &mut [T]) -> Result<()> {
        let address = self.readback_address(source, output.len())?;
        unsafe { self.download_raw(address, output.as_mut_ptr().cast(), size_of_val(output)) }
    }
    /// Read a whole view into a new vector, blocking until its stream has filled it.
    pub fn clone_dtoh<T: MemoryValue>(self: &Rc<Self>, source: &Buffer<B, T>) -> Result<Vec<T>> {
        let address = self.readback_address(source, source.len)?;
        // The checked view retains initialized T values on this stream.
        unsafe { self.download_vec(address, source.len) }
    }
    /// Await readback into owned staging, then copy into the borrowed destination.
    /// A destination that one staging slot holds is untouched unless the read
    /// completes. A longer one is copied an extent at a time, and a read that
    /// fails or is cancelled may leave the extents it had read.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub async fn memcpy_dtoh_async<T: MemoryValue>(
        self: &Rc<Self>,
        source: &Buffer<B, T>,
        output: &mut [T],
    ) -> Result<()> {
        source.check_stream(self)?;
        if output.len() > source.len {
            return Err(Error::Invalid("GPU readback exceeds the source view"));
        }
        // SAFETY: an initialized T representation is also valid as bytes. The
        // retained view covers only the requested prefix of the source.
        let source = unsafe { source.reinterpret::<u8>()? }.slice(0..size_of_val(output))?;
        let bytes = core::ptr::slice_from_raw_parts_mut(output.as_mut_ptr().cast::<u8>(), size_of_val(output));
        // SAFETY: output owns the complete writable destination for this await,
        // and the source contains the same T representation without conversion.
        unsafe { self.download_raw_async(source, bytes).await }
    }
    /// Read initialized device values with the execution owner's completion policy.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub async fn clone_dtoh_async<T: MemoryValue + Default>(self: &Rc<Self>, source: &Buffer<B, T>) -> Result<Vec<T>> {
        let mut output = vec![T::default(); source.len];
        self.memcpy_dtoh_async(source, &mut output).await?;
        Ok(output)
    }
    /// Await readback into owned staging before writing uninitialized host memory.
    /// The source view is retained through completion, cancellation or a forgotten
    /// future. No DMA writes to dst. Registration/unregistration and pending-drop
    /// cleanup can block.
    /// A source longer than the staging registered for it is read an extent at a
    /// time, each copied to dst as its read completes. A dst that is not as long
    /// as the source is refused before anything is read.
    /// A retained [`crate::TransferPool`] offers the same readback with reusable staging.
    ///
    /// # Safety
    /// The source must contain initialized bytes. Whenever this future is polled,
    /// every byte of dst must be writable, and the bytes must satisfy any
    /// subsequently exposed type. No typed reference to dst is constructed here.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub async unsafe fn download_raw_async(self: &Rc<Self>, source: Buffer<B, u8>, dst: *mut [u8]) -> Result<()> {
        // SAFETY: the caller supplies this source's initialization and the full
        // writable destination required by the shared staged readback path.
        unsafe { self.download_raw_staged(source, dst, |_| Ok(None)).await }
    }
    /// # Safety
    /// The source initialization and writable destination contract is identical
    /// to [`Self::download_raw_async`], regardless of staging ownership.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(crate) async unsafe fn download_raw_staged(
        self: &Rc<Self>,
        source: Buffer<B, u8>,
        dst: *mut [u8],
        reserve: impl FnOnce(usize) -> Result<Option<crate::HostSlot<B>>>,
    ) -> Result<()> {
        source.check_stream(self)?;
        let bytes = source.len();
        if dst.len() != bytes {
            return Err(Error::Invalid("GPU readback destination and source extents differ"));
        }
        if bytes == 0 {
            return Ok(());
        }
        if self.is_capturing()? {
            return Err(Error::Unsupported(
                "host readback during native graph capture is not supported",
            ));
        }
        let (pool, mut idle) = self.staging(bytes, reserve(bytes)?)?;
        // One slot's extent is read at a time. With a second slot the read of
        // the next extent runs while this one is copied out of its slot.
        let extent = idle[0].len();
        // The whole source is leased before its first extent is read, so that
        // nothing writes what a later extent reads.
        drop(source.device_ptr(pool.stream())?);
        let lease = source.lease_read(core::slice::from_ref(&(0..bytes)))?;
        let mut reading = VecDeque::with_capacity(idle.len());
        let mut next = 0;
        loop {
            while next < bytes
                && let Some(mut slot) = idle.pop()
            {
                let range = next..bytes.min(next + extent);
                slot.truncate(range.len());
                reading.push_back((pool.download_leased(slot, lease.slice(range.clone())?)?, range.start));
                next = range.end;
            }
            let Some((read, start)) = reading.pop_front() else {
                break;
            };
            let (slot, _source) = read.await?;
            self.device.check_err()?;
            // SAFETY: completion initialized the owned staging bytes. The extent
            // lies inside dst, which is as long as the source and which the caller
            // keeps writable. Staging is disjoint.
            unsafe {
                core::ptr::copy_nonoverlapping(slot.as_bytes().as_ptr(), dst.cast::<u8>().add(start), slot.len())
            };
            idle.push(slot);
        }
        Ok(())
    }
    /// Read into uninitialized host storage without constructing a typed reference.
    /// # Safety
    /// The readable device extent belongs to this stream, dst is writable for
    /// bytes, and the resulting bytes must satisfy any subsequently exposed type.
    pub unsafe fn download_raw(&self, source: u64, dst: *mut u8, bytes: usize) -> Result<()> {
        // Never give the driver a borrowed destination that could escape on a failed wait.
        let stage = unsafe { self.download_vec::<u8>(source, bytes)? };
        if bytes != 0 {
            unsafe { core::ptr::copy_nonoverlapping(stage.as_ptr(), dst, bytes) };
        }
        Ok(())
    }
    /// Block until this stream has read `len` values into their final host vector.
    /// Unlike [`Self::download_raw`], no copy out of a staging buffer is needed.
    /// The native driver may still stage pageable memory internally.
    ///
    /// # Safety
    /// `source` must remain readable on this stream for `len` initialized, valid
    /// `T` representations, including all required ordering and access guards.
    pub unsafe fn download_vec<T: MemoryValue>(&self, source: u64, len: usize) -> Result<Vec<T>> {
        let bytes = extent::<T>(len)?;
        self.device.bind_to_thread()?;
        if bytes == 0 {
            return Ok(Vec::new());
        }
        if self.is_capturing()? {
            return Err(Error::Unsupported(
                "host readback during native graph capture is not supported",
            ));
        }
        let mut stage = ManuallyDrop::new(HostStage::<B, T>::new(&self.device, len)?);
        let dst = stage.values.as_mut_ptr().cast();
        let copied = crate::profiling::copy(self, crate::profiling::Direction::D2H, bytes, || unsafe {
            B::dtoh(&self.device.native, self.raw, dst, source, bytes)
        });
        self.synchronize_raw()?;
        let mut values = ManuallyDrop::into_inner(stage).values;
        copied?;
        self.device.check_err()?;
        // Only a successful submission and wait initialize the complete spare extent.
        unsafe { values.set_len(len) };
        Ok(values)
    }
    /// Capture the work already submitted, not arbitrary future submissions.
    /// The device retains up to 32 idle handles across its streams after observed completion.
    /// Outstanding events are not limited; drop never polls or waits to fill the cache.
    pub fn record_event(self: &Rc<Self>) -> Result<Event<B>> {
        let mut event = self.device.acquire_completion_event()?;
        event.record(self)?;
        Ok(event)
    }
    /// Record the current stream point as a local future. Later submissions do
    /// not extend its event. Existing synchronous operations are unchanged.
    #[cfg(any(feature = "cuda", feature = "hip", test))]
    #[track_caller]
    pub fn completion(self: &Rc<Self>) -> Result<crate::Completion<B>> {
        self.record_event()?.into_completion()
    }
    /// Insert a GPU-side dependency. This does not change buffer stream ownership.
    pub fn wait_event(&self, event: &Event<B>) -> Result<()> {
        if !Rc::ptr_eq(&self.device, &event.device) {
            return Err(Error::Invalid("event and stream have different execution owners"));
        }
        event.require_recorded()?;
        self.device.bind_to_thread()?;
        // The destination may still be consuming this generation after the
        // producer reports ready. Leave its release to the native driver.
        event.reuse.set(Reuse::Dedicated);
        unsafe { B::stream_wait(&self.device.native, self.raw, event.raw) }
    }
}
impl<B: GpuBackend> Drop for Stream<B> {
    fn drop(&mut self) {
        let done = self
            .device
            .bind_raw()
            .and_then(|()| unsafe { B::stream_sync(&self.device.native, self.raw) });
        #[cfg(feature = "fastrace")]
        if crate::profiling::gpu::close_stream(self.trace.get_mut(), &self.device, self.raw, &done) {
            // A failed event destroy leaves a native resource whose owner must
            // remain valid, just like an uncertain stream completion below.
            let _ = Rc::into_raw(self.device.clone());
        }
        if let Err(error) = done {
            self.device.record_err::<()>(Err(error));
            let _ = Rc::into_raw(self.device.clone());
            return;
        }
        if self.owned {
            self.device
                .record_err(unsafe { B::stream_destroy(&self.device.native, self.raw) });
        }
    }
}

// While a copy can be pending, ManuallyDrop retains both the pageable storage
// and its device even if synchronization fails or submission unwinds.
struct HostStage<B: GpuBackend, T> {
    values: Vec<T>,
    _device: Rc<Device<B>>,
}
impl<B: GpuBackend, T> HostStage<B, T> {
    fn new(device: &Rc<Device<B>>, len: usize) -> Result<Self> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .map_err(|_| Error::Invalid("host staging allocation failed"))?;
        Ok(Self {
            values,
            _device: device.clone(),
        })
    }
}
/// Original device allocation. Every view shares this identity; only this
/// destructor frees its original base, with immutable allocation provenance.
pub struct Allocation<B: GpuBackend> {
    base: u64,
    bytes: usize,
    kind: AllocationKind,
    borrowed: bool,
    /// Set for memory the backend releases by unmapping it, with this word, instead of
    /// freeing it: what [another process lent](Stream::borrow), and on CUDA what this one
    /// [lends](Stream::lend).
    #[cfg(target_os = "linux")]
    mapping: Option<u64>,
    stream: Rc<Stream<B>>,
    access: RangeAccess,
    captured: Cell<bool>,
}
impl<B: GpuBackend> Allocation<B> {
    fn share(self) -> Rc<Self> {
        if !self.borrowed {
            let device = &self.stream.device;
            let live = device.live_bytes.get() + self.bytes;
            device.live_bytes.set(live);
            device.peak_bytes.set(device.peak_bytes.get().max(live));
        }
        Rc::new(self)
    }

    pub fn access(&self) -> &RangeAccess {
        &self.access
    }
    /// Whether a [capture frame](CaptureFrame) retained this allocation. A launch of the
    /// graph it finished may read or write the memory at any later time, so its addresses
    /// are no other owner's to hand out. It stays set once that graph is dropped.
    pub fn captured(&self) -> bool {
        self.captured.get()
    }
    pub fn num_bytes(&self) -> usize {
        self.bytes
    }
    pub fn kind(&self) -> AllocationKind {
        self.kind
    }
}
#[cfg(all(target_os = "linux", feature = "hip"))]
impl<B: GpuBackend> Allocation<B> {
    /// Whether the backend releases this memory by unmapping it.
    pub(crate) fn is_mapping(&self) -> bool {
        self.mapping.is_some()
    }
}
impl<B: GpuBackend> Drop for Allocation<B> {
    fn drop(&mut self) {
        if self.base == 0 {
            return;
        }
        let device = &self.stream.device;
        let prepare = device.bind_raw().and_then(|()| {
            if unsafe { B::capturing(&device.native, self.stream.raw)? } {
                return Err(Error::Unsupported(
                    "cannot release an allocation while its stream is capturing",
                ));
            }
            if self.kind == AllocationKind::Synchronous {
                self.stream.synchronize_raw()
            } else {
                Ok(())
            }
        });
        let result = prepare.and_then(|()| {
            #[cfg(target_os = "linux")]
            if let Some(owner) = self.mapping {
                // SAFETY: the mapping is this allocation's own and its stream has drained.
                return unsafe { B::unshare(&device.native, self.base, self.bytes, owner) };
            }
            unsafe { B::free(&device.native, self.stream.raw, self.base, self.kind) }
        });
        if let Err(error) = result {
            device.record_err::<()>(Err(error));
            let _ = Rc::into_raw(self.stream.clone());
        } else if !self.borrowed {
            device.live_bytes.set(device.live_bytes.get() - self.bytes);
        }
    }
}
/// Typed byte view. Cloning or reinterpreting retains the same allocation, not
/// another native owner. It exposes no host reference to device memory.
pub struct Buffer<B: GpuBackend, T: MemoryValue> {
    allocation: Rc<Allocation<B>>,
    offset: usize,
    len: usize,
    _type: PhantomData<T>,
}
impl<B: GpuBackend, T: MemoryValue> Clone for Buffer<B, T> {
    fn clone(&self) -> Self {
        Self {
            allocation: self.allocation.clone(),
            offset: self.offset,
            len: self.len,
            _type: PhantomData,
        }
    }
}
impl<B: GpuBackend, T: MemoryValue> fmt::Debug for Buffer<B, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Buffer")
            .field("backend", &B::BACKEND.name())
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish()
    }
}
fn extent<T>(len: usize) -> Result<usize> {
    if size_of::<T>() == 0 {
        return Err(Error::Invalid("zero-sized GPU elements are unsupported"));
    }
    len.checked_mul(size_of::<T>())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(Error::Invalid("GPU byte extent overflow"))
}
fn subrange<T>(len: usize, range: Range<usize>) -> Result<(usize, usize)> {
    if range.start > range.end || range.end > len {
        return Err(Error::Invalid("GPU view range is out of bounds"));
    }
    Ok((extent::<T>(range.start)?, range.end - range.start))
}
impl<B: GpuBackend, T: MemoryValue> Buffer<B, T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn num_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }
    /// This view's byte interval relative to the retained root allocation.
    pub fn byte_range(&self) -> Range<usize> {
        self.offset..self.offset + self.num_bytes()
    }
    pub fn allocation(&self) -> &Rc<Allocation<B>> {
        &self.allocation
    }
    pub fn stream(&self) -> &Rc<Stream<B>> {
        &self.allocation.stream
    }
    /// Move exclusive access to another stream of the same concrete device owner.
    /// Records all prior source work and enqueues a destination wait; no payload
    /// copy or host synchronization is added. The reverse handoff orders future
    /// overwrites after the preceding reader, including stream-ordered allocation.
    ///
    /// Only a complete, uniquely owned allocation may move. Clones, owned slices,
    /// reinterpretations and even outstanding Weak allocation references reject
    /// a different stream. Borrowed views/guards prevent mutable access in Rust.
    /// Same-stream requests are no-ops. Nonempty handoff rejects capture; another
    /// concrete device owner is rejected even for an empty allocation.
    /// Allocation kind/base/extent are unchanged; final free uses the new stream.
    /// Keep both streams alive for nonblocking use: last-owner destruction retains
    /// its ordinary draining behavior. Raw launches must finish submitting their
    /// uses on the old stream before handoff, never enqueue through stale pointers.
    /// <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html>
    /// <https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/stream_management.html>
    pub fn handoff(&mut self, stream: &Rc<Stream<B>>) -> Result<()> {
        let Some(allocation) = self.handoff_allocation(stream)? else {
            return Ok(());
        };
        if allocation.bytes != 0 {
            let event = allocation.stream.record_event()?;
            stream.wait_event(&event)?;
        }
        allocation.stream = stream.clone();
        // Native stream waits retain the recorded dependency after event destroy.
        // No other Buffer can legally enqueue a new use on the original stream.
        Ok(())
    }
    /// Complete the source stream point locally before moving exclusive access.
    /// Unlike handoff(), this inserts no wait into the destination stream, so
    /// preparing future weights cannot stall unrelated current computation.
    #[cfg(any(feature = "cuda", feature = "hip", test))]
    pub async fn handoff_completed(&mut self, stream: &Rc<Stream<B>>) -> Result<()> {
        let Some(allocation) = self.handoff_allocation(stream)? else {
            return Ok(());
        };
        if allocation.bytes != 0 {
            allocation.stream.completion()?.await?;
        }
        allocation.stream = stream.clone();
        Ok(())
    }
    fn handoff_allocation(&mut self, stream: &Rc<Stream<B>>) -> Result<Option<&mut Allocation<B>>> {
        if !Rc::ptr_eq(&self.allocation.stream.device, &stream.device) {
            return Err(Error::Invalid("buffer handoff requires the same device owner"));
        }
        if Rc::ptr_eq(&self.allocation.stream, stream) {
            return Ok(None);
        }
        if self.offset != 0 || self.num_bytes() != self.allocation.bytes {
            return Err(Error::Invalid("buffer handoff requires the complete allocation"));
        }
        let allocation = Rc::get_mut(&mut self.allocation)
            .ok_or(Error::Invalid("buffer handoff requires exclusive allocation ownership"))?;
        if allocation.bytes != 0 && (allocation.stream.is_capturing()? || stream.is_capturing()?) {
            return Err(Error::Unsupported("buffer handoff during capture"));
        }
        Ok(Some(allocation))
    }
    pub fn shares_allocation<U: MemoryValue>(&self, other: &Buffer<B, U>) -> bool {
        Rc::ptr_eq(&self.allocation, &other.allocation)
    }
    fn address(&self) -> u64 {
        if self.allocation.base == 0 {
            0
        } else {
            self.allocation.base + self.offset as u64
        }
    }
    /// The largest power of two that divides the device address of this view. It tells
    /// where the view lies and reads nothing of it, so it takes no access and no lease on
    /// the bytes refuses it. A view without an address is aligned for everything.
    pub fn alignment(&self) -> usize {
        1 << self.address().trailing_zeros().min(usize::BITS - 1)
    }
    pub(crate) fn check_stream(&self, stream: &Rc<Stream<B>>) -> Result<()> {
        if Rc::ptr_eq(&self.allocation.stream, stream) {
            Ok(())
        } else {
            Err(Error::Invalid("GPU buffer belongs to another stream"))
        }
    }
    pub fn slice(&self, range: Range<usize>) -> Result<Self> {
        let (offset, len) = subrange::<T>(self.len, range)?;
        Ok(Self {
            allocation: self.allocation.clone(),
            offset: self.offset + offset,
            len,
            _type: PhantomData,
        })
    }
    /// Borrow a view without incrementing the allocation's reference count.
    pub fn view(&self, range: Range<usize>) -> Result<BufferView<'_, B, T>> {
        let (offset, len) = subrange::<T>(self.len, range)?;
        Ok(BufferView {
            buffer: self,
            offset,
            len,
        })
    }
    /// Reinterpret this exact range without copying or converting its bytes.
    /// # Safety
    /// The bytes must be valid U values before readback, and writes through any
    /// alias must preserve the validity required by all subsequently used views.
    pub unsafe fn reinterpret<U: MemoryValue>(&self) -> Result<Buffer<B, U>> {
        let size = size_of::<U>();
        if size == 0 || !self.num_bytes().is_multiple_of(size) || !self.address().is_multiple_of(align_of::<U>() as u64)
        {
            return Err(Error::Invalid(
                "GPU reinterpretation has incompatible alignment or byte extent",
            ));
        }
        Ok(Buffer {
            allocation: self.allocation.clone(),
            offset: self.offset,
            len: self.num_bytes() / size,
            _type: PhantomData,
        })
    }
    /// The guard keeps this view alive through enqueue; raw execution is unsafe.
    pub fn device_ptr(&self, stream: &Rc<Stream<B>>) -> Result<(u64, UseGuard<'_>)> {
        self.check_stream(stream)?;
        let access = self.allocation.access.enqueue(Access::Read, &[self.byte_range()])?;
        stream.retain_captured(&self.allocation);
        Ok((
            self.address(),
            UseGuard {
                active: true,
                _access: Some(access),
                _borrow: PhantomData,
            },
        ))
    }
    pub fn device_ptr_mut(&mut self, stream: &Rc<Stream<B>>) -> Result<(u64, UseGuard<'_>)> {
        self.check_stream(stream)?;
        let access = self.allocation.access.enqueue(Access::Write, &[self.byte_range()])?;
        stream.retain_captured(&self.allocation);
        Ok((
            self.address(),
            UseGuard {
                active: true,
                _access: Some(access),
                _borrow: PhantomData,
            },
        ))
    }
    /// Bind a base address whose kernel accesses only the declared byte ranges.
    /// # Safety
    /// Every access through the returned address must remain inside `ranges`,
    /// relative to this view, with the stated mode, and be enqueued before drop.
    pub unsafe fn device_ptr_ranges(
        &self,
        stream: &Rc<Stream<B>>,
        access: Access,
        ranges: &[Range<usize>],
    ) -> Result<(u64, UseGuard<'_>)> {
        self.check_stream(stream)?;
        let ranges = self.root_ranges(ranges)?;
        let access = self.allocation.access.enqueue(access, &ranges)?;
        stream.retain_captured(&self.allocation);
        Ok((
            self.address(),
            UseGuard {
                active: true,
                _access: Some(access),
                _borrow: PhantomData,
            },
        ))
    }
    fn root_ranges(&self, ranges: &[Range<usize>]) -> Result<Vec<Range<usize>>> {
        ranges
            .iter()
            .map(|range| {
                if range.start > range.end || range.end > self.num_bytes() {
                    return Err(clumsy_runtime::buf::AccessError::Bounds.into());
                }
                Ok(self.offset + range.start..self.offset + range.end)
            })
            .collect()
    }
}
/// A non-owning subview with the same stream and allocation identity.
pub struct BufferView<'a, B: GpuBackend, T: MemoryValue> {
    buffer: &'a Buffer<B, T>,
    offset: usize,
    len: usize,
}
impl<B: GpuBackend, T: MemoryValue> BufferView<'_, B, T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn device_ptr(&self, stream: &Rc<Stream<B>>) -> Result<(u64, UseGuard<'_>)> {
        self.buffer.check_stream(stream)?;
        let start = self.buffer.offset + self.offset;
        let access = self.buffer.allocation.access.enqueue(
            Access::Read,
            core::slice::from_ref(&(start..start + self.len * size_of::<T>())),
        )?;
        stream.retain_captured(&self.buffer.allocation);
        Ok((
            self.buffer.address() + self.offset as u64,
            UseGuard {
                active: true,
                _access: Some(access),
                _borrow: PhantomData,
            },
        ))
    }
}
#[must_use = "retain the pointer's owner until its GPU use is submitted"]
pub struct UseGuard<'a> {
    active: bool,
    _access: Option<EnqueueGuard<'a>>,
    _borrow: PhantomData<&'a ()>,
}
impl UseGuard<'_> {
    pub fn empty() -> Self {
        Self {
            active: false,
            _access: None,
            _borrow: PhantomData,
        }
    }
    pub fn is_empty(&self) -> bool {
        !self.active
    }
}
impl Drop for UseGuard<'_> {
    fn drop(&mut self) {}
}

/// A recorded device point. Rerecording requires mutable ownership, so a future
/// completion can own its event without later work extending that point.
pub struct Event<B: GpuBackend> {
    raw: B::RawEvent,
    device: Rc<Device<B>>,
    stream: Option<Rc<Stream<B>>>,
    timing: bool,
    reuse: Cell<Reuse>,
}
const IDLE_EVENT_LIMIT: usize = 32;
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reuse {
    Idle,
    Unconfirmed,
    Dedicated,
}
impl<B: GpuBackend> Event<B> {
    #[cfg(any(feature = "cuda", feature = "hip", test))]
    pub(crate) fn track_cleanup(&self, cleanup: alloc::rc::Weak<dyn QueuedCleanup>) {
        let stream = self.stream.as_ref().expect("recorded completion event");
        let mut queued = stream.queued.borrow_mut();
        queued.retain(|entry| entry.strong_count() != 0);
        queued.push(cleanup);
    }
    // A fresh recording invalidates any previous readiness. A timing handle,
    // GPU-side wait or native error is never returned to the ordinary pool.
    fn observe(&self, state: Reuse) {
        if self.reuse.get() != Reuse::Dedicated {
            self.reuse.set(state);
        }
    }
    fn sync_raw(&self) -> Result<()> {
        let result = unsafe { B::event_sync(&self.device.native, self.raw) };
        self.observe(if result.is_ok() { Reuse::Idle } else { Reuse::Dedicated });
        result
    }
    #[cfg(any(feature = "cuda", feature = "hip", test))]
    pub(crate) fn completion_mode(&self) -> CompletionMode {
        self.device.completion_mode()
    }
    fn require_recorded(&self) -> Result<()> {
        if self.stream.is_some() {
            Ok(())
        } else {
            Err(Error::Invalid("GPU event has not been recorded"))
        }
    }
    pub fn record(&mut self, stream: &Rc<Stream<B>>) -> Result<()> {
        if !Rc::ptr_eq(&self.device, &stream.device) {
            return Err(Error::Invalid("event and stream have different execution owners"));
        }
        self.device.bind_to_thread()?;
        if stream.is_capturing()? {
            return Err(Error::Unsupported(
                "ordinary completion events during capture are not supported",
            ));
        }
        if let Err(error) = unsafe { B::event_record(&self.device.native, self.raw, stream.raw) } {
            self.reuse.set(Reuse::Dedicated);
            return Err(error);
        }
        if self.stream.as_ref().is_some_and(|prior| !Rc::ptr_eq(prior, stream)) {
            self.reuse.set(Reuse::Dedicated);
        } else {
            self.observe(Reuse::Unconfirmed);
        }
        self.stream = Some(stream.clone());
        Ok(())
    }
    pub fn query(&self) -> Result<bool> {
        self.require_recorded()?;
        self.device.bind_to_thread()?;
        let result = unsafe { B::event_query(&self.device.native, self.raw) };
        self.observe(match result {
            Ok(true) => Reuse::Idle,
            Ok(false) => Reuse::Unconfirmed,
            Err(_) => Reuse::Dedicated,
        });
        result
    }
    pub fn synchronize(&self) -> Result<()> {
        self.require_recorded()?;
        self.device.bind_to_thread()?;
        self.sync_raw()
    }
    /// Consume a recorded event so no caller can rerecord a pending completion.
    #[cfg(any(feature = "cuda", feature = "hip", test))]
    #[track_caller]
    pub fn into_completion(self) -> Result<crate::Completion<B>> {
        self.require_recorded()?;
        Ok(crate::Completion::new(self))
    }
    /// Wait for both recorded points and measure device time between them.
    pub fn elapsed_ms(&self, end: &Self) -> Result<f32> {
        if !Rc::ptr_eq(&self.device, &end.device) || !self.timing || !end.timing {
            return Err(Error::Invalid(
                "elapsed time requires timing events from the same device owner",
            ));
        }
        self.synchronize()?;
        end.synchronize()?;
        unsafe { B::event_elapsed(&self.device.native, self.raw, end.raw) }
    }
    /// Query both recorded points and return their device interval when ready.
    ///
    /// Neither event is synchronized. `None` means at least one point is still
    /// pending; invalid owners, unrecorded or non-timing events remain errors.
    /// The result is an interval between stream markers, including scheduling
    /// gaps and contention, rather than an isolated kernel execution time.
    pub fn try_elapsed_ms(&self, end: &Self) -> Result<Option<f32>> {
        if !Rc::ptr_eq(&self.device, &end.device) || !self.timing || !end.timing {
            return Err(Error::Invalid(
                "elapsed time requires timing events from the same device owner",
            ));
        }
        self.require_recorded()?;
        end.require_recorded()?;
        self.device.bind_to_thread()?;
        let start_ready = unsafe { B::event_query(&self.device.native, self.raw) }?;
        let end_ready = unsafe { B::event_query(&self.device.native, end.raw) }?;
        if !start_ready || !end_ready {
            return Ok(None);
        }
        unsafe { B::event_elapsed(&self.device.native, self.raw, end.raw) }.map(Some)
    }
}
#[cfg(any(feature = "cuda", feature = "hip", test))]
impl<B: GpuBackend> crate::completion::Fence for Event<B> {
    fn query(&self) -> Result<bool> {
        self.query()
    }
    fn wait(&self) -> Result<()> {
        let done = self.drain();
        let deferred = self.device.check_err();
        done?;
        deferred
    }
    fn drain(&self) -> Result<()> {
        self.require_recorded()?;
        self.device.bind_raw()?;
        self.sync_raw()
    }
    fn record_error(&self, error: Error) {
        self.device.record_err::<()>(Err(error));
    }
}
impl<B: GpuBackend> Drop for Event<B> {
    fn drop(&mut self) {
        if self.reuse.get() == Reuse::Idle {
            let mut idle = self.device.idle_events.borrow_mut();
            if idle.len() < IDLE_EVENT_LIMIT && idle.try_reserve(1).is_ok() {
                idle.push(self.raw);
                return;
            }
        }
        if let Err(e) = self.device.bind_raw() {
            self.device.record_err::<()>(Err(e));
            let _ = Rc::into_raw(self.device.clone());
            return;
        }
        self.device
            .record_err(unsafe { B::event_destroy(&self.device.native, self.raw) });
    }
}

/// Native executable owner. Catalogue selection, ABI validation and compilation
/// stay in clumsy-kernels. Image bytes and device remain owned until unload.
pub struct Module<B: GpuBackend> {
    raw: B::RawModule,
    device: Rc<Device<B>>,
    image: Option<Cow<'static, [u8]>>,
}
impl<B: GpuBackend> Module<B> {
    /// # Safety
    /// image must be trusted native code for this backend/device. Metadata alone
    /// cannot prove the image's initialization or kernel memory-safety contracts.
    /// Supply the complete native representation; CUDA PTX text must include a
    /// trailing NUL because the native module-loading API receives no byte length.
    pub unsafe fn load(device: &Rc<Device<B>>, image: impl Into<Cow<'static, [u8]>>) -> Result<Self> {
        unsafe { Self::load_from(device, &mut image.into()) }
    }
    /// Transfer image storage only after a successful native load. On error the
    /// caller retains its exact bytes for retry; on success the source is empty.
    /// Static slices stay borrowed and owned vectors move without copying.
    /// # Safety
    /// The same trusted-code and kernel lifetime contracts as [`Self::load`].
    pub unsafe fn load_from(device: &Rc<Device<B>>, image: &mut Cow<'static, [u8]>) -> Result<Self> {
        device.bind_to_thread()?;
        unsafe { Self::load_from_bound(device, image) }
    }
    /// Load and transfer the image as in [`Self::load_from`], without checking
    /// deferred errors or rebinding the device. This separates binding errors
    /// from the native loader's result.
    /// # Safety
    /// The image must satisfy [`Self::load`]'s trusted-code contract. The caller
    /// must have successfully called [`Device::bind_to_thread`] on this device
    /// and kept its context current on this thread up to the load.
    pub unsafe fn load_from_bound(device: &Rc<Device<B>>, image: &mut Cow<'static, [u8]>) -> Result<Self> {
        if image.is_empty() {
            return Err(Error::Invalid("empty GPU module image"));
        }
        let raw = unsafe { B::module_load(&device.native, image.as_ptr().cast())? };
        Ok(Self {
            raw,
            device: device.clone(),
            image: Some(core::mem::take(image)),
        })
    }
    /// Retained image storage, borrowed without copying, valid through this owner.
    pub fn image(&self) -> &[u8] {
        self.image.as_deref().expect("module retains its image until drop")
    }
    pub fn raw(&self) -> B::RawModule {
        self.raw
    }
    pub fn device(&self) -> &Rc<Device<B>> {
        &self.device
    }
    /// A raw handle is usable only while this module remains owned.
    pub fn function(&self, name: &CStr) -> Result<B::RawFunction> {
        self.device.bind_to_thread()?;
        unsafe { B::function(&self.device.native, self.raw, name) }
    }
}
impl<B: GpuBackend> Drop for Module<B> {
    fn drop(&mut self) {
        let result = self
            .device
            .synchronize_raw()
            .and_then(|()| unsafe { B::module_unload(&self.device.native, self.raw) });
        if let Err(error) = result {
            self.device.record_err::<()>(Err(error));
            core::mem::forget(self.image.take());
            let _ = Rc::into_raw(self.device.clone());
        }
    }
}
