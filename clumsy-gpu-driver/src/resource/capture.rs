//! Reuse one prepared resource sequence while capturing ordinary kernel launches.
//! The stream holds only a weak scope reference; retained allocations own the
//! stream as usual. Dropping a partial frame always leaves native capture.
use super::*;
use crate::ExecutableGraph;

enum Entry<B: GpuBackend> {
    Allocation {
        allocation: Rc<Allocation<B>>,
        alignment: usize,
    },
    Upload {
        address: u64,
        bytes: Vec<u8>,
    },
}
pub(super) struct State<B: GpuBackend> {
    entries: Vec<Entry<B>>,
    cursor: Option<usize>,
    retained: Vec<Rc<Allocation<B>>>,
    checks: Vec<(Buffer<B, u32>, &'static str)>,
}
impl<B: GpuBackend> Stream<B> {
    /// True during both resource recording and capture of the recorded sequence.
    pub fn has_capture_frame(&self) -> bool {
        self.frame().is_some()
    }
    fn frame(&self) -> Option<Rc<RefCell<State<B>>>> {
        self.capture_frame.borrow().as_ref().and_then(alloc::rc::Weak::upgrade)
    }
    pub(super) fn capture_allocation(
        &self,
        bytes: usize,
        alignment: usize,
        kind: AllocationKind,
    ) -> Result<Option<Rc<Allocation<B>>>> {
        let Some(frame) = self.frame() else {
            return Ok(None);
        };
        let mut state = frame.borrow_mut();
        let Some(cursor) = state.cursor else {
            return Ok(None);
        };
        let Some(Entry::Allocation {
            allocation,
            alignment: expected,
        }) = state.entries.get(cursor)
        else {
            return Err(Error::Invalid("capture allocation sequence changed"));
        };
        if allocation.bytes != bytes || *expected != alignment || allocation.kind != kind {
            return Err(Error::Invalid("capture allocation signature changed"));
        }
        let allocation = allocation.clone();
        state.cursor = Some(cursor + 1);
        Ok(Some(allocation))
    }
    pub(super) fn record_allocation(&self, allocation: &Rc<Allocation<B>>, alignment: usize) {
        if let Some(frame) = self.frame() {
            allocation.captured.set(true);
            frame.borrow_mut().entries.push(Entry::Allocation {
                allocation: allocation.clone(),
                alignment,
            });
        }
    }
    pub(super) fn capture_upload<T: MemoryValue>(&self, address: u64, values: &[T]) -> Result<bool> {
        let Some(frame) = self.frame() else {
            return Ok(false);
        };
        let mut state = frame.borrow_mut();
        let bytes = unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)) };
        if let Some(cursor) = state.cursor {
            let Some(Entry::Upload {
                address: expected,
                bytes: saved,
            }) = state.entries.get(cursor)
            else {
                return Err(Error::Invalid("capture upload sequence changed"));
            };
            if *expected != address || saved != bytes {
                return Err(Error::Invalid("capture static upload changed"));
            }
            state.cursor = Some(cursor + 1);
            Ok(true)
        } else {
            state.entries.push(Entry::Upload {
                address,
                bytes: bytes.to_vec(),
            });
            Ok(false)
        }
    }
    pub(super) fn retain_captured(&self, allocation: &Rc<Allocation<B>>) {
        if let Some(frame) = self.frame() {
            let mut state = frame.borrow_mut();
            if state.cursor.is_some() {
                allocation.captured.set(true);
                state.retained.push(allocation.clone());
            }
        }
    }
    /// During resource capture, check this one-word status after every graph
    /// launch instead of reading it back here. Returns false outside capture:
    /// the caller must perform its ordinary immediate validation in that case.
    /// The captured operation must initialize status on EVERY launch, not via
    /// an immutable preparation upload. Provisional outputs remain unpublished
    /// until the graph's launch succeeds.
    pub fn defer_zero_check(self: &Rc<Self>, status: &Buffer<B, u32>, error: &'static str) -> Result<bool> {
        status.check_stream(self)?;
        if status.len() != 1 {
            return Err(Error::Invalid("captured status must contain one U32"));
        }
        let Some(frame) = self.frame() else {
            return Ok(false);
        };
        let mut state = frame.borrow_mut();
        if state.cursor.is_none() {
            return Ok(false);
        }
        status.allocation.captured.set(true);
        state.checks.push((status.clone(), error));
        Ok(true)
    }
}

/// Record allocations and immutable host uploads from an already-warmed operation,
/// then bind that identical resource sequence during native capture.
///
/// This is a local, exclusive stream scope. Do not interleave unrelated work on
/// the stream, publish provisional outputs, or change static upload bytes between
/// recording and capture. Changing inputs belong in separately allocated buffers,
/// updated outside capture. No allocator or metadata upload occurs during capture.
pub struct CaptureFrame<B: GpuBackend> {
    stream: Rc<Stream<B>>,
    state: Rc<RefCell<State<B>>>,
    capturing: bool,
}
impl<B: GpuBackend> CaptureFrame<B> {
    /// Whether this stream is recording resources or rebinding them during capture.
    /// Both phases must request the same allocation sequence.
    pub fn is_active(stream: &Stream<B>) -> bool {
        stream.frame().is_some()
    }
    pub fn record(stream: &Rc<Stream<B>>) -> Result<Self> {
        if stream.frame().is_some() || stream.is_capturing()? {
            return Err(Error::Invalid("capture resource scope is already active"));
        }
        let state = Rc::new(RefCell::new(State {
            entries: Vec::new(),
            cursor: None,
            retained: Vec::new(),
            checks: Vec::new(),
        }));
        *stream.capture_frame.borrow_mut() = Some(Rc::downgrade(&state));
        Ok(Self {
            stream: stream.clone(),
            state,
            capturing: false,
        })
    }
    /// Re-execute the warmed operation to capture it with the recorded addresses.
    /// # Safety
    /// Recorded allocations may be rebound and overwritten. No earlier result
    /// may be concurrently read or written outside this operation. Kernel launches
    /// retain their ordinary unsafe addressing and initialization contracts.
    pub unsafe fn begin_capture(&mut self) -> Result<()> {
        if self.capturing {
            return Err(Error::Invalid("resource frame is already capturing"));
        }
        self.stream.synchronize()?;
        self.stream.begin_capture(B::CAPTURE_THREAD_LOCAL)?;
        self.state.borrow_mut().cursor = Some(0);
        self.capturing = true;
        Ok(())
    }
    /// End capture even after an operation error. On success the returned graph
    /// retains every recorded allocation and every Buffer accessed during capture.
    pub fn finish(mut self) -> Result<CapturedGraph<B>> {
        if !self.capturing {
            return Err(Error::Invalid("resource frame has not begun capture"));
        }
        let graph = self.stream.end_capture();
        self.capturing = false;
        *self.stream.capture_frame.borrow_mut() = None;
        let mut state = self.state.borrow_mut();
        if state.cursor != Some(state.entries.len()) {
            return Err(Error::Invalid("capture resource sequence was not fully consumed"));
        }
        let graph = graph?.instantiate()?;
        graph.upload(&self.stream)?;
        let mut allocations = core::mem::take(&mut state.retained);
        for entry in state.entries.drain(..) {
            if let Entry::Allocation { allocation, .. } = entry {
                allocations.push(allocation);
            }
        }
        Ok(CapturedGraph {
            graph,
            _allocations: allocations,
            checks: core::mem::take(&mut state.checks),
            stream: self.stream.clone(),
        })
    }
}
impl<B: GpuBackend> Drop for CaptureFrame<B> {
    fn drop(&mut self) {
        if self.capturing {
            self.stream.context().record_err(self.stream.end_capture());
        }
        *self.stream.capture_frame.borrow_mut() = None;
    }
}
/// Resource-owning native graph. Modules and pointers not obtained from a Buffer
/// remain external. Field order drains/destroys the executable before its buffers.
pub struct CapturedGraph<B: GpuBackend> {
    graph: ExecutableGraph<B>,
    _allocations: Vec<Rc<Allocation<B>>>,
    checks: Vec<(Buffer<B, u32>, &'static str)>,
    stream: Rc<Stream<B>>,
}
impl<B: GpuBackend> CapturedGraph<B> {
    /// Registered device statuses are checked after execution, before success
    /// is returned. A failure may leave provisional output buffers overwritten.
    /// # Safety
    /// Retain external modules/raw addresses, keep dynamic input contents valid,
    /// and serialize conflicting accesses with this stream until completion.
    pub unsafe fn launch(&self) -> Result<()> {
        if self
            ._allocations
            .iter()
            .any(|allocation| allocation.access.has_leases())
        {
            return Err(clumsy_runtime::buf::AccessError::Busy.into());
        }
        unsafe {
            self.graph.launch(&self.stream)?;
        }
        for (status, error) in &self.checks {
            let mut value = [0u32];
            self.stream.memcpy_dtoh(status, &mut value)?;
            if !clumsy_compute::KernelStatus::from_raw(value[0]).is_success() {
                return Err(Error::Invalid(error));
            }
        }
        Ok(())
    }
}
