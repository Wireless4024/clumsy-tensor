//! Bounded reusable host staging and asynchronous file ranges into a pooled Tensor.
//! Storage/codec validation stays here; names, groups and admission belong to NN.
use super::host::Slot;
use super::{
    PooledAllocation,
    TensorPool,
};
use crate::file_io::{
    IoError,
    IoOptions,
    IoReport,
};
use crate::{
    DType,
    Device,
    DynLayout,
    Result,
    Storage,
    StorageFormat,
    Tensor,
};
use anyhow::ensure;
use clumsy_compute::encoding::{
    FP8_GRID_HEADER_BYTES,
    Fp8BlockLayout,
    QuantizedFormat,
};
use clumsy_runtime::{
    buf::ReadBuffers,
    fs::{
        File,
        FixedIo,
        Metadata,
        ReadRequest,
        RegisteredBuffers,
        read_batch,
    },
};
use futures_util::StreamExt;

/// All reusable host slots are still owned by producers or outstanding requests.
/// No invalid Tensor is published; retry after their real I/O has completed.
#[derive(Debug)]
pub struct HostBufferCapacity;
impl core::fmt::Display for HostBufferCapacity {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("host buffers are still leased; release a producer or await outstanding I/O before retrying")
    }
}
impl std::error::Error for HostBufferCapacity {}
pub use HostBufferCapacity as FileLoadCapacity;

/// A validated source generation and its destination in a tensor allocation.
/// File keys are cloned from the archive, never reopened or adopted by a loader.
#[derive(Clone)]
pub struct FileRange {
    pub file: File,
    pub expected: Metadata,
    /// Requested by the archive, not inferred from the portable staging route.
    pub options: IoOptions,
    pub offset: u64,
    pub destination: core::ops::Range<usize>,
    pub format: StorageFormat,
}
/// One complete E4M3FN value assembled from separate code and scale file ranges.
/// Block headers are generated from layout; tensorwide scales occupy the first
/// four header bytes, followed by twelve zeroed reserved bytes. Block scale ranges
/// may contain UE8M0 bytes at the native scale offset, expanding in place to F32.
#[derive(Clone, Copy, Debug)]
pub enum Fp8FileRegion {
    Block { offset: usize, layout: Fp8BlockLayout },
    Tensor { offset: usize, values: usize },
}
impl Fp8FileRegion {
    fn offset(self) -> usize {
        match self {
            Self::Block { offset, .. } | Self::Tensor { offset, .. } => offset,
        }
    }
    fn block(self) -> Option<(usize, Fp8BlockLayout)> {
        match self {
            Self::Block { offset, layout } => Some((offset, layout)),
            Self::Tensor { .. } => None,
        }
    }
    fn format(self) -> QuantizedFormat {
        match self {
            Self::Block { layout, .. } => QuantizedFormat::BlockScaledF8E4M3FN(layout),
            Self::Tensor { .. } => QuantizedFormat::ScaledF8E4M3FN,
        }
    }
    fn values(self) -> Result<usize> {
        match self {
            Self::Block { layout, .. } => Ok(layout.values()?),
            Self::Tensor { values, .. } => Ok(values),
        }
    }
    fn destination(self) -> Result<core::ops::Range<usize>> {
        let bytes = match self {
            Self::Block { layout, .. } => layout.byte_len()?,
            Self::Tensor { values, .. } => QuantizedFormat::ScaledF8E4M3FN.bytes_for_shape(&[values])?,
        };
        let end = self
            .offset()
            .checked_add(bytes)
            .ok_or(crate::TensorError::StorageBounds)?;
        Ok(self.offset()..end)
    }
    fn ranges(self) -> Result<(core::ops::Range<usize>, core::ops::Range<usize>)> {
        let whole = self.destination()?;
        let payload = whole.start + self.format().header_bytes();
        let scales = match self {
            Self::Block { layout, .. } => whole.start + layout.scale_offset()?..whole.end,
            Self::Tensor { .. } => whole.start..whole.start + 4,
        };
        Ok((payload..payload + self.values()?, scales))
    }
    fn ue8m0_scales(self) -> Result<Option<core::ops::Range<usize>>> {
        match self.block() {
            Some((offset, layout)) => {
                self.destination()?;
                let start = offset + layout.scale_offset()?;
                Ok(Some(start..start + layout.scale_count()?))
            }
            None => Ok(None),
        }
    }
    fn validate_fragment(self, offset: usize, bytes: &[u8]) -> Result<()> {
        if let Some((_, layout)) = self.block() {
            layout.validate_fragment(offset, bytes)?;
        } else {
            let end = offset
                .checked_add(bytes.len())
                .ok_or(crate::TensorError::StorageBounds)?;
            ensure!(
                end <= self.destination()?.len() && ((offset == 0 && bytes.len() == 4) || offset >= 16),
                "tensorwide FP8 source fragment overlaps reserved header bytes or exceeds its value"
            );
            if offset == 0 {
                let mut header = [0u8; 16];
                header[..4].copy_from_slice(bytes);
                QuantizedFormat::ScaledF8E4M3FN.validate_header_bytes(&header)?;
            }
        }
        Ok(())
    }
}
struct Part<'a> {
    source: &'a FileRange,
    local: usize,
    bytes: usize,
    expand_scales: bool,
    spare: Option<Slot>,
}
impl Part<'_> {
    fn output_bytes(&self) -> usize {
        self.bytes * if self.expand_scales { 4 } else { 1 }
    }
    fn destination(&self) -> core::ops::Range<usize> {
        let start = self.source.destination.start + self.local * if self.expand_scales { 4 } else { 1 };
        start..start + self.output_bytes()
    }
    fn request(mut self, buffer: Slot, buffers: &HostBuffers) -> Result<ReadRequest<Self, Slot>> {
        let buffer = if self.expand_scales {
            let (input, spare) = buffer.split_at(self.bytes)?;
            self.spare = Some(spare);
            input
        } else {
            buffer
        };
        let file = self.source.file.clone();
        let offset = self.source.offset + self.local as u64;
        let expected = self.source.expected;
        Ok(ReadRequest::new(self, file, offset, buffer)
            .checked(expected)
            .registered(buffers.registration(), FixedIo::Prefer))
    }
    fn complete(mut self, buffer: Slot) -> Result<(Self, Slot)> {
        let mut buffer = if let Some(spare) = self.spare.take() {
            buffer.join(spare)?
        } else {
            buffer
        };
        if self.expand_scales {
            crate::bytes::expand_ue8m0_scales(&mut buffer.bytes_mut()[..self.output_bytes()])?;
        }
        Ok((self, buffer))
    }
}
fn parts<'a>(ranges: &'a [FileRange], capacity: usize, encoded: &[Fp8FileRegion]) -> Result<Vec<Part<'a>>> {
    let mut parts = Vec::new();
    for source in ranges {
        let bytes = source.destination.len();
        if bytes == 0 {
            continue;
        }
        let mut expand_scales = false;
        if source.format == StorageFormat::Dense(DType::F8E8M0FNU) {
            for region in encoded {
                if region.ue8m0_scales()?.as_ref() == Some(&source.destination) {
                    expand_scales = true;
                    break;
                }
            }
        }
        let unit = match source.format {
            StorageFormat::Dense(dtype) => dtype.size_in_bytes(),
            StorageFormat::Encoded(crate::QuantizedFormat::BlockScaledF8E4M3FN(_)) => 4,
            StorageFormat::Encoded(encoding) => encoding.block_bytes(),
        };
        let header = match source.format {
            StorageFormat::Encoded(encoding) => encoding.header_bytes(),
            _ => 0,
        };
        let (first, maximum) = chunk_bytes(unit, header, capacity / if expand_scales { 4 } else { 1 })?;
        let parallel = bytes
            .saturating_sub(header)
            .div_ceil(source.file.read_concurrency())
            .div_ceil(unit)
            * unit;
        let chunk = maximum.min(parallel.max(unit));
        let first = (header + (first - header).min(chunk)).min(bytes);
        parts.push(Part {
            source,
            local: 0,
            bytes: first,
            expand_scales,
            spare: None,
        });
        for local in (first..bytes).step_by(chunk) {
            parts.push(Part {
                source,
                local,
                bytes: chunk.min(bytes - local),
                expand_scales,
                spare: None,
            });
        }
    }
    Ok(parts)
}
fn observe_read(
    read: &clumsy_runtime::fs::IoCompletion<Part<'_>, Slot>,
    observe: &mut impl FnMut(IoReport, bool),
) -> IoReport {
    let report = IoReport::from_read(read.key.source.options, read);
    observe(report, read.result.is_err());
    report
}
/// Split final backing into disjoint destinations, then restore it only after all
/// exact reads and representation checks succeed. Gaps retain zero-filled leases.
pub(super) async fn read_host_regions(
    buffers: &HostBuffers,
    mut host: Slot,
    ranges: &[FileRange],
    encoded: &[Fp8FileRegion],
    mut observe: impl FnMut(IoReport, bool),
) -> Result<Slot> {
    host.bytes_mut().fill(0);
    for region in encoded {
        if let Some((offset, layout)) = region.block() {
            host.bytes_mut()[offset..offset + FP8_GRID_HEADER_BYTES].copy_from_slice(&layout.header()?);
        }
    }
    let parts = parts(ranges, host.len(), encoded)?;
    let mut tail = host;
    let mut cursor = 0;
    let mut regions = Vec::new();
    let mut requests = Vec::new();
    for part in parts {
        let start = part.destination().start;
        if start > cursor {
            let (gap, rest) = tail.split_at(start - cursor)?;
            regions.push((cursor, gap));
            tail = rest;
        }
        let (region, rest) = tail.split_at(part.output_bytes())?;
        tail = rest;
        cursor = start + part.output_bytes();
        requests.push(part.request(region, buffers)?);
    }
    regions.push((cursor, tail));
    let mut reads = read_batch(requests);
    while let Some(read) = reads.next().await {
        let report = observe_read(&read, &mut observe);
        read.result.map_err(|error| IoError::new(report, error.to_string()))?;
        let (part, buffer) = read.key.complete(read.buffer)?;
        validate_part(&part, buffer.bytes(), encoded)?;
        regions.push((part.destination().start, buffer));
    }
    regions.sort_by_key(|(at, _)| *at);
    let mut regions = regions.into_iter().map(|(_, region)| region);
    let mut host = regions.next().expect("final backing retains at least its tail");
    for region in regions {
        host = host.join(region)?;
    }
    for region in encoded {
        region.format().validate_bytes(&host.bytes()[region.destination()?])?;
    }
    Ok(host)
}

fn validate_part(part: &Part<'_>, bytes: &[u8], encoded: &[Fp8FileRegion]) -> Result<()> {
    if !part.expand_scales {
        part.source.format.validate_chunk(bytes, part.local)?;
    }
    let destination = part.destination();
    for region in encoded {
        let whole = region.destination()?;
        if destination.start >= whole.start && destination.end <= whole.end {
            region.validate_fragment(destination.start - whole.start, bytes)?;
            break;
        }
    }
    Ok(())
}

/// One upload stream for an existing execution owner, shared by retained weights
/// and bounded disk staging. It owns no host payload and creates no executor.
#[derive(Clone)]
pub struct UploadStream {
    pub(super) device: Device,
    pub(super) kind: UploadKind,
}
#[derive(Clone)]
pub(super) enum UploadKind {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda(std::rc::Rc<clumsy_gpu_driver::Stream<clumsy_gpu_driver::Cuda>>),
    #[cfg(feature = "hip")]
    Hip(std::rc::Rc<clumsy_gpu_driver::Stream<clumsy_gpu_driver::Hip>>),
}
impl UploadStream {
    pub fn new(device: Device, dedicated: bool) -> Result<Self> {
        crate::capture::reject("upload stream setup inside capture")?;
        let kind = match &device {
            Device::Cpu => {
                let _ = dedicated;
                UploadKind::Cpu
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(d) => UploadKind::Cuda(if dedicated {
                d.context().new_stream()?
            } else {
                d.stream().clone()
            }),
            #[cfg(feature = "hip")]
            Device::Hip(d) => UploadKind::Hip(if dedicated {
                d.context().new_stream()?
            } else {
                d.stream().clone()
            }),
            #[cfg(feature = "dynamic")]
            Device::Dynamic(_) => anyhow::bail!("registered host upload streams require a native backend"),
        };
        Ok(Self { device, kind })
    }
    pub fn uses_copy_stream(&self) -> bool {
        match (&self.kind, &self.device) {
            #[cfg(feature = "cuda")]
            (UploadKind::Cuda(stream), Device::Cuda(device)) => !std::rc::Rc::ptr_eq(stream, device.stream()),
            #[cfg(feature = "hip")]
            (UploadKind::Hip(stream), Device::Hip(device)) => !std::rc::Rc::ptr_eq(stream, device.stream()),
            _ => false,
        }
    }
    pub fn synchronize(&self) -> Result<()> {
        match &self.kind {
            UploadKind::Cpu => Ok(()),
            #[cfg(feature = "cuda")]
            UploadKind::Cuda(stream) => Ok(stream.synchronize()?),
            #[cfg(feature = "hip")]
            UploadKind::Hip(stream) => Ok(stream.synchronize()?),
        }
    }
}

/// Local host regions shared by file reads, producers and GPU readback.
/// CUDA/HIP register each mapping once at setup; file registration is lazy and
/// independent. A registration unavailable on the current ring permits ordinary I/O.
/// Setup and native allocation can block; file and DMA completion are awaitable.
/// Owners remain local. Exhaustion fails without growing or allocating more slots.
pub struct HostBuffers {
    pub(super) device: Device,
    slot_bytes: usize,
    allocated_bytes: usize,
    file_registration: std::cell::OnceCell<RegisteredBuffers>,
    pub(super) kind: Buffers,
}
pub use HostBuffers as FileLoadBuffers;
pub(super) enum Buffers {
    Cpu(ReadBuffers),
    #[cfg(feature = "cuda")]
    Cuda(clumsy_gpu_driver::TransferPool<clumsy_gpu_driver::Cuda>),
    #[cfg(feature = "hip")]
    Hip(clumsy_gpu_driver::TransferPool<clumsy_gpu_driver::Hip>),
}
impl HostBuffers {
    pub fn new(device: Device, slot_bytes: usize, slots: usize) -> Result<Self> {
        Self::create(device, slot_bytes, slots, false)
    }
    /// Reuse staging on one dedicated upload stream of the existing GPU owner.
    /// CPU storage is unchanged. Registration/stream setup can block.
    pub fn with_copy_stream(device: Device, slot_bytes: usize, slots: usize) -> Result<Self> {
        Self::create(device, slot_bytes, slots, true)
    }
    fn create(device: Device, slot_bytes: usize, slots: usize, _copy_stream: bool) -> Result<Self> {
        Self::on_stream(&UploadStream::new(device, _copy_stream)?, slot_bytes, slots)
    }
    pub fn on_stream(upload: &UploadStream, slot_bytes: usize, slots: usize) -> Result<Self> {
        Self::over(upload, ReadBuffers::new(slot_bytes, slots)?)
    }
    /// Independent exact leases on a single backing, in 8 KiB units. Unlike
    /// numbered slots, the count depends on live lengths and fragmentation.
    /// `bytes` must be a multiple of 8 KiB; `limit` bounds one request.
    pub fn regions(device: Device, bytes: usize, limit: usize) -> Result<Self> {
        Self::over(&UploadStream::new(device, false)?, ReadBuffers::regions(bytes, limit)?)
    }
    /// Register the original mappings. A gang supplies a registration-only
    /// view here; its credits remain the only source of leases.
    pub(crate) fn over(upload: &UploadStream, memory: ReadBuffers) -> Result<Self> {
        let slot_bytes = memory.slot_bytes();
        let allocated_bytes = memory.stats().allocated_bytes;
        let kind = match &upload.kind {
            UploadKind::Cpu => Buffers::Cpu(memory),
            #[cfg(feature = "cuda")]
            UploadKind::Cuda(stream) => Buffers::Cuda(clumsy_gpu_driver::TransferPool::over(stream.clone(), memory)?),
            #[cfg(feature = "hip")]
            UploadKind::Hip(stream) => Buffers::Hip(clumsy_gpu_driver::TransferPool::over(stream.clone(), memory)?),
        };
        Ok(Self {
            device: upload.device.clone(),
            slot_bytes,
            allocated_bytes,
            file_registration: Default::default(),
            kind,
        })
    }
    pub(crate) fn registration(&self) -> &RegisteredBuffers {
        self.file_registration.get_or_init(|| match &self.kind {
            Buffers::Cpu(pool) => RegisteredBuffers::new(pool.allocations()),
            #[cfg(feature = "cuda")]
            Buffers::Cuda(pool) => RegisteredBuffers::new(pool.allocations()),
            #[cfg(feature = "hip")]
            Buffers::Hip(pool) => RegisteredBuffers::new(pool.allocations()),
        })
    }
    pub(crate) fn registered(&self) -> Option<&RegisteredBuffers> {
        self.file_registration.get()
    }
    fn upload_stream(&self) -> UploadStream {
        let kind = match &self.kind {
            Buffers::Cpu(_) => UploadKind::Cpu,
            #[cfg(feature = "cuda")]
            Buffers::Cuda(pool) => UploadKind::Cuda(pool.stream().clone()),
            #[cfg(feature = "hip")]
            Buffers::Hip(pool) => UploadKind::Hip(pool.stream().clone()),
        };
        UploadStream {
            device: self.device.clone(),
            kind,
        }
    }
    /// Share these allocations with the other native backend. All views share
    /// one byte budget and exclusive leases; `allocated_bytes` is not additive.
    /// Each backend registers each mapping once while any of its views remain.
    /// Release all leases before sharing. CUDA/HIP dual registration depends on
    /// platform support and setup can block or fail.
    /// Failure never substitutes a second host allocation plus a CPU copy.
    /// The peer uses its device's compute stream, suitable for readback and upload.
    ///
    /// ```no_run
    /// # #[cfg(all(feature="cuda", feature="hip"))]
    /// # async fn example(input:&clumsy_tensor::Tensor) -> clumsy_tensor::Result<()> {
    /// use clumsy_tensor::{Device,HostBuffers};
    /// // input belongs to CUDA. Prepare once, outside the transfer loop.
    /// let source=HostBuffers::new(input.device().to_owned(),1024*1024,2)?;
    /// let target=source.share_with(Device::hip(0)?)?;
    /// let output = source.transfer(input, &target).await?;
    /// // For a contiguous dense input, read/inspect/re-upload only its view:
    /// let host = source.download::<f32>(input).await?;
    /// let first=host.as_slice().first().copied();
    /// let count=host.len();
    /// let packed = host.rebind(&target)?.upload(&[count]).await?;
    /// # let _=(output,first,packed);
    /// # Ok(())
    /// # }
    /// ```
    pub fn share_with(&self, device: Device) -> Result<Self> {
        crate::capture::reject("host staging inside capture")?;
        #[cfg(all(feature = "cuda", feature = "hip"))]
        {
            let kind = match (&self.kind, &device) {
                (Buffers::Cuda(pool), Device::Hip(device)) => Buffers::Hip(pool.share_with(device.stream().clone())?),
                (Buffers::Hip(pool), Device::Cuda(device)) => Buffers::Cuda(pool.share_with(device.stream().clone())?),
                _ => anyhow::bail!("shared host registration requires CUDA and HIP"),
            };
            Ok(Self {
                device,
                slot_bytes: self.slot_bytes,
                allocated_bytes: self.allocated_bytes,
                file_registration: Default::default(),
                kind,
            })
        }
        #[cfg(not(all(feature = "cuda", feature = "hip")))]
        {
            let _ = device;
            anyhow::bail!("shared host registration requires CUDA and HIP")
        }
    }
    pub fn device(&self) -> crate::DeviceRef<'_> {
        self.device.as_ref()
    }
    #[cfg_attr(
        all(feature = "cuda", feature = "hip"),
        expect(
            clippy::await_holding_refcell_ref,
            reason = "the source storage read guard excludes aliased writes between DMA chunks"
        )
    )]
    pub(crate) async fn copy_allocation(&self, storage: &Storage, target: &Self) -> Result<crate::storage::Allocation> {
        ensure!(
            storage.device().same_device(&self.device()),
            "readback buffer device owner mismatch"
        );
        ensure!(
            !self.uses_copy_stream(),
            "readback requires buffers on the source compute stream"
        );
        #[cfg(all(feature = "cuda", feature = "hip"))]
        {
            use crate::storage::{
                Allocation,
                copy_native_shared,
            };
            match (&*storage.read_encoded()?, &self.kind, &target.kind, &target.device) {
                (Allocation::Cuda(value), Buffers::Cuda(source), Buffers::Hip(destination), Device::Hip(device)) => {
                    let data = copy_native_shared(value.data.as_ref(), source, destination, device.stream()).await?;
                    return Ok(Allocation::Hip(crate::HipAllocation {
                        data,
                        device: device.clone(),
                    }));
                }
                (Allocation::Hip(value), Buffers::Hip(source), Buffers::Cuda(destination), Device::Cuda(device)) => {
                    let data = copy_native_shared(value.data.as_ref(), source, destination, device.stream()).await?;
                    return Ok(Allocation::Cuda(crate::CudaAllocation {
                        data,
                        device: device.clone(),
                    }));
                }
                _ => {}
            }
        }
        let _ = target;
        anyhow::bail!("buffered device transfer requires shared CUDA/HIP views")
    }
    pub fn uses_copy_stream(&self) -> bool {
        match (&self.kind, &self.device) {
            #[cfg(feature = "cuda")]
            (Buffers::Cuda(pool), Device::Cuda(device)) => !std::rc::Rc::ptr_eq(pool.stream(), device.stream()),
            #[cfg(feature = "hip")]
            (Buffers::Hip(pool), Device::Hip(device)) => !std::rc::Rc::ptr_eq(pool.stream(), device.stream()),
            _ => false,
        }
    }
    /// Explicit cleanup boundary, not used while normally polling an upload.
    /// Cancellation must drain this stream before releasing its byte reservation.
    pub fn synchronize(&self) -> Result<()> {
        match &self.kind {
            Buffers::Cpu(_) => Ok(()),
            #[cfg(feature = "cuda")]
            Buffers::Cuda(pool) => Ok(pool.stream().synchronize()?),
            #[cfg(feature = "hip")]
            Buffers::Hip(pool) => Ok(pool.stream().synchronize()?),
        }
    }
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }
    // Pack complete parts, including any expanded scales, without charging the
    // unused end of a window to a variable-size arena. Each part fits by itself.
    async fn import_window(&self, sizes: impl Iterator<Item = usize>, pending: &mut Vec<Upload>) -> Result<Slot> {
        let mut bytes = 0;
        for size in sizes {
            if size > self.slot_bytes - bytes {
                break;
            }
            bytes += size;
        }
        assert!(bytes > 0, "a nonempty import window must fit at least one part");
        if let Some(slot) = self.try_acquire_slot(bytes)? {
            return Ok(slot);
        }
        if pending.is_empty() {
            return Err(FileLoadCapacity.into());
        }
        for upload in pending.drain(..) {
            upload.wait().await?;
        }
        self.try_acquire_slot(bytes)?.ok_or_else(|| FileLoadCapacity.into())
    }
    pub fn peak_checked_out(&self) -> usize {
        match &self.kind {
            Buffers::Cpu(pool) => pool.stats().peak_checked_out,
            #[cfg(feature = "cuda")]
            Buffers::Cuda(pool) => pool.stats().peak_checked_out,
            #[cfg(feature = "hip")]
            Buffers::Hip(pool) => pool.stats().peak_checked_out,
        }
    }
    pub fn checked_out(&self) -> usize {
        match &self.kind {
            Buffers::Cpu(pool) => pool.stats().checked_out,
            #[cfg(feature = "cuda")]
            Buffers::Cuda(pool) => pool.stats().checked_out,
            #[cfg(feature = "hip")]
            Buffers::Hip(pool) => pool.stats().checked_out,
        }
    }
}
/// Uninitialized final storage with validated shape/encoding metadata. No readable
/// Tensor is exposed until every chunk has been read, validated and copied. Drop
/// during uncertain DMA disarms recycling; the transfer retains native owners.
pub struct FileImport {
    block: PooledAllocation,
    layout: DynLayout,
    format: StorageFormat,
    bytes: usize,
    #[cfg(any(feature = "cuda", feature = "hip"))]
    return_recycler: Option<std::rc::Weak<std::cell::RefCell<super::State>>>,
}
impl TensorPool {
    /// Allocate/reuse final backing within the caller's remaining physical budget.
    /// This preparation is synchronous (including the existing HIP allocator).
    pub fn prepare_file_import(
        &self,
        format: StorageFormat,
        dims: &[usize],
        device: &Device,
        available: usize,
    ) -> Result<FileImport> {
        self.prepare_file_import_capacity(format, dims, device, format.bytes_for_shape(dims)?, available)
    }
    /// Keep a compact logical payload while charging the complete reusable backing.
    /// Extra capacity requires raw U8 storage and is initialized without host I/O.
    pub fn prepare_file_import_capacity(
        &self,
        format: StorageFormat,
        dims: &[usize],
        device: &Device,
        capacity: usize,
        available: usize,
    ) -> Result<FileImport> {
        crate::capture::reject("file import inside capture")?;
        ensure!(
            cfg!(target_endian = "little"),
            "asynchronous file import requires native little-endian representation"
        );
        let layout = DynLayout::contiguous(dims)?;
        let bytes = format.bytes_for_shape(dims)?;
        Ok(FileImport {
            block: self.acquire_payload(format, bytes, capacity, device, available)?,
            layout,
            format,
            bytes,
            #[cfg(any(feature = "cuda", feature = "hip"))]
            return_recycler: None,
        })
    }
}
impl FileImport {
    pub fn num_bytes(&self) -> usize {
        self.bytes
    }
    /// Establish compute-to-upload ordering before unrelated compute is enqueued.
    /// The final backing remains unpublished and cannot recycle on the wrong
    /// stream. read() also performs this idempotently for standalone consumers.
    pub fn prepare_upload(&mut self, buffers: &FileLoadBuffers) -> Result<()> {
        self.prepare_on(&buffers.upload_stream())
    }
    /// Establish allocation ordering before concurrent compute is submitted.
    pub fn prepare_on(&mut self, upload: &UploadStream) -> Result<()> {
        ensure!(
            self.block.device().same_device(&upload.device.as_ref()),
            "upload owner mismatch"
        );
        if self.num_bytes() == 0 {
            return Ok(());
        }
        match &upload.kind {
            UploadKind::Cpu => {}
            #[cfg(feature = "cuda")]
            UploadKind::Cuda(stream) => {
                let data = self.block.cuda_mut()?.data.as_mut().expect("nonempty import");
                if !std::rc::Rc::ptr_eq(data.stream(), stream) {
                    ensure!(
                        self.return_recycler.is_none(),
                        "file import already selected another upload stream"
                    );
                    data.handoff(stream)?;
                    self.return_recycler = Some(core::mem::take(&mut self.block.recycler));
                }
            }
            #[cfg(feature = "hip")]
            UploadKind::Hip(stream) => {
                let data = self.block.hip_mut()?.data.as_mut().expect("nonempty import");
                if !std::rc::Rc::ptr_eq(data.stream(), stream) {
                    ensure!(
                        self.return_recycler.is_none(),
                        "file import already selected another upload stream"
                    );
                    data.handoff(stream)?;
                    self.return_recycler = Some(core::mem::take(&mut self.block.recycler));
                }
            }
        }
        Ok(())
    }
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub(super) async fn return_to_owner(&mut self) -> Result<()> {
        if self.return_recycler.is_none() {
            return Ok(());
        }
        match self.block.device().to_owned() {
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => {
                self.block
                    .cuda_mut()?
                    .data
                    .as_mut()
                    .expect("nonempty import")
                    .handoff_completed(device.stream())
                    .await?
            }
            #[cfg(feature = "hip")]
            Device::Hip(device) => {
                self.block
                    .hip_mut()?
                    .data
                    .as_mut()
                    .expect("nonempty import")
                    .handoff_completed(device.stream())
                    .await?
            }
            _ => unreachable!("only native buffers can select an upload stream"),
        }
        self.block.recycler = self.return_recycler.take().unwrap();
        Ok(())
    }
    /// Empty values need no staging allocation, file operation or upload.
    pub fn finish_empty(self) -> Result<Tensor> {
        ensure!(
            self.num_bytes() == 0,
            "nonempty file import requires complete initialization"
        );
        // SAFETY: the logical payload is empty (checked above) and `acquire_payload` zeroed any raw U8 capacity tail.
        Tensor::from_storage(
            unsafe { Storage::pooled_format(self.format, self.block) },
            self.layout,
            0,
        )
    }
    /// Initialize the already-admitted destination from retained registered bytes.
    /// Completion releases upload aliases before returning backing to its owner.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub async fn upload_pinned(mut self, source: &super::PinnedTensor) -> Result<Tensor> {
        let recycler = core::mem::take(&mut self.block.recycler);
        source
            .copy_to(&mut self.block, self.format, &self.layout.dims().collect::<Vec<_>>())
            .await?;
        self.block.recycler = recycler;
        self.return_to_owner().await?;
        // SAFETY: `copy_to` checked owner, format and shape and awaited the upload of the validated pinned payload,
        // `acquire_payload` zeroed any capacity tail, and `return_to_owner` reordered the block onto its owner stream.
        Tensor::from_storage(
            unsafe { Storage::pooled_format(self.format, self.block) },
            self.layout,
            0,
        )
    }
    /// Retained pageable bytes preserve explicit legacy/CPU source choices.
    pub async fn upload_bytes(mut self, bytes: &[u8]) -> Result<Tensor> {
        let (_, native) = super::import::validate(bytes, self.format, &self.layout.dims().collect::<Vec<_>>())?;
        let recycler = core::mem::take(&mut self.block.recycler);
        match self.block.allocation_mut() {
            // SAFETY: `native.len()` equals `self.bytes`, which `acquire_payload` bounded by this exclusively leased
            // block's size; the borrowed source is separate host memory.
            crate::storage::Allocation::Cpu(value) => unsafe {
                core::ptr::copy_nonoverlapping(native.as_ptr(), value.as_mut_ptr(), native.len());
            },
            #[cfg(feature = "cuda")]
            crate::storage::Allocation::Cuda(value) => {
                if let Some(data) = &mut value.data {
                    data.stream().clone().memcpy_htod(data, &native)?;
                }
            }
            #[cfg(feature = "hip")]
            crate::storage::Allocation::Hip(value) => {
                if let Some(data) = &mut value.data {
                    data.stream().clone().memcpy_htod(data, &native)?;
                }
            }
            #[cfg(feature = "dynamic")]
            crate::storage::Allocation::Dynamic(value) => {
                // SAFETY: FileImport owns an unpublished exclusive allocation.
                unsafe {
                    value.write(&native).await?;
                }
            }
        }
        self.block.recycler = recycler;
        #[cfg(any(feature = "cuda", feature = "hip"))]
        self.return_to_owner().await?;
        // SAFETY: `validate` checked `native`, which was fully copied (or enqueued on the block's stream) before
        // `return_to_owner` reordered the block onto its owner stream; `acquire_payload` zeroed any capacity tail.
        Tensor::from_storage(
            unsafe { Storage::pooled_format(self.format, self.block) },
            self.layout,
            0,
        )
    }
    /// Read into reusable slots, validate complete scalar/block chunks, and copy
    /// directly into final backing. `observe` runs locally after each read outcome;
    /// cancellation may leave an unobserved worker completion, never ready data.
    /// The runtime must return the same initialized byte lease and exact progress.
    pub async fn read(
        self,
        buffers: &FileLoadBuffers,
        file: &File,
        offset: u64,
        observe: impl FnMut(IoReport, bool),
    ) -> Result<Tensor> {
        let range = FileRange {
            file: file.clone(),
            expected: file.metadata().await?,
            options: IoOptions::default(),
            offset,
            destination: 0..self.num_bytes(),
            format: self.format,
        };
        self.read_ranges(buffers, &[range], observe).await
    }
    /// Fill one allocation from ordered file ranges. Gaps and unused tail are
    /// zeroed; packing requires dense U8 backing. Each reusable staging slot is
    /// split into disjoint requests, yielded by the runtime in completion order.
    /// Completed regions upload while later regions read. At most two slots per
    /// native import are leased; one-slot configurations drain before reuse.
    /// No readable Tensor exists until every read, validation and upload succeeds.
    pub async fn read_ranges(
        self,
        buffers: &FileLoadBuffers,
        ranges: &[FileRange],
        observe: impl FnMut(IoReport, bool),
    ) -> Result<Tensor> {
        self.read_encoded_parts(buffers, ranges, &[], observe).await
    }
    /// Assemble checked FP8 payload/scale pairs through the same bounded file
    /// staging and upload pipeline. Headers and padding are initialized before
    /// publication. Scales must be finite and positive, except full-row
    /// activation scales, which also permit zero.
    pub async fn read_encoded_parts(
        mut self,
        buffers: &FileLoadBuffers,
        ranges: &[FileRange],
        encoded: &[Fp8FileRegion],
        mut observe: impl FnMut(IoReport, bool),
    ) -> Result<Tensor> {
        crate::capture::reject("file import inside capture")?;
        ensure!(
            self.block.device().same_device(&buffers.device.as_ref()),
            "file staging owner mismatch"
        );
        let bytes = self.num_bytes();
        validate_encoded_parts(bytes, self.format, ranges, encoded)?;
        ensure!(
            encoded.iter().all(|region| region.block().is_none()) || buffers.slot_bytes >= FP8_GRID_HEADER_BYTES,
            "file slot cannot contain a complete FP8 header"
        );
        let mut parts = parts(ranges, buffers.slot_bytes, encoded)?.into_iter();
        self.prepare_upload(buffers)?;
        // Cancellation must not recycle backing retained by any submitted DMA.
        let recycler = core::mem::take(&mut self.block.recycler);
        let mut end = 0;
        for range in ranges {
            if end < range.destination.start {
                super::import::zero_range(&mut self.block, end..range.destination.start)?;
            }
            end = range.destination.end;
        }
        if end < bytes {
            super::import::zero_range(&mut self.block, end..bytes)?;
        }
        let mut pending: Vec<Upload> = Vec::new();
        while !parts.as_slice().is_empty() {
            let mut tail = buffers
                .import_window(parts.as_slice().iter().map(Part::output_bytes), &mut pending)
                .await?;
            let mut requests = Vec::new();
            while tail.len() != 0 {
                let part = parts.next().unwrap();
                let (region, rest) = tail.split_at(part.output_bytes())?;
                tail = rest;
                requests.push(part.request(region, buffers)?);
            }
            drop(tail);
            let mut reads = read_batch(requests);
            let mut previous = core::mem::take(&mut pending);
            while let Some(read) = reads.next().await {
                let report = observe_read(&read, &mut observe);
                read.result.map_err(|error| IoError::new(report, error.to_string()))?;
                let (part, buffer) = read.key.complete(read.buffer)?;
                validate_part(&part, buffer.bytes(), encoded)?;
                // A new slot's first read overlaps the previous slot's uploads.
                // Drain that older slot before retaining another upload window.
                for upload in previous.drain(..) {
                    upload.wait().await?;
                }
                if let Some(upload) = upload_region(buffer, &mut self.block, part.destination())? {
                    pending.push(upload);
                }
            }
        }
        let mut headers = encoded.iter().filter_map(|region| region.block()).peekable();
        while headers.peek().is_some() {
            let mut tail = buffers
                .import_window(headers.clone().map(|_| FP8_GRID_HEADER_BYTES), &mut pending)
                .await?;
            let mut staged = Vec::new();
            while tail.len() != 0 {
                let (offset, layout) = headers.next().unwrap();
                let (mut header, rest) = tail.split_at(FP8_GRID_HEADER_BYTES)?;
                tail = rest;
                header.bytes_mut().copy_from_slice(&layout.header()?);
                staged.push((header, offset..offset + FP8_GRID_HEADER_BYTES));
            }
            drop(tail);
            for upload in pending.drain(..) {
                upload.wait().await?;
            }
            for (header, destination) in staged {
                if let Some(upload) = upload_region(header, &mut self.block, destination)? {
                    pending.push(upload);
                }
            }
        }
        for upload in pending {
            upload.wait().await?;
        }
        self.block.recycler = recycler;
        #[cfg(any(feature = "cuda", feature = "hip"))]
        self.return_to_owner().await?;
        // SAFETY: gaps and tails were zeroed (`zero_range`, `acquire_payload`), each range was read exactly and checked
        // by `validate_part`, FP8 headers come from their validated layouts, and every upload was awaited before the
        // block returned to its owner stream.
        Tensor::from_storage(
            unsafe { Storage::pooled_format(self.format, self.block) },
            self.layout,
            0,
        )
    }
}
enum Upload {
    #[cfg(feature = "cuda")]
    Cuda(clumsy_gpu_driver::OwnedTransfer<clumsy_gpu_driver::Cuda>),
    #[cfg(feature = "hip")]
    Hip(clumsy_gpu_driver::OwnedTransfer<clumsy_gpu_driver::Hip>),
}
impl Upload {
    async fn wait(self) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(pending) => {
                drop(pending.await?);
                Ok(())
            }
            #[cfg(feature = "hip")]
            Self::Hip(pending) => {
                drop(pending.await?);
                Ok(())
            }
        }
    }
}
fn upload_region(
    host: Slot,
    block: &mut PooledAllocation,
    destination: core::ops::Range<usize>,
) -> Result<Option<Upload>> {
    match host {
        Slot::Cpu(buffer) => {
            // SAFETY: the slot was split to exactly `destination.len()` bytes, `validate_encoded_parts` keeps every
            // destination inside the block, and `cpu_mut` gives exclusive access to a block disjoint from the slot.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    buffer.as_bytes().as_ptr(),
                    block.cpu_mut()?.as_mut_ptr().add(destination.start),
                    destination.len(),
                );
            }
            Ok(None)
        }
        #[cfg(feature = "cuda")]
        Slot::Cuda(host) => {
            let buffer = block
                .cuda()?
                .data
                .as_ref()
                .expect("nonempty import")
                .slice(destination)?;
            Ok(Some(Upload::Cuda(host.pool().upload(host, buffer)?)))
        }
        #[cfg(feature = "hip")]
        Slot::Hip(host) => {
            let buffer = block
                .hip()?
                .data
                .as_ref()
                .expect("nonempty import")
                .slice(destination)?;
            Ok(Some(Upload::Hip(host.pool().upload(host, buffer)?)))
        }
    }
}
pub(super) fn validate_ranges(bytes: usize, backing: StorageFormat, ranges: &[FileRange]) -> Result<()> {
    let mut end = 0;
    for FileRange {
        expected,
        options,
        offset,
        destination: range,
        format,
        ..
    } in ranges
    {
        options.validate()?;
        ensure!(
            range.start >= end && range.start <= range.end && range.end <= bytes,
            "file import ranges overlap or exceed destination"
        );
        ensure!(
            expected.is_file
                && offset
                    .checked_add(range.len() as u64)
                    .is_some_and(|end| end <= expected.length && end <= i64::MAX as u64),
            "file import exceeds source extent"
        );
        match format {
            StorageFormat::Dense(dtype) => {
                let width = dtype.storage_bytes(1).ok_or(crate::TensorError::StorageBounds)?;
                ensure!(
                    range.len().is_multiple_of(width),
                    "file range contains a partial scalar"
                );
                format.bytes_for_shape(&[range.len() / width])?;
            }
            StorageFormat::Encoded(encoding) => {
                encoding.values_for_bytes(range.len())?;
            }
        }
        end = range.end;
    }
    ensure!(
        matches!(backing, StorageFormat::Dense(DType::U8))
            || ranges.len() == 1 && ranges[0].destination == (0..bytes) && ranges[0].format == backing,
        "split file imports require dense U8 storage"
    );
    Ok(())
}
pub(super) fn validate_encoded_parts(
    bytes: usize,
    backing: StorageFormat,
    ranges: &[FileRange],
    encoded: &[Fp8FileRegion],
) -> Result<()> {
    if encoded.is_empty() {
        return validate_ranges(bytes, backing, ranges);
    }
    validate_ranges(bytes, StorageFormat::Dense(DType::U8), ranges)?;
    let mut end = 0;
    for region in encoded {
        let whole = region.destination()?;
        ensure!(
            whole.start >= end && whole.end <= bytes && whole.start.is_multiple_of(16),
            "FP8 regions overlap, exceed destination, or misalign their header"
        );
        let (payload, scales) = region.ranges()?;
        let ue8m0_scales = region.ue8m0_scales()?;
        let (mut found_payload, mut found_scales) = (false, false);
        for source in ranges {
            if source.destination == payload && source.format == StorageFormat::Dense(DType::F8E4M3FN) {
                ensure!(!found_payload, "duplicate FP8 payload range");
                found_payload = true;
            } else if (source.destination == scales && source.format == StorageFormat::Dense(DType::F32))
                || (ue8m0_scales.as_ref() == Some(&source.destination)
                    && source.format == StorageFormat::Dense(DType::F8E8M0FNU))
            {
                ensure!(!found_scales, "duplicate FP8 scale range");
                found_scales = true;
            } else {
                ensure!(
                    source.destination.end <= whole.start || source.destination.start >= whole.end,
                    "file range overlaps an FP8 header, padding, or compound source"
                );
            }
        }
        ensure!(
            found_payload && found_scales,
            "FP8 import requires complete payload and scale ranges"
        );
        end = whole.end;
    }
    match backing {
        StorageFormat::Dense(DType::U8) => {}
        StorageFormat::Encoded(format) => {
            ensure!(
                encoded.len() == 1
                    && encoded[0].offset() == 0
                    && encoded[0].format() == format
                    && encoded[0].destination()? == (0..bytes),
                "FP8 source regions do not match encoded backing"
            );
        }
        _ => anyhow::bail!("compound FP8 import requires FP8 or packed U8 backing"),
    }
    Ok(())
}
fn chunk_bytes(unit: usize, header: usize, capacity: usize) -> Result<(usize, usize)> {
    ensure!(
        unit != 0 && capacity >= unit,
        "file slot cannot contain one complete scalar/encoding block"
    );
    ensure!(capacity >= header, "file slot cannot contain a complete encoded header");
    // Only the first part contains a header. Every later offset is block-aligned
    // relative to the payload, not relative to the allocation base.
    Ok((header + (capacity - header) / unit * unit, capacity / unit * unit))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn streaming_encoded_chunks_validate_payload_without_repeated_header() {
        assert_eq!(chunk_bytes(32, 4, 36).unwrap(), (36, 32));
        assert_eq!(chunk_bytes(24, 36, 60).unwrap(), (60, 48));
        assert_eq!(
            chunk_bytes(24, 36, 36).unwrap(),
            (36, 24),
            "header-only first slot is valid"
        );
        assert!(chunk_bytes(24, 36, 35).is_err());
        let fp8 = StorageFormat::Encoded(crate::QuantizedFormat::ScaledF8E4M3FN);
        let mut first = [0u8; 17];
        first[..4].copy_from_slice(&0.5f32.to_le_bytes());
        assert!(fp8.validate_chunk(&first, 0).is_ok());
        assert!(fp8.validate_chunk(&[0x38], first.len()).is_ok());

        let format = StorageFormat::Encoded(crate::QuantizedFormat::Q8_0);
        let mut block = [0u8; 34];
        block[..2].copy_from_slice(&crate::F16::from_f32(2.).to_bits().to_le_bytes());
        let next = block.len();
        assert!(format.validate_chunk(&block, 0).is_ok());
        assert!(format.validate_chunk(&block, next).is_ok());
        assert!(
            format.validate_chunk(&block[1..], next).is_err(),
            "second payload must be block-aligned"
        );
        assert!(
            format.validate_chunk(&block, next + 1).is_err(),
            "later offsets must be block-aligned"
        );
        block[..2].copy_from_slice(&crate::F16::from_f32(f32::NAN).to_bits().to_le_bytes());
        assert!(
            format.validate_chunk(&block, next).is_err(),
            "invalid later payload must reject import"
        );
    }
}
