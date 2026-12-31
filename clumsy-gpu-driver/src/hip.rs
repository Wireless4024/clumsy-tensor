//! HIP runtime leaves. Ordinary allocations use hipMalloc/hipFree until
//! stream-ordered allocation is requalified; explicit force override: docs/src/backends/hip.md.
pub use crate::sys::hip::api;
use crate::{
    AllocationKind,
    Capabilities,
    Error,
    GpuBackend,
    Result,
    sys::hip as sys,
};
use alloc::{
    borrow::ToOwned,
    string::String,
};
use core::ffi::{
    CStr,
    c_void,
};
#[cfg(target_os = "linux")]
mod dma_buf;
mod gpu;
#[derive(Debug)]
pub struct Hip;
impl crate::backend::sealed::Sealed for Hip {}
pub struct Native {
    pub(crate) ordinal: i32,
    api: &'static sys::Api,
}
pub type Context = crate::Device<Hip>;
pub type Stream = crate::Stream<Hip>;
pub type Buffer<T> = crate::Buffer<Hip, T>;
pub type Graph = crate::Graph<Hip>;
pub type ExecutableGraph = crate::ExecutableGraph<Hip>;
// Normalize native enums from either checked-in or SDK-generated bindings.
#[allow(clippy::unnecessary_cast)]
pub fn check(code: sys::hipError_t) -> Result<()> {
    if code == sys::hipError_t_hipSuccess {
        Ok(())
    } else {
        Err(Error::Native {
            api: crate::NativeApi::Driver(clumsy_compute::launch::Backend::Hip),
            code: code as u32,
        })
    }
}
/// The first runtime, as `hipRuntimeGetVersion` counts releases, whose process holds none of
/// the memory it [borrowed](crate::Stream::borrow) once it has let go of it: ROCm 7.12.0. An
/// older one keeps that memory allocated until the borrowing process ends. On a `gfx1201`
/// card the lender of 256 MiB had none of it back from a borrower that let go and stayed
/// with ROCm 7.2.4 and with 7.10.0 and 7.11.0, whose runtimes count themselves as 7.2, and
/// all of it with 7.12.0, 7.13.0, 7.14.0 and 7.14.1
/// ([#129](https://github.com/Wireless4024/clumsy-tensor/issues/129)). The borrower's runtime
/// decides it whatever the lender's is: a borrower on 7.2.4 that stayed gave back none of
/// what a lender on 7.14.1 lent, and one on 7.14.1 gave back what a lender on 7.2.4 lent.
/// `hip_has_back_what_a_staying_borrower_gives` in `tests/lend.rs` holds the loaded runtime
/// to what this says of it.
#[cfg(target_os = "linux")]
const GIVES_BACK: i32 = 71_200_000;
fn runtime_version(api: &sys::Api) -> Result<i32> {
    let mut version = 0;
    unsafe {
        check(api.hipRuntimeGetVersion(&mut version))?;
    }
    Ok(version)
}
#[cfg(target_os = "linux")]
fn card_address(api: &sys::Api, ordinal: i32) -> Result<[u8; 16]> {
    let mut address = [0u8; 16];
    // SAFETY: HIP is initialized and the buffer holds the advertised byte count.
    unsafe {
        check(api.hipDeviceGetPCIBusId(address.as_mut_ptr().cast(), address.len() as i32, ordinal))?;
    }
    Ok(address)
}
#[cfg(target_os = "linux")]
fn pci_bus_id(address: &[u8; 16]) -> Result<Box<str>> {
    CStr::from_bytes_until_nul(address)
        .ok()
        .and_then(|id| id.to_str().ok())
        .map(Box::from)
        .ok_or(Error::Invalid("HIP returned an invalid PCI bus ID"))
}
impl GpuBackend for Hip {
    type Native = Native;
    type Api = sys::Api;
    type RawStream = sys::hipStream_t;
    type RawEvent = sys::hipEvent_t;
    type RawModule = sys::hipModule_t;
    type RawFunction = sys::hipFunction_t;
    type RawGraph = sys::hipGraph_t;
    type RawGraphExec = sys::hipGraphExec_t;
    type CaptureMode = sys::hipStreamCaptureMode;
    type Attribute = sys::hipDeviceAttribute_t;
    const BACKEND: clumsy_compute::launch::Backend = clumsy_compute::launch::Backend::Hip;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn fabric_memory(_: &Native) -> clumsy_runtime::tagged::DeviceMemory {
        clumsy_runtime::tagged::DeviceMemory::Rocr
    }
    const CAPTURE_THREAD_LOCAL: Self::CaptureMode = sys::hipStreamCaptureMode_hipStreamCaptureModeThreadLocal;
    #[cfg(target_os = "linux")]
    fn export_destination(buffer: &Buffer<u8>) -> std::io::Result<clumsy_runtime::buf::DmaBuf> {
        buffer.export_dma_buf()
    }
    fn list() -> Result<alloc::vec::Vec<crate::DeviceInfo<usize>>> {
        let api = api()?;
        unsafe {
            check(api.hipInit(0))?;
        }
        let mut count = 0;
        unsafe {
            check(api.hipGetDeviceCount(&mut count))?;
        }
        if count < 0 {
            return Err(Error::Invalid("HIP returned a negative device count"));
        }
        (0..count)
            .map(|ordinal| {
                let mut name = [0u8; 256];
                unsafe {
                    check(api.hipDeviceGetName(name.as_mut_ptr().cast(), name.len() as i32, ordinal))?;
                }
                let name = CStr::from_bytes_until_nul(&name)
                    .map_err(|_| Error::Invalid("HIP returned an unterminated device name"))?
                    .to_string_lossy()
                    .into_owned();
                let properties = ordinal_properties(api, ordinal)?;
                Ok(crate::DeviceInfo {
                    selector: ordinal as usize,
                    name,
                    target: Some(processor(&properties)?),
                    total_memory_bytes: Some(properties.totalGlobalMem as u64),
                    #[cfg(target_os = "linux")]
                    sensor: card_address(api, ordinal)
                        .and_then(|address| pci_bus_id(&address))
                        .ok()
                        .map(|pci_bus_id| crate::GpuSensor {
                            backend: Self::BACKEND,
                            pci_bus_id,
                        }),
                    #[cfg(not(target_os = "linux"))]
                    sensor: None,
                    integrated: properties.integrated != 0,
                })
            })
            .collect()
    }
    fn open(ordinal: i32) -> Result<Native> {
        let api = api()?;
        unsafe {
            check(api.hipInit(0))?;
            check(api.hipSetDevice(ordinal))?;
        }
        Ok(Native { ordinal, api })
    }
    fn api(device: &Native) -> &'static sys::Api {
        device.api
    }
    fn device_properties(d: &Native) -> Result<(Capabilities, clumsy_compute::launch::Gpu)> {
        let memory_pools =
            unsafe { Self::attribute(d, sys::hipDeviceAttribute_t_hipDeviceAttributeMemoryPoolsSupported)? } != 0;
        // Preserve the advertised capability, not automatic pool allocation.
        // Default kernel flags did not clear gfx1201 pool-churn corruption.
        let force = match std::env::var("CLUMSY_HIP_FORCE_STREAM_ORDERED") {
            Ok(value) => Some(value),
            Err(std::env::VarError::NotPresent) => None,
            Err(_) => {
                return Err(Error::Invalid("CLUMSY_HIP_FORCE_STREAM_ORDERED must be 0 or 1"));
            }
        };
        Ok((
            Capabilities {
                memory_pools,
                allocation: allocation_policy(memory_pools, force.as_deref())?,
            },
            gpu::probe(d)?,
        ))
    }
    fn default_stream() -> Self::RawStream {
        std::ptr::null_mut()
    }
    unsafe fn retain_mempool_memory(d: &Native) -> Result<()> {
        let mut pool = std::ptr::null_mut();
        let mut threshold = u64::MAX;
        unsafe {
            check(d.api.hipDeviceGetDefaultMemPool(&mut pool, d.ordinal))?;
            check(d.api.hipMemPoolSetAttribute(
                pool,
                sys::hipMemPoolAttr_hipMemPoolAttrReleaseThreshold,
                (&mut threshold as *mut u64).cast(),
            ))
        }
    }
    unsafe fn bind(d: &Native) -> Result<()> {
        unsafe { check(d.api.hipSetDevice(d.ordinal)) }
    }
    unsafe fn close(_: &Native) -> Result<()> {
        Ok(())
    } // HIP primary context is process-owned; never reset it.
    unsafe fn device_sync(d: &Native) -> Result<()> {
        unsafe { check(d.api.hipDeviceSynchronize()) }
    }
    unsafe fn attribute(d: &Native, a: Self::Attribute) -> Result<i32> {
        let mut v = 0;
        unsafe {
            check(d.api.hipDeviceGetAttribute(&mut v, a, d.ordinal))?;
        }
        Ok(v)
    }
    unsafe fn stream_create(d: &Native) -> Result<Self::RawStream> {
        let mut v = std::ptr::null_mut();
        unsafe {
            check(d.api.hipStreamCreateWithFlags(&mut v, sys::hipStreamNonBlocking))?;
        }
        Ok(v)
    }
    unsafe fn stream_destroy(d: &Native, s: Self::RawStream) -> Result<()> {
        unsafe { check(d.api.hipStreamDestroy(s)) }
    }
    unsafe fn stream_sync(d: &Native, s: Self::RawStream) -> Result<()> {
        unsafe { check(d.api.hipStreamSynchronize(s)) }
    }
    unsafe fn capturing(d: &Native, s: Self::RawStream) -> Result<bool> {
        let mut v = 0;
        unsafe {
            check(d.api.hipStreamIsCapturing(s, &mut v))?;
        }
        Ok(v != sys::hipStreamCaptureStatus_hipStreamCaptureStatusNone)
    }
    unsafe fn begin_capture(d: &Native, s: Self::RawStream, mode: Self::CaptureMode) -> Result<()> {
        unsafe { check(d.api.hipStreamBeginCapture(s, mode)) }
    }
    unsafe fn end_capture(d: &Native, s: Self::RawStream) -> Result<Self::RawGraph> {
        let mut v = std::ptr::null_mut();
        unsafe {
            check(d.api.hipStreamEndCapture(s, &mut v))?;
        }
        Ok(v)
    }
    unsafe fn graph_destroy(d: &Native, g: Self::RawGraph) -> Result<()> {
        unsafe { check(d.api.hipGraphDestroy(g)) }
    }
    unsafe fn graph_instantiate(d: &Native, g: Self::RawGraph) -> Result<Self::RawGraphExec> {
        let mut v = std::ptr::null_mut();
        unsafe {
            check(d.api.hipGraphInstantiateWithFlags(&mut v, g, 0))?;
        }
        Ok(v)
    }
    unsafe fn graph_exec_destroy(d: &Native, g: Self::RawGraphExec) -> Result<()> {
        unsafe { check(d.api.hipGraphExecDestroy(g)) }
    }
    unsafe fn graph_upload(d: &Native, g: Self::RawGraphExec, s: Self::RawStream) -> Result<()> {
        unsafe { check(d.api.hipGraphUpload(g, s)) }
    }
    unsafe fn graph_launch(d: &Native, g: Self::RawGraphExec, s: Self::RawStream) -> Result<()> {
        unsafe { check(d.api.hipGraphLaunch(g, s)) }
    }
    unsafe fn malloc(d: &Native, s: Self::RawStream, n: usize, k: AllocationKind) -> Result<u64> {
        let mut v = std::ptr::null_mut();
        unsafe {
            check(match k {
                AllocationKind::Synchronous => d.api.hipMalloc(&mut v, n),
                AllocationKind::StreamOrdered => d.api.hipMallocAsync(&mut v, n, s),
            })?;
        }
        Ok(v as u64)
    }
    unsafe fn free(d: &Native, s: Self::RawStream, p: u64, k: AllocationKind) -> Result<()> {
        unsafe {
            check(match k {
                AllocationKind::Synchronous => d.api.hipFree(p as *mut c_void),
                AllocationKind::StreamOrdered => d.api.hipFreeAsync(p as *mut c_void, s),
            })
        }
    }
    unsafe fn host_register(d: &Native, pointer: *mut c_void, bytes: usize, portable: bool) -> Result<()> {
        const HIP_HOST_REGISTER_PORTABLE: u32 = 1;
        let flags = if portable { HIP_HOST_REGISTER_PORTABLE } else { 0 };
        unsafe { check(d.api.hipHostRegister(pointer, bytes, flags)) }
    }
    unsafe fn host_unregister(d: &Native, pointer: *mut c_void) -> Result<()> {
        unsafe { check(d.api.hipHostUnregister(pointer)) }
    }
    unsafe fn htod(d: &Native, s: Self::RawStream, p: u64, h: *const c_void, n: usize) -> Result<()> {
        unsafe { check(d.api.hipMemcpyHtoDAsync(p as *mut c_void, h, n, s)) }
    }
    unsafe fn dtoh(d: &Native, s: Self::RawStream, h: *mut c_void, p: u64, n: usize) -> Result<()> {
        unsafe { check(d.api.hipMemcpyDtoHAsync(h, p as *mut c_void, n, s)) }
    }
    unsafe fn event_create(d: &Native, timing: bool) -> Result<Self::RawEvent> {
        let mut v = std::ptr::null_mut();
        unsafe {
            check(d.api.hipEventCreateWithFlags(
                &mut v,
                sys::hipEventBlockingSync | if timing { 0 } else { sys::hipEventDisableTiming },
            ))?;
        }
        Ok(v)
    }
    unsafe fn event_record(d: &Native, e: Self::RawEvent, s: Self::RawStream) -> Result<()> {
        unsafe { check(d.api.hipEventRecord(e, s)) }
    }
    unsafe fn event_query(d: &Native, e: Self::RawEvent) -> Result<bool> {
        let v = unsafe { d.api.hipEventQuery(e) };
        if v == sys::hipError_t_hipErrorNotReady {
            Ok(false)
        } else {
            check(v)?;
            Ok(true)
        }
    }
    unsafe fn event_sync(d: &Native, e: Self::RawEvent) -> Result<()> {
        unsafe { check(d.api.hipEventSynchronize(e)) }
    }
    unsafe fn event_elapsed(d: &Native, start: Self::RawEvent, end: Self::RawEvent) -> Result<f32> {
        let mut ms = 0.;
        unsafe {
            check(d.api.hipEventElapsedTime(&mut ms, start, end))?;
        }
        Ok(ms)
    }
    unsafe fn event_destroy(d: &Native, e: Self::RawEvent) -> Result<()> {
        unsafe { check(d.api.hipEventDestroy(e)) }
    }
    unsafe fn stream_wait(d: &Native, s: Self::RawStream, e: Self::RawEvent) -> Result<()> {
        unsafe { check(d.api.hipStreamWaitEvent(s, e, 0)) }
    }
    unsafe fn module_load(d: &Native, p: *const c_void) -> Result<Self::RawModule> {
        let mut v = std::ptr::null_mut();
        unsafe {
            check(d.api.hipModuleLoadData(&mut v, p))?;
        }
        Ok(v)
    }
    unsafe fn module_unload(d: &Native, m: Self::RawModule) -> Result<()> {
        unsafe { check(d.api.hipModuleUnload(m)) }
    }
    unsafe fn function(d: &Native, m: Self::RawModule, n: &CStr) -> Result<Self::RawFunction> {
        let mut v = std::ptr::null_mut();
        unsafe {
            check(d.api.hipModuleGetFunction(&mut v, m, n.as_ptr()))?;
        }
        Ok(v)
    }
    #[cfg(target_os = "linux")]
    unsafe fn dtod(d: &Native, s: Self::RawStream, dst: u64, src: u64, n: usize) -> Result<()> {
        unsafe { check(d.api.hipMemcpyDtoDAsync(dst as *mut c_void, src as *mut c_void, n, s)) }
    }
    #[cfg(target_os = "linux")]
    unsafe fn lend(d: &Native, bytes: usize) -> Result<crate::backend::Loan> {
        unsafe { dma_buf::lend(d, bytes) }
    }
    /// The descriptor is a DMA-BUF. HIP maps its first `bytes` without comparing that with
    /// what the descriptor holds.
    #[cfg(target_os = "linux")]
    unsafe fn borrow(d: &Native, descriptor: std::os::fd::BorrowedFd<'_>, bytes: usize) -> Result<(u64, u64)> {
        use std::os::fd::AsRawFd;
        // SAFETY: both descriptions hold integers and pointers, for which zero is valid.
        let mut memory: sys::hipExternalMemoryHandleDesc = unsafe { core::mem::zeroed() };
        memory.type_ = sys::hipExternalMemoryHandleType_enum_hipExternalMemoryHandleTypeOpaqueFd;
        memory.handle.fd = descriptor.as_raw_fd();
        memory.size = bytes as u64;
        let mut range: sys::hipExternalMemoryBufferDesc = unsafe { core::mem::zeroed() };
        range.size = bytes as u64;
        let mut owner = std::ptr::null_mut();
        let mut base = std::ptr::null_mut();
        unsafe {
            check(d.api.hipImportExternalMemory(&mut owner, &memory))?;
            if let Err(error) = check(d.api.hipExternalMemoryGetMappedBuffer(&mut base, owner, &range)) {
                let _ = d.api.hipDestroyExternalMemory(owner);
                return Err(error);
            }
        }
        Ok((base as u64, owner as u64))
    }
    /// The mapped pointer is freed and then the import destroyed, which is every reference
    /// a process can give back. A runtime older than `GIVES_BACK` keeps one more, so there
    /// the memory stays allocated until the borrowing process ends, as `keeps_borrowed` says.
    #[cfg(target_os = "linux")]
    unsafe fn unshare(d: &Native, base: u64, _: usize, owner: u64) -> Result<()> {
        unsafe {
            check(d.api.hipFree(base as *mut c_void))?;
            check(d.api.hipDestroyExternalMemory(owner as sys::hipExternalMemory_t))
        }
    }
    #[cfg(target_os = "linux")]
    unsafe fn keeps_borrowed(d: &Native) -> Result<bool> {
        Ok(runtime_version(d.api)? < GIVES_BACK)
    }
    /// The card's PCI address, which every process on a host reads alike.
    #[cfg(target_os = "linux")]
    unsafe fn card(d: &Native) -> Result<[u8; 16]> {
        card_address(d.api, d.ordinal)
    }
}
// Explicit opt-in, sampled once per execution owner; it is not qualification.
fn allocation_policy(memory_pools: bool, force: Option<&str>) -> Result<AllocationKind> {
    match force {
        None | Some("0") => Ok(AllocationKind::Synchronous),
        Some("1") if memory_pools => Ok(AllocationKind::StreamOrdered),
        Some("1") => Err(Error::Unsupported(
            "forced HIP stream-ordered allocation requires memory-pool support",
        )),
        _ => Err(Error::Invalid("CLUMSY_HIP_FORCE_STREAM_ORDERED must be 0 or 1")),
    }
}
impl Context {
    /// Free and total device-visible bytes, without an execution-stream wait.
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        self.bind_to_thread()?;
        let (mut free, mut total) = (0, 0);
        unsafe {
            check(self.api().hipMemGetInfo(&mut free, &mut total))?;
        }
        Ok((free, total))
    }
    /// Current allocation-pool statistics for the explicit stream-ordered
    /// policy. Ordinary synchronous HIP allocation receives no pool credit.
    /// Pending frees are not synchronized and retention is unchanged.
    pub fn allocation_pool_memory(&self) -> Result<Option<crate::AllocationPoolMemory>> {
        if self.capabilities().allocation != AllocationKind::StreamOrdered {
            return Ok(None);
        }
        self.bind_to_thread()?;
        let mut pool = std::ptr::null_mut();
        let (mut reserved_bytes, mut used_bytes) = (0u64, 0u64);
        // SAFETY: this device is current; both native attributes write u64 into
        // live outputs, and the current pool remains owned by the HIP runtime.
        unsafe {
            check(self.api().hipDeviceGetMemPool(&mut pool, self.native.ordinal))?;
            check(self.api().hipMemPoolGetAttribute(
                pool,
                sys::hipMemPoolAttr_hipMemPoolAttrReservedMemCurrent,
                (&mut reserved_bytes as *mut u64).cast(),
            ))?;
            check(self.api().hipMemPoolGetAttribute(
                pool,
                sys::hipMemPoolAttr_hipMemPoolAttrUsedMemCurrent,
                (&mut used_bytes as *mut u64).cast(),
            ))?;
        }
        Ok(Some(crate::AllocationPoolMemory {
            reserved_bytes,
            used_bytes,
        }))
    }
    /// Domain:bus:device.function of the opened card, independent of ordinal remapping.
    #[cfg(target_os = "linux")]
    pub fn pci_bus_id(&self) -> Result<Box<str>> {
        // HIP's interprocess card identity is the driver-provided PCI address.
        pci_bus_id(&self.card()?)
    }
    pub fn runtime_version(&self) -> Result<i32> {
        runtime_version(self.api())
    }
    pub fn gfx_arch(&self) -> Result<String> {
        self.bind_to_thread()?;
        processor(&ordinal_properties(self.api(), self.ordinal() as i32)?)
    }
}
/// Driver properties of one ordinal. HIP answers after `hipInit`, without the
/// device being selected.
fn ordinal_properties(api: &sys::Api, ordinal: i32) -> Result<sys::hipDeviceProp_tR0600> {
    let mut properties = std::mem::MaybeUninit::<sys::hipDeviceProp_tR0600>::zeroed();
    unsafe {
        check(api.hipGetDevicePropertiesR0600(properties.as_mut_ptr(), ordinal))?;
        Ok(properties.assume_init())
    }
}
/// The processor a device reports, without the feature list HIP appends after
/// a colon.
fn processor(properties: &sys::hipDeviceProp_tR0600) -> Result<String> {
    let bytes = properties.gcnArchName.map(|v| v as u8);
    let name =
        CStr::from_bytes_until_nul(&bytes).map_err(|_| Error::Invalid("HIP returned an unterminated architecture"))?;
    Ok(name.to_string_lossy().split(':').next().unwrap_or("").to_owned())
}
impl Stream {
    pub fn hip_stream(&self) -> sys::hipStream_t {
        self.raw()
    }
    /// Initialize arbitrary device bytes without a host staging allocation.
    /// # Safety
    /// The destination is writable for `bytes` on this stream and remains alive
    /// through completion, without unordered concurrent access.
    pub unsafe fn memset_d8(&self, destination: u64, value: u8, bytes: usize) -> Result<()> {
        self.context().bind_to_thread()?;
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            check(self.context().api().hipMemsetAsync(
                destination as *mut core::ffi::c_void,
                value as i32,
                bytes,
                self.raw(),
            ))
        }
    }
    /// Enqueue initialization of exactly `words` four-byte device cells on
    /// this stream. The caller retains the extent through stream completion.
    /// # Safety
    /// `destination` is 4-byte aligned and addresses at least `words*4` writable
    /// bytes on this device, without unordered concurrent readers.
    pub unsafe fn memset_d32(&self, destination: u64, value: u32, words: usize) -> Result<()> {
        self.context().bind_to_thread()?;
        if words == 0 {
            return Ok(());
        }
        unsafe {
            check(self.context().api().hipMemsetD32Async(
                destination as sys::hipDeviceptr_t,
                value as i32,
                words,
                self.raw(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires a HIP device and ROCr"]
    fn pci_bus_id_selects_the_opened_agent() -> Result<()> {
        let context = Context::new(0)?;
        let id = context.pci_bus_id()?;
        assert_eq!(crate::sys::rocr::compute_units(&id)?, context.gpu().compute_unit_count);
        println!("HIP PCI {id}: {}", context.gfx_arch()?);
        Ok(())
    }

    #[test]
    fn allocation_override_is_explicit_and_preserves_capability() {
        for pools in [false, true] {
            for value in [None, Some("0")] {
                assert_eq!(allocation_policy(pools, value).unwrap(), AllocationKind::Synchronous);
            }
            for value in ["", "true", "2"] {
                assert!(matches!(allocation_policy(pools, Some(value)), Err(Error::Invalid(_))));
            }
        }
        assert!(matches!(
            allocation_policy(false, Some("1")),
            Err(Error::Unsupported(_))
        ));
        assert_eq!(
            allocation_policy(true, Some("1")).unwrap(),
            AllocationKind::StreamOrdered
        );
    }
}
