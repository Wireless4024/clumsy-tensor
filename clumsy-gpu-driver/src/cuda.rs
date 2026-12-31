//! CUDA Driver API leaves. The primary context is retained, never globally reset.
//! <https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PRIMARY__CTX.html>
pub use crate::sys::cuda::api;
use crate::{
    AllocationKind,
    Capabilities,
    Error,
    GpuBackend,
    Result,
    sys::cuda as sys,
};
use std::ffi::{
    CStr,
    c_void,
};
mod gpu;
#[cfg(target_os = "linux")]
mod shared;
#[derive(Debug)]
pub struct Cuda;
impl crate::backend::sealed::Sealed for Cuda {}
pub struct Native {
    ordinal: sys::CUdevice,
    pub(crate) raw: sys::CUcontext,
    api: &'static sys::Api,
}
pub type Context = crate::Device<Cuda>;
pub type Stream = crate::Stream<Cuda>;
pub type Buffer<T> = crate::Buffer<Cuda, T>;
pub type Graph = crate::Graph<Cuda>;
pub type ExecutableGraph = crate::ExecutableGraph<Cuda>;
// Normalize native enums from either checked-in or SDK-generated bindings.
#[allow(clippy::unnecessary_cast)]
pub fn check(code: sys::CUresult) -> Result<()> {
    if code == sys::cudaError_enum_CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::Native {
            api: crate::NativeApi::Driver(clumsy_compute::launch::Backend::Cuda),
            code: code as u32,
        })
    }
}
fn pci_bus_id(api: &sys::Api, device: sys::CUdevice) -> Result<Box<str>> {
    let mut address = [0u8; 32];
    // SAFETY: the driver supplied this device and the buffer holds the advertised byte count.
    unsafe {
        check(api.cuDeviceGetPCIBusId(address.as_mut_ptr().cast(), address.len() as i32, device))?;
    }
    CStr::from_bytes_until_nul(&address)
        .ok()
        .and_then(|id| id.to_str().ok())
        .map(Box::from)
        .ok_or(Error::Invalid("CUDA returned an invalid PCI bus ID"))
}
impl GpuBackend for Cuda {
    type Native = Native;
    type Api = sys::Api;
    type RawStream = sys::CUstream;
    type RawEvent = sys::CUevent;
    type RawModule = sys::CUmodule;
    type RawFunction = sys::CUfunction;
    type RawGraph = sys::CUgraph;
    type RawGraphExec = sys::CUgraphExec;
    type CaptureMode = sys::CUstreamCaptureMode;
    type Attribute = sys::CUdevice_attribute;
    const BACKEND: clumsy_compute::launch::Backend = clumsy_compute::launch::Backend::Cuda;
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn fabric_memory(device: &Native) -> clumsy_runtime::tagged::DeviceMemory {
        clumsy_runtime::tagged::DeviceMemory::Cuda(device.ordinal)
    }
    const CAPTURE_THREAD_LOCAL: Self::CaptureMode = sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
    fn list() -> Result<alloc::vec::Vec<crate::DeviceInfo<usize>>> {
        let api = api()?;
        unsafe {
            check(api.cuInit(0))?;
        }
        let mut count = 0;
        unsafe {
            check(api.cuDeviceGetCount(&mut count))?;
        }
        if count < 0 {
            return Err(Error::Invalid("CUDA returned a negative device count"));
        }
        (0..count)
            .map(|ordinal| {
                let mut handle = 0;
                let mut name = [0u8; 256];
                let mut total_memory = 0usize;
                unsafe {
                    check(api.cuDeviceGet(&mut handle, ordinal))?;
                    check(api.cuDeviceGetName(name.as_mut_ptr().cast(), name.len() as i32, handle))?;
                    check(api.cuDeviceTotalMem_v2(&mut total_memory, handle))?;
                }
                let name = CStr::from_bytes_until_nul(&name)
                    .map_err(|_| Error::Invalid("CUDA returned an unterminated device name"))?
                    .to_string_lossy()
                    .into_owned();
                let (mut major, mut minor) = (0, 0);
                unsafe {
                    check(api.cuDeviceGetAttribute(
                        &mut major,
                        sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                        handle,
                    ))?;
                    check(api.cuDeviceGetAttribute(
                        &mut minor,
                        sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                        handle,
                    ))?;
                }
                Ok(crate::DeviceInfo {
                    selector: ordinal as usize,
                    name,
                    target: Some(std::format!("sm_{major}{minor}")),
                    total_memory_bytes: Some(total_memory as u64),
                    sensor: pci_bus_id(api, handle).ok().map(|pci_bus_id| crate::GpuSensor {
                        backend: Self::BACKEND,
                        pci_bus_id,
                    }),
                    integrated: false,
                })
            })
            .collect()
    }
    fn open(ordinal: i32) -> Result<Native> {
        let api = api()?;
        let mut device = 0;
        let mut raw = std::ptr::null_mut();
        unsafe {
            check(api.cuInit(0))?;
            check(api.cuDeviceGet(&mut device, ordinal))?;
            check(api.cuDevicePrimaryCtxRetain(&mut raw, device))?;
            if let Err(e) = check(api.cuCtxSetCurrent(raw)) {
                let _ = api.cuDevicePrimaryCtxRelease_v2(device);
                return Err(e);
            }
        }
        Ok(Native {
            ordinal: device,
            raw,
            api,
        })
    }
    fn api(d: &Native) -> &'static sys::Api {
        d.api
    }
    fn device_properties(d: &Native) -> Result<(Capabilities, clumsy_compute::launch::Gpu)> {
        let memory_pools = unsafe {
            Self::attribute(
                d,
                sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED,
            )?
        } != 0;
        Ok((
            Capabilities {
                memory_pools,
                allocation: if memory_pools {
                    AllocationKind::StreamOrdered
                } else {
                    AllocationKind::Synchronous
                },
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
            check(d.api.cuDeviceGetDefaultMemPool(&mut pool, d.ordinal))?;
            check(d.api.cuMemPoolSetAttribute(
                pool,
                sys::CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                (&mut threshold as *mut u64).cast(),
            ))
        }
    }
    unsafe fn bind(d: &Native) -> Result<()> {
        unsafe { check(d.api.cuCtxSetCurrent(d.raw)) }
    }
    unsafe fn close(d: &Native) -> Result<()> {
        unsafe { check(d.api.cuDevicePrimaryCtxRelease_v2(d.ordinal)) }
    }
    unsafe fn device_sync(d: &Native) -> Result<()> {
        unsafe { check(d.api.cuCtxSynchronize()) }
    }
    unsafe fn attribute(d: &Native, a: Self::Attribute) -> Result<i32> {
        let mut v = 0;
        unsafe {
            check(d.api.cuDeviceGetAttribute(&mut v, a, d.ordinal))?;
        }
        Ok(v)
    }
    // Flag enums are unsigned in the selected ABI and signed in Windows SDK bindings.
    #[allow(clippy::unnecessary_cast)]
    unsafe fn stream_create(d: &Native) -> Result<Self::RawStream> {
        let mut v = std::ptr::null_mut();
        unsafe {
            check(
                d.api
                    .cuStreamCreate(&mut v, sys::CUstream_flags_enum_CU_STREAM_NON_BLOCKING as u32),
            )?;
        }
        Ok(v)
    }
    unsafe fn stream_destroy(d: &Native, s: Self::RawStream) -> Result<()> {
        unsafe { check(d.api.cuStreamDestroy_v2(s)) }
    }
    unsafe fn stream_sync(d: &Native, s: Self::RawStream) -> Result<()> {
        unsafe { check(d.api.cuStreamSynchronize(s)) }
    }
    unsafe fn capturing(d: &Native, s: Self::RawStream) -> Result<bool> {
        let mut v = 0;
        unsafe {
            check(d.api.cuStreamIsCapturing(s, &mut v))?;
        }
        Ok(v != sys::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_NONE)
    }
    unsafe fn begin_capture(d: &Native, s: Self::RawStream, mode: Self::CaptureMode) -> Result<()> {
        unsafe { check(d.api.cuStreamBeginCapture_v2(s, mode)) }
    }
    unsafe fn end_capture(d: &Native, s: Self::RawStream) -> Result<Self::RawGraph> {
        let mut v = std::ptr::null_mut();
        unsafe {
            check(d.api.cuStreamEndCapture(s, &mut v))?;
        }
        Ok(v)
    }
    unsafe fn graph_destroy(d: &Native, g: Self::RawGraph) -> Result<()> {
        unsafe { check(d.api.cuGraphDestroy(g)) }
    }
    unsafe fn graph_instantiate(d: &Native, g: Self::RawGraph) -> Result<Self::RawGraphExec> {
        let mut v = std::ptr::null_mut();
        unsafe {
            check(d.api.cuGraphInstantiateWithFlags(&mut v, g, 0))?;
        }
        Ok(v)
    }
    unsafe fn graph_exec_destroy(d: &Native, g: Self::RawGraphExec) -> Result<()> {
        unsafe { check(d.api.cuGraphExecDestroy(g)) }
    }
    unsafe fn graph_upload(d: &Native, g: Self::RawGraphExec, s: Self::RawStream) -> Result<()> {
        unsafe { check(d.api.cuGraphUpload(g, s)) }
    }
    unsafe fn graph_launch(d: &Native, g: Self::RawGraphExec, s: Self::RawStream) -> Result<()> {
        unsafe { check(d.api.cuGraphLaunch(g, s)) }
    }
    unsafe fn malloc(d: &Native, s: Self::RawStream, n: usize, k: AllocationKind) -> Result<u64> {
        let mut v = 0;
        unsafe {
            check(match k {
                AllocationKind::Synchronous => d.api.cuMemAlloc_v2(&mut v, n),
                AllocationKind::StreamOrdered => d.api.cuMemAllocAsync(&mut v, n, s),
            })?;
        }
        Ok(v)
    }
    unsafe fn free(d: &Native, s: Self::RawStream, p: u64, k: AllocationKind) -> Result<()> {
        unsafe {
            check(match k {
                AllocationKind::Synchronous => d.api.cuMemFree_v2(p),
                AllocationKind::StreamOrdered => d.api.cuMemFreeAsync(p, s),
            })
        }
    }
    unsafe fn host_register(d: &Native, pointer: *mut c_void, bytes: usize, portable: bool) -> Result<()> {
        const CU_MEMHOSTREGISTER_PORTABLE: u32 = 1;
        let flags = if portable { CU_MEMHOSTREGISTER_PORTABLE } else { 0 };
        unsafe { check(d.api.cuMemHostRegister_v2(pointer, bytes, flags)) }
    }
    unsafe fn host_unregister(d: &Native, pointer: *mut c_void) -> Result<()> {
        unsafe { check(d.api.cuMemHostUnregister(pointer)) }
    }
    unsafe fn htod(d: &Native, s: Self::RawStream, p: u64, h: *const c_void, n: usize) -> Result<()> {
        unsafe { check(d.api.cuMemcpyHtoDAsync_v2(p, h, n, s)) }
    }
    unsafe fn dtoh(d: &Native, s: Self::RawStream, h: *mut c_void, p: u64, n: usize) -> Result<()> {
        unsafe { check(d.api.cuMemcpyDtoHAsync_v2(h, p, n, s)) }
    }
    #[allow(clippy::unnecessary_cast)]
    unsafe fn event_create(d: &Native, timing: bool) -> Result<Self::RawEvent> {
        let mut v = std::ptr::null_mut();
        unsafe {
            check(d.api.cuEventCreate(
                &mut v,
                (sys::CUevent_flags_enum_CU_EVENT_BLOCKING_SYNC
                    | if timing {
                        0
                    } else {
                        sys::CUevent_flags_enum_CU_EVENT_DISABLE_TIMING
                    }) as u32,
            ))?;
        }
        Ok(v)
    }
    unsafe fn event_record(d: &Native, e: Self::RawEvent, s: Self::RawStream) -> Result<()> {
        unsafe { check(d.api.cuEventRecord(e, s)) }
    }
    unsafe fn event_query(d: &Native, e: Self::RawEvent) -> Result<bool> {
        let v = unsafe { d.api.cuEventQuery(e) };
        if v == sys::cudaError_enum_CUDA_ERROR_NOT_READY {
            Ok(false)
        } else {
            check(v)?;
            Ok(true)
        }
    }
    unsafe fn event_sync(d: &Native, e: Self::RawEvent) -> Result<()> {
        unsafe { check(d.api.cuEventSynchronize(e)) }
    }
    unsafe fn event_elapsed(d: &Native, start: Self::RawEvent, end: Self::RawEvent) -> Result<f32> {
        let mut ms = 0.;
        unsafe {
            check(d.api.cuEventElapsedTime_v2(&mut ms, start, end))?;
        }
        Ok(ms)
    }
    unsafe fn event_destroy(d: &Native, e: Self::RawEvent) -> Result<()> {
        unsafe { check(d.api.cuEventDestroy_v2(e)) }
    }
    unsafe fn stream_wait(d: &Native, s: Self::RawStream, e: Self::RawEvent) -> Result<()> {
        unsafe { check(d.api.cuStreamWaitEvent(s, e, 0)) }
    }
    unsafe fn module_load(d: &Native, p: *const c_void) -> Result<Self::RawModule> {
        let mut v = std::ptr::null_mut();
        unsafe {
            check(d.api.cuModuleLoadData(&mut v, p))?;
        }
        Ok(v)
    }
    unsafe fn module_unload(d: &Native, m: Self::RawModule) -> Result<()> {
        unsafe { check(d.api.cuModuleUnload(m)) }
    }
    unsafe fn function(d: &Native, m: Self::RawModule, n: &CStr) -> Result<Self::RawFunction> {
        let mut v = std::ptr::null_mut();
        unsafe {
            check(d.api.cuModuleGetFunction(&mut v, m, n.as_ptr()))?;
        }
        Ok(v)
    }
    #[cfg(target_os = "linux")]
    unsafe fn dtod(d: &Native, s: Self::RawStream, dst: u64, src: u64, n: usize) -> Result<()> {
        unsafe { check(d.api.cuMemcpyDtoDAsync_v2(dst, src, n, s)) }
    }
    #[cfg(target_os = "linux")]
    unsafe fn lend(d: &Native, bytes: usize) -> Result<crate::backend::Loan> {
        unsafe { shared::lend(d, bytes) }
    }
    #[cfg(target_os = "linux")]
    unsafe fn borrow(d: &Native, descriptor: std::os::fd::BorrowedFd<'_>, bytes: usize) -> Result<(u64, u64)> {
        unsafe { shared::borrow(d, descriptor, bytes) }
    }
    #[cfg(target_os = "linux")]
    unsafe fn unshare(d: &Native, base: u64, bytes: usize, _: u64) -> Result<()> {
        unsafe { shared::unshare(d, base, bytes) }
    }
    #[cfg(target_os = "linux")]
    unsafe fn keeps_borrowed(_: &Native) -> Result<bool> {
        Ok(false)
    }
    #[cfg(target_os = "linux")]
    unsafe fn card(d: &Native) -> Result<[u8; 16]> {
        shared::card(d)
    }
}
impl Context {
    pub fn cu_ctx(&self) -> sys::CUcontext {
        self.native.raw
    }
    /// Free and total device-visible bytes; includes allocations by other users.
    /// This query does not synchronize the execution stream.
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        self.bind_to_thread()?;
        let (mut free, mut total) = (0, 0);
        unsafe {
            check(self.api().cuMemGetInfo_v2(&mut free, &mut total))?;
        }
        Ok((free, total))
    }
    /// Statistics for the current allocation pool, which interop may change
    /// independently of the default pool. Synchronous allocation has no pool
    /// credit. Does not wait for pending frees or change retention policy.
    pub fn allocation_pool_memory(&self) -> Result<Option<crate::AllocationPoolMemory>> {
        if self.capabilities().allocation != AllocationKind::StreamOrdered {
            return Ok(None);
        }
        self.bind_to_thread()?;
        let mut pool = std::ptr::null_mut();
        let (mut reserved_bytes, mut used_bytes) = (0u64, 0u64);
        // SAFETY: this retained context is current; each output has the native
        // attribute's u64 layout and the pool handle remains driver-owned.
        unsafe {
            check(self.api().cuDeviceGetMemPool(&mut pool, self.native.ordinal))?;
            check(self.api().cuMemPoolGetAttribute(
                pool,
                sys::CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                (&mut reserved_bytes as *mut u64).cast(),
            ))?;
            check(self.api().cuMemPoolGetAttribute(
                pool,
                sys::CUmemPool_attribute_enum_CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                (&mut used_bytes as *mut u64).cast(),
            ))?;
        }
        Ok(Some(crate::AllocationPoolMemory {
            reserved_bytes,
            used_bytes,
        }))
    }
    /// Domain:bus:device.function of the opened card, independent of ordinal remapping.
    pub fn pci_bus_id(&self) -> Result<Box<str>> {
        self.bind_to_thread()?;
        pci_bus_id(self.api(), self.native.ordinal)
    }
    /// CUDA API version supported by the loaded driver, not a toolkit version.
    pub fn driver_version(&self) -> Result<i32> {
        let mut version = 0;
        // SAFETY: the driver writes one int to this live output.
        unsafe { check(self.api().cuDriverGetVersion(&mut version))? };
        Ok(version)
    }
    pub fn name(&self) -> Result<std::string::String> {
        self.bind_to_thread()?;
        let mut name = [0u8; 256];
        unsafe {
            check(
                self.api()
                    .cuDeviceGetName(name.as_mut_ptr().cast(), name.len() as i32, self.native.ordinal),
            )?;
        }
        CStr::from_bytes_until_nul(&name)
            .map(|v| v.to_string_lossy().into_owned())
            .map_err(|_| Error::Invalid("CUDA returned an unterminated device name"))
    }
}
impl Stream {
    pub fn cu_stream(&self) -> sys::CUstream {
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
            check(
                self.context()
                    .api()
                    .cuMemsetD8Async(destination, value, bytes, self.raw()),
            )
        }
    }
    /// Enqueue initialization of exactly `words` four-byte device cells on
    /// this stream. The caller owns an aligned, writable live CUDA extent and
    /// retains it until all subsequent stream operations complete.
    /// # Safety
    /// `destination` must be 4-byte aligned and address at least `words*4`
    /// writable bytes on this device, without unordered concurrent readers.
    pub unsafe fn memset_d32(&self, destination: u64, value: u32, words: usize) -> Result<()> {
        self.context().bind_to_thread()?;
        if words == 0 {
            return Ok(());
        }
        unsafe {
            check(
                self.context()
                    .api()
                    .cuMemsetD32Async(destination, value, words, self.raw()),
            )
        }
    }

    pub fn capture_status(&self) -> Result<sys::CUstreamCaptureStatus> {
        self.context().bind_to_thread()?;
        let mut status = 0;
        unsafe {
            check(self.context().api().cuStreamIsCapturing(self.raw(), &mut status))?;
        }
        Ok(status)
    }
}
