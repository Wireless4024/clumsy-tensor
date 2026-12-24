native_api! {
    fn hipInit(flags:core::ffi::c_uint)->hipError_t;
    fn hipRuntimeGetVersion(runtimeVersion:*mut core::ffi::c_int)->hipError_t;
    fn hipDeviceGetName(name:*mut core::ffi::c_char,len:core::ffi::c_int,device:hipDevice_t)->hipError_t;
    fn hipDeviceGetPCIBusId(pciBusId:*mut core::ffi::c_char,len:core::ffi::c_int,device:core::ffi::c_int)->hipError_t;
    fn hipDeviceSynchronize()->hipError_t;
    fn hipSetDevice(deviceId:core::ffi::c_int)->hipError_t;
    fn hipGetDeviceCount(count:*mut core::ffi::c_int)->hipError_t;
    fn hipDeviceGetAttribute(pi:*mut core::ffi::c_int,attr:hipDeviceAttribute_t,deviceId:core::ffi::c_int)->hipError_t;
    fn hipDeviceGetDefaultMemPool(mem_pool:*mut hipMemPool_t,device:core::ffi::c_int)->hipError_t;
    fn hipDeviceGetMemPool(mem_pool:*mut hipMemPool_t,device:core::ffi::c_int)->hipError_t;
    fn hipGetDevicePropertiesR0600(prop:*mut hipDeviceProp_tR0600,deviceId:core::ffi::c_int)->hipError_t;
    fn hipGetErrorString(hipError:hipError_t)->*const core::ffi::c_char;
    fn hipStreamCreateWithFlags(stream:*mut hipStream_t,flags:core::ffi::c_uint)->hipError_t;
    fn hipStreamDestroy(stream:hipStream_t)->hipError_t;
    fn hipStreamSynchronize(stream:hipStream_t)->hipError_t;
    fn hipStreamWaitEvent(stream:hipStream_t,event:hipEvent_t,flags:core::ffi::c_uint)->hipError_t;
    fn hipEventCreateWithFlags(event:*mut hipEvent_t,flags:core::ffi::c_uint)->hipError_t;
    fn hipEventRecord(event:hipEvent_t,stream:hipStream_t)->hipError_t;
    fn hipEventDestroy(event:hipEvent_t)->hipError_t;
    fn hipEventSynchronize(event:hipEvent_t)->hipError_t;
    fn hipEventElapsedTime(ms:*mut f32,start:hipEvent_t,stop:hipEvent_t)->hipError_t;
    fn hipEventQuery(event:hipEvent_t)->hipError_t;
    fn hipMalloc(ptr:*mut *mut core::ffi::c_void,size:usize)->hipError_t;
    fn hipMemGetInfo(free:*mut usize,total:*mut usize)->hipError_t;
    fn hipMallocAsync(dev_ptr:*mut *mut core::ffi::c_void,size:usize,stream:hipStream_t)->hipError_t;
    fn hipFreeAsync(dev_ptr:*mut core::ffi::c_void,stream:hipStream_t)->hipError_t;
    fn hipMemPoolSetAttribute(mem_pool:hipMemPool_t,attr:hipMemPoolAttr,value:*mut core::ffi::c_void)->hipError_t;
    fn hipMemPoolGetAttribute(mem_pool:hipMemPool_t,attr:hipMemPoolAttr,value:*mut core::ffi::c_void)->hipError_t;
    fn hipHostRegister(hostPtr:*mut core::ffi::c_void,sizeBytes:usize,flags:core::ffi::c_uint)->hipError_t;
    fn hipHostUnregister(hostPtr:*mut core::ffi::c_void)->hipError_t;
    fn hipFree(ptr:*mut core::ffi::c_void)->hipError_t;
    fn hipMemcpyHtoDAsync(dst:hipDeviceptr_t,src:*const core::ffi::c_void,sizeBytes:usize,stream:hipStream_t)->hipError_t;
    fn hipMemcpyDtoHAsync(dst:*mut core::ffi::c_void,src:hipDeviceptr_t,sizeBytes:usize,stream:hipStream_t)->hipError_t;
    fn hipMemsetD32Async(dst:hipDeviceptr_t,value:core::ffi::c_int,count:usize,stream:hipStream_t)->hipError_t;
    fn hipMemsetAsync(dst:*mut core::ffi::c_void,value:core::ffi::c_int,sizeBytes:usize,stream:hipStream_t)->hipError_t;
    fn hipModuleUnload(module:hipModule_t)->hipError_t;
    fn hipModuleGetFunction(function:*mut hipFunction_t,module:hipModule_t,kname:*const core::ffi::c_char)->hipError_t;
    fn hipFuncGetAttribute(value:*mut core::ffi::c_int,attrib:hipFunction_attribute,hfunc:hipFunction_t)->hipError_t;
    fn hipModuleLoadData(module:*mut hipModule_t,image:*const core::ffi::c_void)->hipError_t;
    fn hipModuleLaunchKernel(f:hipFunction_t,gridDimX:core::ffi::c_uint,gridDimY:core::ffi::c_uint,gridDimZ:core::ffi::c_uint,blockDimX:core::ffi::c_uint,blockDimY:core::ffi::c_uint,blockDimZ:core::ffi::c_uint,sharedMemBytes:core::ffi::c_uint,stream:hipStream_t,kernelParams:*mut *mut core::ffi::c_void,extra:*mut *mut core::ffi::c_void)->hipError_t;
    fn hipModuleLaunchCooperativeKernel(f:hipFunction_t,gridDimX:core::ffi::c_uint,gridDimY:core::ffi::c_uint,gridDimZ:core::ffi::c_uint,blockDimX:core::ffi::c_uint,blockDimY:core::ffi::c_uint,blockDimZ:core::ffi::c_uint,sharedMemBytes:core::ffi::c_uint,stream:hipStream_t,kernelParams:*mut *mut core::ffi::c_void)->hipError_t;
    fn hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks:*mut core::ffi::c_int,f:hipFunction_t,blockSize:core::ffi::c_int,dynSharedMemPerBlk:usize)->hipError_t;
    fn hipStreamBeginCapture(stream:hipStream_t,mode:hipStreamCaptureMode)->hipError_t;
    fn hipStreamEndCapture(stream:hipStream_t,pGraph:*mut hipGraph_t)->hipError_t;
    fn hipStreamIsCapturing(stream:hipStream_t,pCaptureStatus:*mut hipStreamCaptureStatus)->hipError_t;
    fn hipGraphDestroy(graph:hipGraph_t)->hipError_t;
    fn hipGraphInstantiateWithFlags(pGraphExec:*mut hipGraphExec_t,graph:hipGraph_t,flags:core::ffi::c_ulonglong)->hipError_t;
    fn hipGraphLaunch(graphExec:hipGraphExec_t,stream:hipStream_t)->hipError_t;
    fn hipGraphUpload(graphExec:hipGraphExec_t,stream:hipStream_t)->hipError_t;
    fn hipGraphExecDestroy(graphExec:hipGraphExec_t)->hipError_t;
    // Device memory lent to another process travels as a file descriptor, so these are bound on Linux only.
    #[cfg(target_os = "linux")]
    fn hipMemcpyDtoDAsync(dst:hipDeviceptr_t,src:hipDeviceptr_t,sizeBytes:usize,stream:hipStream_t)->hipError_t;
    #[cfg(target_os = "linux")]
    fn hipImportExternalMemory(extMem_out:*mut hipExternalMemory_t,memHandleDesc:*const hipExternalMemoryHandleDesc)->hipError_t;
    #[cfg(target_os = "linux")]
    fn hipExternalMemoryGetMappedBuffer(devPtr:*mut *mut core::ffi::c_void,extMem:hipExternalMemory_t,bufferDesc:*const hipExternalMemoryBufferDesc)->hipError_t;
    #[cfg(target_os = "linux")]
    fn hipDestroyExternalMemory(extMem:hipExternalMemory_t)->hipError_t;
}
