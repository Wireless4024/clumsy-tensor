native_api! {
    fn cuGetErrorString(error:CUresult,pStr:*mut *const core::ffi::c_char)->CUresult;
    fn cuGetErrorName(error:CUresult,pStr:*mut *const core::ffi::c_char)->CUresult;
    fn cuInit(Flags:core::ffi::c_uint)->CUresult;
    fn cuDriverGetVersion(driverVersion:*mut core::ffi::c_int)->CUresult;
    fn cuDeviceGet(device:*mut CUdevice,ordinal:core::ffi::c_int)->CUresult;
    fn cuDeviceGetCount(count:*mut core::ffi::c_int)->CUresult;
    fn cuDeviceGetName(name:*mut core::ffi::c_char,len:core::ffi::c_int,dev:CUdevice)->CUresult;
    fn cuDeviceGetPCIBusId(pciBusId:*mut core::ffi::c_char,len:core::ffi::c_int,dev:CUdevice)->CUresult;
    fn cuDeviceTotalMem_v2(bytes:*mut usize,dev:CUdevice)->CUresult;
    fn cuDeviceGetAttribute(pi:*mut core::ffi::c_int,attrib:CUdevice_attribute,dev:CUdevice)->CUresult;
    fn cuDeviceGetDefaultMemPool(pool_out:*mut CUmemoryPool,dev:CUdevice)->CUresult;
    fn cuDeviceGetMemPool(pool_out:*mut CUmemoryPool,dev:CUdevice)->CUresult;
    fn cuDevicePrimaryCtxRetain(pctx:*mut CUcontext,dev:CUdevice)->CUresult;
    fn cuDevicePrimaryCtxRelease_v2(dev:CUdevice)->CUresult;
    fn cuCtxSetCurrent(ctx:CUcontext)->CUresult;
    fn cuCtxGetCurrent(pctx:*mut CUcontext)->CUresult;
    fn cuCtxSynchronize()->CUresult;
    fn cuModuleLoad(module:*mut CUmodule,fname:*const core::ffi::c_char)->CUresult;
    fn cuModuleLoadData(module:*mut CUmodule,image:*const core::ffi::c_void)->CUresult;
    fn cuModuleUnload(hmod:CUmodule)->CUresult;
    fn cuModuleGetFunction(hfunc:*mut CUfunction,hmod:CUmodule,name:*const core::ffi::c_char)->CUresult;
    fn cuMemAlloc_v2(dptr:*mut CUdeviceptr,bytesize:usize)->CUresult;
    fn cuMemGetInfo_v2(free:*mut usize,total:*mut usize)->CUresult;
    fn cuMemFree_v2(dptr:CUdeviceptr)->CUresult;
    fn cuMemHostRegister_v2(p:*mut core::ffi::c_void,bytesize:usize,Flags:core::ffi::c_uint)->CUresult;
    fn cuMemHostUnregister(p:*mut core::ffi::c_void)->CUresult;
    fn cuMemcpyHtoD_v2(dstDevice:CUdeviceptr,srcHost:*const core::ffi::c_void,ByteCount:usize)->CUresult;
    fn cuMemcpyDtoH_v2(dstHost:*mut core::ffi::c_void,srcDevice:CUdeviceptr,ByteCount:usize)->CUresult;
    fn cuMemcpyHtoDAsync_v2(dstDevice:CUdeviceptr,srcHost:*const core::ffi::c_void,ByteCount:usize,hStream:CUstream)->CUresult;
    fn cuMemcpyDtoHAsync_v2(dstHost:*mut core::ffi::c_void,srcDevice:CUdeviceptr,ByteCount:usize,hStream:CUstream)->CUresult;
    fn cuMemsetD32Async(dstDevice:CUdeviceptr,ui:core::ffi::c_uint,N:usize,hStream:CUstream)->CUresult;
    fn cuMemsetD8Async(dstDevice:CUdeviceptr,uc:core::ffi::c_uchar,N:usize,hStream:CUstream)->CUresult;
    fn cuMemFreeAsync(dptr:CUdeviceptr,hStream:CUstream)->CUresult;
    fn cuMemAllocAsync(dptr:*mut CUdeviceptr,bytesize:usize,hStream:CUstream)->CUresult;
    fn cuMemPoolSetAttribute(pool:CUmemoryPool,attr:CUmemPool_attribute,value:*mut core::ffi::c_void)->CUresult;
    fn cuMemPoolGetAttribute(pool:CUmemoryPool,attr:CUmemPool_attribute,value:*mut core::ffi::c_void)->CUresult;
    fn cuStreamCreate(phStream:*mut CUstream,Flags:core::ffi::c_uint)->CUresult;
    fn cuStreamWaitEvent(hStream:CUstream,hEvent:CUevent,Flags:core::ffi::c_uint)->CUresult;
    fn cuStreamBeginCapture_v2(hStream:CUstream,mode:CUstreamCaptureMode)->CUresult;
    fn cuStreamEndCapture(hStream:CUstream,phGraph:*mut CUgraph)->CUresult;
    fn cuStreamIsCapturing(hStream:CUstream,captureStatus:*mut CUstreamCaptureStatus)->CUresult;
    fn cuStreamSynchronize(hStream:CUstream)->CUresult;
    fn cuStreamDestroy_v2(hStream:CUstream)->CUresult;
    fn cuEventCreate(phEvent:*mut CUevent,Flags:core::ffi::c_uint)->CUresult;
    fn cuEventRecord(hEvent:CUevent,hStream:CUstream)->CUresult;
    fn cuEventQuery(hEvent:CUevent)->CUresult;
    fn cuEventSynchronize(hEvent:CUevent)->CUresult;
    fn cuEventDestroy_v2(hEvent:CUevent)->CUresult;
    fn cuFuncGetAttribute(pi:*mut core::ffi::c_int,attrib:CUfunction_attribute,hfunc:CUfunction)->CUresult;
    fn cuFuncSetAttribute(hfunc:CUfunction,attrib:CUfunction_attribute,value:core::ffi::c_int)->CUresult;
    fn cuLaunchKernel(f:CUfunction,gridDimX:core::ffi::c_uint,gridDimY:core::ffi::c_uint,gridDimZ:core::ffi::c_uint,blockDimX:core::ffi::c_uint,blockDimY:core::ffi::c_uint,blockDimZ:core::ffi::c_uint,sharedMemBytes:core::ffi::c_uint,hStream:CUstream,kernelParams:*mut *mut core::ffi::c_void,extra:*mut *mut core::ffi::c_void)->CUresult;
    fn cuLaunchCooperativeKernel(f:CUfunction,gridDimX:core::ffi::c_uint,gridDimY:core::ffi::c_uint,gridDimZ:core::ffi::c_uint,blockDimX:core::ffi::c_uint,blockDimY:core::ffi::c_uint,blockDimZ:core::ffi::c_uint,sharedMemBytes:core::ffi::c_uint,hStream:CUstream,kernelParams:*mut *mut core::ffi::c_void)->CUresult;
    fn cuGraphInstantiateWithFlags(phGraphExec:*mut CUgraphExec,hGraph:CUgraph,flags:core::ffi::c_ulonglong)->CUresult;
    fn cuGraphUpload(hGraphExec:CUgraphExec,hStream:CUstream)->CUresult;
    fn cuGraphLaunch(hGraphExec:CUgraphExec,hStream:CUstream)->CUresult;
    fn cuGraphExecDestroy(hGraphExec:CUgraphExec)->CUresult;
    fn cuGraphDestroy(hGraph:CUgraph)->CUresult;
    fn cuOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks:*mut core::ffi::c_int,func:CUfunction,blockSize:core::ffi::c_int,dynamicSMemSize:usize)->CUresult;
    // What lends device memory to another process is built on Linux alone, and these are its calls.
    #[cfg(target_os = "linux")]
    fn cuDeviceGetUuid_v2(uuid:*mut CUuuid,dev:CUdevice)->CUresult;
    #[cfg(target_os = "linux")]
    fn cuMemcpyDtoDAsync_v2(dstDevice:CUdeviceptr,srcDevice:CUdeviceptr,ByteCount:usize,hStream:CUstream)->CUresult;
    #[cfg(target_os = "linux")]
    fn cuMemGetAllocationGranularity(granularity:*mut usize,prop:*const CUmemAllocationProp,option:CUmemAllocationGranularity_flags)->CUresult;
    #[cfg(target_os = "linux")]
    fn cuMemCreate(handle:*mut CUmemGenericAllocationHandle,size:usize,prop:*const CUmemAllocationProp,flags:core::ffi::c_ulonglong)->CUresult;
    #[cfg(target_os = "linux")]
    fn cuMemRelease(handle:CUmemGenericAllocationHandle)->CUresult;
    #[cfg(target_os = "linux")]
    fn cuMemAddressReserve(ptr:*mut CUdeviceptr,size:usize,alignment:usize,addr:CUdeviceptr,flags:core::ffi::c_ulonglong)->CUresult;
    #[cfg(target_os = "linux")]
    fn cuMemAddressFree(ptr:CUdeviceptr,size:usize)->CUresult;
    #[cfg(target_os = "linux")]
    fn cuMemMap(ptr:CUdeviceptr,size:usize,offset:usize,handle:CUmemGenericAllocationHandle,flags:core::ffi::c_ulonglong)->CUresult;
    #[cfg(target_os = "linux")]
    fn cuMemUnmap(ptr:CUdeviceptr,size:usize)->CUresult;
    #[cfg(target_os = "linux")]
    fn cuMemSetAccess(ptr:CUdeviceptr,size:usize,desc:*const CUmemAccessDesc,count:usize)->CUresult;
    #[cfg(target_os = "linux")]
    fn cuMemExportToShareableHandle(shareableHandle:*mut core::ffi::c_void,handle:CUmemGenericAllocationHandle,handleType:CUmemAllocationHandleType,flags:core::ffi::c_ulonglong)->CUresult;
    #[cfg(target_os = "linux")]
    fn cuMemImportFromShareableHandle(handle:*mut CUmemGenericAllocationHandle,osHandle:*mut core::ffi::c_void,shHandleType:CUmemAllocationHandleType)->CUresult;
    // Drivers older than the one that introduced the `_v2` name export only the original.
    or_older:
    fn cuEventElapsedTime_v2(pMilliseconds:*mut f32,hStart:CUevent,hEnd:CUevent)->CUresult=cuEventElapsedTime;
    // Older drivers cannot report a kernel's parameter list.
    optional:
    fn cuFuncGetParamInfo(func:CUfunction,paramIndex:usize,paramOffset:*mut usize,paramSize:*mut usize)->CUresult;
}
