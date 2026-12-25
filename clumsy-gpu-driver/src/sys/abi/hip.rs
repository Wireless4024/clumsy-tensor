// Selected x86-64 host ABI for Linux and Windows. SDK provenance and verification: ../../../README.md; notices:
// ../../../THIRD_PARTY_NOTICES.md. Keep implementation code out of this file; vendor-header selects fresh SDK bindings.

pub type hipUUID = hipUUID_t;
pub type hipError_t = core::ffi::c_uint;
pub type hipDeviceAttribute_t = core::ffi::c_uint;
pub type hipDeviceptr_t = *mut core::ffi::c_void;
pub type hipFunction_attribute = core::ffi::c_uint;
pub type hipDevice_t = core::ffi::c_int;
pub type hipStream_t = *mut ihipStream_t;
pub type hipModule_t = *mut ihipModule_t;
pub type hipFunction_t = *mut ihipModuleSymbol_t;
pub type hipMemPool_t = *mut ihipMemPoolHandle_t;
pub type hipEvent_t = *mut ihipEvent_t;
pub type hipMemPoolAttr = core::ffi::c_uint;
pub type hipGraph_t = *mut ihipGraph;
pub type hipGraphExec_t = *mut hipGraphExec;
pub type hipStreamCaptureMode = core::ffi::c_uint;
pub type hipStreamCaptureStatus = core::ffi::c_uint;
pub type hipExternalMemoryHandleType_enum = core::ffi::c_uint;
pub type hipExternalMemoryHandleType = hipExternalMemoryHandleType_enum;
pub type hipExternalMemoryHandleDesc = hipExternalMemoryHandleDesc_st;
pub type hipExternalMemoryBufferDesc = hipExternalMemoryBufferDesc_st;
pub type hipExternalMemory_t = *mut core::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct hipExternalMemoryHandleDesc_st__bindgen_ty_1__bindgen_ty_1 {
    pub handle: *mut core::ffi::c_void,
    pub name: *const core::ffi::c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union hipExternalMemoryHandleDesc_st__bindgen_ty_1 {
    pub fd: core::ffi::c_int,
    pub win32: hipExternalMemoryHandleDesc_st__bindgen_ty_1__bindgen_ty_1,
    pub nvSciBufObject: *const core::ffi::c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct hipExternalMemoryHandleDesc_st {
    pub type_: hipExternalMemoryHandleType,
    pub handle: hipExternalMemoryHandleDesc_st__bindgen_ty_1,
    pub size: core::ffi::c_ulonglong,
    pub flags: core::ffi::c_uint,
    pub reserved: [core::ffi::c_uint; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct hipExternalMemoryBufferDesc_st {
    pub offset: core::ffi::c_ulonglong,
    pub size: core::ffi::c_ulonglong,
    pub flags: core::ffi::c_uint,
    pub reserved: [core::ffi::c_uint; 16],
}

// The architecture capability bitfield is retained as uninterpreted storage.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct hipDeviceArch_t {
    pub bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct hipUUID_t {
    pub bytes: [core::ffi::c_char; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct hipDeviceProp_tR0600 {
    pub name: [core::ffi::c_char; 256],
    pub uuid: hipUUID,
    pub luid: [core::ffi::c_char; 8],
    pub luidDeviceNodeMask: core::ffi::c_uint,
    pub totalGlobalMem: usize,
    pub sharedMemPerBlock: usize,
    pub regsPerBlock: core::ffi::c_int,
    pub warpSize: core::ffi::c_int,
    pub memPitch: usize,
    pub maxThreadsPerBlock: core::ffi::c_int,
    pub maxThreadsDim: [core::ffi::c_int; 3],
    pub maxGridSize: [core::ffi::c_int; 3],
    pub clockRate: core::ffi::c_int,
    pub totalConstMem: usize,
    pub major: core::ffi::c_int,
    pub minor: core::ffi::c_int,
    pub textureAlignment: usize,
    pub texturePitchAlignment: usize,
    pub deviceOverlap: core::ffi::c_int,
    pub multiProcessorCount: core::ffi::c_int,
    pub kernelExecTimeoutEnabled: core::ffi::c_int,
    pub integrated: core::ffi::c_int,
    pub canMapHostMemory: core::ffi::c_int,
    pub computeMode: core::ffi::c_int,
    pub maxTexture1D: core::ffi::c_int,
    pub maxTexture1DMipmap: core::ffi::c_int,
    pub maxTexture1DLinear: core::ffi::c_int,
    pub maxTexture2D: [core::ffi::c_int; 2],
    pub maxTexture2DMipmap: [core::ffi::c_int; 2],
    pub maxTexture2DLinear: [core::ffi::c_int; 3],
    pub maxTexture2DGather: [core::ffi::c_int; 2],
    pub maxTexture3D: [core::ffi::c_int; 3],
    pub maxTexture3DAlt: [core::ffi::c_int; 3],
    pub maxTextureCubemap: core::ffi::c_int,
    pub maxTexture1DLayered: [core::ffi::c_int; 2],
    pub maxTexture2DLayered: [core::ffi::c_int; 3],
    pub maxTextureCubemapLayered: [core::ffi::c_int; 2],
    pub maxSurface1D: core::ffi::c_int,
    pub maxSurface2D: [core::ffi::c_int; 2],
    pub maxSurface3D: [core::ffi::c_int; 3],
    pub maxSurface1DLayered: [core::ffi::c_int; 2],
    pub maxSurface2DLayered: [core::ffi::c_int; 3],
    pub maxSurfaceCubemap: core::ffi::c_int,
    pub maxSurfaceCubemapLayered: [core::ffi::c_int; 2],
    pub surfaceAlignment: usize,
    pub concurrentKernels: core::ffi::c_int,
    pub ECCEnabled: core::ffi::c_int,
    pub pciBusID: core::ffi::c_int,
    pub pciDeviceID: core::ffi::c_int,
    pub pciDomainID: core::ffi::c_int,
    pub tccDriver: core::ffi::c_int,
    pub asyncEngineCount: core::ffi::c_int,
    pub unifiedAddressing: core::ffi::c_int,
    pub memoryClockRate: core::ffi::c_int,
    pub memoryBusWidth: core::ffi::c_int,
    pub l2CacheSize: core::ffi::c_int,
    pub persistingL2CacheMaxSize: core::ffi::c_int,
    pub maxThreadsPerMultiProcessor: core::ffi::c_int,
    pub streamPrioritiesSupported: core::ffi::c_int,
    pub globalL1CacheSupported: core::ffi::c_int,
    pub localL1CacheSupported: core::ffi::c_int,
    pub sharedMemPerMultiprocessor: usize,
    pub regsPerMultiprocessor: core::ffi::c_int,
    pub managedMemory: core::ffi::c_int,
    pub isMultiGpuBoard: core::ffi::c_int,
    pub multiGpuBoardGroupID: core::ffi::c_int,
    pub hostNativeAtomicSupported: core::ffi::c_int,
    pub singleToDoublePrecisionPerfRatio: core::ffi::c_int,
    pub pageableMemoryAccess: core::ffi::c_int,
    pub concurrentManagedAccess: core::ffi::c_int,
    pub computePreemptionSupported: core::ffi::c_int,
    pub canUseHostPointerForRegisteredMem: core::ffi::c_int,
    pub cooperativeLaunch: core::ffi::c_int,
    pub cooperativeMultiDeviceLaunch: core::ffi::c_int,
    pub sharedMemPerBlockOptin: usize,
    pub pageableMemoryAccessUsesHostPageTables: core::ffi::c_int,
    pub directManagedMemAccessFromHost: core::ffi::c_int,
    pub maxBlocksPerMultiProcessor: core::ffi::c_int,
    pub accessPolicyMaxWindowSize: core::ffi::c_int,
    pub reservedSharedMemPerBlock: usize,
    pub hostRegisterSupported: core::ffi::c_int,
    pub sparseHipArraySupported: core::ffi::c_int,
    pub hostRegisterReadOnlySupported: core::ffi::c_int,
    pub timelineSemaphoreInteropSupported: core::ffi::c_int,
    pub memoryPoolsSupported: core::ffi::c_int,
    pub gpuDirectRDMASupported: core::ffi::c_int,
    pub gpuDirectRDMAFlushWritesOptions: core::ffi::c_uint,
    pub gpuDirectRDMAWritesOrdering: core::ffi::c_int,
    pub memoryPoolSupportedHandleTypes: core::ffi::c_uint,
    pub deferredMappingHipArraySupported: core::ffi::c_int,
    pub ipcEventSupported: core::ffi::c_int,
    pub clusterLaunch: core::ffi::c_int,
    pub unifiedFunctionPointers: core::ffi::c_int,
    pub reserved: [core::ffi::c_int; 63],
    pub hipReserved: [core::ffi::c_int; 32],
    pub gcnArchName: [core::ffi::c_char; 256],
    pub maxSharedMemoryPerMultiProcessor: usize,
    pub clockInstructionRate: core::ffi::c_int,
    pub arch: hipDeviceArch_t,
    pub hdpMemFlushCntl: *mut core::ffi::c_uint,
    pub hdpRegFlushCntl: *mut core::ffi::c_uint,
    pub cooperativeMultiDeviceUnmatchedFunc: core::ffi::c_int,
    pub cooperativeMultiDeviceUnmatchedGridDim: core::ffi::c_int,
    pub cooperativeMultiDeviceUnmatchedBlockDim: core::ffi::c_int,
    pub cooperativeMultiDeviceUnmatchedSharedMem: core::ffi::c_int,
    pub isLargeBar: core::ffi::c_int,
    pub asicRevision: core::ffi::c_int,
}

#[repr(C)]
#[derive(Debug)]
pub struct ihipStream_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct ihipModule_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct ihipModuleSymbol_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct ihipMemPoolHandle_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct ihipEvent_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct ihipGraph {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug)]
pub struct hipGraphExec {
    _private: [u8; 0],
}

pub const HIP_VERSION: u32 = 70253211;
pub const hipStreamNonBlocking: u32 = 1;
pub const hipEventBlockingSync: u32 = 1;
pub const hipEventDisableTiming: u32 = 2;
pub const hipError_t_hipSuccess: hipError_t = 0;
pub const hipError_t_hipErrorInvalidValue: hipError_t = 1;
pub const hipError_t_hipErrorOutOfMemory: hipError_t = 2;
pub const hipError_t_hipErrorNoDevice: hipError_t = 100;
pub const hipError_t_hipErrorNotFound: hipError_t = 500;
pub const hipError_t_hipErrorNotReady: hipError_t = 600;
pub const hipDeviceAttribute_t_hipDeviceAttributeCooperativeLaunch: hipDeviceAttribute_t = 10;
pub const hipDeviceAttribute_t_hipDeviceAttributeL2CacheSize: hipDeviceAttribute_t = 19;
pub const hipDeviceAttribute_t_hipDeviceAttributeComputeCapabilityMajor: hipDeviceAttribute_t = 23;
pub const hipDeviceAttribute_t_hipDeviceAttributeMaxBlocksPerMultiProcessor: hipDeviceAttribute_t = 25;
pub const hipDeviceAttribute_t_hipDeviceAttributeMaxBlockDimX: hipDeviceAttribute_t = 26;
pub const hipDeviceAttribute_t_hipDeviceAttributeMaxBlockDimY: hipDeviceAttribute_t = 27;
pub const hipDeviceAttribute_t_hipDeviceAttributeMaxBlockDimZ: hipDeviceAttribute_t = 28;
pub const hipDeviceAttribute_t_hipDeviceAttributeMaxGridDimX: hipDeviceAttribute_t = 29;
pub const hipDeviceAttribute_t_hipDeviceAttributeMaxGridDimY: hipDeviceAttribute_t = 30;
pub const hipDeviceAttribute_t_hipDeviceAttributeMaxGridDimZ: hipDeviceAttribute_t = 31;
pub const hipDeviceAttribute_t_hipDeviceAttributeMaxThreadsPerBlock: hipDeviceAttribute_t = 56;
pub const hipDeviceAttribute_t_hipDeviceAttributeMaxThreadsPerMultiProcessor: hipDeviceAttribute_t = 57;
pub const hipDeviceAttribute_t_hipDeviceAttributeComputeCapabilityMinor: hipDeviceAttribute_t = 61;
pub const hipDeviceAttribute_t_hipDeviceAttributeMultiprocessorCount: hipDeviceAttribute_t = 63;
pub const hipDeviceAttribute_t_hipDeviceAttributeMaxRegistersPerBlock: hipDeviceAttribute_t = 71;
pub const hipDeviceAttribute_t_hipDeviceAttributeMaxRegistersPerMultiprocessor: hipDeviceAttribute_t = 72;
pub const hipDeviceAttribute_t_hipDeviceAttributeMaxSharedMemoryPerBlock: hipDeviceAttribute_t = 74;
pub const hipDeviceAttribute_t_hipDeviceAttributeSharedMemPerBlockOptin: hipDeviceAttribute_t = 75;
pub const hipDeviceAttribute_t_hipDeviceAttributeWarpSize: hipDeviceAttribute_t = 87;
pub const hipDeviceAttribute_t_hipDeviceAttributeMemoryPoolsSupported: hipDeviceAttribute_t = 88;
pub const hipDeviceAttribute_t_hipDeviceAttributeMaxSharedMemoryPerMultiprocessor: hipDeviceAttribute_t = 10002;
pub const hipDeviceAttribute_t_hipDeviceAttributePhysicalMultiProcessorCount: hipDeviceAttribute_t = 10015;
pub const hipFunction_attribute_HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: hipFunction_attribute = 0;
pub const hipFunction_attribute_HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: hipFunction_attribute = 1;
pub const hipFunction_attribute_HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: hipFunction_attribute = 3;
pub const hipFunction_attribute_HIP_FUNC_ATTRIBUTE_NUM_REGS: hipFunction_attribute = 4;
pub const hipFunction_attribute_HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: hipFunction_attribute = 8;
pub const hipMemPoolAttr_hipMemPoolAttrReleaseThreshold: hipMemPoolAttr = 4;
pub const hipMemPoolAttr_hipMemPoolAttrReservedMemCurrent: hipMemPoolAttr = 5;
pub const hipMemPoolAttr_hipMemPoolAttrUsedMemCurrent: hipMemPoolAttr = 7;
pub const hipStreamCaptureMode_hipStreamCaptureModeThreadLocal: hipStreamCaptureMode = 1;
pub const hipStreamCaptureStatus_hipStreamCaptureStatusNone: hipStreamCaptureStatus = 0;
pub const hipExternalMemoryHandleType_enum_hipExternalMemoryHandleTypeOpaqueFd: hipExternalMemoryHandleType_enum = 1;

include!("hip_functions.rs");
