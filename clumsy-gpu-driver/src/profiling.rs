//! Optional native profiler annotations and sampled GPU event durations.
//! Native ranges do not synchronize a device. `profiling,cuda` uses NVTX3;
//! `profiling,hip` uses ROCprofiler SDK ROCTx. Missing ROCTx is a warned no-op.
//! The independent `fastrace` feature records stream intervals as properties of
//! host spans; it does not align device clocks with a host trace timeline.
use core::{
    ffi::CStr,
    marker::PhantomData,
};

#[cfg(feature = "fastrace")]
pub(crate) mod gpu;
#[cfg(all(feature = "fastrace", any(feature = "cuda", feature = "hip", test)))]
pub(crate) mod transfer;
#[cfg(all(feature = "fastrace", test))]
pub(crate) static TEST_REPORTER: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[cfg(feature = "fastrace")]
pub use gpu::{
    GpuSample,
    GpuSpan,
    GpuSuppression,
    GpuTraceQueue,
    GpuTraceStats,
    drain_gpu,
    gpu_span,
    probe_gpu,
    suppress_gpu,
};

// Keep the timing guard strictly around the native submission. In particular,
// neither a transfer completion event nor its blocking wait belongs inside it.
#[inline]
pub(crate) fn copy<B: crate::GpuBackend>(
    stream: &crate::Stream<B>,
    upload: bool,
    bytes: usize,
    submit: impl FnOnce() -> crate::Result<()>,
) -> crate::Result<()> {
    #[cfg(feature = "fastrace")]
    let mut gpu = gpu::copy_span(stream, upload, bytes);
    #[cfg(not(feature = "fastrace"))]
    let _ = (stream, upload, bytes);
    let result = submit();
    #[cfg(feature = "fastrace")]
    if result.is_err() {
        gpu.submission_failed();
    }
    result
}

/// Annotate nested synchronous host work. Never hold a thread-stack range across
/// `.await`: a closure returning a future annotates creation, not its later polls.
/// The closure form closes on return and unwind. Labels/payloads are not formatted.
#[inline(always)]
pub fn range<R>(message: &CStr, payload: u64, work: impl FnOnce() -> R) -> R {
    #[cfg(all(feature = "profiling", feature = "cuda"))]
    let _nvtx = nvtx::Range::start(message, payload);
    #[cfg(all(feature = "profiling", feature = "hip"))]
    let _roctx = roctx::Range::start(message);
    let _ = (message, payload);
    work()
}
/// An instantaneous host annotation. ROCTx carries the message, not the payload.
#[inline(always)]
pub fn mark(message: &CStr, payload: u64) {
    #[cfg(all(feature = "profiling", feature = "cuda"))]
    nvtx::mark(message, payload);
    #[cfg(all(feature = "profiling", feature = "hip"))]
    roctx::mark(message);
    let _ = (message, payload);
}
/// An independently identified host span. Spans may overlap and end out of order,
/// including across local task suspension. This is host elapsed time, not proof
/// of GPU completion; cancellation closes the annotation, not the submitted work.
#[must_use = "retain the span until the annotated host operation ends"]
pub struct Span {
    #[cfg(all(feature = "profiling", feature = "cuda"))]
    nvtx: u64,
    #[cfg(all(feature = "profiling", feature = "hip"))]
    roctx: Option<(&'static roctx::Api, u64)>,
    _local: PhantomData<alloc::rc::Rc<()>>,
}
impl Span {
    #[inline]
    pub fn start(message: &CStr, payload: u64) -> Self {
        let _ = (message, payload);
        Self {
            #[cfg(all(feature = "profiling", feature = "cuda"))]
            nvtx: nvtx::start(message, payload),
            #[cfg(all(feature = "profiling", feature = "hip"))]
            roctx: roctx::start(message),
            _local: PhantomData,
        }
    }
}
impl Drop for Span {
    #[inline]
    fn drop(&mut self) {
        #[cfg(all(feature = "profiling", feature = "cuda"))]
        nvtx::end(self.nvtx);
        #[cfg(all(feature = "profiling", feature = "hip"))]
        if let Some((api, id)) = self.roctx {
            unsafe {
                (api.stop)(id);
            }
        }
    }
}

#[cfg(all(feature = "profiling", feature = "cuda"))]
mod nvtx {
    use core::{
        ffi::{
            CStr,
            c_int,
        },
        marker::PhantomData,
    };
    // The C bridge builds attributes using the official NVTX3 header, avoiding
    // a second Rust ABI declaration of its unions and versioned structs.
    #[link(name = "clumsy_nvtx3", kind = "static")]
    unsafe extern "C" {
        fn clumsy_nvtx_push(message: *const core::ffi::c_char, payload: u64) -> c_int;
        fn clumsy_nvtx_pop() -> c_int;
        fn clumsy_nvtx_start(message: *const core::ffi::c_char, payload: u64) -> u64;
        fn clumsy_nvtx_end(id: u64);
        fn clumsy_nvtx_mark(message: *const core::ffi::c_char, payload: u64);
    }

    pub(super) fn start(message: &CStr, payload: u64) -> u64 {
        unsafe { clumsy_nvtx_start(message.as_ptr(), payload) }
    }
    pub(super) fn end(id: u64) {
        if id != 0 {
            unsafe {
                clumsy_nvtx_end(id);
            }
        }
    }
    pub(super) fn mark(message: &CStr, payload: u64) {
        unsafe {
            clumsy_nvtx_mark(message.as_ptr(), payload);
        }
    }
    pub(super) struct Range(PhantomData<*mut ()>);
    impl Range {
        pub(super) fn start(message: &CStr, payload: u64) -> Self {
            unsafe {
                clumsy_nvtx_push(message.as_ptr(), payload);
            }
            Self(PhantomData)
        }
    }
    impl Drop for Range {
        fn drop(&mut self) {
            unsafe {
                clumsy_nvtx_pop();
            }
        }
    }
}

#[cfg(all(feature = "profiling", feature = "hip"))]
mod roctx {
    use core::{
        ffi::{
            CStr,
            c_char,
            c_int,
        },
        marker::PhantomData,
    };
    use libloading::Library;
    use std::sync::OnceLock;

    // Modern ROCprofiler SDK ROCTx; no HIP headers or startup link dependency.
    // https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofiler-sdk-roctx.html
    type Push = unsafe extern "C" fn(*const c_char) -> c_int;
    type Pop = unsafe extern "C" fn() -> c_int;
    // ROCTx's roctx_range_id_t is uint64_t. These signatures follow its public
    // roctx.h; ABI qualification checks them against the matching SDK header.
    type Start = unsafe extern "C" fn(*const c_char) -> u64;
    type Stop = unsafe extern "C" fn(u64);
    type Mark = unsafe extern "C" fn(*const c_char);
    pub(super) struct Api {
        _library: Library,
        push: Push,
        pop: Pop,
        start: Start,
        pub(super) stop: Stop,
        mark: Mark,
    }
    impl Api {
        unsafe fn load(name: &std::path::Path) -> Result<Self, libloading::Error> {
            let library = Library::new(name)?;
            let push = *library.get::<Push>(b"roctxRangePushA\0")?;
            let pop = *library.get::<Pop>(b"roctxRangePop\0")?;
            let start = *library.get::<Start>(b"roctxRangeStartA\0")?;
            let stop = *library.get::<Stop>(b"roctxRangeStop\0")?;
            let mark = *library.get::<Mark>(b"roctxMarkA\0")?;
            Ok(Self {
                _library: library,
                push,
                pop,
                start,
                stop,
                mark,
            })
        }
        fn get() -> Option<&'static Self> {
            static API: OnceLock<Option<Api>> = OnceLock::new();
            API.get_or_init(|| {
                if let Some(path)=std::env::var_os("CLUMSY_ROCTX_LIBRARY") {
                    return match unsafe {Self::load(std::path::Path::new(&path))} {
                        Ok(api)=>Some(api),Err(e)=>{std::eprintln!("clumsy profiling: ROCTx disabled: CLUMSY_ROCTX_LIBRARY={path:?}: {}",crate::sys::loader_detail(&e));None},
                    };
                }
                #[cfg(feature="vendor-library")]
                if let Some(selected)=crate::vendor::library("CLUMSY_ROCTX_LIBRARY") {
                    return match selected {
                        Ok(path)=>match unsafe {Self::load(&path)} {Ok(api)=>Some(api),Err(e)=>{std::eprintln!("clumsy profiling: selected ROCTx {} failed: {}",path.display(),crate::sys::loader_detail(&e));None}},
                        Err(e)=>{std::eprintln!("clumsy profiling: selected ROCTx unavailable: {e}");None},
                    };
                }
                let mut last = None;
                let roots=crate::environment::HIP_ROOTS.iter().filter_map(std::env::var_os).filter(|value|!value.is_empty())
                    .map(std::path::PathBuf::from).flat_map(|p|[p.join("lib"),p])
                    .chain([std::path::PathBuf::from("/opt/rocm/lib"),std::path::PathBuf::new()]);
                for name in roots.flat_map(|p|["librocprofiler-sdk-roctx.so","librocprofiler-sdk-roctx.so.1","librocprofiler-sdk-roctx.so.0"].map(|n|p.join(n))) {
                    match unsafe { Self::load(&name) } {
                        Ok(api) => return Some(api), Err(error) => last = Some(error),
                    }
                }
                std::eprintln!("clumsy profiling: ROCTx ranges disabled: could not load librocprofiler-sdk-roctx with marker/range symbols; check ROCM_PATH or the library search path ({last:?})");
                None
            }).as_ref()
        }
    }
    pub(super) fn start(message: &CStr) -> Option<(&'static Api, u64)> {
        let api = Api::get()?;
        Some((api, unsafe { (api.start)(message.as_ptr()) }))
    }
    pub(super) fn mark(message: &CStr) {
        if let Some(api) = Api::get() {
            unsafe {
                (api.mark)(message.as_ptr());
            }
        }
    }
    pub(super) struct Range {
        api: &'static Api,
        _thread: PhantomData<*mut ()>,
    }
    impl Range {
        pub(super) fn start(message: &CStr) -> Option<Self> {
            let api = Api::get()?;
            // Both symbols and the library remain live through the matching pop.
            unsafe {
                (api.push)(message.as_ptr());
            }
            Some(Self {
                api,
                _thread: PhantomData,
            })
        }
    }
    impl Drop for Range {
        fn drop(&mut self) {
            unsafe {
                (self.api.pop)();
            }
        }
    }
}
