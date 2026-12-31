#![cfg(any(feature = "cuda", feature = "hip"))]
//! Run the shared attention oracle on the actual loaded NN image.
#[path = "../nn/tests/support/cache.rs"]
mod cache;
#[path = "../nn/tests/support/flash.rs"]
mod fixture;
use clumsy_compute::TypedKernel;
use clumsy_gpu_driver::{
    Device,
    Stream,
};
use clumsy_kernels::{
    Image,
    Modules,
    NN,
    NativeLoader,
};
use std::rc::Rc;

struct Native<B: NativeLoader>(Modules<B>, Rc<Stream<B>>);
impl<B: NativeLoader> fixture::Launch for Native<B> {
    unsafe fn submit<A>(&mut self, entry: TypedKernel<A>, packet: A) {
        unsafe {
            self.0.launch(&NN, &self.1, &entry, &packet, &()).unwrap();
        }
    }
}

impl<B: NativeLoader> cache::Runner for Native<B> {
    fn batch(&mut self, words: &mut [u32], f: impl FnOnce(&mut Self, *mut u32)) {
        let stream = self.1.clone();
        let mut buf = stream.clone_htod(words).unwrap();
        {
            let (p, _guard) = buf.device_ptr_mut(&stream).unwrap();
            f(self, p as *mut u32);
        }
        stream.memcpy_dtoh(&buf, words).unwrap();
        stream.context().check_err().unwrap();
    }
}

fn caches<B: NativeLoader>(tf32: bool) {
    let mut native = device::<B>();
    cache::cases(&mut native, tf32);
    let gpu = native.0.module_gpu(&NN).unwrap();
    eprintln!(
        "{:?} {} lanes: cache and scaled attention cases matched (TF32: {tf32}, Q8_0: {})",
        gpu.backend,
        gpu.subgroup_size,
        cfg!(feature = "ggml")
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA sm_89+ and a matching NN image with PTX 8.4+"]
fn cuda_cache() {
    caches::<clumsy_gpu_driver::Cuda>(true);
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP with matching NN image"]
fn hip_cache() {
    caches::<clumsy_gpu_driver::Hip>(false);
}

fn device<B: NativeLoader>() -> Native<B> {
    let device = Device::<B>::new(0).unwrap();
    let stream = device.new_stream().unwrap();
    let images = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES")
        .map(|path| Image::from_directory(std::path::Path::new(&path)).unwrap())
        .unwrap_or_default();
    Native(Modules::with_images(device, images).unwrap(), stream)
}

fn exercise<B: NativeLoader>(configure: impl FnOnce(&mut Modules<B>) -> bool) {
    let mut native = device::<B>();
    let stream = native.1.clone();
    let resident = configure(&mut native.0);
    fixture::cases(resident, |case, values, scratch| {
        let meta = stream.clone_htod(&case.meta).unwrap();
        let mut data = stream.clone_htod(values).unwrap();
        let mut work = stream.clone_htod(scratch).unwrap();
        {
            let (m, _m) = meta.device_ptr(&stream).unwrap();
            let (x, _x) = data.device_ptr_mut(&stream).unwrap();
            let (w, _w) = work.device_ptr_mut(&stream).unwrap();
            // SAFETY: the guards cover all launches; full allocations survive readback.
            unsafe {
                case.run(&mut native, x as *mut _, m as *const _, w as *mut _);
            }
        }
        stream.memcpy_dtoh(&data, values).unwrap();
        stream.memcpy_dtoh(&work, scratch).unwrap();
        stream.context().check_err().unwrap();
    });
    let gpu = native.0.module_gpu(&NN).unwrap();
    eprintln!(
        "{:?} {} lanes: shared FA2 cases matched (resident: {resident})",
        gpu.backend, gpu.subgroup_size
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA with matching NN image"]
fn cuda_flash() {
    use clumsy_kernels::{
        ImageFact,
        ImageReader,
        nn::flash::{
            RESIDENT_BYTES,
            clumsy_flash_backward_dense,
            clumsy_flash_backward_resident,
        },
    };
    struct Resident;
    impl ImageFact for Resident {
        type Value = bool;
        fn read(image: &ImageReader<'_>) -> anyhow::Result<bool> {
            let name = std::ffi::CString::new(clumsy_flash_backward_resident::TYPED.name())?;
            Ok(image.gpu().shared_bytes_per_workgroup_optin >= RESIDENT_BYTES && image.has_export(&name)?)
        }
    }
    exercise::<clumsy_gpu_driver::Cuda>(|modules| {
        let resident = *modules.image_fact::<Resident>(&NN).unwrap();
        if resident {
            modules
                .set_max_dynamic_shared_bytes(&NN, &clumsy_flash_backward_resident::TYPED, RESIDENT_BYTES)
                .unwrap();
            modules
                .set_max_dynamic_shared_bytes(&NN, &clumsy_flash_backward_dense::TYPED, RESIDENT_BYTES)
                .unwrap();
        }
        resident
    });
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP with matching NN image"]
fn hip_flash() {
    exercise::<clumsy_gpu_driver::Hip>(|_| false);
}
