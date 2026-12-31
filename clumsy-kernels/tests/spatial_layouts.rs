//! Focused spatial-coordinate qualification against an explicitly supplied conv image.
#![cfg(any(feature = "cuda", feature = "hip"))]
#[path = "../conv/tests/support/spatial.rs"]
mod fixtures;
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::{
    TypedKernel,
    launch::LaunchDecision,
};
use clumsy_gpu_driver::{
    Device,
    Stream,
};
use clumsy_kernels::{
    Image,
    Modules,
    NativeLoader,
    Target,
};
use std::{
    path::Path,
    rc::Rc,
};

trait TestBackend: NativeLoader {
    fn image_target(modules: &Modules<Self>) -> Target;
}
#[cfg(feature = "cuda")]
impl TestBackend for clumsy_gpu_driver::Cuda {
    fn image_target(modules: &Modules<Self>) -> Target {
        let (major, minor) = modules.gpu().compute_capability;
        Target::Sm(major * 10 + minor)
    }
}
#[cfg(feature = "hip")]
impl TestBackend for clumsy_gpu_driver::Hip {
    fn image_target(modules: &Modules<Self>) -> Target {
        Target::Gfx(modules.gfx().to_owned().into())
    }
}
struct Native<B: TestBackend> {
    modules: Modules<B>,
    stream: Rc<Stream<B>>,
    cases: usize,
}
impl<B: TestBackend> Native<B> {
    fn new(directory: &Path) -> Result<Self> {
        let device = Device::<B>::new(0)?;
        let stream = device.new_stream()?;
        let images = Image::from_directory(directory)?;
        let supplied = images
            .iter()
            .filter(|image| image.module().as_ref() == "conv")
            .filter_map(Image::target)
            .cloned()
            .collect::<Vec<_>>();
        let modules = Modules::with_images(device, images)?;
        let target = B::image_target(&modules);
        ensure!(
            supplied.iter().filter(|t| **t == target).count() == 1,
            "missing exact conv image for {target} in {}",
            directory.display()
        );
        println!("SPATIAL_IMAGE {} conv {target}", directory.display());
        println!("SPATIAL_DEVICE {:?}", modules.gpu());
        Ok(Self {
            modules,
            stream,
            cases: 0,
        })
    }
}
impl<B: TestBackend> fixtures::Runner for Native<B> {
    type Error = anyhow::Error;
    fn case<A>(
        &mut self,
        name: &str,
        kernel: TypedKernel<A>,
        work: u64,
        initial: &[Vec<u8>],
        expected: &[u8],
        bind: impl Fn(&[usize]) -> A,
    ) -> Result<()> {
        let mut storage = initial
            .iter()
            .map(|bytes| self.stream.clone_htod(bytes))
            .collect::<Result<Vec<_>, _>>()?;
        let guards = storage
            .iter_mut()
            .map(|buffer| buffer.device_ptr_mut(&self.stream))
            .collect::<Result<Vec<_>, _>>()?;
        let pointers = guards.iter().map(|(pointer, _)| *pointer as usize).collect::<Vec<_>>();
        let args = bind(&pointers);
        let entry = self.modules.resolve(&clumsy_kernels::CONV, &kernel)?;
        let plan = self.modules.plan_resolved(&entry, &args, &())?;
        ensure!(
            matches!(plan, LaunchDecision::Skip) == (work == 0),
            "{name}: empty work decision"
        );
        println!(
            "SPATIAL_CASE {name} entry={} argument_bytes={} plan={plan:?}",
            entry.name(),
            kernel.parameter_size()
        );
        // Fixture allocations stay alive through completion and their access
        // guards cover enqueue; the resolver supplies the entry's actual plan.
        unsafe {
            self.modules.launch_resolved(&self.stream, &entry, &args, &())?;
        }
        drop(guards);
        self.stream.synchronize_raw()?;
        self.stream.context().check_err()?;
        for (slot, buffer) in storage.iter().enumerate() {
            let wanted = if slot + 1 == storage.len() {
                expected
            } else {
                &initial[slot]
            };
            let mut actual = vec![0; wanted.len()];
            self.stream.memcpy_dtoh(buffer, &mut actual)?;
            if let Some(at) = actual.iter().zip(wanted).position(|(a, b)| a != b) {
                anyhow::bail!("{name}: buffer {slot}, byte {at}: {} != {}", actual[at], wanted[at]);
            }
        }
        self.cases += 1;
        Ok(())
    }
}
fn supplied<B: TestBackend>() -> Result<Native<B>> {
    let directory = std::env::var_os("CLUMSY_KERNEL_IMAGES")
        .context("set CLUMSY_KERNEL_IMAGES to a directory containing the rebuilt conv image")?;
    Native::<B>::new(Path::new(&directory))
}
#[test]
#[ignore = "requires a supplied CUDA conv image and a CUDA device"]
#[cfg(feature = "cuda")]
fn cuda_pointwise() -> Result<()> {
    fixtures::pointwise(&mut supplied::<clumsy_gpu_driver::Cuda>()?)
}
#[test]
#[ignore = "requires a supplied HIP conv image and a HIP device"]
#[cfg(feature = "hip")]
fn hip_pointwise() -> Result<()> {
    fixtures::pointwise(&mut supplied::<clumsy_gpu_driver::Hip>()?)
}
fn run<B: TestBackend>() -> Result<()> {
    let mut runner = supplied::<B>()?;
    fixtures::convolutions(&mut runner)?;
    fixtures::columns(&mut runner)?;
    fixtures::pooling(&mut runner)?;
    fixtures::resizing(&mut runner)?;
    fixtures::bicubic(&mut runner)?;
    println!("SPATIAL_PASS cases={}", runner.cases);
    Ok(())
}
#[test]
#[ignore = "requires a supplied CUDA conv image and a CUDA device"]
#[cfg(feature = "cuda")]
fn cuda_spatial_layouts() -> Result<()> {
    run::<clumsy_gpu_driver::Cuda>()
}
#[test]
#[ignore = "requires a supplied HIP conv image and a HIP device"]
#[cfg(feature = "hip")]
fn hip_spatial_layouts() -> Result<()> {
    run::<clumsy_gpu_driver::Hip>()
}
