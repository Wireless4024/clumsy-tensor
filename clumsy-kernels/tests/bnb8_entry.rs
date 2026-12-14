//! Exact BNB8 packet/entry qualification against an explicitly supplied optim image.
#![cfg(any(feature = "cuda", feature = "hip"))]

use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::{
    BF16,
    Entry,
    launch::LaunchDecision,
    memory::Global,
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
use clumsy_kernels_optim::{
    AdamWConfig,
    bnb8::{
        BLOCK,
        Bnb8Args,
    },
};
use std::{
    path::Path,
    rc::Rc,
};

const GUARD: usize = 16;
const BUFFER_NAMES: [&str; 8] = [
    "parameter",
    "master",
    "gradient",
    "first",
    "second",
    "first_scale",
    "second_scale",
    "status",
];

trait Sample {
    fn bytes(values: impl Iterator<Item = f32>) -> Vec<u8>;
}
impl Sample for f32 {
    fn bytes(values: impl Iterator<Item = f32>) -> Vec<u8> {
        values.flat_map(f32::to_ne_bytes).collect()
    }
}
impl Sample for BF16 {
    fn bytes(values: impl Iterator<Item = f32>) -> Vec<u8> {
        values
            .flat_map(|value| BF16::from_f32(value).to_bits().to_ne_bytes())
            .collect()
    }
}
fn guarded(bytes: Vec<u8>) -> Vec<u8> {
    let mut storage = vec![0xa5; GUARD];
    storage.extend(bytes);
    storage.extend([0xa5; GUARD]);
    storage
}

struct Fixture {
    initial: [Vec<u8>; 8],
    expected: [Vec<u8>; 8],
    len: usize,
    use_master: bool,
    gradient_bf16: bool,
}
impl Fixture {
    fn new<T: Sample>(len: usize, use_master: bool, gradient_bf16: bool) -> Self {
        assert!(len == 0 || len == BLOCK + 1);
        let blocks = len.div_ceil(BLOCK);
        let gradient = (0..len).map(|i| [-1., 0., 1.][i % 3]);
        let initial = [
            guarded(T::bytes((0..len).map(|_| 2.))),
            guarded(f32::bytes((0..len).map(|_| 4.))),
            guarded(if gradient_bf16 {
                BF16::bytes(gradient)
            } else {
                f32::bytes(gradient)
            }),
            guarded(vec![127; len]),
            guarded(vec![0; len]),
            guarded(f32::bytes((0..blocks).map(|_| 0.))),
            guarded(f32::bytes((0..blocks).map(|_| 0.))),
            guarded(vec![99; blocks]),
        ];
        let mut expected = initial.clone();
        // With beta1 = beta2 = 0, fresh moments are g and g². Decay is 31/32
        // and the update is g/16. These results are exact in F32 and BF16.
        // A distinct master value proves the entry reads it when enabled.
        let updates = if use_master {
            [63. / 16., 31. / 8., 61. / 16.]
        } else {
            [2., 31. / 16., 15. / 8.]
        };
        expected[0] = guarded(T::bytes((0..len).map(|i| updates[i % 3])));
        if use_master {
            expected[1] = guarded(f32::bytes((0..len).map(|i| updates[i % 3])));
        }
        expected[3] = guarded((0..len).map(|i| [0, 127, 255][i % 3]).collect());
        expected[4] = guarded((0..len).map(|i| [255, 0, 255][i % 3]).collect());
        // Index 256 has g = 0: the partial block exercises zero scales and
        // their canonical codes, while the full block has both maxima = 1.
        expected[5] = guarded(f32::bytes((0..blocks).map(|block| if block == 0 { 1. } else { 0. })));
        expected[6] = expected[5].clone();
        expected[7] = guarded(vec![0; blocks]);
        Self {
            initial,
            expected,
            len,
            use_master,
            gradient_bf16,
        }
    }

    fn packet<T>(&self, pointers: &[usize]) -> Bnb8Args<T> {
        // Device allocations are aligned; the prefix preserves F32/BF16
        // alignment. Empty work deliberately supplies only null pointers.
        let at = |slot: usize| {
            if self.len == 0 {
                core::ptr::null_mut::<u8>()
            } else {
                (pointers[slot] + GUARD) as *mut u8
            }
        };
        Bnb8Args {
            parameter: Global::new_mut(at(0).cast()),
            master: Global::new_mut(at(1).cast()),
            gradient: Global::new(at(2).cast_const()),
            first: Global::new_mut(at(3)),
            second: Global::new_mut(at(4)),
            first_scale: Global::new_mut(at(5).cast()),
            second_scale: Global::new_mut(at(6).cast()),
            status: Global::new_mut(at(7)),
            len: self.len as u64,
            use_master: u32::from(self.use_master),
            gradient_bf16: u32::from(self.gradient_bf16),
            coefficients: AdamWConfig {
                nesterov: false,
                learning_rate: 0.125,
                beta1: 0.,
                beta2: 0.,
                epsilon: 1.,
                weight_decay: 0.25,
            }
            .prepare(1)
            .expect("valid exact fixture"),
        }
    }
}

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
}
impl<B: TestBackend> Native<B> {
    fn new(directory: &Path) -> Result<Self> {
        let device = Device::<B>::new(0)?;
        let stream = device.new_stream()?;
        let images = Image::from_directory(directory)?;
        let supplied = images
            .iter()
            .filter(|image| image.module().as_ref() == "optim")
            .filter_map(Image::target)
            .cloned()
            .collect::<Vec<_>>();
        let modules = Modules::with_images(device, images)?;
        let target = B::image_target(&modules);
        ensure!(
            supplied.iter().filter(|t| **t == target).count() == 1,
            "missing exact optim image for {target} in {}",
            directory.display()
        );
        println!("BNB8_IMAGE {} optim {target}", directory.display());
        println!("BNB8_DEVICE {:?}", modules.gpu());
        Ok(Self { modules, stream })
    }

    fn case<T: Sample>(&mut self, len: usize, use_master: bool, gradient_bf16: bool) -> Result<()>
    where
        Bnb8Args<T>: Entry,
    {
        let name = format!(
            "{} len={len} master={use_master} gradient_bf16={gradient_bf16}",
            core::any::type_name::<T>()
        );
        let fixture = Fixture::new::<T>(len, use_master, gradient_bf16);
        let mut storage = fixture
            .initial
            .iter()
            .map(|bytes| self.stream.clone_htod(bytes))
            .collect::<Result<Vec<_>, _>>()?;
        let guards = storage
            .iter_mut()
            .map(|buffer| buffer.device_ptr_mut(&self.stream))
            .collect::<Result<Vec<_>, _>>()?;
        let pointers = guards.iter().map(|(pointer, _)| *pointer as usize).collect::<Vec<_>>();
        let args = fixture.packet::<T>(&pointers);
        let kernel = <Bnb8Args<T> as Entry>::KERNEL;
        let entry = self.modules.resolve(&clumsy_kernels::OPTIM, &kernel)?;
        let plan = self.modules.plan_resolved(&entry, &args, &())?;
        ensure!(
            matches!(plan, LaunchDecision::Skip) == (len == 0),
            "{name}: empty work decision"
        );
        if let LaunchDecision::Run(plan) = &plan {
            ensure!(
                plan.config.workgroup_size == [BLOCK as u32, 1, 1] && plan.work_items == len.div_ceil(BLOCK) as u64,
                "{name}: BNB8 work geometry"
            );
        }
        println!(
            "BNB8_CASE {name} entry={} argument_bytes={} plan={plan:?}",
            entry.name(),
            kernel.parameter_size()
        );
        // SAFETY: Every packet extent is initialized, aligned and disjoint. Allocations
        // live through completion; access guards cover enqueue, and the entry
        // supplies its exact 256-thread plan (or skips the all-null packet).
        unsafe {
            self.modules.launch_resolved(&self.stream, &entry, &args, &())?;
        }
        drop(guards);
        self.stream.synchronize_raw()?;
        self.stream.context().check_err()?;
        for (slot, buffer) in storage.iter().enumerate() {
            let wanted = &fixture.expected[slot];
            let mut actual = vec![0; wanted.len()];
            self.stream.memcpy_dtoh(buffer, &mut actual)?;
            if let Some(at) = actual.iter().zip(wanted).position(|(a, b)| a != b) {
                anyhow::bail!(
                    "{name}: {} byte {at}: {} != {}",
                    BUFFER_NAMES[slot],
                    actual[at],
                    wanted[at]
                );
            }
        }
        Ok(())
    }
}

fn run<B: TestBackend>() -> Result<()> {
    let directory = std::env::var_os("CLUMSY_KERNEL_IMAGES")
        .context("set CLUMSY_KERNEL_IMAGES to a directory containing the rebuilt optim image")?;
    let mut native = Native::<B>::new(Path::new(&directory))?;
    for len in [0, BLOCK + 1] {
        for use_master in [false, true] {
            for gradient_bf16 in [false, true] {
                native.case::<f32>(len, use_master, gradient_bf16)?;
                native.case::<BF16>(len, use_master, gradient_bf16)?;
            }
        }
    }
    println!("BNB8_PASS cases=16");
    Ok(())
}

#[test]
#[ignore = "requires a supplied CUDA optim image and a CUDA device"]
#[cfg(feature = "cuda")]
fn cuda_bnb8_entry() -> Result<()> {
    run::<clumsy_gpu_driver::Cuda>()
}
#[test]
#[ignore = "requires a supplied HIP optim image and a HIP device"]
#[cfg(feature = "hip")]
fn hip_bnb8_entry() -> Result<()> {
    run::<clumsy_gpu_driver::Hip>()
}
