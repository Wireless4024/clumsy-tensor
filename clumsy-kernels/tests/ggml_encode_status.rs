#![cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
//! Check the raw cooperative encoder status before Tensor error decoding.
use anyhow::{
    Context,
    Result,
};
use clumsy_compute::{
    BF16,
    encoding::{
        Block,
        IQ4_XS,
        Q4_K,
        Q5_K,
        Q6_K,
        codec::{
            EncodeArgs,
            EncodeKernel,
        },
    },
    memory::Global,
};
use clumsy_gpu_driver::Device;
use clumsy_kernels::{
    GGML,
    Image,
    Modules,
    NativeLoader,
    Target,
    ggml::block_codec::Codecs,
};
use std::rc::Rc;

fn check<D: NativeLoader, B: Block<Parameter = ()>>(device: &Rc<Device<D>>, modules: &mut Modules<D>) -> Result<()>
where
    BF16: EncodeKernel<B, Codecs>,
{
    let stream = device.new_stream()?;
    let kernel = <BF16 as EncodeKernel<B, Codecs>>::ENCODE;
    let entry = modules.resolve(&GGML, &kernel)?;
    // An overflow in a different group is masked only when the NaN is in the same block.
    for (nan_at, expected) in [(0, 1u32), (256, 3u32)] {
        let mut x = [BF16::from_f32(0.); 512];
        x[32] = BF16::from_f32(2f32.powi(70));
        x[nan_at] = BF16::from_f32(f32::NAN);
        let src = stream.clone_htod(&x)?;
        let mut dst = stream.clone_htod(&vec![0u8; 2 * size_of::<B>()])?;
        let mut status = stream.clone_htod(&[0u32])?;
        {
            let (s, _s) = src.device_ptr(&stream)?;
            let (o, _o) = dst.device_ptr_mut(&stream)?;
            let (p, _p) = status.device_ptr_mut(&stream)?;
            let args = EncodeArgs {
                source: Global::new(s as *const BF16),
                parameters: Global::new(core::ptr::null()),
                output: Global::new_mut(o as *mut B),
                status: Global::new_mut(p as *mut u32),
                blocks: 2,
            };
            // Two complete BF16 superblocks, two aligned packed outputs and a zeroed status word.
            unsafe {
                modules.launch_resolved(&stream, &entry, &args, &())?;
            }
        }
        assert_eq!(
            stream.clone_dtoh(&status)?[0],
            expected,
            "{} NaN at {nan_at}",
            kernel.name()
        );
    }
    Ok(())
}

fn run<D: NativeLoader>(device: Rc<Device<D>>, target: Target, var: &str) -> Result<()> {
    let path = std::env::var_os(var).with_context(|| format!("set {var} to the GGML image"))?;
    let image = Image::Raw {
        module: "ggml".into(),
        target,
        bytes: std::fs::read(path)?.into(),
    };
    let mut modules = Modules::with_images(device.clone(), vec![image])?;
    check::<_, Q4_K>(&device, &mut modules)?;
    check::<_, Q5_K>(&device, &mut modules)?;
    check::<_, Q6_K>(&device, &mut modules)?;
    check::<_, IQ4_XS>(&device, &mut modules)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and CLUMSY_GGML_CUDA_IMAGE"]
fn cuda_ggml_encode_status() -> Result<()> {
    let device = Device::<clumsy_gpu_driver::Cuda>::new(0)?;
    let (major, minor) = device.gpu().compute_capability;
    run(device, Target::Sm(major * 10 + minor), "CLUMSY_GGML_CUDA_IMAGE")
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP and CLUMSY_GGML_HIP_IMAGE"]
fn hip_ggml_encode_status() -> Result<()> {
    let device = Device::<clumsy_gpu_driver::Hip>::new(0)?;
    let target = Target::Gfx(device.gfx_arch()?.into());
    run(device, target, "CLUMSY_GGML_HIP_IMAGE")
}
