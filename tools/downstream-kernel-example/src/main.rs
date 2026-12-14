use anyhow::{
    Result,
    ensure,
};
use clumsy_compute::memory::Global;
use clumsy_tensor::Device;
use independent_kernel::{
    Args,
    external_add,
};
static MODULE: std::sync::LazyLock<clumsy_kernels::Module> =
    std::sync::LazyLock::new(|| clumsy_kernels::include_module!("external"));
#[cfg(feature = "cuda")]
mod explicit;
#[cfg(any(feature = "cuda", feature = "hip"))]
fn gpu<B: clumsy_gpu_driver::GpuBackend>(
    device: &Device,
    stream: &std::rc::Rc<clumsy_gpu_driver::Stream<B>>,
    input: &[u32],
) -> Result<Vec<u32>> {
    let mut buffer = stream.clone_htod(input)?;
    let (address, guard) = buffer.device_ptr_mut(stream)?;
    let args = Args {
        values: Global::new_mut(address as *mut u32),
        len: input.len() as u64,
    };
    unsafe {
        device.launch(&MODULE, &external_add::TYPED, &args, &())?;
    }
    drop(guard);
    Ok(stream.clone_dtoh(&buffer)?)
}
fn main() -> Result<()> {
    clumsy_runtime::block_on(run())
}
async fn run() -> Result<()> {
    let selection = std::env::args().nth(1).unwrap_or_else(|| "cpu".into());
    let device: Device = selection.parse()?;
    // A build-graph and image assertion, not a claim that host Tensor types vanish.
    ensure!(
        clumsy_kernels::MODULES.iter().all(|module| {
            [clumsy_kernels::BackendKey::CUDA, clumsy_kernels::BackendKey::HIP]
                .into_iter()
                .all(|backend| {
                    clumsy_kernels::catalogue::with_variant(module, backend, |_, variant| {
                        variant.is_none_or(|variant| variant.ptx().is_none() && variant.hsaco().is_empty())
                    })
                })
        }),
        "unexpected built-in GPU images"
    );
    let input: Vec<u32> = (0..257).collect();
    let output = match &device {
        Device::Cpu => {
            let mut output = input.clone();
            let args = Args {
                values: Global::from(output.as_mut_slice()),
                len: output.len() as u64,
            };
            unsafe {
                external_add::TYPED.dispatch(args);
            }
            output
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(d) => {
            explicit::check(&device, d.stream())?;
            gpu(&device, d.stream(), &input)?
        }
        #[cfg(feature = "hip")]
        Device::Hip(d) => gpu(&device, d.stream(), &input)?,
        #[allow(unreachable_patterns)]
        _ => anyhow::bail!("unsupported example backend"),
    };
    ensure!(
        output == input.iter().map(|v| v + 7).collect::<Vec<_>>(),
        "kernel result mismatch"
    );
    #[cfg(any(feature = "cuda", feature = "hip"))]
    if !matches!(device, Device::Cpu) {
        let a = clumsy_tensor::Tensor::from_slice_on(&[1f32, 2.], &[2], &device).await?;
        ensure!(a.add(&a).await.is_err(), "an absent built-in unexpectedly ran");
    }
    device.synchronize().await?;
    println!(
        "DOWNSTREAM_PASS backend={selection} values={} module={} built_in_images=0",
        output.len(),
        MODULE.name()
    );
    Ok(())
}
