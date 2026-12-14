//! Packed native images must reach the driver and execute through both sources.
#![cfg(any(feature = "cuda", feature = "hip"))]
use anyhow::{
    Context as _,
    Result,
};
use clumsy_compute::raw_tensor::MapWork;
use clumsy_gpu_driver::Device;
use clumsy_kernels::{
    BINARY,
    Image,
    Module,
    Modules,
    NativeLoader,
};
use std::{
    path::PathBuf,
    rc::Rc,
};

fn execute<B: NativeLoader>(device: &Rc<Device<B>>, modules: &mut Modules<B>, module: &Module) -> Result<()> {
    let stream = device.new_stream()?;
    let left: Vec<f32> = (0..257).map(|i| i as f32 - 128.0).collect();
    let right: Vec<f32> = (0..257).map(|i| 2.0 * i as f32).collect();
    let a = stream.clone_htod(&left)?;
    let b = stream.clone_htod(&right)?;
    let mut output = stream.clone_htod(&vec![f32::NAN; left.len()])?;
    let (ap, ag) = a.device_ptr(&stream)?;
    let (bp, bg) = b.device_ptr(&stream)?;
    let (op, og) = output.device_ptr_mut(&stream)?;
    let args = clumsy_kernels::binary::arguments::BinaryArgs::new(
        ap as *const f32,
        bp as *const f32,
        op as *mut f32,
        left.len(),
    )
    .with_parameter(clumsy_compute::ops::Add);
    let kernel = clumsy_kernels::binary::exports::clumsy_add_f32_contiguous::TYPED;
    // SAFETY: complete disjoint F32 buffers and guards outlive this launch;
    // scalar work covers exactly the contiguous arguments' initialized extent.
    unsafe {
        modules.launch(module, &stream, &kernel, &args, &MapWork::scalar(left.len() as u64))?;
    }
    stream.synchronize_raw()?;
    drop((ag, bg, og));
    let actual = stream.clone_dtoh(&output)?;
    assert_eq!(actual, left.iter().zip(&right).map(|(a, b)| a + b).collect::<Vec<_>>());
    Ok(())
}

fn directory() -> Result<PathBuf> {
    std::env::var_os("CLUMSY_IMAGE_STORE")
        .map(PathBuf::from)
        .context("set CLUMSY_IMAGE_STORE to the distribution store")
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and binary archives embedded from CLUMSY_KERNEL_BUNDLE and supplied by CLUMSY_IMAGE_STORE"]
fn cuda_supplied_and_embedded_archives_execute() -> Result<()> {
    use clumsy_gpu_driver::Cuda;
    use clumsy_kernels::{
        BackendKey,
        Target,
        catalogue,
        cuda::ModuleSource,
    };
    use clumsy_kernels_artifact::archive::ImageKind;
    let device = Device::<Cuda>::new(0)?;
    let (major, minor) = device.gpu().compute_capability;
    let target = Target::Sm(major * 10 + minor);
    let archive = catalogue::with_variant(&BINARY, BackendKey::CUDA, |_, variant| {
        let variant = variant.expect("embedded binary CUDA variant");
        assert!(variant.ptx().is_none() && variant.cubins().is_empty());
        variant.archive().expect("embedded compressed CUDA archive")
    });
    let expected =
        clumsy_kernels_artifact::archive::extract(archive, "binary", clumsy_kernels_artifact::Backend::Cuda, &target)
            .map_err(anyhow::Error::new)?;
    for embedded in [false, true] {
        let module = if embedded { &BINARY } else { &Module::new("binary") };
        let mut modules = if embedded {
            Modules::new(device.clone())?
        } else {
            Modules::with_images(device.clone(), Image::from_directory(&directory()?)?)?
        };
        execute(&device, &mut modules, module)?;
        modules.inspect_image(module, |source, bytes| match expected.kind {
            ImageKind::Native => {
                assert_eq!(
                    source,
                    if embedded {
                        ModuleSource::EmbeddedCubin
                    } else {
                        ModuleSource::SuppliedCubin
                    }
                );
                assert_eq!(bytes, &*expected.bytes);
            }
            ImageKind::Ptx => {
                if embedded && cfg!(clumsy_portable_cuda) {
                    assert_eq!(source, ModuleSource::DriverPtx);
                    assert_eq!(bytes, &*expected.bytes);
                } else if embedded {
                    assert!(matches!(
                        source,
                        ModuleSource::CachedCubin | ModuleSource::CompiledPtx | ModuleSource::DriverPtx
                    ));
                } else {
                    assert_eq!(source, ModuleSource::SuppliedPtx);
                }
                if !bytes.starts_with(b"\x7fELF") {
                    assert_eq!(bytes, &*expected.bytes);
                }
            }
        })?;
        println!(
            "CUDA_ARCHIVE_EXECUTION_PASS embedded={embedded} target={target} kind={:?} bytes={}",
            expected.kind,
            expected.bytes.len()
        );
    }
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP and binary archives embedded from CLUMSY_KERNEL_BUNDLE and supplied by CLUMSY_IMAGE_STORE"]
fn hip_supplied_and_embedded_archives_execute() -> Result<()> {
    use clumsy_gpu_driver::Hip;
    use clumsy_kernels::{
        BackendKey,
        Target,
        catalogue,
    };
    let device = Device::<Hip>::new(0)?;
    let target = Target::Gfx(device.gfx_arch()?.into());
    let archive = catalogue::with_variant(&BINARY, BackendKey::HIP, |_, variant| {
        let variant = variant.expect("embedded binary HIP variant");
        assert!(variant.hsaco().is_empty());
        variant.archive().expect("embedded compressed HIP archive")
    });
    let expected =
        clumsy_kernels_artifact::archive::extract(archive, "binary", clumsy_kernels_artifact::Backend::Hip, &target)
            .map_err(anyhow::Error::new)?;
    for embedded in [false, true] {
        let module = if embedded { &BINARY } else { &Module::new("binary") };
        let mut modules = if embedded {
            Modules::new(device.clone())?
        } else {
            Modules::with_images(device.clone(), Image::from_directory(&directory()?)?)?
        };
        execute(&device, &mut modules, module)?;
        modules.inspect_image(module, |bytes| assert_eq!(bytes, &*expected.bytes))?;
        println!(
            "HIP_ARCHIVE_EXECUTION_PASS embedded={embedded} target={target} bytes={}",
            expected.bytes.len()
        );
    }
    Ok(())
}
