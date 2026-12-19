//! Direct custom launches prove exact-grid traversal without vendor routing.
#![cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_compute::{
    TypedKernel,
    launch::LaunchDecision,
};
use clumsy_gpu_driver::{
    GpuBackend,
    Stream,
};
use clumsy_kernels::nn::{
    PreparedMatmul,
    arguments::WideMatmulArgs,
    matmul::{
        GemmLaunch,
        alu::AluMatmulKernel,
    },
};
use clumsy_tensor::{
    BF16,
    Cast,
    CastImpl,
    DynLayout,
    F8E4M3FN,
    F8E5M2,
    F16,
    Gemm,
    Image,
    Result,
    TensorElement,
};
use std::rc::Rc;

fn images() -> Result<Vec<Image>> {
    let path = std::env::var_os("CLUMSY_GEMM_IMAGES")
        .ok_or_else(|| anyhow::anyhow!("set CLUMSY_GEMM_IMAGES to the exact NN artifacts under test"))?;
    Image::from_directory(std::path::Path::new(&path))
}
fn check<T: TensorElement + CastImpl<f32> + Default, B: GpuBackend>(
    stream: &Rc<Stream<B>>,
    kernel: &TypedKernel<WideMatmulArgs<T>, GemmLaunch>,
    [m, n, k]: [usize; 3],
    transpose: bool,
    round: Option<fn(f32) -> u32>,
    launch: impl Fn(&WideMatmulArgs<T>, &GemmLaunch) -> Result<LaunchDecision>,
) -> Result<()>
where
    f32: CastImpl<T>,
{
    let mut a: Vec<T> = (0..m * k).map(|i| (((i * 17 % 7) as f32 - 3.) / 8.).conv()).collect();
    let mut b: Vec<T> = (0..k * n).map(|i| (((i * 13 % 5) as f32 - 2.) / 4.).conv()).collect();
    if round.is_some() {
        a.fill(0f32.conv());
        b.fill(0f32.conv());
        let ties = [0x3f801000, 0x3f803000, 0xbf801000, 0xbf803000];
        for row in 0..m {
            a[row * k] = f32::from_bits(ties[row % 4]).conv();
        }
        for col in 0..n {
            b[if transpose { col * k } else { col }] = 1f32.conv();
        }
    }
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[m, k])?,
        &DynLayout::strided(&[k, n], &if transpose { [1, k] } else { [n, 1] })?,
    )?;
    let left = stream.clone_htod(&a)?;
    let right = stream.clone_htod(&b)?;
    let guards = vec![99f32.conv::<T>(); m * n + 2];
    let mut output = stream.clone_htod(&guards)?;
    for workgroup_count in [1, 17] {
        stream.memcpy_htod(&mut output, &guards)?;
        {
            let (ap, _a) = left.device_ptr(stream)?;
            let (bp, _b) = right.device_ptr(stream)?;
            let (cp, _c) = output.device_ptr_mut(stream)?;
            let args = prepared.bind(ap as *const T, bp as *const T, (cp as *mut T).wrapping_add(1));
            let LaunchDecision::Run(plan) = launch(&args, &GemmLaunch { workgroup_count })? else {
                panic!("nonempty output skipped")
            };
            assert_eq!(plan.config.workgroup_count, [workgroup_count, 1, 1]);
        }
        let got = stream.clone_dtoh(&output)?;
        assert_eq!(got[0].conv::<f32>(), guards[0].conv::<f32>());
        assert_eq!(got[m * n + 1].conv::<f32>(), guards[m * n + 1].conv::<f32>());
        for row in 0..m {
            for col in 0..n {
                let convert = |v: T| {
                    let x = v.conv::<f32>();
                    f64::from(round.map_or(x, |f| f32::from_bits(f(x))))
                };
                let expected = (0..k)
                    .map(|p| convert(a[row * k + p]) * convert(b[if transpose { col * k + p } else { p * n + col }]))
                    .sum::<f64>() as f32;
                assert_eq!(
                    got[1 + row * n + col].conv::<f32>(),
                    expected.conv::<T>().conv::<f32>(),
                    "{} grid={workgroup_count} [{m},{n},{k}] bt={transpose} {row}/{col}",
                    kernel.name()
                );
            }
        }
        println!(
            "CUSTOM_GRID_PASS {} grid={workgroup_count} shape={m}x{n}x{k} bt={transpose}",
            kernel.name()
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires the exact CUDA NN image in CLUMSY_GEMM_IMAGES"]
fn cuda_alu_exact_grid_preserves_tails_and_reference_paths() -> Result<()> {
    let device = clumsy_tensor::CudaDevice::with_images(0, images()?)?;
    let kernel = f32::alu_kernel(Gemm::default()).unwrap();
    for (shape, bt) in [([129, 257, 17], false), ([3, 5, 7], true), ([3, 5, 0], false)] {
        check(device.stream(), &kernel, shape, bt, None, |args, work| unsafe {
            device.launch(&clumsy_kernels::NN, &kernel, args, work)
        })?;
    }
    device.context().check_err()?;
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires the exact HIP NN image in CLUMSY_GEMM_IMAGES"]
fn hip_alu_exact_grid_preserves_tails_and_reference_paths() -> Result<()> {
    let device = clumsy_tensor::HipDevice::with_images(0, images()?)?;
    let kernel = f32::alu_kernel(Gemm::default()).unwrap();
    for (shape, bt) in [([129, 257, 17], false), ([3, 5, 7], true), ([3, 5, 0], false)] {
        check(device.stream(), &kernel, shape, bt, None, |args, work| unsafe {
            device.launch(&clumsy_kernels::NN, &kernel, args, work)
        })?;
    }
    device.context().check_err()?;
    Ok(())
}

macro_rules! mma_cases {
    ($device:ident,$configure:expr) => {{
        use clumsy_kernels::nn::matmul::mma::{
            MmaMatmulKernel,
            MmaTile,
        };
        macro_rules! run {
            ($storage:ty,$half:expr) => {{
                let mut executed = 0;
                for tile in [MmaTile::Compact, MmaTile::Wide, MmaTile::Large, MmaTile::Deep] {
                    let kernel = <$storage>::mma_kernel(
                        Gemm {
                            reduced_precision: true,
                            reduced_accumulator_precision: $half,
                        },
                        tile,
                    )
                    .unwrap();
                    let bytes = tile.shared_bytes::<$storage>();
                    if bytes > $device.gpu().shared_bytes_per_workgroup_optin {
                        let prepared = PreparedMatmul::new(
                            &DynLayout::contiguous(&[128, 128])?,
                            &DynLayout::contiguous(&[128, 256])?,
                        )?;
                        let args =
                            prepared.bind::<$storage>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut());
                        let error = $device
                            .plan(
                                &clumsy_kernels::NN,
                                &kernel,
                                &args,
                                &GemmLaunch { workgroup_count: 1 },
                            )
                            .unwrap_err();
                        assert!(matches!(
                            error.downcast_ref::<clumsy_compute::launch::LaunchError>(),
                            Some(clumsy_compute::launch::LaunchError::InvalidGeometry(_))
                        ));
                        println!(
                            "CUSTOM_RESOURCE_REJECT {} needs={bytes} limit={}",
                            kernel.name(),
                            $device.gpu().shared_bytes_per_workgroup_optin
                        );
                        continue;
                    }
                    ($configure)(&kernel, bytes)?;
                    for bt in [false, true] {
                        check(
                            $device.stream(),
                            &kernel,
                            [128, 256, 128],
                            bt,
                            None,
                            |args, work| unsafe { $device.launch(&clumsy_kernels::NN, &kernel, args, work) },
                        )?;
                    }
                    executed += 1;
                }
                assert!(
                    executed > 0,
                    "no executable MMA tile for {}",
                    stringify!($storage)
                );
            }};
        }
        run!(f32, false);
        run!(F16, false);
        run!(F16, true);
        run!(BF16, false);
        run!(F8E4M3FN, false);
        run!(F8E4M3FN, true);
        run!(F8E5M2, false);
        run!(F8E5M2, true);
        let gpu = $device.gpu();
        // This test requires an image built for this SM with matching strict-math flags.
        let round = if gpu.backend == clumsy_compute::launch::Backend::Cuda
            && gpu.compute_capability.0 == 8
            && !clumsy_compute::math::STRICT_MATH
        {
            clumsy_compute::mma::Tf32Rna::convert
        } else {
            clumsy_compute::mma::Tf32Rne::convert
        };
        let kernel = f32::mma_kernel(
            Gemm {
                reduced_precision: true,
                reduced_accumulator_precision: false,
            },
            MmaTile::Compact,
        )
        .unwrap();
        for bt in [false, true] {
            check(
                $device.stream(),
                &kernel,
                [128, 256, 128],
                bt,
                Some(round),
                |args, work| unsafe { $device.launch(&clumsy_kernels::NN, &kernel, args, work) },
            )?;
        }
    }};
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires SM89+ and the exact CUDA NN image in CLUMSY_GEMM_IMAGES"]
fn cuda_sm89_mma_exact_grid_and_dynamic_shared_reuse() -> Result<()> {
    let device = clumsy_tensor::CudaDevice::with_images(0, images()?)?;
    mma_cases!(device, |kernel, bytes| device.set_max_dynamic_shared_bytes(
        &clumsy_kernels::NN,
        kernel,
        bytes
    ));
    device.context().check_err()?;
    Ok(())
}
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires the exact HIP NN image in CLUMSY_GEMM_IMAGES"]
fn hip_software_mma_exact_grid_and_dynamic_shared_reuse() -> Result<()> {
    let device = clumsy_tensor::HipDevice::with_images(0, images()?)?;
    mma_cases!(device, |_, _| Ok::<(), anyhow::Error>(()));
    device.context().check_err()?;
    Ok(())
}
