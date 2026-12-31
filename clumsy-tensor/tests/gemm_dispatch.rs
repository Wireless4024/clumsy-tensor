//! Guarded custom launches through Tensor devices, without vendor routing.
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
    gemm::{
        self,
        GemmArgs,
    },
};
use clumsy_tensor::{
    Cast,
    CastImpl,
    DynLayout,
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
    kernel: &TypedKernel<GemmArgs<T>>,
    [m, n, k]: [usize; 3],
    transpose: bool,
    launch: impl FnOnce(&GemmArgs<T>) -> Result<LaunchDecision>,
) -> Result<()>
where
    f32: CastImpl<T>,
{
    let a: Vec<T> = (0..m * k).map(|i| (((i * 17 % 7) as f32 - 3.) / 8.).conv()).collect();
    let b: Vec<T> = (0..k * n).map(|i| (((i * 13 % 5) as f32 - 2.) / 4.).conv()).collect();
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[m, k])?,
        &DynLayout::strided(&[k, n], &if transpose { [1, k] } else { [n, 1] })?,
    )?;
    let left = stream.clone_htod(&a)?;
    let right = stream.clone_htod(&b)?;
    let guards = vec![99f32.conv::<T>(); m * n + 2];
    let mut output = stream.clone_htod(&guards)?;
    {
        let (ap, _a) = left.device_ptr(stream)?;
        let (bp, _b) = right.device_ptr(stream)?;
        let (cp, _c) = output.device_ptr_mut(stream)?;
        let mut args = prepared.gemm(ap as *const T, bp as *const T, (cp as *mut T).wrapping_add(1))?;
        args.axes = clumsy_compute::memory::Global::new(core::ptr::null());
        let LaunchDecision::Run(plan) = launch(&args)? else {
            panic!("nonempty output skipped")
        };
        // Each masked entry under test owns a 32×32 tile, even at K=0.
        assert_eq!(
            plan.config.workgroup_count,
            [(m.div_ceil(32) * n.div_ceil(32)) as u32, 1, 1]
        );
    }
    let got = stream.clone_dtoh(&output)?;
    assert_eq!(got[0].conv::<f32>(), guards[0].conv::<f32>());
    assert_eq!(got[m * n + 1].conv::<f32>(), guards[m * n + 1].conv::<f32>());
    for row in 0..m {
        for col in 0..n {
            let convert = |v: T| f64::from(v.conv::<f32>());
            let expected = (0..k)
                .map(|p| convert(a[row * k + p]) * convert(b[if transpose { col * k + p } else { p * n + col }]))
                .sum::<f64>() as f32;
            assert_eq!(
                got[1 + row * n + col].conv::<f32>(),
                expected.conv::<T>().conv::<f32>(),
                "{} [{m},{n},{k}] bt={transpose} {row}/{col}",
                kernel.name()
            );
        }
    }
    Ok(())
}

macro_rules! dispatch {
    ($device:ident, $entry:ident) => {{
        let kernel = gemm::$entry::TYPED;
        for (shape, bt) in [([129, 257, 17], false), ([3, 5, 7], true), ([3, 5, 0], false)] {
            check($device.stream(), &kernel, shape, bt, |args| {
                // SAFETY: guarded rank-two operands live through readback. The
                // planned masked tile accepts both layouts and the K tail.
                unsafe { $device.launch(&clumsy_kernels::NN, &kernel, args, &()) }
            })?;
        }
    }};
}

macro_rules! native {
    ($name:ident,$device:ident) => {
        #[test]
        #[ignore = "requires the exact NN image in CLUMSY_GEMM_IMAGES"]
        fn $name() -> Result<()> {
            let device = clumsy_tensor::$device::with_images(0, images()?)?;
            dispatch!(device, clumsy_gemm_f32_32x32);
            dispatch!(device, clumsy_gemm_f16_32x32);
            dispatch!(device, clumsy_gemm_f16_acc16_32x32);
            dispatch!(device, clumsy_gemm_f8e4m3fn_acc32_32x32);
            dispatch!(device, clumsy_gemm_f8e5m2_acc16_32x32);
            device.context().check_err()?;
            Ok(())
        }
    };
}
#[cfg(feature = "cuda")]
native!(cuda_masked_products_preserve_tails, CudaDevice);
#[cfg(feature = "hip")]
native!(hip_masked_products_preserve_tails, HipDevice);
