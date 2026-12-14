#![cfg(any(feature = "cuda", feature = "hip"))]

use clumsy_compute::{
    TypedKernel,
    launch::{
        LaunchContext,
        LaunchDecision,
        PlanResult,
    },
    memory::Global,
};
use clumsy_kernels::{
    REDUCE,
    reduce::backward::{
        NormGradArgs,
        RowBackwardKernel,
        weight,
        weight_plan,
    },
};
use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorMut,
    operation::kernel::Kernel,
};

fn limited<T>(a: &NormGradArgs<T>, w: &(), context: &LaunchContext<'_>) -> PlanResult {
    let mut decision = weight_plan(a, w, context)?;
    if let LaunchDecision::Run(plan) = &mut decision {
        plan.config.workgroup_count[0] = 1;
        context.validate(&plan.config)?;
    }
    Ok(decision)
}

async fn check(device: &Device) -> Result<()> {
    macro_rules! dtype {
        ($ty:ty) => {
            for (rows, cols) in [(0usize, 5usize), (1, 1), (33, 129), (65, 131), (257, 257)] {
                let source: Vec<$ty> = (0..rows * cols + 3)
                    .map(|i| ((i * 13 % 43) as $ty - 21.) / 16.)
                    .collect();
                let mut grad: Vec<$ty> = (0..rows * cols + 5)
                    .map(|i| ((i * 7 % 31) as $ty - 15.) / 32.)
                    .collect();
                if rows > 0 && cols > 3 {
                    grad[5] = <$ty>::NAN;
                    grad[6] = <$ty>::INFINITY;
                    grad[7] = -0.;
                }
                let stats: Vec<$ty> = (0..2 * rows + 1)
                    .map(|i| if i % 2 == 0 { 1. } else { 0. })
                    .collect();
                let mut expected = vec![37. as $ty; cols + 4];
                // SAFETY: offsets retain the complete input/statistic extents,
                // weight is unused, and the guarded output is disjoint.
                unsafe {
                    weight(&NormGradArgs {
                        source: Global::new(source.as_ptr().add(3)),
                        weight: Global::new(core::ptr::null()),
                        grad: Global::new(grad.as_ptr().add(5)),
                        stats: Global::new(stats.as_ptr().add(1)),
                        output: Global::new_mut(expected.as_mut_ptr().add(2)),
                        rows: rows as u64,
                        cols: cols as u64,
                    });
                }
                let x = Tensor::from_slice_on(&source, &[source.len()], device)
                    .await?
                    .view(DynLayout::contiguous(&[rows, cols])?, 3)?;
                let g = Tensor::from_slice_on(&grad, &[grad.len()], device)
                    .await?
                    .view(DynLayout::contiguous(&[rows, cols])?, 5)?;
                let s = Tensor::from_slice_on(&stats, &[stats.len()], device)
                    .await?
                    .view(DynLayout::contiguous(&[rows, 2])?, 1)?;
                let mut out = TensorMut::full(37. as $ty, &[cols + 4], device).await?;
                let original = <$ty>::NORM_WEIGHT;
                // SAFETY: only grid size changes, retaining the required 128
                // threads and making the column-tile scratch be reused.
                let entry = unsafe { TypedKernel::from_raw(original.code(), Some(limited::<$ty>)) };
                let kernel = Kernel::new(device, &REDUCE, &entry);
                let mut outputs = [&mut out];
                // SAFETY: prepared operands retain the disjoint guarded buffers
                // through completion and cover the complete argument extents.
                unsafe {
                    kernel
                        .write_into(&[&x, &g, &s], &mut outputs, &[], &(), |p, o, _| {
                            Ok(NormGradArgs {
                                source: Global::new(p[0].dense::<$ty>()?),
                                weight: Global::new(core::ptr::null()),
                                grad: Global::new(p[1].dense::<$ty>()?),
                                stats: Global::new(p[2].dense::<$ty>()?),
                                output: Global::new_mut(o[0].dense::<$ty>()?.add(2)),
                                rows: rows as u64,
                                cols: cols as u64,
                            })
                        })
                        .await?
                };
                let host = out.as_tensor().to_device(&Device::Cpu).await?;
                for (i, (&a, e)) in host.as_slice::<$ty>()?.iter().zip(expected).enumerate() {
                    if e.is_nan() {
                        assert!(a.is_nan(), "{rows}x{cols}, {i}: {a} != NaN");
                    } else {
                        assert_eq!(a.to_bits(), e.to_bits(), "{rows}x{cols}, {i}: {a} != {e}");
                    }
                }
            }
        };
    }
    dtype!(f32);
    dtype!(f64);
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires a native CUDA device and matching reduce/data images"]
async fn cuda_weight_stripes_and_grid_stride() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Cuda(_)));
    check(&device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires a native HIP device and matching reduce/data images"]
async fn hip_weight_stripes_and_grid_stride() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Hip(_)));
    check(&device).await
}
