//! CUDA dispatch and NVTX range selection.
#![cfg(feature = "cuda")]

use clumsy_tensor::{
    Device,
    Tensor,
    profiling,
};

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device; use --ignored"]
async fn cuda_ranges_preserve_dispatch_and_results() {
    let device = Device::cuda(0).unwrap();
    let a = Tensor::from_slice(&[2f32; 17], &[17])
        .unwrap()
        .to_device(&device)
        .await
        .unwrap();
    let b = Tensor::from_slice(&[3f32], &[])
        .unwrap()
        .to_device(&device)
        .await
        .unwrap();
    let sum = a.add(&b).await.unwrap();
    drop(a);
    drop(b);
    let host = sum.to_device(&Device::Cpu).await.unwrap();
    assert_eq!(host.as_slice::<f32>().unwrap(), &[5f32; 17]);
    println!("PROFILING_CUDA_PASS elements=17");
}

#[clumsy_compute_macros::test]
#[ignore = "requires CUDA; NCU can select ncu.measured/ from three identical kernels"]
async fn cuda_nvtx_filters_select_application_phase() {
    // Same production Tensor kernel in each phase; selection must use NVTX, not its name.
    // https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#nvtx-filtering
    let device = Device::cuda(0).unwrap();
    let elements = 1 << 20;
    let a = Tensor::from_slice_on(&vec![2f32; elements], &[elements], &device)
        .await
        .unwrap();
    let b = Tensor::from_slice_on(&vec![3f32; elements], &[elements], &device)
        .await
        .unwrap();
    let warmup = profiling::range(c"ncu.warmup", elements as u64, || clumsy_runtime::block_on(a.add(&b))).unwrap();
    // Separate the native profiling phases before the measured submissions.
    device.synchronize().await.unwrap();
    let measured = profiling::range(c"ncu.measured", elements as u64, || clumsy_runtime::block_on(a.add(&b))).unwrap();
    let other = profiling::range(c"ncu.other", elements as u64, || clumsy_runtime::block_on(a.add(&b))).unwrap();
    for output in [warmup, measured, other] {
        let host = output.to_device(&Device::Cpu).await.unwrap();
        assert!(host.as_slice::<f32>().unwrap().iter().all(|&value| value == 5.));
    }
    println!("PROFILING_NCU_PASS phases=3 elements={elements}");
}
