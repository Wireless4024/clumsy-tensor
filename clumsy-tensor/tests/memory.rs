use clumsy_tensor::memory::{
    AllocationMemory,
    MemoryRequirements,
    MemoryShortfall,
};
use clumsy_tensor::{
    Device,
    Result,
};

#[test]
fn cpu_requirements_report_unknown_capacity_and_allow_caller_limits() -> Result<()> {
    let mut weights = MemoryRequirements::default();
    weights.add(&Device::Cpu, 40)?;
    let mut state = MemoryRequirements::default();
    state.add(&Device::Cpu, 30)?;
    weights.extend(&state)?;
    assert_eq!(weights.preflight()?.devices[0].shortfall_bytes, None);
    let error = weights
        .preflight_with(|_| {
            Ok(Some(AllocationMemory {
                device: clumsy_tensor::DeviceMemory {
                    free_bytes: 69,
                    total_bytes: 100,
                },
                pool: None,
            }))
        })
        .unwrap_err();
    assert_eq!(
        error.downcast_ref::<MemoryShortfall>().unwrap().report.devices[0].shortfall_bytes,
        Some(1)
    );
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP with its ordinary synchronous allocation policy"]
fn hip_snapshot_does_not_credit_async_pool_backing() -> Result<()> {
    let device = Device::hip(0)?;
    assert_eq!(
        device.allocation_kind(),
        Some(clumsy_tensor::memory::AllocationKind::Synchronous)
    );
    let native = device.allocation_memory()?.unwrap();
    assert_eq!(native.pool, None);
    let mut requirements = MemoryRequirements::default();
    requirements.add(&device, native.device.total_bytes + 1)?;
    let error = requirements.preflight().unwrap_err();
    assert_eq!(
        error.downcast_ref::<MemoryShortfall>().unwrap().report.devices[0].pool_credit_bytes,
        0
    );
    println!("HIP_MEMORY_PREFLIGHT_PASS native={native:?}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA; checks two owners without allocating payload"]
fn cuda_owners_share_one_physical_capacity_check() -> Result<()> {
    let first = Device::cuda(0)?;
    let second = Device::cuda(0)?;
    assert!(!first.same_device(&second));
    let native = first.allocation_memory()?.unwrap();
    let mut requirements = MemoryRequirements::default();
    requirements.add(&first, 60)?;
    requirements.add(&second, 60)?;
    assert_eq!(requirements.entries().len(), 2);
    let mut calls = 0;
    let error = requirements
        .preflight_with(|_| {
            calls += 1;
            Ok(Some(AllocationMemory {
                device: clumsy_tensor::DeviceMemory {
                    free_bytes: 40,
                    total_bytes: 200,
                },
                pool: Some(clumsy_tensor::memory::AllocationPoolMemory {
                    reserved_bytes: 100,
                    used_bytes: 40,
                }),
            }))
        })
        .unwrap_err();
    assert_eq!(calls, 1);
    let report = &error.downcast_ref::<MemoryShortfall>().unwrap().report.devices;
    assert_eq!(report.len(), 1);
    assert_eq!(report[0].required_bytes, 120);
    assert_eq!(report[0].pool_credit_bytes, 60);
    assert_eq!(report[0].shortfall_bytes, Some(20));
    let mut impossible = MemoryRequirements::default();
    impossible.add(&first, native.device.total_bytes + 1)?;
    assert!(
        impossible
            .preflight()
            .unwrap_err()
            .downcast_ref::<MemoryShortfall>()
            .is_some()
    );
    println!("CUDA_MEMORY_PREFLIGHT_PASS native={native:?} aggregated={report:?}");
    Ok(())
}
