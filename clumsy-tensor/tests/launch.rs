#![cfg(feature = "cuda")]
use clumsy_compute::{
    TypedKernel,
    launch::{
        Gpu,
        LaunchConfig,
        LaunchContext,
        LaunchDecision,
        LaunchError,
        LaunchPlan,
        PlanResult,
    },
    ops::Add,
};
use clumsy_kernels::BINARY;
use clumsy_kernels::DATA;
use clumsy_kernels::Modules;
use clumsy_kernels::binary as arity;
use clumsy_kernels::binary::arguments::BinaryArgs;
use clumsy_kernels::data::arguments::CopyArgs;
use clumsy_kernels::data::arguments::FillArgs;
use clumsy_tensor::{
    CudaAllocation,
    CudaDevice,
    DynLayout,
};

fn bytes<T: clumsy_compute::memory::MemoryValue>(values: &[T]) -> &[u8] {
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

#[test]
#[ignore = "requires a CUDA device"]
fn gpu_facts_are_probed_owned_and_shared_with_the_device() {
    fn is_static<T: 'static>() {}
    is_static::<Gpu>();
    let device = CudaDevice::new(0).unwrap();
    let alias = device.clone();
    assert!(core::ptr::eq(device.gpu(), alias.gpu()));
    let modules = Modules::lazy(device.context().clone()).unwrap();
    assert!(core::ptr::eq(modules.gpu(), device.context().gpu()));
    assert!(core::ptr::eq(device.gpu(), modules.gpu()));
    let facts = *device.gpu();
    assert_eq!(facts.multiprocessor_count, facts.compute_unit_count);
    use clumsy_kernels::cuda::sys;
    assert_eq!(
        facts.compute_unit_count,
        device
            .context()
            .attribute(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .unwrap() as u32
    );
    assert_eq!(
        facts.subgroup_size,
        device
            .context()
            .attribute(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_WARP_SIZE)
            .unwrap() as u32
    );
    assert_eq!(
        facts.max_workgroup_size[0],
        device
            .context()
            .attribute(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X)
            .unwrap() as u32
    );
    assert_eq!(
        facts.shared_bytes_per_workgroup,
        device
            .context()
            .attribute(sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
            .unwrap() as usize
    );
    assert!(facts.compute_unit_count > 0 && facts.max_work_items_per_workgroup >= facts.subgroup_size);
    assert!(facts.shared_bytes_per_workgroup_optin >= facts.shared_bytes_per_workgroup);
    drop(modules);
    drop(alias);
    drop(device);
    // A normal owned value outlives its originating runtime without leaked CUDA handles.
    assert!(facts.compute_unit_count > 0);
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn actual_launches_follow_scalar_work_and_small_data_policies() {
    let owner = clumsy_tensor::DeviceSelector::Cuda(0).open_with_env_images().unwrap();
    let clumsy_tensor::Device::Cuda(device) = &owner else {
        unreachable!()
    };
    for len in [0usize, 1, 17, 33, 129, 257, 4096, 32769] {
        let input = CudaAllocation::copy(bytes(&vec![1.25f32; len]), device).unwrap();
        let mut output = CudaAllocation::new(len * 4, device).unwrap();
        let layout = DynLayout::contiguous(&[len]).unwrap();
        let prepared = arity::prepare(&layout, &layout).unwrap();
        let work = prepared.work::<f32>().unwrap();
        let binary_decision;
        {
            let (src, _read) = input.read();
            let (dst, _write) = output.write();
            let args = prepared
                .bind(src as *const f32, src as *const f32, dst as *mut f32)
                .with_parameter(Add);
            assert!(args.is_contiguous());
            let kernel = args.kernel_with_work(&work).unwrap();
            binary_decision = owner
                .with_module(&BINARY, |rt| {
                    let expected = rt.plan(&kernel, &args, &work)?;
                    let decision = unsafe { rt.launch(&kernel, &args, &work)? };
                    assert_eq!(expected, decision);
                    Ok(decision)
                })
                .unwrap();
            if len == 0 {
                assert_eq!(binary_decision, LaunchDecision::Skip);
            } else {
                let LaunchDecision::Run(plan) = binary_decision else {
                    panic!("expected binary launch");
                };
                assert_eq!(plan.work_items, len as u64);
                let subgroup = device.gpu().subgroup_size;
                if len <= 128 {
                    assert_eq!(
                        plan.config.workgroup_size,
                        [(len as u32).div_ceil(subgroup) * subgroup, 1, 1]
                    );
                }
                if len == 4096 {
                    assert_eq!(
                        (plan.config.workgroup_count, plan.config.workgroup_size),
                        ([16, 1, 1], [256, 1, 1])
                    );
                }
            }
        }
        let host = unsafe { output.download().await.unwrap() };
        assert_eq!(unsafe { host.slice::<f32>() }, vec![2.5f32; len]);
        let fill_decision;
        {
            let (dst, _write) = output.write();
            let args = FillArgs::new(dst as *mut f32, len, f32::from_bits(0x7fc1_2345));
            let kernel = args.kernel();
            fill_decision = unsafe { device.launch(&DATA, &kernel, &args, &()).unwrap() };
            if len == 17 {
                let LaunchDecision::Run(plan) = fill_decision else {
                    panic!("expected fill launch");
                };
                assert_eq!(plan.config.workgroup_size, [device.gpu().subgroup_size, 1, 1]);
                assert_eq!(plan.work_items, 17);
            }
        }
        let host = unsafe { output.download().await.unwrap() };
        assert!(
            unsafe { host.slice::<f32>() }
                .iter()
                .all(|v| v.to_bits() == 0x7fc1_2345)
        );
        {
            let (src, _read) = input.read();
            let (dst, _write) = output.write();
            let args = CopyArgs::new(src as *const u32, dst as *mut u32, len);
            unsafe {
                device.launch(&DATA, &args.kernel(), &args, &()).unwrap();
            }
        }
        drop(input);
        let host = unsafe { output.download().await.unwrap() };
        assert_eq!(unsafe { host.slice::<f32>() }, vec![1.25f32; len]);
        println!("PARAMETER_LAUNCH_PASS len={len} binary={binary_decision:?} fill={fill_decision:?}");
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn planning_never_reads_device_metadata_and_rejects_stale_work() {
    let device = CudaDevice::new(0).unwrap();
    let mut modules = Modules::new(device.context().clone()).unwrap();
    let layout = DynLayout::strided(&[3, 17], &[24, 1]).unwrap();
    let prepared = arity::prepare(&layout, &layout).unwrap();
    let work = prepared.work::<f32>().unwrap();
    // Intentionally unreadable addresses: planning may inspect numbers, never these pointees.
    let args = BinaryArgs::<f32>::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), 51)
        .with_strides(core::ptr::dangling::<u64>(), 999)
        .with_parameter(Add);
    let kernel = args.kernel();
    let LaunchDecision::Run(plan) = modules.plan(&BINARY, &kernel, &args, &work).unwrap() else {
        panic!("expected a metadata-only plan");
    };
    // Dense output rows of 17 F32 values rotate alignment. GPU execution and
    // planning both select scalar jobs; no metadata pointer is dereferenced.
    assert_eq!(plan.work_items, 51);
    let error = modules
        .plan(
            &BINARY,
            &kernel,
            &args,
            &clumsy_compute::raw_tensor::MapWork::scalar(50),
        )
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<LaunchError>(),
        Some(LaunchError::InvalidWork(_))
    ));
    let args = CopyArgs::<u32>::new(core::ptr::null(), core::ptr::null_mut(), 51)
        .with_strides(core::ptr::dangling::<u64>(), 999);
    assert!(matches!(
        modules.plan(&DATA, &args.kernel(), &args, &()).unwrap(),
        LaunchDecision::Run(_)
    ));
}

fn scratch_policy(args: &FillArgs<u32>, bytes: &usize, context: &LaunchContext<'_>) -> PlanResult {
    let decision = LaunchPlan::linear(args.len, 64, 4, context)?;
    Ok(match decision {
        LaunchDecision::Run(mut plan) => {
            plan.config.dynamic_shared_bytes = *bytes;
            LaunchDecision::Run(plan)
        }
        LaunchDecision::Skip => LaunchDecision::Skip,
    })
}
fn invalid_policy(_: &FillArgs<u32>, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let gpu = context.gpu;
    Ok(LaunchDecision::Run(LaunchPlan {
        work_items: 17,
        config: LaunchConfig {
            workgroup_count: [1, 1, 1],
            workgroup_size: [gpu.max_work_items_per_workgroup + 1, 1, 1],
            dynamic_shared_bytes: 0,
            cooperative: false,
        },
    }))
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn common_submission_uses_dynamic_shared_memory_and_rejects_invalid_plans() {
    let device = CudaDevice::new(0).unwrap();
    let mut modules = Modules::new(device.context().clone()).unwrap();
    let mut output = CudaAllocation::copy(bytes(&[0u32; 17]), &device).unwrap();
    {
        let (dst, _write) = output.write();
        let args = FillArgs::new(dst as *mut u32, 17, 0xa55a_1234);
        let original = args.kernel();
        // Exact same FillArgs<u32> ABI and bit-preserving body. Extra scratch is
        // unused by fill, deliberately testing transport of nonzero shared bytes.
        let kernel = unsafe { TypedKernel::from_raw(original.code(), Some(scratch_policy)) };
        let function = modules.resources(&DATA, &kernel).unwrap();
        assert!(function.max_dynamic_shared_bytes >= 1024);
        let decision = unsafe { modules.launch(&DATA, device.stream(), &kernel, &args, &1024).unwrap() };
        let LaunchDecision::Run(plan) = decision else {
            panic!("expected launch");
        };
        assert_eq!(plan.config.dynamic_shared_bytes, 1024);
        println!(
            "DYNAMIC_SHARED_LAUNCH_PASS config={:?} resources={function:?}",
            plan.config
        );
        assert!(
            unsafe {
                modules.launch(
                    &DATA,
                    device.stream(),
                    &kernel,
                    &args,
                    &(function.max_dynamic_shared_bytes + 1),
                )
            }
            .is_err()
        );
        let bad = unsafe { TypedKernel::from_raw(original.code(), Some(invalid_policy)) };
        assert!(unsafe { modules.launch(&DATA, device.stream(), &bad, &args, &()) }.is_err());
    }
    let host = unsafe { output.download().await.unwrap() };
    assert_eq!(unsafe { host.slice::<u32>() }, &[0xa55a_1234; 17]);
}
