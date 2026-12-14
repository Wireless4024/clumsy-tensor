//! Native packet ABI, guarded scatter and checked destination pointer coverage.
#![cfg(any(feature = "cuda", feature = "hip"))]
use anyhow::{
    Context,
    Result,
};
use clumsy_compute::{
    TypedKernel,
    launch::{
        LaunchContext,
        LaunchDecision,
        LaunchPlan,
        PlanResult,
    },
    memory::Global,
};
use clumsy_gpu_driver::Device;
use clumsy_kernels::data::upload_many::{
    UploadManyArgs,
    UploadManyWork,
    clumsy_upload_many,
};
use clumsy_kernels::{
    DATA,
    Image,
    Modules,
    NativeLoader,
};

fn two_workgroups(_: &UploadManyArgs, work: &UploadManyWork, context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::fixed_workgroup(work.regions.max(1), 2, 256, 0, context)
}

fn qualify<B: NativeLoader>() -> Result<()> {
    let directory = std::env::var("CLUMSY_TEST_KERNEL_IMAGES").context("supplied DATA image directory")?;
    let device = Device::<B>::new(0)?;
    let home = device.new_stream()?;
    let stream = device.new_stream()?;
    let other_owner = Device::<B>::new(0)?;
    let foreign = other_owner.new_stream()?;
    let mut modules = Modules::with_images(device, Image::from_directory(std::path::Path::new(&directory))?)?;
    let original = clumsy_upload_many::TYPED;
    assert_eq!(original.parameter_size(), 8);
    let resources = modules.resources(&DATA, &original)?;
    println!("UPLOAD_MANY_NATIVE {:?} resources={resources:?}", modules.gpu());
    // SAFETY: identical code and argument ABI; this entry supports any nonzero
    // X grid. The alternate policy traverses several regions per workgroup.
    let strided = unsafe { TypedKernel::from_raw(original.code(), Some(two_workgroups)) };
    for (phase, kernel) in [original, strided].into_iter().enumerate() {
        let lengths = [12_345usize, 4_099, 521, 0, 16, 1, 8_223];
        let guards = [32usize, 33, 32, 32, 32, 32, 32];
        let mut expected = Vec::new();
        let mut buffers = Vec::new();
        let mut bases = Vec::new();
        for (i, (&len, &guard)) in lengths.iter().zip(&guards).enumerate() {
            let initial = vec![0xa0 + i as u8; guard + len + 32];
            let buffer = home.clone_htod(&initial)?;
            let (base, access) = buffer.device_ptr(&home)?;
            drop(access);
            bases.push(base);
            buffers.push(buffer);
            expected.push(initial);
        }
        let leases = buffers
            .iter()
            .zip(&lengths)
            .zip(&guards)
            .map(|((buffer, &len), &guard)| {
                // The claimed extent is relative to this nonzero-offset view.
                buffer
                    .slice(16..buffer.len())?
                    .lease_write(guard - 16..guard - 16 + len)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut packet = vec![0u8; 16 + lengths.len() * 16];
        packet[..8].copy_from_slice(&(lengths.len() as u64).to_le_bytes());
        for (i, ((lease, &len), &guard)) in leases.iter().zip(&lengths).zip(&guards).enumerate() {
            assert_eq!(lease.len(), len);
            assert_eq!(lease.device_ptr(&home)?, bases[i] + guard as u64);
            assert!(
                lease.device_ptr(&foreign).is_err(),
                "a separate execution owner must reject the lease"
            );
            let address = lease.device_ptr(&stream)?;
            if len != 0 {
                assert!(buffers[i].slice(guard..guard + 1)?.device_ptr(&home).is_err());
                assert!(buffers[i].slice(guard..guard + 1)?.device_ptr_mut(&home).is_err());
            }
            drop(buffers[i].slice(0..16)?.device_ptr(&home)?);
            packet.resize(packet.len().next_multiple_of(16) + usize::from(i == 2), 0);
            let offset = packet.len();
            let bytes = (0..len)
                .map(|at| (at as u8).wrapping_mul(73).wrapping_add((31 * i + phase) as u8))
                .collect::<Vec<_>>();
            expected[i][guard..guard + len].copy_from_slice(&bytes);
            packet.extend_from_slice(&bytes);
            let at = 16 + i * 16;
            packet[at..at + 4].copy_from_slice(&(offset as u32).to_le_bytes());
            packet[at + 4..at + 8].copy_from_slice(&(len as u32).to_le_bytes());
            packet[at + 8..at + 16].copy_from_slice(&address.to_le_bytes());
        }
        let packet = stream.clone_htod(&packet)?;
        let (pointer, read) = packet.device_ptr(&stream)?;
        let args = UploadManyArgs {
            packet: Global::new(pointer as *const u8),
        };
        let work = UploadManyWork {
            regions: lengths.len() as u64,
        };
        let entry = modules.resolve(&DATA, &kernel)?;
        let plan = modules.plan_resolved(&entry, &args, &work)?;
        println!(
            "UPLOAD_MANY_CASE phase={phase} ABI={} plan={plan:?}",
            kernel.parameter_size()
        );
        // SAFETY: initialized packet, checked disjoint leases and full extents
        // stay live until the scatter stream completes, including byte tails.
        unsafe { modules.launch_resolved(&stream, &entry, &args, &work)? };
        stream.synchronize_raw()?;
        drop((read, leases));
        for (i, (buffer, expected)) in buffers.iter().zip(&expected).enumerate() {
            assert_eq!(
                home.clone_dtoh(buffer)?,
                *expected,
                "phase={phase} region={i}, including guards"
            );
        }
    }
    let empty = UploadManyWork { regions: 0 };
    let opaque = UploadManyArgs {
        packet: Global::new(core::ptr::null()),
    };
    assert!(matches!(
        modules.plan(&DATA, &original, &opaque, &empty)?,
        LaunchDecision::Skip
    ));
    let packet = stream.clone_htod(&[0u8; 16])?;
    let (pointer, read) = packet.device_ptr(&stream)?;
    let args = UploadManyArgs {
        packet: Global::new(pointer as *const u8),
    };
    // SAFETY: count zero needs only the initialized header, with no destinations.
    unsafe { modules.launch(&DATA, &stream, &strided, &args, &empty)? };
    stream.synchronize_raw()?;
    drop(read);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires supplied CUDA DATA image"]
fn cuda_guarded_upload_many() -> Result<()> {
    qualify::<clumsy_gpu_driver::Cuda>()
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires supplied HIP DATA image"]
fn hip_guarded_upload_many() -> Result<()> {
    qualify::<clumsy_gpu_driver::Hip>()
}
