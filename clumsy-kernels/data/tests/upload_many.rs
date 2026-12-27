use clumsy_compute::{
    launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
    },
    memory::Global,
};
use clumsy_kernels_data::upload_many::{
    MAX_REGIONS,
    UploadManyArgs,
    UploadManyWork,
    clumsy_upload_many,
};

#[repr(align(16))]
struct Aligned<const N: usize>([u8; N]);

#[test]
fn shared_scatter_preserves_alignment_tails_and_guards() {
    let mut packet = Aligned([0u8; 1024]);
    let mut aligned = Aligned([0xa5u8; 128]);
    let mut misaligned = Aligned([0xa5u8; 128]);
    let mut unaligned_source = Aligned([0xa5u8; 128]);
    let regions = [
        (80usize, 63usize, aligned.0.as_mut_ptr().wrapping_add(16)),
        (160, 67, misaligned.0.as_mut_ptr().wrapping_add(3)),
        (241, 33, unaligned_source.0.as_mut_ptr().wrapping_add(16)),
        (288, 0, core::ptr::null_mut()),
    ];
    packet.0[..8].copy_from_slice(&(regions.len() as u64).to_le_bytes());
    for (i, &(offset, len, destination)) in regions.iter().enumerate() {
        let at = 16 + i * 16;
        packet.0[at..at + 4].copy_from_slice(&(offset as u32).to_le_bytes());
        packet.0[at + 4..at + 8].copy_from_slice(&(len as u32).to_le_bytes());
        packet.0[at + 8..at + 16].copy_from_slice(&(destination as u64).to_le_bytes());
        for (j, value) in packet.0[offset..offset + len].iter_mut().enumerate() {
            *value = (i * 71 + j * 3) as u8;
        }
    }
    // SAFETY: initialized aligned packet, checked table/payload bounds and three
    // disjoint guarded writable destinations; the empty descriptor touches none.
    unsafe {
        clumsy_upload_many::TYPED.dispatch(UploadManyArgs {
            packet: Global::new(packet.0.as_ptr()),
        })
    };
    for (i, (output, start, len)) in [
        (&aligned.0, 16, 63),
        (&misaligned.0, 3, 67),
        (&unaligned_source.0, 16, 33),
    ]
    .into_iter()
    .enumerate()
    {
        assert!(output[..start].iter().all(|&b| b == 0xa5));
        assert!(output[start + len..].iter().all(|&b| b == 0xa5));
        for (j, &actual) in output[start..start + len].iter().enumerate() {
            assert_eq!(actual, (i * 71 + j * 3) as u8);
        }
    }
    packet.0[..8].fill(0);
    // SAFETY: a zero-count initialized header has no destination accesses.
    unsafe {
        clumsy_upload_many::TYPED.dispatch(UploadManyArgs {
            packet: Global::new(packet.0.as_ptr()),
        })
    };
}

#[test]
fn planning_uses_host_work_and_clamps_blocks_without_reading_packet() {
    let gpu = Gpu {
        backend: Backend::Cuda,
        compute_capability: (8, 0),
        compute_unit_count: 16,
        multiprocessor_count: 16,
        subgroup_size: 32,
        max_work_items_per_workgroup: 1024,
        max_workgroup_size: [1024, 1024, 64],
        max_grid_dim: [7, 65535, 65535],
        max_work_items_per_multiprocessor: 2048,
        max_workgroups_per_multiprocessor: 32,
        registers_per_workgroup: 65536,
        registers_per_multiprocessor: 65536,
        shared_bytes_per_multiprocessor: 65536,
        shared_bytes_per_workgroup: 49152,
        shared_bytes_per_workgroup_optin: 65536,
        l2_bytes: 1 << 20,
    };
    let resources = KernelResources {
        max_work_items_per_workgroup: 256,
        registers_per_work_item: 16,
        static_shared_bytes: 0,
        local_bytes: 0,
        max_dynamic_shared_bytes: 49152,
    };
    let args = UploadManyArgs {
        packet: Global::new(core::ptr::null()),
    };
    assert_eq!(size_of::<UploadManyArgs>(), size_of_val(&args.packet));
    for (backend, lanes) in [(Backend::Cuda, 32), (Backend::Hip, 32), (Backend::Hip, 64)] {
        let gpu = Gpu {
            backend,
            subgroup_size: lanes,
            ..gpu
        };
        let context = LaunchContext {
            gpu: &gpu,
            function: &resources,
        };
        let LaunchDecision::Run(plan) = clumsy_upload_many::TYPED
            .plan(&args, &UploadManyWork { regions: 19 }, &context)
            .unwrap()
        else {
            panic!("nonempty packet")
        };
        assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
        assert_eq!(plan.config.workgroup_count, [7, 1, 1]);
        assert_eq!(
            clumsy_upload_many::TYPED
                .plan(&args, &UploadManyWork { regions: 0 }, &context)
                .unwrap(),
            LaunchDecision::Skip
        );
        assert!(
            clumsy_upload_many::TYPED
                .plan(
                    &args,
                    &UploadManyWork {
                        regions: MAX_REGIONS + 1
                    },
                    &context
                )
                .is_err()
        );
    }
}
