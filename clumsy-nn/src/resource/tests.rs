use super::*;
use clumsy_tensor::DeviceMemory;

fn capacity(free: u64, idle: u64) -> memory::AllocationMemory {
    memory::AllocationMemory {
        device: DeviceMemory {
            free_bytes: free,
            total_bytes: 1024,
        },
        pool: Some(memory::AllocationPoolMemory {
            reserved_bytes: idle + 100,
            used_bytes: 100,
        }),
    }
}
fn gpu(pooled: bool) -> Arena {
    Arena::Device {
        device: DeviceSelector::Cuda(0),
        pooled,
    }
}

#[test]
fn provider_owners_share_one_domain_budget_but_not_live_backing() -> Result<()> {
    let domain = MemoryDomain::Shared { backend: "test", id: 7 };
    let mut bundle = Bundle::default();
    let a = bundle.backing("live", Arena::Provider { owner: 1, domain }, 80);
    let b = bundle.backing("additional", Arena::Provider { owner: 2, domain }, 32);
    let work = bundle.reserve("scratch", Arena::Provider { owner: 2, domain }, 8);
    let load = bundle.component("load", [a, b, work])?;
    let phases = [Phase::new("load", [load]), Phase::new("idle", [])];
    let policy = MemoryPolicy {
        device_headroom_bytes: 4,
        ..Default::default()
    };
    let check = |capacity: Capacity| {
        let mut queries = 0;
        let report = bundle.evaluate(&phases, &[a, work], policy, |key| {
            assert_eq!(key, domain);
            queries += 1;
            Ok(capacity)
        })?;
        assert_eq!(queries, 1);
        assert_eq!(report.peaks.len(), 1);
        assert_eq!(report.peaks[0].additional_bytes, 44);
        assert_eq!(report.peaks[0].backing_bytes, 120);
        Ok::<_, anyhow::Error>(report)
    };
    let unknown = check(Capacity::Unmeasured)?;
    assert!(unknown.accepted && !unknown.verified_fit);
    assert_eq!(unknown.phases[0].devices[0].shortfall_bytes, None);
    let measured = check(Capacity::Measured(capacity(44, 200)))?;
    assert!(measured.verified_fit);
    assert_eq!(measured.phases[0].devices[0].pool_credit_bytes, 0);
    assert!(check(Capacity::Budget(124))?.verified_fit);
    let denied = check(Capacity::Budget(123))?;
    assert!(!denied.verified_fit);
    let error = denied.require().unwrap_err();
    assert!(error.is::<Denied>());
    let mut peer = Bundle::default();
    peer.backing(
        "independent",
        Arena::Provider {
            owner: 3,
            domain: MemoryDomain::Shared { backend: "test", id: 8 },
        },
        80,
    );
    assert!(!peer.can_relieve(&error, policy));
    peer.backing("shared", Arena::Provider { owner: 4, domain }, 80);
    assert!(peer.can_relieve(&error, policy));
    let device = &denied.phases[0].devices[0];
    assert_eq!(device.budget_bytes, Some(123));
    assert_eq!(device.free_bytes, None);
    assert_eq!(device.shortfall_bytes, Some(1));
    Ok(())
}

#[test]
fn phase_peaks_follow_physical_device_and_overlap() -> Result<()> {
    let mut bundle = Bundle::default();
    let first = bundle.backing("owner_a", gpu(true), 88);
    let second = bundle.backing("owner_b", gpu(true), 128);
    let a = bundle.component("a", [first])?;
    let b = bundle.component("b", [second])?;
    let phases = [Phase::new("child", [a]), Phase::new("return", [b])];
    let mut snapshots = 0;
    let report = bundle.evaluate(&phases, &[], MemoryPolicy::default(), |_| {
        snapshots += 1;
        Ok(Some(capacity(128, 0)))
    })?;
    assert!(report.accepted);
    assert_eq!(snapshots, 1);
    assert_eq!(report.peaks[0].backing_bytes, 128);
    let overlap = bundle.evaluate(&[Phase::new("overlap", [a, b])], &[], MemoryPolicy::default(), |_| {
        Ok(Some(capacity(215, 0)))
    })?;
    assert!(!overlap.accepted);
    assert_eq!(overlap.phases[0].devices[0].shortfall_bytes, Some(1));
    assert!(overlap.require().unwrap_err().downcast_ref::<Denied>().is_some());
    Ok(())
}

#[test]
fn aliases_share_one_block_and_native_credit_is_spent_once() -> Result<()> {
    let mut bundle = Bundle::default();
    let shared = bundle.backing("packed_shared", gpu(true), 82);
    let separate = bundle.backing("same_size_other_allocation", gpu(true), 82);
    let a = bundle.component("embedding", [shared])?;
    let b = bundle.component("head", [shared])?;
    let c = bundle.component("other", [separate])?;
    let phase = [Phase::new("overlap", [a, a, b, c])];
    let report = bundle.evaluate(&phase, &[], MemoryPolicy::default(), |_| Ok(Some(capacity(81, 82))))?;
    assert_eq!(report.phases[0].devices[0].backing_bytes, 164);
    assert_eq!(report.phases[0].devices[0].pool_credit_bytes, 82);
    assert_eq!(report.phases[0].devices[0].shortfall_bytes, Some(1));
    let live = bundle.evaluate(&phase, &[shared], MemoryPolicy::default(), |_| {
        Ok(Some(capacity(82, 0)))
    })?;
    assert!(live.accepted);
    assert_eq!(live.phases[0].devices[0].additional_bytes, 82);
    let fresh_return = bundle.evaluate(&phase, &[], MemoryPolicy::default(), |_| Ok(Some(capacity(82, 0))))?;
    assert!(!fresh_return.accepted);
    Ok(())
}

#[test]
fn declared_copy_capacity_never_receives_live_allocation_credit() -> Result<()> {
    let mut bundle = Bundle::default();
    let allocated = bundle.backing("model", gpu(true), 100);
    let copies = bundle.reserve("copy_capacity", gpu(true), 32);
    let component = bundle.component("resident_with_copies", [allocated, copies])?;
    let report = bundle.evaluate(
        &[Phase::new("peer_admission", [component])],
        &[allocated, copies],
        MemoryPolicy::default(),
        |_| Ok(Some(capacity(31, 0))),
    )?;
    assert!(!report.accepted);
    assert_eq!(report.phases[0].devices[0].additional_bytes, 32);
    assert_eq!(report.phases[0].devices[0].shortfall_bytes, Some(1));
    let mut combined = Bundle::default();
    combined.append("text/", &bundle)?;
    assert!(combined.backings[copies].reservation);
    Ok(())
}

#[test]
fn host_union_includes_cpu_and_pinned_once_and_retains_unselected_live() -> Result<()> {
    let mut bundle = Bundle::default();
    let cpu = bundle.backing("parent", Arena::on(&Device::Cpu)?, 80);
    let output = bundle.backing("output", Arena::Host { pinned: false }, 10);
    let transfer = bundle.backing("transfer", Arena::Host { pinned: true }, 20);
    let parent = bundle.component("parent", [cpu])?;
    let child = bundle.component("child", [output, transfer, transfer])?;
    let policy = MemoryPolicy {
        host_bytes: Some(109),
        pinned_bytes: Some(20),
        ..Default::default()
    };
    let report = bundle.evaluate(&[Phase::new("child", [child])], &[cpu], policy, |_| Ok(None))?;
    assert_eq!(report.peak_host_bytes, 110);
    assert_eq!(report.peak_pinned_bytes, 20);
    assert_eq!(report.phases[0].additional_host_bytes, 30);
    assert_eq!(report.phases[0].host_shortfall_bytes, Some(1));
    assert_eq!(report.phases[0].pinned_shortfall_bytes, Some(0));
    assert_eq!(report.phases[0].devices[0].shortfall_bytes, None);
    let released = bundle.evaluate(
        &[Phase::new("child", [child]), Phase::new("return", [parent])],
        &[],
        policy,
        |_| Ok(None),
    )?;
    assert!(released.accepted);
    assert_eq!(released.peak_host_bytes, 80);
    let pinned_denied = bundle.evaluate(
        &[Phase::new("child", [child])],
        &[],
        MemoryPolicy {
            pinned_bytes: Some(19),
            ..Default::default()
        },
        |_| Ok(None),
    )?;
    assert_eq!(pinned_denied.phases[0].pinned_shortfall_bytes, Some(1));
    let mut peer = Bundle::default();
    peer.backing("cpu", Arena::on(&Device::Cpu)?, 80);
    assert!(peer.can_relieve(&report.require().unwrap_err(), policy));
    let error = pinned_denied.require().unwrap_err();
    assert!(!peer.can_relieve(&error, pinned_denied.policy));
    assert!(peer.can_relieve(&error, MemoryPolicy::default()));
    peer.backing("staging", Arena::Host { pinned: true }, 20);
    assert!(peer.can_relieve(&error, pinned_denied.policy));
    Ok(())
}

#[test]
fn headroom_and_synchronous_demand_cannot_spend_unrelated_pool_credit() -> Result<()> {
    let mut bundle = Bundle::default();
    let pooled = bundle.backing("pooled", gpu(true), 20);
    let sync = bundle.backing("synchronous", gpu(false), 80);
    let component = bundle.component("mixed", [pooled, sync])?;
    let report = bundle.evaluate(
        &[Phase::new("load", [component])],
        &[],
        MemoryPolicy {
            device_headroom_bytes: 5,
            ..Default::default()
        },
        |_| Ok(Some(capacity(84, 200))),
    )?;
    assert_eq!(report.phases[0].devices[0].additional_bytes, 105);
    assert_eq!(report.phases[0].devices[0].pool_credit_bytes, 20);
    assert_eq!(report.phases[0].devices[0].shortfall_bytes, Some(1));
    for (device, pooled) in [(DeviceSelector::Cpu, 1), (DeviceSelector::Cuda(0), 11)] {
        assert!(
            memory::DeviceMemoryReport::evaluate(MemoryDomain::Native(device), 10, pooled, 0, Capacity::Unmeasured)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn checked_byte_extents_stop_at_the_addressable_limit() -> Result<()> {
    let limit = isize::MAX as u64;
    assert_eq!(bytes(4, &[3, 7])?, 84);
    assert_eq!(add(&[limit - 84, 84])?, limit);
    assert!(bytes(2, &[limit as usize / 2 + 1]).is_err());
    assert!(bytes(4, &[usize::MAX, 2]).is_err());
    assert!(add(&[limit, 1]).is_err());
    Ok(())
}

#[test]
fn malformed_and_overflow_plans_do_not_mutate_geometry() -> Result<()> {
    let mut bundle = Bundle::default();
    let a = bundle.backing("huge", Arena::Host { pinned: false }, u64::MAX);
    let b = bundle.backing("one", Arena::Host { pinned: false }, 1);
    let component = bundle.component("workspace", [a, b])?;
    let before = serde_json::to_value(&bundle)?;
    assert!(
        bundle
            .evaluate(
                &[Phase::new("overflow", [component])],
                &[],
                MemoryPolicy::default(),
                |_| Ok(None)
            )
            .is_err()
    );
    assert_eq!(serde_json::to_value(&bundle)?, before);
    assert!(bundle.component("invalid", [99]).is_err());
    assert_eq!(serde_json::to_value(&bundle)?, before);
    assert!(
        bundle
            .evaluate(
                &[Phase::new("bad component", [99])],
                &[],
                MemoryPolicy::default(),
                |_| Ok(None)
            )
            .is_err()
    );
    assert!(
        bundle
            .evaluate(&[Phase::new("bad live", [])], &[99], MemoryPolicy::default(), |_| Ok(
                None
            ))
            .is_err()
    );
    let mut destination = Bundle::default();
    destination.append("one/", &bundle)?;
    assert!(destination.append("one/", &bundle).is_err());
    assert_eq!(destination.backings.len(), 2);
    destination.append("two/", &bundle)?;
    assert_eq!(destination.components[1].backings.as_ref(), [2, 3]);
    Ok(())
}
