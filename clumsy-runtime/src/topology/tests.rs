use super::*;

fn set(list: &str) -> CpuSet {
    CpuSet::from_list(list).unwrap()
}

#[test]
fn a_cpu_list_parses_and_prints_as_the_kernel_writes_it() {
    let cpus = set("0-2,7,9-10\n");
    assert_eq!(cpus.iter().collect::<Vec<_>>(), [0, 1, 2, 7, 9, 10]);
    assert_eq!(cpus.to_string(), "0-2,7,9-10");
    assert_eq!(format!("{cpus:?}"), "CpuSet(0-2,7,9-10)");
    assert_eq!((set("5").to_string(), set("5").len()), (String::from("5"), 1));
    // A set that crosses a word boundary keeps its ranges whole.
    assert_eq!(set("60-70,128").to_string(), "60-70,128");
    // An empty list is a set, such as the CPUs of a memory-only node.
    for empty in ["", "\n"] {
        assert!(set(empty).is_empty());
        assert_eq!(set(empty).to_string(), "");
    }
    for malformed in ["a", "3-1", "1,,2", "0-", "65536", "0-4000000000"] {
        assert_eq!(CpuSet::from_list(malformed), None, "{malformed:?}");
    }
}

#[test]
fn sets_compare_and_combine_by_their_cpus() {
    let (low, wide) = (set("0-7,16-23"), set("0-31,200"));
    assert!(low.contains(16) && !low.contains(8) && !low.contains(4096));
    assert_eq!(low.len(), 16);
    assert!(low.is_subset(&wide) && !wide.is_subset(&low));
    assert!(CpuSet::default().is_subset(&low) && low.is_subset(&low));
    assert_eq!(low.intersection(&set("4-19")), set("4-7,16-19"));
    // Nothing in common is the empty set, however long the operands were.
    let apart = wide.intersection(&set("300"));
    assert!(apart.is_empty());
    assert_eq!(apart, CpuSet::default());
    assert_eq!([3usize, 1, 3, 64].into_iter().collect::<CpuSet>(), set("1,3,64"));
}

#[test]
fn a_quota_counts_whole_cpus_and_the_tighter_limit_wins() {
    let limit = |quota_us, period_us| CpuQuota::Limited { quota_us, period_us };
    assert_eq!(CpuQuota::parse("max 100000\n"), Some(CpuQuota::Unlimited));
    assert_eq!(CpuQuota::parse("200000 100000\n"), Some(limit(200_000, 100_000)));
    for malformed in ["", "max", "fast 100000", "200000 slow"] {
        assert_eq!(CpuQuota::parse(malformed), None, "{malformed:?}");
    }
    assert_eq!(limit(200_000, 100_000).cpus(), Some(2));
    // A fraction of a CPU still runs one thread at a time, and part of a
    // second CPU needs a second thread to use it.
    assert_eq!(limit(1_000, 100_000).cpus(), Some(1));
    assert_eq!(limit(150_000, 100_000).cpus(), Some(2));
    assert_eq!(limit(1, 0).cpus(), None);
    assert_eq!((CpuQuota::Unlimited.cpus(), CpuQuota::Unknown.cpus()), (None, None));

    let (two, half) = (limit(200_000, 100_000), limit(25_000, 50_000));
    for (left, right, tighter) in [
        (CpuQuota::Unknown, CpuQuota::Unknown, CpuQuota::Unknown),
        (CpuQuota::Unknown, CpuQuota::Unlimited, CpuQuota::Unlimited),
        (CpuQuota::Unlimited, two, two),
        (CpuQuota::Unknown, two, two),
        // Different periods compare by their ratio.
        (two, half, half),
    ] {
        assert_eq!(left.tighter(right), tighter, "{left:?} and {right:?}");
        assert_eq!(right.tighter(left), tighter, "{right:?} and {left:?}");
    }
}

#[test]
fn the_allowed_memory_nodes_come_from_the_status_text() {
    let status = "Name:\tprobe\nCpus_allowed_list:\t0-7\nMems_allowed_list:\t0,2-3\n";
    assert_eq!(allowed_memory_nodes(status).as_deref(), Some(&[0, 2, 3][..]));
    assert_eq!(allowed_memory_nodes("Name:\tprobe\n"), None);
    assert_eq!(allowed_memory_nodes("Mems_allowed_list:\tall\n"), None);
}

#[cfg(target_os = "linux")]
#[test]
fn this_process_is_inside_the_machine_it_reads() {
    let topology = Topology::snapshot();
    assert!(!topology.allowed.is_empty());
    assert!(topology.allowed.is_subset(&topology.online));
    assert!(CpuSet::of_current_thread().unwrap().is_subset(&topology.online));
    // Cores split the online CPUs, and so do the caches when they are described.
    assert_eq!(
        topology.cores.iter().map(CpuSet::len).sum::<usize>(),
        topology.online.len()
    );
    if !topology.cache_groups.is_empty() {
        assert_eq!(
            topology.cache_groups.iter().map(CpuSet::len).sum::<usize>(),
            topology.online.len()
        );
    }
    assert!(std::ptr::eq(topology, Topology::snapshot()));
}

#[cfg(target_os = "linux")]
#[test]
fn a_system_tree_is_read_into_plain_data() {
    let root = std::env::temp_dir().join(format!("clumsy-topology-{}", std::process::id()));
    let write = |path: String, text: &str| {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    };
    // Eight CPUs in four two-thread cores and two caches; CPU 7 is offline.
    write(String::from("devices/system/cpu/online"), "0-6\n");
    for cpu in 0..7 {
        let cpus = format!("devices/system/cpu/cpu{cpu}");
        write(
            format!("{cpus}/topology/thread_siblings_list"),
            &format!("{},{}\n", cpu % 4, cpu % 4 + 4),
        );
        let third = if cpu % 4 < 2 { "0-1,4-5\n" } else { "2-3,6-7\n" };
        // The widest cache is not the last entry: the level decides, not the position.
        for (index, (level, shared)) in [
            ("1\n", format!("{cpu}\n")),
            ("3\n", String::from(third)),
            ("2\n", format!("{cpu}\n")),
        ]
        .into_iter()
        .enumerate()
        {
            write(format!("{cpus}/cache/index{index}/level"), level);
            write(format!("{cpus}/cache/index{index}/shared_cpu_list"), &shared);
        }
    }
    // Two nodes with CPUs and a third with memory only and no size reported.
    for (node, cpulist, distance) in [
        (0, "0-1,4-5\n", "10 20 30\n"),
        (1, "2-3,6-7\n", "20 10 30\n"),
        (2, "\n", "30 30 10\n"),
    ] {
        write(format!("devices/system/node/node{node}/cpulist"), cpulist);
        write(format!("devices/system/node/node{node}/distance"), distance);
    }
    write(
        String::from("devices/system/node/node0/meminfo"),
        "Node 0 MemTotal:       65636620 kB\nNode 0 MemFree:        25134268 kB\n",
    );
    write(
        String::from("devices/system/node/node1/meminfo"),
        "Node 1 MemTotal: 16 kB\n",
    );
    write(String::from("devices/system/node/possible"), "0-2\n");
    // One device that names its node and one that does not.
    write(String::from("bus/pci/devices/0000:41:00.0/numa_node"), "1\n");
    write(String::from("bus/pci/devices/0000:41:00.0/local_cpulist"), "2-3,6-7\n");
    write(String::from("bus/pci/devices/0000:01:00.0/numa_node"), "-1\n");
    write(String::from("bus/pci/devices/0000:01:00.0/local_cpulist"), "0-7\n");

    let process = Process {
        allowed: set("0-1,4"),
        allowed_memory_nodes: Some([0].into()),
        quota: CpuQuota::Limited {
            quota_us: 150_000,
            period_us: 100_000,
        },
    };
    let topology = Topology::read_from(&root, process.clone());
    assert_eq!(topology.online, set("0-6"));
    assert_eq!(topology.allowed, set("0-1,4"));
    // Offline CPU 7 is in no core and no cache.
    assert_eq!(&*topology.cores, [set("0,4"), set("1,5"), set("2,6"), set("3")]);
    assert_eq!(&*topology.cache_groups, [set("0-1,4-5"), set("2-3,6")]);
    assert_eq!(
        &*topology.memory_nodes,
        [
            MemoryNode {
                id: 0,
                cpus: Some(set("0-1,4-5")),
                bytes: Some(65_636_620 * 1024),
                distances: [10, 20, 30].into(),
            },
            MemoryNode {
                id: 1,
                cpus: Some(set("2-3,6-7")),
                bytes: Some(16 * 1024),
                distances: [20, 10, 30].into(),
            },
            MemoryNode {
                id: 2,
                cpus: Some(CpuSet::default()),
                bytes: None,
                distances: [30, 30, 10].into(),
            },
        ]
    );
    assert_eq!(topology.allowed_memory_nodes.as_deref(), Some(&[0][..]));
    assert_eq!(topology.quota.cpus(), Some(2));
    assert_eq!(
        &*topology.attachments,
        [
            // Unknown is not node 0.
            Attachment {
                device: "0000:01:00.0".into(),
                memory_node: None,
                local_cpus: Some(set("0-7")),
            },
            Attachment {
                device: "0000:41:00.0".into(),
                memory_node: Some(1),
                local_cpus: Some(set("2-3,6-7")),
            },
        ]
    );

    // A cache level that does not parse leaves the caches undescribed; the
    // rest of the machine is still read.
    write(String::from("devices/system/cpu/cpu2/cache/index1/level"), "three\n");
    // A node without a CPU list or with a distance that does not parse says
    // nothing about either, which is not the same as a node with no CPU.
    std::fs::remove_file(root.join("devices/system/node/node1/cpulist")).unwrap();
    write(String::from("devices/system/node/node1/distance"), "20 ten 30\n");
    let partial = Topology::read_from(&root, process.clone());
    assert!(partial.cache_groups.is_empty());
    assert_eq!(partial.cores, topology.cores);
    assert_eq!(
        (&partial.memory_nodes[1].cpus, &*partial.memory_nodes[1].distances),
        (&None, &[][..])
    );
    assert_eq!(partial.memory_nodes[2], topology.memory_nodes[2]);

    // Sibling lists that do not split the CPUs describe no cores: here CPU 0
    // has no list while CPU 4's still names it, and a made-up core of CPU 0
    // alone would put that CPU in two cores.
    std::fs::remove_file(root.join("devices/system/cpu/cpu0/topology/thread_siblings_list")).unwrap();
    assert!(Topology::read_from(&root, process.clone()).cores.is_empty());

    // Nor does a cache list that leaves out the CPU it was read for.
    write(String::from("devices/system/cpu/cpu2/cache/index1/level"), "3\n");
    write(
        String::from("devices/system/cpu/cpu2/cache/index1/shared_cpu_list"),
        "3,6\n",
    );
    assert!(Topology::read_from(&root, process.clone()).cache_groups.is_empty());

    // A tree that holds nothing: the allowed CPUs are all that is known.
    let empty = Topology::read_from(&root.join("absent"), process);
    assert_eq!(empty.online, set("0-1,4"));
    assert!(empty.cores.is_empty() && empty.cache_groups.is_empty());
    assert!(empty.memory_nodes.is_empty() && empty.attachments.is_empty());
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_usable_memory_node_has_memory_an_allowed_cpu_and_leave_to_allocate() {
    let node = |id, cpus: Option<&str>, bytes| MemoryNode {
        id,
        cpus: cpus.map(set),
        bytes,
        distances: Box::default(),
    };
    let mut topology = Topology {
        allowed: set("0-1,4,8"),
        memory_nodes: [
            node(0, Some("0-1,4-5"), Some(1 << 30)),
            // No memory.
            node(1, Some("2-3,8"), Some(0)),
            // No allowed CPU.
            node(2, Some("6-7"), Some(1 << 30)),
            // A node that does not say how much memory it has is taken to have some.
            node(3, Some("8-9"), None),
            // No word on which CPUs are local to it.
            node(4, None, Some(1 << 30)),
        ]
        .into(),
        ..Topology::default()
    };
    assert_eq!(&*topology.usable_memory_nodes(), [(0, set("0-1,4")), (3, set("8"))]);
    topology.allowed_memory_nodes = Some([0, 1, 2].into());
    assert_eq!(&*topology.usable_memory_nodes(), [(0, set("0-1,4"))]);
}
