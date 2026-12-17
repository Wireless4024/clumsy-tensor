use super::*;
use crate::topology::{
    CpuQuota,
    MemoryNode,
};

fn set(list: &str) -> CpuSet {
    CpuSet::from_list(list).unwrap()
}

/// A machine of two-thread cores, CPU `n` beside CPU `n + cores`, with the
/// cores split into last-level caches of `per_cache`.
fn machine(cores: usize, per_cache: usize) -> Topology {
    let online: CpuSet = (0..2 * cores).collect();
    Topology {
        online: online.clone(),
        allowed: online,
        cores: (0..cores).map(|core| CpuSet::from_iter([core, core + cores])).collect(),
        cache_groups: (0..cores)
            .step_by(per_cache)
            .map(|first| {
                (first..first + per_cache)
                    .flat_map(|core| [core, core + cores])
                    .collect()
            })
            .collect(),
        ..Topology::default()
    }
}

/// `machine`, with one memory node for each list of local CPUs.
fn with_memory_nodes(mut machine: Topology, local: &[&str]) -> Topology {
    machine.memory_nodes = local
        .iter()
        .zip(0..)
        .map(|(cpus, id)| MemoryNode {
            id,
            cpus: Some(set(cpus)),
            bytes: None,
            distances: Box::default(),
        })
        .collect();
    machine
}

fn masks(plan: &Plan) -> Vec<String> {
    plan.masks.iter().map(ToString::to_string).collect()
}

#[test]
fn a_pool_gets_one_worker_per_core_on_that_cores_cpus() {
    let machine = machine(16, 8);
    let whole = Plan::new(&machine, &machine.allowed, None, 2, None).unwrap();
    assert_eq!(whole.masks.len(), 16);
    // The cores alternate between the two caches, so any prefix covers both.
    assert_eq!(masks(&whole)[..4], ["0,16", "8,24", "1,17", "9,25"]);
    assert_eq!(
        whole.budget,
        ThreadBudget {
            capacity: 32,
            pool_workers: 16,
            event_loop: 1,
            file_workers: 2,
        }
    );
    assert!(whole.budget.fits());
    // One thread of each core allowed: a worker keeps to the allowed one.
    let half = Plan::new(&machine, &set("0-7"), None, 2, None).unwrap();
    assert_eq!(masks(&half), ["0", "1", "2", "3", "4"]);
    assert_eq!((half.budget.capacity, half.budget.threads()), (8, 8));
}

#[test]
fn fewer_workers_than_cores_spread_over_the_caches_in_proportion() {
    // Eight cores in one cache and one in the other.
    let mut uneven = machine(9, 9);
    uneven.cache_groups = [set("0-7,9-16"), set("8,17")].into();
    let plan = Plan::new(&uneven, &uneven.allowed, Some(9), 2, None).unwrap();
    assert_eq!(masks(&plan)[4], "8,17", "the lone core sits in the middle of the order");
    let four = Plan::new(&uneven, &uneven.allowed, Some(4), 2, None).unwrap();
    assert_eq!(masks(&four), ["0,9", "1,10", "2,11", "3,12"]);
    // Three caches of two cores: six workers take two from each, three take one from each.
    let three = machine(6, 2);
    assert_eq!(
        masks(&Plan::new(&three, &three.allowed, Some(3), 1, None).unwrap()),
        ["0,6", "2,8", "4,10"]
    );
}

#[test]
fn the_default_leaves_room_for_the_other_threads_and_an_ask_is_taken_as_given() {
    // Eight cores of one thread each: eight CPUs for eight workers, an event
    // loop and two file workers.
    let mut plain = machine(8, 8);
    plain.online = set("0-7");
    plain.allowed = set("0-7");
    let default = Plan::new(&plain, &plain.allowed, None, 2, None).unwrap();
    assert_eq!((default.budget.pool_workers, default.budget.fits()), (5, true));
    // Asked for, every core gets its worker and the budget says it is over.
    let asked = Plan::new(&plain, &plain.allowed, Some(8), 2, None).unwrap();
    assert_eq!((asked.budget.pool_workers, asked.budget.fits()), (8, false));
    // More workers than cores share the cores in turn.
    let doubled = Plan::new(&machine(2, 2), &set("0-3"), Some(4), 1, None).unwrap();
    assert_eq!(masks(&doubled), ["0,2", "1,3", "0,2", "1,3"]);
    // A domain too small for the other threads still computes.
    let tiny = Plan::new(&plain, &set("3"), None, 2, None).unwrap();
    assert_eq!((masks(&tiny), tiny.budget.fits()), (vec![String::from("3")], false));
}

#[test]
fn the_event_loops_core_is_the_last_to_get_a_worker() {
    // Eight cores of one thread each, in one cache.
    let mut plain = machine(8, 8);
    plain.online = set("0-7");
    plain.allowed = set("0-7");
    let plan = |workers, cpu| masks(&Plan::new(&plain, &plain.allowed, workers, 2, cpu).unwrap());
    assert_eq!(plan(None, None), ["0", "1", "2", "3", "4"]);
    // The five default workers leave the event loop its core.
    assert_eq!(plan(None, Some(0)), ["1", "2", "3", "4", "5"]);
    assert_eq!(plan(None, Some(3)), ["0", "1", "2", "4", "5"]);
    // A worker for every core still takes that core, after the others.
    assert_eq!(plan(Some(8), Some(3)), ["0", "1", "2", "4", "5", "6", "7", "3"]);
    // A CPU outside the domain moves nothing; the runtime refuses it.
    assert_eq!(plan(None, Some(40)), plan(None, None));
    // More workers than cores come back to that core last in each round.
    let doubled = Plan::new(&machine(2, 2), &set("0-3"), Some(4), 1, Some(0)).unwrap();
    assert_eq!(masks(&doubled), ["1,3", "0,2", "1,3", "0,2"]);
    // Either thread of a core names the core, and the other cores keep
    // their order across the caches.
    let machine = machine(16, 8);
    for cpu in [0, 16] {
        let whole = masks(&Plan::new(&machine, &machine.allowed, None, 2, Some(cpu)).unwrap());
        assert_eq!(whole[..3], ["8,24", "1,17", "9,25"]);
        assert_eq!(whole[15], "0,16");
    }
}

#[test]
fn a_quota_bounds_what_the_mask_alone_would_allow() {
    let mut limited = machine(16, 8);
    limited.quota = CpuQuota::Limited {
        quota_us: 600_000,
        period_us: 100_000,
    };
    let plan = Plan::new(&limited, &limited.allowed, None, 2, None).unwrap();
    assert_eq!((plan.budget.capacity, plan.budget.pool_workers), (6, 3));
    assert!(Plan::new(&limited, &limited.allowed, Some(6), 2, None).is_ok());
    let over = Plan::new(&limited, &limited.allowed, Some(7), 2, None).unwrap_err();
    assert_eq!(over.kind(), io::ErrorKind::InvalidInput);
    // The mask is the bound where it is the smaller one.
    assert_eq!(
        Plan::new(&limited, &set("0-1"), None, 2, None).unwrap().budget.capacity,
        2
    );
}

#[test]
fn cpus_the_process_does_not_have_and_empty_asks_are_refused() {
    let mut machine = machine(4, 4);
    machine.allowed = set("0-3");
    for (cpus, workers) in [
        ("", None),
        ("0-4", None),
        ("9", None),
        ("0-3", Some(0)),
        ("0-3", Some(5)),
    ] {
        let error = Plan::new(&machine, &set(cpus), workers, 2, None).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput, "{cpus:?} with {workers:?}");
    }
}

#[test]
fn a_machine_that_describes_no_cores_has_one_per_cpu() {
    let bare = Topology {
        online: set("0-3"),
        allowed: set("0-3"),
        ..Topology::default()
    };
    assert_eq!(
        masks(&Plan::new(&bare, &bare.allowed, Some(4), 1, None).unwrap()),
        ["0", "1", "2", "3"]
    );
    // Cores that overlap describe none either.
    let mut overlapping = machine(2, 2);
    overlapping.cores = [set("0-2"), set("2-3")].into();
    assert_eq!(
        masks(&Plan::new(&overlapping, &overlapping.allowed, Some(4), 1, None).unwrap()),
        ["0", "1", "2", "3"]
    );
}

#[test]
fn open_domains_cannot_share_a_core() {
    // CPU numbers no real machine in these tests has, so no other test's domain is in the way.
    let mut far = machine(2, 2);
    far.cores = [set("60000,60002"), set("60001,60003")].into();
    let first = Claim::take(&far, &set("60000")).unwrap();
    // The other thread of the same core is taken with it.
    let shared = Claim::take(&far, &set("60002")).err().unwrap();
    assert_eq!(shared.kind(), io::ErrorKind::ResourceBusy);
    let second = Claim::take(&far, &set("60001,60003")).unwrap();
    drop(first);
    drop(Claim::take(&far, &set("60000,60002")).unwrap());
    drop(second);
}

#[test]
fn the_wait_for_a_built_pool_ends_when_its_workers_have_returned_or_the_deadline_passes() {
    let exits = Arc::new(Exits::default());
    assert!(exits.wait(Duration::ZERO), "no worker, nothing to wait for");
    *lock(&exits.running) = 2;
    assert!(!exits.wait(Duration::from_millis(20)));
    let workers: Vec<_> = (0..2)
        .map(|_| {
            let exit = Exit(exits.clone());
            std::thread::spawn(move || drop(exit))
        })
        .collect();
    assert!(exits.wait(Duration::from_secs(30)));
    workers.into_iter().for_each(|worker| worker.join().unwrap());
}

#[test]
fn an_adopted_pool_is_a_domain_until_it_is_closed() {
    let _turn = serial();
    let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap());
    let topology = Topology::snapshot();
    let domain = Domain::adopt(topology, pool.clone(), None, 1, PagePolicy::FirstTouch).unwrap();
    assert!(domain.is_open() && domain.cpus().is_subset(&topology.allowed));
    // The worker count is the caller's: recorded, even where it does not fit.
    assert_eq!(domain.budget().pool_workers, 2);
    assert_eq!(domain.budget().fits(), domain.budget().capacity >= 4);
    assert!(Arc::ptr_eq(&domain.pool().unwrap(), &pool));
    // Its workers know the pool's cache groups and whose they are; this
    // thread is no worker.
    assert!(seat_groups().is_none() && seat_domain().is_none());
    assert!(
        pool.broadcast(|_| seat_groups().is_some() && seat_domain().as_ref() == Some(&domain))
            .into_iter()
            .all(|seated| seated)
    );
    // The same cores cannot open a second domain.
    let again = Domain::adopt(topology, pool.clone(), None, 1, PagePolicy::FirstTouch).unwrap_err();
    assert_eq!(again.kind(), io::ErrorKind::ResourceBusy);
    let name = domain.clone();
    domain.close();
    assert!(!name.is_open());
    assert_eq!(name.pool().err(), Some(RayonError::PoolGone));
    // Closing left the caller's pool alone and gave the cores back. The
    // next domain over it is another domain, and the workers are its.
    assert_eq!(pool.install(|| 7), 7);
    let next = Domain::adopt(topology, pool.clone(), None, 1, PagePolicy::FirstTouch).unwrap();
    assert!(next != name && next.serial() != name.serial() && name.serial() != 0);
    assert_eq!(pool.install(seat_domain), Some(next.clone()));
    next.close();
}

#[cfg(target_os = "linux")]
#[test]
fn a_pool_pinned_inside_the_named_cpus_is_adopted_over_them() {
    let _turn = serial();
    let topology = Topology::snapshot();
    // Two workers on the first CPU this process has.
    let one = CpuSet::from_iter(topology.allowed.iter().take(1));
    let pool = {
        let one = one.clone();
        let pinned = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .start_handler(move |_| one.pin_current_thread().unwrap());
        Arc::new(pinned.build().unwrap())
    };
    // Named CPUs that hold every worker are the domain, wider than the workers or not.
    let named = Domain::adopt(
        topology,
        pool.clone(),
        Some(topology.allowed.clone()),
        1,
        PagePolicy::FirstTouch,
    )
    .unwrap();
    assert_eq!(named.cpus(), &topology.allowed);
    named.close();
    // Unnamed, the domain is the CPUs its workers may run on, and a
    // placement names the memory nodes local to those.
    let local = topology.memory_nodes_over(&one);
    // Bound where the nodes can be named and the system takes the policy.
    let placeable = memory_nodes(topology, &one, PagePolicy::Bind)
        .and_then(|nodes| check_placement(PagePolicy::Bind, &nodes))
        .is_ok();
    let policy = if placeable {
        PagePolicy::Bind
    } else {
        PagePolicy::FirstTouch
    };
    let own = Domain::adopt(topology, pool, None, 1, policy).unwrap();
    assert_eq!(own.cpus(), &one);
    assert_eq!((own.memory_policy(), own.memory_nodes()), (policy, &*local));
    own.close();
}

#[test]
fn a_placement_names_the_memory_nodes_local_to_the_domain() {
    let machine = with_memory_nodes(machine(16, 8), &["0-7,16-23", "8-15,24-31"]);
    let nodes = |cpus: &str, policy| memory_nodes(&machine, &set(cpus), policy);
    assert_eq!(*nodes("1-3", PagePolicy::FirstTouch).unwrap(), [0]);
    assert_eq!(*nodes("7-8", PagePolicy::FirstTouch).unwrap(), [0, 1]);
    // Without a placement, a machine that names no nodes is fine as it is.
    let silent = self::machine(16, 8);
    assert!(
        memory_nodes(&silent, &set("0-3"), PagePolicy::FirstTouch)
            .unwrap()
            .is_empty()
    );
    if !cfg!(target_os = "linux") {
        assert_eq!(
            nodes("1-3", PagePolicy::Bind).unwrap_err().kind(),
            io::ErrorKind::Unsupported
        );
        return;
    }
    assert_eq!(*nodes("24-31", PagePolicy::Bind).unwrap(), [1]);
    assert_eq!(*nodes("0-31", PagePolicy::Prefer).unwrap(), [0, 1]);
    // A placement has to name nodes, and nodes the process may use.
    let unknown = memory_nodes(&silent, &set("0-3"), PagePolicy::Bind).unwrap_err();
    assert_eq!(unknown.kind(), io::ErrorKind::Unsupported);
    let mut confined = machine.clone();
    confined.allowed_memory_nodes = Some([1].into());
    assert_eq!(*memory_nodes(&confined, &set("8-15"), PagePolicy::Bind).unwrap(), [1]);
    let outside = memory_nodes(&confined, &set("7-8"), PagePolicy::Bind).unwrap_err();
    assert_eq!(outside.kind(), io::ErrorKind::InvalidInput);
    assert!(outside.to_string().contains("memory node 0"), "{outside}");
}

#[test]
fn a_node_without_memory_is_not_one_a_domain_can_place_on() {
    let mut machine = with_memory_nodes(machine(16, 8), &["0-7,16-23", "8-15,24-31"]);
    machine.memory_nodes[0].bytes = Some(0);
    machine.memory_nodes[1].bytes = Some(1 << 30);
    let nodes = |cpus: &str, policy| memory_nodes(&machine, &set(cpus), policy);
    assert_eq!(*nodes("7-8", PagePolicy::FirstTouch).unwrap(), [1]);
    assert!(nodes("0-7", PagePolicy::FirstTouch).unwrap().is_empty());
    if cfg!(target_os = "linux") {
        // CPUs whose only node holds nothing have no node to name.
        let empty = nodes("0-7", PagePolicy::Bind).unwrap_err();
        assert_eq!(empty.kind(), io::ErrorKind::Unsupported);
        assert!(empty.to_string().contains("has memory"), "{empty}");
        assert_eq!(*nodes("0-31", PagePolicy::Bind).unwrap(), [1]);
    }
}

#[test]
fn a_pool_whose_workers_may_leave_the_domain_is_refused() {
    let _turn = serial();
    let topology = Topology::snapshot();
    if topology.allowed.len() < 2 {
        return;
    }
    // Unpinned workers may run on every CPU the process has, not only the first.
    let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap());
    let one = CpuSet::from_iter(topology.allowed.iter().take(1));
    let outside = Domain::adopt(topology, pool.clone(), Some(one), 1, PagePolicy::FirstTouch).unwrap_err();
    assert_eq!(outside.kind(), io::ErrorKind::InvalidInput);
    assert!(outside.to_string().contains("pool worker"), "{outside}");
    // The refusal claimed nothing.
    Domain::adopt(topology, pool, None, 1, PagePolicy::FirstTouch)
        .unwrap()
        .close();
}

#[cfg(target_os = "linux")]
#[test]
fn a_built_pool_pins_each_worker_and_seats_it_in_one_cache_group() {
    let _turn = serial();
    let topology = Topology::snapshot();
    let domain = Domain::build(
        topology,
        topology.allowed.clone(),
        None,
        2,
        None,
        Duration::from_secs(60),
        PagePolicy::FirstTouch,
    )
    .unwrap();
    let pool = domain.pool().unwrap();
    assert_eq!(pool.current_num_threads(), domain.budget().pool_workers);
    let seen = pool.broadcast(|context| {
        (
            CpuSet::of_current_thread().unwrap(),
            std::thread::current().name().map(String::from),
            context.index(),
        )
    });
    for (mask, name, index) in seen {
        assert!(
            !mask.is_empty() && mask.is_subset(domain.cpus()),
            "worker {index} on {mask}"
        );
        assert!(
            topology.cores.is_empty() || topology.cores.iter().any(|core| mask.is_subset(core)),
            "worker {index} on {mask} spans cores"
        );
        assert_eq!(name.as_deref(), Some(format!("clumsy-pool-{index}").as_str()));
    }
    assert!(
        pool.broadcast(|_| seat_domain())
            .into_iter()
            .all(|seated| seated.as_ref() == Some(&domain))
    );
    // Inside one core, so inside one cache: every worker knows its group for good.
    let homes = pool.broadcast(|_| (seat_groups().map(|groups| groups.count()), seat_home()));
    for (groups, home) in homes {
        let groups = groups.expect("a worker of a built pool has a seat");
        assert!(groups == 1 || home.is_some_and(|home| home < groups));
    }
    drop(pool);
    domain.close();
    assert!(!domain.is_open());
}
