#![cfg(target_os = "linux")]

use clumsy_runtime::{
    Backend,
    PoolSelector,
    RayonError,
    Runtime,
    fork_rayon,
    fork_rayon_on,
    pages::PagePolicy,
    run_blocking,
    spawn,
    spawn_rayon,
    spawn_rayon_on,
    topology::{
        CpuSet,
        Topology,
    },
};
use rayon::prelude::*;
use std::{
    io,
    os::unix::process::ExitStatusExt,
    sync::{
        Arc,
        Condvar,
        Mutex,
        MutexGuard,
        PoisonError,
        atomic::{
            AtomicBool,
            AtomicUsize,
            Ordering,
        },
    },
    thread,
    time::{
        Duration,
        Instant,
    },
};

/// Open domains claim their cores for the whole process, so the tests take turns.
fn turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The allowed CPUs of up to `count` cores this process may use, after the first `skip`.
fn cores(skip: usize, count: usize) -> CpuSet {
    usable_cores()
        .into_iter()
        .skip(skip)
        .take(count)
        .fold(CpuSet::default(), |all, core| all.union(&core))
}

/// The allowed CPUs of each core this process may use. A machine that
/// describes no cores has one per CPU.
fn usable_cores() -> Vec<CpuSet> {
    let topology = Topology::snapshot();
    let described: Vec<CpuSet> = topology
        .cores
        .iter()
        .map(|core| core.intersection(&topology.allowed))
        .filter(|core| !core.is_empty())
        .collect();
    if described.is_empty() {
        topology.allowed.iter().map(|cpu| CpuSet::from_iter([cpu])).collect()
    } else {
        described
    }
}

fn builder() -> clumsy_runtime::RuntimeBuilder {
    Runtime::builder()
        .backend(Backend::Poll)
        .blocking_workers(1)
        .blocking_capacity(1)
}

fn managed(cpus: CpuSet) -> Runtime {
    builder().cpus(cpus).build().unwrap()
}

/// Where the calling thread is: its name, the CPUs it may use and the one it is on.
#[derive(Clone, Debug)]
struct Place {
    name: String,
    mask: CpuSet,
    cpu: usize,
}

fn place() -> Place {
    Place {
        name: thread::current().name().unwrap_or_default().to_owned(),
        mask: CpuSet::of_current_thread().unwrap(),
        // SAFETY: the call takes no argument and reads the caller's CPU number.
        cpu: usize::try_from(unsafe { libc::sched_getcpu() }).unwrap(),
    }
}

impl Place {
    fn in_pool_of(&self, cpus: &CpuSet) -> bool {
        self.name.starts_with("clumsy-pool-") && self.mask.is_subset(cpus) && cpus.contains(self.cpu)
    }
}

#[test]
fn on_a_restricted_set_the_workers_and_every_share_stay_inside_it() {
    let _turn = turn();
    let topology = Topology::snapshot();
    // One last-level cache of the two or more this process has, else half its cores.
    let caches: Vec<CpuSet> = topology
        .cache_groups
        .iter()
        .map(|cache| cache.intersection(&topology.allowed))
        .filter(|cache| !cache.is_empty())
        .collect();
    let cpus = match caches.as_slice() {
        [first, _, ..] => first.clone(),
        _ => cores(0, (usable_cores().len() / 2).max(1)),
    };
    let mut runtime = managed(cpus.clone());
    let domain = runtime.domain().unwrap().clone();
    assert_eq!(domain.cpus(), &cpus);
    let workers = domain.budget().pool_workers;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (inside, parallel) = runtime.block_on(async {
        let fork = {
            let seen = seen.clone();
            fork_rayon(1 << 16, 1, move |share, shares| {
                seen.lock().unwrap().push((share, shares, place()));
            })
        };
        assert_eq!(fork.await, Ok(()));
        // Ordinary Rayon calls inside submitted work stay in the pool too.
        spawn_rayon(|| {
            let places: Vec<Place> = (0..256).into_par_iter().map(|_| place()).collect();
            (rayon::current_num_threads(), places)
        })
        .await
        .unwrap()
    });
    assert_eq!(inside, workers);
    assert!(parallel.iter().all(|place| place.in_pool_of(&cpus)), "{parallel:?}");
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 4 * workers);
    let mut shares: Vec<u32> = seen.iter().map(|(share, _, _)| *share).collect();
    shares.sort_unstable();
    assert_eq!(shares, (0..4 * workers as u32).collect::<Vec<_>>());
    for (share, shares, place) in seen.iter() {
        assert_eq!(*shares as usize, 4 * workers);
        assert!(
            place.in_pool_of(&cpus),
            "share {share} ran at {place:?}, outside {cpus}"
        );
    }
}

#[test]
fn each_worker_starts_in_the_part_of_the_work_its_cache_owns() {
    let _turn = turn();
    let topology = Topology::snapshot();
    // The usable cores of each last-level cache, in the topology's order.
    let caches: Vec<Vec<CpuSet>> = topology
        .cache_groups
        .iter()
        .map(|cache| {
            usable_cores()
                .into_iter()
                .filter(|core| core.is_subset(cache))
                .collect::<Vec<_>>()
        })
        .filter(|cores| !cores.is_empty())
        .collect();
    if caches.len() < 2 {
        return;
    }
    // Two cores of the largest cache and one of another, where there are as
    // many: unequal parts tell this pool's table from one that weighs caches
    // by all their CPUs.
    let large = (0..caches.len()).max_by_key(|&cache| caches[cache].len()).unwrap();
    let small = usize::from(large == 0);
    let taken: Vec<(usize, &[CpuSet])> = [
        (large, &caches[large][..caches[large].len().min(2)]),
        (small, &caches[small][..1]),
    ]
    .into_iter()
    .collect();
    let cpus = taken
        .iter()
        .flat_map(|(_, cores)| cores.iter())
        .fold(CpuSet::default(), |all, core| all.union(core));
    let workers: usize = taken.iter().map(|(_, cores)| cores.len()).sum();
    // A quota that allows fewer threads than these cores refuses a worker a core.
    if topology.quota.cpus().is_some_and(|quota| quota < workers) {
        return;
    }
    let shares = 4 * workers;
    // The shares each taken cache owns: consecutive, in the topology's order
    // of caches, in proportion to its workers.
    let mut ordered = taken.clone();
    ordered.sort_unstable_by_key(|(cache, _)| *cache);
    let mut before = 0;
    let parts: Vec<(CpuSet, std::ops::Range<usize>)> = ordered
        .iter()
        .map(|(_, cores)| {
            let first = shares * before / workers;
            before += cores.len();
            let members = cores.iter().fold(CpuSet::default(), |all, core| all.union(core));
            (members, first..first + cores.len())
        })
        .collect();

    // One worker a core, also where the event loop and the file worker leave
    // the budget fewer.
    let mut runtime = builder().cpus(cpus).pool_workers(workers).build().unwrap();
    // Each worker stays in its first share until every worker has one, so no
    // part runs out before its own workers have come for it.
    let arrived = Arc::new((Mutex::new(Vec::<(String, CpuSet, u32)>::new()), Condvar::new()));
    let launch = {
        let arrived = arrived.clone();
        // Forked from inside the runtime, the work goes to its domain's pool.
        async move {
            fork_rayon(1 << 16, 1, move |share, _| {
                let here = place();
                let (first, all_arrived) = &*arrived;
                let mut first = first.lock().unwrap();
                if first.iter().any(|(name, _, _)| *name == here.name) {
                    return;
                }
                first.push((here.name, here.mask, share));
                all_arrived.notify_all();
                let deadline = Instant::now() + Duration::from_secs(10);
                while first.len() < workers {
                    let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                        return;
                    };
                    first = all_arrived.wait_timeout(first, left).unwrap().0;
                }
            })
            .await
        }
    };
    assert_eq!(runtime.block_on(launch), Ok(()));
    let first = arrived.0.lock().unwrap();
    assert_eq!(first.len(), workers, "a worker took no share: {first:?}");
    for (name, mask, share) in first.iter() {
        let (_, part) = parts
            .iter()
            .find(|(members, _)| mask.is_subset(members))
            .unwrap_or_else(|| panic!("{name} on {mask} is in none of {parts:?}"));
        assert!(
            part.contains(&(*share as usize)),
            "{name} on {mask} began with share {share}, outside its cache's first shares {part:?}"
        );
    }
}

#[test]
fn a_bound_submission_runs_in_its_own_pool_whoever_sends_it() {
    let _turn = turn();
    let cpus = cores(0, 1);
    let owner = managed(cpus.clone());
    let bound = PoolSelector::Bound(owner.domain().unwrap().clone());
    let workers = owner.domain().unwrap().budget().pool_workers;
    let mut waiter = builder().build().unwrap();

    // From a thread that has entered no runtime.
    let task = spawn_rayon_on(&bound, place);
    assert!(waiter.block_on(task).unwrap().in_pool_of(&cpus));
    let fork_places = Arc::new(Mutex::new(Vec::new()));
    let fork = {
        let places = fork_places.clone();
        fork_rayon_on(&bound, 64, 1, move |_, _| places.lock().unwrap().push(place()))
    };
    assert_eq!(waiter.block_on(fork), Ok(()));
    assert!(fork_places.lock().unwrap().iter().all(|place| place.in_pool_of(&cpus)));
    let installed = bound
        .install(|| {
            (
                rayon::current_num_threads(),
                (0..64).into_par_iter().map(|_| place()).collect::<Vec<_>>(),
            )
        })
        .unwrap();
    assert_eq!(installed.0, workers);
    assert!(installed.1.iter().all(|place| place.in_pool_of(&cpus)));

    // From a worker of ambient Rayon and from a worker of a pool of the caller's.
    let other = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    for sender in [None, Some(&other)] {
        let send = || {
            assert!(rayon::current_thread_index().is_some());
            // Sending does not wait, so it is allowed and lands in the bound pool.
            let task = spawn_rayon_on(&bound, place);
            // A fork or an install would make this worker wait for the other pool.
            let calls = calls.clone();
            let fork = fork_rayon_on(&bound, 64, 1, move |_, _| {
                calls.fetch_add(1, Ordering::SeqCst);
            });
            (task, fork, bound.install(place).err())
        };
        let (task, fork, installed) = match sender {
            Some(pool) => pool.install(send),
            None => rayon::scope(|_| send()),
        };
        assert!(waiter.block_on(task).unwrap().in_pool_of(&cpus));
        assert_eq!(waiter.block_on(fork), Err(RayonError::ForeignWorker));
        assert_eq!(installed, Some(RayonError::ForeignWorker));
    }
    assert_eq!(calls.load(Ordering::SeqCst), 0, "a refused fork calls nothing");

    // A worker of the bound pool is no stranger to it: its fork has run on return.
    let inside = bound
        .install(|| {
            let ran = Arc::new(AtomicUsize::new(0));
            let counted = ran.clone();
            let fork = fork_rayon_on(&bound, 4, 1, move |_, _| {
                counted.fetch_add(1, Ordering::SeqCst);
            });
            (ran.load(Ordering::SeqCst), fork)
        })
        .unwrap();
    assert!(inside.0 >= 1);
    assert_eq!(waiter.block_on(inside.1), Ok(()));
}

#[test]
fn fork_overhead_follows_the_selected_pool() {
    use clumsy_runtime::rayon_fork_overhead;

    let _turn = turn();
    if usable_cores().len() < 2 {
        return;
    }
    let mut runtime = managed(cores(0, 2));
    let bound = PoolSelector::Bound(runtime.domain().unwrap().clone());
    runtime.block_on(async {
        let cost = rayon_fork_overhead().await.expect("two-worker domain");
        assert_eq!(PoolSelector::Inline.scope(rayon_fork_overhead()).await, None);
        assert_eq!(bound.clone().scope(rayon_fork_overhead()).await, Some(cost));
    });
    drop(runtime);

    managed(cores(0, 1)).block_on(async {
        assert_eq!(rayon_fork_overhead().await, None);
        assert_eq!(bound.scope(rayon_fork_overhead()).await, None);
    });
}

#[test]
fn inherit_walks_from_a_scope_to_the_runtime_to_ambient_rayon() {
    let _turn = turn();
    let cpus = cores(0, 1);
    let owner_thread = thread::current().id();
    // With no runtime entered and no scope, the walk ends in ambient Rayon.
    let ambient = spawn_rayon(place);
    let mut runtime = managed(cpus.clone());
    runtime.block_on(async {
        assert!(!ambient.await.unwrap().name.starts_with("clumsy-pool-"));
        // The entered runtime's domain.
        assert!(spawn_rayon(place).await.unwrap().in_pool_of(&cpus));
        // A scope comes before the runtime.
        let scoped = PoolSelector::Ambient
            .scope(async { spawn_rayon(place).await.unwrap() })
            .await;
        assert!(!scoped.name.starts_with("clumsy-pool-"), "{scoped:?}");
        // A named opt-out needs no scope.
        let named = spawn_rayon_on(&PoolSelector::Ambient, place).await.unwrap();
        assert!(!named.name.starts_with("clumsy-pool-"), "{named:?}");
        // Inline stays on the calling thread, as one share.
        let seen = Arc::new(Mutex::new(Vec::new()));
        let inline = PoolSelector::Inline.scope(async {
            let fork = {
                let seen = seen.clone();
                fork_rayon(1 << 16, 1, move |share, shares| {
                    seen.lock().unwrap().push((share, shares, thread::current().id()));
                })
            };
            // It has run before it is awaited.
            assert_eq!(seen.lock().unwrap().len(), 1);
            fork.await.unwrap();
            spawn_rayon(|| thread::current().id()).await.unwrap()
        });
        assert_eq!(inline.await, owner_thread);
        assert_eq!(*seen.lock().unwrap(), [(0, 1, owner_thread)]);
        // A task spawned under a scope starts again from its runtime's domain.
        let spawned = PoolSelector::Ambient
            .scope(async { spawn(async { spawn_rayon(place).await.unwrap() }).await.unwrap() })
            .await;
        assert!(spawned.in_pool_of(&cpus), "{spawned:?}");
        // A scope of inherit lifts the scope around it.
        let lifted = PoolSelector::Ambient
            .scope(PoolSelector::Inherit.scope(async { spawn_rayon(place).await.unwrap() }))
            .await;
        assert!(lifted.in_pool_of(&cpus), "{lifted:?}");
        // The synchronous scope covers a call, not a future.
        let fork =
            PoolSelector::Inline.sync_scope(|| fork_rayon(8, 1, |share, shares| assert_eq!((share, shares), (0, 1))));
        assert_eq!(fork.await, Ok(()));
    });
}

#[test]
fn a_domain_that_has_ended_runs_nothing() {
    let _turn = turn();
    let runtime = managed(cores(0, 1));
    let domain = runtime.domain().unwrap().clone();
    let bound = PoolSelector::Bound(domain.clone());
    assert!(domain.is_open());
    drop(runtime);
    assert!(!domain.is_open());
    let calls = Arc::new(AtomicUsize::new(0));
    let fork = {
        let calls = calls.clone();
        fork_rayon_on(&bound, 64, 1, move |_, _| {
            calls.fetch_add(1, Ordering::SeqCst);
        })
    };
    let task = {
        let calls = calls.clone();
        spawn_rayon_on(&bound, move || calls.fetch_add(1, Ordering::SeqCst))
    };
    let mut waiter = builder().build().unwrap();
    assert_eq!(waiter.block_on(fork), Err(RayonError::PoolGone));
    assert_eq!(waiter.block_on(task), Err(RayonError::PoolGone));
    assert_eq!(bound.install(|| 1).err(), Some(RayonError::PoolGone));
    // A scope that names the ended domain does not fall through to another pool.
    let scoped = bound.sync_scope(|| spawn_rayon(|| 1));
    assert_eq!(waiter.block_on(scoped), Err(RayonError::PoolGone));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn open_domains_cannot_share_a_core_and_an_ended_one_gives_its_cores_back() {
    let _turn = turn();
    let core = cores(0, 1);
    let first = managed(core.clone());
    let again = builder().cpus(core.clone()).build().err().unwrap();
    assert_eq!(again.kind(), io::ErrorKind::ResourceBusy);
    // One thread of the core is as taken as the whole core.
    let thread_of_core = CpuSet::from_iter(core.iter().take(1));
    let shared = builder().cpus(thread_of_core).build().err().unwrap();
    assert_eq!(shared.kind(), io::ErrorKind::ResourceBusy);
    // Another core is free, where the process has one.
    let other = cores(1, 1);
    if !other.is_empty() {
        let second = managed(other.clone());
        assert!(
            second
                .domain()
                .unwrap()
                .cpus()
                .intersection(first.domain().unwrap().cpus())
                .is_empty()
        );
    }
    drop(first);
    drop(managed(core));
}

#[test]
fn a_runtime_refuses_cpus_and_workers_it_cannot_have() {
    let _turn = turn();
    let topology = Topology::snapshot();
    let core = cores(0, 1);
    let invalid = |builder: clumsy_runtime::RuntimeBuilder| {
        assert_eq!(builder.build().err().unwrap().kind(), io::ErrorKind::InvalidInput);
    };
    invalid(builder().cpus(CpuSet::default()));
    let beyond = topology.online.iter().last().unwrap() + 1;
    invalid(builder().cpus(CpuSet::from_iter([beyond])));
    invalid(builder().cpus(core.clone()).pool_workers(0));
    invalid(builder().cpus(core.clone()).pool_workers(core.len() + 1));
    invalid(builder().pool_workers(1));
    invalid(builder().memory_policy(PagePolicy::Bind));
    invalid(builder().cpus(core.clone()).event_loop_cpu(beyond));
    // Every refusal gave the core back.
    drop(managed(core));
}

/// Whether the kernel lets this process place a block on `node`. A sandbox may deny the
/// calls, and a domain that asks for a placement is then refused when it is built.
fn kernel_places(node: u32) -> bool {
    use clumsy_runtime::pages::{
        Pages,
        page_size,
    };
    match Pages::map(page_size(), 1, PagePolicy::Bind, &[node]) {
        Ok(_) => true,
        Err(denied) => {
            assert_eq!(denied.kind(), std::io::ErrorKind::PermissionDenied, "{denied}");
            false
        }
    }
}

#[test]
fn a_domain_names_its_memory_nodes_and_the_policy_it_asks_of_them() {
    let _turn = turn();
    let topology = Topology::snapshot();
    let core = cores(0, 1);
    let local = topology.memory_nodes_over(&core);
    let plain = managed(core.clone());
    let domain = plain.domain().unwrap().clone();
    assert_eq!(
        (domain.memory_policy(), domain.memory_nodes()),
        (PagePolicy::FirstTouch, &*local)
    );
    drop(plain);
    let named = !local.is_empty()
        && topology
            .allowed_memory_nodes
            .as_ref()
            .is_none_or(|allowed| local.iter().all(|node| allowed.contains(node)));
    let placed = named && kernel_places(local[0]);
    for policy in [PagePolicy::Prefer, PagePolicy::Bind] {
        let built = builder().cpus(core.clone()).memory_policy(policy).build();
        if !named {
            // Nodes it cannot name or may not use: refused when it is made.
            assert!(built.is_err());
            continue;
        }
        if !placed {
            // A placement the kernel denies: refused when it is made, and as a denial.
            assert_eq!(
                built.err().map(|refused| refused.kind()),
                Some(std::io::ErrorKind::PermissionDenied)
            );
            continue;
        }
        let runtime = built.unwrap();
        let placed = runtime.domain().unwrap();
        assert_eq!((placed.memory_policy(), placed.memory_nodes()), (policy, &*local));
        // Every domain is another one, by a number that is never reused.
        assert!(placed.serial() > domain.serial());
    }
}

#[test]
fn a_selector_names_the_domain_its_work_runs_in() {
    let _turn = turn();
    // No runtime, no scope: ambient Rayon, which is no domain.
    assert_eq!(PoolSelector::Inherit.domain(), None);
    let mut home = managed(cores(0, 1));
    let here = home.domain().unwrap().clone();
    let other = (!cores(1, 1).is_empty()).then(|| managed(cores(1, 1)));
    let there = other.as_ref().map(|other| other.domain().unwrap().clone());
    assert_eq!(PoolSelector::Bound(here.clone()).domain(), Some(here.clone()));
    assert_eq!(
        PoolSelector::Bound(here.clone()).sync_scope(|| PoolSelector::Inherit.domain()),
        Some(here.clone())
    );
    home.block_on(async {
        assert_eq!(PoolSelector::Inherit.domain(), Some(here.clone()));
        assert_eq!(PoolSelector::Inline.domain(), None);
        assert_eq!(PoolSelector::Ambient.domain(), None);
        // A scope takes the runtime's place, and a scope of `Inherit` gives it back.
        for selector in [PoolSelector::Inline, PoolSelector::Ambient] {
            assert_eq!(selector.scope(async { PoolSelector::Inherit.domain() }).await, None);
        }
        if let Some(there) = &there {
            let bound = PoolSelector::Bound(there.clone());
            let scoped = bound
                .scope(async {
                    let lifted = PoolSelector::Inherit
                        .scope(async { PoolSelector::Inherit.domain() })
                        .await;
                    (PoolSelector::Inherit.domain(), lifted)
                })
                .await;
            assert_eq!(scoped, (Some(there.clone()), Some(here.clone())));
        }
        // A worker answers for its own pool, whatever its task was sent from.
        let on_worker = spawn_rayon(|| PoolSelector::Inherit.domain()).await.unwrap();
        assert_eq!(on_worker, Some(here.clone()));
    });
    // An ended domain keeps its name while something holds it; its pool is gone.
    drop(home);
    assert_eq!(PoolSelector::Bound(here.clone()).domain(), Some(here.clone()));
    assert!(!here.is_open());
}

#[test]
fn a_dropped_runtime_waits_for_the_pool_it_built() {
    let _turn = turn();
    let runtime = managed(cores(0, 1));
    let bound = PoolSelector::Bound(runtime.domain().unwrap().clone());
    let finished = Arc::new(AtomicBool::new(false));
    let task = {
        let finished = finished.clone();
        spawn_rayon_on(&bound, move || {
            thread::sleep(Duration::from_millis(300));
            finished.store(true, Ordering::SeqCst);
        })
    };
    drop(runtime);
    assert!(
        finished.load(Ordering::SeqCst),
        "the runtime ended while its pool was working"
    );
    drop(task);
}

#[test]
fn the_file_workers_stay_on_the_domains_cpus() {
    let _turn = turn();
    let cpus = cores(0, 1);
    let mut runtime = managed(cpus.clone());
    let helper = runtime.block_on(async { run_blocking(place).await.unwrap() });
    assert!(helper.name.starts_with("clumsy-file-"), "{helper:?}");
    assert_eq!(helper.mask, cpus);
}

#[test]
fn a_pinned_event_loop_in_a_domain_leaves_the_helpers_the_domains_cpus() {
    let _turn = turn();
    let cpus = cores(0, 1);
    let cpu = cpus.iter().last().unwrap();
    let before = CpuSet::of_current_thread().unwrap();
    let mut runtime = builder().cpus(cpus.clone()).event_loop_cpu(cpu).build().unwrap();
    let (event_loop, helper, worker) = runtime.block_on(async {
        (
            place(),
            run_blocking(place).await.unwrap(),
            spawn_rayon(place).await.unwrap(),
        )
    });
    assert_eq!(event_loop.mask, CpuSet::from_iter([cpu]));
    assert_eq!(helper.mask, cpus);
    assert!(worker.in_pool_of(&cpus), "{worker:?}");
    // Outside `block_on` the thread has its own CPUs again.
    assert_eq!(CpuSet::of_current_thread().unwrap(), before);
}

#[test]
fn a_pinned_event_loops_core_gets_no_worker_while_another_core_is_free() {
    let _turn = turn();
    let taken: Vec<CpuSet> = usable_cores().into_iter().take(3).collect();
    let workers = taken.len().saturating_sub(1);
    // One core has no other to move the workers to, and a quota below the
    // workers refuses them.
    if workers == 0 || Topology::snapshot().quota.cpus().is_some_and(|quota| quota < workers) {
        return;
    }
    let cpus = taken.iter().fold(CpuSet::default(), |all, core| all.union(core));
    // Whichever core holds the event loop, the workers are on the others.
    for core in &taken {
        let cpu = core.iter().next().unwrap();
        let mut runtime = builder()
            .cpus(cpus.clone())
            .pool_workers(workers)
            .event_loop_cpu(cpu)
            .build()
            .unwrap();
        let masks = runtime.block_on(async {
            spawn_rayon(|| rayon::broadcast(|_| CpuSet::of_current_thread().unwrap()))
                .await
                .unwrap()
        });
        assert_eq!(masks.len(), workers);
        assert!(
            masks.iter().all(|mask| mask.intersection(core).is_empty()),
            "the event loop is held on CPU {cpu} and the workers are on {masks:?}"
        );
    }
}

#[test]
fn an_idle_pool_has_time_to_end_under_any_deadline() {
    let _turn = turn();
    let core = cores(0, 1);
    // A deadline too short for idle workers to return in would end the process.
    for deadline in [Duration::ZERO, Duration::from_nanos(1)] {
        drop(
            builder()
                .cpus(core.clone())
                .pool_shutdown_deadline(deadline)
                .build()
                .unwrap(),
        );
    }
}

/// Runs only in the child process that the next test starts.
#[test]
fn stuck_pool_child() {
    if std::env::var_os("CLUMSY_TEST_STUCK_POOL").is_none() {
        return;
    }
    let runtime = builder()
        .cpus(cores(0, 1))
        .pool_shutdown_deadline(Duration::from_millis(100))
        .build()
        .unwrap();
    let bound = PoolSelector::Bound(runtime.domain().unwrap().clone());
    let stuck = spawn_rayon_on(&bound, || thread::sleep(Duration::from_secs(120)));
    drop(runtime);
    drop(stuck);
    unreachable!("the runtime ended while its pool was working");
}

#[test]
fn a_pool_still_working_at_the_deadline_ends_the_process() {
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "stuck_pool_child", "--nocapture", "--test-threads=1"])
        .env("CLUMSY_TEST_STUCK_POOL", "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert_eq!(
        child.status.signal(),
        Some(libc::SIGABRT),
        "{:?}: {stderr}",
        child.status
    );
    assert!(stderr.contains("still working"), "{stderr}");
}
