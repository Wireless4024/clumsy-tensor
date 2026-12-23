//! Execution domains: a runtime's CPUs and the pool that works on them.
//!
//! A [`Domain`] is the CPU side of one [`Runtime`](crate::Runtime): the CPUs
//! it may use and one Rayon pool whose workers stay on them. The runtime
//! either builds the pool, pinning one worker to each core, or adopts a
//! caller's pool after reading every worker's mask. Open domains never share
//! a core.
//!
//! The runtime owns the pool. A `Domain` value is a name for it that other
//! threads may hold: once the runtime has ended, a submission bound to the
//! name fails instead of running somewhere else.

use crate::{
    cache_groups::CacheGroups,
    pages::PagePolicy,
    rayon_task::RayonError,
    topology::{
        CpuSet,
        Topology,
    },
};
use std::{
    cell::RefCell,
    io,
    sync::{
        Arc,
        Condvar,
        Mutex,
        MutexGuard,
        OnceLock,
        PoisonError,
        Weak,
        atomic::{
            AtomicU64,
            Ordering,
        },
    },
    thread::JoinHandle,
    time::Duration,
};

/// Every lock here guards plain values that stay valid when a holder unwinds.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// The threads a domain runs, beside how many it can run at once.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ThreadBudget {
    /// How many threads can run at once: the domain's CPUs, or the control
    /// group's quota when that allows fewer. The mask says where threads may
    /// run and the quota how much, and a quota throttles inside a mask. The
    /// quota is the whole process's: every domain in it counts the same
    /// quota, so domains that each fit can pass it together.
    pub capacity: usize,
    /// The workers of the domain's pool.
    pub pool_workers: usize,
    /// The thread that drives the runtime. In a nested session the events
    /// waiter sleeps in its place.
    pub event_loop: usize,
    /// The most file workers the runtime starts.
    pub file_workers: usize,
}

impl ThreadBudget {
    /// Every thread counted.
    pub fn threads(&self) -> usize {
        self.pool_workers + self.event_loop + self.file_workers
    }

    /// Whether all of them can run at once.
    pub fn fits(&self) -> bool {
        self.threads() <= self.capacity
    }
}

fn capacity(topology: &Topology, cpus: &CpuSet) -> usize {
    topology.quota.cpus().map_or(cpus.len(), |quota| quota.min(cpus.len()))
}

fn check_cpus(topology: &Topology, cpus: &CpuSet) -> io::Result<()> {
    if cpus.is_empty() {
        return Err(invalid(String::from("a domain needs at least one CPU")));
    }
    if !cpus.is_subset(&topology.allowed) {
        return Err(invalid(format!(
            "CPUs {cpus} are not all among the CPUs {} this process may use",
            topology.allowed
        )));
    }
    Ok(())
}

fn check_workers(workers: usize, capacity: usize) -> io::Result<()> {
    if workers == 0 {
        return Err(invalid(String::from("a pool needs at least one worker")));
    }
    if workers > capacity {
        return Err(invalid(format!(
            "{workers} pool workers are more than the {capacity} threads the domain can run at once"
        )));
    }
    Ok(())
}

/// The memory nodes local to `cpus`, which a placement must be able to name:
/// known, and all among the nodes the process may allocate from.
fn memory_nodes(topology: &Topology, cpus: &CpuSet, policy: PagePolicy) -> io::Result<Box<[u32]>> {
    let nodes = topology.memory_nodes_over(cpus);
    if policy == PagePolicy::FirstTouch {
        return Ok(nodes);
    }
    if !cfg!(target_os = "linux") {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "placing a domain's memory requires Linux",
        ));
    }
    if nodes.is_empty() {
        // A node the list left out is local to these CPUs and holds nothing.
        let local = |node: &crate::topology::MemoryNode| {
            node.cpus
                .as_ref()
                .is_some_and(|local| !local.intersection(cpus).is_empty())
        };
        let why = if topology.memory_nodes.iter().any(local) {
            format!("no memory node local to CPUs {cpus} has memory")
        } else {
            format!("the system does not say which memory nodes are local to CPUs {cpus}")
        };
        return Err(io::Error::new(io::ErrorKind::Unsupported, why));
    }
    let refused = topology
        .allowed_memory_nodes
        .as_ref()
        .and_then(|allowed| nodes.iter().find(|node| !allowed.contains(node)));
    if let Some(node) = refused {
        return Err(invalid(format!(
            "memory node {node}, local to CPUs {cpus}, is not one this process may allocate from"
        )));
    }
    Ok(nodes)
}

/// Ask the kernel for one page under the domain's policy, so that a system
/// that refuses the policy says so when the domain is made and not at some
/// later allocation. A sandbox can deny the call that a bare kernel takes.
#[cfg(target_os = "linux")]
fn check_placement(policy: PagePolicy, nodes: &[u32]) -> io::Result<()> {
    if policy == PagePolicy::FirstTouch {
        return Ok(());
    }
    crate::pages::Pages::map(1, 1, policy, nodes)
        .map(drop)
        .map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("the system refuses memory policy {policy:?} on memory nodes {nodes:?}: {error}"),
            )
        })
}

#[cfg(not(target_os = "linux"))]
fn check_placement(_: PagePolicy, _: &[u32]) -> io::Result<()> {
    Ok(())
}

/// The domain's part of each core, ordered so that the first `n` of them
/// take from every cache group in proportion to its cores.
fn seats(topology: &Topology, cpus: &CpuSet) -> Vec<CpuSet> {
    let mut seats: Vec<CpuSet> = topology
        .cores
        .iter()
        .map(|core| core.intersection(cpus))
        .filter(|part| !part.is_empty())
        .collect();
    let listed = seats.iter().fold(CpuSet::default(), |all, seat| all.union(seat));
    if seats.iter().map(CpuSet::len).sum::<usize>() == listed.len() {
        // A CPU no core lists is a core of its own.
        seats.extend(
            cpus.iter()
                .filter(|&cpu| !listed.contains(cpu))
                .map(|cpu| CpuSet::from_iter([cpu])),
        );
    } else {
        // Cores that overlap describe no cores.
        seats = cpus.iter().map(|cpu| CpuSet::from_iter([cpu])).collect();
    }
    let groups = CacheGroups::over(topology, cpus);
    let group_of: Vec<usize> = seats
        .iter()
        .map(|seat| seat.iter().next().map_or(0, |cpu| groups.of(cpu)))
        .collect();
    let mut size = vec![0u64; groups.count()];
    let rank: Vec<u64> = group_of
        .iter()
        .map(|&group| {
            size[group] += 1;
            size[group] - 1
        })
        .collect();
    // Seat `rank` of a group of `size` sits at (rank + ½) / size of the way through.
    let mut order: Vec<usize> = (0..seats.len()).collect();
    order.sort_by(|&left, &right| {
        ((2 * rank[left] + 1) * size[group_of[right]])
            .cmp(&((2 * rank[right] + 1) * size[group_of[left]]))
            .then(left.cmp(&right))
    });
    order.into_iter().map(|seat| seats[seat].clone()).collect()
}

/// Where each worker of a pool the runtime builds may run.
#[derive(Debug)]
struct Plan {
    /// The CPUs of worker `i`: the domain's part of one core.
    masks: Box<[CpuSet]>,
    budget: ThreadBudget,
}

impl Plan {
    /// One worker per core by default, fewer when the runtime's other threads
    /// would not fit beside them, and never none. A count that is asked for
    /// is taken as given unless it passes what the domain can run at once.
    ///
    /// The core of `event_loop_cpu`, where the event loop is held, is the
    /// last to get a worker and the other cores keep their order. Fewer
    /// workers than cores therefore leave that core to the event loop.
    fn new(
        topology: &Topology,
        cpus: &CpuSet,
        workers: Option<usize>,
        file_workers: usize,
        event_loop_cpu: Option<usize>,
    ) -> io::Result<Self> {
        check_cpus(topology, cpus)?;
        let mut seats = seats(topology, cpus);
        if let Some(held) = event_loop_cpu.and_then(|cpu| seats.iter().position(|seat| seat.contains(cpu))) {
            seats[held..].rotate_left(1);
        }
        let capacity = capacity(topology, cpus);
        let event_loop = 1;
        let workers = match workers {
            Some(asked) => {
                check_workers(asked, capacity)?;
                asked
            }
            None => seats
                .len()
                .min(capacity.saturating_sub(event_loop + file_workers))
                .max(1),
        };
        Ok(Self {
            // More workers than cores share the cores in turn.
            masks: (0..workers).map(|worker| seats[worker % seats.len()].clone()).collect(),
            budget: ThreadBudget {
                capacity,
                pool_workers: workers,
                event_loop,
                file_workers,
            },
        })
    }
}

/// A pool worker's place: its pool's cache groups, its own when all its CPUs
/// are in one, and the domain it works for.
struct Seat {
    groups: Arc<CacheGroups>,
    home: Option<u16>,
    domain: Weak<Inner>,
}

thread_local! {
    /// Set on the workers of a domain's pool. An adopted pool's workers keep
    /// theirs after the domain closes: their masks, which it describes, stay.
    static SEAT: RefCell<Option<Seat>> = const { RefCell::new(None) };
}

/// The cache groups of the domain pool the calling thread works for.
pub(crate) fn seat_groups() -> Option<Arc<CacheGroups>> {
    SEAT.with(|seat| seat.borrow().as_ref().map(|seat| seat.groups.clone()))
}

/// The cache group the calling pool worker is pinned inside.
pub(crate) fn seat_home() -> Option<usize> {
    SEAT.with(|seat| seat.borrow().as_ref().and_then(|seat| seat.home))
        .map(usize::from)
}

/// The domain whose pool the calling thread works for, while anything still
/// holds that domain.
pub(crate) fn seat_domain() -> Option<Domain> {
    SEAT.with(|seat| seat.borrow().as_ref().and_then(|seat| seat.domain.upgrade()))
        .map(|inner| Domain { inner })
}

/// The cores of every open domain: each claims all CPUs of a core it touches.
static CLAIMED: Mutex<Vec<CpuSet>> = Mutex::new(Vec::new());

struct Claim(CpuSet);

impl Claim {
    fn take(topology: &Topology, cpus: &CpuSet) -> io::Result<Self> {
        let cores = topology
            .cores
            .iter()
            .filter(|core| !core.intersection(cpus).is_empty())
            .fold(cpus.clone(), |all, core| all.union(core));
        let mut claimed = lock(&CLAIMED);
        if let Some(other) = claimed.iter().find(|other| !other.intersection(&cores).is_empty()) {
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                format!("CPUs {cpus} share a core with an open domain that holds CPUs {other}"),
            ));
        }
        claimed.push(cores.clone());
        Ok(Self(cores))
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        let mut claimed = lock(&CLAIMED);
        if let Some(index) = claimed.iter().position(|cores| *cores == self.0) {
            claimed.swap_remove(index);
        }
    }
}

/// Counts a built pool's worker threads out as they return.
#[derive(Default)]
struct Exits {
    running: Mutex<usize>,
    stopped: Condvar,
}

impl Exits {
    fn exit(&self) {
        *lock(&self.running) -= 1;
        self.stopped.notify_all();
    }

    /// Whether every worker returned within `deadline`.
    fn wait(&self, deadline: Duration) -> bool {
        let (running, _) = self
            .stopped
            .wait_timeout_while(lock(&self.running), deadline, |running| *running != 0)
            .unwrap_or_else(PoisonError::into_inner);
        *running == 0
    }
}

struct Exit(Arc<Exits>);

impl Drop for Exit {
    fn drop(&mut self) {
        self.0.exit();
    }
}

/// The least a pool is waited for. Workers with nothing to do still have to
/// wake up and return, and a shorter wait would end the process over a pool
/// that was doing nothing.
const LEAST_WAIT: Duration = Duration::from_secs(1);

/// The workers of a pool the runtime built.
struct Built {
    exits: Arc<Exits>,
    threads: Mutex<Vec<JoinHandle<()>>>,
    deadline: Duration,
}

impl Built {
    /// Wait for every worker to return, for the deadline and never less than
    /// [`LEAST_WAIT`]. Rayon ends its workers once the pool and every job
    /// spawned into it are gone, so this is also the wait for the work. A
    /// worker still running at the end may be writing to memory the pool's
    /// owner is about to free, and nothing can stop it: the process ends.
    fn join(&self) {
        let waited = self.deadline.max(LEAST_WAIT);
        if !self.exits.wait(waited) {
            eprintln!(
                "clumsy-runtime: a domain's pool was still working {waited:?} after it was told to stop; \
                 ending the process, because its workers can touch memory the pool's owner frees"
            );
            std::process::abort();
        }
        for thread in lock(&self.threads).drain(..) {
            let _ = thread.join();
        }
    }
}

struct Open {
    pool: Arc<rayon::ThreadPool>,
    _claim: Claim,
}

/// The next domain's [`Domain::serial`].
static SERIAL: AtomicU64 = AtomicU64::new(1);

struct Inner {
    serial: u64,
    fork_overhead: OnceLock<Duration>,
    cpus: CpuSet,
    budget: ThreadBudget,
    policy: PagePolicy,
    memory_nodes: Box<[u32]>,
    /// `None` once the runtime that owns the domain has ended.
    open: Mutex<Option<Open>>,
    /// `None` for an adopted pool, which is its caller's to end.
    built: Option<Built>,
}

/// The CPUs of one runtime and the pool that works on them.
///
/// Get it from [`Runtime::domain`](crate::Runtime::domain). The value is a
/// cheap handle that any thread may hold and compare; it does not keep the
/// pool alive. After its runtime has ended, [`PoolSelector::Bound`] to it
/// reports [`RayonError::PoolGone`].
///
/// [`PoolSelector::Bound`]: crate::PoolSelector::Bound
#[derive(Clone)]
pub struct Domain {
    inner: Arc<Inner>,
}

impl PartialEq for Domain {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Eq for Domain {}

impl std::fmt::Debug for Domain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Domain")
            .field("serial", &self.inner.serial)
            .field("cpus", &self.inner.cpus)
            .field("budget", &self.inner.budget)
            .field("memory_policy", &self.inner.policy)
            .field("memory_nodes", &self.inner.memory_nodes)
            .field("open", &self.is_open())
            .finish()
    }
}

impl Domain {
    /// The CPUs the domain's threads may run on.
    pub fn cpus(&self) -> &CpuSet {
        &self.inner.cpus
    }

    /// The threads the domain's runtime runs and how many can run at once.
    pub fn budget(&self) -> ThreadBudget {
        self.inner.budget
    }

    /// A number no other domain of this process has or had, and never zero:
    /// a key for what is kept per domain, which does not hold the domain.
    pub fn serial(&self) -> u64 {
        self.inner.serial
    }

    pub(crate) fn fork_overhead(&self) -> &OnceLock<Duration> {
        &self.inner.fork_overhead
    }

    /// Where the domain asks the kernel to put the pages of its blocks.
    pub fn memory_policy(&self) -> PagePolicy {
        self.inner.policy
    }

    /// The memory nodes local to the domain's CPUs that have memory, in node
    /// order: the nodes its [policy](Self::memory_policy) names. Empty when
    /// the system does not say which nodes are local or none of them has
    /// memory, which only a domain that asks for no placement can be.
    pub fn memory_nodes(&self) -> &[u32] {
        &self.inner.memory_nodes
    }

    /// Whether the runtime that owns the domain is still there.
    pub fn is_open(&self) -> bool {
        lock(&self.inner.open).is_some()
    }

    pub(crate) fn pool(&self) -> Result<Arc<rayon::ThreadPool>, RayonError> {
        lock(&self.inner.open)
            .as_ref()
            .map(|open| open.pool.clone())
            .ok_or(RayonError::PoolGone)
    }

    /// Build a pool over `cpus`: `workers` of them, or one per core, each
    /// pinned to the domain's part of one core and checked there. The core
    /// of `event_loop_cpu` is the last to get one.
    pub(crate) fn build(
        topology: &Topology,
        cpus: CpuSet,
        workers: Option<usize>,
        file_workers: usize,
        event_loop_cpu: Option<usize>,
        deadline: Duration,
        policy: PagePolicy,
    ) -> io::Result<Self> {
        let plan = Plan::new(topology, &cpus, workers, file_workers, event_loop_cpu)?;
        let memory_nodes = memory_nodes(topology, &cpus, policy)?;
        check_placement(policy, &memory_nodes)?;
        let claim = Claim::take(topology, &cpus)?;
        let (groups, homes) = CacheGroups::of_workers(topology, &plan.masks);
        let groups = Arc::new(groups);
        let exits = Arc::new(Exits::default());
        let mut threads = Vec::with_capacity(plan.masks.len());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(plan.masks.len())
            .thread_name(|index| format!("clumsy-pool-{index}"))
            .spawn_handler(|thread| {
                let index = thread.index();
                let mask = plan.masks[index].clone();
                let seat = Seat {
                    groups: groups.clone(),
                    home: homes[index],
                    domain: Weak::new(),
                };
                let mut builder = std::thread::Builder::new();
                if let Some(name) = thread.name() {
                    builder = builder.name(name.to_owned());
                }
                if let Some(size) = thread.stack_size() {
                    builder = builder.stack_size(size);
                }
                *lock(&exits.running) += 1;
                let exit = Exit(exits.clone());
                threads.push(builder.spawn(move || {
                    let _exit = exit;
                    // A worker that could not be pinned fails the check below.
                    let _ = mask.pin_current_thread();
                    SEAT.with(|slot| *slot.borrow_mut() = Some(seat));
                    thread.run();
                })?);
                Ok(())
            })
            .build();
        let built = Built {
            exits,
            threads: Mutex::new(threads),
            deadline,
        };
        let pool = match pool {
            Ok(pool) => pool,
            Err(error) => {
                // Rayon has told the workers it did start to end.
                built.join();
                return Err(io::Error::other(error));
            }
        };
        let seen = pool.broadcast(|context| (context.index(), CpuSet::of_current_thread()));
        let wrong = seen.into_iter().find_map(|(index, seen)| match seen {
            Ok(seen) if seen == plan.masks[index] => None,
            Ok(seen) => Some(io::Error::other(format!(
                "pool worker {index} runs on CPUs {seen}, not on {}",
                plan.masks[index]
            ))),
            Err(error) => Some(io::Error::new(
                error.kind(),
                format!("cannot read the CPUs of pool worker {index}: {error}"),
            )),
        });
        if let Some(wrong) = wrong {
            drop(pool);
            built.join();
            return Err(wrong);
        }
        Ok(Self {
            inner: Arc::new_cyclic(|inner| {
                pool.broadcast(|_| {
                    SEAT.with(|slot| {
                        if let Some(seat) = slot.borrow_mut().as_mut() {
                            seat.domain = inner.clone();
                        }
                    });
                });
                Inner {
                    serial: SERIAL.fetch_add(1, Ordering::Relaxed),
                    fork_overhead: OnceLock::new(),
                    cpus,
                    budget: plan.budget,
                    policy,
                    memory_nodes,
                    open: Mutex::new(Some(Open {
                        pool: Arc::new(pool),
                        _claim: claim,
                    })),
                    built: Some(built),
                }
            }),
        })
    }

    /// Take a caller's pool as the domain's once every worker's mask is read
    /// and found inside `cpus`. Without `cpus` the domain is the CPUs the
    /// workers may run on. How many workers it has stays the caller's
    /// choice: the budget records the count and refuses none.
    pub(crate) fn adopt(
        topology: &Topology,
        pool: Arc<rayon::ThreadPool>,
        cpus: Option<CpuSet>,
        file_workers: usize,
        policy: PagePolicy,
    ) -> io::Result<Self> {
        let mut masks = vec![CpuSet::default(); pool.current_num_threads()];
        for (index, seen) in pool.broadcast(|context| (context.index(), CpuSet::of_current_thread())) {
            masks[index] = match seen {
                Ok(mask) => mask,
                // Where there is no mask to read, a thread may run on any CPU
                // the process has.
                Err(error) if error.kind() == io::ErrorKind::Unsupported => topology.allowed.clone(),
                Err(error) => {
                    return Err(io::Error::new(
                        error.kind(),
                        format!("cannot read the CPUs of pool worker {index}: {error}"),
                    ));
                }
            };
        }
        let cpus = cpus.unwrap_or_else(|| masks.iter().fold(CpuSet::default(), |all, mask| all.union(mask)));
        check_cpus(topology, &cpus)?;
        if let Some((index, mask)) = masks.iter().enumerate().find(|(_, mask)| !mask.is_subset(&cpus)) {
            return Err(invalid(format!(
                "pool worker {index} may run on CPUs {mask}, which are not all among the domain's CPUs {cpus}"
            )));
        }
        let capacity = capacity(topology, &cpus);
        let memory_nodes = memory_nodes(topology, &cpus, policy)?;
        check_placement(policy, &memory_nodes)?;
        let claim = Claim::take(topology, &cpus)?;
        let (groups, homes) = CacheGroups::of_workers(topology, &masks);
        let groups = Arc::new(groups);
        Ok(Self {
            inner: Arc::new_cyclic(|inner| {
                pool.broadcast(|context| {
                    let seat = Seat {
                        groups: groups.clone(),
                        home: homes[context.index()],
                        domain: inner.clone(),
                    };
                    SEAT.with(|slot| *slot.borrow_mut() = Some(seat));
                });
                Inner {
                    serial: SERIAL.fetch_add(1, Ordering::Relaxed),
                    fork_overhead: OnceLock::new(),
                    cpus,
                    budget: ThreadBudget {
                        capacity,
                        pool_workers: masks.len(),
                        event_loop: 1,
                        file_workers,
                    },
                    policy,
                    memory_nodes,
                    open: Mutex::new(Some(Open { pool, _claim: claim })),
                    built: None,
                }
            }),
        })
    }

    /// End the domain: later submissions bound to it fail, a pool the runtime
    /// built is waited for, and the cores are free for another domain.
    pub(crate) fn close(&self) {
        let Some(open) = lock(&self.inner.open).take() else {
            return;
        };
        let Open { pool, _claim: claim } = open;
        drop(pool);
        if let Some(built) = &self.inner.built {
            built.join();
        }
        drop(claim);
    }
}

/// Open domains claim cores for the whole process, so tests that open one
/// take turns.
#[cfg(test)]
pub(crate) fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    lock(&SERIAL)
}

#[cfg(test)]
mod tests;
