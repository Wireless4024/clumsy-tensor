//! The machine and this process's share of it, as plain data.
//!
//! A [`Topology`] lists the CPUs, the cores, caches and memory nodes they
//! share, where devices attach, and what the process may use: its CPU mask,
//! its memory nodes and its CPU quota. It holds no handle, so a value read on
//! one machine can be compared, stored or built by hand for a machine that is
//! not there. Nothing here changes a thread's affinity.
//!
//! "Unknown" is an answer of its own. A device that names no memory node has
//! `None`, not node 0, and a system that does not describe its caches has no
//! cache groups.
//!
//! ```
//! use clumsy_runtime::topology::Topology;
//!
//! let topology = Topology::snapshot();
//! assert!(topology.allowed.is_subset(&topology.online));
//! // Every cache group this process can use at all.
//! for group in topology.cache_groups.iter() {
//!     let usable = group.intersection(&topology.allowed);
//!     println!("{group}: {} of {} CPUs allowed", usable.len(), group.len());
//! }
//! ```

use std::sync::OnceLock;

/// CPU numbers past this are refused: no kernel hands them out, and a
/// malformed list must not size a table.
const MAX_CPUS: usize = 1 << 16;

/// A set of CPU numbers.
///
/// It prints and parses as the kernel writes CPU lists, such as `0-7,16-23`.
#[derive(Clone, Default, Eq, Hash, PartialEq)]
pub struct CpuSet {
    /// Bit `n % 64` of word `n / 64` is CPU `n`. The last word is nonzero, so
    /// equal sets compare equal.
    words: Box<[u64]>,
}

impl CpuSet {
    /// The CPUs of a kernel list such as `0-7,16-23`. An empty list is the
    /// empty set; `None` when the list does not parse or names a CPU no
    /// kernel hands out.
    pub fn from_list(list: &str) -> Option<Self> {
        Some(index_list(list)?.into_iter().collect())
    }

    pub fn contains(&self, cpu: usize) -> bool {
        self.words.get(cpu / 64).is_some_and(|word| word >> (cpu % 64) & 1 == 1)
    }

    pub fn len(&self) -> usize {
        self.words.iter().map(|word| word.count_ones() as usize).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// The CPUs in ascending order.
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(index, &word)| {
            let mut rest = word;
            std::iter::from_fn(move || {
                (rest != 0).then(|| {
                    let bit = rest.trailing_zeros() as usize;
                    rest &= rest - 1;
                    index * 64 + bit
                })
            })
        })
    }

    /// The CPUs in both sets.
    pub fn intersection(&self, other: &Self) -> Self {
        Self::trimmed(
            self.words
                .iter()
                .zip(&other.words)
                .map(|(left, right)| left & right)
                .collect(),
        )
    }

    /// Whether `other` holds every CPU of this set.
    pub fn is_subset(&self, other: &Self) -> bool {
        self.words
            .iter()
            .enumerate()
            .all(|(index, word)| word & !other.words.get(index).copied().unwrap_or(0) == 0)
    }

    /// The CPUs the calling thread may run on.
    #[cfg(target_os = "linux")]
    pub fn of_current_thread() -> std::io::Result<Self> {
        affinity(0)
    }

    fn trimmed(mut words: Vec<u64>) -> Self {
        while words.last() == Some(&0) {
            words.pop();
        }
        Self { words: words.into() }
    }
}

impl FromIterator<usize> for CpuSet {
    /// # Panics
    /// On a CPU number no kernel hands out.
    fn from_iter<I: IntoIterator<Item = usize>>(cpus: I) -> Self {
        let mut words = Vec::new();
        for cpu in cpus {
            assert!(cpu < MAX_CPUS, "CPU {cpu} is past any kernel's numbering");
            if words.len() <= cpu / 64 {
                words.resize(cpu / 64 + 1, 0u64);
            }
            words[cpu / 64] |= 1 << (cpu % 64);
        }
        Self::trimmed(words)
    }
}

impl std::fmt::Display for CpuSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut cpus = self.iter().peekable();
        let mut first = true;
        while let Some(start) = cpus.next() {
            let mut end = start;
            while cpus.next_if_eq(&(end + 1)).is_some() {
                end += 1;
            }
            if !std::mem::take(&mut first) {
                f.write_str(",")?;
            }
            if end == start {
                write!(f, "{start}")?;
            } else {
                write!(f, "{start}-{end}")?;
            }
        }
        Ok(())
    }
}

impl std::fmt::Debug for CpuSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CpuSet({self})")
    }
}

/// The numbers of a kernel list such as `0-7,16-23`, in the order written.
fn index_list(list: &str) -> Option<Vec<usize>> {
    let list = list.trim();
    let mut numbers = Vec::new();
    if list.is_empty() {
        return Some(numbers);
    }
    for part in list.split(',') {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        let (first, last) = (first.parse::<usize>().ok()?, last.parse::<usize>().ok()?);
        if first > last || last >= MAX_CPUS {
            return None;
        }
        numbers.extend(first..=last);
    }
    Some(numbers)
}

/// The affinity mask of thread `tid`; 0 is the calling thread.
#[cfg(target_os = "linux")]
fn affinity(tid: libc::pid_t) -> std::io::Result<CpuSet> {
    // The kernel refuses a buffer smaller than its own mask, so grow until it fits.
    let mut words = vec![0u64; 16];
    loop {
        // SAFETY: the buffer holds `size_of_val` writable bytes, aligned for the
        // kernel's unsigned longs, and the call writes no more than that.
        let result = unsafe { libc::sched_getaffinity(tid, size_of_val(words.as_slice()), words.as_mut_ptr().cast()) };
        if result == 0 {
            return Ok(CpuSet::trimmed(words));
        }
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::EINVAL) || words.len() * 64 >= MAX_CPUS {
            return Err(error);
        }
        words = vec![0u64; words.len() * 2];
    }
}

/// How much CPU time the process's control group allows.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CpuQuota {
    /// The system did not say.
    #[default]
    Unknown,
    /// No limit below the CPUs themselves.
    Unlimited,
    /// `quota_us` of CPU time in every `period_us` of wall time, summed over
    /// all threads. It throttles inside the CPU mask, whatever the mask's size.
    Limited { quota_us: u64, period_us: u64 },
}

impl CpuQuota {
    /// The CPUs' worth of time the quota allows, rounded up and at least one;
    /// `None` without a limit.
    pub fn cpus(&self) -> Option<usize> {
        match *self {
            Self::Limited { quota_us, period_us } if period_us != 0 => Some(
                usize::try_from(quota_us.div_ceil(period_us))
                    .unwrap_or(usize::MAX)
                    .max(1),
            ),
            _ => None,
        }
    }

    /// The contents of a `cpu.max` file: `max 100000` or `200000 100000`.
    #[cfg(any(target_os = "linux", test))]
    fn parse(text: &str) -> Option<Self> {
        let mut fields = text.split_ascii_whitespace();
        let (quota, period) = (fields.next()?, fields.next()?.parse::<u64>().ok()?);
        if quota == "max" {
            return Some(Self::Unlimited);
        }
        Some(Self::Limited {
            quota_us: quota.parse().ok()?,
            period_us: period,
        })
    }

    /// The tighter of two limits that both apply.
    #[cfg(any(target_os = "linux", test))]
    fn tighter(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unknown, known) | (known, Self::Unknown) => known,
            (Self::Unlimited, limit) | (limit, Self::Unlimited) => limit,
            (
                Self::Limited { quota_us, period_us },
                Self::Limited {
                    quota_us: other_quota,
                    period_us: other_period,
                },
            ) => {
                // Compare the two ratios without dividing.
                if u128::from(quota_us) * u128::from(other_period) <= u128::from(other_quota) * u128::from(period_us) {
                    self
                } else {
                    other
                }
            }
        }
    }
}

/// One memory node: a range of memory with its own distance to every other.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MemoryNode {
    pub id: u32,
    /// The CPUs local to the node. A node can have none.
    pub cpus: CpuSet,
    /// The node's memory, when the system says.
    pub bytes: Option<u64>,
    /// The system's relative distance to each node, in node order; 10 is local.
    pub distances: Box<[u32]>,
}

/// Where one device attaches to the machine.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Attachment {
    /// The device's bus address, such as `0000:01:00.0`.
    pub device: Box<str>,
    /// The memory node the device is nearest to; `None` when the system does
    /// not say, which is not node 0.
    pub memory_node: Option<u32>,
    /// The CPUs the system calls local to the device.
    pub local_cpus: Option<CpuSet>,
}

/// What the machine allows one process: the inputs of a [`Topology`] that no
/// other process shares.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Process {
    /// The CPUs the process may run on.
    pub allowed: CpuSet,
    /// The memory nodes it may allocate from, when the system says.
    pub allowed_memory_nodes: Option<Box<[u32]>>,
    pub quota: CpuQuota,
}

impl Process {
    /// The calling process.
    ///
    /// The CPU mask is the main thread's, so the answer does not depend on
    /// which thread asks, and a mask the main thread has narrowed for itself
    /// is taken for the whole process's.
    #[cfg(target_os = "linux")]
    pub fn current() -> Self {
        // SAFETY: the call takes no argument and reads the caller's process ID.
        let main = unsafe { libc::getpid() };
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        Self {
            allowed: affinity(main).unwrap_or_default(),
            allowed_memory_nodes: allowed_memory_nodes(&status),
            quota: cgroup_quota(),
        }
    }
}

/// The `Mems_allowed_list` line of a `/proc/<pid>/status` text.
#[cfg(any(target_os = "linux", test))]
fn allowed_memory_nodes(status: &str) -> Option<Box<[u32]>> {
    let list = status
        .lines()
        .find_map(|line| line.strip_prefix("Mems_allowed_list:"))?;
    index_list(list)?
        .into_iter()
        .map(|node| u32::try_from(node).ok())
        .collect()
}

/// The tightest `cpu.max` from the process's control group up to the root of
/// the unified hierarchy.
#[cfg(target_os = "linux")]
fn cgroup_quota() -> CpuQuota {
    let root = std::path::Path::new("/sys/fs/cgroup");
    let Ok(groups) = std::fs::read_to_string("/proc/self/cgroup") else {
        return CpuQuota::Unknown;
    };
    let Some(path) = groups.lines().find_map(|line| line.strip_prefix("0::")) else {
        return CpuQuota::Unknown;
    };
    let mut quota = CpuQuota::Unknown;
    for group in root.join(path.trim_start_matches('/')).ancestors() {
        if let Ok(text) = std::fs::read_to_string(group.join("cpu.max")) {
            quota = quota.tighter(CpuQuota::parse(&text).unwrap_or_default());
        }
        if group == root {
            break;
        }
    }
    quota
}

/// The machine and one process's share of it.
///
/// Every field is plain data and may be filled by hand. Readers treat a value
/// that contradicts itself as a machine that did not describe the part in
/// question; they never trust one list to bound another.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Topology {
    /// The CPUs the machine is running.
    pub online: CpuSet,
    /// The CPUs the process may use: the mask, as opposed to [`Self::quota`].
    pub allowed: CpuSet,
    /// The hardware threads of each core, among the online CPUs, ordered by
    /// their lowest CPU.
    pub cores: Box<[CpuSet]>,
    /// The CPUs that share each last-level cache, among the online CPUs,
    /// ordered by their lowest CPU. Empty when the system does not describe
    /// its caches.
    pub cache_groups: Box<[CpuSet]>,
    /// The memory nodes, in node order. Two cache groups can share one node,
    /// and a node can have no CPU.
    pub memory_nodes: Box<[MemoryNode]>,
    /// The memory nodes the process may allocate from, when the system says.
    pub allowed_memory_nodes: Option<Box<[u32]>>,
    /// How much CPU time the process may use inside its mask.
    pub quota: CpuQuota,
    /// Where devices attach, ordered by address.
    pub attachments: Box<[Attachment]>,
}

impl Topology {
    /// The calling process's topology, read once on the first call.
    ///
    /// Take it before the main thread narrows its own affinity: the snapshot
    /// records the main thread's mask as the process's, and a later call
    /// returns the same value.
    pub fn snapshot() -> &'static Self {
        static SNAPSHOT: OnceLock<Topology> = OnceLock::new();
        SNAPSHOT.get_or_init(Self::read)
    }

    #[cfg(target_os = "linux")]
    fn read() -> Self {
        Self::read_from(std::path::Path::new("/sys"), Process::current())
    }

    /// Where the system describes nothing, every CPU the standard library
    /// counts is online and allowed and nothing else is known.
    #[cfg(not(target_os = "linux"))]
    fn read() -> Self {
        let cpus: CpuSet = (0..std::thread::available_parallelism().map_or(1, usize::from)).collect();
        Self {
            online: cpus.clone(),
            allowed: cpus,
            ..Self::default()
        }
    }

    /// Read the machine from a tree laid out as `/sys`, for `process`.
    ///
    /// A part the tree does not hold, or holds malformed, is left empty or
    /// unknown; the rest is still read.
    #[cfg(target_os = "linux")]
    pub fn read_from(sys: &std::path::Path, process: Process) -> Self {
        let cpus = sys.join("devices/system/cpu");
        let text = |path: std::path::PathBuf| std::fs::read_to_string(path).ok();
        let online = text(cpus.join("online"))
            .and_then(|list| CpuSet::from_list(&list))
            .filter(|online| !online.is_empty())
            .unwrap_or_else(|| process.allowed.clone());
        // A core without a sibling list is a core of one thread.
        let cores = partition(&online, |cpu| {
            Some(
                text(cpus.join(format!("cpu{cpu}/topology/thread_siblings_list")))
                    .and_then(|list| CpuSet::from_list(&list))
                    .filter(|siblings| siblings.contains(cpu))
                    .unwrap_or_else(|| [cpu].into_iter().collect()),
            )
        })
        .unwrap_or_default();
        let cache_groups = partition(&online, |cpu| {
            // The last-level cache is the entry with the highest level.
            let cache = cpus.join(format!("cpu{cpu}/cache"));
            let mut last: Option<(u32, String)> = None;
            for index in 0.. {
                let entry = cache.join(format!("index{index}"));
                let Some(level) = text(entry.join("level")) else {
                    break;
                };
                let level = level.trim().parse::<u32>().ok()?;
                if last.as_ref().is_none_or(|(known, _)| level > *known) {
                    last = Some((level, text(entry.join("shared_cpu_list"))?));
                }
            }
            CpuSet::from_list(&last?.1)
        })
        .unwrap_or_default();
        Self {
            online,
            allowed: process.allowed,
            cores,
            cache_groups,
            memory_nodes: memory_nodes(&sys.join("devices/system/node")),
            allowed_memory_nodes: process.allowed_memory_nodes,
            quota: process.quota,
            attachments: attachments(&sys.join("bus/pci/devices")),
        }
    }
}

/// Split `cpus` into the sets `shared` names, asking once per set, for the
/// lowest CPU no earlier set held. `None` when a set is missing or leaves out
/// the CPU it was read for: the system then does not describe this grouping.
#[cfg(target_os = "linux")]
fn partition(cpus: &CpuSet, mut shared: impl FnMut(usize) -> Option<CpuSet>) -> Option<Box<[CpuSet]>> {
    let mut sets: Vec<CpuSet> = Vec::new();
    for cpu in cpus.iter() {
        if sets.iter().any(|set| set.contains(cpu)) {
            continue;
        }
        let set = shared(cpu)?.intersection(cpus);
        if !set.contains(cpu) {
            return None;
        }
        sets.push(set);
    }
    Some(sets.into())
}

/// The memory nodes of a tree laid out as `/sys/devices/system/node`.
#[cfg(target_os = "linux")]
fn memory_nodes(nodes: &std::path::Path) -> Box<[MemoryNode]> {
    let Ok(entries) = std::fs::read_dir(nodes) else {
        return Box::default();
    };
    let mut found: Vec<MemoryNode> = entries
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let id = entry.file_name().to_str()?.strip_prefix("node")?.parse::<u32>().ok()?;
            let text = |name: &str| std::fs::read_to_string(entry.path().join(name)).ok();
            Some(MemoryNode {
                id,
                cpus: text("cpulist")
                    .and_then(|list| CpuSet::from_list(&list))
                    .unwrap_or_default(),
                // `Node 0 MemTotal:       65636620 kB`
                bytes: text("meminfo").and_then(|info| {
                    let line = info.lines().find(|line| line.contains("MemTotal:"))?;
                    let kib = line.split_ascii_whitespace().rev().nth(1)?.parse::<u64>().ok()?;
                    kib.checked_mul(1024)
                }),
                distances: text("distance")
                    .map(|line| {
                        line.split_ascii_whitespace()
                            .map_while(|field| field.parse().ok())
                            .collect()
                    })
                    .unwrap_or_default(),
            })
        })
        .collect();
    found.sort_unstable_by_key(|node| node.id);
    found.into()
}

/// The devices of a tree laid out as `/sys/bus/pci/devices`.
#[cfg(target_os = "linux")]
fn attachments(devices: &std::path::Path) -> Box<[Attachment]> {
    let Ok(entries) = std::fs::read_dir(devices) else {
        return Box::default();
    };
    let mut found: Vec<Attachment> = entries
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let text = |name: &str| std::fs::read_to_string(entry.path().join(name)).ok();
            Some(Attachment {
                device: entry.file_name().to_str()?.into(),
                // The kernel writes -1 for a device that names no node.
                memory_node: text("numa_node").and_then(|node| u32::try_from(node.trim().parse::<i64>().ok()?).ok()),
                local_cpus: text("local_cpulist").and_then(|list| CpuSet::from_list(&list)),
            })
        })
        .collect();
    found.sort_unstable_by(|left, right| left.device.cmp(&right.device));
    found.into()
}

#[cfg(test)]
mod tests;
