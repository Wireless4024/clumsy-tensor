//! Cache groups: the CPUs that share a last-level cache.
//!
//! A fork hands the shares of a launch out by group, so the workers of one
//! cache are offered the same part of the work in every launch. Data that
//! still sits in that cache, and pages first written from it under the
//! default memory policy, are then met where they are. A part larger than the
//! cache, pages an allocator hands back from an earlier launch and another
//! memory policy get no such help.
//!
//! A table belongs to one pool. A worker pinned inside one group has that
//! group for good, so its claims are exact. A worker that may run in several
//! asks where it is running now, which is a preference: the scheduler can
//! move it before the share's first write.

use crate::topology::{
    CpuSet,
    Topology,
};
use std::sync::{
    OnceLock,
    atomic::{
        AtomicU64,
        Ordering,
    },
};

/// The CPUs of one pool grouped by the last-level cache they share.
pub(crate) struct CacheGroups {
    /// The group of each CPU number. A CPU past the end is in group 0.
    of_cpu: Box<[u16]>,
    /// The weight of the groups before each group, then the total: group `g`
    /// weighs `before[g + 1] - before[g]`. The weight is the group's CPUs, or
    /// its workers when every worker of the pool stays in one group.
    before: Box<[u32]>,
}

impl CacheGroups {
    /// The groups of ambient Rayon, built once per process from the CPUs the
    /// first worker to ask may run on. Rayon's workers inherit one mask from
    /// the thread that built their pool, so that worker speaks for the pool.
    pub(crate) fn ambient() -> &'static Self {
        static AMBIENT: OnceLock<CacheGroups> = OnceLock::new();
        AMBIENT.get_or_init(|| {
            let topology = Topology::snapshot();
            let cpus = CpuSet::of_current_thread().unwrap_or_else(|_| topology.allowed.clone());
            Self::over(topology, &cpus)
        })
    }

    /// The groups of `cpus`: each cache group of `topology` that holds any
    /// of them, in the topology's order, with only those CPUs. A cache none
    /// of them is in is no group, so it owns no share of a launch.
    ///
    /// The CPUs are one group when the topology does not place every one of
    /// them in exactly one cache group.
    pub(crate) fn over(topology: &Topology, cpus: &CpuSet) -> Self {
        const UNSET: u16 = u16::MAX;
        let mut of_cpu = vec![UNSET; cpus.iter().last().map_or(0, |last| last + 1)];
        let mut before = vec![0u32];
        let mut placed = 0;
        for cache in &topology.cache_groups {
            let members = cache.intersection(cpus);
            if members.is_empty() {
                continue;
            }
            let Some(group) = u16::try_from(before.len() - 1).ok().filter(|&group| group != UNSET) else {
                return Self::one();
            };
            for cpu in members.iter() {
                // Two caches that claim one CPU describe no partition.
                if std::mem::replace(&mut of_cpu[cpu], group) != UNSET {
                    return Self::one();
                }
            }
            placed += members.len();
            before.push(placed as u32);
        }
        if placed != cpus.len() || placed == 0 {
            return Self::one();
        }
        // A CPU number between members belongs to no cache here.
        for slot in &mut of_cpu {
            if *slot == UNSET {
                *slot = 0;
            }
        }
        Self {
            of_cpu: of_cpu.into(),
            before: before.into(),
        }
    }

    /// The groups of a pool whose worker `i` may run on `masks[i]`, and each
    /// worker's group when all its CPUs are in one.
    ///
    /// When every worker has such a group the groups weigh by their workers,
    /// so each worker's group owns its part of a launch. Otherwise they weigh
    /// by their CPUs and a worker without a group asks where it runs.
    pub(crate) fn of_workers(topology: &Topology, masks: &[CpuSet]) -> (Self, Box<[Option<u16>]>) {
        let cpus = masks.iter().fold(CpuSet::default(), |all, mask| all.union(mask));
        let mut groups = Self::over(topology, &cpus);
        let homes: Box<[Option<u16>]> = masks
            .iter()
            .map(|mask| {
                let mut of_mask = mask.iter().map(|cpu| groups.of_cpu.get(cpu).copied());
                let first = of_mask.next()??;
                of_mask.all(|group| group == Some(first)).then_some(first)
            })
            .collect();
        if groups.count() > 1 && homes.iter().all(Option::is_some) {
            let mut workers = vec![0u32; groups.count()];
            for home in homes.iter().flatten() {
                workers[usize::from(*home)] += 1;
            }
            let mut total = 0;
            groups.before = std::iter::once(0)
                .chain(workers.into_iter().map(|count| {
                    total += count;
                    total
                }))
                .collect();
        }
        (groups, homes)
    }

    fn one() -> Self {
        Self {
            of_cpu: Box::default(),
            before: Box::new([0, 1]),
        }
    }

    pub(crate) fn count(&self) -> usize {
        self.before.len() - 1
    }

    /// The group of the CPU the calling thread is running on now. The thread
    /// may move at any time; the answer is a preference, not a guarantee.
    pub(crate) fn here(&self) -> usize {
        self.of(current_cpu())
    }

    pub(crate) fn of(&self, cpu: usize) -> usize {
        self.of_cpu.get(cpu).map_or(0, |&group| usize::from(group))
    }

    /// The first of the consecutive shares `group` owns in a launch of
    /// `shares`: each group's part is in proportion to its weight. Group
    /// `count()` ends the last part.
    fn first_share(&self, group: usize, shares: u32) -> u32 {
        let total = u64::from(self.before[self.count()]);
        (u64::from(shares) * u64::from(self.before[group]) / total) as u32
    }
}

/// The CPU the calling thread is running on now; 0 where the system does not say.
fn current_cpu() -> usize {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: the call takes no argument and reads only the caller's CPU number.
        usize::try_from(unsafe { libc::sched_getcpu() }).unwrap_or(0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Hands each share of one launch to exactly one caller: a share of the
/// caller's group while one is left, then one of the next group that has
/// any. Shares `0..shares` are split among the groups in order, so a group's
/// shares are neighbours in the work.
///
/// A group's own callers take its part from the front and callers of other
/// groups take it from the back. With two groups the shares each group's
/// callers end up with then depend only on how many callers each has, not on
/// who asked first. With more, a borrower can take a share whose own group's
/// callers arrive later, so borrowed shares can differ from launch to launch.
pub(crate) struct Claims<'a> {
    groups: &'a CacheGroups,
    shares: u32,
    /// Per group, the shares taken from the front of its part in the high
    /// half and those taken from the back in the low half.
    claimed: Box<[AtomicU64]>,
}

impl<'a> Claims<'a> {
    pub(crate) fn new(groups: &'a CacheGroups, shares: u32) -> Self {
        Self {
            groups,
            shares,
            claimed: (0..groups.count()).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// A share no other call returns, for a caller running in group `home`.
    ///
    /// # Panics
    /// On a call after `shares` calls have each returned a share.
    pub(crate) fn take(&self, home: usize) -> u32 {
        const FRONT: u64 = 1 << 32;
        let count = self.claimed.len();
        for step in 0..count {
            let group = (home + step) % count;
            let own = step == 0;
            let first = self.groups.first_share(group, self.shares);
            let size = self.groups.first_share(group + 1, self.shares) - first;
            // Front and back together never pass the part, so neither half carries.
            let claim = self.claimed[group].try_update(Ordering::Relaxed, Ordering::Relaxed, |taken| {
                ((taken >> 32) as u32 + taken as u32 != size).then_some(taken + if own { FRONT } else { 1 })
            });
            if let Ok(taken) = claim {
                return if own {
                    first + (taken >> 32) as u32
                } else {
                    first + size - 1 - taken as u32
                };
            }
        }
        unreachable!("every share of the launch is claimed")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A machine whose CPUs are the union of `groups`, one cache each, all allowed.
    fn caches(groups: &[&str]) -> Topology {
        let cache_groups: Box<[CpuSet]> = groups.iter().map(|list| CpuSet::from_list(list).unwrap()).collect();
        let online: CpuSet = cache_groups.iter().flat_map(CpuSet::iter).collect();
        Topology {
            online: online.clone(),
            allowed: online,
            cache_groups,
            ..Topology::default()
        }
    }

    fn whole(topology: &Topology) -> CacheGroups {
        CacheGroups::over(topology, &topology.online)
    }

    /// Two caches of sixteen CPUs, numbered as two-thread cores are: CPU `n`
    /// and `n + 16` share a core.
    fn two_by_sixteen() -> CacheGroups {
        whole(&caches(&["0-7,16-23", "8-15,24-31"]))
    }

    #[test]
    fn cpus_group_by_the_cache_they_share() {
        let groups = two_by_sixteen();
        assert_eq!(groups.count(), 2);
        assert_eq!(&*groups.before, [0, 16, 32]);
        for cpu in 0..32 {
            assert_eq!(groups.of(cpu), usize::from(cpu % 16 >= 8), "cpu {cpu}");
        }
        // A CPU the table does not know.
        assert_eq!(groups.of(4096), 0);
    }

    #[test]
    fn offline_cpus_and_uneven_caches_keep_their_proportions() {
        // CPUs 4 to 7 are offline; the second cache serves three times the first.
        let groups = whole(&caches(&["0-3", "8-19"]));
        assert_eq!(&*groups.before, [0, 4, 16]);
        assert_eq!((groups.of(2), groups.of(5), groups.of(19)), (0, 0, 1));
        assert_eq!([0, 1, 2].map(|group| groups.first_share(group, 64)), [0, 16, 64]);
        // Fewer shares than groups leave a part empty, never out of order.
        assert_eq!([0, 1, 2].map(|group| groups.first_share(group, 1)), [0, 0, 1]);
    }

    #[test]
    fn a_restricted_set_shares_in_proportion_to_its_own_cpus() {
        let machine = caches(&["0-7,16-23", "8-15,24-31"]);
        let over = |list: &str| CacheGroups::over(&machine, &CpuSet::from_list(list).unwrap());
        // One cache allowed: the other is no group and owns no share.
        let one_cache = over("0-7,16-23");
        assert_eq!((one_cache.count(), &*one_cache.before), (1, &[0, 16][..]));
        assert_eq!(one_cache.first_share(1, 64), 64);
        // Eight CPUs of one cache and one of the other: eight parts to one.
        let uneven = over("0-8");
        assert_eq!(&*uneven.before, [0, 8, 9]);
        assert_eq!([0, 1, 2].map(|group| uneven.first_share(group, 36)), [0, 32, 36]);
        assert_eq!((uneven.of(7), uneven.of(8)), (0, 1));
        // Only the second cache: its CPUs are group 0, and a CPU below them is too.
        let second = over("8-15");
        assert_eq!((second.count(), second.of(8), second.of(3)), (1, 0, 0));
    }

    #[test]
    fn cpus_the_topology_does_not_partition_are_one_group() {
        let is_one = |groups: CacheGroups| (groups.count(), groups.of(7), groups.first_share(1, 9)) == (1, 0, 9);
        let cpus = CpuSet::from_list("0-3").unwrap();
        // No caches described.
        assert!(is_one(CacheGroups::over(&Topology::default(), &cpus)));
        // A CPU no cache holds.
        assert!(is_one(CacheGroups::over(&caches(&["0-2"]), &cpus)));
        // Two caches that claim the same CPU.
        let mut overlapping = caches(&["0-1", "2-3"]);
        overlapping.cache_groups = [CpuSet::from_list("0-2").unwrap(), CpuSet::from_list("2-3").unwrap()].into();
        assert!(is_one(CacheGroups::over(&overlapping, &cpus)));
        // No CPU at all.
        assert!(is_one(CacheGroups::over(&caches(&["0-3"]), &CpuSet::default())));
        assert!(is_one(CacheGroups::one()));
    }

    #[test]
    fn a_pool_of_pinned_workers_weighs_its_groups_by_workers() {
        let machine = caches(&["0-7,16-23", "8-15,24-31"]);
        let masks =
            |lists: &[&str]| -> Vec<CpuSet> { lists.iter().map(|list| CpuSet::from_list(list).unwrap()).collect() };
        // Three workers on cores of the first cache and one on a core of the second.
        let (groups, homes) = CacheGroups::of_workers(&machine, &masks(&["0,16", "1,17", "2,18", "8,24"]));
        assert_eq!(&*homes, [Some(0), Some(0), Some(0), Some(1)]);
        assert_eq!(&*groups.before, [0, 3, 4]);
        assert_eq!([0, 1, 2].map(|group| groups.first_share(group, 16)), [0, 12, 16]);
        // One worker that may run in both caches: the CPUs weigh, and it has no group of its own.
        let (groups, homes) = CacheGroups::of_workers(&machine, &masks(&["0,16", "7-8"]));
        assert_eq!(&*homes, [Some(0), None]);
        assert_eq!(&*groups.before, [0, 3, 4]);
        // Workers of one cache, and workers nothing is known about, need no groups.
        let (groups, _) = CacheGroups::of_workers(&machine, &masks(&["0,16", "1,17"]));
        assert_eq!(groups.count(), 1);
        let (groups, homes) = CacheGroups::of_workers(&Topology::default(), &masks(&["0", "1"]));
        assert_eq!((groups.count(), &*homes), (1, &[None, None][..]));
    }

    /// Three caches of one, one and two CPUs.
    fn three_uneven() -> CacheGroups {
        whole(&caches(&["0", "1", "2-3"]))
    }

    #[test]
    fn a_borrower_walks_on_to_the_next_group_that_has_shares() {
        // Parts: group 0 owns share 0, group 1 share 1, group 2 shares 2 and 3.
        let groups = three_uneven();
        let claims = Claims::new(&groups, 4);
        // Group 1 takes its own, then wraps past group 2's back to group 0.
        assert_eq!([1, 1, 1, 1].map(|home| claims.take(home)), [1, 3, 2, 0]);
        // With three groups the arrival order decides who borrows what.
        let order = |homes: [usize; 4]| {
            let claims = Claims::new(&groups, 4);
            homes.map(|home| (home, claims.take(home)))
        };
        assert_eq!(order([0, 0, 1, 1]), [(0, 0), (0, 1), (1, 3), (1, 2)]);
        assert_eq!(order([1, 1, 0, 0]), [(1, 1), (1, 3), (0, 0), (0, 2)]);
    }

    #[test]
    fn a_caller_gets_shares_of_its_own_group_first() {
        let groups = two_by_sixteen();
        let claims = Claims::new(&groups, 10);
        // Group 1 owns shares 5 to 9, then borrows from the back of group 0.
        assert_eq!([1, 1, 1, 1, 1, 1].map(|home| claims.take(home)), [5, 6, 7, 8, 9, 4]);
        assert_eq!([0, 1, 0, 0].map(|home| claims.take(home)), [0, 3, 1, 2]);
    }

    #[test]
    fn with_two_groups_the_shares_a_group_keeps_do_not_depend_on_who_asks_first() {
        let groups = two_by_sixteen();
        // Five callers in group 0 and three in group 1, in two arrival orders.
        for homes in [[0, 0, 0, 0, 0, 1, 1, 1], [1, 0, 0, 1, 0, 0, 1, 0]] {
            let claims = Claims::new(&groups, 8);
            let mut by_group = [Vec::new(), Vec::new()];
            for home in homes {
                by_group[home].push(claims.take(home));
            }
            by_group.iter_mut().for_each(|shares| shares.sort_unstable());
            assert_eq!(by_group, [vec![0, 1, 2, 3, 7], vec![4, 5, 6]]);
        }
    }

    #[test]
    fn every_share_is_claimed_exactly_once_whoever_asks() {
        let uneven = whole(&caches(&["0-3", "8-19"]));
        for groups in [two_by_sixteen(), uneven, three_uneven(), CacheGroups::one()] {
            for shares in [1u32, 2, 3, 7, 64, 129] {
                // Homes that favour one group, alternate, and stay put.
                for pattern in 0..5u32 {
                    let claims = Claims::new(&groups, shares);
                    let mut seen = vec![0u32; shares as usize];
                    for call in 0..shares {
                        let home = match pattern {
                            0 => 0,
                            1 => 1,
                            2 => call as usize % 2,
                            3 => (call as usize / 3) % 2,
                            _ => call as usize % 3,
                        };
                        seen[claims.take(home % groups.count()) as usize] += 1;
                    }
                    assert!(
                        seen.iter().all(|&count| count == 1),
                        "{shares} shares, pattern {pattern}"
                    );
                }
            }
        }
    }

    #[test]
    fn concurrent_callers_never_get_the_same_share() {
        let groups = two_by_sixteen();
        for _ in 0..50 {
            let claims = Claims::new(&groups, 96);
            let seen: Vec<AtomicU64> = (0..96).map(|_| AtomicU64::new(0)).collect();
            std::thread::scope(|scope| {
                for thread in 0..8 {
                    let (claims, seen) = (&claims, &seen);
                    scope.spawn(move || {
                        for _ in 0..12 {
                            seen[claims.take(thread % 2) as usize].fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
            assert!(seen.iter().all(|count| count.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn this_machine_is_at_least_one_group_and_the_caller_is_in_one() {
        let groups = CacheGroups::ambient();
        assert!(groups.count() >= 1);
        assert!(groups.here() < groups.count());
        assert_eq!(groups.first_share(groups.count(), 40), 40);
    }
}
