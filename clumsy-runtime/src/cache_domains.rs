//! Cache domains: the groups of CPUs that share a last-level cache.
//!
//! A fork hands the shares of a launch out by domain, so the workers of one
//! cache are offered the same part of the work in every launch. Data that
//! still sits in that cache, and pages first written from it under the
//! default memory policy, are then met where they are. A part larger than the
//! cache, pages an allocator hands back from an earlier launch and another
//! memory policy get no such help. Nothing here pins a thread. A worker only
//! asks where it is running, so placement stays with the scheduler and
//! whoever configured it.

use std::sync::{
    OnceLock,
    atomic::{
        AtomicU64,
        Ordering,
    },
};

/// The CPUs of the machine grouped by the last-level cache they share.
pub(crate) struct Domains {
    /// The domain of each CPU number. A CPU past the end is in domain 0.
    of_cpu: Box<[u16]>,
    /// CPUs in the domains before each domain, then the total: domain `d`
    /// holds `before[d + 1] - before[d]` of them.
    before: Box<[u32]>,
}

impl Domains {
    /// The machine's domains, read once per process. A system that does not
    /// describe its caches is one domain.
    pub(crate) fn get() -> &'static Self {
        static DOMAINS: OnceLock<Domains> = OnceLock::new();
        DOMAINS.get_or_init(|| read().unwrap_or_else(Self::one))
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

    /// The domain of the CPU the calling thread is running on now. The thread
    /// may move at any time; the answer is a preference, not a guarantee.
    pub(crate) fn here(&self) -> usize {
        self.of(current_cpu())
    }

    fn of(&self, cpu: usize) -> usize {
        self.of_cpu.get(cpu).map_or(0, |&domain| usize::from(domain))
    }

    /// The first of the consecutive shares `domain` owns in a launch of
    /// `shares`: each domain's part is in proportion to its CPUs. Domain
    /// `count()` ends the last part.
    fn first_share(&self, domain: usize, shares: u32) -> u32 {
        let total = u64::from(self.before[self.count()]);
        (u64::from(shares) * u64::from(self.before[domain]) / total) as u32
    }

    /// Group the CPUs of `online`, a kernel CPU list such as `0-7,16-23`, by
    /// the list `shared` names for each CPU that no earlier list held. Domains
    /// are numbered by their lowest CPU. `None` when a list does not parse or
    /// does not hold the CPU it was read for.
    fn group(online: &str, mut shared: impl FnMut(usize) -> Option<String>) -> Option<Self> {
        const UNSET: u16 = u16::MAX;
        let online = cpu_list(online)?;
        let mut of_cpu = vec![UNSET; online.iter().max()? + 1];
        let mut before = vec![0u32];
        for &cpu in &online {
            if of_cpu[cpu] != UNSET {
                continue;
            }
            let domain = u16::try_from(before.len() - 1).ok().filter(|&domain| domain != UNSET)?;
            let mut size = 0;
            for member in cpu_list(&shared(cpu)?)? {
                if let Some(slot) = of_cpu.get_mut(member).filter(|slot| **slot == UNSET) {
                    *slot = domain;
                    size += 1;
                }
            }
            if of_cpu[cpu] != domain {
                return None;
            }
            before.push(before[before.len() - 1] + size);
        }
        // A CPU number between online ones belongs to no cache yet.
        for slot in &mut of_cpu {
            if *slot == UNSET {
                *slot = 0;
            }
        }
        Some(Self {
            of_cpu: of_cpu.into(),
            before: before.into(),
        })
    }
}

/// The CPU numbers of a kernel list such as `0-7,16-23`.
fn cpu_list(list: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in list.trim().split(',') {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        let (first, last) = (first.parse::<usize>().ok()?, last.parse::<usize>().ok()?);
        // The table is indexed by CPU number; refuse one no kernel hands out.
        if first > last || last >= usize::from(u16::MAX) {
            return None;
        }
        cpus.extend(first..=last);
    }
    Some(cpus)
}

#[cfg(target_os = "linux")]
fn read() -> Option<Domains> {
    read_from(std::path::Path::new("/sys/devices/system/cpu"))
}

/// Read the domains from a tree laid out as `/sys/devices/system/cpu`.
#[cfg(target_os = "linux")]
fn read_from(cpus: &std::path::Path) -> Option<Domains> {
    let online = std::fs::read_to_string(cpus.join("online")).ok()?;
    Domains::group(&online, |cpu| {
        // The last-level cache is the entry with the highest level.
        let cache = cpus.join(format!("cpu{cpu}/cache"));
        let mut last: Option<(u32, String)> = None;
        for index in 0.. {
            let entry = cache.join(format!("index{index}"));
            let Ok(level) = std::fs::read_to_string(entry.join("level")) else {
                break;
            };
            let level = level.trim().parse::<u32>().ok()?;
            if last.as_ref().is_none_or(|(known, _)| level > *known) {
                last = Some((level, std::fs::read_to_string(entry.join("shared_cpu_list")).ok()?));
            }
        }
        last.map(|(_, list)| list)
    })
}

#[cfg(not(target_os = "linux"))]
fn read() -> Option<Domains> {
    None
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
/// caller's domain while one is left, then one of the next domain that has
/// any. Shares `0..shares` are split among the domains in order, so a domain's
/// shares are neighbours in the work.
///
/// A domain's own callers take its part from the front and callers of other
/// domains take it from the back. With two domains the shares each domain's
/// callers end up with then depend only on how many callers each has, not on
/// who asked first. With more, a borrower can take a share whose own domain's
/// callers arrive later, so borrowed shares can differ from launch to launch.
pub(crate) struct Claims<'a> {
    domains: &'a Domains,
    shares: u32,
    /// Per domain, the shares taken from the front of its part in the high
    /// half and those taken from the back in the low half.
    claimed: Box<[AtomicU64]>,
}

impl<'a> Claims<'a> {
    pub(crate) fn new(domains: &'a Domains, shares: u32) -> Self {
        Self {
            domains,
            shares,
            claimed: (0..domains.count()).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// A share no other call returns, for a caller running in domain `home`.
    ///
    /// # Panics
    /// On a call after `shares` calls have each returned a share.
    pub(crate) fn take(&self, home: usize) -> u32 {
        const FRONT: u64 = 1 << 32;
        let count = self.claimed.len();
        for step in 0..count {
            let domain = (home + step) % count;
            let own = step == 0;
            let first = self.domains.first_share(domain, self.shares);
            let size = self.domains.first_share(domain + 1, self.shares) - first;
            // Front and back together never pass the part, so neither half carries.
            let claim = self.claimed[domain].try_update(Ordering::Relaxed, Ordering::Relaxed, |taken| {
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

    /// Two caches of sixteen CPUs, numbered as two-thread cores are: CPU `n`
    /// and `n + 16` share a core.
    fn two_by_sixteen() -> Domains {
        Domains::group("0-31\n", |cpu| {
            Some(String::from(if cpu % 16 < 8 { "0-7,16-23\n" } else { "8-15,24-31\n" }))
        })
        .unwrap()
    }

    #[test]
    fn a_cpu_list_names_single_cpus_and_ranges() {
        assert_eq!(cpu_list("0-2,7,9-10\n"), Some(vec![0, 1, 2, 7, 9, 10]));
        assert_eq!(cpu_list("5"), Some(vec![5]));
        for malformed in ["", "\n", "a", "3-1", "1,,2", "0-", "70000"] {
            assert_eq!(cpu_list(malformed), None, "{malformed:?}");
        }
    }

    #[test]
    fn cpus_group_by_the_cache_list_they_share() {
        let mut asked = Vec::new();
        let domains = Domains::group("0-31", |cpu| {
            asked.push(cpu);
            Some(String::from(if cpu % 16 < 8 { "0-7,16-23" } else { "8-15,24-31" }))
        })
        .unwrap();
        // One list per domain is enough: it names every member.
        assert_eq!(asked, [0, 8]);
        assert_eq!(domains.count(), 2);
        assert_eq!(&*domains.before, [0, 16, 32]);
        for cpu in 0..32 {
            assert_eq!(domains.of(cpu), usize::from(cpu % 16 >= 8), "cpu {cpu}");
        }
        // A CPU the table does not know.
        assert_eq!(domains.of(4096), 0);
    }

    #[test]
    fn offline_cpus_and_uneven_caches_keep_their_proportions() {
        // CPUs 4 to 7 are offline; the second cache serves three times the first.
        let domains = Domains::group("0-3,8-19", |cpu| {
            Some(String::from(if cpu < 4 { "0-3" } else { "8-19" }))
        })
        .unwrap();
        assert_eq!(&*domains.before, [0, 4, 16]);
        assert_eq!((domains.of(2), domains.of(5), domains.of(19)), (0, 0, 1));
        assert_eq!([0, 1, 2].map(|domain| domains.first_share(domain, 64)), [0, 16, 64]);
        // Fewer shares than domains leave a part empty, never out of order.
        assert_eq!([0, 1, 2].map(|domain| domains.first_share(domain, 1)), [0, 0, 1]);
    }

    #[test]
    fn a_system_that_does_not_describe_its_caches_is_refused() {
        assert!(Domains::group("0-3", |_| None).is_none());
        assert!(Domains::group("0-3", |_| Some(String::from("x"))).is_none());
        // A list that leaves out the CPU it was read for.
        assert!(Domains::group("0-3", |_| Some(String::from("1-3"))).is_none());
        assert!(Domains::group("", |_| Some(String::from("0"))).is_none());
        let one = Domains::one();
        assert_eq!((one.count(), one.of(7), one.first_share(1, 9)), (1, 0, 9));
    }

    /// Three caches of one, one and two CPUs.
    fn three_uneven() -> Domains {
        Domains::group("0-3", |cpu| Some(String::from(["0", "1", "2-3", "2-3"][cpu]))).unwrap()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_highest_cache_level_of_a_system_tree_names_the_domains() {
        let root = std::env::temp_dir().join(format!("clumsy-cache-domains-{}", std::process::id()));
        let write = |path: String, text: &str| {
            let path = root.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        write(String::from("online"), "0-3\n");
        for cpu in 0..4 {
            let third = if cpu < 2 { "0-1\n" } else { "2-3\n" };
            // The widest cache is not the last entry: the level decides, not the position.
            for (index, (level, shared)) in [
                ("1\n", format!("{cpu}\n")),
                ("3\n", String::from(third)),
                ("2\n", format!("{cpu}\n")),
            ]
            .into_iter()
            .enumerate()
            {
                write(format!("cpu{cpu}/cache/index{index}/level"), level);
                write(format!("cpu{cpu}/cache/index{index}/shared_cpu_list"), &shared);
            }
        }
        let domains = read_from(&root).unwrap();
        assert_eq!(&*domains.before, [0, 2, 4]);
        assert_eq!([0, 1, 2, 3].map(|cpu| domains.of(cpu)), [0, 0, 1, 1]);
        // A level that does not parse leaves the machine as one domain.
        write(String::from("cpu2/cache/index1/level"), "three\n");
        assert!(read_from(&root).is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_borrower_walks_on_to_the_next_domain_that_has_shares() {
        // Parts: domain 0 owns share 0, domain 1 share 1, domain 2 shares 2 and 3.
        let domains = three_uneven();
        let claims = Claims::new(&domains, 4);
        // Domain 1 takes its own, then wraps past domain 2's back to domain 0.
        assert_eq!([1, 1, 1, 1].map(|home| claims.take(home)), [1, 3, 2, 0]);
        // With three domains the arrival order decides who borrows what.
        let order = |homes: [usize; 4]| {
            let claims = Claims::new(&domains, 4);
            homes.map(|home| (home, claims.take(home)))
        };
        assert_eq!(order([0, 0, 1, 1]), [(0, 0), (0, 1), (1, 3), (1, 2)]);
        assert_eq!(order([1, 1, 0, 0]), [(1, 1), (1, 3), (0, 0), (0, 2)]);
    }

    #[test]
    fn a_caller_gets_shares_of_its_own_domain_first() {
        let domains = two_by_sixteen();
        let claims = Claims::new(&domains, 10);
        // Domain 1 owns shares 5 to 9, then borrows from the back of domain 0.
        assert_eq!([1, 1, 1, 1, 1, 1].map(|home| claims.take(home)), [5, 6, 7, 8, 9, 4]);
        assert_eq!([0, 1, 0, 0].map(|home| claims.take(home)), [0, 3, 1, 2]);
    }

    #[test]
    fn with_two_domains_the_shares_a_domain_keeps_do_not_depend_on_who_asks_first() {
        let domains = two_by_sixteen();
        // Five callers in domain 0 and three in domain 1, in two arrival orders.
        for homes in [[0, 0, 0, 0, 0, 1, 1, 1], [1, 0, 0, 1, 0, 0, 1, 0]] {
            let claims = Claims::new(&domains, 8);
            let mut by_domain = [Vec::new(), Vec::new()];
            for home in homes {
                by_domain[home].push(claims.take(home));
            }
            by_domain.iter_mut().for_each(|shares| shares.sort_unstable());
            assert_eq!(by_domain, [vec![0, 1, 2, 3, 7], vec![4, 5, 6]]);
        }
    }

    #[test]
    fn every_share_is_claimed_exactly_once_whoever_asks() {
        let uneven = Domains::group("0-3,8-19", |cpu| {
            Some(String::from(if cpu < 4 { "0-3" } else { "8-19" }))
        })
        .unwrap();
        for domains in [two_by_sixteen(), uneven, three_uneven(), Domains::one()] {
            for shares in [1u32, 2, 3, 7, 64, 129] {
                // Homes that favour one domain, alternate, and stay put.
                for pattern in 0..5u32 {
                    let claims = Claims::new(&domains, shares);
                    let mut seen = vec![0u32; shares as usize];
                    for call in 0..shares {
                        let home = match pattern {
                            0 => 0,
                            1 => 1,
                            2 => call as usize % 2,
                            3 => (call as usize / 3) % 2,
                            _ => call as usize % 3,
                        };
                        seen[claims.take(home % domains.count()) as usize] += 1;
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
        let domains = two_by_sixteen();
        for _ in 0..50 {
            let claims = Claims::new(&domains, 96);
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
    fn this_machine_is_at_least_one_domain_and_the_caller_is_in_one() {
        let domains = Domains::get();
        assert!(domains.count() >= 1);
        assert!(domains.here() < domains.count());
        assert_eq!(domains.first_share(domains.count(), 40), 40);
    }
}
