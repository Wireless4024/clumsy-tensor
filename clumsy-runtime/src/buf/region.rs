//! Local, non-moving region allocation. A clear run is free, so adjacent
//! returns coalesce without a free list or a second index to keep in sync.
use std::ops::Range;

pub(super) struct Regions {
    occupied: Box<[u64]>,
    units: usize,
    pub free: usize,
    pub checked_out: usize,
    pub peak: usize,
}

impl Regions {
    pub fn new(units: usize) -> Self {
        Self {
            occupied: vec![0; units.div_ceil(64)].into_boxed_slice(),
            units,
            free: units,
            checked_out: 0,
            peak: 0,
        }
    }

    // Skip whole words in the middle of a run. Padding bits are outside the arena.
    fn skip(&self, mut at: usize, occupied: bool) -> usize {
        while at < self.units {
            let word = self.occupied[at / 64];
            let offset = at % 64;
            let ends = if occupied { !word } else { word } >> offset;
            if ends != 0 {
                return (at + ends.trailing_zeros() as usize).min(self.units);
            }
            at += 64 - offset;
        }
        self.units
    }

    fn runs(&self) -> impl Iterator<Item = Range<usize>> {
        let mut at = 0;
        std::iter::from_fn(move || {
            let start = self.skip(at, true);
            if start == self.units {
                return None;
            }
            at = self.skip(start, false);
            Some(start..at)
        })
    }

    pub fn largest(&self) -> usize {
        self.runs().map(|run| run.len()).max().unwrap_or(0)
    }

    // Only this allocator can issue a run; only its last owner can return it.
    fn flip(&mut self, range: Range<usize>) {
        let mut at = range.start;
        while at < range.end {
            let offset = at % 64;
            let count = (range.end - at).min(64 - offset);
            self.occupied[at / 64] ^= (u64::MAX >> (64 - count)) << offset;
            at += count;
        }
    }

    pub fn take(&mut self, wanted: usize, flexible: bool) -> Option<Range<usize>> {
        debug_assert!(wanted != 0);
        let wanted = if flexible {
            wanted.min((self.free / 2).max(1))
        } else {
            wanted
        };
        if wanted > self.free {
            return None;
        }
        let mut best = 0..0;
        if self.free == self.units {
            best = 0..wanted;
        } else {
            for run in self.runs() {
                // Smallest fit, or the longest short run if streaming can use it.
                if run.len() >= wanted {
                    if best.len() < wanted || run.len() < best.len() {
                        best = run;
                        if best.len() == wanted {
                            break;
                        }
                    }
                } else if flexible && run.len() > best.len() {
                    best = run;
                }
            }
        }
        if best.is_empty() {
            return None;
        }
        best.end = best.end.min(best.start + wanted);
        self.flip(best.clone());
        self.free -= best.len();
        self.checked_out += 1;
        self.peak = self.peak.max(self.checked_out);
        Some(best)
    }

    pub fn release(&mut self, range: Range<usize>) {
        self.free += range.len();
        self.checked_out -= 1;
        self.flip(range);
    }
}
