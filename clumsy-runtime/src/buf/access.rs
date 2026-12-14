//! Local byte-range permissions. Owners retain the allocation separately.
use std::{
    cell::{
        Cell,
        RefCell,
    },
    ops::Range,
    rc::{
        Rc,
        Weak,
    },
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Access {
    Read,
    Write,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AccessError {
    Bounds,
    Busy,
    Permission,
}
impl std::fmt::Display for AccessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Bounds => "byte access range is outside its allocation",
            Self::Busy => "byte range has a conflicting reader, writer or pending enqueue",
            Self::Permission => "range lease does not authorize this access",
        })
    }
}
impl std::error::Error for AccessError {}

#[derive(Debug)]
struct Claim {
    access: Access,
    ranges: Vec<Range<usize>>,
}

/// One registry per allocation. Ordinary enqueue guards do not allocate.
/// Owned leases exclude conflicting accesses until the last reader releases its
/// claim. They must be retained with the allocation until actual I/O completion.
#[derive(Debug, Default)]
pub struct RangeAccess {
    claims: RefCell<Vec<Weak<Claim>>>,
    enqueues: Cell<usize>,
}
impl RangeAccess {
    pub fn check(&self, access: Access, ranges: &[Range<usize>]) -> Result<(), AccessError> {
        let mut claims = self.claims.borrow_mut();
        claims.retain(|claim| claim.strong_count() != 0);
        for claim in claims.iter().filter_map(Weak::upgrade) {
            if (access == Access::Write || claim.access == Access::Write)
                && ranges
                    .iter()
                    .any(|range| claim.ranges.iter().any(|other| overlaps(range, other)))
            {
                return Err(AccessError::Busy);
            }
        }
        Ok(())
    }
    /// Protect the interval between obtaining an address and enqueueing its use.
    /// A lease cannot record readiness while any earlier address use is unsubmitted.
    pub fn enqueue(&self, access: Access, ranges: &[Range<usize>]) -> Result<EnqueueGuard<'_>, AccessError> {
        self.check(access, ranges)?;
        self.enqueues
            .set(self.enqueues.get().checked_add(1).ok_or(AccessError::Busy)?);
        Ok(EnqueueGuard(self))
    }
    pub fn lease(
        &self,
        access: Access,
        mut ranges: Vec<Range<usize>>,
        bytes: usize,
    ) -> Result<RangeLease, AccessError> {
        if ranges.iter().any(|range| range.start > range.end || range.end > bytes) {
            return Err(AccessError::Bounds);
        }
        if self.enqueues.get() != 0 {
            return Err(AccessError::Busy);
        }
        ranges.retain(|range| !range.is_empty());
        ranges.sort_unstable_by_key(|range| range.start);
        let mut merged: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
        for range in ranges {
            if let Some(last) = merged.last_mut()
                && range.start <= last.end
            {
                last.end = last.end.max(range.end);
            } else {
                merged.push(range);
            }
        }
        self.check(access, &merged)?;
        let claim = Rc::new(Claim { access, ranges: merged });
        self.claims.borrow_mut().push(Rc::downgrade(&claim));
        Ok(RangeLease(claim))
    }
    pub fn permits(&self, lease: &RangeLease, access: Access, range: &Range<usize>) -> Result<(), AccessError> {
        if !self
            .claims
            .borrow()
            .iter()
            .any(|claim| claim.ptr_eq(&Rc::downgrade(&lease.0)))
            || (access == Access::Write && lease.0.access != Access::Write)
            || range.start > range.end
            || (!range.is_empty()
                && !lease
                    .0
                    .ranges
                    .iter()
                    .any(|held| held.start <= range.start && range.end <= held.end))
        {
            return Err(AccessError::Permission);
        }
        Ok(())
    }
    pub fn has_leases(&self) -> bool {
        self.claims
            .borrow()
            .iter()
            .filter_map(Weak::upgrade)
            .any(|claim| !claim.ranges.is_empty())
    }
    pub fn has_writers(&self) -> bool {
        self.claims
            .borrow()
            .iter()
            .filter_map(Weak::upgrade)
            .any(|claim| claim.access == Access::Write && !claim.ranges.is_empty())
    }
}
fn overlaps(a: &Range<usize>, b: &Range<usize>) -> bool {
    !a.is_empty() && !b.is_empty() && a.start < b.end && b.start < a.end
}

/// A permission, not a byte owner. Write permissions cannot be cloned.
#[derive(Debug)]
pub struct RangeLease(Rc<Claim>);
impl RangeLease {
    pub fn share_read(&self) -> Result<Self, AccessError> {
        if self.0.access != Access::Read {
            return Err(AccessError::Permission);
        }
        Ok(Self(self.0.clone()))
    }
    pub fn ranges(&self) -> &[Range<usize>] {
        &self.0.ranges
    }
}
pub struct EnqueueGuard<'a>(&'a RangeAccess);
impl Drop for EnqueueGuard<'_> {
    fn drop(&mut self) {
        self.0.enqueues.set(self.0.enqueues.get() - 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_exclude_conflicts_and_keep_last_shared_reader() {
        let access = RangeAccess::default();
        let read = access.lease(Access::Read, vec![4..8, 8..12], 16).unwrap();
        let last = read.share_read().unwrap();
        assert_eq!(read.ranges(), core::slice::from_ref(&(4..12)));
        assert!(access.check(Access::Read, core::slice::from_ref(&(0..16))).is_ok());
        assert!(access.check(Access::Write, &[0..4, 12..16]).is_ok());
        assert_eq!(
            access.check(Access::Write, core::slice::from_ref(&(11..13))),
            Err(AccessError::Busy)
        );
        drop(read);
        assert!(access.has_leases());
        assert!(
            access
                .lease(Access::Write, core::iter::once(4..5).collect(), 16)
                .is_err()
        );
        drop(last);
        let write = access
            .lease(Access::Write, core::iter::once(4..12).collect(), 16)
            .unwrap();
        assert!(write.share_read().is_err());
        assert_eq!(
            access.check(Access::Read, core::slice::from_ref(&(4..5))),
            Err(AccessError::Busy)
        );
        assert!(access.check(Access::Read, core::slice::from_ref(&(12..16))).is_ok());
        assert!(access.permits(&write, Access::Write, &(6..10)).is_ok());
        assert!(access.permits(&write, Access::Write, &(3..10)).is_err());
        assert!(RangeAccess::default().permits(&write, Access::Read, &(6..10)).is_err());
        drop(write);
        assert!(!access.has_leases());
        assert!(access.check(Access::Write, core::slice::from_ref(&(0..16))).is_ok());
    }

    #[test]
    fn readiness_cannot_pass_unsubmitted_addresses() {
        let access = RangeAccess::default();
        let pending = access.enqueue(Access::Write, core::slice::from_ref(&(0..8))).unwrap();
        assert_eq!(
            access
                .lease(Access::Read, core::iter::once(0..8).collect(), 8)
                .unwrap_err(),
            AccessError::Busy
        );
        drop(pending);
        assert!(access.lease(Access::Read, core::iter::once(0..8).collect(), 8).is_ok());
        assert_eq!(
            access
                .lease(Access::Read, core::iter::once(0..9).collect(), 8)
                .unwrap_err(),
            AccessError::Bounds
        );
        let empty = access.lease(Access::Read, core::iter::once(8..8).collect(), 8).unwrap();
        assert!(!access.has_leases());
        assert!(access.permits(&empty, Access::Read, &(8..8)).is_ok());
    }
}
