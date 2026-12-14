//! Ring-owned sparse registrations. Table ownership plus explicit owner/operation
//! leases keeps each mapping alive until its last target CQE and successful removal.
use super::Uring;
use crate::{
    buf::BufferAllocation,
    fs::RegistrationStats,
};
use io_uring::IoUring;
use std::{
    cell::RefCell,
    io,
    rc::{
        Rc,
        Weak,
    },
};

const ENTRIES: usize = 1024;
const REGION_BYTES: usize = 1024 * 1024 * 1024;

mod dma_buf;
pub(crate) use dma_buf::DmaRegistration;

enum Backing {
    Host(BufferAllocation),
    Device(Rc<crate::buf::DmaBuf>),
}
pub(crate) struct Entry {
    backing: Backing,
    offset: usize,
    length: usize,
    pub(crate) index: u16,
}
impl Entry {
    fn matches(&self, allocation: &BufferAllocation) -> bool {
        matches!(&self.backing, Backing::Host(host) if host.same_allocation(allocation))
    }
}
struct Slot {
    entry: Rc<Entry>,
    release_error: Option<io::Error>,
}
pub(crate) struct Table {
    supported: bool,
    initialized: bool,
    slots: Vec<Option<Slot>>,
    pub(crate) stats: RegistrationStats,
    region_bytes: usize,
    #[cfg(test)]
    register_error_after: Option<usize>,
}
impl Table {
    pub(crate) fn new(supported: bool) -> Self {
        Self {
            supported,
            initialized: false,
            slots: Vec::new(),
            stats: RegistrationStats::default(),
            region_bytes: REGION_BYTES,
            #[cfg(test)]
            register_error_after: None,
        }
    }
    fn failure(&mut self, error: &io::Error) {
        self.stats.failures = self.stats.failures.saturating_add(1);
        self.stats.last_error = Some(error.to_string());
    }
    fn prepare(&mut self, ring: &IoUring) -> io::Result<()> {
        if !self.supported {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "io_uring fixed read/write opcodes unavailable",
            ));
        }
        if !self.initialized {
            self.slots.try_reserve_exact(ENTRIES).map_err(io::Error::other)?;
            self.slots.resize_with(ENTRIES, || None);
            ring.submitter().register_buffers_sparse(ENTRIES as u32)?;
            self.initialized = true;
        }
        self.reclaim(ring);
        Ok(())
    }
    fn insert(&mut self, entry: Rc<Entry>) {
        let index = entry.index as usize;
        self.stats.registrations = self.stats.registrations.saturating_add(1);
        self.stats.active_regions += 1;
        self.stats.active_bytes += entry.length;
        self.stats.peak_regions = self.stats.peak_regions.max(self.stats.active_regions);
        self.stats.peak_bytes = self.stats.peak_bytes.max(self.stats.active_bytes);
        self.slots[index] = Some(Slot {
            entry,
            release_error: None,
        });
    }
    fn register_host(
        &mut self,
        ring: &IoUring,
        allocations: impl IntoIterator<Item = BufferAllocation>,
    ) -> io::Result<Vec<Rc<Entry>>> {
        // Bound collection even for an untrusted/infinite input iterator. A pool
        // contains at most ENTRIES mappings; duplicate owner calls are deduplicated.
        let mut unique = Vec::<BufferAllocation>::new();
        let mut count = 0usize;
        for (seen, allocation) in allocations.into_iter().enumerate() {
            if seen >= ENTRIES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "too many fixed-buffer allocations",
                ));
            }
            if unique.iter().any(|a| a.same_allocation(&allocation)) {
                continue;
            }
            count = count
                .checked_add(allocation.len().div_ceil(self.region_bytes))
                .filter(|n| *n <= ENTRIES)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "fixed-buffer region limit exceeded"))?;
            unique.push(allocation);
        }
        if count == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "fixed-buffer set is empty"));
        }
        let mut entries = Vec::new();
        entries.try_reserve_exact(count).map_err(io::Error::other)?;
        self.prepare(ring)?;
        for allocation in &unique {
            if let Some(error) = self
                .slots
                .iter()
                .flatten()
                .filter(|slot| slot.entry.matches(allocation))
                .find_map(|slot| slot.release_error.as_ref())
            {
                return Err(io::Error::new(error.kind(), error.to_string()));
            }
        }
        let missing = unique
            .iter()
            .map(|allocation| {
                (0..allocation.len())
                    .step_by(self.region_bytes)
                    .filter(|offset| {
                        !self
                            .slots
                            .iter()
                            .flatten()
                            .any(|s| s.entry.offset == *offset && s.entry.matches(allocation))
                    })
                    .count()
            })
            .sum::<usize>();
        if missing > self.slots.iter().filter(|s| s.is_none()).count() {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "fixed-buffer table is fully leased",
            ));
        }
        for allocation in unique {
            for offset in (0..allocation.len()).step_by(self.region_bytes) {
                if let Some(slot) = self
                    .slots
                    .iter()
                    .flatten()
                    .find(|s| s.entry.offset == offset && s.entry.matches(&allocation))
                {
                    entries.push(slot.entry.clone());
                    continue;
                }
                let index = self.slots.iter().position(Option::is_none).expect("preflight capacity");
                let length = (allocation.len() - offset).min(self.region_bytes);
                let entry = Rc::new(Entry {
                    backing: Backing::Host(allocation.clone()),
                    offset,
                    length,
                    index: index as u16,
                });
                let vector = libc::iovec {
                    // SAFETY: offset and length are within a retained stable mapping.
                    iov_base: unsafe { allocation.address().add(offset).cast() },
                    iov_len: length,
                };
                // SAFETY: table and operation leases retain the mapping through
                // removal. One-entry updates avoid hidden partial-update counts
                // in io-uring's Result<()> API. Zero tags add no resource CQEs.
                #[cfg(test)]
                if let Some(remaining) = &mut self.register_error_after {
                    if *remaining == 0 {
                        return Err(io::Error::from_raw_os_error(libc::ENOMEM));
                    }
                    *remaining -= 1;
                }
                unsafe {
                    ring.submitter()
                        .register_buffers_update(index as u32, &[vector], None)?;
                }
                self.insert(entry.clone());
                entries.push(entry);
            }
        }
        Ok(entries)
    }
    pub(crate) fn reclaim(&mut self, ring: &IoUring) {
        if !self.initialized {
            return;
        }
        for (index, slot) in self.slots.iter_mut().enumerate() {
            let Some(leased) = slot else { continue };
            if leased.release_error.is_some() || Rc::strong_count(&leased.entry) != 1 {
                continue;
            }
            // SAFETY: no public owner or prepared/queued/published operation can
            // use this slot. Target CQEs, not cancellation CQEs, retire leases.
            let removed = match &leased.entry.backing {
                Backing::Device(_) => dma_buf::clear(ring, index as u32),
                Backing::Host(_) => {
                    let empty = libc::iovec {
                        iov_base: std::ptr::null_mut(),
                        iov_len: 0,
                    };
                    unsafe { ring.submitter().register_buffers_update(index as u32, &[empty], None) }
                }
            };
            match removed {
                Ok(()) => {
                    self.stats.active_regions -= 1;
                    self.stats.active_bytes -= leased.entry.length;
                    *slot = None;
                }
                Err(error) => {
                    // Keep both mapping and index quarantined until ring teardown.
                    self.stats.release_failures = self.stats.release_failures.saturating_add(1);
                    self.stats.last_error = Some(error.to_string());
                    leased.release_error = Some(error);
                }
            }
        }
    }
    pub(crate) fn unregister(&mut self, ring: &IoUring) -> io::Result<()> {
        if self.initialized {
            ring.submitter().unregister_buffers()?;
            self.initialized = false;
            self.slots.clear();
            self.stats.active_regions = 0;
            self.stats.active_bytes = 0;
        }
        Ok(())
    }
}

pub(crate) struct Region {
    pub(crate) entry: Rc<Entry>,
    pub(crate) limit: usize,
}
pub(crate) struct Registration {
    driver: Weak<RefCell<Uring>>,
    entries: Vec<Rc<Entry>>,
}
impl Registration {
    pub(crate) fn new(
        driver: &Rc<RefCell<Uring>>,
        allocations: impl IntoIterator<Item = BufferAllocation>,
    ) -> io::Result<Self> {
        Self::install(driver, |table, ring| table.register_host(ring, allocations))
    }
    fn install(
        driver: &Rc<RefCell<Uring>>,
        install: impl FnOnce(&mut Table, &IoUring) -> io::Result<Vec<Rc<Entry>>>,
    ) -> io::Result<Self> {
        let entries = {
            let mut driver = driver.borrow_mut();
            if driver.stopping || driver.failed.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "io_uring is not accepting registrations",
                ));
            }
            let Uring {
                ring, registrations, ..
            } = &mut *driver;
            let ring = ring.as_ref().expect("live ring");
            registrations.stats.attempts = registrations.stats.attempts.saturating_add(1);
            install(registrations, ring).inspect_err(|error| {
                registrations.failure(error);
                registrations.reclaim(ring);
            })?
        };
        Ok(Self {
            driver: Rc::downgrade(driver),
            entries,
        })
    }
    pub(crate) fn regions(&self) -> usize {
        self.entries.len()
    }
    pub(crate) fn bytes(&self) -> usize {
        self.entries.iter().map(|e| e.length).sum()
    }
    pub(crate) fn stats(&self) -> Option<RegistrationStats> {
        self.driver
            .upgrade()
            .map(|driver| driver.borrow().registrations.stats.clone())
    }
    pub(crate) fn select(&self, driver: &Rc<RefCell<Uring>>, address: usize, length: usize) -> io::Result<Region> {
        if !self.driver.ptr_eq(&Rc::downgrade(driver)) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "fixed-buffer registration belongs to another runtime",
            ));
        }
        let end = address
            .checked_add(length)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "fixed-buffer range overflow"))?;
        for entry in &self.entries {
            let Backing::Host(allocation) = &entry.backing else {
                continue;
            };
            let base = allocation.address() as usize;
            let start = base + entry.offset;
            let bound = start + entry.length;
            if start <= address && address < bound && end <= base + allocation.len() {
                return Ok(Region {
                    entry: entry.clone(),
                    limit: length.min(bound - address),
                });
            }
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "buffer is outside registered allocations",
        ))
    }
}
impl Drop for Registration {
    fn drop(&mut self) {
        // A device registration has one entry. Its exporter's release callback
        // may reenter the runtime, so it must outlive the driver's borrow.
        let _export = self.entries.first().and_then(|entry| match &entry.backing {
            Backing::Device(export) => Some(export.clone()),
            Backing::Host(_) => None,
        });
        self.entries.clear();
        if let Some(driver) = self.driver.upgrade()
            && let Ok(mut driver) = driver.try_borrow_mut()
        {
            driver.reclaim_registrations();
        }
        // If drop reentered a driver turn, its post-retirement pass reclaims.
    }
}

#[cfg(test)]
mod tests;
