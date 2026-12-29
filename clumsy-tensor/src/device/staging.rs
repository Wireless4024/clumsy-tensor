//! Bounded registered staging retained by a tensor execution owner.
use crate::Result;
use clumsy_gpu_driver::{
    GpuBackend,
    HostSlot,
    Stream,
    TransferPool,
};
use std::{
    cell::RefCell,
    rc::Rc,
};

const CACHE_MIB: usize = clumsy_compute_macros::clumsy_config_literal!("clumsy.transfer.cache_mib", [1..=1024], 32);
pub(super) const CAPACITY: u64 = (CACHE_MIB << 20) as u64;
const LIMIT: usize = CAPACITY as usize / 2;

pub(super) struct Staging<B: GpuBackend> {
    stream: Rc<Stream<B>>,
    pool: RefCell<Option<TransferPool<B>>>,
}
impl<B: GpuBackend> Staging<B> {
    pub(super) fn new(stream: Rc<Stream<B>>) -> Self {
        Self {
            stream,
            pool: RefCell::new(None),
        }
    }
    pub(super) fn try_acquire(&self, bytes: usize) -> Result<Option<HostSlot<B>>> {
        let mut cached = self.pool.borrow_mut();
        if bytes == 0 || bytes > LIMIT || self.stream.has_capture_frame() {
            anyhow::ensure!(
                cached.as_ref().is_none_or(|pool| !pool.stats().failed),
                "execution owner's transfer staging has a failed submission"
            );
            return Ok(None);
        }
        if cached.is_none() {
            let memory = clumsy_runtime::buf::ReadBuffers::regions(CAPACITY as usize, LIMIT)?;
            *cached = Some(TransferPool::over(self.stream.clone(), memory)?);
        }
        let pool = cached.as_ref().expect("initialized staging pool");
        // Reserve now, not a check followed by another search on submission.
        // Fragmentation and forgotten leases are misses, never reasons to wait.
        Ok(pool.try_acquire(bytes)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_gpu_driver::Device;

    fn contract<B: GpuBackend>() -> Result<()> {
        let device = Device::<B>::new(0)?;
        let weak = Rc::downgrade(&device);
        let stream = device.new_stream()?;
        let cache = Staging::new(stream.clone());
        assert!(cache.try_acquire(0)?.is_none());
        assert!(cache.try_acquire(LIMIT + 1)?.is_none());
        assert!(cache.pool.borrow().is_none());
        let first = cache.try_acquire(LIMIT)?.expect("half the arena");
        let other = cache.try_acquire(LIMIT)?.expect("exact requests are not halved");
        assert!(cache.try_acquire(4)?.is_none(), "full cache must not grow or wait");
        assert_eq!(first.pool().stats().pinned_bytes as u64, CAPACITY);
        println!("{} cached={CAPACITY} max_packet={LIMIT}", B::BACKEND.name());
        assert_eq!(first.pool().allocations().count(), 1);
        drop(other);
        for bytes in [65536, 65552, LIMIT] {
            let reused = cache.try_acquire(bytes)?.expect("returned region");
            assert_eq!(reused.range(), LIMIT..LIMIT + bytes);
            assert!(first.allocation().same_allocation(&reused.allocation()));
        }
        drop((first, stream, device));
        assert!(weak.upgrade().is_some(), "cache retains its execution owner");
        drop(cache);
        assert!(weak.upgrade().is_none(), "cache must not form an owner cycle");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires native CUDA registration"]
    fn cuda_staging_reuse_and_release() -> Result<()> {
        contract::<clumsy_gpu_driver::Cuda>()
    }

    #[cfg(feature = "hip")]
    #[test]
    #[ignore = "requires native HIP registration"]
    fn hip_staging_reuse_and_release() -> Result<()> {
        contract::<clumsy_gpu_driver::Hip>()
    }
}
