//! Bounded registered staging retained by a tensor execution owner.
use crate::Result;
use clumsy_gpu_driver::{
    GpuBackend,
    Stream,
    TransferPool,
};
use std::{
    cell::RefCell,
    rc::Rc,
};

const SLOT_BYTES: usize = 64 * 1024;
const SLOTS: usize = 32;
pub(super) const CAPACITY: u64 = (SLOT_BYTES * SLOTS) as u64;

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
    pub(super) fn pool(&self, bytes: usize) -> Result<Option<TransferPool<B>>> {
        let mut cached = self.pool.borrow_mut();
        if let Some(pool) = cached.as_ref() {
            anyhow::ensure!(
                !pool.stats().failed,
                "execution owner's transfer staging has a failed submission"
            );
        }
        if bytes == 0 || bytes > SLOT_BYTES {
            return Ok(None);
        }
        if cached.is_none() {
            *cached = Some(TransferPool::new(self.stream.clone(), SLOT_BYTES, SLOTS)?);
        }
        let pool = cached.as_ref().expect("initialized staging pool");
        // Selection and the following transfer submission occur in the same
        // local poll. With every slot busy the caller transfers without this
        // pool, through temporary staging or a read straight into its buffer:
        // the retained cache does not grow and no possibly forgotten lease is
        // waited for.
        Ok((pool.stats().checked_out < SLOTS).then(|| pool.clone()))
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
        assert!(cache.pool(0)?.is_none());
        assert!(cache.pool(SLOT_BYTES + 1)?.is_none());
        assert!(cache.pool.borrow().is_none());
        let first = cache.pool(4)?.expect("small transfer");
        assert_eq!(first.stats().pinned_bytes as u64, CAPACITY);
        let mut held = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            let next = cache.pool(8)?.expect("available cached slot");
            assert!(first.shares_memory(&next));
            held.push(next.acquire(8)?);
        }
        assert_eq!(first.stats().checked_out, SLOTS);
        assert!(cache.pool(4)?.is_none(), "full cache must not grow or wait");
        drop(held.pop());
        let reused = cache.pool(SLOT_BYTES)?.expect("returned slot");
        assert!(first.shares_memory(&reused));
        assert_eq!(reused.stats().pinned_bytes as u64, CAPACITY);
        let returned = reused.acquire(SLOT_BYTES)?;
        assert!(cache.pool(4)?.is_none(), "reused slot restores the retained limit");
        drop((held, returned, first, reused, stream, device));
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
