//! One generated fixed-layout queue for the pooled-owner Box. Numerical backing
//! is released by PooledAllocation::drop before the unused slot enters the cache.
use super::PooledAllocation;
crate::tls_pool!(pub PooledBox, PoolCache = Box<PooledAllocation>);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::Allocation;
    use crate::{
        CpuAllocation,
        DeviceRef,
        TensorPool,
    };
    use std::cell::RefCell;
    fn empty() -> PooledAllocation {
        PooledAllocation::unpooled(Allocation::Cpu(CpuAllocation::new(0, 8).unwrap()))
    }
    #[test]
    fn fixed_record_cache_is_bounded_and_drops_values_before_caching_slots() {
        PoolCache::set_enabled(true);
        PoolCache::clear();
        let boxes = (0..600).map(|_| Box::new_in(empty(), PoolCache)).collect::<Vec<_>>();
        drop(boxes);
        assert_eq!(PoolCache::cached_blocks(), 512);
        PoolCache::clear();
        let pool = TensorPool::new(4096);
        let weak = std::rc::Rc::downgrade(&pool.0);
        let value = Box::new_in(pool.acquire(72, DeviceRef::Cpu).unwrap(), PoolCache);
        drop(value);
        assert_eq!(pool.stats().cached_bytes, 72);
        drop(pool);
        assert!(weak.upgrade().is_none());
        assert_eq!(PoolCache::cached_blocks(), 1);
        PoolCache::set_enabled(false);
        assert_eq!(PoolCache::cached_blocks(), 0);
        drop(Box::new_in(empty(), PoolCache));
        assert_eq!(PoolCache::cached_blocks(), 0);
        PoolCache::set_enabled(true);
        assert_eq!(
            size_of::<Box<PooledAllocation, PoolCache>>(),
            size_of::<Box<PooledAllocation>>()
        );
    }
    #[test]
    fn reentrant_allocation_and_late_tls_drop_fall_back_without_leaking() {
        PoolCache::set_enabled(true);
        PoolCache::clear();
        <PoolCache as crate::cache::__private::CacheSpec>::cache().with(|cache| {
            let held = cache.borrow_mut();
            drop(Box::new_in(empty(), PoolCache));
            drop(held);
            assert_eq!(PoolCache::cached_blocks(), 0);
        });
        std::thread::spawn(|| {
            thread_local! {static LATE:RefCell<Option<Box<PooledAllocation,PoolCache>>>=const{RefCell::new(None)};}
            LATE.with(|value| assert!(value.borrow().is_none())); // Destroyed after CACHE.
            PoolCache::set_enabled(true);
            drop(Box::new_in(empty(), PoolCache));
            LATE.with(|value| *value.borrow_mut() = Some(Box::new_in(empty(), PoolCache)));
            drop(Box::new_in(empty(), PoolCache));
        })
        .join()
        .unwrap();
    }
}
