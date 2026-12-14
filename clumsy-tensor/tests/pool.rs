//! Owned byte reuse, not tensor-value caching. Public initialization uses the
//! unsafe output-buffer boundary only after every typed element has been written.
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
    TensorPool,
};

#[test]
fn exact_bytes_can_change_dtype_and_shape_without_reallocating() -> Result<()> {
    let pool = TensorPool::new(4096);
    let mut block = pool.acquire(256, Device::Cpu.as_ref())?;
    let address = block.cpu_mut()?.as_mut_ptr();
    unsafe {
        address.cast::<f32>().write_bytes(0, 64);
    }
    let tensor = Tensor::from_storage(
        unsafe { block.into_storage::<f32>()? },
        clumsy_tensor::DynLayout::contiguous(&[8, 8])?,
        0,
    )?;
    drop(tensor);
    assert_eq!(pool.stats().cached_bytes, 256);
    let mut block = pool.acquire(256, Device::Cpu.as_ref())?;
    assert_eq!(block.cpu_mut()?.as_mut_ptr(), address);
    unsafe {
        for i in 0..64 {
            address.cast::<u32>().add(i).write(i as u32);
        }
    }
    let tensor = Tensor::from_storage(
        unsafe { block.into_storage::<u32>()? },
        clumsy_tensor::DynLayout::contiguous(&[64])?,
        0,
    )?;
    assert_eq!(tensor.as_slice::<u32>()?[63], 63);
    assert_eq!(pool.stats().hits, 1);
    Ok(())
}

#[test]
fn live_views_and_borrows_keep_backing_out_of_the_free_list() -> Result<()> {
    let pool = TensorPool::new(4096);
    let mut block = pool.acquire(256, Device::Cpu.as_ref())?;
    let address = block.cpu_mut()?.as_mut_ptr();
    unsafe {
        address.write_bytes(0, 256);
    }
    let tensor = Tensor::from_storage(
        unsafe { block.into_storage::<f32>()? },
        clumsy_tensor::DynLayout::contiguous(&[8, 8])?,
        0,
    )?;
    let clone = tensor.clone();
    let view = tensor.reshape(&[4, 16])?;
    drop(tensor);
    drop(clone);
    assert_eq!(pool.stats().cached_blocks, 0);
    let mut other = pool.acquire(256, Device::Cpu.as_ref())?;
    assert_ne!(other.cpu_mut()?.as_mut_ptr(), address);
    let read = view.as_slice::<f32>()?;
    assert_eq!(read.len(), 64);
    drop(other);
    assert!(read.iter().all(|&v| v == 0.));
    drop(read);
    drop(view);
    assert_eq!(pool.stats().cached_blocks, 2);
    pool.clear();
    assert_eq!(pool.stats().cached_bytes, 0);
    Ok(())
}

#[test]
fn exact_size_and_original_alignment_are_part_of_compatibility() -> Result<()> {
    let pool = TensorPool::new(4096);
    let mut first = pool.adopt_cpu(clumsy_tensor::CpuAllocation::new(256, 64)?);
    let address = first.cpu_mut()?.as_mut_ptr();
    drop(first);
    let different = pool.acquire(128, Device::Cpu.as_ref())?;
    assert_eq!(pool.stats().hits, 0);
    let mut first = pool.acquire(256, Device::Cpu.as_ref())?;
    assert_eq!(first.cpu_mut()?.as_mut_ptr(), address);
    assert_eq!(
        first.cpu_mut()?.layout().align(),
        64,
        "retain the original deallocation Layout"
    );
    assert_eq!(pool.stats().hits, 1);
    drop((first, different));
    assert_eq!(pool.stats().cached_bytes, 384);
    Ok(())
}

#[test]
fn hits_never_clear_bytes_and_failed_writers_return_only_backing() -> Result<()> {
    use std::panic::{
        AssertUnwindSafe,
        catch_unwind,
    };
    let pool = TensorPool::new(4096);
    let mut first = pool.acquire(256, Device::Cpu.as_ref())?;
    let address = first.cpu_mut()?.as_mut_ptr();
    unsafe {
        address.write_bytes(0xa5, 256);
    }
    drop(first);
    let mut same = pool.acquire(256, Device::Cpu.as_ref())?;
    assert_eq!(same.cpu_mut()?.as_mut_ptr(), address);
    // This test established complete byte initialization on that exact backing.
    assert!(unsafe { same.cpu_mut()?.slice::<u8>() }.iter().all(|&b| b == 0xa5));
    drop(same);
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let mut lease = pool.acquire(256, Device::Cpu.as_ref()).unwrap();
            unsafe {
                lease.cpu_mut().unwrap().as_mut_ptr().write(0xff);
            }
            panic!("intentional unpublished writer failure");
        }))
        .is_err()
    );
    assert_eq!(pool.stats().cached_bytes, 256);
    let mut next = pool.acquire(256, Device::Cpu.as_ref())?;
    unsafe {
        next.cpu_mut()?.as_mut_ptr().write_bytes(0, 256);
    }
    let storage = unsafe { next.into_storage::<u32>()? };
    let tensor = Tensor::from_storage(storage, clumsy_tensor::DynLayout::contiguous(&[64])?, 0)?;
    assert_eq!(tensor.as_slice::<u32>()?, [0; 64]);
    Ok(())
}

#[test]
fn idle_budget_and_block_bound_do_not_invalidate_live_allocations() -> Result<()> {
    let pool = TensorPool::new(256);
    let clone = pool.clone();
    let a = pool.acquire(128, Device::Cpu.as_ref())?;
    let b = pool.acquire(256, Device::Cpu.as_ref())?;
    drop(a);
    drop(b);
    assert_eq!(pool.stats().cached_bytes, 128);
    let mut live = pool.acquire(128, Device::Cpu.as_ref())?;
    unsafe {
        live.cpu_mut()?.as_mut_ptr().write_bytes(0, 128);
    }
    pool.clear();
    assert_eq!(clone.stats().cached_bytes, 0);
    assert_eq!(unsafe { live.cpu_mut()?.slice::<u32>() }, [0; 32]);
    pool.set_limit(0);
    drop(live);
    assert_eq!(pool.stats().cached_bytes, 0);
    pool.set_limit(4096);
    let mut blocks = Vec::new();
    for _ in 0..256 {
        blocks.push(pool.acquire(8, Device::Cpu.as_ref())?);
    }
    drop(blocks);
    assert_eq!(pool.stats().cached_blocks, 128);
    assert_eq!(pool.stats().cached_bytes, 1024);
    pool.trim_to(33);
    assert!(pool.stats().cached_bytes <= 33);
    Ok(())
}

#[test]
fn invalid_requests_empty_allocations_and_pool_drop_preserve_ownership() -> Result<()> {
    // The header is exactly its parts: the RefCell borrow flag plus the inline
    // CPU owner, the storage format and the read-only flag, padded to 8.
    #[cfg(all(not(any(feature = "cuda", feature = "hip")), target_pointer_width = "64"))]
    assert_eq!(
        size_of::<clumsy_tensor::Storage>(),
        (8 + size_of::<clumsy_tensor::CpuAllocation>() + size_of::<clumsy_tensor::StorageFormat>() + 1)
            .next_multiple_of(8),
        "unpooled headers must not carry a weak return link"
    );
    println!(
        "POOL_OWNER_LAYOUT storage={} cpu={} lease={} pool={} cuda={}",
        size_of::<clumsy_tensor::Storage>(),
        size_of::<clumsy_tensor::CpuAllocation>(),
        size_of::<clumsy_tensor::PooledAllocation>(),
        size_of::<TensorPool>(),
        cfg!(feature = "cuda")
    );
    let pool = TensorPool::new(4096);
    assert!(pool.acquire(usize::MAX, Device::Cpu.as_ref()).is_err());
    let empty = pool.acquire(0, Device::Cpu.as_ref())?;
    let t = Tensor::from_storage(
        unsafe { empty.into_storage::<f64>()? },
        clumsy_tensor::DynLayout::contiguous(&[0])?,
        0,
    )?;
    assert!(t.as_slice::<f64>()?.is_empty());
    drop(t);
    assert_eq!(pool.stats(), clumsy_tensor::PoolStats::default());
    let mut bad = pool.acquire(3, Device::Cpu.as_ref())?;
    unsafe {
        bad.cpu_mut()?.as_mut_ptr().write_bytes(0, 3);
    }
    assert!(unsafe { bad.into_storage::<u32>() }.is_err()); // Validation fails before publication.
    let mut lease = pool.acquire(64, Device::Cpu.as_ref())?;
    unsafe {
        lease.cpu_mut()?.as_mut_ptr().write_bytes(0, 64);
    }
    let t = Tensor::from_storage(
        unsafe { lease.into_storage::<u32>()? },
        clumsy_tensor::DynLayout::contiguous(&[16])?,
        0,
    )?;
    drop(pool);
    assert_eq!(t.as_slice::<u32>()?, [0; 16]);
    drop(t);
    Ok(())
}

#[test]
fn mixed_sizes_use_their_own_bins_without_alignment_search() -> Result<()> {
    let pool = TensorPool::new(1024 * 1024);
    let mut blocks = Vec::new();
    let mut addresses = Vec::new();
    for i in 1..=128 {
        let mut block = pool.acquire(i * 64, Device::Cpu.as_ref())?;
        addresses.push(block.cpu_mut()?.as_mut_ptr());
        blocks.push(block);
    }
    drop(blocks);
    for i in (1..=128).rev().chain(1..=128) {
        let mut block = pool.acquire(i * 64, Device::Cpu.as_ref())?;
        assert_eq!(block.cpu_mut()?.as_mut_ptr(), addresses[i - 1]);
    }
    assert_eq!(pool.stats().hits, 256);
    assert_eq!(pool.stats().misses, 128);
    pool.clear();
    assert_eq!(pool.stats().cached_blocks, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn saved_graph_values_prevent_recycling_until_the_graph_releases_them() -> Result<()> {
    let pool = TensorPool::new(4096);
    let mut block = pool.acquire(256, Device::Cpu.as_ref())?;
    unsafe {
        for i in 0..64 {
            block.cpu_mut()?.as_mut_ptr().cast::<f32>().add(i).write(2.);
        }
    }
    let tensor = Tensor::from_storage(
        unsafe { block.into_storage::<f32>()? },
        clumsy_tensor::DynLayout::contiguous(&[64])?,
        0,
    )?;
    let x = tensor.with_grad()?;
    drop(tensor);
    let y = x.apply(clumsy_compute::ops::UPowi(3)).await?;
    drop(x);
    assert_eq!(pool.stats().cached_blocks, 0);
    let gradients = y.backward().await?;
    assert_eq!(gradients.len().unwrap(), 1);
    drop(y);
    assert_eq!(pool.stats().cached_blocks, 1);
    Ok(())
}
