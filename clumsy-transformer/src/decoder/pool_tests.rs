use super::*;

fn publish(pool: &BlockPool, parent: Option<usize>, token: u32) -> Result<usize> {
    let slot = pool.allocate()?.slot;
    Ok(pool.publish(
        slot,
        PrefixKey {
            parent: parent.map(|slot| pool.prefix_id(slot)),
            tokens: Box::new([U24::new(token)]),
        },
        parent,
    ))
}

#[test]
fn eviction_drains_cached_chain_without_losing_capacity() -> Result<()> {
    let pool = BlockPool::new(128);
    let mut chain = Vec::new();
    for _ in 0..pool.capacity() {
        chain.push(publish(&pool, chain.last().copied(), 1)?);
    }
    for &slot in &chain {
        pool.release(slot);
    }
    for (allocated, &expected) in chain.iter().rev().enumerate() {
        assert_eq!(pool.available(), pool.capacity() - allocated);
        assert_eq!(pool.allocate()?.slot, expected);
    }
    assert!(pool.allocate().is_err());
    assert!(pool.0.borrow().index.is_empty());
    for slot in chain {
        pool.release(slot);
    }
    assert!(pool.is_pristine());
    assert_eq!(pool.available(), pool.capacity());
    Ok(())
}

#[test]
fn eviction_keeps_age_order_between_leaves() -> Result<()> {
    let pool = BlockPool::new(3);
    let root = publish(&pool, None, 1)?;
    pool.release(root);
    let older = publish(&pool, Some(root), 2)?;
    let newer = publish(&pool, Some(root), 3)?;
    pool.release(older);
    pool.release(newer);
    assert_eq!(pool.allocate()?.slot, older);
    assert_eq!(pool.allocate()?.slot, newer);
    assert_eq!(pool.allocate()?.slot, root);
    assert!(pool.allocate().is_err());
    Ok(())
}

#[test]
fn eviction_fallback_preserves_leases_and_recycled_parent_identity() -> Result<()> {
    let pool = BlockPool::new(3);
    let old_root = publish(&pool, None, 1)?;
    let old_child = publish(&pool, Some(old_root), 2)?;
    let spare = pool.allocate()?;
    let lease = pool.lease(&[old_child as u32])?;
    pool.release(old_child);
    pool.release(old_root);
    assert_eq!(pool.available(), 1);
    let new_root = publish(&pool, None, 3)?;
    assert_eq!(new_root, old_root, "a pinned child must not strand available capacity");
    assert_eq!(pool.references(old_child), 1);
    assert_eq!(pool.0.borrow().blocks[old_child].generation, lease.keys[0].generation);
    let new_child = pool.publish(
        spare.slot,
        PrefixKey {
            parent: Some(pool.prefix_id(new_root)),
            tokens: Box::new([U24::new(4)]),
        },
        Some(new_root),
    );
    pool.release(new_root);
    drop(lease);
    assert_eq!(pool.evict_path(&[old_child]), 1);
    assert_eq!(
        pool.evict_path(&[new_root]),
        0,
        "the old child's removal must not retire the new root's child edge"
    );
    let free = pool.allocate()?;
    assert_eq!(free.slot, old_child, "uncached pages precede cached parents");
    pool.release(new_child);
    assert_eq!(pool.evict_path(&[new_root, new_child]), 2);
    pool.release_key(free);
    assert!(pool.is_pristine());
    assert_eq!(pool.available(), pool.capacity());
    Ok(())
}

#[test]
fn duplicate_publication_and_clear_keep_capacity_accounting_exact() -> Result<()> {
    let pool = BlockPool::new(4);
    let root = publish(&pool, None, 1)?;
    let child = publish(&pool, Some(root), 2)?;
    assert_eq!(publish(&pool, None, 1)?, root);
    assert_eq!(publish(&pool, Some(root), 2)?, child);
    for _ in 0..2 {
        pool.release(root);
        pool.release(child);
    }
    assert_eq!(pool.evict_path(&[root, child]), 2);
    assert!(pool.is_pristine());
    let root = publish(&pool, None, 3)?;
    let child = publish(&pool, Some(root), 4)?;
    let lease = pool.lease(&[root as u32, child as u32])?;
    pool.release(root);
    pool.release(child);
    pool.clear_prefixes();
    assert_eq!(pool.available(), 2);
    let first = pool.allocate()?;
    let second = pool.allocate()?;
    assert!(pool.allocate().is_err());
    drop(lease);
    assert_eq!(pool.available(), 2);
    pool.release_key(first);
    pool.release_key(second);
    assert!(pool.is_pristine());
    assert_eq!(pool.available(), pool.capacity());
    Ok(())
}
