//! Fresh graphs with stable parameters: count real numerical allocations, not
//! merely reissued addresses. The counting allocator matches gradient_destinations.
use clumsy_compute::ops::{
    UMul,
    UPowi,
};
use clumsy_tensor::{
    GradStore,
    Result,
    Tensor,
    TensorPool,
};
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
};
struct Count;
thread_local! {
    static ACTIVE:Cell<bool>=const{Cell::new(false)};
    static BYTES:Cell<usize>=const{Cell::new(0)};
    static ALLOCS:Cell<[usize;2]>=const{Cell::new([0;2])};
}
fn note(bytes: usize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        ALLOCS.with(|c| {
            let mut n = c.get();
            n[0] += 1;
            if BYTES.with(Cell::get) == bytes {
                n[1] += 1;
            }
            c.set(n);
        });
    }
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note(l.size());
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note(l.size());
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note(n);
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOCATOR: Count = Count;
async fn measured(bytes: usize, work: impl AsyncFnOnce()) -> [usize; 2] {
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            ACTIVE.with(|a| a.set(false));
        }
    }
    ALLOCS.with(|a| a.set([0; 2]));
    BYTES.with(|b| b.set(bytes));
    ACTIVE.with(|a| a.set(true));
    let stop = Stop;
    work().await;
    drop(stop);
    ALLOCS.with(Cell::get)
}

#[clumsy_compute_macros::test]
async fn fresh_graphs_reuse_intermediates_without_recycling_leaf_gradients() -> Result<()> {
    const N: usize = 65_537;
    let pool = TensorPool::new(N * 4 * 8);
    let mut gradients = GradStore::with_pool(pool.clone());
    let x = Tensor::from_vec(vec![2f32; N], &[N])?.with_grad()?;
    let seed = Tensor::from_vec(vec![1f32; N], &[N])?;
    let mut address = None;
    for pass in 0..5 {
        gradients.reset();
        let root = x
            .apply(UMul(3f32))
            .await?
            .apply(UPowi(3))
            .await?
            .apply(UMul(2f32))
            .await?;
        let counts = measured(N * 4, async || {
            root.backward_into(Some(&seed), &mut gradients).await.unwrap()
        })
        .await;
        let values = gradients.get(&x).unwrap().unwrap().as_slice::<f32>()?;
        assert!(values.iter().all(|&v| v == 648.));
        if let Some(address) = address {
            assert_eq!(values.as_ptr(), address);
        } else {
            address = Some(values.as_ptr());
        }
        if pass > 0 {
            assert_eq!(counts[1], 0, "fresh TensorIds must reuse idle backing");
        }
        println!(
            "FRESH_GRAPH_POOL pass={pass} allocations={counts:?} stats={:?}",
            pool.stats()
        );
    }
    let before = pool.stats();
    gradients.reset();
    assert_eq!(pool.stats(), before, "reset must not return live leaf values");
    pool.clear();
    assert_eq!(pool.stats().cached_bytes, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn shared_intermediate_accumulation_reuses_copies_and_direct_destinations() -> Result<()> {
    const N: usize = 65_537;
    let pool = TensorPool::new(N * 4 * 8);
    let mut gradients = GradStore::with_pool(pool.clone());
    let x = Tensor::from_vec(vec![2f32; N], &[N])?.with_grad()?;
    let seed = Tensor::from_vec(vec![1f32; N], &[N])?;
    for pass in 0..4 {
        gradients.reset();
        let middle = x.apply(UMul(3f32)).await?;
        let root = middle
            .apply(UPowi(3))
            .await?
            .add(&middle.apply(UMul(2f32)).await?)
            .await?;
        let counts = measured(N * 4, async || {
            root.backward_into(Some(&seed), &mut gradients).await.unwrap()
        })
        .await;
        assert_eq!(gradients.get(&x).unwrap().unwrap().as_slice::<f32>()?, [330f32; N]);
        if pass > 0 {
            assert_eq!(counts[1], 0);
        }
        root.backward_into(Some(&seed), &mut gradients).await?;
        assert_eq!(gradients.get(&x).unwrap().unwrap().as_slice::<f32>()?, [660f32; N]);
    }
    assert!(pool.stats().hits > 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn alternating_batch_shapes_keep_exact_byte_buckets_warm() -> Result<()> {
    let pool = TensorPool::new(4 * 1024 * 1024);
    let mut gradients = GradStore::with_pool(pool.clone());
    let x = Tensor::from_slice(&[2f32], &[])?.with_grad()?;
    for pass in 0..6 {
        for n in [65_537usize, 32_771] {
            gradients.reset();
            let root = x.broadcast_as(&[n])?.apply(UMul(3f32)).await?.apply(UPowi(2)).await?;
            let seed = Tensor::from_vec(vec![1f32; n], &[n])?;
            let counts = measured(n * 4, async || {
                root.backward_into(Some(&seed), &mut gradients).await.unwrap()
            })
            .await;
            assert_eq!(gradients.get(&x).unwrap().unwrap().as_slice::<f32>()?, [36. * n as f32]);
            if pass > 0 {
                assert_eq!(counts[1], 0, "alternating shapes need not flush the other size");
            }
            assert!(pool.stats().cached_bytes <= pool.limit());
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn different_gradient_dtypes_reuse_bytes_but_never_share_live_values() -> Result<()> {
    let pool = TensorPool::new(1 << 20);
    let mut gradients = GradStore::with_pool(pool.clone());
    let a = Tensor::from_vec(vec![2f32; 8192], &[8192])?.with_grad()?;
    let b = Tensor::from_vec(vec![3f64; 4096], &[4096])?.with_grad()?;
    a.apply(UMul(3f32))
        .await?
        .apply(UPowi(2))
        .await?
        .backward_into(None, &mut gradients)
        .await?;
    let before = pool.stats();
    b.apply(UMul(2f64))
        .await?
        .apply(UPowi(3))
        .await?
        .backward_into(None, &mut gradients)
        .await?;
    assert!(pool.stats().hits > before.hits);
    assert_eq!(gradients.get(&a).unwrap().unwrap().as_slice::<f32>()?, [36f32; 8192]);
    assert_eq!(gradients.get(&b).unwrap().unwrap().as_slice::<f64>()?, [216f64; 4096]);
    assert!(
        !gradients
            .get(&a)
            .unwrap()
            .unwrap()
            .shares_storage(gradients.get(&b).unwrap().unwrap())
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn no_pool_and_zero_budget_remain_valid_controls() -> Result<()> {
    const N: usize = 8193;
    let pool = TensorPool::new(0);
    let mut pooled = GradStore::with_pool(pool.clone());
    let mut plain = GradStore::new();
    let x = Tensor::from_vec(vec![2f32; N], &[N])?.with_grad()?;
    let seed = Tensor::from_vec(vec![1f32; N], &[N])?;
    for _ in 0..3 {
        let root = x.apply(UMul(3f32)).await?.apply(UPowi(3)).await?;
        pooled.reset();
        plain.reset();
        root.backward_into(Some(&seed), &mut pooled).await?;
        root.backward_into(Some(&seed), &mut plain).await?;
        assert_eq!(
            pooled.get(&x).unwrap().unwrap().as_slice::<f32>()?,
            plain.get(&x).unwrap().unwrap().as_slice::<f32>()?.as_ref()
        );
    }
    assert_eq!(pool.stats().hits, 0);
    assert_eq!(pool.stats().cached_bytes, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn warmed_checkout_return_allocates_no_host_metadata() -> Result<()> {
    let pool = TensorPool::new(1 << 20);
    drop(pool.acquire(65_536, clumsy_tensor::Device::Cpu.as_ref())?);
    let counts = measured(65_536, async || {
        for _ in 0..1000 {
            drop(pool.acquire(65_536, clumsy_tensor::Device::Cpu.as_ref()).unwrap());
        }
    })
    .await;
    assert_eq!(counts, [0, 0]);
    assert_eq!(pool.stats().hits, 1000);
    Ok(())
}
