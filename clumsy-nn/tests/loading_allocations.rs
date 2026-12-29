//! Allocation-size and prefix-clone regressions, independent of timing.
use clumsy_nn::*;
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
};
struct Count;
thread_local! {static ACTIVE:Cell<bool>=const{Cell::new(false)};static COUNTS:Cell<[usize;3]>=const{Cell::new([0;3])};static LIVE_MIB:Cell<isize>=const{Cell::new(0)};}
fn note(bytes: usize) {
    if ACTIVE.try_with(Cell::get).unwrap_or(false) {
        let _ = COUNTS.try_with(|c| {
            let mut n = c.get();
            n[0] += 1;
            n[1] = n[1].max(bytes);
            n[2] += usize::from(bytes == 1 << 20);
            c.set(n);
        });
    }
}
fn live(bytes: usize, change: isize) {
    if bytes == 1 << 20 && ACTIVE.try_with(Cell::get).unwrap_or(false) {
        let _ = LIVE_MIB.try_with(|n| n.set(n.get() + change));
    }
}
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note(l.size());
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            live(l.size(), 1);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note(l.size());
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            live(l.size(), 1);
        }
        p
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note(n);
        let p = unsafe { System.realloc(p, l, n) };
        if !p.is_null() {
            live(l.size(), -1);
            live(n, 1);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        live(l.size(), -1);
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOCATOR: Count = Count;
async fn measured<T>(f: impl AsyncFnOnce() -> T) -> (T, [usize; 3]) {
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            ACTIVE.with(|v| v.set(false));
        }
    }
    COUNTS.with(|c| c.set([0; 3]));
    LIVE_MIB.with(|n| n.set(0));
    ACTIVE.with(|a| a.set(true));
    let stop = Stop;
    let value = f().await;
    drop(stop);
    (value, COUNTS.with(Cell::get))
}
#[clumsy_compute_macros::test]
async fn cloning_a_scoped_builder_allocates_nothing() {
    let vb = VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu).pp("model.layers.17.projection");
    let (_, counts) = measured(async || {
        for _ in 0..1000 {
            let copy = std::hint::black_box(vb.clone());
            assert_eq!(copy.prefix(), vb.prefix());
        }
    })
    .await;
    assert_eq!(counts[0], 0, "cloning a prefix must share its string allocation");
}
#[clumsy_compute_macros::test]
async fn existing_weights_do_not_allocate_or_fill_a_discarded_initializer() -> Result<()> {
    const ELEMENTS: usize = (1 << 20) / 4;
    let vb = VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu);
    let original = vb.get(&[ELEMENTS], "gain", Init::Const(3f32.into()).into()).await?;
    let (_, counts) = measured(async || {
        for _ in 0..100 {
            // The wrong-dtype initializer would fail if evaluated. A compatible
            // existing parameter wins before initialization or full-sized allocation.
            let value = vb
                .get(&[ELEMENTS], "gain", Init::Const(9f64.into()).into())
                .await
                .unwrap();
            assert!(value.shares_storage(&original));
        }
    })
    .await;
    assert_eq!(counts[2], 0, "no 1 MiB initializer allocations on a name hit");
    assert_eq!(original.as_slice::<f32>()?[ELEMENTS - 1], 3.);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn safe_file_load_never_allocates_the_whole_checkpoint() -> Result<()> {
    const BYTES: usize = 1 << 20;
    let store = VarStore::new();
    for name in ["a", "b", "c"] {
        store.insert_parameter(name, TensorMut::full(7u8, &[BYTES], &Device::Cpu).await?)?;
    }
    let registry = ModuleRegistry::with_builtins()?;
    let model = Model::build(
        ModelSpec::new(builtin::IDENTITY.spec()?, DType::U8),
        store,
        Device::Cpu,
        &registry,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    let path = std::env::temp_dir().join(format!("clumsy-bounded-load-{}.safetensors", std::process::id()));
    struct Remove(std::path::PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _remove = Remove(path.clone());
    model.save(&path).await?;
    drop(model);
    let (inspection, counts) = measured(async || Model::inspect(&path).await).await;
    let inspection = inspection?;
    assert_eq!(inspection.physical_bytes, 3 * BYTES as u64);
    assert_eq!(inspection.reads.payload_bytes, 0);
    assert_eq!(inspection.reads.requested_bytes, 0);
    assert_eq!(counts[2], 0, "header inspection must allocate no tensor payloads");
    assert!(
        counts[1] < BYTES,
        "largest inspection allocation {} is model-sized",
        counts[1]
    );
    let (loaded, counts) =
        measured(async || Model::load(&path, Device::Cpu, LoadMode::Inference, &registry).await).await;
    let loaded = loaded?;
    assert_eq!(loaded.store().get("b")?.as_slice::<u8>()?[BYTES - 1], 7);
    assert!(
        counts[1] <= BYTES,
        "largest allocation {} exceeds one tensor; checkpoint buffering must be bounded",
        counts[1]
    );
    assert_eq!(counts[2], 4, "three owned tensors plus one reused read buffer");
    let (_, counts) = measured(async || loaded.restore(&path).await.unwrap()).await;
    assert!(
        counts[1] <= BYTES,
        "restore must not read the whole checkpoint either: {}",
        counts[1]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn plain_weights_allocate_only_requested_payloads_and_reuse_hits() -> Result<()> {
    use safetensors::{
        Dtype,
        tensor::TensorView,
    };
    const BYTES: usize = 1 << 20;
    let unused = vec![7u8; BYTES];
    let weight = [1f32.to_le_bytes(); 4].concat();
    let path = std::env::temp_dir().join(format!("clumsy-plain-alloc-{}.safetensors", std::process::id()));
    struct Remove(std::path::PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _remove = Remove(path.clone());
    std::fs::write(
        &path,
        safetensors::serialize(
            [
                ("proj.weight", TensorView::new(Dtype::F32, vec![2, 2], &weight)?),
                ("unused", TensorView::new(Dtype::U8, vec![BYTES], &unused)?),
            ],
            None,
        )?,
    )?;
    drop(unused);
    let (vb, counts) =
        measured(async || VarBuilder::from_archive(SourceArchive::open(&path).await.unwrap(), DType::F32, Device::Cpu))
            .await;
    assert!(counts[1] < BYTES);
    assert_eq!(counts[2], 0);
    let (layer, counts) = measured(async || linear_b(2, 2, false, vb.pp("proj")).await).await;
    let layer = layer?;
    assert!(counts[1] < BYTES);
    assert_eq!(counts[2], 0, "unused source payload must not materialize");
    let (_, counts) = measured(async || {
        assert!(vb.get(&[BYTES], "missing", Init::Zeros.into()).await.is_err());
        assert!(vb.get(&[BYTES], "unused", Default::default()).await.is_err()); // U8 source is not F32.
    })
    .await;
    assert!(counts[1] < BYTES);
    assert_eq!(counts[2], 0);
    let raw = vb
        .with_dtype(DType::U8)
        .get(&[BYTES], "unused", Default::default())
        .await?;
    let (_, counts) = measured(async || {
        for _ in 0..100 {
            assert!(
                raw.shares_storage(
                    &vb.with_dtype(DType::U8)
                        .get(&[BYTES], "unused", Default::default())
                        .await
                        .unwrap()
                )
            );
        }
    })
    .await;
    assert_eq!(counts[2], 0, "source hits must not reread or copy a payload");
    drop(vb);
    std::fs::remove_file(&path)?;
    assert_eq!(
        layer
            .forward_single(&Tensor::from_slice(&[2f32, 3.], &[2])?)
            .await?
            .as_slice::<f32>()?,
        [5., 5.]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn logical_discovery_allocates_no_payload_and_acquisition_reuses_the_replica() -> Result<()> {
    const BYTES: usize = 1 << 20;
    let path = std::env::temp_dir().join(format!("clumsy-logical-allocation-{}.safetensors", std::process::id()));
    struct Remove(std::path::PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _remove = Remove(path.clone());
    let bytes = vec![7u8; BYTES];
    let values = ["payload", "unused"].map(|name| {
        (
            name,
            safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![BYTES], &bytes).unwrap(),
        )
    });
    std::fs::write(&path, safetensors::serialize(values, None)?)?;
    let (discovered, counts) = measured(async || -> Result<_> {
        let placement = Placement::new(
            SourceArchive::open(&path).await?,
            vec![PlacementOwner::new("cpu", Device::Cpu, BYTES as u64)],
        )?;
        let weight = placement
            .builder(DType::U8)?
            .with_group("bytes", async |vb| {
                vb.get_weight(&[BYTES], "payload", Default::default()).await
            })
            .await?;
        placement.resolve(Some(&PlacementProfile {
            default_residency: Residency::Deferred,
            ..Default::default()
        }))?;
        Ok((placement, weight.reshape(&[BYTES / 32, 32])?))
    })
    .await;
    let (placement, weight) = discovered?;
    assert_eq!(counts[2], 0);
    assert!(counts[1] < BYTES);
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    let (lease, counts) = measured(async || weight.acquire().await).await;
    let lease = lease?;
    assert_eq!(counts[2], 2, "one reusable source buffer plus one final CPU payload");
    assert_eq!(lease.as_slice::<u8>()?[BYTES - 1], 7);
    lease.finish().await?;
    let (lease, counts) = measured(async || weight.acquire().await).await;
    let lease = lease?;
    assert_eq!(counts[2], 0);
    lease.finish().await?;
    assert_eq!(placement.stats()?.source.payload_bytes, BYTES as u64);
    assert_eq!(placement.stats()?.resident_weight_bytes["cpu"], BYTES as u64);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn retained_pageable_weights_release_oversized_capacity() -> Result<()> {
    use safetensors::{
        Dtype,
        tensor::TensorView,
    };
    const BYTES: usize = 1 << 20;
    let large = vec![7u8; BYTES];
    let small = [9u8; 16];
    let bytes = safetensors::serialize(
        [
            ("large", TensorView::new(Dtype::U8, vec![BYTES], &large)?),
            ("small", TensorView::new(Dtype::U8, vec![16], &small)?),
        ],
        None,
    )?;
    let placement = Placement::new(
        SourceArchive::from_bytes(&bytes)?.into_owned(),
        vec![PlacementOwner::new("cpu", Device::Cpu, BYTES as u64)],
    )?;
    let vb = placement.builder(DType::U8)?;
    let large = vb
        .pp("large")
        .with_group("weight", async |vb| {
            vb.get_weight(&[BYTES], "", Default::default()).await
        })
        .await?;
    let small = vb
        .pp("small")
        .with_group("weight", async |vb| vb.get_weight(&[16], "", Default::default()).await)
        .await?;
    placement.resolve(Some(&PlacementProfile {
        default_residency: Residency::Streamed,
        host_cache_bytes: (BYTES + 16) as u64,
        ..Default::default()
    }))?;
    let (result, _) = measured(async || -> Result<()> {
        let lease = large.acquire().await?;
        assert_eq!(lease.as_slice::<u8>()?[BYTES - 1], 7);
        lease.finish().await?;
        let large_allocations = COUNTS.with(Cell::get)[2];
        let lease = small.acquire().await?;
        assert_eq!(lease.as_slice::<u8>()?, &[9; 16]);
        lease.finish().await?;
        assert_eq!(
            COUNTS.with(Cell::get)[2],
            large_allocations,
            "a small retained weight must not allocate largest-weight staging"
        );
        placement.trim_evictable().await?;
        assert_eq!(placement.stats()?.cache.allocated_bytes, [0]);
        assert_eq!(placement.stats()?.cache.host_bytes, (BYTES + 16) as u64);
        // Source bytes predate measurement and CPU replicas have been released.
        // Only the large retained weight may still own a one-MiB allocation.
        assert_eq!(
            LIVE_MIB.with(Cell::get),
            1,
            "a small retained weight must release the largest-block capacity"
        );
        Ok(())
    })
    .await;
    result
}
