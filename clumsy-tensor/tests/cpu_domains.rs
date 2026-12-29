//! CPU arithmetic and its memory under execution domains: which pool maps a
//! fork, where the output's pages are, where an idle block may return, and
//! that none of it changes a result.
#![cfg(target_os = "linux")]

use clumsy_compute::ops::BinaryOp;
use clumsy_runtime::{
    Backend,
    PoolSelector,
    Runtime,
    pages::{
        PagePlacement,
        PagePolicy,
        Pages,
        page_size,
        placement,
        residency,
    },
    topology::{
        CpuSet,
        Topology,
    },
};
use clumsy_tensor::{
    CpuAllocation,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorPool,
};
use std::{
    mem::MaybeUninit,
    sync::{
        Mutex,
        MutexGuard,
        PoisonError,
    },
    thread,
};

const MIN_ELEMENTS: usize =
    clumsy_compute::clumsy_config_literal!("clumsy.cpu.parallel.min_elements", [2..=9223372036854775807], 262144);
/// Largest threshold these tests allocate around. A build configured to keep
/// larger work inline has no fork to observe here.
const LARGEST_TESTED: usize = 1 << 24;
/// The operand value at which the probing operation acts.
const MARK: f32 = -1.0;

/// Open domains claim cores for the whole process, so these tests take turns.
fn turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

fn domain(cpus: CpuSet) -> clumsy_runtime::RuntimeBuilder {
    Runtime::builder().backend(Backend::Poll).cpus(cpus)
}

/// The memory nodes a domain here can place its blocks on, with the CPUs of each. None on
/// a system that describes no node, and none where the kernel denies this process the calls
/// that place a page, as a sandbox may: a domain that asks for a placement is refused there
/// when it is built, and as a denial.
fn placed_nodes() -> Box<[(u32, CpuSet)]> {
    let nodes = Topology::snapshot().usable_memory_nodes();
    let Some((node, cpus)) = nodes.first() else {
        return nodes;
    };
    match Pages::map(page_size(), 1, PagePolicy::Bind, &[*node]) {
        Ok(_) => nodes,
        Err(denied) => {
            assert_eq!(denied.kind(), std::io::ErrorKind::PermissionDenied, "{denied}");
            let refused = domain(cpus.clone()).memory_policy(PagePolicy::Bind).build().err();
            assert_eq!(
                refused.map(|refused| refused.kind()),
                Some(std::io::ErrorKind::PermissionDenied)
            );
            Box::default()
        }
    }
}

/// Whether the kernel tells this process which memory node a page of its own is on. A
/// sandbox may deny that and still let a block be placed.
fn shown() -> bool {
    let written = 1u8;
    match residency(&raw const written, 1) {
        Ok(_) => true,
        Err(denied) => {
            assert_eq!(denied.kind(), std::io::ErrorKind::PermissionDenied, "{denied}");
            false
        }
    }
}

/// The allowed CPUs as two sets that share no core, when there are two cores.
fn halves() -> Option<(CpuSet, CpuSet)> {
    let topology = Topology::snapshot();
    let mut cores: Vec<CpuSet> = topology
        .cores
        .iter()
        .map(|core| core.intersection(&topology.allowed))
        .filter(|core| !core.is_empty())
        .collect();
    if cores.is_empty() {
        // A machine that describes no cores has one per CPU.
        cores = topology.allowed.iter().map(|cpu| CpuSet::from_iter([cpu])).collect();
    }
    let union = |cores: &[CpuSet]| cores.iter().fold(CpuSet::default(), |all, core| all.union(core));
    let (left, right) = cores.split_at(cores.len() / 2);
    (!left.is_empty()).then(|| (union(left), union(right)))
}

fn ramp(len: usize) -> Vec<f32> {
    (0..len).map(|index| (index % 251) as f32).collect()
}

/// Operands whose arithmetic rounds, and meets signed zeros, infinities, a
/// NaN and subnormals at places that fall anywhere in a share.
fn operands(len: usize) -> (Vec<f32>, Vec<f32>) {
    let special = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MIN_POSITIVE / 2.0,
        f32::MAX,
        1.0e-30,
        -3.0,
        0.1,
    ];
    let pick = |index: usize, every: usize, ordinary: f32| {
        if index.is_multiple_of(every) {
            special[index / every % special.len()]
        } else {
            ordinary
        }
    };
    (
        (0..len)
            .map(|index| pick(index, 97, (index as f32).sin() * 1.0e3 + 0.1 * index as f32))
            .collect(),
        (0..len)
            .map(|index| pick(index, 89, ((index * 7 + 3) as f32).cos() / 3.0))
            .collect(),
    )
}

/// An operation with no kernel of its own: every share maps it element by
/// element.
#[derive(Clone, Copy)]
struct Quotient;
impl BinaryOp<f32> for Quotient {
    type Output = f32;
    fn scalar(&self, a: f32, b: f32) -> f32 {
        a / b
    }
}

/// The output of every forked form: contiguous, transposed, broadcast and
/// stepped packets, through built-in kernels and through a caller's
/// operation.
async fn outputs() -> Result<[Tensor; 6]> {
    let (rows, columns) = (MIN_ELEMENTS.div_ceil(64) * 3 + 1, 64);
    let len = rows * columns;
    let (a, b) = operands(len);
    let row = Tensor::from_vec(b[..columns].to_vec(), &[columns])?;
    let lhs = Tensor::from_vec(a, &[rows, columns])?;
    let rhs = Tensor::from_vec(b, &[rows, columns])?;
    let flat = lhs.reshape(&[len])?;
    let step = DynLayout::strided(&[len / 2], &[2])?;
    let even = flat.view(step.clone(), flat.start_offset())?;
    let odd = flat.view(step, flat.start_offset() + 1)?;
    Ok([
        lhs.add(&rhs).await?,
        lhs.mul(&rhs).await?,
        lhs.map_binary(&rhs, &Quotient).await?,
        lhs.transpose(-2, -1)?.add(&rhs.transpose(-2, -1)?).await?,
        lhs.mul(&row).await?,
        even.mul(&odd).await?,
    ])
}

fn bit_patterns(outputs: &[Tensor]) -> Result<Vec<u32>> {
    let mut bits = Vec::new();
    for output in outputs {
        bits.extend(output.as_slice::<f32>()?.iter().map(|value| value.to_bits()));
    }
    Ok(bits)
}

/// Every forked form, as the bit patterns of its outputs.
async fn bits() -> Result<Vec<u32>> {
    bit_patterns(&outputs().await?)
}

#[test]
fn results_are_the_same_bits_under_every_pool_arrangement() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    let _turn = turn();
    let allowed = &Topology::snapshot().allowed;
    let expected = clumsy_runtime::run(PoolSelector::Inline.scope(bits()))?;
    let same = |what: &str, seen: Vec<u32>| {
        let first = seen.iter().zip(&expected).position(|(seen, expected)| seen != expected);
        assert!(
            first.is_none() && seen.len() == expected.len(),
            "{what} differs from inline at element {first:?}"
        );
    };
    same("ambient Rayon", clumsy_runtime::run(bits())?);
    same(
        "ambient Rayon by name",
        clumsy_runtime::run(PoolSelector::Ambient.scope(bits()))?,
    );

    // One domain over every allowed CPU, at its own worker count and at others.
    let mut whole = domain(allowed.clone()).build()?;
    let capacity = whole
        .domain()
        .expect("a runtime given CPUs is a domain")
        .budget()
        .capacity;
    same("a domain of one worker per core", whole.block_on(bits())?);
    same(
        "inline inside a domain",
        whole.block_on(PoolSelector::Inline.scope(bits()))?,
    );
    drop(whole);
    for workers in [1, 2, 3, 7].into_iter().filter(|&workers| workers <= capacity) {
        let mut runtime = domain(allowed.clone()).pool_workers(workers).build()?;
        same(&format!("a domain of {workers} workers"), runtime.block_on(bits())?);
    }

    // Two domains side by side: each on its own, and one asking the other.
    if let Some((left, right)) = halves() {
        let mut left = domain(left).build()?;
        let mut right = domain(right).build()?;
        same("the left of two domains", left.block_on(bits())?);
        same("the right of two domains", right.block_on(bits())?);
        let other = PoolSelector::Bound(right.domain().expect("a domain").clone());
        same("work bound to the other domain", left.block_on(other.scope(bits()))?);
    }

    // A domain that places its memory maps each of these outputs as pages of
    // its own. Where a value is kept changes no value.
    if let Some((_, cpus)) = placed_nodes().first() {
        for policy in [PagePolicy::Prefer, PagePolicy::Bind] {
            let mut runtime = domain(cpus.clone()).memory_policy(policy).build()?;
            let placed = PagePlacement {
                policy,
                nodes: runtime.domain().expect("a domain").memory_nodes().into(),
            };
            let seen = runtime.block_on(async {
                let outputs = outputs().await?;
                for output in &outputs {
                    let address = output.as_slice::<f32>()?.as_ptr().cast::<u8>();
                    assert_eq!(placement(address)?, placed);
                }
                bit_patterns(&outputs)
            })?;
            same(&format!("a domain that asks for {policy:?}"), seen);
        }
    }
    Ok(())
}

/// Records the thread that maps the marked element: its name and its CPUs.
#[derive(Clone, Copy)]
struct Who(&'static Mutex<Option<(Option<String>, CpuSet)>>);
impl BinaryOp<f32> for Who {
    type Output = f32;
    fn scalar(&self, a: f32, b: f32) -> f32 {
        if a == MARK {
            let cpus = CpuSet::of_current_thread().expect("a thread can read its own CPUs");
            *self.0.lock().unwrap() = Some((thread::current().name().map(String::from), cpus));
        }
        a + b
    }
}

#[test]
fn a_fork_is_mapped_by_the_workers_of_the_selected_domain() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    let _turn = turn();
    static SEEN: Mutex<Option<(Option<String>, CpuSet)>> = Mutex::new(None);
    let mapped = || async {
        let len = MIN_ELEMENTS * 2;
        let mut values = ramp(len);
        values[len / 2] = MARK;
        let lhs = Tensor::from_vec(values, &[len])?;
        let rhs = Tensor::from_vec(vec![1f32; len], &[len])?;
        lhs.map_binary(&rhs, &Who(&SEEN)).await?;
        Ok::<_, clumsy_tensor::Error>(SEEN.lock().unwrap().take().expect("the marked element was mapped"))
    };
    let worker_of = |what: &str, cpus: &CpuSet, (name, seen): (Option<String>, CpuSet)| {
        assert!(
            name.as_deref().is_some_and(|name| name.starts_with("clumsy-pool-")),
            "{what} was mapped by thread {name:?}"
        );
        assert!(seen.is_subset(cpus), "{what} was mapped on CPUs {seen}, outside {cpus}");
    };
    let owner = thread::current().name().map(String::from);
    let (left, right) = match halves() {
        Some((left, right)) => (left, Some(right)),
        None => (Topology::snapshot().allowed.clone(), None),
    };
    let mut home = domain(left.clone()).build()?;
    worker_of("a fork in a domain", &left, home.block_on(mapped())?);
    let (name, _) = home.block_on(PoolSelector::Inline.scope(mapped()))?;
    assert_eq!(name, owner, "inline work left the calling thread");
    if let Some(right) = right {
        let other = domain(right.clone()).build()?;
        let bound = PoolSelector::Bound(other.domain().expect("a domain").clone());
        worker_of(
            "a fork bound to another domain",
            &right,
            home.block_on(bound.scope(mapped()))?,
        );
    }
    Ok(())
}

#[test]
fn a_binding_domain_keeps_its_large_blocks_on_its_own_memory_nodes() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    let _turn = turn();
    // The policy read back from each output is what shows the binding. Where
    // the pages are agrees with it and proves less: the workers that write a
    // forked output are local to the node already, and the thread that
    // writes the smaller one may be.
    let nodes = placed_nodes();
    let shown = !nodes.is_empty() && shown();
    for (node, cpus) in nodes {
        let mut runtime = domain(cpus).memory_policy(PagePolicy::Bind).build()?;
        let nodes = runtime.domain().expect("a domain").memory_nodes().to_vec();
        assert!(nodes.contains(&node), "{nodes:?}");
        let bound = PagePlacement {
            policy: PagePolicy::Bind,
            nodes: nodes.clone().into(),
        };
        let pool = TensorPool::new(64 << 20);
        // 40000 values pass the size at which a block takes pages of its
        // own. Where work forks only above that, this thread maps them.
        let inline = Some(40_000).filter(|&len| len < MIN_ELEMENTS);
        let lengths: Vec<usize> = inline
            .into_iter()
            .chain([(MIN_ELEMENTS * 2 + 17).max(40_000)])
            .collect();
        runtime.block_on(pool.scope(async {
            for &len in &lengths {
                let lhs = Tensor::from_vec(ramp(len), &[len])?;
                let rhs = Tensor::from_vec(ramp(len), &[len])?;
                let mut first = None;
                // The second output takes the first one's idle block: its
                // pages stay where the policy put them.
                for round in 0..2 {
                    let sum = lhs.add(&rhs).await?;
                    let values = sum.as_slice::<f32>()?;
                    let address = values.as_ptr().cast::<u8>();
                    assert_eq!(placement(address)?, bound, "{len} values");
                    if shown {
                        let seen = residency(address, size_of_val(&values[..]))?;
                        assert!(
                            seen.iter().all(|seen| seen.is_some_and(|seen| nodes.contains(&seen))),
                            "{len} values on memory nodes {seen:?}, outside {nodes:?}"
                        );
                    }
                    assert_eq!(*first.get_or_insert(address), address, "round {round} of {len} values");
                }
            }
            Ok::<_, clumsy_tensor::Error>(())
        }))?;
        assert_eq!(pool.stats().hits, lengths.len());
    }
    Ok(())
}

#[test]
fn a_bound_block_first_written_from_another_node_stays_on_its_own() -> Result<()> {
    let _turn = turn();
    let nodes = placed_nodes();
    let [(node, near), (_, far), ..] = &*nodes else {
        // One node leaves no other to write from.
        return Ok(());
    };
    if !shown() {
        // Nothing says where the pages went.
        return Ok(());
    }
    let home = domain(near.clone()).memory_policy(PagePolicy::Bind).build()?;
    let away = domain(far.clone()).build()?;
    let at_home = PoolSelector::Bound(home.domain().expect("a domain").clone());
    let far_away = PoolSelector::Bound(away.domain().expect("a domain").clone());

    const BYTES: usize = 4 << 20;
    let mut block = at_home.sync_scope(|| CpuAllocation::new(BYTES, 16))?;
    assert!(block.owns_pages());
    // SAFETY: the block owns `BYTES` writable bytes that nothing else refers to, and any byte is a valid
    // `MaybeUninit<u8>`.
    let bytes = unsafe { core::slice::from_raw_parts_mut(block.as_mut_ptr().cast::<MaybeUninit<u8>>(), BYTES) };
    // No page exists yet. A worker pinned to the other node's CPUs writes
    // every one first, and first touch would keep them all there.
    let writer = far_away
        .install(|| {
            bytes.fill(MaybeUninit::new(1));
            CpuSet::of_current_thread()
        })
        .expect("the other domain is open")?;
    assert!(writer.is_subset(far), "written from CPUs {writer}, outside {far}");
    let seen = residency(block.as_ptr(), BYTES)?;
    let astray: Vec<_> = seen.iter().filter(|seen| **seen != Some(*node)).collect();
    assert!(
        astray.is_empty(),
        "bound to memory node {node} and written from CPUs {writer}: {} of {} pages are elsewhere, the first on {:?}",
        astray.len(),
        seen.len(),
        astray[0]
    );
    Ok(())
}

#[test]
fn forked_output_stays_on_the_memory_nodes_of_the_allowed_cpus() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    let _turn = turn();
    // Under a mask that leaves out a memory node's CPUs, no thread of the
    // process is local to that node, so first touch puts no page there. On
    // the whole machine every node is allowed and this asks nothing.
    let topology = Topology::snapshot();
    let nodes = topology.memory_nodes_over(&topology.allowed);
    if nodes.is_empty() || !shown() {
        return Ok(());
    }
    let mut runtime = domain(topology.allowed.clone()).build()?;
    runtime.block_on(async {
        let len = MIN_ELEMENTS * 4 + 17;
        let lhs = Tensor::from_vec(ramp(len), &[len])?;
        let rhs = Tensor::from_vec(ramp(len), &[len])?;
        let sum = lhs.add(&rhs).await?;
        let values = sum.as_slice::<f32>()?;
        let seen = residency(values.as_ptr().cast(), size_of_val(&values[..]))?;
        assert!(
            seen.iter().all(|seen| seen.is_some_and(|seen| nodes.contains(&seen))),
            "output on memory nodes {seen:?}, outside {nodes:?}"
        );
        Ok(())
    })
}

#[test]
fn an_idle_block_returns_only_to_work_of_its_home_domain() -> Result<()> {
    let _turn = turn();
    let (cpus, other) = match halves() {
        Some((left, right)) => (left, Some(domain(right).build()?)),
        None => (Topology::snapshot().allowed.clone(), None),
    };
    let mut runtime = domain(cpus).build()?;
    let at_home = PoolSelector::Bound(runtime.domain().expect("a domain").clone());
    let pool = TensorPool::new(1 << 20);
    let cpu = Device::Cpu;
    let address =
        |block: &mut clumsy_tensor::PooledAllocation| Ok::<_, clumsy_tensor::Error>(block.cpu_mut()?.as_ptr());

    let mut block = at_home.clone().sync_scope(|| pool.acquire(4096, cpu.as_ref()))?;
    let home = address(&mut block)?;
    drop(block);
    assert_eq!((pool.stats().misses, pool.stats().cached_blocks), (1, 1));

    // This thread has entered no runtime: its request has no home, so the
    // idle block is not for it, and its own block returns to another bin.
    assert_eq!(pool.allocation_plan(&[4096], cpu.as_ref())?.additional_bytes, 4096);
    let mut homeless = pool.acquire(4096, cpu.as_ref())?;
    assert_ne!(address(&mut homeless)?, home);
    drop(homeless);
    assert_eq!(
        (pool.stats().hits, pool.stats().misses, pool.stats().cached_blocks),
        (0, 2, 2)
    );
    let mut held = None;

    // Another domain is another home, though size and device match.
    if let Some(other) = &other {
        let elsewhere = PoolSelector::Bound(other.domain().expect("a domain").clone());
        let mut away = elsewhere.sync_scope(|| {
            assert_eq!(pool.allocation_plan(&[4096], cpu.as_ref())?.additional_bytes, 4096);
            pool.acquire(4096, cpu.as_ref())
        })?;
        assert_ne!(address(&mut away)?, home);
        // Held until the end, so the bins it leaves are the two above.
        assert_eq!((pool.stats().hits, pool.stats().misses), (0, 3));
        held = Some(away);
    }

    // Bound to the domain, and inside its runtime, the block is at home.
    let mut again = at_home.sync_scope(|| pool.acquire(4096, cpu.as_ref()))?;
    assert_eq!(address(&mut again)?, home);
    drop(again);
    runtime.block_on(async {
        assert_eq!(
            pool.allocation_plan(&[4096, 4096], cpu.as_ref())?.additional_bytes,
            4096
        );
        let mut inside = pool.acquire(4096, cpu.as_ref())?;
        assert_eq!(address(&mut inside)?, home);
        // Ambient Rayon is no domain, whatever runtime the request is in.
        let mut ambient = PoolSelector::Ambient.sync_scope(|| pool.acquire(4096, cpu.as_ref()))?;
        assert_ne!(address(&mut ambient)?, home);
        Ok::<_, clumsy_tensor::Error>(())
    })?;
    assert_eq!(
        (pool.stats().hits, pool.stats().misses),
        (3, 2 + usize::from(held.is_some()))
    );
    Ok(())
}
