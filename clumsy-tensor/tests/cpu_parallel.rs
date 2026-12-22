//! Calibrated built-ins and fixed-threshold callbacks share the same fork barrier.
use clumsy_compute::{
    execution::{
        Share,
        share,
    },
    ops::{
        BinaryOp,
        Policy,
        UnaryOp,
    },
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::{
    self,
    fma::Fma,
};
use clumsy_tensor::{
    DynLayout,
    Result,
    Tensor,
    TensorError,
    TensorMut,
    TensorPool,
};
use std::{
    cell::Cell,
    future::Future,
    sync::{
        Mutex,
        atomic::{
            AtomicBool,
            AtomicUsize,
            Ordering,
        },
    },
    task::{
        Context,
        Poll,
        Waker,
    },
    thread::{
        self,
        ThreadId,
    },
    time::{
        Duration,
        Instant,
    },
};

const MIN_ELEMENTS: usize =
    clumsy_compute::clumsy_config_literal!("clumsy.cpu.parallel.min_elements", [2..=9223372036854775807], 262144);
/// Largest threshold these tests allocate around. A build configured to keep
/// larger work inline has no fork to observe here.
const LARGEST_TESTED: usize = 1 << 24;
const WAIT: Duration = Duration::from_secs(10);
/// The operand value at which the probing operations act.
const MARK: f32 = -1.0;

fn ramp(len: usize) -> Vec<f32> {
    (0..len).map(|index| (index % 251) as f32).collect()
}

fn until(what: &str, mut ready: impl FnMut() -> bool) {
    let start = Instant::now();
    while !ready() {
        assert!(start.elapsed() < WAIT, "timed out waiting for {what}");
        thread::yield_now();
    }
}

#[test]
fn results_match_inline_arithmetic_on_both_sides_of_the_threshold() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    clumsy_runtime::run(async {
        for len in [MIN_ELEMENTS - 1, MIN_ELEMENTS, MIN_ELEMENTS * 3 + 17] {
            let (a, b) = (ramp(len), ramp(len + 7)[7..].to_vec());
            let lhs = Tensor::from_vec(a.clone(), &[len])?;
            let rhs = Tensor::from_vec(b.clone(), &[len])?;
            let sum = lhs.add(&rhs).await?;
            let product = lhs.mul(&rhs).await?;
            let (sum, product) = (sum.as_slice::<f32>()?, product.as_slice::<f32>()?);
            for index in 0..len {
                assert_eq!(
                    sum[index].to_bits(),
                    (a[index] + b[index]).to_bits(),
                    "add {len} at {index}"
                );
                assert_eq!(
                    product[index].to_bits(),
                    (a[index] * b[index]).to_bits(),
                    "mul {len} at {index}"
                );
            }
        }
        Ok(())
    })
}

#[test]
fn transposed_stepped_and_broadcast_views_match_inline_arithmetic() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    clumsy_runtime::run(async {
        // Below the threshold the same views map inline; from it on they fork.
        // A threshold of at most 64 elements leaves no smaller matrix: both sizes fork.
        for rows in [(MIN_ELEMENTS.div_ceil(64) - 1).max(1), MIN_ELEMENTS.div_ceil(64) + 3] {
            let (columns, len) = (64, rows * 64);
            let (a, b) = (ramp(len), ramp(len + 7)[7..].to_vec());
            let lhs = Tensor::from_vec(a.clone(), &[rows, columns])?;
            let rhs = Tensor::from_vec(b.clone(), &[rows, columns])?;

            let sum = lhs.transpose(-2, -1)?.add(&rhs.transpose(-2, -1)?).await?;
            let sum = sum.as_slice::<f32>()?;
            for (index, value) in sum.iter().enumerate() {
                let source = index % rows * columns + index / rows;
                assert_eq!(
                    value.to_bits(),
                    (a[source] + b[source]).to_bits(),
                    "transposed {len} at {index}"
                );
            }

            let row = Tensor::from_vec(b[..columns].to_vec(), &[columns])?;
            let product = lhs.mul(&row).await?;
            let product = product.as_slice::<f32>()?;
            for (index, value) in product.iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    (a[index] * b[index % columns]).to_bits(),
                    "broadcast {len} at {index}"
                );
            }

            let pairs = ramp(2 * len);
            let flat = Tensor::from_vec(pairs.clone(), &[2 * len])?;
            let step = DynLayout::strided(&[len], &[2])?;
            let even = flat.view(step.clone(), flat.start_offset())?;
            let odd = flat.view(step, flat.start_offset() + 1)?;
            let sum = even.add(&odd).await?;
            let sum = sum.as_slice::<f32>()?;
            for (index, value) in sum.iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    (pairs[2 * index] + pairs[2 * index + 1]).to_bits(),
                    "stepped {len} at {index}"
                );
            }
        }
        Ok(())
    })
}

#[test]
fn an_offset_view_forks_from_its_own_start() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    clumsy_runtime::run(async {
        let len = MIN_ELEMENTS * 2;
        let wide = Tensor::from_vec((0..len as u64 + 5).collect::<Vec<u64>>(), &[len + 5])?;
        let view = wide.narrow(0, 5, len)?;
        let ones = Tensor::from_vec(vec![1u64; len], &[len])?;
        let shifted = view.add(&ones).await?;
        let shifted = shifted.as_slice::<u64>()?;
        assert!(
            shifted
                .iter()
                .enumerate()
                .all(|(index, &value)| value == index as u64 + 6)
        );
        Ok(())
    })
}

#[derive(Clone, Copy)]
struct Count {
    caller: ThreadId,
    inline: bool,
    calls: &'static AtomicUsize,
}
impl UnaryOp<u32> for Count {
    type Output = u64;
    fn unswitch<R>(&self, run: impl FnOnce(&Self) -> R) -> R {
        assert_eq!(share(), Share::WHOLE, "configuration inherited a worker share");
        assert_eq!(thread::current().id() == self.caller, self.inline);
        run(self)
    }
    fn scalar(&self, x: u32) -> u64 {
        assert_eq!(share(), Share::WHOLE, "arithmetic inherited a worker share");
        self.calls.fetch_add(1, Ordering::Relaxed);
        u64::from(x) * 3
    }
}

#[test]
fn advertising_add_does_not_grant_permission_to_replay() -> Result<()> {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    #[derive(Clone, Copy)]
    struct CountAdd;
    impl BinaryOp<f32> for CountAdd {
        type Output = f32;
        const OP: Option<clumsy_compute::ops::Binary> = Some(clumsy_compute::ops::Binary::Add);
        fn scalar(&self, x: f32, y: f32) -> f32 {
            CALLS.fetch_add(1, Ordering::Relaxed);
            x + y
        }
    }
    clumsy_runtime::run(async {
        let len = 8193;
        let x = Tensor::from_vec(vec![3f32; len], &[len])?;
        for _ in 0..2 {
            let sum = x.map_binary(&x, &CountAdd).await?;
            assert_eq!(CALLS.swap(0, Ordering::Relaxed), len);
            assert!(sum.as_slice::<f32>()?.iter().all(|&value| value == 6.0));
        }
        Ok(())
    })
}

#[test]
fn unary_counts_each_element_once_and_forks_only_flat_shareable_work() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let caller = thread::current().id();
    clumsy_runtime::run(async {
        for (len, stride) in [
            (MIN_ELEMENTS - 1, 1),
            (MIN_ELEMENTS, 1),
            (MIN_ELEMENTS + 17, 1),
            (MIN_ELEMENTS, 2),
        ] {
            let span = len * stride + 1;
            let values = Tensor::from_vec((0..span as u32).collect(), &[span])?;
            let input = values.view(DynLayout::strided(&[len], &[stride])?, 1)?;
            let output = input
                .apply(Count {
                    caller,
                    inline: len < MIN_ELEMENTS || stride != 1,
                    calls: &CALLS,
                })
                .await?;
            assert_eq!(CALLS.swap(0, Ordering::Relaxed), len);
            for (i, &actual) in output.as_slice::<u64>()?.iter().enumerate() {
                assert_eq!(actual, (1 + i * stride) as u64 * 3);
            }
        }
        let (input, _) = marked(MIN_ELEMENTS)?;
        input.apply(Local(Cell::new(Some(caller)))).await?;
        Ok(())
    })
}

#[test]
fn flat_ternary_results_match_scalar_arithmetic_across_the_threshold() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    clumsy_runtime::run(async {
        for len in [MIN_ELEMENTS - 1, MIN_ELEMENTS, MIN_ELEMENTS + 17] {
            let x = Tensor::from_vec(ramp(len + 3), &[len + 3])?.narrow(0, 3, len)?;
            let lo = Tensor::from_vec(vec![17.5f32; len], &[len])?;
            let hi = Tensor::from_vec(vec![201.25f32; len], &[len])?;
            let mask = Tensor::from_vec((0..=1u8).cycle().take(len + 1).collect(), &[len + 1])?.narrow(0, 1, len)?;
            let selected = mask.where_cond(&x, &lo).await?;
            let clamped = x.clamp(&lo, &hi).await?;
            let fused = operation::invoke(Fma(Policy::Full), &[x, lo, hi]).await?;
            let selected = selected.as_slice::<f32>()?;
            let clamped = clamped.as_slice::<f32>()?;
            let fused = fused.as_slice::<f32>()?;
            for i in 0..len {
                let x = ((i + 3) % 251) as f32;
                assert_eq!(selected[i], if i % 2 == 0 { x } else { 17.5 });
                assert_eq!(clamped[i], x.clamp(17.5, 201.25));
                assert_eq!(fused[i], x.mul_add(17.5, 201.25));
            }
        }
        Ok(())
    })
}

// A one-worker domain lets us queue a launch without racing its completion.
// After shutdown the very same selector rejects forks, but not inline work.
#[cfg(target_os = "linux")]
#[test]
fn ternary_forks_hold_all_grants_and_only_flat_large_calls_need_the_pool() -> Result<()> {
    use clumsy_runtime::{
        Backend,
        PoolSelector,
        RayonError,
        Runtime,
        topology::Topology,
    };

    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    let mut runtime = Runtime::builder()
        .backend(Backend::Poll)
        .cpus(Topology::snapshot().allowed.clone())
        .pool_workers(1)
        .build()?;
    let bound = PoolSelector::Bound(runtime.domain().unwrap().clone());
    let len = MIN_ELEMENTS;
    let mut x = TensorMut::from_vec(ramp(len), &[len])?;
    let mut lo = TensorMut::from_vec(vec![1f32; len], &[len])?;
    let mut hi = TensorMut::from_vec(vec![3f32; len], &[len])?;
    let inputs = [x.to_tensor(), lo.to_tensor(), hi.to_tensor()];
    static BUSY: AtomicBool = AtomicBool::new(false);
    static DONE: AtomicBool = AtomicBool::new(false);
    let worker = clumsy_runtime::fork_rayon_on(&bound, 1, 1, |_, _| {
        BUSY.store(true, Ordering::Release);
        until("queued clamp cancellation", || DONE.load(Ordering::Acquire));
    });
    until("the domain worker", || BUSY.load(Ordering::Acquire));
    runtime.block_on(async {
        let mut op = Box::pin(inputs[0].clamp(&inputs[1], &inputs[2]));
        assert!(op.as_mut().poll(&mut Context::from_waker(Waker::noop())).is_pending());
        for value in [&mut x, &mut lo, &mut hi] {
            let err = value.fill(4f32).await.expect_err("queued clamp lost a read grant");
            assert!(matches!(
                err.downcast_ref::<TensorError>(),
                Some(TensorError::StorageBorrow)
            ));
        }
        drop(op);
        DONE.store(true, Ordering::Release);
        worker.await?;
        for value in [&mut x, &mut lo, &mut hi] {
            value.fill(4f32).await?;
        }
        Ok::<_, clumsy_tensor::Error>(())
    })?;
    drop(runtime);

    clumsy_runtime::run(bound.scope(async {
        for len in [MIN_ELEMENTS - 1, MIN_ELEMENTS, MIN_ELEMENTS + 17] {
            let mask = Tensor::from_vec(vec![1u8; len], &[len])?;
            let value = Tensor::from_vec(ramp(len), &[len])?;
            let scalar = Tensor::from_slice(&[2f32], &[])?;
            for third in [&value, &scalar] {
                let args = [value.clone(), value.clone(), third.clone()];
                for result in [
                    mask.where_cond(&value, third).await,
                    value.clamp(&value, third).await,
                    operation::invoke(Fma(Policy::Full), &args).await,
                ] {
                    if len >= MIN_ELEMENTS && third.numel() == len {
                        let err = result.expect_err("a flat forward did not submit a fork");
                        assert!(
                            matches!(err.downcast_ref::<RayonError>(), Some(RayonError::PoolGone)),
                            "{err:#}"
                        );
                    } else {
                        result?;
                    }
                }
            }
        }
        Ok(())
    }))
}

/// Records the thread that maps the marked element.
#[derive(Clone, Copy)]
struct Where(&'static Mutex<Option<ThreadId>>);
impl BinaryOp<f32> for Where {
    type Output = f32;
    fn scalar(&self, a: f32, b: f32) -> f32 {
        if a == MARK {
            *self.0.lock().unwrap() = Some(thread::current().id());
        }
        a + b
    }
}

/// The same probe with state of its own, which workers cannot share.
struct Local(Cell<Option<ThreadId>>);
impl UnaryOp<f32> for Local {
    type Output = f32;
    fn scalar(&self, a: f32) -> f32 {
        if a == MARK {
            assert_eq!(self.0.get(), Some(thread::current().id()));
        }
        a
    }
}
impl BinaryOp<f32> for Local {
    type Output = f32;
    fn scalar(&self, a: f32, b: f32) -> f32 {
        if a == MARK {
            self.0.set(Some(thread::current().id()));
        }
        a + b
    }
}

fn marked(len: usize) -> Result<(Tensor, Tensor)> {
    let mut values = ramp(len);
    values[len / 2] = MARK;
    Ok((
        Tensor::from_vec(values, &[len])?,
        Tensor::from_vec(vec![1f32; len], &[len])?,
    ))
}

#[test]
fn only_large_work_of_a_shareable_operation_with_inline_axes_leaves_the_caller() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    static SEEN: Mutex<Option<ThreadId>> = Mutex::new(None);
    // The thread that mapped the marked element since the last question.
    let mapper = || SEEN.lock().unwrap().take().expect("the marked element was mapped");
    let owner = thread::current().id();
    clumsy_runtime::run(async {
        // A multiple of 128, so the same values also form the views below.
        let len = MIN_ELEMENTS.next_multiple_of(128);
        let (lhs, rhs) = marked(len)?;
        lhs.map_binary(&rhs, &Where(&SEEN)).await?;
        assert_ne!(mapper(), owner, "large shareable work stayed on the caller");

        let (small, ones) = marked(MIN_ELEMENTS - 1)?;
        small.map_binary(&ones, &Where(&SEEN)).await?;
        assert_eq!(mapper(), owner, "work below the threshold left the caller");

        let local = Local(Cell::new(None));
        lhs.map_binary(&rhs, &local).await?;
        assert_eq!(
            local.0.get(),
            Some(owner),
            "an operation with local state left the caller"
        );

        // A broadcast right operand is a strided packet that stores its axes.
        let row = Tensor::from_vec(vec![1f32; 2], &[2])?;
        let matrix = lhs.reshape(&[len / 2, 2])?;
        matrix.map_binary(&row, &Where(&SEEN)).await?;
        assert_ne!(mapper(), owner, "large broadcast work stayed on the caller");

        // Eight axes that cannot merge exceed a packet's own axes: the packet
        // borrows them from this call's preparation, which a fork could outlive.
        let shape = [2, 2, 2, 2, 2, 2, 2, len / 128];
        let reversed = [7, 6, 5, 4, 3, 2, 1, 0];
        let wide = lhs.reshape(&shape)?.permute(&reversed)?;
        let ones = rhs.reshape(&shape)?.permute(&reversed)?;
        wide.map_binary(&ones, &Where(&SEEN)).await?;
        assert_eq!(mapper(), owner, "a packet with borrowed axes left the caller");
        Ok(())
    })
}

/// Holds the marked element until released, and reports its progress.
#[derive(Clone, Copy)]
struct Gate {
    entered: &'static AtomicBool,
    release: &'static AtomicBool,
    left: &'static AtomicBool,
}
impl UnaryOp<f32> for Gate {
    type Output = f32;
    fn scalar(&self, a: f32) -> f32 {
        BinaryOp::scalar(self, a, 1.)
    }
}
impl BinaryOp<f32> for Gate {
    type Output = f32;
    fn scalar(&self, a: f32, b: f32) -> f32 {
        if a == MARK {
            self.entered.store(true, Ordering::SeqCst);
            let start = Instant::now();
            while !self.release.load(Ordering::SeqCst) && start.elapsed() < WAIT {
                thread::yield_now();
            }
            self.left.store(true, Ordering::SeqCst);
        }
        a + b
    }
}

#[test]
fn the_executor_serves_peers_and_refuses_writes_to_an_operand_while_work_is_forked() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    static ENTERED: AtomicBool = AtomicBool::new(false);
    static RELEASE: AtomicBool = AtomicBool::new(false);
    static LEFT: AtomicBool = AtomicBool::new(false);
    let gate = Gate {
        entered: &ENTERED,
        release: &RELEASE,
        left: &LEFT,
    };
    clumsy_runtime::run(async {
        let len = MIN_ELEMENTS;
        let mut values = ramp(len);
        values[len / 2] = MARK;
        let mut source = TensorMut::from_slice(&values, &[len])?;
        let lhs = source.to_tensor();
        let rhs = Tensor::from_vec(vec![1f32; len], &[len])?;
        let peer = clumsy_runtime::spawn(async move {
            // Runs only if the executor is free while the worker is held.
            while !ENTERED.load(Ordering::SeqCst) {
                clumsy_runtime::yield_now().await;
            }
            let refused = source.fill(9f32).await;
            let worker_was_held = !LEFT.load(Ordering::SeqCst);
            RELEASE.store(true, Ordering::SeqCst);
            (refused, worker_was_held, source)
        });
        let sum = lhs.map_binary(&rhs, &gate).await?;
        let (refused, worker_was_held, mut source) = peer.await?;
        assert!(worker_was_held, "the peer ran only after the forked work finished");
        let refused = refused.expect_err("an operand was written while workers read it");
        assert!(matches!(
            refused.downcast_ref::<TensorError>(),
            Some(TensorError::StorageBorrow)
        ));
        assert_eq!(sum.as_slice::<f32>()?[len / 2], MARK + 1.);
        assert_eq!(sum.as_slice::<f32>()?[len - 1], values[len - 1] + 1.);
        // The grant ends with the operation.
        source.fill(9f32).await?;
        Ok(())
    })
}

#[test]
fn dropping_a_pending_operation_waits_for_its_worker_and_ends_the_read_grant() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    check_drop(false)?;
    check_drop(true)
}

fn check_drop(unary: bool) -> Result<()> {
    static ENTERED: AtomicBool = AtomicBool::new(false);
    static RELEASE: AtomicBool = AtomicBool::new(false);
    static LEFT: AtomicBool = AtomicBool::new(false);
    static DROPPING: AtomicBool = AtomicBool::new(false);
    for flag in [&ENTERED, &RELEASE, &LEFT, &DROPPING] {
        flag.store(false, Ordering::SeqCst);
    }
    let gate = Gate {
        entered: &ENTERED,
        release: &RELEASE,
        left: &LEFT,
    };
    let len = MIN_ELEMENTS;
    let mut values = ramp(len);
    values[len / 2] = MARK;
    let mut source = TensorMut::from_slice(&values, &[len])?;
    let lhs = source.to_tensor();
    let rhs = Tensor::from_vec(vec![1f32; len], &[len])?;
    let pool = TensorPool::new(len * 4);
    let mut operation = Box::pin(pool.scope(async {
        if unary {
            lhs.apply(gate).await
        } else {
            lhs.map_binary(&rhs, &gate).await
        }
    }));
    let mut context = Context::from_waker(Waker::noop());
    // The checkpoint before the storage grants may take a poll of its own.
    until("a worker to reach the marked element", || {
        assert!(matches!(operation.as_mut().poll(&mut context), Poll::Pending));
        ENTERED.load(Ordering::SeqCst)
    });
    assert_eq!(pool.stats().cached_blocks, 0, "the worker still owns its output");
    let refused = clumsy_runtime::run(source.fill(9f32)).expect_err("read grant ended before drop");
    assert!(matches!(
        refused.downcast_ref::<TensorError>(),
        Some(TensorError::StorageBorrow)
    ));
    // The worker is held until well after the drop has begun: a drop that
    // does not wait returns first and fails the assertion below.
    let releaser = thread::spawn(|| {
        until("the drop to be reached", || DROPPING.load(Ordering::SeqCst));
        thread::sleep(Duration::from_millis(50));
        RELEASE.store(true, Ordering::SeqCst);
    });
    DROPPING.store(true, Ordering::SeqCst);
    drop(operation);
    assert!(
        LEFT.load(Ordering::SeqCst),
        "the drop returned while a worker was still mapping"
    );
    releaser.join().unwrap();
    assert_eq!(
        pool.stats().cached_blocks,
        1,
        "cancelled output can return after the barrier"
    );
    let hits = pool.stats().hits;
    drop(pool.acquire(len * 4, clumsy_tensor::Device::Cpu.as_ref())?);
    assert_eq!(pool.stats().hits, hits + 1);
    drop((lhs, rhs));
    clumsy_runtime::run(async {
        source.fill(9f32).await?;
        Ok(())
    })
}

/// Fails on the marked element.
#[derive(Clone, Copy)]
struct Fail;
impl UnaryOp<f32> for Fail {
    type Output = f32;
    fn scalar(&self, a: f32) -> f32 {
        BinaryOp::scalar(self, a, 1.)
    }
}
impl BinaryOp<f32> for Fail {
    type Output = f32;
    fn scalar(&self, a: f32, b: f32) -> f32 {
        assert!(a != MARK, "marked element");
        a + b
    }
}

#[test]
fn a_failing_worker_reports_an_error_and_leaves_the_operands_usable() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    clumsy_runtime::run(async {
        let (lhs, rhs) = marked(MIN_ELEMENTS)?;
        let failure = lhs
            .map_binary(&rhs, &Fail)
            .await
            .expect_err("the marked element panics");
        assert!(format!("{failure:#}").contains("Rayon task panicked"), "{failure:#}");
        let pool = TensorPool::new(MIN_ELEMENTS * 4);
        let failure = pool
            .scope(lhs.apply(Fail))
            .await
            .expect_err("the marked element panics");
        assert!(format!("{failure:#}").contains("Rayon task panicked"), "{failure:#}");
        assert_eq!(pool.stats().cached_blocks, 1, "failed unary output was not released");
        assert_eq!(lhs.add(&rhs).await?.as_slice::<f32>()?[0], 1.);
        Ok(())
    })
}

#[test]
fn tracked_operands_keep_their_gradients_through_forked_work() -> Result<()> {
    if MIN_ELEMENTS > LARGEST_TESTED {
        return Ok(());
    }
    clumsy_runtime::run(async {
        let len = MIN_ELEMENTS;
        let a = TensorMut::from_slice(&vec![2f64; len], &[len])?.with_grad()?;
        let b = TensorMut::from_slice(&vec![3f64; len], &[len])?.with_grad()?;
        let product = a.mul(&b).await?;
        let grads = backward(&product, None, BackwardMode::Detached).await?;
        let da = grads.get(&a)?.expect("lhs gradient").contiguous().await?;
        let db = grads.get(&b)?.expect("rhs gradient").contiguous().await?;
        assert!(da.as_slice::<f64>()?.iter().all(|&value| value == 3.));
        assert!(db.as_slice::<f64>()?.iter().all(|&value| value == 2.));
        Ok(())
    })
}
