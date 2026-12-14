use anyhow::Result;
use clumsy_data_loader::dataset::Dataset;
use clumsy_runtime::{
    Backend,
    Runtime,
    yield_now,
};
use futures_util::stream;
use std::{
    cell::Cell,
    future::{
        Future,
        poll_fn,
    },
    rc::Rc,
    sync::{
        Arc,
        atomic::{
            AtomicUsize,
            Ordering,
        },
        mpsc,
    },
    task::Poll,
    thread::{
        self,
        ThreadId,
    },
    time::Duration,
};

fn runtime() -> Runtime {
    Runtime::builder()
        .backend(Backend::Poll)
        .blocking_workers(1)
        .blocking_capacity(1)
        .build()
        .unwrap()
}

async fn collect<T: 'static>(mut data: Dataset<T>) -> Result<Vec<T>> {
    let mut result = Vec::new();
    while let Some(item) = data.next().await {
        result.push(item?);
    }
    Ok(result)
}

#[test]
fn transforms_preserve_order_and_keep_the_final_short_batch() -> Result<()> {
    runtime().block_on(async {
        let data = Dataset::from_iter((0..6).map(Ok))
            .map(|value| Ok(value * 2))
            .filter(|value| Ok(*value % 4 == 0))
            .then(|value| async move {
                yield_now().await;
                Ok(value + 1)
            })
            .flat_map(|value| Ok([Ok(value), Ok(value + 10)]))
            .take(5)
            .batch(2)?;
        assert_eq!(collect(data).await?, [vec![1, 11], vec![5, 15], vec![9]]);
        Ok(())
    })
}

#[test]
fn errors_are_terminal_and_discard_an_incomplete_batch() -> Result<()> {
    runtime().block_on(async {
        let pulls = Rc::new(Cell::new(0));
        let source_pulls = pulls.clone();
        let source = [Ok(1), Err(anyhow::anyhow!("bad row")), Ok(3)]
            .into_iter()
            .inspect(move |_| source_pulls.set(source_pulls.get() + 1));
        let mut data = Dataset::from_iter(source).batch(2)?;
        assert!(data.next().await.unwrap().unwrap_err().to_string().contains("bad row"));
        assert!(data.next().await.is_none());
        assert_eq!(pulls.get(), 2);

        let mut expanded = Dataset::from_iter([Ok(1)])
            .flat_map(|value| Ok([Ok(value), Err(anyhow::anyhow!("bad expansion")), Ok(value + 1)]));
        assert_eq!(expanded.next().await.unwrap()?, 1);
        assert!(expanded.next().await.unwrap().is_err());
        assert!(expanded.next().await.is_none());
        Ok(())
    })
}

#[test]
fn zero_capacities_fail_before_starting_any_task() {
    assert!(Dataset::from_iter([Ok(1)]).batch(0).is_err());
    assert!(Dataset::from_iter([Ok(1)]).prefetch(0).is_err());
    assert!(Dataset::from_blocking_iter(|| Ok([Ok(1)].into_iter()), 0).is_err());
}

#[test]
fn blocking_iterator_is_lazy_bounded_and_runs_away_from_local_owners() -> Result<()> {
    let owner = thread::current().id();
    let decoded = Arc::new(AtomicUsize::new(0));
    let worker_decoded = decoded.clone();
    let (release, waiting) = mpsc::channel();
    let mut data = Dataset::from_blocking_iter(
        move || {
            assert_ne!(thread::current().id(), owner);
            waiting.recv_timeout(Duration::from_secs(2))?;
            Ok((0..5).map(move |value| {
                assert_ne!(thread::current().id(), owner);
                worker_decoded.fetch_add(1, Ordering::SeqCst);
                Ok(value)
            }))
        },
        2,
    )?;
    assert_eq!(decoded.load(Ordering::SeqCst), 0);
    runtime().block_on(async {
        let peer = async {
            yield_now().await;
            release.send(()).unwrap();
        };
        let (first, ()) = futures_util::future::join(data.next(), peer).await;
        assert_eq!(first.unwrap()?, 0);
        assert_eq!(decoded.load(Ordering::SeqCst), 2);
        assert_eq!(data.next().await.unwrap()?, 1);
        assert_eq!(decoded.load(Ordering::SeqCst), 2);
        drop(data);
        Ok(())
    })
}

#[test]
fn blocking_map_preserves_mutable_state_and_local_async_transforms() -> Result<()> {
    let owner = thread::current().id();
    let local = Rc::new(Cell::new(0));
    let mapped_local = local.clone();
    let mut total = 0;
    runtime().block_on(async {
        let data = Dataset::from_iter([Ok(1), Ok(2), Ok(3)])
            .map_blocking(move |value| {
                assert_ne!(thread::current().id(), owner);
                total += value;
                Ok(total)
            })
            .then(move |value| {
                let local = mapped_local.clone();
                async move {
                    assert_eq!(thread::current().id(), owner);
                    local.set(local.get() + 1);
                    Ok(value)
                }
            });
        assert_eq!(collect(data).await?, [1, 3, 6]);
        assert_eq!(local.get(), 3);
        Ok(())
    })
}

struct LocalDrop {
    owner: ThreadId,
    dropped: Rc<Cell<usize>>,
}

impl LocalDrop {
    fn touch(&self) {
        assert_eq!(thread::current().id(), self.owner);
    }
}

impl Drop for LocalDrop {
    fn drop(&mut self) {
        self.touch();
        self.dropped.set(self.dropped.get() + 1);
    }
}

#[test]
fn prefetch_counts_in_progress_items_and_cancels_its_local_producer() -> Result<()> {
    runtime().block_on(async {
        let produced = Rc::new(Cell::new(0));
        let source_produced = produced.clone();
        let dropped = Rc::new(Cell::new(0));
        let owner = LocalDrop {
            owner: thread::current().id(),
            dropped: dropped.clone(),
        };
        let mut data = Dataset::from_iter((0..).map(move |value| {
            owner.touch();
            source_produced.set(source_produced.get() + 1);
            Ok(value)
        }))
        .prefetch(3)?;
        let scenario = async {
            while produced.get() < 3 {
                yield_now().await;
            }
            for _ in 0..4 {
                yield_now().await;
            }
            assert_eq!(produced.get(), 3);
            assert_eq!(data.next().await.unwrap()?, 0);
            while produced.get() < 4 {
                yield_now().await;
            }
            assert_eq!(produced.get(), 4);
            drop(data);
            while dropped.get() == 0 {
                yield_now().await;
            }
            assert_eq!(produced.get(), 4);
            assert_eq!(dropped.get(), 1);
            Ok(())
        };
        clumsy_runtime::time::timeout(Duration::from_secs(2), scenario)
            .await
            .expect("bounded prefetch should make progress")
    })
}

#[test]
fn cancelled_next_keeps_the_pending_async_transform() -> Result<()> {
    runtime().block_on(async {
        let started = Rc::new(Cell::new(0));
        let transform_started = started.clone();
        let mut data = Dataset::from_iter([Ok(7), Ok(8)]).then(move |value| {
            transform_started.set(transform_started.get() + 1);
            async move {
                yield_now().await;
                Ok(value)
            }
        });
        let mut first = Box::pin(data.next());
        poll_fn(|cx| {
            assert!(first.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(first);
        assert_eq!(data.next().await.unwrap()?, 7);
        assert_eq!(started.get(), 1);
        assert_eq!(data.next().await.unwrap()?, 8);
        assert!(data.next().await.is_none());
        Ok(())
    })
}

#[test]
fn a_prefetch_task_panic_is_an_error_instead_of_eof() -> Result<()> {
    runtime().block_on(async {
        let source = stream::poll_fn(|_| -> Poll<Option<Result<usize>>> {
            panic!("prefetch fixture panic");
        });
        let mut data = Dataset::from_stream(source).prefetch(1)?;
        let error = data.next().await.expect("panic must be visible").unwrap_err();
        assert!(error.to_string().contains("panicked"));
        assert!(data.next().await.is_none());
        Ok(())
    })
}
