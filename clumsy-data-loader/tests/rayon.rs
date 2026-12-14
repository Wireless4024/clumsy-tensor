use anyhow::Result;
use clumsy_data_loader::Dataset;
use clumsy_runtime::{
    Backend,
    Runtime,
    time::timeout,
    yield_now,
};
use std::{
    cell::Cell,
    future::{
        Future,
        poll_fn,
    },
    rc::Rc,
    sync::{
        Arc,
        Mutex,
        atomic::{
            AtomicUsize,
            Ordering,
        },
        mpsc,
    },
    task::Poll,
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(5);

fn run<F: Future<Output = Result<()>>>(make_future: impl FnOnce() -> F + Send) -> Result<()> {
    // The caller occupies one Rayon thread; three remain available for jobs.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    pool.install(|| {
        Runtime::builder()
            .backend(Backend::Poll)
            .build()
            .unwrap()
            .block_on(timeout(WAIT, make_future()))
    })
    .expect("pipeline made no progress")
}

async fn until(mut ready: impl FnMut() -> bool) {
    while !ready() {
        yield_now().await;
    }
}

#[test]
fn bounds_completed_results_preserves_order_and_survives_cancelled_next() -> Result<()> {
    run(|| async {
        let pulls = Rc::new(Cell::new(0));
        let source_pulls = pulls.clone();
        let finished = Arc::new(AtomicUsize::new(0));
        let worker_finished = finished.clone();
        let (release, waiting) = mpsc::channel();
        let waiting = Mutex::new(waiting);
        let mut data = Dataset::from_iter((0..6).map(move |value| {
            source_pulls.set(source_pulls.get() + 1);
            Ok(value)
        }))
        .map_rayon(2, move |value| {
            assert!(rayon::current_thread_index().is_some());
            if value == 0 {
                waiting.lock().unwrap().recv_timeout(WAIT)?;
            }
            worker_finished.fetch_add(1, Ordering::SeqCst);
            Ok(value)
        })?;
        assert_eq!(pulls.get(), 0, "construction must be lazy");
        let mut next = Box::pin(data.next());
        poll_fn(|cx| {
            assert!(next.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        until(|| finished.load(Ordering::SeqCst) == 1).await;
        // The second record has completed, but the first still owns its slot.
        for _ in 0..5 {
            yield_now().await;
        }
        assert_eq!(pulls.get(), 2);
        drop(next);
        release.send(())?;
        let mut values = Vec::new();
        while let Some(item) = data.next().await {
            values.push(item?);
        }
        assert_eq!(values, (0..6).collect::<Vec<_>>());
        assert_eq!(pulls.get(), 6);
        Ok(())
    })
}

#[test]
fn reuses_send_only_state_and_keeps_the_initializer_on_rayon() -> Result<()> {
    run(|| async {
        let created = Arc::new(AtomicUsize::new(0));
        let worker_created = created.clone();
        let mut data = Dataset::from_iter((0..10).map(Ok)).map_rayon_init(
            2,
            move || {
                assert!(rayon::current_thread_index().is_some());
                worker_created.fetch_add(1, Ordering::SeqCst);
                Cell::new(0usize) // Send, deliberately not Sync.
            },
            |state, value| {
                state.set(state.get() + 1);
                Ok((value, state.get()))
            },
        )?;
        assert_eq!(created.load(Ordering::SeqCst), 0);
        let mut values = Vec::new();
        let mut reused = false;
        while let Some(item) = data.next().await {
            let (value, uses) = item?;
            values.push(value);
            reused |= uses > 1;
        }
        assert_eq!(values, (0..10).collect::<Vec<_>>());
        assert!((1..=2).contains(&created.load(Ordering::SeqCst)));
        assert!(reused);
        Ok(())
    })
}

#[test]
fn ready_results_do_not_wait_for_a_pending_upstream_record() -> Result<()> {
    run(|| async {
        let mut first = true;
        let source = futures_util::stream::poll_fn(move |_| {
            if first {
                first = false;
                Poll::Ready(Some(Ok(42)))
            } else {
                Poll::Pending
            }
        });
        let mut data = Dataset::from_stream(source).map_rayon(2, Ok)?;
        assert_eq!(data.next().await.unwrap()?, 42);
        Ok(())
    })
}

#[test]
fn source_errors_and_worker_failures_are_ordered_and_terminal() -> Result<()> {
    run(|| async {
        let pulls = Rc::new(Cell::new(0));
        let source_pulls = pulls.clone();
        let mut data = Dataset::from_iter(
            [Ok(0), Err(anyhow::anyhow!("source failure")), Ok(2)]
                .into_iter()
                .inspect(move |_| source_pulls.set(source_pulls.get() + 1)),
        )
        .map_rayon(3, Ok)?;
        assert_eq!(data.next().await.unwrap()?, 0);
        assert!(
            data.next()
                .await
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("source failure")
        );
        assert!(data.next().await.is_none());
        assert_eq!(pulls.get(), 2);

        for panic in [false, true] {
            let mut data = Dataset::from_iter((0..5).map(Ok)).map_rayon(3, move |value| {
                if value == 1 {
                    if panic {
                        panic!("mapper fixture panic");
                    }
                    anyhow::bail!("map failure");
                }
                Ok(value)
            })?;
            assert_eq!(data.next().await.unwrap()?, 0);
            let error = data.next().await.unwrap().unwrap_err().to_string();
            assert!(
                error.contains(if panic { "panicked" } else { "map failure" }),
                "{error}"
            );
            assert!(data.next().await.is_none());
        }
        Ok(())
    })
}

#[test]
fn zero_parallelism_is_rejected_without_polling_or_initializing() {
    assert!(Dataset::from_iter([Ok(1)]).map_rayon(0, Ok).is_err());
    assert!(
        Dataset::from_iter([Ok(1)])
            .map_rayon_init(0, || -> () { panic!("must not initialize") }, |(), value| Ok(value))
            .is_err()
    );
}
