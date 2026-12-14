//! Ordered local dataset streams and bounded preparation pipelines.

use anyhow::{
    Result,
    ensure,
};
use clumsy_runtime::{
    JoinHandle,
    cooperate,
    run_blocking,
    spawn_rayon,
    sync::{
        LocalSemaphore,
        OwnedPermit,
    },
};
use futures_util::{
    Stream,
    StreamExt,
    stream,
};
use std::{
    cell::RefCell,
    collections::VecDeque,
    future::{
        Future,
        poll_fn,
    },
    pin::Pin,
    rc::Rc,
    sync::Arc,
    task::{
        Context,
        Poll,
        Waker,
    },
};

type LocalStream<T> = Pin<Box<dyn Stream<Item = Result<T>>>>;

/// An ordered, fallible dataset that stays on its local executor thread.
///
/// The first error terminates the stream after that error has been returned.
/// Dropping a borrowed [`Self::next`] future leaves all pending source work in
/// the dataset, so the next call resumes at the same position. Dropping the
/// dataset releases its source and cancels any producer owned by `prefetch`.
/// Accepted filesystem or blocking jobs can finish under the runtime's ownership.
/// Running Rayon jobs retain their owned data independently of runtime shutdown.
///
/// Synchronous transforms run on the caller. Use [`Self::map_rayon`] for CPU
/// preparation, or [`Self::map_blocking`] / [`Self::from_blocking_iter`] for
/// synchronous I/O on the runtime's bounded file-worker pool.
/// Neither the dataset nor ordinary transforms require `Send`, allowing local
/// tensor/device owners to remain outside the worker boundary.
pub struct Dataset<T> {
    stream: Option<LocalStream<T>>,
}

impl<T: 'static> Dataset<T> {
    /// Wrap a local stream. Its first error is terminal, even if the source
    /// would otherwise continue yielding items.
    pub fn from_stream<S>(stream: S) -> Self
    where
        S: Stream<Item = Result<T>> + 'static,
    {
        Self {
            stream: Some(Box::pin(stream)),
        }
    }

    /// Wrap an already available fallible iterator without starting a worker.
    /// Iterator calls run on the caller, so use `from_blocking_iter` for readers
    /// whose `next` performs synchronous I/O or expensive decoding.
    #[expect(
        clippy::should_implement_trait,
        reason = "lazy iteration requires a 'static iterator, which FromIterator cannot require"
    )]
    pub fn from_iter<I>(items: I) -> Self
    where
        I: IntoIterator<Item = Result<T>>,
        I::IntoIter: 'static,
    {
        Self::from_stream(stream::iter(items))
    }

    /// Construct and advance a synchronous iterator using finite worker jobs.
    ///
    /// The factory runs lazily on the first pull. Each job reads at most
    /// `batch_size` items, preserving order and stopping at the first error.
    /// The iterator moves between jobs; it must not require thread affinity.
    /// At most one job is pending for this source, and at most `batch_size`
    /// decoded results are retained between pulls. Decoder-owned page buffers
    /// and individual item sizes are additional memory, not a fixed byte bound.
    pub fn from_blocking_iter<F, I>(factory: F, batch_size: usize) -> Result<Self>
    where
        T: Send,
        F: FnOnce() -> Result<I> + Send + 'static,
        I: Iterator<Item = Result<T>> + Send + 'static,
    {
        ensure!(batch_size > 0, "blocking iterator batch size must be nonzero");
        let state = (Some(factory), None::<I>, VecDeque::<Result<T>>::new(), false);
        Ok(Self::from_stream(stream::try_unfold(
            state,
            move |(mut factory, mut iterator, mut buffered, mut done)| async move {
                if buffered.is_empty() && !done {
                    let (next_iterator, rows, finished) = run_blocking(move || {
                        let mut iterator = match iterator {
                            Some(iterator) => iterator,
                            None => factory.take().expect("iterator factory consumed once")()?,
                        };
                        let mut rows = VecDeque::new();
                        let mut finished = false;
                        for _ in 0..batch_size {
                            match iterator.next() {
                                Some(row) => {
                                    finished = row.is_err();
                                    rows.push_back(row);
                                    if finished {
                                        break;
                                    }
                                }
                                None => {
                                    finished = true;
                                    break;
                                }
                            }
                        }
                        Ok::<_, anyhow::Error>((iterator, rows, finished))
                    })
                    .await??;
                    iterator = Some(next_iterator);
                    factory = None;
                    buffered = rows;
                    done = finished;
                }
                match buffered.pop_front() {
                    Some(row) => Ok(Some((row?, (factory, iterator, buffered, done)))),
                    None => Ok(None),
                }
            },
        )))
    }

    /// Await the next item while keeping pending work owned by this dataset.
    pub async fn next(&mut self) -> Option<Result<T>> {
        poll_fn(|cx| Pin::new(&mut *self).poll_next(cx)).await
    }

    /// Apply a lightweight synchronous fallible transform on the local thread.
    pub fn map<U, F>(self, mut map: F) -> Dataset<U>
    where
        U: 'static,
        F: FnMut(T) -> Result<U> + 'static,
    {
        Dataset::from_stream(StreamExt::map(self, move |item| item.and_then(&mut map)))
    }

    /// Apply one local asynchronous transform at a time, preserving order.
    pub fn then<U, F, Fut>(self, map: F) -> Dataset<U>
    where
        U: 'static,
        F: FnMut(T) -> Fut + 'static,
        Fut: Future<Output = Result<U>> + 'static,
    {
        Dataset::from_stream(stream::try_unfold((self, map), |(mut source, mut map)| async move {
            match source.next().await {
                Some(item) => Ok(Some((map(item?).await?, (source, map)))),
                None => Ok(None),
            }
        }))
    }

    /// Apply finite synchronous preparation on the runtime's bounded workers.
    ///
    /// One item and the closure move to a worker, then the result and closure
    /// return before another item is pulled. Only this boundary requires `Send`.
    /// Use `prefetch` after preparation/batching to overlap it with consumption.
    pub fn map_blocking<U, F>(self, map: F) -> Dataset<U>
    where
        T: Send,
        U: Send + 'static,
        F: FnMut(T) -> Result<U> + Send + 'static,
    {
        Dataset::from_stream(stream::try_unfold((self, map), |(mut source, mut map)| async move {
            let Some(item) = source.next().await else {
                return Ok(None);
            };
            let item = item?;
            let (result, map) = run_blocking(move || (map(item), map)).await?;
            Ok(Some((result?, (source, map))))
        }))
    }

    /// Transform owned records on Rayon with bounded, ordered concurrency.
    ///
    /// At most `parallelism` records are queued, running or completed but not
    /// consumed. This is an item bound, separate from Rayon's CPU-thread count
    /// and from other pipeline stages. No filesystem worker or admission slot
    /// is occupied. Submission starts when this stream is polled.
    ///
    /// Results and errors are published in input order. Later work may already
    /// have started when an earlier item fails, so transforms should not depend
    /// on ordered side effects. Dropping `next()` retains outstanding work;
    /// dropping the dataset abandons it, but running closures finish on Rayon.
    /// Use `prefetch` afterward to overlap preparation with consumption.
    pub fn map_rayon<U, F>(self, parallelism: usize, map: F) -> Result<Dataset<U>>
    where
        T: Send,
        U: Send + 'static,
        F: Fn(T) -> Result<U> + Send + Sync + 'static,
    {
        self.map_rayon_init(parallelism, || (), move |(), item| map(item))
    }

    /// Like [`Self::map_rayon`], with reusable mutable state for each active job.
    ///
    /// `init` runs lazily on Rayon. At most `parallelism` states exist, and a
    /// completed job returns its state for reuse. States can move between Rayon
    /// threads and are not thread-local; only `Send`, not `Sync`, is required.
    /// This suits parser buffers and other scratch allocations. Abandoned work
    /// may destroy its state or result on a Rayon worker.
    pub fn map_rayon_init<U, S, Init, F>(self, parallelism: usize, init: Init, map: F) -> Result<Dataset<U>>
    where
        T: Send,
        U: Send + 'static,
        S: Send + 'static,
        Init: Fn() -> S + Send + Sync + 'static,
        F: Fn(&mut S, T) -> Result<U> + Send + Sync + 'static,
    {
        ensure!(parallelism > 0, "Rayon map parallelism must be nonzero");
        let states = Rc::new(RefCell::new(Vec::<S>::new()));
        let init = Arc::new(init);
        let map = Arc::new(map);
        let jobs = StreamExt::map(self, move |item| {
            let states = states.clone();
            let init = init.clone();
            let map = map.clone();
            async move {
                let item = item?;
                let state = states.borrow_mut().pop();
                let (state, result) = spawn_rayon(move || {
                    let mut state = state.unwrap_or_else(|| init());
                    let result = map(&mut state, item);
                    (state, result)
                })
                .await?;
                states.borrow_mut().push(state);
                result
            }
        });
        Ok(Dataset::from_stream(jobs.buffered(parallelism)))
    }

    /// Yield at most `limit` items. Zero returns an empty dataset.
    pub fn take(self, limit: usize) -> Self {
        Self::from_stream(StreamExt::take(self, limit))
    }

    /// Keep items accepted by a local fallible predicate.
    /// Skipped records still count toward upstream limits and source I/O.
    pub fn filter<F>(self, predicate: F) -> Self
    where
        F: FnMut(&T) -> Result<bool> + 'static,
    {
        Self::from_stream(stream::try_unfold(
            (self, predicate),
            |(mut source, mut predicate)| async move {
                while let Some(item) = source.next().await {
                    let item = item?;
                    if predicate(&item)? {
                        return Ok(Some((item, (source, predicate))));
                    }
                    cooperate().await;
                }
                Ok(None)
            },
        ))
    }

    /// Expand each item into a local fallible iterator, preserving both orders.
    ///
    /// Factory and iterator errors are terminal. Iteration is synchronous and
    /// should be lightweight; perform expensive preparation in `map_rayon`
    /// first, then flatten its prepared items here.
    pub fn flat_map<U, F, I>(self, map: F) -> Dataset<U>
    where
        U: 'static,
        F: FnMut(T) -> Result<I> + 'static,
        I: IntoIterator<Item = Result<U>>,
        I::IntoIter: 'static,
    {
        Dataset::from_stream(stream::try_unfold(
            (self, map, None::<I::IntoIter>),
            |(mut source, mut map, mut current)| async move {
                loop {
                    if let Some(iterator) = current.as_mut()
                        && let Some(item) = iterator.next()
                    {
                        return Ok(Some((item?, (source, map, current))));
                    }
                    let Some(item) = source.next().await else {
                        return Ok(None);
                    };
                    current = Some(map(item?)?.into_iter());
                    cooperate().await;
                }
            },
        ))
    }

    /// Group consecutive items, yielding the final short batch at EOF.
    ///
    /// Zero is rejected. A source error discards any incomplete batch and is
    /// returned once; no successful partial batch is published after failure.
    pub fn batch(self, size: usize) -> Result<Dataset<Vec<T>>> {
        ensure!(size > 0, "dataset batch size must be nonzero");
        Ok(Dataset::from_stream(stream::try_unfold(
            self,
            move |mut source| async move {
                let mut batch = Vec::new();
                while batch.len() < size {
                    match source.next().await {
                        Some(item) => batch.push(item?),
                        None => break,
                    }
                    cooperate().await;
                }
                if batch.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some((batch, source)))
                }
            },
        )))
    }

    /// Prepare at most `capacity` items ahead of the consumer on a local task.
    ///
    /// The bound includes queued items and the item currently being prepared:
    /// a permit is acquired before polling the upstream source. Reader-internal
    /// buffers and the item already handed to the consumer are separate. Put
    /// this after `batch` to express the bound in batches.
    ///
    /// Zero is rejected. Requires an active Clumsy runtime, like
    /// [`clumsy_runtime::spawn`]. Dropping this dataset aborts its producer;
    /// dropping only a `next` future does not. Producer panics/cancellation are
    /// surfaced as an error after any already queued items, never silent EOF.
    pub fn prefetch(self, capacity: usize) -> Result<Self> {
        ensure!(capacity > 0, "dataset prefetch capacity must be nonzero");
        let state = Rc::new(RefCell::new(PrefetchState {
            queue: VecDeque::new(),
            consumer: None,
        }));
        let producer_state = state.clone();
        let admission = LocalSemaphore::new(capacity);
        let task = clumsy_runtime::spawn(async move {
            let mut source = self;
            loop {
                let permit = admission.acquire().await;
                let Some(item) = source.next().await else {
                    break;
                };
                let terminal = item.is_err();
                let wake = {
                    let mut state = producer_state.borrow_mut();
                    state.queue.push_back((item, permit));
                    state.consumer.take()
                };
                if let Some(wake) = wake {
                    wake.wake();
                }
                if terminal {
                    break;
                }
                cooperate().await;
            }
        });
        Ok(Self::from_stream(Prefetch {
            state,
            task: Some(task),
        }))
    }
}

impl<T> Stream for Dataset<T> {
    type Item = Result<T>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let Some(stream) = this.stream.as_mut() else {
            return Poll::Ready(None);
        };
        match stream.as_mut().poll_next(cx) {
            Poll::Ready(item) => {
                if item.as_ref().is_none_or(Result::is_err) {
                    this.stream = None;
                }
                Poll::Ready(item)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

struct PrefetchState<T> {
    queue: VecDeque<(Result<T>, OwnedPermit)>,
    consumer: Option<Waker>,
}

struct Prefetch<T> {
    state: Rc<RefCell<PrefetchState<T>>>,
    task: Option<JoinHandle<()>>,
}

impl<T> Stream for Prefetch<T> {
    type Item = Result<T>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let item = this.state.borrow_mut().queue.pop_front();
        if let Some((item, permit)) = item {
            // Permit release may wake the producer, outside the queue borrow.
            drop(permit);
            return Poll::Ready(Some(item));
        }
        let Some(task) = this.task.as_mut() else {
            return Poll::Ready(None);
        };
        match Pin::new(task).poll(cx) {
            Poll::Ready(result) => {
                this.task = None;
                Poll::Ready(
                    result
                        .err()
                        .map(|error| Err(anyhow::anyhow!("dataset prefetch task failed: {error}"))),
                )
            }
            Poll::Pending => {
                let previous = this.state.borrow_mut().consumer.replace(cx.waker().clone());
                drop(previous);
                Poll::Pending
            }
        }
    }
}

impl<T> Drop for Prefetch<T> {
    fn drop(&mut self) {
        if let Some(task) = &self.task {
            task.abort();
        }
    }
}
