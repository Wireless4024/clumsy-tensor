use std::{
    future::{
        Future,
        poll_fn,
    },
    panic::{
        AssertUnwindSafe,
        catch_unwind,
    },
    task::Poll,
};

pub async fn catch<F: Future>(future: F) -> std::thread::Result<F::Output> {
    let mut future = std::pin::pin!(future);
    poll_fn(|cx| match catch_unwind(AssertUnwindSafe(|| future.as_mut().poll(cx))) {
        Ok(poll) => poll.map(Ok),
        Err(panic) => Poll::Ready(Err(panic)),
    })
    .await
}
