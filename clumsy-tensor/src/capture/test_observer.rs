//! Test-only observation of operation-owned policies during ordinary execution.
//! This does not activate forward capture or permit backward inside a capture.
use super::{
    Description,
    Result,
};
use std::cell::RefCell;

clumsy_runtime::task_local! {static OPERATIONS:RefCell<Vec<Description>>;}

pub(crate) fn record(description: impl FnOnce() -> Result<Description>) -> Result<()> {
    if OPERATIONS.try_with(|_| ()).is_some() {
        let description = description()?;
        OPERATIONS.with(|operations| operations.borrow_mut().push(description));
    }
    Ok(())
}
// Only the autograd derivative tests observe whole operation sequences.
pub(crate) async fn observe<T>(work: impl core::future::Future<Output = Result<T>>) -> Result<(T, Vec<Description>)> {
    assert!(OPERATIONS.try_with(|_| ()).is_none(), "nested operation observer");
    OPERATIONS
        .scope(RefCell::new(Vec::new()), async {
            let value = work.await?;
            let operations = OPERATIONS.with(|operations| operations.take());
            Ok((value, operations))
        })
        .await
}
