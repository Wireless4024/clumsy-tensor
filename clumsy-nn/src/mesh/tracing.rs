//! Spans of what a window of a training job comes to at one process: its part of a
//! checkpoint, the publication of one, and the restore of a gang that is taken back.
//!
//! Each goes where [`clumsy_runtime::gang::pass_span`] puts it for the number of its window:
//! under the span the window was opened under, which is one span for every process of the
//! job. What the step moves while it runs goes under the step.

use core::future::{
    Future,
    poll_fn,
};
use core::pin::pin;
use core::result::Result as Outcome;

use clumsy_runtime::gang::pass_span;
use fastrace::Span;

use crate::Result;

/// A span `name` of what this process does of the window `window`.
pub(super) fn of_window(name: &'static str, window: u64) -> Span {
    pass_span(name, window).with_properties(|| [("window", window.to_string())])
}

/// Whether a checkpoint was given its mark in the lineage, and why not, as a span says it.
pub(super) fn kept(kept: &Outcome<Box<str>, Box<str>>) -> Vec<(&'static str, String)> {
    match kept {
        Ok(_) => vec![("kept", "true".to_owned())],
        Err(cause) => vec![("kept", "false".to_owned()), ("cause", cause.to_string())],
    }
}

/// Take `step` under `span`. The span is the local parent while the step runs, and says
/// what the step came to in the words of `came_to`, or the error it failed with. A step
/// that is dropped says neither.
pub(super) async fn under<T>(
    span: Span,
    step: impl Future<Output = Result<T>>,
    came_to: impl FnOnce(&T) -> Vec<(&'static str, String)>,
) -> Result<T> {
    let mut step = pin!(step);
    let ended = poll_fn(|context| {
        let _under = span.set_local_parent();
        step.as_mut().poll(context)
    })
    .await;
    let said = match &ended {
        Ok(done) => {
            let mut said = came_to(done);
            said.push(("ended", "done".to_owned()));
            said
        }
        Err(error) => vec![("ended", format!("failed: {error:#}"))],
    };
    span.add_properties(|| said);
    ended
}
