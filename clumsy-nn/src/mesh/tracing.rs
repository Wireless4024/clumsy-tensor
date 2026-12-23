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
/// how the step `ended`: `done`, with what it came to in the words of `came_to`, `failed:`
/// with the error, or `dropped` for a step that was given up before it ended, one that was
/// never begun among them.
pub(super) fn under<T>(
    span: Span,
    step: impl Future<Output = Result<T>>,
    came_to: impl FnOnce(&T) -> Vec<(&'static str, String)>,
) -> impl Future<Output = Result<T>> {
    /// Says how the step ended as it goes: nothing was said of one that was dropped.
    struct Ended(Span, Option<Vec<(&'static str, String)>>);
    impl Ended {
        fn say(&mut self, said: Vec<(&'static str, String)>) {
            self.1 = Some(said);
        }
    }
    impl Drop for Ended {
        fn drop(&mut self) {
            let said = self.1.take();
            let said = said.unwrap_or_else(|| vec![("ended", "dropped".to_owned())]);
            self.0.add_properties(|| said);
        }
    }
    // The step holds the guard from here, so that one nobody polls says it was dropped.
    let mut ended = Ended(span, None);
    async move {
        let mut step = pin!(step);
        let done = poll_fn(|context| {
            let _under = ended.0.set_local_parent();
            step.as_mut().poll(context)
        })
        .await;
        ended.say(match &done {
            Ok(done) => {
                let mut said = came_to(done);
                said.push(("ended", "done".to_owned()));
                said
            }
            Err(error) => vec![("ended", format!("failed: {error:#}"))],
        });
        done
    }
}
