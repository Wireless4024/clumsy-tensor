//! Spans of a pass over the mesh.
//!
//! Each direction of a pass at a coordinate is a span, each exchanging transition of it is a
//! span under that, and what the carrier moves for a transition goes under the transition. The
//! outermost goes where [`clumsy_runtime::gang::pass_span`] puts it: under the span a member
//! of the gang announced the pass under, or the span the window the pass runs under was
//! opened under in a job of several gangs, which is one span for every member. A pass with
//! neither goes under the span its caller runs in or, for a member of a gang with none,
//! under the span the incarnation it was seated in began with.

use std::future::Future;

use clumsy_runtime::gang::{
    pass_span,
    span,
};
use fastrace::future::FutureExt as _;

use super::{
    MeshCoord,
    Transition,
    scope::Seat,
};

/// Run `run`, the direction `name` of pass `pass` at `coord`, under a span of its own.
pub(super) fn pass<F: Future>(
    name: &'static str,
    pass: u64,
    coord: MeshCoord,
    run: F,
) -> impl Future<Output = F::Output> {
    let span = pass_span(name, pass).with_properties(|| [("pass", pass.to_string()), ("coord", coord.to_string())]);
    run.in_span(span)
}

/// Run `exchanged`, entry `entry` of the seat's pass at its coordinate, under a span of its
/// own.
pub(super) fn transition<F: Future>(
    seat: &Seat,
    entry: u32,
    transition: &Transition,
    exchanged: F,
) -> impl Future<Output = F::Output> {
    let span = span("mesh.transition").with_properties(|| {
        [
            ("pass", seat.pass.to_string()),
            ("coord", seat.coord.to_string()),
            ("entry", entry.to_string()),
            ("kind", format!("{:?}", transition.kind())),
        ]
    });
    exchanged.in_span(span)
}
