//! A mesh program's parameters, inputs and training windows.
//!
//! [`Trainer::new`] trains in memory on native hosts and in Wasm. The launcher,
//! pipelines, on-disk logs and checkpoint lineage require native processes.
use crate::{
    Held,
    Result,
};
use anyhow::Error;
use anyhow::{
    bail,
    ensure,
};
#[cfg(not(target_arch = "wasm32"))]
use clumsy_runtime::gang;
use clumsy_runtime::window::Refusal;
#[cfg(not(target_arch = "wasm32"))]
use clumsy_tensor::mesh::PieceMap;
use clumsy_tensor::mesh::{
    MeshAxis,
    MeshCoord,
    MeshLayout,
    Spread,
    ValueLabel,
};

mod binding;
#[cfg(not(target_arch = "wasm32"))]
mod lineage;
#[cfg(not(target_arch = "wasm32"))]
mod log;
mod parameter;
#[cfg(feature = "fastrace")]
mod tracing;
mod train;

#[cfg(not(target_arch = "wasm32"))]
pub use train::pipeline::{
    PipelineEvent,
    PipelineOp,
    PipelinePlan,
    PipelineSchedule,
};

/// A program error that another attempt would meet again. A launcher must not restart
/// a gang for a configuration or binding mistake.
fn refused(reason: String) -> Error {
    Refusal::new(reason).into()
}

fn refusing<T>(made: Result<T>) -> Result<T> {
    made.map_err(|error| match error.is::<Refusal>() {
        true => error,
        false => refused(format!("{error:#}")),
    })
}

pub use crate::optim::GradientBytes;
pub use binding::inputs;
#[cfg(not(target_arch = "wasm32"))]
pub use lineage::{
    Checkpoint,
    Lineage,
};
#[cfg(not(target_arch = "wasm32"))]
pub use log::{
    Checkpointed,
    Header,
    Log,
    Record,
    path as log_path,
};
pub use parameter::{
    LocalParameter,
    Parameter,
    PlacedParameter,
};
#[cfg(not(target_arch = "wasm32"))]
pub use train::Saved;
pub use train::{
    At,
    Decision,
    Position,
    Seat,
    Settled,
    Trainer,
};

#[cfg(not(target_arch = "wasm32"))]
/// Cut a window of `samples` for a job with one replica per gang. The launcher
/// sets `--setting shares=40:60` for two gangs, for example. Without `shares`
/// each gang gets an equal weight. A member cannot override the job's split.
/// Use the returned [`PieceMap`] on the input's sample axis before deriving the
/// row; [`Trainer`] reads the counts from that same input.
pub fn replica_samples(job: &gang::Bootstrap, samples: usize) -> Result<PieceMap> {
    let setting = job.job.get("shares");
    if let Some(local) = job.member.get("shares")
        && Some(local) != setting
    {
        return Err(refused(
            "replica shares must be set alike for the whole job with --setting shares=…".into(),
        ));
    }
    let shares: Box<[u32]> = match setting {
        None => vec![1; job.gangs as usize].into(),
        Some(text) => text
            .split(':')
            .map(|s| {
                s.parse()
                    .map_err(|_| refused(format!("invalid replica share `{s}` in `{text}`")))
            })
            .collect::<Result<_>>()?,
    };
    if shares.len() != job.gangs as usize {
        return Err(refused(format!("{} shares for {} replicas", shares.len(), job.gangs)));
    }
    PieceMap::from_shares(samples, &shares).map_err(|error| refused(format!("invalid replica shares: {error}")))
}

/// What the coordinate `coord` holds of the value that `label` describes, in the terms a
/// [`VarStore`](crate::VarStore) is [told](crate::VarStore::declare_held): the ranges of each
/// tensor axis the label shards, whichever mesh axis shards it.
///
/// The description carries nothing of the mesh, so the stores of two meshes that hold the same
/// ranges of a value describe it alike. A pinned value is present only on its submesh. A
/// coordinate outside that submesh, or a partial (which is no value yet), is refused.
pub fn held(label: &ValueLabel, coord: MeshCoord) -> Result<Held> {
    ranges(&label.layout, &label.dims, coord)
}

fn ranges(layout: &MeshLayout, dims: &[usize], coord: MeshCoord) -> Result<Held> {
    ensure!(layout.holds(coord), "the value does not live at {coord}");
    let mut cuts = Vec::new();
    for axis in MeshAxis::ALL {
        match layout.spread(axis) {
            None | Some(Spread::Replica) => {}
            Some(Spread::Partial(kind)) => bail!("a partial {kind:?} along the {axis} axis is not a value to hold"),
            Some(Spread::Shard { tensor_axis, pieces }) => {
                ensure!(pieces.fits(dims, *tensor_axis), "the {axis} cut does not fit {dims:?}");
                let listed = pieces.held_by(coord.index(axis));
                // PieceSet lists global ranges in local order. Even a holder without a
                // piece needs an explicit cut: an omitted axis means the entire axis.
                if listed.is_empty() {
                    cuts.push((*tensor_axis, 0..0));
                } else {
                    cuts.extend(listed.ranges().map(|(global, _)| (*tensor_axis, global)));
                }
            }
        }
    }
    Held::new(dims, cuts)
}
