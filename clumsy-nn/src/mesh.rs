//! What the processes of a mesh program tell their stores, and how they train: the driver of
//! their steps, the log of its windows, and the lineage it keeps its checkpoints in.
use crate::{
    Held,
    Result,
};
use anyhow::{
    Error,
    bail,
    ensure,
};
use clumsy_runtime::gang;
use clumsy_tensor::mesh::{
    MeshAxis,
    MeshCoord,
    MeshLayout,
    Spread,
    ValueLabel,
};

mod lineage;
mod log;
mod parameter;
#[cfg(feature = "fastrace")]
mod tracing;
mod train;

/// A program error that another attempt would meet again. A launcher must not restart
/// a gang for a configuration or binding mistake.
fn refused(reason: String) -> Error {
    gang::Refusal::new(reason).into()
}

fn refusing<T>(made: Result<T>) -> Result<T> {
    made.map_err(|error| match error.is::<gang::Refusal>() {
        true => error,
        false => refused(format!("{error:#}")),
    })
}

pub use crate::optim::GradientBytes;
pub use lineage::{
    Checkpoint,
    Lineage,
};
pub use log::{
    Checkpointed,
    Decision,
    Header,
    Log,
    Position,
    Record,
    path as log_path,
};
pub use parameter::{
    LocalParameter,
    Parameter,
    PlacedParameter,
    inputs,
};
pub use train::{
    At,
    Saved,
    Seat,
    Settled,
    Trainer,
};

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
