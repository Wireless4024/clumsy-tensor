//! What the processes of a mesh program tell their stores, and how they train: the driver of
//! their steps, the log of its windows, and the lineage it keeps its checkpoints in.
use crate::{
    Held,
    Result,
};
use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_tensor::mesh::{
    MeshAxis,
    MeshCoord,
    Spread,
    ValueLabel,
};

mod lineage;
mod log;
#[cfg(feature = "fastrace")]
mod tracing;
mod train;

pub use lineage::{
    Checkpoint,
    Lineage,
};
pub use log::{
    Base,
    Checkpointed,
    Decision,
    Header,
    Log,
    Position,
    Record,
    path as log_path,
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
/// ranges of a value describe it alike, and an optimizer writes one record over all of them.
/// That record is the same on every process only for a value that every coordinate holds, so a
/// value that lives at one index of a mesh axis longer than one is refused. So is a partial,
/// which is no value yet.
pub fn held(label: &ValueLabel, coord: MeshCoord) -> Result<Held> {
    let layout = &label.layout;
    let mesh = layout.mesh();
    ensure!(mesh.contains(coord), "{coord} is not a coordinate of the value's mesh");
    let mut cuts = Vec::new();
    for axis in MeshAxis::ALL {
        let spread = match layout.spread(axis) {
            Some(spread) => spread,
            None => {
                let extent = mesh.extent(axis);
                ensure!(
                    extent == 1,
                    "the value lives at one index of the {axis} axis, which has {extent}: a store describes a \
                     value that every coordinate holds"
                );
                continue;
            }
        };
        match spread {
            Spread::Replica => {}
            Spread::Partial(kind) => bail!("a partial {kind:?} along the {axis} axis is not a value to hold"),
            Spread::Shard { tensor_axis, .. } => {
                let pieces = layout
                    .piece_set(axis, coord)
                    .with_context(|| format!("the value does not live at {coord}"))?;
                // One tensor axis is cut along one mesh axis: a second cut of it would be
                // ranges of the first one's ranges, which a description has no words for.
                ensure!(
                    !cuts.iter().any(|(known, _)| known == tensor_axis),
                    "tensor axis {tensor_axis} of the value is cut along more than one mesh axis"
                );
                // A tensor lists its pieces in the order of the value, one after another.
                let mut listed = 0;
                for (global, local) in pieces.ranges() {
                    ensure!(
                        local.start == listed,
                        "the pieces {coord} holds along the {axis} axis are not listed in the order of the value"
                    );
                    listed = local.end;
                    cuts.push((*tensor_axis, global));
                }
                if listed == 0 {
                    cuts.push((*tensor_axis, 0..0));
                }
            }
        }
    }
    let held = Held::new(&label.dims, cuts)?;
    let local = label.local_dims(coord);
    ensure!(
        local.as_deref() == Some(held.dims().as_slice()),
        "the ranges {coord} holds do not add up to the tensor it holds: {local:?}"
    );
    Ok(held)
}
