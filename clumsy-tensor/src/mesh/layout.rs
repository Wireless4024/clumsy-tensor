//! Layouts: what a coordinate's local tensor means for the logical value.

use std::sync::Arc;

use super::canon::{
    Canon,
    Sink,
};
use super::{
    MeshAxis,
    MeshCoord,
    MeshError,
    MeshShape,
    PieceMap,
    PieceSet,
};

/// The reduction a partial contribution is waiting for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceKind {
    Sum,
    /// A sum that carries its weight.
    WeightedMean,
    /// The sum under a norm.
    SumOfSquares,
    /// A selection, which keeps the global index it selected.
    MaxWithIndex,
}

/// What the local tensors along one mesh axis mean for the logical value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Spread {
    /// Each coordinate holds the values of its pieces of one tensor axis. They are complete
    /// unless another axis leaves them partial.
    Shard { tensor_axis: usize, pieces: Arc<PieceMap> },
    /// Each coordinate holds a copy of the range the other axes select. It is the whole value
    /// only when no other axis shards it.
    Replica,
    /// Each coordinate holds a contribution to a reduction that has not happened yet.
    Partial(ReduceKind),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Placement {
    /// The value lives at one index of the axis and does not exist at the others.
    At(u32),
    Across(Spread),
}

/// The label of a distributed value: where on the mesh it lives, and one [`Spread`] for each
/// mesh axis it is spread over.
///
/// A value lives on a submesh. Along an axis it is not spread over it lives at one index, so a
/// parameter of one stage does not exist on another.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MeshLayout {
    mesh: MeshShape,
    axes: [Placement; MeshAxis::COUNT],
}

impl MeshLayout {
    /// A value that lives at one coordinate only, which holds it whole.
    pub fn at(mesh: MeshShape, coord: MeshCoord) -> Result<Self, MeshError> {
        mesh.check(coord)?;
        Ok(Self {
            mesh,
            axes: MeshAxis::ALL.map(|axis| Placement::At(coord.index(axis))),
        })
    }

    /// A value at the only coordinate of a World of one, which holds it whole.
    pub fn world_of_one() -> Self {
        Self {
            mesh: MeshShape::ONE,
            axes: MeshAxis::ALL.map(|_| Placement::At(0)),
        }
    }

    /// The same value spread along `axis`. This replaces how it was placed there before: the
    /// one index it lived at, or an earlier spread.
    ///
    /// A shard's piece map must name as many holders as the axis has coordinates, a tensor axis
    /// is cut along one mesh axis at most, and every partial spread of one value waits for the
    /// same kind of reduction.
    pub fn across(mut self, axis: MeshAxis, spread: Spread) -> Result<Self, MeshError> {
        let others = || MeshAxis::ALL.into_iter().filter(|&other| other != axis);
        match &spread {
            Spread::Shard { tensor_axis, pieces } => {
                let extent = self.mesh.extent(axis);
                if pieces.holder_extent() != extent {
                    return Err(MeshError::HolderExtent {
                        axis,
                        map: pieces.holder_extent(),
                        mesh: extent,
                    });
                }
                let cut_elsewhere = others().any(|other| {
                    matches!(self.spread(other), Some(Spread::Shard { tensor_axis: cut, .. }) if cut == tensor_axis)
                });
                if cut_elsewhere {
                    return Err(MeshError::TensorAxisCutTwice {
                        tensor_axis: *tensor_axis,
                    });
                }
            }
            Spread::Partial(kind) => {
                let mixed =
                    others().any(|other| matches!(self.spread(other), Some(Spread::Partial(set)) if set != kind));
                if mixed {
                    return Err(MeshError::MixedReduceKinds);
                }
            }
            Spread::Replica => {}
        }
        self.axes[axis.index()] = Placement::Across(spread);
        Ok(self)
    }

    /// The same value placed along `axis` the way `other`, a value on the same mesh, is placed
    /// there.
    pub(super) fn placed_like(mut self, axis: MeshAxis, other: &Self) -> Result<Self, MeshError> {
        match &other.axes[axis.index()] {
            Placement::At(index) => {
                self.axes[axis.index()] = Placement::At(*index);
                Ok(self)
            }
            Placement::Across(spread) => self.across(axis, spread.clone()),
        }
    }

    pub fn mesh(&self) -> MeshShape {
        self.mesh
    }

    /// How the value is spread along `axis`, or `None` when it lives at one index of it.
    pub fn spread(&self, axis: MeshAxis) -> Option<&Spread> {
        match &self.axes[axis.index()] {
            Placement::At(_) => None,
            Placement::Across(spread) => Some(spread),
        }
    }

    /// The one index of `axis` the value lives at, or `None` when it is spread along the axis.
    pub fn pinned(&self, axis: MeshAxis) -> Option<u32> {
        match self.axes[axis.index()] {
            Placement::At(index) => Some(index),
            Placement::Across(_) => None,
        }
    }

    /// Whether the value exists at `coord`.
    pub fn holds(&self, coord: MeshCoord) -> bool {
        self.mesh.contains(coord)
            && MeshAxis::ALL
                .into_iter()
                .all(|axis| self.pinned(axis).is_none_or(|index| index == coord.index(axis)))
    }

    /// The reduction the partial contributions of this value wait for, if it has any.
    pub fn partial_kind(&self) -> Option<ReduceKind> {
        MeshAxis::ALL.into_iter().find_map(|axis| match self.spread(axis) {
            Some(Spread::Partial(kind)) => Some(*kind),
            _ => None,
        })
    }

    /// The first axis along which more than one coordinate holds the same range.
    pub fn replicated_axis(&self) -> Option<MeshAxis> {
        MeshAxis::ALL
            .into_iter()
            .find(|&axis| self.mesh.extent(axis) > 1 && self.spread(axis) == Some(&Spread::Replica))
    }

    /// The executor requires at least one element on each holder of a shard.
    pub(super) fn empty_shard(&self) -> Option<MeshAxis> {
        MeshAxis::ALL.into_iter().find(|&axis| match self.spread(axis) {
            Some(Spread::Shard { pieces, .. }) => {
                (0..self.mesh.extent(axis)).any(|holder| pieces.held_by(holder).is_empty())
            }
            _ => false,
        })
    }

    /// The pieces `coord` holds of the tensor axis that `axis` shards.
    ///
    /// `None` when the value is not sharded along `axis` or does not exist at `coord`.
    pub fn piece_set(&self, axis: MeshAxis, coord: MeshCoord) -> Option<PieceSet> {
        match self.spread(axis)? {
            Spread::Shard { pieces, .. } if self.holds(coord) => Some(pieces.held_by(coord.index(axis))),
            _ => None,
        }
    }
}

impl Canon for ReduceKind {
    fn canon(&self, out: &mut Sink) {
        out.u8(match self {
            Self::Sum => 0,
            Self::WeightedMean => 1,
            Self::SumOfSquares => 2,
            Self::MaxWithIndex => 3,
        });
    }
}

impl Canon for Spread {
    fn canon(&self, out: &mut Sink) {
        match self {
            Self::Shard { tensor_axis, pieces } => {
                out.u8(0);
                out.size(*tensor_axis);
                out.put(&**pieces);
            }
            Self::Replica => out.u8(1),
            Self::Partial(kind) => {
                out.u8(2);
                out.put(kind);
            }
        }
    }
}

impl Canon for Placement {
    fn canon(&self, out: &mut Sink) {
        match self {
            Self::At(index) => {
                out.u8(0);
                out.u32(*index);
            }
            Self::Across(spread) => {
                out.u8(1);
                out.put(spread);
            }
        }
    }
}

impl Canon for MeshLayout {
    fn canon(&self, out: &mut Sink) {
        let Self { mesh, axes } = self;
        out.put(mesh);
        for placement in axes {
            out.put(placement);
        }
    }
}
