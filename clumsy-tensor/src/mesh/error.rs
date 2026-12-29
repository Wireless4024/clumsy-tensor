//! Why a mesh identity, piece map or layout was refused.

use core::fmt;

use super::MeshAxis;

/// A description that does not name a valid placement of a value on a mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshError {
    /// A mesh axis was given no coordinates.
    EmptyAxis(MeshAxis),
    /// A coordinate lies outside the mesh.
    CoordOutOfMesh { axis: MeshAxis, index: u32, extent: u32 },
    /// A piece map was given a granule of zero elements.
    ZeroGranule,
    /// The number of shares must fit a nonempty mesh axis.
    ShareCount(usize),
    /// This holder's share is zero or rounds to no elements.
    EmptyShare(u32),
    /// A cut is not strictly between the previous cut and the end of the axis.
    CutOutOfOrder { cut: usize, previous: usize, extent: usize },
    /// A cut falls inside an encoding granule.
    SplitGranule { cut: usize, granule: usize },
    /// The holders do not name exactly one holder for each piece.
    HolderCount { pieces: usize, holders: usize },
    /// A piece is held at an index the spread axis does not have.
    HolderOutOfAxis { piece: usize, holder: u32, extent: u32 },
    /// A shard's piece map was built for a different number of holders than the mesh axis has.
    HolderExtent { axis: MeshAxis, map: u32, mesh: u32 },
    /// Two mesh axes cut the same tensor axis.
    TensorAxisCutTwice { tensor_axis: usize },
    /// Partial contributions of one value wait for different kinds of reduction.
    MixedReduceKinds,
}

impl fmt::Display for MeshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyAxis(axis) => write!(f, "mesh axis {axis} has no coordinates"),
            Self::CoordOutOfMesh { axis, index, extent } => {
                write!(f, "index {index} is outside mesh axis {axis} of extent {extent}")
            }
            Self::ZeroGranule => f.write_str("a piece map needs a granule of at least one element"),
            Self::ShareCount(n) => write!(
                f,
                "{n} shares do not name a nonempty mesh axis of up to {} holders",
                u32::MAX
            ),
            Self::EmptyShare(holder) => write!(f, "the share of holder {holder} leaves it no elements"),
            Self::CutOutOfOrder { cut, previous, extent } => {
                write!(
                    f,
                    "cut {cut} is not strictly between {previous} and the axis end {extent}"
                )
            }
            Self::SplitGranule { cut, granule } => write!(f, "cut {cut} splits a granule of {granule} elements"),
            Self::HolderCount { pieces, holders } => write!(f, "{pieces} pieces were given {holders} holders"),
            Self::HolderOutOfAxis { piece, holder, extent } => {
                write!(
                    f,
                    "piece {piece} is held at index {holder} of an axis of extent {extent}"
                )
            }
            Self::HolderExtent { axis, map, mesh } => {
                write!(f, "the piece map names {map} holders but mesh axis {axis} has {mesh}")
            }
            Self::TensorAxisCutTwice { tensor_axis } => write!(f, "two mesh axes cut tensor axis {tensor_axis}"),
            Self::MixedReduceKinds => f.write_str("partials of one value wait for different kinds of reduction"),
        }
    }
}

impl core::error::Error for MeshError {}
