//! Mesh identity: the logical axes of a World, its shape and one coordinate in it.

use core::fmt;

use super::MeshError;
use super::canon::{
    Canon,
    Sink,
};

/// A logical axis of the mesh.
///
/// Replicas hold copies of the model, stages hold consecutive parts of it, and slices share one
/// part of it between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MeshAxis {
    Replica,
    Stage,
    Slice,
}

impl MeshAxis {
    /// Every axis, in the order a coordinate lists them.
    pub const ALL: [Self; 3] = [Self::Replica, Self::Stage, Self::Slice];
    pub(super) const COUNT: usize = Self::ALL.len();

    pub(super) const fn index(self) -> usize {
        self as usize
    }
}

impl fmt::Display for MeshAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Replica => "replica",
            Self::Stage => "stage",
            Self::Slice => "slice",
        })
    }
}

/// The number of coordinates along each mesh axis. Every extent is at least one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshShape {
    extents: [u32; MeshAxis::COUNT],
}

impl MeshShape {
    /// A World of one: a single coordinate, which holds every value whole.
    pub const ONE: Self = Self {
        extents: [1; MeshAxis::COUNT],
    };

    pub fn new(replica: u32, stage: u32, slice: u32) -> Result<Self, MeshError> {
        let extents = [replica, stage, slice];
        match MeshAxis::ALL.into_iter().find(|axis| extents[axis.index()] == 0) {
            Some(axis) => Err(MeshError::EmptyAxis(axis)),
            None => Ok(Self { extents }),
        }
    }

    pub const fn extent(self, axis: MeshAxis) -> u32 {
        self.extents[axis.index()]
    }

    /// Refuses a coordinate that lies outside the mesh, naming the axis it leaves by.
    pub fn check(self, coord: MeshCoord) -> Result<(), MeshError> {
        match MeshAxis::ALL
            .into_iter()
            .find(|&axis| coord.index(axis) >= self.extent(axis))
        {
            Some(axis) => Err(MeshError::CoordOutOfMesh {
                axis,
                index: coord.index(axis),
                extent: self.extent(axis),
            }),
            None => Ok(()),
        }
    }

    pub fn contains(self, coord: MeshCoord) -> bool {
        self.check(coord).is_ok()
    }

    /// Every coordinate of the mesh, replica outermost and slice innermost.
    pub fn coords(self) -> impl Iterator<Item = MeshCoord> {
        let [replicas, stages, slices] = self.extents;
        (0..replicas).flat_map(move |replica| {
            (0..stages).flat_map(move |stage| (0..slices).map(move |slice| MeshCoord::new(replica, stage, slice)))
        })
    }
}

/// One position in the mesh: an index along each axis.
///
/// A coordinate is logical. It says nothing about the device, process or thread that runs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MeshCoord {
    indices: [u32; MeshAxis::COUNT],
}

impl MeshCoord {
    /// The only coordinate of a World of one.
    pub const ORIGIN: Self = Self {
        indices: [0; MeshAxis::COUNT],
    };

    pub const fn new(replica: u32, stage: u32, slice: u32) -> Self {
        Self {
            indices: [replica, stage, slice],
        }
    }

    pub const fn index(self, axis: MeshAxis) -> u32 {
        self.indices[axis.index()]
    }

    /// The coordinate that differs from this one only along `axis`.
    #[must_use]
    pub const fn with(self, axis: MeshAxis, index: u32) -> Self {
        let mut indices = self.indices;
        indices[axis.index()] = index;
        Self { indices }
    }
}

impl fmt::Display for MeshCoord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [replica, stage, slice] = self.indices;
        write!(f, "(replica {replica}, stage {stage}, slice {slice})")
    }
}

impl Canon for MeshAxis {
    fn canon(&self, out: &mut Sink) {
        out.u8(match self {
            Self::Replica => 0,
            Self::Stage => 1,
            Self::Slice => 2,
        });
    }
}

impl Canon for MeshShape {
    fn canon(&self, out: &mut Sink) {
        let Self { extents } = self;
        for extent in extents {
            out.u32(*extent);
        }
    }
}
