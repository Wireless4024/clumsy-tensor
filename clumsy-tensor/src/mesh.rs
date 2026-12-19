//! Distributed values: what each coordinate's local tensor means for one logical value.
//!
//! A mesh names the logical axes of a World: replica, stage and slice. A value lives on part of
//! that mesh. Along each axis it is spread over, its [`MeshLayout`] says whether the local
//! tensors are shards, replicas or partial contributions to a reduction. A [`PieceMap`] cuts one
//! tensor axis into logical pieces and records who holds each piece, and an [`ExchangeKey`]
//! names one hand-off between two coordinates.
//!
//! In a World of one ([`MeshShape::ONE`]) there is a single coordinate and it holds every value
//! whole: [`MeshLayout::world_of_one`] and [`PieceMap::whole`] describe that case.
//!
//! The types here are plain data. They name no tensor, device or element type, so a label can be
//! built, compared and sent to another thread without touching a payload.

mod error;
mod exchange;
mod identity;
mod layout;
mod pieces;

pub use error::MeshError;
pub use exchange::ExchangeKey;
pub use identity::{
    MeshAxis,
    MeshCoord,
    MeshShape,
};
pub use layout::{
    MeshLayout,
    ReduceKind,
    Spread,
};
pub use pieces::{
    PieceMap,
    PieceSet,
};

// A label travels with the plan that carries it, so every label type crosses threads.
const _: () = {
    const fn crosses_threads<T: Send + Sync>() {}
    crosses_threads::<MeshError>();
    crosses_threads::<ExchangeKey>();
    crosses_threads::<MeshAxis>();
    crosses_threads::<MeshCoord>();
    crosses_threads::<MeshShape>();
    crosses_threads::<MeshLayout>();
    crosses_threads::<ReduceKind>();
    crosses_threads::<Spread>();
    crosses_threads::<PieceMap>();
    crosses_threads::<PieceSet>();
};
