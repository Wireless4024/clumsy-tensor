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
//! The rulebook works on labels alone. [`compose`] gives the label of an operation's result or
//! the [`Refusal`] that names the missing step, and [`adjoint`] says how the cotangents it
//! sends back are spread. A region is one member function over [`MeshValue`],
//! [`MeshPartial`], [`MeshMean`] and [`MeshMax`]. [`dry_run`] records it as a
//! [`SemanticPlan`]: its steps, the exchanges its transitions perform, and the exchanges its
//! backward pass owes. [`follow`] then runs the same
//! region at one coordinate on its local tensors: every step is checked against the row, and a
//! transition hands its payloads to the other coordinates through an [`Exchange`]. The [`Run`]
//! it returns takes cotangents of the outputs back to the inputs, through the backward
//! exchanges of the row. A region gets its random values from [`uniform`] and [`normal`]: each
//! element is addressed by a [`DrawKey`] and its place in the global shape, so every coordinate
//! draws the elements it holds whatever the others do.
//! [`local`](fn@local) runs a declared [`LocalOperation`] on complete independent units and inserts
//! the reductions its cuts require.
//!
//! Labels and plans are plain data. They name no tensor or device, only a storage format, so
//! they can be built, compared and sent to another thread without touching a payload.
//!
//! The members of a gang are processes, and `wasm32` has none. What is built there is what one
//! thread runs: the labels, the plans, the regions and the [`LocalExchange`] between their
//! coordinates. [`World`] has no value on that target, and the carriers of a gang are left out.

mod canon;
#[cfg(not(target_arch = "wasm32"))]
mod cohort;
mod draw;
mod error;
mod exchange;
mod handoff;
mod identity;
#[cfg(not(target_arch = "wasm32"))]
mod joined;
mod layout;
mod local;
#[cfg(not(target_arch = "wasm32"))]
mod payload;
mod pieces;
mod plan;
mod refusal;
mod rules;
mod scope;
mod tape;
#[cfg(feature = "fastrace")]
mod tracing;
mod transit;
mod value;
#[cfg(not(target_arch = "wasm32"))]
mod world;

#[cfg(not(target_arch = "wasm32"))]
pub use cohort::Decided;
pub use draw::{
    Distribution,
    DrawKey,
    normal,
    uniform,
};
pub use error::MeshError;
pub use exchange::ExchangeKey;
pub use handoff::{
    Exchange,
    Landing,
    LocalExchange,
    Underway,
};
pub use identity::{
    MeshAxis,
    MeshCoord,
    MeshShape,
};
#[cfg(not(target_arch = "wasm32"))]
pub use joined::{
    GangExchange,
    Seating,
};
pub use layout::{
    MeshLayout,
    ReduceKind,
    Spread,
};
pub use local::{
    LocalDeclaration,
    LocalOperation,
    LocalStep,
    LogicalTensor,
    UnitAxis,
    UnitFamily,
    UnitOutput,
};
pub use pieces::{
    PieceMap,
    PieceSet,
};
pub use plan::{
    ExchangeEntry,
    GradientPlacement,
    InputBinding,
    OpKey,
    PlannedValue,
    SemanticPlan,
    Step,
    Use,
    ValueId,
};
pub use refusal::{
    Algorithm,
    Cause,
    DrawFault,
    InputFault,
    Lowering,
    Refusal,
    RefusedAt,
    Rule,
};
pub use rules::{
    OpClass,
    Transition,
    TransitionKind,
    ValueLabel,
    adjoint,
    compose,
    declared_cotangent,
};
pub use scope::{
    Declared,
    RegionInputs,
    dry_run,
    follow,
};
pub use tape::{
    Run,
    WeightGradients,
};
pub use value::{
    MeshMax,
    MeshMean,
    MeshPartial,
    MeshValue,
    RegionOutput,
    local,
};
#[cfg(not(target_arch = "wasm32"))]
pub use world::{
    World,
    exit_status,
    leave,
    leaving,
};

#[cfg(target_arch = "wasm32")]
/// The World a program runs in. Entering one and opening its windows go through
/// `clumsy_runtime::gang`, which is built on processes and left out of `wasm32`. The type has
/// no value there. It lets code that names a World or gathers an update through one compile;
/// the part of it that needs a World is never reached.
pub enum World {}

#[cfg(target_arch = "wasm32")]
impl World {
    /// Never called: there is no World to gather through.
    pub async fn gather_update(
        &self,
        _pass: u64,
        _plan: &SemanticPlan,
        _coord: MeshCoord,
        _input: usize,
        _part: &crate::Tensor,
    ) -> crate::Result<crate::Tensor> {
        match *self {}
    }
}

// Labels, refusals and plans are plain data that another thread may read.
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
    crosses_threads::<ValueLabel>();
    crosses_threads::<OpClass>();
    crosses_threads::<DrawKey>();
    crosses_threads::<Refusal>();
    crosses_threads::<SemanticPlan>();
};
