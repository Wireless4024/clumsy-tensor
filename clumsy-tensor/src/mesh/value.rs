//! The values of a region. A partial is a type of its own with only the linear operations.
//!
//! Every method checks its operands against the rulebook and records its step before its first
//! suspension point, so a refusal arrives before any arithmetic.

use std::sync::Arc;

use clumsy_compute::ops::Silu;

use super::scope::record;
use super::{
    MeshAxis,
    OpClass,
    OpKey,
    PieceMap,
    Transition,
    ValueId,
};
use crate::Result;

const ADD: OpKey = OpKey {
    key: "clumsy.mesh.add",
    version: 1,
};
const MUL: OpKey = OpKey {
    key: "clumsy.mesh.mul",
    version: 1,
};
const LINEAR: OpKey = OpKey {
    key: "clumsy.mesh.linear",
    version: 1,
};
const LINEAR_CLASS: OpClass = OpClass::MatMul { rhs_transposed: true };

/// A value of one region.
#[derive(Clone, Copy, Debug)]
pub(super) struct Handle {
    pub(super) scope: u64,
    pub(super) id: ValueId,
}

/// A whole distributed value inside a region: along every mesh axis it is a replica, a shard,
/// or lives at one index.
#[derive(Clone, Debug)]
pub struct MeshValue(Handle);

/// Contributions to a sum that has not happened yet.
///
/// The operations a sum cannot pass through are not methods of this type, so a region that
/// applies one to contributions does not compile. An activation:
///
/// ```compile_fail,E0599
/// # use clumsy_tensor::mesh::MeshPartial;
/// async fn nonlinear(partial: &MeshPartial) -> clumsy_tensor::Result<()> {
///     partial.silu().await?;
///     Ok(())
/// }
/// ```
///
/// A bias added to every contribution:
///
/// ```compile_fail,E0308
/// # use clumsy_tensor::mesh::{MeshPartial, MeshValue};
/// async fn bias(partial: &MeshPartial, bias: &MeshValue) -> clumsy_tensor::Result<()> {
///     partial.add(bias).await?;
///     Ok(())
/// }
/// ```
///
/// A product of two partials:
///
/// ```compile_fail,E0308
/// # use clumsy_tensor::mesh::MeshPartial;
/// async fn product(lhs: &MeshPartial, rhs: &MeshPartial) -> clumsy_tensor::Result<()> {
///     lhs.mul(rhs).await?;
///     Ok(())
/// }
/// ```
///
/// Reducing first makes each of them legal:
///
/// ```
/// # use clumsy_tensor::mesh::{MeshAxis, MeshPartial, MeshValue};
/// async fn reduced(lhs: &MeshPartial, rhs: &MeshPartial, bias: &MeshValue) -> clumsy_tensor::Result<MeshValue> {
///     let lhs = lhs.all_reduce(MeshAxis::Slice).await?;
///     let rhs = rhs.all_reduce(MeshAxis::Slice).await?;
///     lhs.mul(&rhs).await?.silu().await?.add(bias).await
/// }
/// ```
#[derive(Clone, Debug)]
pub struct MeshPartial(Handle);

/// What a region hands back.
#[derive(Clone, Debug)]
pub enum RegionOutput {
    Value(MeshValue),
    Partial(MeshPartial),
}

impl RegionOutput {
    pub(super) fn handle(&self) -> Handle {
        match self {
            Self::Value(value) => value.0,
            Self::Partial(partial) => partial.0,
        }
    }
}

impl From<MeshValue> for RegionOutput {
    fn from(value: MeshValue) -> Self {
        Self::Value(value)
    }
}

impl From<MeshPartial> for RegionOutput {
    fn from(partial: MeshPartial) -> Self {
        Self::Partial(partial)
    }
}

fn whole(op: OpKey, class: OpClass, operands: &[Handle]) -> Result<MeshValue> {
    Ok(MeshValue(record(op, class, operands, false)?))
}

fn contribution(op: OpKey, class: OpClass, operands: &[Handle]) -> Result<MeshPartial> {
    Ok(MeshPartial(record(op, class, operands, true)?))
}

fn transition(transition: Transition, source: Handle) -> Result<MeshValue> {
    whole(
        OpKey::transition(transition.kind()),
        OpClass::Transition(transition),
        &[source],
    )
}

impl MeshValue {
    pub(super) fn new(scope: u64, id: ValueId) -> Self {
        Self(Handle { scope, id })
    }

    /// `x * sigmoid(x)`, element by element.
    pub async fn silu(&self) -> Result<Self> {
        whole(OpKey::of::<Silu>(), OpClass::Elementwise, &[self.0])
    }

    pub async fn add(&self, other: &Self) -> Result<Self> {
        whole(ADD, OpClass::Add, &[self.0, other.0])
    }

    pub async fn mul(&self, other: &Self) -> Result<Self> {
        whole(MUL, OpClass::Mul, &[self.0, other.0])
    }

    /// The matrix product of `self` with the transpose of `weight`, whose shape is
    /// `[out, in]`. It is refused when the result is a partial: [`Self::linear_partial`]
    /// states that outcome.
    pub async fn linear(&self, weight: &Self) -> Result<Self> {
        whole(LINEAR, LINEAR_CLASS, &[self.0, weight.0])
    }

    /// The same product where both operands hold the same pieces of the contracted axis, so
    /// each coordinate computes one term of the sum. It is refused when the result is whole.
    pub async fn linear_partial(&self, weight: &Self) -> Result<MeshPartial> {
        contribution(LINEAR, LINEAR_CLASS, &[self.0, weight.0])
    }

    /// Shard to replica along `axis`.
    pub async fn all_gather(&self, axis: MeshAxis) -> Result<Self> {
        transition(Transition::AllGather { axis }, self.0)
    }

    /// Replica to shard along `axis`: each coordinate keeps its pieces of `tensor_axis`.
    pub async fn take_shard(&self, axis: MeshAxis, tensor_axis: usize, pieces: Arc<PieceMap>) -> Result<Self> {
        let take = Transition::TakeShard {
            axis,
            tensor_axis,
            pieces,
        };
        transition(take, self.0)
    }

    /// A value that lives at index `root` of `axis` to a replica along it.
    pub async fn broadcast_from(&self, axis: MeshAxis, root: u32) -> Result<Self> {
        transition(Transition::BroadcastFrom { axis, root }, self.0)
    }
}

impl MeshPartial {
    pub async fn add(&self, other: &Self) -> Result<Self> {
        contribution(ADD, OpClass::Add, &[self.0, other.0])
    }

    pub async fn mul(&self, whole: &MeshValue) -> Result<Self> {
        contribution(MUL, OpClass::Mul, &[self.0, whole.0])
    }

    /// The matrix product of every contribution with the transpose of `weight`.
    pub async fn linear(&self, weight: &MeshValue) -> Result<Self> {
        contribution(LINEAR, LINEAR_CLASS, &[self.0, weight.0])
    }

    /// Partial to replica along `axis`: every coordinate ends with the sum.
    pub async fn all_reduce(&self, axis: MeshAxis) -> Result<MeshValue> {
        transition(Transition::AllReduce { axis }, self.0)
    }

    /// Partial to shard along `axis`: each coordinate ends with its pieces of the sum.
    pub async fn reduce_scatter(&self, axis: MeshAxis, tensor_axis: usize, pieces: Arc<PieceMap>) -> Result<MeshValue> {
        let scatter = Transition::ReduceScatter {
            axis,
            tensor_axis,
            pieces,
        };
        transition(scatter, self.0)
    }
}
