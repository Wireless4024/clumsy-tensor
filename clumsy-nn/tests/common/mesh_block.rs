//! A feed-forward block on a mesh, and stores that hold a part of what it trains.
use std::sync::Arc;

use clumsy_nn::*;
use clumsy_tensor::StorageFormat;
use clumsy_tensor::mesh::{
    Declared,
    GradientPlacement,
    InputBinding,
    MeshAxis,
    MeshCoord,
    MeshLayout,
    MeshShape,
    MeshValue,
    PieceMap,
    RegionOutput,
    Spread,
    ValueLabel,
};
use clumsy_tensor::optim::OptimizerElement;
use serde::Serialize;
use serde::de::DeserializeOwned;

/// A working element type of an optimizer that the tests read as `f64`.
pub trait Real: OptimizerElement + Serialize + DeserializeOwned {
    fn of(value: f64) -> Self;
    fn wide(self) -> f64;
}
impl Real for f64 {
    fn of(value: f64) -> Self {
        value
    }
    fn wide(self) -> f64 {
        self
    }
}
impl Real for f32 {
    fn of(value: f64) -> Self {
        value as f32
    }
    fn wide(self) -> f64 {
        self.into()
    }
}

/// The elements of a whole value of dims `whole`, in row-major order: a wave that no two
/// values share.
pub fn wave(whole: &[usize], phase: f64) -> Vec<f64> {
    let count: usize = whole.iter().product();
    (0..count).map(|at| (0.37 * at as f64 + phase).sin() * 0.5).collect()
}

/// The elements `held` lists of the whole `values`, in the order its tensor lists them.
pub fn part(values: &[f64], held: &Held) -> Vec<f64> {
    let whole = held.whole();
    let listed = |at: usize| {
        // The index of the element along each axis, from its place in row-major order.
        let mut rest = at;
        let mut index = vec![0; whole.len()];
        for (axis, extent) in whole.iter().enumerate().rev() {
            index[axis] = rest % extent;
            rest /= extent;
        }
        (held.cuts().iter()).all(|cut| cut.ranges().any(|range| range.contains(&index[cut.axis()])))
    };
    (values.iter().enumerate())
        .filter(|(at, _)| listed(*at))
        .map(|(_, value)| *value)
        .collect()
}

pub fn tensor<T: Real>(values: &[f64], dims: &[usize]) -> Result<Tensor> {
    let values: Vec<T> = values.iter().map(|value| T::of(*value)).collect();
    Tensor::from_vec(values, dims)
}

pub fn read<T: Real>(value: &Tensor) -> Result<Vec<f64>> {
    Ok(value.as_slice::<T>()?.iter().map(|value| value.wide()).collect())
}

pub fn builder<T: Real>(state: &VarStore) -> VarBuilder {
    VarBuilder::from_store(state.clone(), T::DTYPE, Device::Cpu).pp("optimizer")
}

pub fn config<T: Real>() -> AdamWConfig<T> {
    AdamWConfig {
        learning_rate: T::of(1e-2),
        weight_decay: T::of(1e-2),
        ..Default::default()
    }
}

pub const REPLICA: MeshAxis = MeshAxis::Replica;
pub const SLICE: MeshAxis = MeshAxis::Slice;
pub const SAMPLES: usize = 6;
pub const WIDTH: usize = 4;
pub const INNER: usize = 5;
/// The whole dims of the inputs of [`block`]: the samples, then what is trained.
pub const DIMS: [&[usize]; 5] = [
    &[SAMPLES, WIDTH],
    &[WIDTH],
    &[INNER, WIDTH],
    &[INNER, WIDTH],
    &[WIDTH, INNER],
];
/// The tensor axis each trained input is cut on along the slices, if it is cut.
pub const CUT: [Option<usize>; 5] = [None, None, Some(0), Some(0), Some(1)];
pub const NAMES: [&str; 5] = ["samples", "scale", "gate", "up", "down"];

/// A data-parallel program in which every replica stores and steps its own weights.
pub fn replicated(labels: &[ValueLabel; 5]) -> [Declared; 5] {
    core::array::from_fn(|input| {
        let label = labels[input].clone();
        let binding = (input != 0).then(|| InputBinding {
            name: NAMES[input].into(),
            gradient: GradientPlacement::Via(label.layout.clone()),
            compute: label.layout.clone(),
        });
        Declared {
            label,
            tracked: true,
            binding,
        }
    })
}

/// `down(silu(gate(h)) * up(h)) + h` with `h = x * scale`: the gate and up weights are cut by
/// output row and the down weight by input column.
pub async fn block([x, scale, gate, up, down]: [MeshValue; 5]) -> anyhow::Result<[RegionOutput; 1]> {
    let hidden = x.mul(&scale).await?;
    let gated = hidden.linear(&gate).await?.silu().await?;
    let inner = gated.mul(&hidden.linear(&up).await?).await?;
    let sum = inner.linear_partial(&down).await?.all_reduce(SLICE).await?;
    Ok([sum.add(&hidden).await?.into()])
}

/// The labels of the inputs of [`block`] on `mesh`: the replicas hold the samples by
/// `samples` and a copy of what is trained, and the slices hold the inner axis by `inner`.
pub fn labels(mesh: MeshShape, samples: &Arc<PieceMap>, inner: &Arc<PieceMap>, dtype: DType) -> [ValueLabel; 5] {
    core::array::from_fn(|input| {
        let (along_replica, along_slice) = match (input, CUT[input]) {
            (0, _) => {
                let pieces = samples.clone();
                (Spread::Shard { tensor_axis: 0, pieces }, Spread::Replica)
            }
            (_, Some(tensor_axis)) => {
                let pieces = inner.clone();
                (Spread::Replica, Spread::Shard { tensor_axis, pieces })
            }
            (_, None) => (Spread::Replica, Spread::Replica),
        };
        let layout = MeshLayout::at(mesh, MeshCoord::ORIGIN).unwrap();
        let layout = layout.across(SLICE, along_slice).unwrap();
        ValueLabel {
            layout: layout.across(REPLICA, along_replica).unwrap(),
            dims: DIMS[input].into(),
            format: StorageFormat::Dense(dtype),
        }
    })
}
