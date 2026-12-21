//! Random draws addressed by what they are, not by when they happen.
//!
//! An element of a draw is a function of four things: the seed, the site (the logical operation
//! that draws), the stream (the caller's count of steps, samples or tokens) and the element's
//! row-major index in the global shape of the value. No mesh coordinate enters, so a coordinate
//! that holds a shard draws exactly the elements the unsharded value has there, the copies of a
//! replica are one value, and moving an element to another coordinate does not change it.

use core::ops::Range;

use anyhow::Context as _;
use clumsy_compute::rng::{
    block,
    join,
};

use super::canon::{
    Canon,
    Sink,
};
use super::scope::Seat;
use super::{
    MeshAxis,
    MeshCoord,
    MeshValue,
    OpClass,
    OpKey,
    Spread,
    ValueLabel,
    value,
};
use crate::operation::shape::cat;
use crate::rng::{
    Sampler,
    addressed,
};
use crate::{
    DType,
    Result,
    StorageFormat,
    Tensor,
};

const UNIFORM: OpKey = OpKey {
    key: "clumsy.mesh.uniform",
    version: 1,
};
const NORMAL: OpKey = OpKey {
    key: "clumsy.mesh.normal",
    version: 1,
};

/// Keeps the generator keys of mesh draws apart from every other use of the same seed.
const DOMAIN: u64 = u64::from_be_bytes(*b"meshdraw");

/// Which numbers a draw gets.
///
/// The generator key is derived from `seed` and `site`, and `stream` selects one stream under
/// it. A draw is therefore independent of what an [`Rng`](crate::Rng) of the same seed gives,
/// and of every other site and stream, as far as two 64-bit keys do not happen to coincide.
///
/// No mesh coordinate enters the address. The copies of a replica are one value, so replicas
/// that need different numbers, as for the samples each one trains on, shard the sample axis of
/// one global value along the replica axis.
///
/// The row of a region records `site` and refuses a second draw with the same one. `seed` and
/// `stream` are run values like the pass number: nothing compares them between coordinates, so
/// every coordinate must pass the same ones. Sites are the author's to keep distinct across
/// the regions that share a seed. A region followed once per layer has one site per draw, and
/// gives each layer its own numbers through the seed or the stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DrawKey {
    pub seed: u64,
    /// The logical operation that draws.
    pub site: u64,
    /// Which draw of the site this is: the training step, sample or token the caller counts.
    pub stream: u64,
}

impl DrawKey {
    /// The key the generator runs under.
    fn generator(self) -> u64 {
        let words = block(self.seed, DOMAIN, self.site);
        join(words[0], words[1])
    }
}

/// What a draw samples. Two distributions are the same when their parameters have the same
/// bits.
#[derive(Clone, Copy, Debug)]
pub enum Distribution {
    /// Values in `[min, max)`, up to the final rounding of the element type.
    Uniform {
        min: f64,
        max: f64,
    },
    Normal {
        mean: f64,
        std: f64,
    },
}

impl Distribution {
    fn bits(self) -> (bool, u64, u64) {
        match self {
            Self::Uniform { min, max } => (false, min.to_bits(), max.to_bits()),
            Self::Normal { mean, std } => (true, mean.to_bits(), std.to_bits()),
        }
    }

    /// The distribution with its parameters checked in the precision an element of `dtype` is
    /// sampled in.
    pub(super) fn sampler(self, dtype: DType) -> Result<Sampler> {
        match self {
            Self::Uniform { min, max } => Sampler::uniform(dtype, min, max),
            Self::Normal { mean, std } => Sampler::normal(dtype, mean, std),
        }
    }
}

impl PartialEq for Distribution {
    fn eq(&self, other: &Self) -> bool {
        self.bits() == other.bits()
    }
}

impl Eq for Distribution {}

/// Draw a value spread as `label` says from the uniform distribution over `[min, max)`. The
/// final rounding of a BF16 value can reach `max`.
///
/// `label` is declared like an input of the region: replicas, shards and pinned indices over
/// the region's mesh, the global shape, and a dense F32, F64 or BF16 format. Each coordinate
/// draws the elements it holds. The result is never tracked: a drawn parameter is the output
/// of one region and a tracked input of the next.
///
/// The row records the site, the label and the parameters, and a run that draws anything else
/// is refused. See [`DrawKey`] for what it cannot check.
///
/// The values are defined by their address, not by how they are filled. A coordinate fills each
/// run of consecutive global indices it holds with a launch and an allocation of its own and
/// joins them, so a shard along the last tensor axis costs at least one of each per row.
/// Uniform values are the same bits on every backend. Normal values are the same bits on one
/// backend and build, and agree within rounding across backends, so a replica on a mixed mesh
/// is one value only that closely. A coordinate that launches a fill is refused while a graph
/// is captured.
///
/// Only values are drawn here. A dropout mask is not: [`Rng::dropout`](crate::Rng::dropout)
/// addresses its mask from element zero of the tensor it is given.
pub async fn uniform(key: DrawKey, label: ValueLabel, min: f64, max: f64) -> Result<MeshValue> {
    draw(UNIFORM, key, label, Distribution::Uniform { min, max }).await
}

/// Draw a value spread as `label` says from the normal distribution. A deviation of zero gives
/// the mean everywhere. Everything else is as for [`uniform`].
pub async fn normal(key: DrawKey, label: ValueLabel, mean: f64, std: f64) -> Result<MeshValue> {
    draw(NORMAL, key, label, Distribution::Normal { mean, std }).await
}

async fn draw(op: OpKey, key: DrawKey, label: ValueLabel, distribution: Distribution) -> Result<MeshValue> {
    let class = OpClass::Draw {
        site: key.site,
        label,
        distribution,
    };
    value::source(op, class, async |seat, step| fill(seat, step, key).await).await
}

/// This coordinate's local tensor of the draw the row has at `step`.
async fn fill(seat: &Seat, step: u32, key: DrawKey) -> Result<Tensor> {
    let OpClass::Draw {
        label, distribution, ..
    } = &seat.plan.steps()[step as usize].class
    else {
        anyhow::bail!("step {step} of the row is not a draw");
    };
    let StorageFormat::Dense(dtype) = label.format else {
        anyhow::bail!("step {step} draws a value that is not dense");
    };
    let sampler = distribution.sampler(dtype)?;
    let dims = label
        .local_dims(seat.coord)
        .context("a draw is made where its value lives")?;
    let (seed, stream) = (key.generator(), key.stream);
    // Nothing is drawn for a value without elements here or without randomness.
    let runs = if dims.contains(&0) || sampler.is_constant() {
        Vec::new()
    } else {
        runs(label, seat.coord)
    };
    match runs[..] {
        [] => Ok(addressed(seed, stream, 0, &dims, &seat.device, sampler)
            .await?
            .into_tensor()),
        [(first, len)] => {
            anyhow::ensure!(
                len == dims.iter().product::<usize>(),
                "the one run of a draw is every element held here"
            );
            let whole = addressed(seed, stream, first, &dims, &seat.device, sampler).await?;
            Ok(whole.into_tensor())
        }
        _ => {
            let mut parts = Vec::with_capacity(runs.len());
            for (first, len) in runs {
                let part = addressed(seed, stream, first, &[len], &seat.device, sampler).await?;
                parts.push(part.into_tensor());
            }
            cat(&parts[..], 0).await?.reshape(&dims[..])
        }
    }
}

/// The runs of consecutive global row-major indices that `coord` holds of `label`, each as its
/// first index and its length, in the row-major order of the local tensor.
fn runs(label: &ValueLabel, coord: MeshCoord) -> Vec<(u64, usize)> {
    let dims = &label.dims;
    // By tensor axis: the global ranges held here, ascending.
    let mut held: Vec<Vec<Range<usize>>> = dims
        .iter()
        .map(|&extent| core::iter::once(0..extent).collect())
        .collect();
    // The last tensor axis a shard cuts. Every axis after it is held whole.
    let mut cut = None;
    for axis in MeshAxis::ALL {
        if let Some(Spread::Shard { tensor_axis, pieces }) = label.layout.spread(axis) {
            let set = pieces.held_by(coord.index(axis));
            held[*tensor_axis] = set.ranges().map(|(global, _)| global).collect();
            cut = cut.max(Some(*tensor_axis));
        }
    }
    let mut strides = vec![1u64; dims.len()];
    for axis in (1..dims.len()).rev() {
        strides[axis - 1] = strides[axis] * dims[axis] as u64;
    }
    let Some(cut) = cut else {
        let count: usize = dims.iter().product();
        return vec![(0, count)];
    };

    let leading: Vec<Vec<usize>> = held[..cut]
        .iter()
        .map(|ranges| ranges.iter().cloned().flatten().collect())
        .collect();
    let mut runs: Vec<(u64, usize)> = Vec::new();
    if leading.iter().any(Vec::is_empty) {
        return runs;
    }
    let block = strides[cut];
    let mut position = vec![0; cut];
    loop {
        let before: u64 = position
            .iter()
            .zip(&leading)
            .zip(&strides)
            .map(|((&at, indices), stride)| indices[at] as u64 * stride)
            .sum();
        for range in &held[cut] {
            let first = before + range.start as u64 * block;
            let len = range.len() * block as usize;
            match runs.last_mut() {
                // Two ranges that meet are one run.
                Some((start, run)) if *start + *run as u64 == first => *run += len,
                _ => runs.push((first, len)),
            }
        }
        // The next combination of held indices before the cut axis, last axis fastest.
        let mut axis = cut;
        loop {
            if axis == 0 {
                return runs;
            }
            axis -= 1;
            position[axis] += 1;
            if position[axis] < leading[axis].len() {
                break;
            }
            position[axis] = 0;
        }
    }
}

impl Canon for Distribution {
    fn canon(&self, out: &mut Sink) {
        let (kind, first, second) = match *self {
            Self::Uniform { min, max } => (0, min, max),
            Self::Normal { mean, std } => (1, mean, std),
        };
        out.u8(kind);
        out.u64(first.to_bits());
        out.u64(second.to_bits());
    }
}
