//! The V follows the cut-in-half schedule described by Sea AI Lab and
//! [DeepSeek](https://github.com/deepseek-ai/DualPipe#dualpipev). A leg is
//! local: 0 goes towards the turn, 1 comes back. Both count from batch 0.
use super::PipelineSchedule;
use clumsy_tensor::mesh::{
    MeshAxis,
    MeshShape,
};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineOp {
    Forward,
    /// Combined input and parameter VJP.
    Backward,
    /// Return the activation cotangent and keep the weight work.
    Input,
    Weights,
}

use PipelineOp::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct Action {
    pub leg: usize,
    pub op: PipelineOp,
    pub batch: usize,
}

impl PipelineSchedule {
    pub fn partitions(self, ranks: usize) -> usize {
        match self {
            Self::OneFOneB => ranks,
            Self::DualPipeV => 2 * ranks,
        }
    }

    /// Owner of a logical partition in forward order.
    pub fn rank(self, partition: usize, ranks: usize) -> usize {
        if partition < ranks {
            partition
        } else {
            self.partitions(ranks) - 1 - partition
        }
    }

    /// A folded request is explicit. A short window needs a 1F1B cut instead.
    pub fn check(self, mesh: MeshShape, batches: usize) -> crate::Result<()> {
        let ranks = mesh.extent(MeshAxis::Stage) as usize;
        anyhow::ensure!(ranks >= 2 && batches > 0, "need multiple ranks and a nonempty window");
        anyhow::ensure!(
            self != Self::DualPipeV || (mesh.extent(MeshAxis::Replica) == 1 && mesh.extent(MeshAxis::Slice) == 1),
            "DualPipeV split backward needs one replica and one slice; use 1F1B for a combined mesh"
        );
        anyhow::ensure!(
            self != Self::DualPipeV || batches >= 2 * ranks,
            "DualPipeV needs at least two microbatches per rank; use 1F1B for shorter windows"
        );
        anyhow::ensure!(
            batches <= u32::MAX as usize / self.partitions(1),
            "too many microbatches for one pass"
        );
        Ok(())
    }

    // Only the two ends grow with the rank count. Generate the steady-state
    // pairs on demand even if the window covers millions of microbatches.
    pub(super) fn order(self, rank: usize, ranks: usize, batches: usize) -> impl Iterator<Item = Action> {
        let distance = ranks - 1 - rank;
        let mut fill = Vec::new();
        let mut drain = Vec::new();
        let pairs: &[(usize, PipelineOp)];
        let repeats;
        match self {
            Self::OneFOneB => {
                let n = distance.min(batches);
                fill.resize(n, (0, Forward));
                pairs = &[(0, Forward), (0, Backward)];
                repeats = batches - n;
                drain.resize(n, (0, Backward));
            }
            Self::DualPipeV => {
                // The return wave takes two hops for every rank before the turn.
                fill.resize(2 * distance + 1, (0, Forward));
                for _ in 0..rank {
                    fill.extend([(1, Forward), (0, Forward)]);
                }
                fill.push((1, Forward));
                for _ in 0..distance {
                    fill.extend([(1, Input), (1, Weights), (1, Forward)]);
                }
                // Pair a forward on one leg with backward on the other. The
                // executor progresses sends during compute, not two GPU streams.
                pairs = &[(0, Forward), (1, Backward), (1, Forward), (0, Backward)];
                repeats = batches - ranks - distance;
                for _ in 0..distance {
                    drain.extend([(1, Backward), (1, Forward), (0, Backward)]);
                }
                // After the last forward there are R outbound and rank+1
                // return backwards. Pull the last R input gradients forward,
                // filling the remaining gaps with weight work in FIFO order.
                let mut weights = VecDeque::new();
                for (i, leg) in (0..rank)
                    .flat_map(|_| [1, 0])
                    .chain([1])
                    .chain(std::iter::repeat_n(0, distance + 1))
                    .enumerate()
                {
                    if i <= rank {
                        drain.push((leg, Backward));
                    } else {
                        drain.push((leg, Input));
                        weights.push_back(leg);
                        if weights.len() > rank.div_ceil(2) {
                            drain.push((weights.pop_front().unwrap(), Weights));
                        }
                    }
                }
                drain.extend(weights.into_iter().map(|leg| (leg, Weights)));
            }
        }
        let mut next = [[0; 3]; 2];
        fill.into_iter()
            .chain(std::iter::repeat_n(pairs, repeats).flatten().copied())
            .chain(drain)
            .map(move |(leg, op)| {
                let counters = &mut next[leg];
                let slot = match op {
                    Forward => 0,
                    Backward | Input => 1,
                    Weights => 2,
                };
                let batch = counters[slot];
                counters[slot] += 1;
                if op == Backward {
                    counters[2] += 1;
                }
                Action { leg, op, batch }
            })
    }
}
