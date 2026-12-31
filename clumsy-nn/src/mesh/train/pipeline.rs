//! One process per coordinate. Each row stops at its partition boundary: the
//! schedule, not a collective inside `follow`, owns each hand-off.
use super::*;
use crate::{
    Device,
    TensorMut,
};
use clumsy_tensor::{
    StorageFormat,
    mesh::{
        Declared,
        Exchange,
        ExchangeKey,
        Landing,
        MeshLayout,
        MeshShape,
        MeshValue,
        PieceMap,
        PlannedValue,
        RegionOutput,
        Underway,
        WeightGradients,
        dry_run,
        follow,
    },
};
use std::{
    collections::{
        BTreeSet,
        VecDeque,
    },
    time::Instant,
};

mod links;
mod order;
use links::Links;
use order::Action;
fn check_row<'a>(
    row: &'a SemanticPlan,
    coord: MeshCoord,
    previous: Option<&PlannedValue>,
    last: bool,
    size: usize,
) -> Result<&'a PlannedValue> {
    let ports = 1 + usize::from(last);
    ensure!(
        row.inputs() >= ports && row.outputs().len() == 1,
        "expected one pipeline output"
    );
    ensure!(
        row.values()
            .iter()
            .all(|v| v.label.layout.pinned(MeshAxis::Stage) == Some(coord.index(MeshAxis::Stage))),
        "partition at {coord} has a nonlocal value"
    );
    for i in 0..row.inputs() {
        ensure!(
            row.binding(i).is_some() == (i >= ports),
            "wrong pipeline port {i} at {coord}"
        );
    }
    let input = &row.values()[0];
    let output = row.value(row.outputs()[0]).unwrap();
    let layout = PipelinePlan::layout(row.mesh(), coord.index(MeshAxis::Stage), size)?;
    for v in row.values()[..ports].iter().chain([output]) {
        ensure!(
            v.label.dims.first() == Some(&size) && v.label.layout == layout,
            "wrong microbatch size or placement at {coord}"
        );
    }
    if let Some(sent) = previous {
        ensure!(
            input.label.dims == sent.label.dims
                && input.label.format == sent.label.format
                && input.tracked == sent.tracked
                && matches!(input.label.format, StorageFormat::Dense(_)),
            "incompatible activation boundary at {coord}"
        );
    } else {
        ensure!(!input.tracked, "the data input must be untracked");
    }
    if last {
        ensure!(
            !row.values()[1].tracked
                && output.label.format == StorageFormat::Dense(DType::F32)
                && *output.label.dims == [size],
            "expected untracked labels and one F32 loss per sample"
        );
    }
    Ok(output)
}

pub use order::PipelineOp;

/// One logical partition per rank, or two distinct ones in opposite directions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineSchedule {
    /// Each stage runs the whole backward in one operation, including any
    /// exchanges between tensor slices or replicas.
    OneFOneB,
    /// Split backward on stage-local rows: one replica, one slice, whole updates.
    DualPipeV,
}

/// Host observations. `wait` is time outside local compute spent on hand-offs,
/// including copying and draining. `work` can include progress on earlier sends.
/// Neither is a GPU activity counter. Counts are per coordinate after this operation.
#[derive(Clone, Copy, Debug)]
pub struct PipelineEvent {
    pub partition: usize,
    pub microbatch: usize,
    pub op: PipelineOp,
    pub wait: Duration,
    pub work: Duration,
    /// Forward tapes still awaiting their backward pass.
    pub live: usize,
    /// Input backwards whose saved activations still have a weight reader.
    pub deferred: usize,
    /// Packets queued or in flight. A pending send is not evidence of overlap.
    pub sending: usize,
}

struct Partition {
    index: usize,
    last: bool,
    full: Rc<SemanticPlan>,
    tail: Option<Rc<SemanticPlan>>,
}

impl Partition {
    fn row(&self, batch: usize, plan: &PipelinePlan) -> &Rc<SemanticPlan> {
        if batch + 1 == plan.batches
            && let Some(tail) = &self.tail
        {
            tail
        } else {
            &self.full
        }
    }
}

/// The agreed schedule and the partition rows owned by this process. The
/// optimizer sees one inventory and one window, even on the return leg.
pub struct PipelinePlan {
    exchange: Rc<dyn Exchange>,
    coord: MeshCoord,
    device: Device,
    inventory: SemanticPlan,
    local: Box<[Partition]>,
    schedule: PipelineSchedule,
    ranks: usize,
    batches: usize,
}

type Updates<'a> = Box<[Option<&'a str>]>;

struct Pending<'a> {
    inputs: Box<[Option<Tensor>]>,
    sums: Box<[Option<Tensor>]>,
    live: VecDeque<Run<Box<[MeshValue]>, 1>>,
    deferred: VecDeque<(WeightGradients, Updates<'a>)>,
}

impl PipelinePlan {
    /// Layout at a partition boundary, including data, labels and loss. Each
    /// replica runs the same schedule on its own sequences; each slice sees
    /// the complete local activation. `samples` counts all replicas together.
    pub fn layout(mesh: MeshShape, stage: u32, samples: usize) -> Result<MeshLayout> {
        let replicas = mesh.extent(REPLICA) as usize;
        ensure!(
            samples > 0 && samples.is_multiple_of(replicas),
            "pipeline samples must split evenly between replicas"
        );
        let batch = Spread::Shard {
            tensor_axis: 0,
            pieces: PieceMap::from_shares(samples, &vec![1; replicas])?.into(),
        };
        Ok(MeshLayout::at(mesh, MeshCoord::new(0, stage, 0))?
            .across(REPLICA, batch)?
            .across(MeshAxis::Slice, Spread::Replica)?)
    }

    /// Supply one row per logical partition, in decoder order, and its tail
    /// row iff the last microbatch is short. Input 0 is data or activation,
    /// input 1 at the loss is labels. Remaining inputs are named weights.
    /// Use [`Self::layout`] on all ports except weights, with the global
    /// microbatch size. `samples` here is the global window size.
    pub async fn agree(
        world: &World,
        device: &Device,
        schedule: PipelineSchedule,
        samples: usize,
        rows: Vec<(SemanticPlan, Option<SemanticPlan>)>,
    ) -> Result<Self> {
        let [coord] = *world.coords() else {
            bail!("pipeline needs one process per coordinate")
        };
        let mesh = world.mesh();
        let ranks = mesh.extent(MeshAxis::Stage) as usize;
        ensure!(
            rows.len() == schedule.partitions(ranks),
            "wrong pipeline partition count"
        );
        let mut label = rows[0].0.values().first().context("missing data input")?.label.clone();
        let width = *label.dims.first().context("missing batch dimension")?;
        ensure!(width > 0 && samples >= width, "empty or oversized microbatch");
        let batches = samples.div_ceil(width);
        schedule.check(mesh, batches)?;
        label.dims[0] = samples;
        label.layout = Self::layout(mesh, 0, samples)?;
        let mut previous = None;
        let mut short = None;
        let mut names = BTreeSet::new();
        for (index, (row, tail)) in rows.iter().enumerate() {
            let here = MeshCoord::new(0, schedule.rank(index, ranks) as u32, 0);
            let last = index + 1 == rows.len();
            previous = Some(check_row(row, here, previous, last, width)?);
            for i in 0..row.inputs() {
                if let Some(binding) = row.binding(i) {
                    ensure!(
                        names.insert(&binding.name),
                        "duplicate pipeline binding for {}",
                        binding.name
                    );
                    ensure!(
                        schedule != PipelineSchedule::DualPipeV || row.update_shard(i).is_none(),
                        "DualPipeV requires whole updates for {}",
                        binding.name
                    );
                }
            }
            ensure!(
                tail.is_none() == samples.is_multiple_of(width),
                "wrong final microbatch at {here}"
            );
            if let Some(tail) = tail {
                short = Some(check_row(tail, here, short, last, samples % width)?);
                ensure!(
                    row.inputs() == tail.inputs()
                        && (0..row.inputs()).all(|i| {
                            row.binding(i) == tail.binding(i)
                                && (row.binding(i).is_none() || row.values()[i] == tail.values()[i])
                        }),
                    "microbatches bind different parameters at {here}"
                );
            }
        }
        // The full sample label is part of agreement too: identical microbatch
        // rows alone do not tell a peer how many transfers to expect.
        let mut inventory = None;
        for rank in 0..ranks {
            // Preserve every port in row order. AdamW identifies a ZeRO-1/2
            // update by its input index, including the label before the weights
            // at the loss. Only the first port stands in for the whole window.
            let mut inputs = Vec::new();
            for (row, _) in std::iter::once(&rows[rank])
                .chain((schedule == PipelineSchedule::DualPipeV).then(|| &rows[rows.len() - 1 - rank]))
            {
                for (i, value) in row.values()[..row.inputs()].iter().enumerate() {
                    inputs.push(Declared {
                        label: value.label.clone(),
                        tracked: value.tracked,
                        binding: row.binding(i).cloned(),
                    });
                }
            }
            inputs[0] = Declared::new(label.clone(), false);
            let bindings = dry_run(mesh, inputs.into_boxed_slice(), async |_: Box<[MeshValue]>| Ok([])).await?;
            world.agree(&bindings).await?;
            if rank == coord.index(MeshAxis::Stage) as usize {
                inventory = Some(bindings);
            }
        }
        let mut local = Vec::new();
        let count = rows.len();
        for (index, (full, tail)) in rows.into_iter().enumerate() {
            world.agree(&full).await?;
            if let Some(tail) = &tail {
                world.agree(tail).await?;
            }
            if schedule.rank(index, ranks) == coord.index(MeshAxis::Stage) as usize {
                local.push(Partition {
                    index,
                    last: index + 1 == count,
                    full: Rc::new(full),
                    tail: tail.map(Rc::new),
                });
            }
        }
        Ok(Self {
            exchange: world.exchange(),
            coord,
            device: device.clone(),
            schedule,
            ranks,
            batches,
            inventory: inventory.unwrap(),
            local: local.into(),
        })
    }

    /// All local weight bindings for AdamW and [`Trainer::step`].
    pub fn plan(&self) -> &SemanticPlan {
        &self.inventory
    }
    /// The whole window, not one trip through a partition. Count axis 0.
    pub fn samples(&self) -> &ValueLabel {
        &self.inventory.values()[0].label
    }
    pub fn coord(&self) -> MeshCoord {
        self.coord
    }
    pub fn device(&self) -> &Device {
        &self.device
    }

    fn key(&self, pass: u64, action: Action, send: bool) -> ExchangeKey {
        let here = self.local[action.leg].index;
        let peer = if send == (action.op == PipelineOp::Forward) {
            here + 1
        } else {
            here - 1
        };
        let there = self
            .coord
            .with(MeshAxis::Stage, self.schedule.rank(peer, self.ranks) as u32);
        let (from, to) = if send { (self.coord, there) } else { (there, self.coord) };
        // A forward and an opposite leg's backward can have the same
        // endpoints. Encode the leg of the boundary, not just its ranks.
        let entry = action.batch * self.local.len() + action.leg;
        ExchangeKey::new(pass, entry as u32, from, to)
    }

    /// Run once inside [`Trainer::step`] instead of [`At::backward`]. Supply
    /// this replica's `[tokens, labels]` on every slice at the respective endpoints. The
    /// forward callback gets the local leg (outward 0, returning 1). As with
    /// `At::backward`, the budget covers completed gradients, not running sums.
    pub async fn run<T: OptimizerElement + Serialize + DeserializeOwned>(
        &self,
        at: &At<'_, T>,
        data: [Option<&Tensor>; 2],
        mut gpu_gradient_budget: u64,
        forward: impl AsyncFn(usize, Box<[MeshValue]>) -> Result<[RegionOutput; 1]>,
        mut observe: impl FnMut(PipelineEvent),
    ) -> Result<()> {
        let window = Underway::new(self.exchange.clone());
        let replicas = self.plan().mesh().extent(REPLICA) as usize;
        let count = self.samples().dims[0] / replicas;
        let rank = self.coord.index(MeshAxis::Stage) as usize;
        if at.samples.end - at.samples.start != count as u64
            || data[0].is_some() != (rank == 0)
            || data[1].is_some() != self.local.last().unwrap().last
            || data.iter().flatten().any(|x| x.shape().first() != Some(&count))
        {
            return Err(refused(format!(
                "wrong window or data at rank {rank}, expected {count} samples"
            )));
        }
        at.begin_backward(self.coord, at.pass(), self.plan())?;
        let inputs: Box<[Option<Tensor>]> = at.inputs(|_| Ok(None))?;
        let mut inputs = inputs.into_vec().into_iter();
        let mut pending: Box<[_]> = self
            .local
            .iter()
            .map(|part| {
                let len = part.full.inputs();
                Pending {
                    inputs: inputs.by_ref().take(len).collect(),
                    sums: vec![None; len].into(),
                    live: VecDeque::new(),
                    deferred: VecDeque::new(),
                }
            })
            .collect();
        let mut step = at.seat.optimizer.prepare_step(at.controls)?;
        let mut veto = false;
        let mut links = Links::default();
        let mut order = self.schedule.order(rank, self.ranks, self.batches).peekable();
        while let Some(action) = order.next() {
            let Action { leg, op, batch } = action;
            let part = &self.local[leg];
            let row = part.row(batch, self);
            let n = row.values()[0].label.dims[0] / replicas;
            let start = batch * (part.full.values()[0].label.dims[0] / replicas);
            let before = Instant::now();
            let incoming = links.receive(self, action, at.pass).await?;
            let mut wait = before.elapsed();
            let work = Instant::now();
            let state = &mut pending[leg];
            let outgoing = links
                .drive(async {
                    if op == PipelineOp::Forward {
                        let mut ports = state.inputs.clone();
                        ports[0] = incoming;
                        if part.index == 0 {
                            ports[0] = Some(data[0].unwrap().narrow(0, start, n)?);
                        }
                        if part.last {
                            ports[1] = Some(data[1].unwrap().narrow(0, start, n)?);
                        }
                        let run = follow(
                            row,
                            self.coord,
                            at.pass,
                            &self.device,
                            self.exchange.clone(),
                            ports,
                            async |inputs: Box<[MeshValue]>| forward(leg, inputs).await,
                        )
                        .await?;
                        let output = run.outputs()[0].as_ref().context("missing partition output")?;
                        let payload = if part.last {
                            let losses = output.detach().to_device(&Device::Cpu).await?.contiguous().await?;
                            at.loss(losses.as_slice::<f32>()?.iter().copied().map(f64::from).sum());
                            None
                        } else {
                            Some(output.detach())
                        };
                        state.live.push_back(run);
                        return Ok(payload);
                    }
                    let mut outgoing = None;
                    let mut accumulate = async |input: usize, gradient: Tensor, name: Option<&str>| -> Result<()> {
                        if input == 0 {
                            outgoing = Some(gradient);
                        } else if let Some(name) = name {
                            let sum = match state.sums[input].take() {
                                Some(sum) => sum.add(&gradient).await?,
                                None => gradient,
                            };
                            if batch + 1 == self.batches {
                                veto |= at
                                    .seat
                                    .stage_gradient(&mut step, input, name, &sum, &mut gpu_gradient_budget)
                                    .await?;
                            } else {
                                state.sums[input] = Some(sum);
                            }
                        }
                        Ok(())
                    };
                    if op == PipelineOp::Weights {
                        let (weights, updates) = state.deferred.pop_front().unwrap();
                        weights.finish(async |i, g| accumulate(i, g, updates[i]).await).await?;
                    } else {
                        let run = state.live.pop_front().unwrap();
                        let updates = at.updates(&run)?;
                        // The loss alone seeds each sequence with the window weight.
                        let seed = if part.last && row.cotangent(row.outputs()[0]).is_some() {
                            Some(
                                TensorMut::full(at.weight.unwrap() as f32, &[n], &self.device)
                                    .await?
                                    .into_tensor(),
                            )
                        } else {
                            incoming
                        };
                        if op == PipelineOp::Input {
                            let (input, weights) = run.backward_input([seed]).await?;
                            state.deferred.push_back((weights, updates));
                            return Ok(input);
                        }
                        run.backward_with([seed], async |i, g| accumulate(i, g, updates[i]).await)
                            .await?;
                    }
                    Ok(outgoing)
                })
                .await?;
            let work = work.elapsed();
            let sending = Instant::now();
            if let Some(payload) = outgoing {
                links
                    .send(
                        &self.exchange,
                        self.key(at.pass, action, true),
                        payload,
                        op != PipelineOp::Forward,
                    )
                    .await?;
            }
            if order.peek().is_none() {
                links.drain().await?;
            }
            wait += sending.elapsed();
            observe(PipelineEvent {
                partition: part.index,
                microbatch: batch,
                op,
                wait,
                work,
                live: pending.iter().map(|p| p.live.len()).sum(),
                deferred: pending.iter().map(|p| p.deferred.len()).sum(),
                sending: links.pending(),
            });
        }
        ensure!(
            pending
                .iter()
                .all(|part| part.live.is_empty() && part.deferred.is_empty()),
            "unfinished pipeline backward"
        );
        at.finish_backward(step, veto);
        window.end(Ok(()))
    }
}
