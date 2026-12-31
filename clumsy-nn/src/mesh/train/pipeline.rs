//! One partition per process. The row stops at the partition boundary:
//! the schedule, not a collective inside `follow`, owns each hand-off.
use super::*;
use crate::{
    Device,
    TensorMut,
};
use clumsy_tensor::{
    StorageFormat,
    mesh::{
        Exchange,
        ExchangeKey,
        Landing,
        MeshValue,
        PlannedValue,
        RegionOutput,
        Underway,
        follow,
    },
};
use futures_util::future::try_join;
use std::{
    collections::VecDeque,
    time::Instant,
};

/// Host observations for one local operation. `wait` covers the preceding
/// hand-off, plus the last send on drain. Includes copying, not GPU idle time.
#[derive(Clone, Copy, Debug)]
pub struct PipelineEvent {
    pub microbatch: usize,
    pub backward: bool,
    pub wait: Duration,
    pub work: Duration,
    /// Forward tapes still awaiting their backward pass after this operation.
    pub live: usize,
}

/// Agreed 1F1B schedule for one replica and one slice per stage. Every
/// process checks every partition but keeps rows for its own rank only.
pub struct OneFOneB {
    exchange: Rc<dyn Exchange>,
    coord: MeshCoord,
    device: Device,
    samples: ValueLabel,
    full: Rc<SemanticPlan>,
    tail: Option<Rc<SemanticPlan>>,
}

fn order(rank: usize, ranks: usize, batches: usize) -> impl Iterator<Item = (usize, bool)> {
    let fill = (ranks - rank - 1).min(batches);
    (0..fill)
        .map(|i| (i, false))
        .chain((fill..batches).flat_map(move |i| [(i, false), (i - fill, true)]))
        .chain((batches - fill..batches).map(|i| (i, true)))
}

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
    for v in row.values()[..ports].iter().chain([output]) {
        ensure!(v.label.dims.first() == Some(&size), "wrong microbatch size at {coord}");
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

impl OneFOneB {
    /// Before loading weights or starting the World, supply one row per stage
    /// in forward order, plus its short final row iff the batch is uneven.
    /// Input 0 is data or the preceding activation, input 1 on the last stage
    /// is labels. Remaining inputs are named weights. The sole output is the
    /// activation for the next stage, or the F32 losses on the last one.
    pub async fn agree(
        world: &World,
        device: &Device,
        samples: usize,
        mut rows: Vec<(SemanticPlan, Option<SemanticPlan>)>,
    ) -> Result<Self> {
        let [coord] = *world.coords() else {
            bail!("1F1B needs one process per stage")
        };
        let mesh = world.mesh();
        let ranks = mesh.extent(MeshAxis::Stage) as usize;
        ensure!(
            ranks >= 2 && rows.len() == ranks && mesh.extent(REPLICA) == 1 && mesh.extent(MeshAxis::Slice) == 1,
            "1F1B needs one partition per stage and no replica or slice cuts"
        );
        let mut label = rows[0].0.values().first().context("missing data input")?.label.clone();
        let width = *label.dims.first().context("missing batch dimension")?;
        ensure!(width > 0 && samples >= width, "empty or oversized microbatch");
        u32::try_from(samples.div_ceil(width)).context("too many microbatches for one pass")?;
        label.dims[0] = samples;
        let mut previous = None;
        let mut short = None;
        for (rank, (row, tail)) in rows.iter().enumerate() {
            let here = MeshCoord::new(0, rank as u32, 0);
            let last = rank + 1 == ranks;
            previous = Some(check_row(row, here, previous, last, width)?);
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
        for (row, tail) in &rows {
            world.agree(row).await?;
            if let Some(tail) = tail {
                world.agree(tail).await?;
            }
        }
        let (full, tail) = rows.swap_remove(coord.index(MeshAxis::Stage) as usize);
        Ok(Self {
            exchange: world.exchange(),
            coord,
            device: device.clone(),
            samples: label,
            full: Rc::new(full),
            tail: tail.map(Rc::new),
        })
    }

    /// Local weight bindings for AdamW and [`Trainer::step`].
    pub fn plan(&self) -> &SemanticPlan {
        &self.full
    }

    /// The whole window, not one trip through the partition. Count axis 0.
    pub fn samples(&self) -> &ValueLabel {
        &self.samples
    }

    pub fn coord(&self) -> MeshCoord {
        self.coord
    }
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Run inside [`Trainer::step`] instead of [`At::backward`]. Pass the
    /// window's data at rank zero, labels at the final rank, `None` elsewhere.
    /// Accumulation stays on the compute device. The budget applies to the
    /// completed gradients retained for the verdict, as in `At::backward`.
    pub async fn run<T: OptimizerElement + Serialize + DeserializeOwned>(
        &self,
        at: &At<'_, T>,
        data: Option<&Tensor>,
        mut gpu_gradient_budget: u64,
        forward: impl AsyncFn(Box<[MeshValue]>) -> Result<[RegionOutput; 1]>,
        mut observe: impl FnMut(PipelineEvent),
    ) -> Result<()> {
        // follow and backward guard individual runs. The peer also needs to
        // hear about a cancellation between them (e.g. during loss readback).
        let window = Underway::new(self.exchange.clone());
        let rank = self.coord.index(MeshAxis::Stage) as usize;
        let ranks = self.full.mesh().extent(MeshAxis::Stage) as usize;
        let last = rank + 1 == ranks;
        let count = self.samples.dims[0];
        let width = self.full.values()[0].label.dims[0];
        let batches = count.div_ceil(width);
        if at.samples.end - at.samples.start != count as u64
            || data.is_some() != (rank == 0 || last)
            || data.is_some_and(|x| x.shape().first() != Some(&count))
        {
            return Err(refused(format!(
                "wrong window or data for partition {rank}, expected {count} samples"
            )));
        }
        at.begin_backward(self.coord, at.pass(), self.plan())?;
        let inputs: Box<[Option<Tensor>]> = at.inputs(|_| Ok(None))?;
        let mut step = at.seat.optimizer.prepare_step(at.controls)?;
        let mut veto = false;
        let mut sums: Box<[Option<Tensor>]> = vec![None; inputs.len()].into();
        let mut live = VecDeque::new();
        let mut pending: Option<(ExchangeKey, Tensor)> = None;
        let send = async |pending: Option<(ExchangeKey, Tensor)>| -> Result<()> {
            if let Some((key, payload)) = pending {
                self.exchange.send(key, &payload).await?;
            }
            Ok(())
        };
        for (i, backward) in order(rank, ranks, batches) {
            let start = i * width;
            let n = width.min(count - start);
            let row = if n == width {
                &self.full
            } else {
                self.tail.as_ref().unwrap()
            };
            // One partition per rank: the ordered endpoints name both the
            // boundary and direction. No two microbatches share a key.
            let key = |from: usize, to: usize| {
                ExchangeKey::new(
                    at.pass,
                    i as u32,
                    MeshCoord::new(0, from as u32, 0),
                    MeshCoord::new(0, to as u32, 0),
                )
            };
            let receive = async {
                let incoming = if backward && !last {
                    row.cotangent(row.outputs()[0])
                        .map(|label| (key(rank + 1, rank), label))
                } else if !backward && rank > 0 {
                    Some((key(rank - 1, rank), row.values()[0].label.clone()))
                } else {
                    None
                };
                let Some((key, label)) = incoming else { return Ok(None) };
                let landing = Landing {
                    dtype: label.format.value_dtype(),
                    dims: &label.dims,
                    device: &self.device,
                };
                self.exchange.receive(key, landing).await.map(Some)
            };
            // Opposite sends meet in steady state. Poll the last send and the
            // next receive together: neither side may wait for send credit first.
            let waiting = Instant::now();
            let (_, incoming) = try_join(send(pending.take()), receive).await?;
            let mut wait = waiting.elapsed();
            let work = Instant::now();
            if !backward {
                let mut ports = inputs.clone();
                ports[0] = incoming;
                if let Some(data) = data {
                    ports[usize::from(last)] = Some(data.narrow(0, start, n)?);
                }
                let run = follow(
                    row,
                    self.coord,
                    at.pass,
                    &self.device,
                    self.exchange.clone(),
                    ports,
                    &forward,
                )
                .await?;
                let output = run.outputs()[0].as_ref().context("missing partition output")?;
                if last {
                    let losses = output.detach().to_device(&Device::Cpu).await?.contiguous().await?;
                    at.loss(losses.as_slice::<f32>()?.iter().copied().map(f64::from).sum());
                } else {
                    pending = Some((key(rank, rank + 1), output.detach()));
                }
                live.push_back(run);
            } else {
                let run = live.pop_front().unwrap();
                let updates = at.updates(&run)?;
                // The loss stage seeds each sequence with the *window* weight.
                // Upstream activation cotangents already include that factor.
                let seed = if last && row.cotangent(row.outputs()[0]).is_some() {
                    Some(
                        TensorMut::full(at.weight.unwrap() as f32, &[n], &self.device)
                            .await?
                            .into_tensor(),
                    )
                } else {
                    incoming
                };
                run.backward_with([seed], async |input, grad| {
                    if input == 0 {
                        pending = Some((key(rank, rank - 1), grad));
                    } else if let Some(name) = updates[input] {
                        let sum = match sums[input].take() {
                            Some(sum) => sum.add(&grad).await?,
                            None => grad,
                        };
                        if i + 1 == batches {
                            veto |= at
                                .seat
                                .stage_gradient(&mut step, input, name, &sum, &mut gpu_gradient_budget)
                                .await?;
                        } else {
                            sums[input] = Some(sum);
                        }
                    }
                    Ok(())
                })
                .await?;
            }
            let work = work.elapsed();
            if backward && i + 1 == batches {
                let drain = Instant::now();
                send(pending.take()).await?;
                wait += drain.elapsed();
            }
            observe(PipelineEvent {
                microbatch: i,
                backward,
                wait,
                work,
                live: live.len(),
            });
        }
        at.finish_backward(step, veto);
        window.end(Ok(()))
    }
}
