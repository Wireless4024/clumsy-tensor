//! Internal training prototype. A block is an immutable sequence built here from
//! a resident training projection and optionally Tanh. Never infer repeatability
//! from a `DynModule` signature, its first kernel or the previous host decision.
//!
//! On one owner each head captures its own full backward through the prefix.
//! Across owners, cut at the actual transfer. The head computes a local input
//! gradient, the transfer's eager VJP returns it, and both heads share one
//! prefix backward graph. No native graph spans streams or performs a transfer.
//! Use one exclusive stream per owner, tuning off, with no parameter writes
//! between forward and backward. Host work, readbacks and AdamW stay eager.

use super::{
    Optimizers,
    capture,
    endpoint_spread,
    mse,
};
use anyhow::Context;
use clumsy_nn::{
    builtin::Tanh,
    *,
};
use clumsy_tensor::{
    GradStore,
    TensorId,
    autograd::{
        self,
        BackwardMode,
    },
};
use std::{
    cell::RefCell,
    rc::Rc,
};

pub(super) struct Replay(Rc<Cache>);

struct Cache {
    features: Calls<Features, 1>,
    training: Calls<Training, 2>,
    remote: Calls<Training, 3>,
    backward: Calls<GradStore, 1>,
}

#[derive(Clone)]
struct Evaluation {
    cache: Rc<Cache>,
    // The tracked ID identifies a graph, not which batch last filled it.
    ticket: Rc<()>,
}

clumsy_runtime::task_local! { static ACTIVE: Evaluation; }

impl Replay {
    pub(super) fn new() -> Self {
        Self(Rc::new(Cache {
            features: Calls(RefCell::default()),
            training: Calls(RefCell::default()),
            remote: Calls(RefCell::default()),
            backward: Calls(RefCell::default()),
        }))
    }

    pub(super) async fn run<T>(&mut self, step: impl AsyncFnOnce() -> Result<T>) -> Result<T> {
        let evaluation = Evaluation {
            cache: self.0.clone(),
            ticket: Rc::new(()),
        };
        ACTIVE.scope(evaluation, step()).await
    }

    /// Preparations and launches for the forward call, including fused backward.
    pub(super) fn counts(&self, block: &Block) -> (usize, usize) {
        let (a, b) = self.0.features.counts(block);
        let (c, d) = self.0.training.counts(block);
        let (e, f) = self.0.remote.counts(block);
        (a + c + e, b + d + f)
    }

    pub(super) fn backward_counts(&self, block: &Block) -> (usize, usize) {
        self.0.backward.counts(block)
    }
}

// Entries are append-only. Indices stay valid across the input copies without
// borrowing the cache across an await.
struct Calls<T, const N: usize>(RefCell<Vec<Entry<T, N>>>);

struct Entry<T, const N: usize> {
    graph: NativeGraph,
    block: Rc<Sequential>,
    lineage: Option<TensorId>,
    inputs: [TensorMut; N],
    output: Rc<T>,
    launches: usize,
}

fn dense(value: &Tensor, device: &Device) -> bool {
    value.device().same_device(&device.as_ref())
        && value.dtype() == DType::F32
        && value.layout().is_contiguous()
        && value.start_offset() == 0
}

impl<T, const N: usize> Calls<T, N> {
    fn counts(&self, block: &Block) -> (usize, usize) {
        self.0
            .borrow()
            .iter()
            .filter(|e| Rc::ptr_eq(&e.block, &block.layers))
            .fold((0, 0), |(n, launches), e| (n + 1, launches + e.launches))
    }

    // Only closed Block methods supply a body. A miss on a
    // different layout or producer runs eagerly instead of growing a shape cache.
    async fn execute(
        &self,
        block: &Block,
        lineage: Option<TensorId>,
        inputs: [&Tensor; N],
        work: impl AsyncFn([&Tensor; N]) -> Result<T>,
    ) -> Result<Option<Rc<T>>> {
        let Some(device) = &block.owner else {
            return Ok(None);
        };
        if !autograd::recording()
            || clumsy_tensor::capture::is_active()
            || amp::casts_dense_projection(DType::F32, DType::F32, Some(DType::F32))
            || inputs.iter().any(|x| !dense(x, device) || x.requires_grad())
        {
            return Ok(None);
        }
        // Retaining the immutable sequence identifies the whole operation *and*
        // the actual parameter storage, even when two models have identical shapes.
        let hit = self.0.borrow().iter().position(|e| Rc::ptr_eq(&e.block, &block.layers));
        let (index, output) = if let Some(index) = hit {
            let (mut buffers, output) = {
                let entry = &self.0.borrow()[index];
                if entry.lineage != lineage
                    || Rc::strong_count(&entry.output) != 1
                    || entry
                        .inputs
                        .iter()
                        .zip(inputs)
                        .any(|(dst, src)| dst.layout() != src.layout())
                {
                    return Ok(None);
                }
                // Take the lease before the first write, not after the last await.
                (entry.inputs.clone(), entry.output.clone())
            };
            for (dst, src) in buffers.iter_mut().zip(inputs) {
                dst.set(src).await?;
            }
            (index, output)
        } else {
            let mut buffers = Vec::with_capacity(N);
            for src in inputs {
                buffers.push(TensorMut::copy(src).await?);
            }
            let inputs: [TensorMut; N] = buffers.try_into().expect("one stable buffer per argument");
            let (graph, output) =
                capture(device, async || work(inputs.each_ref().map(TensorMut::as_tensor)).await).await?;
            let output = Rc::new(output);
            let mut entries = self.0.borrow_mut();
            let index = entries.len();
            entries.push(Entry {
                graph,
                block: block.layers.clone(),
                lineage,
                inputs,
                output: output.clone(),
                launches: 0,
            });
            (index, output)
        };
        let entry = &mut self.0.borrow_mut()[index];
        // SAFETY: the immutable model and the current prefix keep all operands
        // live on this owner/stream. No output lease survived the reuse check.
        // Capture itself did not execute, so the first call needs this launch too.
        unsafe { entry.graph.launch()? };
        entry.launches += 1;
        Ok(Some(output))
    }
}

#[derive(Clone)]
pub(super) struct Block {
    layers: Rc<Sequential>,
    owner: Option<Device>,
}

impl Block {
    /// Bind only the fixture's freshly initialized training leaves. The two
    /// sequences may share a Linear but never acquire each other's last layer.
    pub(super) fn new(projection: Linear, activation: Option<Tanh>) -> Self {
        let owner = projection.weight().as_tensor().ok().and_then(|weight| {
            let device = weight.device().to_owned();
            let bias = projection.bias()?.as_tensor().ok()?;
            (device.as_ref().native_gpu().is_some()
                && projection.execution_group().is_none()
                && projection.tuning_context().is_none()
                && projection.adapter().is_none()
                && !projection.uses_encoded_weight()
                && [weight, bias].iter().all(|x| dense(x, &device) && x.requires_grad()))
            .then_some(device)
        });
        let mut layers = seq().add(projection);
        if let Some(activation) = activation {
            layers = layers.add(activation);
        }
        Self {
            layers: Rc::new(layers),
            owner,
        }
    }

    pub(super) async fn forward(&self, x: &Tensor, train: bool) -> Result<Hidden> {
        let work = async |[x]: [&Tensor; 1]| {
            let value = self.layers.forward_single_t(x, train).await?;
            let score = endpoint_spread(&value).await?;
            Ok(Features {
                producer: self.clone(),
                value,
                score,
            })
        };
        if train
            && let Some(Evaluation { cache, ticket }) = ACTIVE.try_with(Clone::clone)
            && let Some(values) = cache.features.execute(self, None, [x], work).await?
        {
            return Ok(Hidden {
                values,
                ticket: Some(ticket),
            });
        }
        Ok(Hidden {
            values: Rc::new(work([x]).await?),
            ticket: None,
        })
    }

    async fn train(&self, input: Tensor, target: &Tensor, seed: &Tensor) -> Result<Training> {
        let prediction = self.layers.forward_single_t(&input, true).await?;
        let loss = mse(&prediction, target).await?;
        let gradients = autograd::backward(&loss, Some(seed), BackwardMode::Detached).await?;
        Ok(Training {
            input,
            prediction,
            loss,
            gradients,
        })
    }

    pub(super) async fn mse_backward(&self, hidden: &Hidden, target: &Tensor, seed: &Tensor) -> Result<Update> {
        let x = &hidden.values.value;
        // Reject expired history before reading it, even for eager fallback.
        let cache = if let Some(ticket) = &hidden.ticket {
            let Evaluation { cache, .. } = ACTIVE
                .try_with(Clone::clone)
                .filter(|s| Rc::ptr_eq(&s.ticket, ticket))
                .context("expired training activation")?;
            Some(cache)
        } else {
            None
        };
        // Placement comes from the model. Same-owner to_device just clones the
        // handle; a real transfer creates the tracked edge for this batch only.
        let input = if let Some(owner) = &self.owner {
            if !x.device().same_device(&owner.as_ref()) {
                check_handoff(x.device(), owner.as_ref());
            }
            x.to_device(owner).await?
        } else {
            x.clone()
        };
        if let (Some(cache), Some(id)) = (cache, x.id()) {
            if x.device().same_device(&input.device()) {
                let work = async |[target, seed]: [&Tensor; 2]| self.train(input.clone(), target, seed).await;
                if let Some(head) = cache.training.execute(self, Some(id), [target, seed], work).await? {
                    return Ok(Update { head, prefix: None });
                }
            } else {
                // Bind the changing activation at a stable address. A local
                // leaf stops the captured backward before it can cross owners.
                let work =
                    async |[value, target, seed]: [&Tensor; 3]| self.train(value.with_grad()?, target, seed).await;
                if let Some(head) = cache
                    .remote
                    .execute(self, Some(id), [&input.detach(), target, seed], work)
                    .await?
                {
                    let dy = head
                        .gradients
                        .get(&head.input)?
                        .context("missing head input gradient")?;
                    let prefix = hidden.values.backward(&cache, &input, dy).await?;
                    return Ok(Update {
                        head,
                        prefix: Some(prefix),
                    });
                }
            }
        }
        Ok(Update {
            head: Rc::new(self.train(input, target, seed).await?),
            prefix: None,
        })
    }
}

// The driver rejects an actual capture; also exclude its resource-recording pass.
fn check_handoff(from: DeviceRef<'_>, to: DeviceRef<'_>) {
    for device in [from, to] {
        let active = match device {
            DeviceRef::Cuda(d) => d.stream().has_capture_frame(),
            #[cfg(feature = "hip")]
            DeviceRef::Hip(d) => d.stream().has_capture_frame(),
            _ => false,
        };
        assert!(!active, "training transfer inside native capture");
    }
}

// These leases deliberately never lend a clonable device Tensor or GradStore.
// The graph may write the same addresses only after the last lease goes away.
struct Features {
    producer: Block,
    value: Tensor,
    score: Tensor,
}
impl Features {
    async fn backward(&self, cache: &Cache, transferred: &Tensor, dy: &Tensor) -> Result<Rc<GradStore>> {
        // Walk only this batch's transfer edge. The head's stable input leaf
        // has no such edge; using it as the VJP root would silently return zero.
        let x = &self.value;
        check_handoff(transferred.device(), x.device());
        let dx = autograd::vjp(&[(transferred, dy)], &[x], autograd::ConstantOutputs::Reject).await?;
        let work = async |[seed]: [&Tensor; 1]| autograd::backward(x, Some(seed), BackwardMode::Detached).await;
        // A previous update can still hold the shared gradient destinations.
        // Only this remaining backward needs to run eagerly in that case.
        match cache.backward.execute(&self.producer, x.id(), [&dx[0]], work).await? {
            Some(gradients) => Ok(gradients),
            None => Ok(Rc::new(work([&dx[0]]).await?)),
        }
    }
}

pub(super) struct Hidden {
    values: Rc<Features>,
    ticket: Option<Rc<()>>,
}
impl Hidden {
    pub(super) async fn score(&self) -> Result<f32> {
        self.values.score.to_device(&Device::Cpu).await?.get::<f32>(&[])
    }
    pub(super) async fn snapshot(&self) -> Result<Tensor> {
        self.values.value.detach().to_device(&Device::Cpu).await
    }
}

struct Training {
    input: Tensor,
    prediction: Tensor,
    loss: Tensor,
    gradients: GradStore,
}
pub(super) struct Update {
    head: Rc<Training>,
    prefix: Option<Rc<GradStore>>,
}
impl Update {
    fn gradients(&self, owner: &Device) -> &GradStore {
        if let Some(prefix) = &self.prefix
            && !owner.as_ref().same_device(&self.head.loss.device())
        {
            return prefix;
        }
        &self.head.gradients
    }

    pub(super) async fn apply(&self, optimizers: &mut Optimizers) -> Result<usize> {
        super::step_owners(optimizers, |device| self.gradients(device)).await
    }

    pub(super) async fn check(
        &self,
        step: u64,
        expected: &(Tensor, Tensor),
        baseline: &GradStore,
        eager: &Optimizers,
        replay: &Optimizers,
    ) -> Result<()> {
        assert_eq!(self.head.loss.device(), expected.1.device());
        super::same(step, "prediction", &expected.0, &self.head.prediction).await?;
        super::same(step, "loss", &expected.1, &self.head.loss).await?;
        let mut leaves = self.head.gradients.len()?;
        if let Some(prefix) = &self.prefix {
            leaves += prefix.len()?;
        }
        // Only a split backward has an extra leaf for the head's local input.
        assert_eq!(leaves, baseline.len()? + usize::from(self.prefix.is_some()));
        super::check_gradients(step, baseline, |device| self.gradients(device), eager, replay).await
    }
}
