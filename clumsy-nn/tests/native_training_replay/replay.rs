//! Internal training prototype. A block is an immutable sequence built here from
//! a resident training projection and optionally Tanh. Never infer repeatability
//! from a `DynModule` signature, its first kernel or the previous host decision.
//!
//! Capture the head, MSE and full detached backward together. This needs no
//! second derivative interpreter, but ties the head to one prefix's saved values
//! and duplicates the prefix's backward launches in each distinct head graph.
//! Use one exclusive CUDA stream, tuning off, with no parameter writes between
//! forward and backward. Host work, transfers, readbacks and AdamW stay eager.

use super::{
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
    device: Device,
    features: Calls<Features, 1>,
    training: Calls<Training, 2>,
}

#[derive(Clone)]
struct Evaluation {
    cache: Rc<Cache>,
    // The tracked ID identifies a graph, not which batch last filled it.
    ticket: Rc<()>,
}

clumsy_runtime::task_local! { static ACTIVE: Evaluation; }

impl Replay {
    pub(super) fn new(device: &Device) -> Self {
        Self(Rc::new(Cache {
            device: device.clone(),
            features: Calls(RefCell::default()),
            training: Calls(RefCell::default()),
        }))
    }

    pub(super) async fn run<T>(&mut self, step: impl AsyncFnOnce() -> Result<T>) -> Result<T> {
        let evaluation = Evaluation {
            cache: self.0.clone(),
            ticket: Rc::new(()),
        };
        ACTIVE.scope(evaluation, step()).await
    }

    /// Number of prepared graphs and successful launches for this exact block.
    pub(super) fn counts(&self, block: &Block) -> (usize, usize) {
        let (a, b) = self.0.features.counts(block);
        let (c, d) = self.0.training.counts(block);
        (a + c, b + d)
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

    // Only the two closed Block methods below can supply a body. A miss on a
    // different layout or producer runs eagerly instead of growing a shape cache.
    async fn execute(
        &self,
        block: &Block,
        device: &Device,
        lineage: Option<TensorId>,
        inputs: [&Tensor; N],
        work: impl AsyncFn([&Tensor; N]) -> Result<T>,
    ) -> Result<Option<Rc<T>>> {
        if !block.eligible(device) || inputs.iter().any(|x| !dense(x, device) || x.requires_grad()) {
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
            (matches!(device, Device::Cuda(_))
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

    fn eligible(&self, device: &Device) -> bool {
        self.owner.as_ref().is_some_and(|owner| owner.same_device(device))
            && autograd::recording()
            && !clumsy_tensor::capture::is_active()
            && !amp::casts_dense_projection(DType::F32, DType::F32, Some(DType::F32))
    }

    pub(super) async fn forward(&self, x: &Tensor, train: bool) -> Result<Hidden> {
        let work = async |[x]: [&Tensor; 1]| {
            let value = self.layers.forward_single_t(x, train).await?;
            let score = endpoint_spread(&value).await?;
            Ok(Features { value, score })
        };
        if train
            && let Some(Evaluation { cache, ticket }) = ACTIVE.try_with(Clone::clone)
            && let Some(values) = cache.features.execute(self, &cache.device, None, [x], work).await?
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

    pub(super) async fn mse_backward(&self, hidden: &Hidden, target: &Tensor, seed: &Tensor) -> Result<Update> {
        let x = &hidden.values.value;
        let work = async |[target, seed]: [&Tensor; 2]| {
            let prediction = self.layers.forward_single_t(x, true).await?;
            let loss = mse(&prediction, target).await?;
            let gradients = autograd::backward(&loss, Some(seed), BackwardMode::Detached).await?;
            Ok(Training {
                prediction,
                loss,
                gradients,
            })
        };
        // Only the live, tracked result of a prepared prefix can be the root
        // of a repeatable backward. An eager or unrelated history stays eager.
        if let Some(ticket) = &hidden.ticket {
            let Evaluation { cache, .. } = ACTIVE
                .try_with(Clone::clone)
                .filter(|s| Rc::ptr_eq(&s.ticket, ticket))
                .context("expired training activation")?;
            if let Some(id) = x.id()
                && let Some(output) = cache
                    .training
                    .execute(self, &cache.device, Some(id), [target, seed], work)
                    .await?
            {
                return Ok(Update(output));
            }
        }
        Ok(Update(Rc::new(work([target, seed]).await?)))
    }
}

// These leases deliberately never lend a clonable device Tensor or GradStore.
// The graph may write the same addresses only after the last lease goes away.
struct Features {
    value: Tensor,
    score: Tensor,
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
    prediction: Tensor,
    loss: Tensor,
    gradients: GradStore,
}
pub(super) struct Update(Rc<Training>);
impl Update {
    pub(super) async fn apply(&self, optimizer: &mut AdamW) -> Result<usize> {
        optimizer.step(&self.0.gradients).await
    }

    pub(super) async fn check(
        &self,
        step: u64,
        expected: &(Tensor, Tensor),
        baseline: &GradStore,
        eager: &AdamW,
        replay: &AdamW,
    ) -> Result<()> {
        super::same(step, "prediction", &expected.0, &self.0.prediction).await?;
        super::same(step, "loss", &expected.1, &self.0.loss).await?;
        super::check_gradients(step, baseline, &self.0.gradients, eager, replay).await
    }
}
