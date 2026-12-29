//! Persistent leaf storage and per-request validity, independent of primal precision.
use super::{
    BackwardMode,
    Op,
    TensorId,
    unary::WriteMode,
};
use crate::{
    Result,
    Tensor,
    TensorError,
    TensorMut,
};
use std::{
    cell::Cell,
    collections::HashMap,
};

#[derive(Debug)]
pub(super) enum Gradient {
    Detached(TensorMut),
    Recorded(Tensor),
    Zero,
}
impl Gradient {
    pub(super) fn tensor(&self) -> Option<&Tensor> {
        match self {
            Self::Detached(value) => Some(value.as_tensor()),
            Self::Recorded(value) => Some(value),
            Self::Zero => None,
        }
    }
    pub(super) fn into_tensor(self) -> Option<Tensor> {
        match self {
            Self::Detached(value) => Some(value.into_tensor()),
            Self::Recorded(value) => Some(value),
            Self::Zero => None,
        }
    }
}
#[derive(Debug)]
pub(super) struct Slot {
    pub value: Gradient,
    pub active: bool,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum State {
    #[default]
    Ready,
    Writing,
    Failed,
}

/// Gradients for one accumulation window. Values are keyed by tracked identity,
/// not storage address. `reset` marks all slots absent but retains their backing.
/// A failed mutation invalidates the whole window; queries and further backward
/// fail until reset/clear. Recovery reruns every loss in the discarded window.
/// This is not rollback, device recovery or revocation of retained Tensor aliases.
#[derive(Default, Debug)]
pub struct GradStore {
    pub(super) slots: HashMap<TensorId, Slot>,
    pub(super) pool: Option<crate::TensorPool>,
    state: Cell<State>,
    failure: Option<Box<str>>,
}
impl GradStore {
    pub fn new() -> Self {
        Self::default()
    }
    /// Recycle detached intermediate backing and ordinary derivative outputs
    /// across fresh forward graphs, using [`crate::TensorPool::scope`]'s coverage.
    ///
    /// Leaf slots keep their own buffers; recorded/higher-order gradients do not
    /// automatically select this scratch pool. Cotangent dtype determines the
    /// allocation size, independently of primal storage. Other operation families,
    /// implicit root seeds and graph metadata may still allocate.
    /// [`Self::clear`] releases gradient slots, not
    /// the shared pool's idle inventory; retain a pool handle for clear/trim.
    pub fn with_pool(pool: crate::TensorPool) -> Self {
        Self {
            pool: Some(pool),
            ..Self::default()
        }
    }
    /// Check logical validity without synchronizing a device. Successful enqueue
    /// and a later asynchronous device error retain the owner's existing contract.
    pub fn check_valid(&self) -> Result<()> {
        if self.state.get() != State::Ready {
            use anyhow::Context;
            return Err(TensorError::InvalidGradientStore).context(
                self.failure
                    .as_deref()
                    .unwrap_or("backward did not complete after gradient destination access")
                    .to_owned(),
            );
        }
        Ok(())
    }
    pub fn get(&self, tensor: &Tensor) -> Result<Option<&Tensor>> {
        self.check_valid()?;
        let Some(id) = tensor.id() else {
            return Ok(None);
        };
        match self.slots.get(&id).filter(|slot| slot.active) {
            Some(slot) => slot
                .value
                .tensor()
                .map(Some)
                .ok_or_else(|| anyhow::anyhow!("leaf structural zero was not finalized")),
            None => Ok(None),
        }
    }
    pub fn len(&self) -> Result<usize> {
        self.check_valid()?;
        Ok(self.slots.values().filter(|slot| slot.active).count())
    }
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }
    /// Discard all contribution validity, including an entire failed window.
    /// Retained numerical buffers are overwritten on their next first use.
    pub fn reset(&mut self) {
        for slot in self.slots.values_mut() {
            slot.active = false;
        }
        self.state.set(State::Ready);
        self.failure = None;
    }
    /// Release stored values as well as clearing validity.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.state.set(State::Ready);
        self.failure = None;
    }

    /// Add detached leaf gradients to this window using the seed contract of
    /// [`super::backward`]. `None` supplies cotangent ones. A preflight error
    /// preserves the window; failure or cancellation after destination access
    /// invalidates it. [`Self::reset`] and redo every loss before updating.
    pub async fn accumulate(&mut self, output: &Tensor, seed: Option<&Tensor>) -> Result<()> {
        self.backpropagate(output, seed, BackwardMode::Detached).await
    }

    pub(super) async fn backpropagate(
        &mut self,
        output: &Tensor,
        seed: Option<&Tensor>,
        mode: BackwardMode,
    ) -> Result<()> {
        crate::reject_capture("backward execution inside forward capture")?;
        let record = mode == BackwardMode::Recorded;
        super::in_mode(
            record,
            self.window(async |store| {
                let ones;
                let seed = if let Some(seed) = seed {
                    seed
                } else {
                    ones = output
                        .backprop()
                        .ok_or(TensorError::NoGradient)?
                        .gradient
                        .ones_on(output.layout(), &output.device().to_owned())
                        .await?;
                    &ones
                };
                super::run(output, Some(seed), store, !record).await
            }),
        )
        .await
    }

    pub(super) async fn window<R>(&mut self, work: impl AsyncFnOnce(&mut Self) -> Result<R>) -> Result<R> {
        self.check_valid()?;
        let request = Request { store: self };
        let result = work(request.store).await;
        match result {
            Ok(value) if request.store.state.get() != State::Failed => {
                request.store.state.set(State::Ready);
                Ok(value)
            }
            Ok(_) => Err(TensorError::InvalidGradientStore.into()),
            Err(error) => {
                if request.store.state.get() != State::Ready {
                    request.store.state.set(State::Failed);
                    if request.store.failure.is_none() {
                        request.store.failure = Some(error.to_string().into());
                    }
                }
                Err(error)
            }
        }
    }
    pub(super) async fn write(
        &mut self,
        tensor: &Tensor,
        write: impl AsyncFnOnce(&mut TensorMut, WriteMode) -> Result<()>,
    ) -> Result<()> {
        let Some(id) = tensor.id() else {
            return Ok(());
        };
        let service = tensor.backprop().expect("tracked contract").gradient;
        let pool = self
            .pool
            .as_ref()
            .filter(|_| !matches!(tensor.backprop().expect("tracked value").op, Op::Leaf));
        // The callback receives a readable TensorMut, not output-only storage.
        // New destinations must therefore be initialized even on a pool hit;
        // WriteMode::Overwrite does not permit publishing uninitialized values.
        if let Some(slot) = self.slots.get_mut(&id) {
            // Preflight before possible writes; execution also checks each actual
            // storage borrow if another local task runs while this request yields.
            if let Some(value) = slot.value.tensor() {
                super::validate_gradient(tensor, value)?;
                drop(value.storage().write()?);
            }
            let add = slot.active && !matches!(slot.value, Gradient::Zero);
            let change = Change::new(&self.state)?;
            if !matches!(slot.value, Gradient::Detached(_)) {
                slot.value = Gradient::Detached(match &slot.value {
                    Gradient::Recorded(value) if slot.active => TensorMut::copy_in(value, pool).await?,
                    _ => {
                        service
                            .zeros_on(tensor.layout(), &tensor.device().to_owned(), pool)
                            .await?
                    }
                });
            }
            let Gradient::Detached(target) = &mut slot.value else {
                unreachable!()
            };
            write(target, if add { WriteMode::Add } else { WriteMode::Overwrite }).await?;
            slot.active = true;
            change.finish();
        } else {
            let mut target = service
                .zeros_on(tensor.layout(), &tensor.device().to_owned(), pool)
                .await?;
            let change = Change::new(&self.state)?;
            write(&mut target, WriteMode::Overwrite).await?;
            self.slots.insert(
                id,
                Slot {
                    value: Gradient::Detached(target),
                    active: true,
                },
            );
            change.finish();
        }
        Ok(())
    }
    pub(super) async fn contribute(&mut self, tensor: &Tensor, contribution: Tensor, detach: bool) -> Result<()> {
        let Some(id) = tensor.id() else {
            return Ok(());
        };
        super::validate_gradient(tensor, &contribution)?;
        let pool = self
            .pool
            .as_ref()
            .filter(|_| !matches!(tensor.backprop().expect("tracked value").op, Op::Leaf));
        if let Some(slot) = self.slots.get_mut(&id) {
            if detach && let Some(value) = slot.value.tensor() {
                drop(value.storage().write()?);
            }
            let change = Change::new(&self.state)?;
            if detach {
                match &mut slot.value {
                    Gradient::Detached(value) => {
                        if slot.active {
                            value.add_assign(&contribution).await?;
                        } else {
                            value.set(&contribution).await?;
                        }
                    }
                    Gradient::Recorded(value) if slot.active => {
                        let mut buffer = TensorMut::copy_in(value, pool).await?;
                        buffer.add_assign(&contribution).await?;
                        slot.value = Gradient::Detached(buffer);
                    }
                    _ => slot.value = Gradient::Detached(TensorMut::copy_in(&contribution, pool).await?),
                }
            } else {
                let value = if slot.active
                    && let Some(value) = slot.value.tensor()
                {
                    value.add(&contribution).await?
                } else {
                    contribution
                };
                slot.value = Gradient::Recorded(value);
            }
            slot.active = true;
            change.finish();
        } else {
            let change = Change::new(&self.state)?;
            let value = if detach {
                Gradient::Detached(TensorMut::copy_in(&contribution, pool).await?)
            } else {
                Gradient::Recorded(contribution)
            };
            self.slots.insert(id, Slot { value, active: true });
            change.finish();
        }
        Ok(())
    }
    /// A declared structural zero is not a numerical zero scan. Leaf finalization
    /// materializes an inactive zero once; active accumulated values are unchanged.
    /// Pending intermediate/output zeros remain symbolic until their consumer.
    pub(super) async fn zero(&mut self, tensor: &Tensor, leaf: bool) -> Result<()> {
        let Some(id) = tensor.id() else {
            return Ok(());
        };
        if self.slots.get(&id).is_some_and(|slot| slot.active) {
            return Ok(());
        }
        if leaf {
            let spec = tensor.gradient_spec().expect("tracked contract");
            if self.slots.contains_key(&id) {
                self.write(tensor, async |target, _| spec.zero(target).await).await
            } else {
                let target = spec.zeros(None).await?;
                let change = Change::new(&self.state)?;
                self.slots.insert(
                    id,
                    Slot {
                        value: Gradient::Detached(target),
                        active: true,
                    },
                );
                change.finish();
                Ok(())
            }
        } else {
            let change = Change::new(&self.state)?;
            self.slots.insert(
                id,
                Slot {
                    value: Gradient::Zero,
                    active: true,
                },
            );
            change.finish();
            Ok(())
        }
    }
    /// Consume a completed leaf without keeping its allocation for another pass.
    pub(crate) fn finish_leaf(&mut self, leaf: &Tensor) -> Result<Option<Tensor>> {
        self.check_valid()?;
        self.take(leaf)
            .map(|gradient| {
                gradient
                    .into_tensor()
                    .ok_or_else(|| anyhow::anyhow!("leaf structural zero was not finalized"))
            })
            .transpose()
    }

    pub(super) fn take(&mut self, tensor: &Tensor) -> Option<Gradient> {
        self.take_id(tensor.id()?)
    }
    pub(super) fn take_id(&mut self, id: TensorId) -> Option<Gradient> {
        self.slots.remove(&id).filter(|slot| slot.active).map(|slot| slot.value)
    }
}

// An error after ANY earlier leaf write invalidates the window, even if the
// failing later rule never acquired a destination. No catch_unwind or rollback.
struct Request<'a> {
    store: &'a mut GradStore,
}
impl Drop for Request<'_> {
    fn drop(&mut self) {
        if self.store.state.get() == State::Writing {
            self.store.state.set(State::Failed);
        }
    }
}
// Arm before giving a callback mutable access, not when it reports success. This
// also rejects a caller that catches write's error/unwind and reports success.
struct Change<'a> {
    state: &'a Cell<State>,
    finished: bool,
}
impl<'a> Change<'a> {
    fn new(state: &'a Cell<State>) -> Result<Self> {
        if state.get() == State::Failed {
            return Err(TensorError::InvalidGradientStore.into());
        }
        state.set(State::Writing);
        Ok(Self { state, finished: false })
    }
    fn finish(mut self) {
        self.finished = true;
    }
}
impl Drop for Change<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.state.set(State::Failed);
        }
    }
}
