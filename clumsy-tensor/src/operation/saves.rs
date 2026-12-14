use crate::{
    Result,
    Tensor,
    TensorOutputs,
};
use anyhow::{
    bail,
    ensure,
};
use std::rc::Rc;

/// Invocation-scoped index. The retained marker owns no Tensor or producer,
/// cannot form a graph cycle, and prevents reuse of an expired invocation ID.
/// There is no public constructor or reserved diagnostic/version field.
#[derive(Clone)]
pub struct Saved {
    owner: Rc<()>,
    index: usize,
}
#[derive(Clone, Copy)]
enum Origin {
    Input,
    Output(usize),
    Auxiliary,
}
struct Entry {
    value: Tensor,
    origin: Origin,
}
#[derive(Default)]
pub(crate) struct SaveSet {
    owner: Option<Rc<()>>,
    entries: Vec<Entry>,
}
impl SaveSet {
    fn insert(&mut self, value: Tensor, origin: Origin) -> Saved {
        let owner = self.owner.get_or_insert_with(|| Rc::new(()));
        let saved = Saved {
            owner: owner.clone(),
            index: self.entries.len(),
        };
        self.entries.push(Entry { value, origin });
        saved
    }
    fn entry(&self, saved: &Saved) -> Result<&Entry> {
        ensure!(
            self.owner.as_ref().is_some_and(|owner| Rc::ptr_eq(owner, &saved.owner)),
            "saved value belongs to another invocation"
        );
        self.entries
            .get(saved.index)
            .ok_or_else(|| anyhow::anyhow!("saved slot does not exist"))
    }
    pub(crate) fn values(&self) -> impl Iterator<Item = &Tensor> {
        self.entries.iter().map(|entry| &entry.value)
    }
    #[cfg(test)]
    pub(crate) fn capacity_bytes(&self) -> usize {
        self.entries.capacity() * size_of::<Entry>()
    }
}

/// The invocation's authoritative numerical-save inventory. Save handles rather
/// than hiding Tensor dependencies in opaque rule fields: unregistered values
/// cannot participate in the engine's saved-value/destination alias checks.
pub struct SaveContext<'a> {
    pub(crate) inputs: &'a [Tensor],
    pub(crate) outputs: &'a dyn TensorOutputs,
    pub(crate) set: &'a mut SaveSet,
}
impl SaveContext<'_> {
    /// Retain an input's value and existing provenance, including a frozen input
    /// needed by another input's derivative. This does not request its gradient.
    pub fn input(&mut self, slot: usize) -> Result<Saved> {
        let value = self
            .inputs
            .get(slot)
            .ok_or_else(|| anyhow::anyhow!("saved input slot is outside the invocation"))?;
        Ok(self.set.insert(value.clone(), Origin::Input))
    }
    /// Retain numerical output data, not a strong edge to this producer. The
    /// engine reconstructs the same output identity during graph-producing VJP.
    pub fn output(&mut self, slot: usize) -> Result<Saved> {
        let mut at = 0;
        let mut value = None;
        self.outputs.visit(&mut |output| {
            if at == slot {
                value = Some(output.detach());
            }
            at += 1;
        });
        Ok(self.set.insert(
            value.ok_or_else(|| anyhow::anyhow!("saved output slot is outside the invocation"))?,
            Origin::Output(slot),
        ))
    }
    /// An opaque intermediate has no derivative provenance. Direct first-order
    /// VJPs may read it. For graph-producing VJPs, save inputs/outputs or recompute.
    pub fn auxiliary(&mut self, value: &Tensor) -> Saved {
        self.set.insert(value.detach(), Origin::Auxiliary)
    }
}

/// Read managed saves for this invocation. Saved values share their storage and
/// must remain unchanged until dependent backward work has completed.
pub struct BackwardContext<'a> {
    pub(crate) set: &'a SaveSet,
    pub(crate) graph: bool,
    pub(crate) producer: &'a Rc<dyn super::record::Recorded>,
}
impl BackwardContext<'_> {
    /// Read an auxiliary's exact primal for an internal rule that explicitly
    /// reattaches derivative provenance. Public graph reads still reject opaque
    /// auxiliaries; callers must not use this value as a detached graph constant.
    pub(crate) fn auxiliary_primal(&self, saved: &Saved) -> Result<Tensor> {
        let entry = self.set.entry(saved)?;
        ensure!(
            matches!(entry.origin, Origin::Auxiliary),
            "saved value is not an auxiliary"
        );
        Ok(entry.value.clone())
    }

    /// Returns an owned handle, not a payload copy. Reconstructed saved outputs
    /// share the original output's logical identity, including dropped siblings.
    pub fn value(&self, saved: &Saved) -> Result<Tensor> {
        let entry = self.set.entry(saved)?;
        if self.graph {
            match entry.origin {
                Origin::Input => {}
                Origin::Output(slot) => {
                    return entry.value.clone().record_producer(self.producer.clone(), slot);
                }
                Origin::Auxiliary => {
                    bail!("saved auxiliary has no derivative provenance; save an output or recompute from inputs")
                }
            }
        }
        Ok(entry.value.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_inventory_has_no_save_payload_and_handles_do_not_own_values() -> Result<()> {
        let mut set = SaveSet::default();
        assert!(set.owner.is_none());
        assert_eq!(set.capacity_bytes(), 0);
        let value = Tensor::from_slice(&[2f32], &[])?;
        let saved = set.insert(value.clone(), Origin::Input);
        assert!(set.capacity_bytes() >= size_of::<Entry>());
        let mut other = SaveSet::default();
        let own = other.insert(value, Origin::Input);
        assert!(other.entry(&saved).is_err());
        assert!(set.entry(&own).is_err());
        drop(set);
        assert!(other.entry(&saved).is_err());
        assert!(other.entry(&own).is_ok());
        Ok(())
    }
}
