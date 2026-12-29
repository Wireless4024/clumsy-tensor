//! Resolve training paths against whole parameters, before reading or slicing them.
use std::collections::{
    BTreeMap,
    BTreeSet,
};
use std::rc::Rc;

use anyhow::ensure;

use super::in_scope;
use crate::{
    Result,
    StateAliases,
    mesh::Parameter,
};

/// Eligibility within the selected scopes. Neither decay nor optimizer geometry
/// identifies a matrix: use the logical shape before any cut.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightKinds {
    /// All enabled dense parameters, including norms and biases.
    #[default]
    All,
    /// Rank-two `weight` leaves, including embedding tables if in scope.
    Matrices,
}

/// Union of dotted subtrees and exact matrix scopes (without `.weight`).
/// Each path must reach an eligible parameter. Overlaps and tied names count once.
/// For all decoder layers use the parent subtree, e.g. `model.layers`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FullRank {
    pub subtrees: Box<[Box<str>]>,
    pub matrices: Box<[Box<str>]>,
    pub kinds: WeightKinds,
}

impl FullRank {
    /// Apply the selection to the complete logical inventory before placement.
    /// A failed selection leaves the inventory unchanged. Aliases name canonical
    /// parameters; they do not create additional inputs or owners.
    pub fn select(&self, parameters: &mut [Parameter], aliases: &StateAliases) -> Result<()> {
        let inventory = parameters.iter().map(|p| (&p.name, &*p.dims, p.policy.enabled));
        let selected = self.resolve(inventory, aliases)?;
        for p in parameters {
            p.policy.enabled = selected.contains(&p.name);
        }
        Ok(())
    }

    pub(crate) fn resolve<'a>(
        &self,
        inventory: impl Iterator<Item = (&'a Rc<str>, &'a [usize], bool)>,
        aliases: impl IntoIterator<Item = (&'a Rc<str>, &'a Rc<str>)>,
    ) -> Result<BTreeSet<Rc<str>>> {
        let mut paths = BTreeMap::new();
        for (name, shape, enabled) in inventory {
            // Aliases change where a path matches, not what kind of weight it names.
            let matrix = shape.len() == 2 && name.rsplit('.').next() == Some("weight");
            let eligible = enabled && (self.kinds == WeightKinds::All || matrix);
            ensure!(
                paths.insert(name, (name, matrix, eligible)).is_none(),
                "duplicate canonical parameter {name}"
            );
        }
        for (alias, canonical) in aliases {
            if let Some(&entry) = paths.get(canonical) {
                ensure!(paths.insert(alias, entry).is_none(), "alias shadows parameter {alias}");
            }
        }
        let mut selected = BTreeSet::new();
        for (scopes, exact) in [(&self.subtrees, false), (&self.matrices, true)] {
            for scope in scopes.iter() {
                let mut matched = false;
                for (path, &(name, matrix, eligible)) in &paths {
                    if !eligible {
                        continue;
                    }
                    let matches = if exact {
                        matrix && path.strip_suffix(".weight") == Some(scope)
                    } else {
                        in_scope(path, scope)
                    };
                    if matches {
                        selected.insert(name.clone());
                        matched = true;
                    }
                }
                ensure!(matched, "no eligible full-rank parameter for scope {scope:?}");
            }
        }
        ensure!(!selected.is_empty(), "full-rank selection is empty");
        Ok(selected)
    }
}
