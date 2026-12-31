//! Construction metadata only. A group is not an allocation, lease or cache entry.
use crate::{
    Result,
    Role,
    StateInfo,
};
use anyhow::{
    Context,
    ensure,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    collections::{
        BTreeMap,
        BTreeSet,
    },
    rc::Rc,
};

/// Store-local identity is the declaring builder's full path (empty at root).
/// Kind is a diagnostic label, not a module priority. Members are canonical names;
/// the same member may be required by several independent groups.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResidencyGroup {
    pub id: Rc<str>,
    pub kind: Rc<str>,
    pub members: Box<[Rc<str>]>,
}

/// Shared local declaration registry for VarStore and custom Backend owners.
/// This retains metadata, never Tensors or their physical allocation owners.
#[derive(Clone, Debug, Default)]
pub struct ResidencyGroups {
    state: Rc<RefCell<Declarations>>,
}
#[derive(Debug, Default)]
struct Declarations {
    complete: BTreeMap<Rc<str>, ResidencyGroup>,
    unfinished: BTreeMap<Rc<str>, bool>,
}
impl ResidencyGroups {
    pub fn new() -> Self {
        Self::default()
    }
    /// Refuse to serialize a pending or failed declaration as complete membership.
    pub fn snapshot(&self) -> Result<Vec<ResidencyGroup>> {
        let state = self.state.try_borrow().context("group declarations are borrowed")?;
        ensure!(
            state.unfinished.is_empty(),
            "incomplete residency groups: {:?}",
            state.unfinished.keys().collect::<Vec<_>>()
        );
        Ok(state.complete.values().cloned().collect())
    }
    pub(crate) fn begin(&self, id: Rc<str>, kind: Rc<str>) -> Result<GroupDeclaration> {
        ensure!(!kind.is_empty(), "residency group kind cannot be empty");
        let mut state = self.state.try_borrow_mut().context("group declarations are borrowed")?;
        ensure!(
            state.unfinished.get(&id) != Some(&true),
            "residency group {id:?} is already being declared"
        );
        state.unfinished.insert(id.clone(), true);
        let scope = Rc::new(GroupScope {
            id,
            kind,
            members: RefCell::new(BTreeSet::new()),
            open: Cell::new(true),
            failed: Cell::new(false),
        });
        Ok(GroupDeclaration {
            scope,
            registry: self.clone(),
            finished: false,
        })
    }
}
#[derive(Debug)]
pub(crate) struct GroupScope {
    id: Rc<str>,
    kind: Rc<str>,
    members: RefCell<BTreeSet<Rc<str>>>,
    open: Cell<bool>,
    failed: Cell<bool>,
}
impl GroupScope {
    pub(crate) fn id(&self) -> &str {
        &self.id
    }
    pub(crate) fn check_open(&self) -> Result<()> {
        ensure!(
            self.open.get(),
            "residency declaration is closed; do not retain a scoped VarBuilder"
        );
        Ok(())
    }
    pub(crate) fn poison(&self) {
        self.failed.set(true);
    }
    pub(crate) fn member(&self, name: Rc<str>) -> Result<()> {
        self.check_open()?;
        crate::store::valid_name(&name)?;
        self.members
            .try_borrow_mut()
            .context("group members are borrowed")?
            .insert(name);
        Ok(())
    }
}
pub(crate) struct GroupDeclaration {
    pub scope: Rc<GroupScope>,
    registry: ResidencyGroups,
    finished: bool,
}
impl GroupDeclaration {
    pub(crate) fn complete(mut self) -> Result<()> {
        ensure!(
            !self.scope.failed.get(),
            "residency group {:?} contains a failed request",
            self.scope.id
        );
        let group = ResidencyGroup {
            id: self.scope.id.clone(),
            kind: self.scope.kind.clone(),
            members: self.scope.members.borrow().iter().cloned().collect(),
        };
        let mut state = self
            .registry
            .state
            .try_borrow_mut()
            .context("group declarations are borrowed")?;
        ensure!(
            state.complete.get(&group.id).is_none_or(|old| old == &group),
            "residency group {:?} differs from its previous declaration",
            group.id
        );
        state.unfinished.remove(&group.id);
        state.complete.insert(group.id.clone(), group);
        self.scope.open.set(false);
        self.finished = true;
        Ok(())
    }
}
impl Drop for GroupDeclaration {
    fn drop(&mut self) {
        self.scope.open.set(false);
        if !self.finished
            && let Ok(mut state) = self.registry.state.try_borrow_mut()
        {
            state.unfinished.insert(self.scope.id.clone(), false);
        }
    }
}
/// Normalize deterministic serialization; shared canonical dependencies remain
/// shared, but aliases and mutable runtime buffers cannot masquerade as members.
pub(crate) fn validate_groups(groups: &mut [ResidencyGroup], state: &[StateInfo]) -> Result<()> {
    let names: BTreeMap<_, _> = state.iter().map(|s| (s.name.as_ref(), s.role)).collect();
    let mut ids = BTreeSet::new();
    for group in groups.iter_mut() {
        ensure!(
            !group.kind.is_empty() && ids.insert(group.id.clone()),
            "invalid or duplicate residency group {:?}",
            group.id
        );
        group.members.sort();
        ensure!(
            group.members.windows(2).all(|w| w[0] != w[1]),
            "duplicate member in group {:?}",
            group.id
        );
        for member in &group.members {
            let role = names
                .get(member.as_ref())
                .with_context(|| format!("unknown canonical group member {member}"))?;
            ensure!(
                *role != Role::Buffer,
                "mutable runtime buffer cannot be a weight-group member: {member}"
            );
        }
    }
    groups.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(())
}
