//! Borrow static operation ports or share runtime graph names. Counts derive from names.
use crate::Result;
use anyhow::ensure;
use std::{
    fmt,
    ops::Index,
    rc::Rc,
};

#[derive(Clone)]
pub enum PortNames {
    Static(&'static [&'static str]),
    Shared(Rc<[Rc<str>]>),
}
impl PortNames {
    pub fn len(&self) -> usize {
        match self {
            Self::Static(names) => names.len(),
            Self::Shared(names) => names.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn get(&self, index: usize) -> Option<&str> {
        match self {
            Self::Static(names) => names.get(index).copied(),
            Self::Shared(names) => names.get(index).map(AsRef::as_ref),
        }
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &str> {
        (0..self.len()).map(|i| &self[i])
    }
    pub fn position(&self, name: &str) -> Option<usize> {
        self.iter().position(|value| value == name)
    }
    fn owned<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> Self {
        Self::Shared(names.into_iter().map(|name| Rc::from(name.as_ref())).collect())
    }
}
impl Index<usize> for PortNames {
    type Output = str;
    fn index(&self, index: usize) -> &str {
        self.get(index).expect("port index")
    }
}
impl fmt::Debug for PortNames {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}
impl PartialEq for PortNames {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}
impl Eq for PortNames {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Signature {
    pub inputs: PortNames,
    pub outputs: PortNames,
}
impl Signature {
    pub const fn named(inputs: &'static [&'static str], outputs: &'static [&'static str]) -> Self {
        Self {
            inputs: PortNames::Static(inputs),
            outputs: PortNames::Static(outputs),
        }
    }
    /// Compatibility constructor for otherwise unnamed native ports. Prefer named().
    pub fn new(inputs: usize, outputs: usize) -> Self {
        Self::owned(
            (0..inputs).map(|i| format!("input{i}")),
            (0..outputs).map(|i| format!("output{i}")),
        )
    }
    pub fn owned<I: AsRef<str>, O: AsRef<str>>(
        inputs: impl IntoIterator<Item = I>,
        outputs: impl IntoIterator<Item = O>,
    ) -> Self {
        Self {
            inputs: PortNames::owned(inputs),
            outputs: PortNames::owned(outputs),
        }
    }
    pub(crate) fn check_inputs(&self, actual: usize) -> Result<()> {
        Self::check_count("inputs", &self.inputs, actual)
    }
    pub(crate) fn check_outputs(&self, actual: usize) -> Result<()> {
        Self::check_count("outputs", &self.outputs, actual)
    }
    fn check_count(kind: &str, ports: &PortNames, actual: usize) -> Result<()> {
        ensure!(
            actual == ports.len(),
            "module expects {} {kind} {ports:?}, got {actual}",
            ports.len()
        );
        Ok(())
    }
    pub fn validate(&self) -> Result<()> {
        for (kind, names) in [("input", &self.inputs), ("output", &self.outputs)] {
            for (i, name) in names.iter().enumerate() {
                ensure!(
                    !name.is_empty() && !names.iter().take(i).any(|old| old == name),
                    "{kind} port names must be nonempty and unique: {name:?}"
                );
            }
        }
        Ok(())
    }
}
