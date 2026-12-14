//! A nonempty sequence for operations with one or two ordered passes.

/// One required payload followed by an optional second payload, without allocation.
///
/// Execute every pass in iteration order on each invocation, including replay.
/// A pass may initialize scratch or counters needed by the following pass.
/// Each payload retains its own arguments; the sequence makes no launch decisions.
#[derive(Clone, Copy, Debug)]
pub struct Passes<P> {
    first: P,
    second: Option<P>,
}

impl<P> Passes<P> {
    pub const fn new(first: P, second: Option<P>) -> Self {
        Self { first, second }
    }

    pub const fn first(&self) -> &P {
        &self.first
    }

    pub const fn second(&self) -> Option<&P> {
        self.second.as_ref()
    }

    pub fn iter(&self) -> impl Iterator<Item = &P> {
        self.into_iter()
    }

    /// Transform each payload in execution order.
    pub fn map<Q>(self, mut f: impl FnMut(P) -> Q) -> Passes<Q> {
        let first = f(self.first);
        let second = self.second.map(f);
        Passes::new(first, second)
    }

    /// Transform each payload in execution order, stopping at the first error.
    pub fn try_map<Q, E>(self, mut f: impl FnMut(P) -> Result<Q, E>) -> Result<Passes<Q>, E> {
        let first = f(self.first)?;
        let second = self.second.map(f).transpose()?;
        Ok(Passes::new(first, second))
    }
}

impl<P> IntoIterator for Passes<P> {
    type Item = P;
    type IntoIter = core::iter::Chain<core::iter::Once<P>, core::option::IntoIter<P>>;

    fn into_iter(self) -> Self::IntoIter {
        core::iter::once(self.first).chain(self.second)
    }
}

impl<'a, P> IntoIterator for &'a Passes<P> {
    type Item = &'a P;
    type IntoIter = core::iter::Chain<core::iter::Once<&'a P>, core::option::Iter<'a, P>>;

    fn into_iter(self) -> Self::IntoIter {
        core::iter::once(&self.first).chain(self.second.iter())
    }
}
