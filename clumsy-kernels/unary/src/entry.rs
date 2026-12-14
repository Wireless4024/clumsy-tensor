//! Execution roles, independent of numerical arity or metadata representation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Entry {
    Contiguous,
    Strided,
}
impl Entry {
    pub const ALL: [Self; 2] = [Self::Contiguous, Self::Strided];
}
