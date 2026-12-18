//! Layout ownership belongs to common, not a duplicate core implementation.
pub use clumsy_compute::{
    DynLayout,
    LayoutError,
};

/// For dense imports the initialized length must match the shape exactly.
/// A general storage view, in contrast, can leave part of its backing unused.
pub(crate) fn checked_contiguous(len: usize, dims: &[usize]) -> crate::Result<DynLayout> {
    let layout = DynLayout::contiguous(dims).map_err(crate::TensorError::from)?;
    if len != layout.numel() {
        return Err(crate::TensorError::ElementCount {
            expected: layout.numel(),
            actual: len,
        }
        .into());
    }
    Ok(layout)
}
