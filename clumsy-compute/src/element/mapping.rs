//! Borrowed argument axes shared by the pointwise kernel families.
use super::Axes;

pub const INLINE_AXIS_CAP: usize = 6;

/// Borrow metadata without assuming native addresses or a packet's byte layout.
pub trait MappingAxes<const N: usize> {
    type Inline<'a>: Axes
    where
        Self: 'a;
    type External<'a>: Axes
    where
        Self: 'a;
    fn len(&self) -> u64;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn is_contiguous(&self) -> bool;
    fn is_indirect(&self) -> bool;
    /// # Safety
    /// Valid inline rank, shape/count and strides for the selected mapper.
    unsafe fn inline_axes(&self) -> [Self::Inline<'_>; N];
    /// # Safety
    /// Valid external metadata, readable on this processor for the borrow.
    unsafe fn axes_external(&self) -> [Self::External<'_>; N];
}
