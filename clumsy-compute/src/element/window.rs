use core::num::NonZeroUsize;

/// One spatial window axis: output stride, tap dilation and leading padding.
/// Coordinates and lengths count elements. This type performs no memory access.
#[derive(Clone, Copy, Debug)]
pub struct Axis {
    stride: NonZeroUsize,
    dilation: usize,
    padding_before: usize,
}

impl Axis {
    /// # Safety
    /// Stride must be positive. Families validate their kernel, dilation and
    /// shape policies separately before constructing a window axis.
    #[inline(always)]
    pub const unsafe fn new_unchecked(stride: usize, dilation: usize, padding_before: usize) -> Self {
        Self {
            stride: NonZeroUsize::new_unchecked(stride),
            dilation,
            padding_before,
        }
    }

    /// Project an output position and tap to a source coordinate, omitting
    /// structural padding. Both products and their sum must fit usize.
    #[inline(always)]
    pub fn source_of(self, output: usize, tap: usize, source_bound: usize) -> Option<usize> {
        let padded = output * self.stride.get() + tap * self.dilation;
        if padded < self.padding_before {
            None
        } else {
            let source = padded - self.padding_before;
            (source < source_bound).then_some(source)
        }
    }

    /// Find the output position whose selected tap reaches a source coordinate.
    /// The source-plus-padding sum and tap-times-dilation product must fit usize.
    #[inline(always)]
    pub fn output_of(self, source: usize, tap: usize, output_bound: usize) -> Option<usize> {
        let padded = source + self.padding_before;
        let shift = tap * self.dilation;
        if padded < shift {
            return None;
        }
        let distance = padded - shift;
        if !distance.is_multiple_of(self.stride.get()) {
            None
        } else {
            let output = distance / self.stride;
            (output < output_bound).then_some(output)
        }
    }

    /// Span of a positive number of taps. Returns None for zero taps or overflow;
    /// any family-specific restriction on dilation is checked by that family.
    #[inline(always)]
    pub fn effective_kernel(kernel: usize, dilation: usize) -> Option<usize> {
        kernel.checked_sub(1)?.checked_mul(dilation)?.checked_add(1)
    }

    /// Number of full windows in the padded input. `effective` is the already
    /// checked positive kernel span. Returns None for zero span or overflow.
    #[inline(always)]
    pub fn checked_output_len(self, input: usize, effective: usize, padding_after: usize) -> Option<usize> {
        if effective == 0 {
            return None;
        }
        let padded = input.checked_add(self.padding_before)?.checked_add(padding_after)?;
        Some(if padded < effective {
            0
        } else {
            (padded - effective) / self.stride + 1
        })
    }

    /// Expand a spatial input and crop both sides, saturating the final length
    /// at zero. `effective` is the already checked positive kernel span.
    /// Crop overflow is rejected even for empty input; a crop never excuses an
    /// overflowing expansion. Output-padding admission remains family policy.
    #[inline(always)]
    pub fn checked_transposed_len(
        self,
        input: usize,
        effective: usize,
        padding_after: usize,
        output_padding: usize,
    ) -> Option<usize> {
        if effective == 0 {
            return None;
        }
        let crop = self.padding_before.checked_add(padding_after)?;
        if input == 0 {
            return Some(0);
        }
        let expanded = (input - 1)
            .checked_mul(self.stride.get())?
            .checked_add(effective)?
            .checked_add(output_padding)?;
        Some(expanded.saturating_sub(crop))
    }
}
