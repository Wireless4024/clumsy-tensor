//! Host-owned iteration metadata. Strides are in elements; output shape and
//! operation-specific validation remain with the caller.

use alloc::{
    boxed::Box,
    vec::Vec,
};

use crate::{
    DynLayout,
    LayoutError,
};

/// Prepared geometry without data addresses. An inline payload is constructed
/// once by the family, preserving its native argument layout and divider policy.
/// Wide metadata stores dimensions followed by one stride plane per input.
/// Keep this owner alive while a CPU argument borrows its words, or until a GPU
/// upload has copied them. Inline arguments can copy their payload and outlive it.
pub enum PreparedAxes<const INPUTS: usize, Inline = ()> {
    Flat,
    Inline(Inline),
    Wide { words: Box<[u64]>, rank: usize },
}

impl<const INPUTS: usize, Inline> PreparedAxes<INPUTS, Inline> {
    /// External metadata only. Flat and inline geometry needs no upload.
    pub fn words(&self) -> &[u64] {
        match self {
            Self::Flat | Self::Inline(_) => &[],
            Self::Wide { words, .. } => words,
        }
    }

    /// Byte view of the external words, for a backend's metadata upload.
    pub fn metadata(&self) -> &[u8] {
        let words = self.words();
        // Every byte of a u64 is initialized, and the view borrows its allocation.
        unsafe { core::slice::from_raw_parts(words.as_ptr().cast(), core::mem::size_of_val(words)) }
    }

    /// Drop singleton axes and collapse adjacent axes only when every input
    /// stride permits it. Logical output shape is never changed. Empty/scalar
    /// domains and a single unit-stride run use the flat encoding.
    pub fn normalized<const CAPACITY: usize>(
        output: &DynLayout,
        strides: impl Fn(usize) -> [usize; INPUTS],
        inline: impl FnOnce(&[u32], [&[u32]; INPUTS]) -> Inline,
    ) -> Result<Self, LayoutError> {
        if output.numel() <= 1 {
            return Ok(Self::Flat);
        }
        let axes = Normalized {
            axes: (0..output.rank()).map(|axis| (output.dim(axis), strides(axis))),
            pending: None,
        };
        Self::compact::<CAPACITY>(axes, true, inline)
    }

    /// Preserve every axis and choose only its storage representation. The
    /// caller decides whether the operation can use flat traversal.
    pub fn preserved<const CAPACITY: usize>(
        rank: usize,
        axis: impl Fn(usize) -> (usize, [usize; INPUTS]),
        inline: impl FnOnce(&[u32], [&[u32]; INPUTS]) -> Inline,
    ) -> Result<Self, LayoutError> {
        Self::compact::<CAPACITY>((0..rank).map(&axis), false, inline)
    }

    fn compact<const CAPACITY: usize>(
        axes: impl Iterator<Item = (usize, [usize; INPUTS])> + Clone,
        allow_flat: bool,
        inline: impl FnOnce(&[u32], [&[u32]; INPUTS]) -> Inline,
    ) -> Result<Self, LayoutError> {
        let mut dims = [0; CAPACITY];
        let mut strides = [[0; CAPACITY]; INPUTS];
        let mut count = 0;
        let mut compact = true;
        let mut flat = false;
        for (dim, input_strides) in axes.clone() {
            if count == 0 {
                flat = input_strides == [1; INPUTS];
            }
            if count < CAPACITY {
                if let Ok(value) = u32::try_from(dim) {
                    dims[count] = value;
                } else {
                    compact = false;
                }
                for (plane, stride) in strides.iter_mut().zip(input_strides) {
                    if let Ok(value) = u32::try_from(stride) {
                        plane[count] = value;
                    } else {
                        compact = false;
                    }
                }
            } else {
                compact = false;
            }
            count += 1;
        }
        if allow_flat && count == 1 && flat {
            Ok(Self::Flat)
        } else if compact {
            Ok(Self::Inline(inline(
                &dims[..count],
                core::array::from_fn(|input| &strides[input][..count]),
            )))
        } else {
            Self::wide_in(Vec::new(), axes)
        }
    }

    /// Reserve external metadata before an operation's later preparation steps.
    /// This lets callers preserve allocation/error order when normalization
    /// needs its own scratch. Pass the buffer to [`Self::wide_in`].
    pub fn reserve(rank: usize) -> Result<Vec<u64>, LayoutError> {
        let mut words = Vec::new();
        Self::reserve_into(&mut words, rank)?;
        Ok(words)
    }

    fn reserve_into(words: &mut Vec<u64>, rank: usize) -> Result<(), LayoutError> {
        let count = INPUTS
            .checked_add(1)
            .and_then(|planes| rank.checked_mul(planes))
            .filter(|&count| count <= isize::MAX as usize / size_of::<u64>())
            .ok_or(LayoutError::ArithmeticOverflow)?;
        words
            .try_reserve_exact(count)
            .map_err(|_| LayoutError::AllocationFailed)
    }

    /// Pack preserved axes into external dimension/stride planes. A supplied
    /// buffer is reused after clearing; any additional reservation is fallible.
    pub fn wide_in(
        mut words: Vec<u64>,
        axes: impl Iterator<Item = (usize, [usize; INPUTS])> + Clone,
    ) -> Result<Self, LayoutError> {
        let rank = axes.clone().count();
        words.clear();
        Self::reserve_into(&mut words, rank)?;
        words.extend(axes.clone().map(|(dim, _)| dim as u64));
        for input in 0..INPUTS {
            words.extend(axes.clone().map(|(_, strides)| strides[input] as u64));
        }
        Ok(Self::Wide {
            words: words.into_boxed_slice(),
            rank,
        })
    }
}

#[derive(Clone)]
struct Normalized<I, const INPUTS: usize> {
    axes: I,
    pending: Option<(usize, [usize; INPUTS])>,
}

impl<I: Iterator<Item = (usize, [usize; INPUTS])>, const INPUTS: usize> Iterator for Normalized<I, INPUTS> {
    type Item = (usize, [usize; INPUTS]);

    fn next(&mut self) -> Option<Self::Item> {
        for (dim, strides) in self.axes.by_ref() {
            if dim == 1 {
                continue;
            }
            if let Some((outer, previous)) = self.pending {
                if strides
                    .iter()
                    .zip(previous)
                    .all(|(stride, old)| stride.checked_mul(dim) == Some(old))
                {
                    // The nonempty validated output bounds every partial product.
                    self.pending = Some((outer * dim, strides));
                    continue;
                }
                self.pending = Some((dim, strides));
                return Some((outer, previous));
            }
            self.pending = Some((dim, strides));
        }
        self.pending.take()
    }
}

/// Build a contiguous logical output after validating all dimensions. Small
/// shapes use four stack slots; larger shapes reserve scratch before invoking
/// the dimension callback, so shape and allocation errors keep their ordering.
pub fn contiguous_output<E: From<LayoutError>>(
    rank: usize,
    mut dimension: impl FnMut(usize) -> Result<usize, E>,
) -> Result<DynLayout, E> {
    let mut small = [0; 4];
    let mut large = Vec::new();
    let dims = if rank <= small.len() {
        &mut small[..rank]
    } else {
        large
            .try_reserve_exact(rank)
            .map_err(|_| LayoutError::AllocationFailed)?;
        large.resize(rank, 0);
        &mut large
    };
    for (axis, dim) in dims.iter_mut().enumerate() {
        *dim = dimension(axis)?;
    }
    Ok(DynLayout::contiguous(&*dims)?)
}
