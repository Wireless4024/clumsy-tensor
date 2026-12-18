//! Axis selectors shared by Tensor operations, not shape extents.
//!
//! Adapted from Candle's Dim/Dims design:
//! <https://github.com/huggingface/candle/blob/cfcbd7186d13271843ce7eb41d25659bd0835850/candle-core/src/shape.rs>.
//! Uses DynLayout instead of Shape, preserves fixed-size/borrowed selections,
//! and adds signed axes. Insertion axes (an axis equal to the rank) are resolved by
//! the callers that accept them, through a rank-plus-one probe layout. See THIRD_PARTY_NOTICES.md
//! and LICENSE-APACHE.
use crate::{
    DynLayout,
    LayoutError,
    Result,
    TensorError,
};

/// Resolve an axis that may equal the rank (append), as `unsqueeze` and `stack`
/// accept. Negative axes count back from the output rank, so `-1` appends.
pub(crate) fn insertion_axis(layout: &DynLayout, axis: impl Dim, op: &'static str) -> Result<usize> {
    let probe = vec![1usize; layout.rank() + 1];
    let probe = DynLayout::contiguous(&probe).map_err(TensorError::from)?;
    axis.to_index(&probe, op)
}

/// One existing axis. Negative indices count back from the rank; scalars have no axes.
pub trait Dim {
    fn to_index(&self, layout: &DynLayout, op: &'static str) -> Result<usize>;
}

fn out_of_range(axis: impl core::fmt::Debug, layout: &DynLayout, op: &'static str) -> crate::Error {
    crate::Error::new(TensorError::Layout(LayoutError::AxisOutOfBounds)).context(format!(
        "{op}: axis {axis:?} is out of range for rank {}",
        layout.rank()
    ))
}

impl Dim for usize {
    fn to_index(&self, layout: &DynLayout, op: &'static str) -> Result<usize> {
        if *self >= layout.rank() {
            return Err(out_of_range(self, layout, op));
        }
        Ok(*self)
    }
}

/// Named negative axes, compatible with Candle's selectors.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum D {
    Minus1,
    Minus2,
    Minus(usize),
}

impl Dim for D {
    fn to_index(&self, layout: &DynLayout, op: &'static str) -> Result<usize> {
        let distance = match self {
            Self::Minus1 => 1,
            Self::Minus2 => 2,
            Self::Minus(n) => *n,
        };
        if distance == 0 || distance > layout.rank() {
            return Err(out_of_range(self, layout, op));
        }
        Ok(layout.rank() - distance)
    }
}

macro_rules! signed_dim {
    ($($ty:ty),+) => {$(
        impl Dim for $ty {
            fn to_index(&self, layout: &DynLayout, op: &'static str) -> Result<usize> {
                let magnitude = usize::try_from(self.unsigned_abs()).map_err(|_| out_of_range(self, layout, op))?;
                if *self < 0 { D::Minus(magnitude).to_index(layout, op) } else { magnitude.to_index(layout, op) }
            }
        }
    )+};
}
signed_dim!(i32, i64, isize);

/// Ordered, distinct axes. `..` selects every axis in order. An empty selection
/// such as `()` means no axes, not all axes.
/// Single axes, tuples and fixed arrays resolve to arrays; unsigned slices remain
/// borrowed. Runtime-sized signed/named selections allocate only their normalized indices.
/// Duplicate checks follow normalization, so `(0, -rank)` is a duplicate.
pub trait Dims: Sized {
    /// An unconditional whole-layout selector. A full reduction can target
    /// a scalar directly without materializing a list of axes.
    const ALL_AXES: bool = false;
    type Indices: AsRef<[usize]>;
    fn to_indexes_internal(self, layout: &DynLayout, op: &'static str) -> Result<Self::Indices>;

    fn to_indexes(self, layout: &DynLayout, op: &'static str) -> Result<Self::Indices> {
        let axes = self.to_indexes_internal(layout, op)?;
        for (i, &axis) in axes.as_ref().iter().enumerate() {
            axis.to_index(layout, op)?;
            if axes.as_ref()[..i].contains(&axis) {
                return Err(crate::Error::new(TensorError::Layout(LayoutError::InvalidPermutation))
                    .context(format!("{op}: duplicate axis {axis}")));
            }
        }
        Ok(axes)
    }
}

impl Dims for core::ops::RangeFull {
    const ALL_AXES: bool = true;
    type Indices = Box<[usize]>;
    fn to_indexes_internal(self, layout: &DynLayout, _: &'static str) -> Result<Self::Indices> {
        Ok((0..layout.rank()).collect())
    }
}

impl<T: Dim> Dims for T {
    type Indices = [usize; 1];
    fn to_indexes_internal(self, layout: &DynLayout, op: &'static str) -> Result<Self::Indices> {
        Ok([self.to_index(layout, op)?])
    }
}
impl<T: Dim, const N: usize> Dims for [T; N] {
    type Indices = [usize; N];
    fn to_indexes_internal(self, layout: &DynLayout, op: &'static str) -> Result<Self::Indices> {
        (&self).to_indexes_internal(layout, op)
    }
}
impl<T: Dim, const N: usize> Dims for &[T; N] {
    type Indices = [usize; N];
    fn to_indexes_internal(self, layout: &DynLayout, op: &'static str) -> Result<Self::Indices> {
        let mut axes = [0; N];
        for (output, input) in axes.iter_mut().zip(self) {
            *output = input.to_index(layout, op)?;
        }
        Ok(axes)
    }
}
impl Dims for Vec<usize> {
    type Indices = Self;
    fn to_indexes_internal(self, _: &DynLayout, _: &'static str) -> Result<Self::Indices> {
        Ok(self)
    }
}
impl Dims for &[usize] {
    type Indices = Self;
    fn to_indexes_internal(self, _: &DynLayout, _: &'static str) -> Result<Self::Indices> {
        Ok(self)
    }
}
impl<'a> Dims for &'a Vec<usize> {
    type Indices = &'a [usize];
    fn to_indexes_internal(self, _: &DynLayout, _: &'static str) -> Result<Self::Indices> {
        Ok(self)
    }
}
macro_rules! dynamic_dims {
    ($($ty:ty),+) => {$(
        impl Dims for Vec<$ty> {
            type Indices = Vec<usize>;
            fn to_indexes_internal(self, layout: &DynLayout, op: &'static str) -> Result<Self::Indices> {
                self.as_slice().to_indexes_internal(layout, op)
            }
        }
        impl Dims for &[$ty] {
            type Indices = Vec<usize>;
            fn to_indexes_internal(self, layout: &DynLayout, op: &'static str) -> Result<Self::Indices> {
                self.iter().map(|axis| axis.to_index(layout, op)).collect()
            }
        }
        impl Dims for &Vec<$ty> {
            type Indices = Vec<usize>;
            fn to_indexes_internal(self, layout: &DynLayout, op: &'static str) -> Result<Self::Indices> {
                self.as_slice().to_indexes_internal(layout, op)
            }
        }
    )+};
}
dynamic_dims!(D, i32, i64, isize);
impl Dims for () {
    type Indices = [usize; 0];
    fn to_indexes_internal(self, _: &DynLayout, _: &'static str) -> Result<Self::Indices> {
        Ok([])
    }
}

macro_rules! tuple_dims {
    ($n:literal; $($ty:ident:$index:tt),+) => {
        impl<$($ty: Dim),+> Dims for ($($ty,)+) {
            type Indices = [usize; $n];
            fn to_indexes_internal(self, layout: &DynLayout, op: &'static str) -> Result<Self::Indices> {
                Ok([$(self.$index.to_index(layout, op)?,)+])
            }
        }
    };
}
tuple_dims!(1; A:0);
tuple_dims!(2; A:0, B:1);
tuple_dims!(3; A:0, B:1, C:2);
tuple_dims!(4; A:0, B:1, C:2, E:3);
tuple_dims!(5; A:0, B:1, C:2, E:3, F:4);
tuple_dims!(6; A:0, B:1, C:2, E:3, F:4, G:5);
