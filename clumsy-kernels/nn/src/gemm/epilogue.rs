//! One final conversion, after the last panel or the vector reduction.
use super::{
    Epilogue,
    Fragment,
    GemmArgs,
    MemoryValue,
    Position,
    Tile,
};
#[cfg(not(clumsy_spirv))]
use clumsy_compute::memory::{
    Global,
    Memory,
};
use clumsy_compute::{
    BF16,
    Cast,
    F8E4M3FN,
    F8E5M2,
    F16,
};

/// BF16 inputs and output. `bias` is null for a plain product, otherwise
/// it points at column zero of a BF16 `[n]` view shared by all rows and
/// batches. `bias_stride` counts elements; zero broadcasts a single value.
/// The view must be readable and disjoint from the output for the launch.
#[cfg(not(clumsy_spirv))]
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Bf16Args {
    pub gemm: GemmArgs<BF16>,
    pub bias: Global<BF16>,
    pub bias_stride: u64,
}

// Bias changes the epilogue but not the grid. Partitioning changes the
// grid but not the input views.
pub(super) trait Packet: Copy {
    type Input: MemoryValue;
    type Output: MemoryValue;

    fn matrix(&self) -> &GemmArgs<Self::Input, Self::Input, Self::Output>;

    fn parts(&self) -> u32 {
        1
    }
}

// The same F16 launch packet can carry either an F32 or an F16 sum.
pub(super) trait Finish<Sum: Copy = f32>: Packet {
    /// # Safety
    /// `col` is a valid logical output column and the packet's inputs are live.
    unsafe fn finish(self, sum: Sum, col: usize) -> Self::Output;

    /// # Safety
    /// Use with the matching tile in `product`. Every participant applies
    /// the epilogue once, even at the edges. Only valid cells are requested
    /// from the result and the packet covers each logical column.
    #[inline(always)]
    unsafe fn epilogue<At: Tile>(self) -> impl Epilogue<At::Acc, Output: Fragment<Self::Output>>
    where
        At::Cells: Fragment<Sum>,
    {
        let convert = unsafe { self.convert::<At>() };
        move |acc: At::Acc, at: Position| convert.apply(unsafe { At::distribute(at.item, acc) }, at)
    }

    /// # Safety
    /// As for `epilogue`, after distributing the completed sum.
    #[inline(always)]
    unsafe fn convert<At: Tile>(self) -> impl Epilogue<At::Cells, Output: Fragment<Self::Output>>
    where
        At::Cells: Fragment<Sum>,
    {
        move |acc: At::Cells, at: Position| {
            cells(acc, move |sum, cell| {
                let (_, col) = At::cell(at.item, cell);
                unsafe { self.finish(sum, (at.col + col) as usize) }
            })
        }
    }
}

impl<T: MemoryValue, D: MemoryValue> Packet for GemmArgs<T, T, D> {
    type Input = T;
    type Output = D;

    #[inline(always)]
    fn matrix(&self) -> &Self {
        self
    }
}

impl<D: MemoryValue, P: Packet<Output = D>> Finish<D> for P {
    #[inline(always)]
    unsafe fn finish(self, sum: D, _: usize) -> D {
        sum
    }

    // Keep the fragment itself. Capturing the packet here would spill
    // shader resource handles into private storage on larger tiles.
    #[inline(always)]
    unsafe fn convert<At: Tile>(self) -> impl Epilogue<At::Cells, Output: Fragment<D>>
    where
        At::Cells: Fragment<D>,
    {
        clumsy_compute::nn::tile::Store
    }
}

macro_rules! same_format {
    ($sum:ty; $($ty:ty),+) => {$(
        impl Finish<$sum> for GemmArgs<$ty> {
            #[inline(always)]
            unsafe fn finish(self, sum: $sum, _: usize) -> $ty {
                f32::from(sum).conv()
            }

            // Conversion needs no packet. In particular a shader cannot put
            // the packet's resource handles in the lazy cell closure.
            #[inline(always)]
            unsafe fn convert<At: Tile>(self) -> impl Epilogue<At::Cells, Output: Fragment<$ty>>
            where
                At::Cells: Fragment<$sum>,
            {
                |acc: At::Cells, _: Position| cells(acc, |sum: $sum, _| f32::from(sum).conv::<$ty>())
            }
        }
    )+};
}

same_format!(f32; BF16,F16, F8E4M3FN, F8E5M2);

// FP8 vector products widen only the completed F16 reduction for conversion.
#[cfg(not(clumsy_spirv))]
same_format!(F16; F8E4M3FN, F8E5M2);

#[cfg(not(clumsy_spirv))]
impl Packet for Bf16Args {
    type Input = BF16;
    type Output = BF16;

    #[inline(always)]
    fn matrix(&self) -> &GemmArgs<BF16> {
        &self.gemm
    }
}

#[cfg(not(clumsy_spirv))]
impl Finish for Bf16Args {
    #[inline(always)]
    unsafe fn finish(self, sum: f32, col: usize) -> BF16 {
        unsafe { bf16(sum, col, self.bias, self.bias_stride, self.gemm.k == 0) }
    }
}

// SAFETY: a non-null bias covers the logical column, including its stride.
#[cfg(not(clumsy_spirv))]
#[inline(always)]
pub(super) unsafe fn bf16(sum: f32, col: usize, bias: Global<BF16>, stride: u64, empty: bool) -> BF16 {
    if bias.as_ptr().is_null() {
        return BF16::from_f32(sum);
    }
    let bias = unsafe { bias.get(col * stride as usize) };
    if empty {
        // Adding +0 would lose a negative zero; don't round-trip NaNs either.
        bias
    } else {
        BF16::from_f32(sum + bias.to_f32())
    }
}

// Lazily convert only cells requested by the masked store. There is no
// second accumulator array, even on a 128-cell wide-tile fragment.
#[derive(Clone, Copy)]
struct Cells<A, F, T>(A, F, core::marker::PhantomData<T>);

#[inline(always)]
pub(super) fn cells<T: Copy, D>(acc: impl Fragment<T>, convert: impl Copy + Fn(T, usize) -> D) -> impl Fragment<D> {
    Cells(acc, convert, core::marker::PhantomData)
}

impl<T: Copy, A: Fragment<T>, D, F: Copy + Fn(T, usize) -> D> Fragment<D> for Cells<A, F, T> {
    const CELLS: usize = A::CELLS;

    #[inline(always)]
    fn get(&self, cell: usize) -> D {
        (self.1)(self.0.get(cell), cell)
    }
}
