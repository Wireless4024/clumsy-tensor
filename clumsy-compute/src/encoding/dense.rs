//! Dense value path: no external parameter/scratch allocation.
/// Dense block value operations. Buffer and counts refer to STORED values.
///
/// map/map2 invoke their closure once per stored value, in order. A closure over
/// F16x2 receives four pairs in a Simd128, not eight individual half values.
/// Operators forward to the corresponding stored-element trait, when implemented
/// with Output = T. No numerical, overflow, or narrow/packed policy is invented.
/// External memory access belongs to `Memory<T>`; this trait describes values only.
///
/// ```
/// use clumsy_compute::{Simd128, DenseBlock, F16, F16x2, Cast, F8E4M3FNx2};
/// let pair = F16x2::from_lanes([F16::ONE, F16::from_f32(2.0)]);
/// let packet = Simd128::<F16x2>::splat(pair);
/// assert_eq!(Simd128::<F16x2>::VALUES, 4);
/// assert_eq!(Simd128::<F16x2>::LOGICAL_ELEMENTS, 8);
/// let result = packet.map(|p| p.conv::<F8E4M3FNx2>().conv::<F16x2>());
/// assert_eq!(result.into_buffer().map(F16x2::to_bits), [0x4000_3c00; 4]);
/// fn twice<V: DenseBlock<Element = f32>>(x: V) -> V { x.map(|v| v + v) }
/// assert_eq!(twice(Simd128::splat(2.0f32)).into_buffer(), [4.0; 4]);
/// ```
/// ```
/// use clumsy_compute::Simd128;
/// let values = Simd128::<u32>::from_buffer([1, 2, 3, 4]);
/// let shifts = Simd128::<u32>::from_buffer([0, 1, 2, 3]);
/// assert_eq!((values << shifts).into_buffer(), [1, 4, 12, 32]);
/// assert_eq!((values + values).into_buffer(), [2, 4, 6, 8]);
/// ```
/// ```compile_fail
/// use clumsy_compute::Simd128;
/// let _ = -Simd128::<u32>::splat(1); // Unsigned elements do not implement Neg.
/// ```
/// ```compile_fail
/// use clumsy_compute::Simd128;
/// let _ = Simd128::<u32>::splat(1) + Simd128::<u16>::splat(1);
/// // Forwarding does not invent mixed-element promotion.
/// ```
pub trait DenseBlock: super::Block + Copy + Sized {
    type Element: Copy;
    type Buffer: Copy + AsRef<[Self::Element]> + AsMut<[Self::Element]>;
    const BYTES: usize;
    const VALUES: usize;
    const LOGICAL_ELEMENTS: usize;

    fn from_buffer(values: Self::Buffer) -> Self;
    fn into_buffer(self) -> Self::Buffer;
    fn splat(value: Self::Element) -> Self;

    #[inline(always)]
    fn map(self, mut operation: impl FnMut(Self::Element) -> Self::Element) -> Self {
        let mut values = self.into_buffer();
        for value in values.as_mut() {
            *value = operation(*value);
        }
        Self::from_buffer(values)
    }
    #[inline(always)]
    fn map2(self, rhs: Self, mut operation: impl FnMut(Self::Element, Self::Element) -> Self::Element) -> Self {
        let mut lhs = self.into_buffer();
        let rhs = rhs.into_buffer();
        for (a, b) in lhs.as_mut().iter_mut().zip(rhs.as_ref()) {
            *a = operation(*a, *b);
        }
        Self::from_buffer(lhs)
    }
}

use super::{
    BlockError,
    Decode,
    Encode,
};
use crate::{
    VectorElement,
    memory::{
        Memory,
        MemoryValue,
        ReadWrite,
        Writable,
    },
};
macro_rules! codecs {
    ($packet:ident,$bytes:literal) => {
        impl<T: VectorElement<$bytes> + MemoryValue> Decode<T> for crate::$packet<T> {
            const ITEMS: usize = <T as VectorElement<$bytes>>::VALUES;
            #[inline(always)]
            unsafe fn prepare_group(_: &impl Memory<Self>, _: &impl Memory<()>, _: usize) {}
            #[inline(always)]
            unsafe fn read_memory(source: &impl Memory<Self>, _: &impl Memory<()>, _: &(), index: usize) -> T {
                unsafe { source.cast::<T>().get(index) }
            }
        }
        impl<T: VectorElement<$bytes> + MemoryValue> Encode<T> for crate::$packet<T> {
            type Scratch = ();
            #[inline(always)]
            unsafe fn encode_into(
                _: &impl Memory<()>,
                input: &impl Memory<T>,
                output: &impl Memory<Self, Access: Writable>,
            ) -> Result<(), BlockError> {
                let values = <T as VectorElement<$bytes>>::gather(
                    #[inline(always)]
                    |i| unsafe { input.get(i) },
                );
                unsafe {
                    output.store(Self::from_buffer(values));
                }
                Ok(())
            }
            #[inline(always)]
            unsafe fn map_memory(
                source: &impl Memory<Self>,
                _: &impl Memory<()>,
                _: &impl Memory<(), Access = ReadWrite>,
                output: &impl Memory<Self, Access: Writable>,
                operation: impl FnMut(T) -> T,
            ) -> Result<(), BlockError> {
                let value: Self = unsafe { source.load() };
                unsafe {
                    output.store(value.map(operation));
                }
                Ok(())
            }
        }
        // The explicit scalar view flattens concatenated half pairs. Ordinary .map
        // still visits stored pairs; selecting Decode<F16> requests scalar lanes.
        impl Decode<crate::F16> for crate::$packet<crate::F16x2> {
            const ITEMS: usize = $bytes / 2;
            #[inline(always)]
            unsafe fn prepare_group(_: &impl Memory<Self>, _: &impl Memory<()>, _: usize) {}
            #[inline(always)]
            unsafe fn read_memory(source: &impl Memory<Self>, _: &impl Memory<()>, _: &(), index: usize) -> crate::F16 {
                unsafe { source.cast::<crate::F16>().get(index) }
            }
        }
        impl Encode<crate::F16> for crate::$packet<crate::F16x2> {
            type Scratch = ();
            #[inline(always)]
            unsafe fn encode_into(
                _: &impl Memory<()>,
                input: &impl Memory<crate::F16>,
                output: &impl Memory<Self, Access: Writable>,
            ) -> Result<(), BlockError> {
                let values = <crate::F16 as VectorElement<$bytes>>::gather(
                    #[inline(always)]
                    |i| unsafe { input.get(i) },
                );
                let value = crate::$packet::<crate::F16>::from_buffer(values).reinterpret::<crate::F16x2>();
                unsafe {
                    output.store(value);
                }
                Ok(())
            }
            #[inline(always)]
            unsafe fn map_memory(
                source: &impl Memory<Self>,
                _: &impl Memory<()>,
                _: &impl Memory<(), Access = ReadWrite>,
                output: &impl Memory<Self, Access: Writable>,
                operation: impl FnMut(crate::F16) -> crate::F16,
            ) -> Result<(), BlockError> {
                let value: Self = unsafe { source.load() };
                let value = value
                    .reinterpret::<crate::F16>()
                    .map(operation)
                    .reinterpret::<crate::F16x2>();
                unsafe {
                    output.store(value);
                }
                Ok(())
            }
        }
    };
}
codecs!(Simd128, 16);
cfg_if::cfg_if! {if #[cfg(clumsy_wide_packets)] {
    codecs!(Simd256,32);codecs!(Simd512,64);
}}
