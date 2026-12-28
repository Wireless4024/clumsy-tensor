//! Per-tensor scaled FP8: one aligned 16-byte scale header, then FP8 bytes.
//! The payload is unchanged dense FP8 storage, one logical value per block.
//! Decode multiplies in F32 before rounding to the requested working dtype.
use super::{
    Block,
    BlockError,
    Decode,
    Encode,
    QuantizedBlock,
    QuantizedFormat,
};
use crate::memory::Global;
use crate::{
    BF16,
    Cast,
    F8E4M3FN,
    F8E5M2,
    F16,
    KernelStatus,
    memory::{
        Memory,
        MemoryValue,
        Writable,
    },
};

#[cfg(any(clumsy_spirv, test))]
mod shader;
#[cfg(clumsy_spirv)]
use shader::{
    decode_value,
    finite_input,
    scale_div,
};
#[cfg(not(clumsy_spirv))]
#[inline(always)]
fn finite_input(value: f32) -> bool {
    value.is_finite()
}
#[cfg(not(clumsy_spirv))]
#[inline(always)]
fn decode_value(value: f32, scale: f32) -> f32 {
    value * scale
}
#[cfg(not(clumsy_spirv))]
#[inline(always)]
fn scale_div(value: f32, divisor: f32) -> f32 {
    value / divisor
}

/// Fixed little-endian F32 decode scale and reserved bytes. Writers zero the
/// reserved bytes; readers ignore them. The payload begins on a 16-byte boundary.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct Fp8Header {
    pub scale: f32,
    pub reserved: [u8; 12],
}
unsafe impl MemoryValue for Fp8Header {}
impl Fp8Header {
    /// Fit a positive finite scale from an absolute maximum and the format's
    /// positive finite limit. Payload encoding still rejects nonfinite inputs.
    #[inline(always)]
    pub fn from_abs_max(peak: f32, maximum: f32) -> Self {
        // Nonfinite peaks use a valid provisional header; the checked payload
        // encoder reports the invalid source, including during graph replay.
        let scale = if peak.is_finite() && peak > 0. {
            // Positive floats sort by bits. A shader's floating max can flush
            // both a valid subnormal quotient and its lower bound to zero.
            f32::from_bits(scale_div(peak, maximum).to_bits().max(1))
        } else {
            1.
        };
        Self {
            scale,
            reserved: [0; 12],
        }
    }
}

/// FP8 payload geometry and the finite limit used by tensor-wide scale fitting.
pub trait ScaledFp8: QuantizedBlock<Parameter = Fp8Header> {
    const MAX: f32;
}

macro_rules! codec {
    ($name:ident,$fp8:ty,$ty:ty,$cast:expr) => {
        impl Decode<$ty> for $name {
            type Prepared = f32;
            const ITEMS: usize = 1;
            #[inline(always)]
            unsafe fn prepare_group(_: &impl Memory<Self>, parameters: &impl Memory<Fp8Header>, _: usize) -> f32 {
                unsafe { parameters.cast::<f32>().get(0) }
            }
            #[inline(always)]
            unsafe fn read_memory(
                source: &impl Memory<Self>,
                _: &impl Memory<Fp8Header>,
                scale: &Self::Prepared,
                _: usize,
            ) -> $ty {
                let value = unsafe { source.cast::<$fp8>().get(0) }.to_f32();
                ($cast)(decode_value(value, *scale))
            }
        }
        impl Encode<$ty> for $name {
            type Scratch = [$ty; 1];
            #[inline(always)]
            unsafe fn encode_into(
                parameters: &impl Memory<Fp8Header>,
                input: &impl Memory<$ty>,
                output: &impl Memory<Self, Access: Writable>,
            ) -> Result<(), BlockError> {
                // Let the two independent loads overlap. Test both on the
                // success path, but report a bad scale before a bad sample.
                let scale = unsafe { parameters.cast::<f32>().load::<f32>() };
                let value = unsafe { input.load::<$ty>() }.conv::<f32>();
                let bad_scale = !scale.is_finite() || scale <= 0.;
                if bad_scale | !finite_input(value) {
                    return Err(if bad_scale {
                        BlockError::Scale
                    } else {
                        BlockError::NonFinite
                    });
                }
                let code = <$fp8>::from_f32_saturating(scale_div(value, scale));
                unsafe {
                    output.cast::<$fp8>().store(code);
                }
                Ok(())
            }
        }
    };
}
macro_rules! block {
    ($name:ident,$fp8:ty,$max:literal) => {
        /// One FP8 payload value. The fixed header stores a positive finite F32
        /// decode multiplier. Import preserves all FP8 bits, including signed zero,
        /// NaNs and (for E5M2) infinities; encoding finite sources saturates overflow.
        #[derive(Clone, Copy, Debug, Default, PartialEq)]
        #[repr(transparent)]
        pub struct $name(pub $fp8);
        unsafe impl MemoryValue for $name {}
        impl Block for $name {
            type Parameter = Fp8Header;
            const HEADER_BYTES: usize = size_of::<Fp8Header>();
        }
        impl ScaledFp8 for $name {
            const MAX: f32 = $max;
        }
        impl QuantizedBlock for $name {
            const FORMAT: QuantizedFormat = QuantizedFormat::$name;
            fn validate_header(bytes: &[u8]) -> Result<(), BlockError> {
                if bytes.len() != Self::HEADER_BYTES {
                    return Err(BlockError::HeaderSize);
                }
                let scale = f32::from_le_bytes(bytes[..4].try_into().map_err(|_| BlockError::HeaderSize)?);
                if scale.is_finite() && scale > 0. {
                    Ok(())
                } else {
                    Err(BlockError::Scale)
                }
            }
            fn validate_payload(_: &[u8]) -> Result<(), BlockError> {
                Ok(())
            }
        }
        codec!($name, $fp8, f32, |x: f32| x);
        codec!($name, $fp8, F16, F16::from_f32);
        codec!($name, $fp8, BF16, BF16::from_f32);
    };
}
block!(ScaledF8E4M3FN, F8E4M3FN, 448.0);
block!(ScaledF8E5M2, F8E5M2, 57344.0);

/// Each reduction subgroup reads a bounded logical region; only these F32 maxima
/// are materialized before the final E4M3FN payload is written.
pub const FP8_TRANSCODE_CHUNK: usize = 256;

/// An E5M2 logical view. Payload and header remain anchored to the complete
/// allocation. Axes contains rank dimensions followed by rank element strides;
/// rank zero denotes a contiguous view, with origin still applied. All metadata
/// must fit the target address space.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct E5M2Source {
    pub payload: Global<F8E5M2>,
    pub scale: Global<f32>,
    pub axes: Global<u64>,
    pub len: u64,
    pub origin: u64,
    pub rank: u64,
}
impl E5M2Source {
    #[inline(always)]
    unsafe fn value(self, mut index: usize, scale: f32) -> f32 {
        let rank = self.rank as usize;
        let mut offset = self.origin as usize;
        if rank == 0 {
            offset += index;
        } else {
            for axis in (0..rank).rev() {
                let dim = unsafe { self.axes.get(axis) } as usize;
                // Nonempty strided views require positive dimensions. Carry
                // that raw-call contract into shader division legalization.
                #[cfg(clumsy_spirv)]
                unsafe {
                    core::hint::assert_unchecked(dim != 0)
                };
                offset += index % dim * unsafe { self.axes.get(rank + axis) } as usize;
                index /= dim;
            }
        }
        // The reconstruction dtype is deliberately F32. A working F16/BF16
        // preference must not round or overflow this conversion's source values.
        decode_value(unsafe { self.payload.get(offset) }.to_f32(), scale)
    }
}

/// # Safety
/// Source describes initialized, in-bounds values and a scale. Nonempty strided
/// views have positive dimensions. Output covers ceil(len/FP8_TRANSCODE_CHUNK)
/// disjoint F32s. Native launches contain complete compiled subgroups.
#[inline(always)]
pub unsafe fn e5m2_absmax(source: E5M2Source, output: &impl Memory<f32, Access: Writable>) {
    let chunks = (source.len as usize).div_ceil(FP8_TRANSCODE_CHUNK);
    unsafe {
        crate::row::each_row(chunks, FP8_TRANSCODE_CHUNK, || {
            let scale = source.scale.get(0);
            move |chunk, row| {
                let peak = row.reduce(
                    crate::row::Value::splat(()),
                    0f32,
                    #[inline(always)]
                    |col, _| {
                        let index = chunk * FP8_TRANSCODE_CHUNK + col;
                        if index < source.len as usize {
                            source.value(index, scale).abs()
                        } else {
                            0.
                        }
                    },
                    #[inline(always)]
                    |a, b| a.max(b),
                );
                peak.for_each(
                    #[inline(always)]
                    |lane, value| {
                        if lane == 0 {
                            output.set(chunk, value);
                        }
                    },
                );
            }
        });
    }
}

/// Convert the same F32 logical values used by e5m2_absmax, with the registered
/// finite-saturating E4M3FN rounding policy. The caller owns header preparation.
/// # Safety
/// Source satisfies e5m2_absmax. Parameters is one initialized Fp8Header; output
/// covers len disjoint payload values. Status is an initialized atomic U32 using
/// traversal::status_error's protocol. Output is unpublished on nonzero status.
#[inline(always)]
pub unsafe fn e5m2_to_e4(
    source: E5M2Source,
    parameters: &impl Memory<Fp8Header>,
    output: &impl Memory<ScaledF8E4M3FN, Access: Writable>,
    status: &impl Memory<u32, Access: Writable>,
) {
    let source_scale = unsafe { source.scale.get(0) };
    let scale = unsafe { parameters.cast::<f32>().get(0) };
    crate::raw_tensor::mapping::linear(
        source.len as usize,
        #[inline(always)]
        |index| {
            let value = unsafe { source.value(index, source_scale) };
            let error = if !source_scale.is_finite() || source_scale <= 0. || !scale.is_finite() || scale <= 0. {
                2
            } else if !finite_input(value) {
                1
            } else {
                0
            };
            let code = if error == 0 {
                F8E4M3FN::from_f32_saturating(scale_div(value, scale))
            } else {
                unsafe {
                    KernelStatus::from_raw(error).accumulate(status);
                }
                F8E4M3FN::from_bits(0)
            };
            unsafe {
                output.set(index, ScaledF8E4M3FN(code));
            }
        },
    );
}
mod grid;
pub use grid::encode_grid;
pub use grid::{
    BlockScaledF8E4M3FN,
    FP8_GRID_HEADER_BYTES,
    Fp8BlockHeader,
    Fp8BlockLayout,
    Fp8Grid,
};
