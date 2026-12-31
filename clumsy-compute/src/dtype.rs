//! Scalar identity shared by tensor storage and device-compatible arithmetic.
//!
//! No allocation, backend, kernel registration, or arithmetic policy is implied.
//! Format identity does not imply an execution kernel or a block scale scheme.

use crate::{
    BF16,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
    U24,
};
use core::num::NonZeroU32;
mod big_decimal;
mod big_integer;
mod complex;
mod decimal_text;
mod float_expansion;
pub use big_decimal::{
    BernoulliCoefficients,
    BigDecimal,
    DecimalCastError,
    DecimalCoefficientScratch,
    DecimalElementary,
    DecimalError,
    DecimalScale,
    DecimalScratch,
    DecimalSpecialFunctions,
    MathContext,
    RegisteredDecimal,
    RoundingMode,
};
pub use big_integer::{
    BigInteger,
    UBigInteger,
};
pub use complex::Complex;
pub use decimal_text::ParseDecimalError;
pub use float_expansion::{
    ExpansionBase,
    FloatExpansion,
    FloatExpansion32,
    FloatExpansion64,
    ParseFloatExpansionError,
};
#[cfg(feature = "serde")]
mod literal;
#[cfg(feature = "serde")]
pub use literal::{
    Literal,
    LiteralError,
    LiteralValue,
    LiteralVisitor,
};

mod sealed {
    pub trait Scalar {}
}

/// The stored format of one scalar value, independently of its execution device.
/// This tag does not specify working precision, accumulation, or conversions.
/// A decimal descriptor does not imply Tensor registration or a native export;
/// Compute's decimal arithmetic itself has no feature gate.
/// Limb counts are nonzero by construction, including when deserialized.
/// Discriminants are not a checkpoint or external kernel-ABI encoding.
/// Downstream consumers must handle unsupported formats explicitly.
///
/// With `serde`, native formats are lowercase strings such as `"u8"`.
/// Parameterized formats use `{"kind":"float_expansion64","meta":{"limbs":4}}`.
/// Serialization emits `kind` first. Deserialization requires a self-describing
/// format and, without `alloc`, requires `kind` before `meta`. With `alloc`
/// (also enabled by `std`), metadata-first input is buffered until its kind is known.
///
/// ```compile_fail,E0004
/// use clumsy_compute::DType;
/// fn closed_match(dtype: DType) {
///     match dtype {
///         DType::U8 | DType::I8 | DType::U16 | DType::I16 | DType::U24 |
///         DType::U32 | DType::I32 | DType::U64 | DType::I64 |
///         DType::F32 | DType::F64 | DType::C64 | DType::C128 | DType::F16 | DType::BF16 |
///         DType::F8E4M3FN | DType::F8E5M2 | DType::F8E8M0FNU |
///         DType::F4E2M1FN | DType::FloatExpansion32 { .. } | DType::FloatExpansion64 { .. } |
///         DType::BigInteger { .. } | DType::UBigInteger { .. } | DType::BigDecimal { .. } |
///         DType::ComplexDecimal { .. } => (),
///     }
/// }
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "serde", derive(crate::ClumsyDtype))]
#[non_exhaustive]
pub enum DType {
    U8,
    I8,
    U16,
    I16,
    U24,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
    /// One complex scalar, stored as real then imaginary F32.
    C64,
    /// One complex scalar, stored as real then imaginary F64.
    C128,
    F16,
    BF16,
    #[cfg_attr(feature = "serde", clumsy_dtype(rename = "f8_e4m3fn"))]
    F8E4M3FN,
    #[cfg_attr(feature = "serde", clumsy_dtype(rename = "f8_e5m2"))]
    F8E5M2,
    #[cfg_attr(feature = "serde", clumsy_dtype(rename = "f8_e8m0fnu"))]
    F8E8M0FNU,
    #[cfg_attr(feature = "serde", clumsy_dtype(rename = "f4_e2m1fn_padded"))]
    F4E2M1FN,
    /// One logical real scalar stored as `limbs` F32 components.
    /// The limb count must be nonzero for storage; kernel support is separate.
    FloatExpansion32 {
        limbs: NonZeroU32,
    },
    /// One logical real scalar stored as `limbs` F64 components.
    /// The limb count must be nonzero for storage; kernel support is separate.
    FloatExpansion64 {
        limbs: NonZeroU32,
    },
    /// Fixed-width signed two's-complement integer in least-significant-first U32 limbs.
    /// The limb count must be nonzero for storage; kernel support is separate.
    BigInteger {
        limbs: NonZeroU32,
    },
    /// Fixed-width unsigned integer in least-significant-first U32 limbs.
    /// The limb count must be nonzero for storage; kernel support is separate.
    UBigInteger {
        limbs: NonZeroU32,
    },
    /// Signed U32-limb coefficient followed by one I32 decimal scale.
    /// The coefficient limb count must be nonzero; kernel support is separate.
    BigDecimal {
        limbs: NonZeroU32,
    },
    /// Real then imaginary BigDecimal, each with its own I32 scale.
    ComplexDecimal {
        /// Coefficient words **per component**, not per complex scalar.
        limbs: NonZeroU32,
    },
}

/// A recognized scalar representation, independent of any storage container.
///
/// Operations and conversions are separate capabilities: scalar identity alone
/// does not promise addition, a derivative, or a particular working precision.
/// It also does not authorize uninitialized reads or arbitrary byte casts.
///
/// ```
/// use clumsy_compute::{DType, Scalar};
/// fn dtype_of<T: Scalar>(_: T) -> DType { T::DTYPE }
/// assert_eq!(dtype_of(3.0f32), DType::F32);
/// assert_eq!(DType::F32.size_in_bytes(), 4);
/// assert_eq!(DType::F4E2M1FN.size_in_bytes(), 1);
/// assert_eq!(DType::F4E2M1FN.storage_bytes(3), Some(3));
/// ```
///
/// ```compile_fail
/// use clumsy_compute::Scalar;
/// fn require_scalar<T: Scalar>() {}
/// require_scalar::<&'static u32>(); // Copy alone is not scalar membership.
/// ```
pub trait Scalar: sealed::Scalar + Copy + 'static {
    const DTYPE: DType;
}

/// Exact arithmetic identities, independent of a floating-point bit layout.
pub trait ArithmeticIdentity: Scalar {
    const ZERO: Self;
    const ONE: Self;
}
impl<T: Scalar + crate::FloatConstants> ArithmeticIdentity for T {
    const ZERO: Self = <T as crate::FloatConstants>::ZERO;
    const ONE: Self = <T as crate::FloatConstants>::ONE;
}

/// Optional scalar identity for an arbitrary storage element type. Memory
/// handles can contain arrays, packed packets, or user-defined structs, so a
/// `Scalar` bound on every memory handle would reject valid storage types.
/// Native registrations live in `native_scalars!`; array-backed scalar types
/// register at their owners. Never infer a dtype from size or alignment.
pub(crate) trait OptionalDType {
    fn dtype() -> Option<DType>;
}
impl<T> OptionalDType for T {
    #[inline(always)]
    default fn dtype() -> Option<DType> {
        None
    }
}

macro_rules! native_scalars {
    ($($ty:ty => $variant:ident),+ $(,)?) => {
        $(impl sealed::Scalar for $ty {}
        impl Scalar for $ty {
            const DTYPE: DType = DType::$variant;
        })+
        $(impl OptionalDType for $ty {
            #[inline(always)]
            fn dtype() -> Option<DType> { Some(<$ty as Scalar>::DTYPE) }
        })+
        $(#[cfg(feature = "serde")]
        impl LiteralValue for $ty {
            fn literal(self) -> Literal {
                let bits = <$ty as crate::ScalarBits>::to_bits(self) as u64;
                let width = Self::DTYPE.bit_width();
                Literal { dtype: Self::DTYPE, bits: if width == 64 { bits } else { bits & ((1u64 << width)-1) } }
            }
            fn from_literal_bits(bits: u64) -> Self { <$ty as crate::ScalarBits>::from_bits(bits as <$ty as crate::ScalarBits>::Bits) }
        }
        #[cfg(feature = "serde")]
        impl From<$ty> for Literal { fn from(value: $ty) -> Self { value.literal() } })+
        #[cfg(feature = "serde")]
        impl Literal {
            pub fn visit<V: LiteralVisitor>(self, visitor: V) -> Result<V::Output, LiteralError> {
                self.validate()?;
                match self.dtype {
                    $(DType::$variant => Ok(visitor.visit(<$ty as LiteralValue>::from_literal_bits(self.bits))),)+
                    DType::FloatExpansion32 { .. } | DType::FloatExpansion64 { .. } | DType::BigInteger { .. } | DType::UBigInteger { .. } |
                    DType::BigDecimal { .. } | DType::ComplexDecimal { .. } | DType::C64 | DType::C128 => Err(LiteralError::DType),
                }
            }
        }
    };
}

native_scalars!(u8 => U8, i8 => I8, u16 => U16, i16 => I16, U24 => U24, u32 => U32,
    i32 => I32, u64 => U64, i64 => I64, f32 => F32, f64 => F64,
    F16 => F16, BF16 => BF16, F8E4M3FN => F8E4M3FN, F8E5M2 => F8E5M2,
    F8E8M0FNU => F8E8M0FNU, F4E2M1FN => F4E2M1FN);

impl DType {
    /// A 128-bit stored decimal: 96-bit signed coefficient plus I32 scale.
    /// The default context uses 28 significant digits with half-even rounding.
    pub const DECIMAL128: Self = Self::BigDecimal {
        limbs: NonZeroU32::new(3).unwrap(),
    };

    /// A 512-bit stored decimal: 480-bit signed coefficient plus I32 scale.
    /// The default context uses 144 significant digits with half-even rounding.
    pub const DECIMAL512: Self = Self::BigDecimal {
        limbs: NonZeroU32::new(15).unwrap(),
    };

    /// Two Decimal128 components (32 bytes total).
    pub const CDECIMAL128: Self = Self::ComplexDecimal {
        limbs: NonZeroU32::new(3).unwrap(),
    };
    /// Two Decimal512 components (128 bytes total).
    pub const CDECIMAL512: Self = Self::ComplexDecimal {
        limbs: NonZeroU32::new(15).unwrap(),
    };

    /// Storage type of each part of an interleaved complex value.
    pub const fn complex_component(self) -> Option<Self> {
        match self {
            Self::C64 => Some(Self::F32),
            Self::C128 => Some(Self::F64),
            Self::ComplexDecimal { limbs } => Some(Self::BigDecimal { limbs }),
            _ => None,
        }
    }

    /// Number of format families (enum variants), not parameter combinations.
    /// <https://doc.rust-lang.org/core/mem/fn.variant_count.html>
    pub const COUNT: usize = core::mem::variant_count::<Self>();
    /// One representative per format family, using its minimum supported parameters.
    /// This is not every possible descriptor or a promise of operation/backend support.
    /// Catalog positions are not discriminants, checkpoint encodings or kernel ABI IDs.
    pub const ALL: [Self; Self::COUNT] = [
        Self::U8,
        Self::I8,
        Self::U16,
        Self::I16,
        Self::U24,
        Self::U32,
        Self::I32,
        Self::U64,
        Self::I64,
        Self::F32,
        Self::F64,
        Self::C64,
        Self::C128,
        Self::F16,
        Self::BF16,
        Self::F8E4M3FN,
        Self::F8E5M2,
        Self::F8E8M0FNU,
        Self::F4E2M1FN,
        Self::FloatExpansion32 { limbs: NonZeroU32::MIN },
        Self::FloatExpansion64 { limbs: NonZeroU32::MIN },
        Self::BigInteger { limbs: NonZeroU32::MIN },
        Self::UBigInteger { limbs: NonZeroU32::MIN },
        Self::BigDecimal { limbs: NonZeroU32::MIN },
        Self::ComplexDecimal { limbs: NonZeroU32::MIN },
    ];

    /// Meaningful encoding bits, distinct from the byte-sized scalar container.
    /// Composite widths count all component bits, including decimal scale, not arithmetic precision.
    #[inline]
    pub const fn bit_width(self) -> u64 {
        match self {
            Self::F4E2M1FN => 4,
            Self::U8 | Self::I8 | Self::F8E4M3FN | Self::F8E5M2 | Self::F8E8M0FNU => 8,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 16,
            Self::U24 => 24,
            Self::U32 | Self::I32 | Self::F32 => 32,
            Self::U64 | Self::I64 | Self::F64 | Self::C64 => 64,
            Self::C128 => 128,
            Self::FloatExpansion32 { limbs } => 32 * limbs.get() as u64,
            Self::FloatExpansion64 { limbs } => 64 * limbs.get() as u64,
            Self::BigInteger { limbs } | Self::UBigInteger { limbs } => 32 * limbs.get() as u64,
            Self::BigDecimal { limbs } => 32 * (limbs.get() as u64 + 1),
            Self::ComplexDecimal { limbs } => 64 * (limbs.get() as u64 + 1),
        }
    }
    /// Physical bytes occupied by ONE scalar. FP4 is padded to one byte.
    /// Panics for an element size that cannot fit usize.
    /// Use `storage_bytes` when accepting runtime descriptors.
    #[inline]
    pub const fn size_in_bytes(self) -> usize {
        self.storage_bytes(1).expect("dtype size must fit usize")
    }
    /// Byte-addressable scalar storage, excluding strides and allocation offsets.
    /// None means the element size or total byte extent cannot fit usize.
    /// Packed formats are not selected implicitly.
    #[inline]
    pub const fn storage_bytes(self, elements: usize) -> Option<usize> {
        let bytes = self.bit_width().div_ceil(8);
        if bytes > usize::MAX as u64 {
            return None;
        }
        elements.checked_mul(bytes as usize)
    }
}
