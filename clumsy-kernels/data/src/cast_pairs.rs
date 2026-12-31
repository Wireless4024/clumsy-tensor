//! Conversion coverage, shared by exports and typed callers.
/// Invoke one consumer with `source_symbol: Type => [destination_symbol: Type, ...];` rows.
/// The product excludes identity pairs. E8M0 accepts F32/F64/F16/BF16 and converts
/// only to F32/F64; expansion and decimal conversions have separate tables.
#[macro_export]
macro_rules! cast_pairs {
    ($consumer:ident) => {
        $crate::cast_pairs! { @rows $consumer [] [];
            u8: u8 => [];
            i8: i8 => [];
            u16: u16 => [];
            i16: i16 => [];
            u32: u32 => [];
            i32: i32 => [];
            u64: u64 => [];
            i64: i64 => [];
            f32: f32 => [f8e8m0fnu: ::clumsy_compute::F8E8M0FNU,];
            f64: f64 => [f8e8m0fnu: ::clumsy_compute::F8E8M0FNU,];
            f16: ::clumsy_compute::F16 => [f8e8m0fnu: ::clumsy_compute::F8E8M0FNU,];
            bf16: ::clumsy_compute::BF16 => [f8e8m0fnu: ::clumsy_compute::F8E8M0FNU,];
            f8e4m3fn: ::clumsy_compute::F8E4M3FN => [];
            f8e5m2: ::clumsy_compute::F8E5M2 => [];
            f4e2m1fn: ::clumsy_compute::F4E2M1FN => [];
        }
    };
    // Each row receives the prefix and suffix of the product, omitting itself.
    // Accumulate complete rows so expression consumers receive one invocation.
    (@rows $consumer:ident [$($rows:tt)*] [$($prefix:tt)*];
        $s:ident: $S:ty => [$($extra:tt)*];
        $($d:ident: $D:ty => [$($tail_extra:tt)*];)*
    ) => {
        $crate::cast_pairs! { @rows $consumer
            [$($rows)* $s: $S => [$($prefix)* $($d: $D,)* $($extra)*];]
            [$($prefix)* $s: $S,];
            $($d: $D => [$($tail_extra)*];)*
        }
    };
    (@rows $consumer:ident [$($rows:tt)*] [$($prefix:tt)*];) => {
        $consumer! {
            $($rows)*
            f8e8m0fnu: ::clumsy_compute::F8E8M0FNU => [f32: f32, f64: f64];
        }
    };
}

/// CPU decimal pairs grouped by whether the cast needs a status byte.
#[cfg(all(feature = "bigdecimal", clumsy_host))]
#[macro_export]
macro_rules! decimal_cast_pairs {
    ($consumer:ident) => {
        $crate::decimal_cast_pairs! { @rows $consumer;
            ::clumsy_compute::Complex<::clumsy_compute::BigDecimal<3>>,
            ::clumsy_compute::Complex<::clumsy_compute::BigDecimal<15>>;
            u8, i8, u16, i16, u32, i32, u64, i64
        }
    };
    (@rows $consumer:ident; $short:ty, $wide:ty; $($int:ident),+) => {
        $consumer! {
            direct {
                $($int: $int => [decimal128: ::clumsy_compute::BigDecimal<3>, decimal512: ::clumsy_compute::BigDecimal<15>];)+
                decimal128: ::clumsy_compute::BigDecimal<3> => [f32: f32, f64: f64, decimal512: ::clumsy_compute::BigDecimal<15>];
                decimal512: ::clumsy_compute::BigDecimal<15> => [f32: f32, f64: f64];
                cdecimal128: $short => [c64: ::clumsy_compute::Complex<f32>, c128: ::clumsy_compute::Complex<f64>, cdecimal512: $wide];
                cdecimal512: $wide => [c64: ::clumsy_compute::Complex<f32>, c128: ::clumsy_compute::Complex<f64>];
            }
            checked {
                f32: f32 => [decimal128: ::clumsy_compute::BigDecimal<3>, decimal512: ::clumsy_compute::BigDecimal<15>];
                f64: f64 => [decimal128: ::clumsy_compute::BigDecimal<3>, decimal512: ::clumsy_compute::BigDecimal<15>];
                decimal128: ::clumsy_compute::BigDecimal<3> => [$($int: $int),+];
                decimal512: ::clumsy_compute::BigDecimal<15> => [$($int: $int,)+ decimal128: ::clumsy_compute::BigDecimal<3>];
                c64: ::clumsy_compute::Complex<f32> => [cdecimal128: $short, cdecimal512: $wide];
                c128: ::clumsy_compute::Complex<f64> => [cdecimal128: $short, cdecimal512: $wide];
                cdecimal512: $wide => [cdecimal128: $short];
            }
        }
    };
}
