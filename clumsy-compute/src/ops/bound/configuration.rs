//! Scalar-family reconstruction selects a valid RHS type without selecting a base.
use super::{
    UAdd,
    UDiv,
    UMul,
    UPowf,
    USub,
};
use crate::ops::{
    Elu,
    OperationConfig,
    OperationConfigVisitor,
    ScalarConfig,
    ScalarConfigFamily,
};
use crate::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
    LiteralError,
    Scalar,
};

// Serialized families are closed catalogues. Each arm must compile as a valid
// concrete operation; a dtype-only admission check cannot construct an invalid one.
macro_rules! family {
    ($name:ident; $($ty:ty),+; $unsupported:pat) => {
        impl ScalarConfigFamily for $name<f32> {
            fn from_scalar_config<V: OperationConfigVisitor>(config: ScalarConfig, visitor: V) -> Result<V::Output, LiteralError> {
                config.value.validate()?;
                match config.value.dtype {
                    $(<$ty as Scalar>::DTYPE => Ok(visitor.visit(<$name<$ty> as OperationConfig>::from_config(config)?)),)+
                    $unsupported => Err(LiteralError::DType),
                }
            }
        }
    };
}
macro_rules! arithmetic_families {
    ($($name:ident),+ $(,)?) => {$(
        family!($name; u8,i8,u16,i16,u32,i32,u64,i64,f32,f64,F16,BF16,F8E4M3FN,F8E5M2;
            crate::DType::C64|crate::DType::C128|crate::DType::ComplexDecimal{..}|crate::DType::U24|crate::DType::F8E8M0FNU|crate::DType::F4E2M1FN|crate::DType::FloatExpansion32{..}|crate::DType::FloatExpansion64{..}|crate::DType::BigInteger{..}|crate::DType::UBigInteger{..}|crate::DType::BigDecimal{..});
    )+};
}
arithmetic_families!(UAdd, USub, UMul, UDiv);
family!(UPowf; f32,f64; _);
family!(Elu; f32,f64; _);
