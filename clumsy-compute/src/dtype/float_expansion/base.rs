use super::constants::*;

// Sealed component capabilities. Native transcendental functions are used only
// as iteration seeds; all corrections stay in expansion arithmetic.
pub enum Constant {
    Pi,
    Ln2,
    Ln10,
    E,
}
pub trait Base: Copy + 'static {
    const MANTISSA: usize;
    const MIN_EXP: i32;
    const MAX_EXP: i32;
    fn component(value: f64) -> Self;
    fn native(self) -> f64;
    fn scale(self, exponent: i32) -> Self;
    fn constant(which: Constant) -> &'static [Self];
}
impl Base for f32 {
    const MANTISSA: usize = 24;
    const MIN_EXP: i32 = -149;
    const MAX_EXP: i32 = 127;
    fn component(value: f64) -> Self {
        value as f32
    }
    fn native(self) -> f64 {
        self as f64
    }
    fn scale(self, exponent: i32) -> Self {
        libm::scalbnf(self, exponent)
    }
    fn constant(which: Constant) -> &'static [Self] {
        match which {
            Constant::Pi => PI_32,
            Constant::Ln2 => LN_2_32,
            Constant::Ln10 => LN_10_32,
            Constant::E => E_32,
        }
    }
}
impl Base for f64 {
    const MANTISSA: usize = 53;
    const MIN_EXP: i32 = -1074;
    const MAX_EXP: i32 = 1023;
    fn component(value: f64) -> Self {
        value
    }
    fn native(self) -> f64 {
        self
    }
    fn scale(self, exponent: i32) -> Self {
        libm::scalbn(self, exponent)
    }
    fn constant(which: Constant) -> &'static [Self] {
        match which {
            Constant::Pi => PI_64,
            Constant::Ln2 => LN_2_64,
            Constant::Ln10 => LN_10_64,
            Constant::E => E_64,
        }
    }
}
