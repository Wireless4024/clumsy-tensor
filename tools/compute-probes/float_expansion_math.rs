//! Emit exact component encodings for tests/float_expansion_mpfr.py.
//! Run: cargo run -p clumsy-compute --example float_expansion_math --release
//! Pipe stdout into python3 clumsy-compute/tests/float_expansion_mpfr.py.
use clumsy_compute::{
    ExpansionBase,
    FloatExpansion,
};

trait ProbeBase: ExpansionBase {
    const WIDTH: usize;
    fn component64(x: f64) -> Self;
    fn word(self) -> String;
}
impl ProbeBase for f32 {
    const WIDTH: usize = 32;
    fn component64(x: f64) -> Self {
        x as f32
    }
    fn word(self) -> String {
        format!("{:08x}", self.to_bits())
    }
}
impl ProbeBase for f64 {
    const WIDTH: usize = 64;
    fn component64(x: f64) -> Self {
        x
    }
    fn word(self) -> String {
        format!("{:016x}", self.to_bits())
    }
}
fn words<T: ProbeBase, const N: usize>(x: FloatExpansion<T, N>) -> String {
    x.limbs.iter().map(|x| x.word()).collect::<Vec<_>>().join(",")
}
fn emit<T: ProbeBase, const N: usize>(
    name: &str,
    x: FloatExpansion<T, N>,
    y: FloatExpansion<T, N>,
    z: FloatExpansion<T, N>,
) {
    println!(
        "{}\t{N}\t{name}\t{}\t{}\t{}\t\t",
        T::WIDTH,
        words(x),
        words(y),
        words(z)
    );
}
fn probe<T: ProbeBase, const N: usize>() {
    type E<T, const N: usize> = FloatExpansion<T, N>;
    let from = |x| E::<T, N>::from(T::component64(x));
    let zero = from(0.0);
    let one = from(1.0);
    for (name, value) in [("pi", E::pi()), ("ln2", E::ln_2()), ("ln10", E::ln_10()), ("e", E::e())] {
        emit(name, zero, zero, value);
    }
    for base in [-0.5, -0.125, 0.0, 0.125, 0.5, 1.0, 2.0, 7.0] {
        let x = if base == 0.0 {
            zero
        } else {
            from(base) + from(base).ldexp(if T::WIDTH == 32 { -27 } else { -58 })
        };
        for (name, value) in [
            ("exp", x.exp()),
            ("expm1", x.expm1()),
            ("exp2", x.exp2()),
            ("sin", x.sin()),
            ("cos", x.cos()),
            ("tan", x.tan()),
            ("atan", x.atan()),
            ("sinh", x.sinh()),
            ("cosh", x.cosh()),
            ("tanh", x.tanh()),
            ("asinh", x.asinh()),
            ("cbrt", x.cbrt()),
        ] {
            emit(name, x, zero, value);
        }
        if x > zero {
            for (name, value) in [
                ("sqrt", x.sqrt()),
                ("rsqrt", x.rsqrt()),
                ("log", x.ln()),
                ("log2", x.log2()),
                ("log10", x.log10()),
            ] {
                emit(name, x, zero, value);
            }
            emit("nroot", x, from(17.0), x.nroot(17));
            emit("pow", x, from(0.375), x.powf(from(0.375)));
        }
        if x >= one {
            emit("acosh", x, zero, x.acosh());
        }
        if x > -one {
            emit("log1p", x, zero, x.log1p());
        }
        if x.abs() < one {
            for (name, value) in [("asin", x.asin()), ("acos", x.acos()), ("atanh", x.atanh())] {
                emit(name, x, zero, value);
            }
        }
        emit("hypot", x, from(0.375), x.hypot(from(0.375)));
        emit("atan2", x, from(-0.375), x.atan2(from(-0.375)));
    }
    let max_exp = if T::WIDTH == 32 { 127 } else { 1023 };
    let min_exp = if T::WIDTH == 32 { -149 } else { -1074 };
    for exponent in [min_exp, min_exp + 12, -60, 60, max_exp - 3, max_exp] {
        let x = one.ldexp(exponent) + one.ldexp(exponent - if T::WIDTH == 32 { 29 } else { 59 });
        for (name, value) in [
            ("sqrt", x.sqrt()),
            ("rsqrt", x.rsqrt()),
            ("log", x.ln()),
            ("sin", x.sin()),
            ("cos", x.cos()),
            ("atan", x.atan()),
            ("asinh", x.asinh()),
        ] {
            emit(name, x, zero, value);
        }
        if exponent < 0 {
            emit("log1p", x, zero, x.log1p());
            emit("expm1", x, zero, x.expm1());
        }
    }
    for x in [E::frac_pi_2(), E::pi(), E::pi().ldexp(40)] {
        emit("sin", x, zero, x.sin());
        emit("cos", x, zero, x.cos());
    }
    for x in [one, -one] {
        emit("asin", x, zero, x.asin());
        emit("acos", x, zero, x.acos());
    }
    for x in [
        one + one.ldexp(-if T::WIDTH == 32 { 40 } else { 100 }),
        one - one.ldexp(-if T::WIDTH == 32 { 40 } else { 100 }),
        from(2.0),
        from(-8.0),
    ] {
        emit("nroot_max", x, zero, x.nroot(u32::MAX));
        if x > zero {
            emit("log", x, zero, x.ln());
        }
        if x.abs() < one {
            emit("asin", x, zero, x.asin());
            emit("acos", x, zero, x.acos());
            emit("atanh", x, zero, x.atanh());
        }
    }
    let max_log = (max_exp + 1) as f64 * std::f64::consts::LN_2;
    for x in [
        from(max_log - 0.01),
        from(-max_log),
        from(min_exp as f64 * std::f64::consts::LN_2),
    ] {
        emit("exp", x, zero, x.exp());
        emit("expm1", x, zero, x.expm1());
    }
    for x in [from(max_log + std::f64::consts::LN_2 - 0.01), from(-0.75), from(0.75)] {
        emit("sinh", x, zero, x.sinh());
        emit("cosh", x, zero, x.cosh());
        emit("sin", x, zero, x.sin());
        emit("cos", x, zero, x.cos());
    }
    // Largest native inputs below log(MAX) / log(2*MAX), plus predecessors.
    // These expose a truncated-ln2 overflow cutoff even with a single limb.
    for below in 0..2 {
        let (edge, hyper) = if T::WIDTH == 32 {
            (
                f32::from_bits(0x42b17217 - below) as f64,
                f32::from_bits(0x42b2d4fc - below) as f64,
            )
        } else {
            (
                f64::from_bits(0x40862e42fefa39ef - below as u64),
                f64::from_bits(0x408633ce8fb9f87d - below as u64),
            )
        };
        let x = from(edge);
        emit("exp", x, zero, x.exp());
        emit("expm1", x, zero, x.expm1());
        for x in [from(hyper), from(-hyper)] {
            emit("sinh", x, zero, x.sinh());
            emit("cosh", x, zero, x.cosh());
        }
    }
    for x in [one.ldexp(max_exp), one.ldexp(min_exp)] {
        emit("hypot", x, x, x.hypot(x));
        emit("atan2", x, -x, x.atan2(-x));
        emit("asinh", x, zero, x.asinh());
        if x >= one {
            emit("acosh", x, zero, x.acosh());
        }
    }
    let mut state = 0x9e3779b97f4a7c15u64;
    for _ in 0..16 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let bound = if T::WIDTH == 32 { 120 } else { 1000 };
        let exponent = (state % (2 * bound) as u64) as i32 - bound;
        let x = from(1.0 + (state >> 32) as f64 / u32::MAX as f64).ldexp(exponent);
        let x = x - one.ldexp(exponent - if T::WIDTH == 32 { 40 } else { 100 });
        let x = if state & 1 != 0 { -x } else { x };
        emit("sin", x, zero, x.sin());
        emit("cos", x, zero, x.cos());
        emit("atan", x, zero, x.atan());
    }
    for text in [
        "0.1",
        "-0.99999999999999999999999999999999",
        "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679",
        "123456789.987654321",
        "1e-45",
        "1.17549435082228750796873653722224568e-38",
    ] {
        let value = text.parse::<E<T, N>>().unwrap();
        println!(
            "{}\t{N}\tparse\t{}\t{}\t{}\t{text}\t",
            T::WIDTH,
            words(zero),
            words(zero),
            words(value)
        );
    }
    for x in [
        E::pi(),
        E::e(),
        from(9.5),
        from(-2.5),
        one.ldexp(max_exp),
        one.ldexp(min_exp),
    ] {
        for digits in [0, 40, 1100] {
            let text = format!("{x:.digits$e}");
            println!(
                "{}\t{N}\tformat\t{}\t{}\t{}\t{text}\t{digits}",
                T::WIDTH,
                words(x),
                words(zero),
                words(zero)
            );
        }
    }
}
fn main() {
    println!("base\tlimbs\top\tx\ty\tresult\tdecimal\tdigits");
    probe::<f32, 1>();
    probe::<f32, 2>();
    probe::<f32, 4>();
    probe::<f32, 8>();
    probe::<f64, 1>();
    probe::<f64, 2>();
    probe::<f64, 4>();
    probe::<f64, 8>();
    probe::<f64, 17>();
    probe::<f64, 24>();
}
