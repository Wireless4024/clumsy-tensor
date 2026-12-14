//! Compare portable conversions with a TSV emitted by tools/narrow-cuda-oracle.cpp.
//! Usage: cargo run -p clumsy-compute --release --example check_cuda_oracle -- FILE
//! CUDA headers are an external read-only oracle, never a runtime dependency.
use clumsy_compute::{
    BF16,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
};
use std::io::BufRead;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("expected oracle TSV path")?;
    let source = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut counts = [0usize; 3];
    for (line_number, line) in source.lines().enumerate() {
        let line = line?;
        let mut words = line.split_whitespace();
        let tag = words.next().ok_or("empty oracle row")?;
        let values: Vec<u64> = words.map(|s| u64::from_str_radix(s, 16)).collect::<Result<_, _>>()?;
        match tag {
            "D" => {
                if values.len() != 3 {
                    return Err("invalid decode row".into());
                }
                let actual = match values[0] {
                    0 => F16::from_bits(values[1] as u16).to_f32(),
                    1 => BF16::from_bits(values[1] as u16).to_f32(),
                    2 => F8E4M3FN::from_bits(values[1] as u8).to_f32(),
                    3 => F8E5M2::from_bits(values[1] as u8).to_f32(),
                    4 => F8E8M0FNU::from_bits(values[1] as u8).to_f32(),
                    _ => return Err("unknown oracle datatype".into()),
                };
                let expected = f32::from_bits(values[2] as u32);
                assert!(
                    if expected.is_nan() {
                        actual.is_nan()
                    } else {
                        actual.to_bits() == expected.to_bits()
                    },
                    "decode row {}: {values:x?}, got {:x}",
                    line_number + 1,
                    actual.to_bits()
                );
                counts[0] += 1;
            }
            "F" | "G" => {
                if values.len() != if tag == "F" { 9 } else { 8 } {
                    return Err("invalid encode row".into());
                }
                macro_rules! check {
                    ($ty:ty, $actual:expr, $i:literal) => {{
                        let actual = $actual;
                        let expected = <$ty>::from_bits(values[$i] as _);
                        assert!(
                            if expected.is_nan() {
                                actual.is_nan()
                            } else {
                                actual.to_bits() == expected.to_bits()
                            },
                            "{} row {} type {}: input {:x}, actual {:x}, expected {:x}",
                            tag,
                            line_number + 1,
                            stringify!($ty),
                            values[0],
                            actual.to_bits(),
                            expected.to_bits()
                        );
                    }};
                }
                let fp4;
                if tag == "F" {
                    let x = f32::from_bits(values[0] as u32);
                    check!(F16, F16::from_f32(x), 1);
                    check!(BF16, BF16::from_f32(x), 2);
                    check!(F8E4M3FN, F8E4M3FN::from_f32(x), 3);
                    check!(F8E4M3FN, F8E4M3FN::from_f32_saturating(x), 4);
                    check!(F8E5M2, F8E5M2::from_f32(x), 5);
                    check!(F8E5M2, F8E5M2::from_f32_saturating(x), 6);
                    fp4 = F4E2M1FN::from_f32(x);
                    let scale = F8E8M0FNU::from_f32_round_up(x)
                        .map(|v| u64::from(v.to_bits()))
                        .unwrap_or(256);
                    assert_eq!(scale, values[8], "scale row {}: {:x}", line_number + 1, values[0]);
                    counts[1] += 1;
                } else {
                    let x = f64::from_bits(values[0]);
                    check!(F16, F16::from_f64(x), 1);
                    check!(BF16, BF16::from_f64(x), 2);
                    check!(F8E4M3FN, F8E4M3FN::from_f64(x), 3);
                    check!(F8E4M3FN, F8E4M3FN::from_f64_saturating(x), 4);
                    check!(F8E5M2, F8E5M2::from_f64(x), 5);
                    check!(F8E5M2, F8E5M2::from_f64_saturating(x), 6);
                    fp4 = F4E2M1FN::from_f64(x);
                    counts[2] += 1;
                }
                assert_eq!(
                    u64::from(fp4.to_bits()),
                    values[7],
                    "FP4 row {}: {:x}",
                    line_number + 1,
                    values[0]
                );
            }
            _ => return Err("unknown oracle row tag".into()),
        }
    }
    assert!(
        counts[0] >= 131840 && counts[1] >= 300000 && counts[2] >= 300000,
        "incomplete oracle: {counts:?}"
    );
    println!(
        "CUDA_HEADER_ORACLE PASS decode={} f32_inputs={} f64_inputs={}; finite/infinity/zero bits exact, NaN class compared",
        counts[0], counts[1], counts[2]
    );
    Ok(())
}
