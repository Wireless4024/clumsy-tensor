use super::{
    BigDecimal,
    DecimalScale,
    Magnitude,
    uint,
};
use core::fmt::{
    self,
    Write,
};

fn repeat(f: &mut fmt::Formatter<'_>, ch: char, count: usize) -> fmt::Result {
    for _ in 0..count {
        f.write_char(ch)?;
    }
    Ok(())
}

fn padded(
    f: &mut fmt::Formatter<'_>,
    negative: bool,
    len: usize,
    body: impl FnOnce(&mut fmt::Formatter<'_>) -> fmt::Result,
) -> fmt::Result {
    let sign = if negative {
        "-"
    } else if f.sign_plus() {
        "+"
    } else {
        ""
    };
    let len = len.checked_add(sign.len()).ok_or(fmt::Error)?;
    let padding = f.width().unwrap_or(0).saturating_sub(len);
    if f.sign_aware_zero_pad() {
        f.write_str(sign)?;
        repeat(f, '0', padding)?;
        return body(f);
    }
    let left = match f.align().unwrap_or(fmt::Alignment::Right) {
        fmt::Alignment::Left => 0,
        fmt::Alignment::Right => padding,
        fmt::Alignment::Center => padding / 2,
    };
    let fill = f.fill();
    repeat(f, fill, left)?;
    f.write_str(sign)?;
    body(f)?;
    repeat(f, fill, padding - left)
}

struct Buffer<'a> {
    bytes: &'a mut [u8],
    len: usize,
}
impl Write for Buffer<'_> {
    fn write_str(&mut self, value: &str) -> fmt::Result {
        let end = self.len.checked_add(value.len()).ok_or(fmt::Error)?;
        self.bytes
            .get_mut(self.len..end)
            .ok_or(fmt::Error)?
            .copy_from_slice(value.as_bytes());
        self.len = end;
        Ok(())
    }
}

impl<const N: usize, S: DecimalScale> BigDecimal<N, S> {
    fn format(&self, f: &mut fmt::Formatter<'_>, exponent: Option<char>) -> fmt::Result {
        let (mut magnitude, negative) = Magnitude::from_signed(self.coefficient);
        let zero = magnitude.is_zero();
        let mut storage = [[0u8; 10]; N];
        let digits = uint::decimal(&mut magnitude.0[0], storage.as_flattened_mut());
        // Text alone widens the scale, so even -i64::MIN and the adjusted
        // scientific exponent can be printed without a native-scale overflow.
        let scale = if zero { 0 } else { self.scale.text_scale() };
        if let Some(marker) = exponent {
            let mut buffer = Buffer {
                bytes: &mut [0; 40],
                len: 0,
            };
            write!(&mut buffer, "{}", digits.len() as i128 - 1 - scale)?;
            let power = clumsy_simd::utf8::from_utf8(&buffer.bytes[..buffer.len]).map_err(|_| fmt::Error)?;
            let point = usize::from(digits.len() > 1);
            return padded(f, negative, digits.len() + point + 1 + power.len(), |f| {
                f.write_str(&digits[..1])?;
                if point != 0 {
                    f.write_str(".")?;
                    f.write_str(&digits[1..])?;
                }
                f.write_char(marker)?;
                f.write_str(power)
            });
        }
        let length = if scale <= 0 {
            digits.len() as i128 - scale
        } else if scale >= digits.len() as i128 {
            scale + 2
        } else {
            digits.len() as i128 + 1
        };
        let length = usize::try_from(length).map_err(|_| fmt::Error)?;
        padded(f, negative, length, |f| {
            if scale <= 0 {
                f.write_str(digits)?;
                repeat(f, '0', usize::try_from(-scale).map_err(|_| fmt::Error)?)
            } else if scale >= digits.len() as i128 {
                f.write_str("0.")?;
                repeat(
                    f,
                    '0',
                    usize::try_from(scale - digits.len() as i128).map_err(|_| fmt::Error)?,
                )?;
                f.write_str(digits)
            } else {
                let point = digits.len() - scale as usize;
                f.write_str(&digits[..point])?;
                f.write_str(".")?;
                f.write_str(&digits[point..])
            }
        })
    }
}

/// Exact plain decimal notation, with sign, width, fill, alignment and zero-pad
/// flags. Precision is ignored: round or rescale explicitly before formatting.
/// Zero prints as `0`. Formatting allocates no memory; an output writer may.
/// Expanded output can be enormous for extreme scales; use `LowerExp`/`UpperExp`
/// for coefficient-bounded output. An output length exceeding usize returns fmt::Error.
impl<const N: usize, S: DecimalScale> fmt::Display for BigDecimal<N, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.format(f, None)
    }
}

/// Exact normalized scientific notation. Precision is ignored, as for Display.
impl<const N: usize, S: DecimalScale> fmt::LowerExp for BigDecimal<N, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.format(f, Some('e'))
    }
}
impl<const N: usize, S: DecimalScale> fmt::UpperExp for BigDecimal<N, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.format(f, Some('E'))
    }
}
