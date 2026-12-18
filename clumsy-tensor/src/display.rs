//! Candle-style tensor formatting without flattening, allocating views, or copying storage.
//! Debug shows a scalar/short vector or dimensions; Display shows aligned values
//! followed by shape and dtype. See the parent candle-core/src/display.rs oracle.
use crate::{
    DType,
    DynLayout,
    Tensor,
};
use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use std::fmt::{
    self,
    Write,
};

const THRESHOLD: usize = 1000;
const EDGE_ITEMS: usize = 3;
const LINE_WIDTH: usize = 80;

#[derive(Clone, Copy)]
enum Number {
    Unsigned(u64),
    Signed(i64),
    F32(f32),
    F64(f64),
    Decimal128(BigDecimal<3>),
    Decimal512(BigDecimal<15>),
}
impl Number {
    fn plain(self, out: &mut impl Write) -> fmt::Result {
        match self {
            Self::Unsigned(v) => write!(out, "{v}"),
            Self::Signed(v) => write!(out, "{v}"),
            Self::F32(v) => write!(out, "{v}"),
            Self::F64(v) => write!(out, "{v}"),
            Self::Decimal128(v) => decimal(v, 0, out),
            Self::Decimal512(v) => decimal(v, 0, out),
        }
    }
    fn float(self) -> Option<f64> {
        match self {
            Self::F32(v) => Some(f64::from(v)),
            Self::F64(v) => Some(v),
            _ => None,
        }
    }
    fn padded(self, width: usize, style: &FloatStyle, out: &mut impl Write) -> fmt::Result {
        match self {
            Self::Unsigned(v) => write!(out, "{v:width$}"),
            Self::Signed(v) => write!(out, "{v:width$}"),
            Self::F32(v) => style.write(f64::from(v), width, out),
            Self::F64(v) => style.write(v, width, out),
            Self::Decimal128(v) => decimal(v, width, out),
            Self::Decimal512(v) => decimal(v, width, out),
        }
    }
}
struct FloatStyle {
    integer: bool,
    scientific: bool,
    precision: usize,
}
impl FloatStyle {
    fn write(&self, v: f64, width: usize, out: &mut impl Write) -> fmt::Result {
        let precision = self.precision;
        if self.scientific {
            write!(out, "{v:width$.precision$e}")
        } else if self.integer && v.is_finite() {
            write!(out, "{v:width$.0}.", width = width.saturating_sub(1))
        } else if self.integer {
            write!(out, "{v:width$.0}")
        } else {
            write!(out, "{v:width$.precision$}")
        }
    }
}
struct Width(usize);
impl Write for Width {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.0 += text.len();
        Ok(())
    }
}

fn decimal<const N: usize>(value: BigDecimal<N>, width: usize, out: &mut impl Write) -> fmt::Result {
    let coefficient = value.coefficient();
    if coefficient == BigInteger::ZERO {
        return write!(out, "{:width$}", 0);
    }
    let mut digits = Width(0);
    write!(&mut digits, "{coefficient}")?;
    let digits = digits.0 - usize::from(coefficient < BigInteger::ZERO);
    let exponent = digits as i64 - 1 - i64::from(value.scale());
    // Reuse exact scalar formatting, including all stored digits. Its precision
    // flag is intentionally ignored. Bound expansion in Display and short Debug
    // alike: the scale endpoints must never produce billions of zeroes.
    if (-4..=8).contains(&exponent) {
        write!(out, "{value:width$}")
    } else {
        write!(out, "{value:width$e}")
    }
}

struct Values<'a, T, F> {
    layout: &'a DynLayout,
    data: &'a [T],
    offset: usize,
    convert: F,
    summarize: bool,
}
impl<T: Copy, F: Fn(T) -> Number> Values<'_, T, F> {
    fn at(&self, index: usize) -> Number {
        (self.convert)(self.data[index])
    }
    fn indices(&self, len: usize) -> impl Iterator<Item = Option<usize>> {
        let trim = self.summarize && len > EDGE_ITEMS * 2;
        let prefix = if trim { EDGE_ITEMS } else { len };
        let suffix = if trim { len - EDGE_ITEMS } else { len };
        (0..prefix)
            .map(Some)
            .chain(trim.then_some(None))
            .chain((suffix..len).map(Some))
    }
    fn budget(&self) -> usize {
        // Per-axis truncation alone does not bound a high-rank broadcast such as
        // [2; 50]. Keep the default summarized output bounded in total as well.
        if self.summarize { THRESHOLD } else { self.layout.numel() }
    }
    fn visit(
        &self,
        mut axis: usize,
        base: usize,
        left: &mut usize,
        f: &mut impl FnMut(Number) -> fmt::Result,
    ) -> fmt::Result {
        // Skip singleton runs iteratively: arbitrary rank must not consume one
        // stack frame per axis. Non-singleton depth is bounded by numel's width.
        while axis < self.layout.rank() && self.layout.dim(axis) == 1 {
            axis += 1;
        }
        if axis == self.layout.rank() {
            if *left != 0 {
                *left -= 1;
                f(self.at(base))?;
            }
        } else {
            for i in self.indices(self.layout.dim(axis)).flatten() {
                if *left == 0 {
                    break;
                }
                self.visit(axis + 1, base + i * self.layout.stride(axis), left, f)?;
            }
        }
        Ok(())
    }
    fn style(&self, precision: usize) -> Result<(FloatStyle, usize), fmt::Error> {
        let mut style = FloatStyle {
            integer: true,
            scientific: false,
            precision,
        };
        let (mut min, mut max) = (f64::INFINITY, 0.0f64);
        self.visit(0, self.offset, &mut self.budget(), &mut |v| {
            if let Some(v) = v.float().filter(|v| v.is_finite() && *v != 0.0) {
                style.integer &= v.trunc() == v;
                min = min.min(v.abs());
                max = max.max(v.abs());
            }
            Ok(())
        })?;
        style.scientific = min.is_finite() && (max / min > 1000.0 || max > 1e8 || min < 1e-4);
        let mut width = 1;
        self.visit(0, self.offset, &mut self.budget(), &mut |v| {
            let mut size = Width(0);
            v.padded(1, &style, &mut size)?;
            width = width.max(size.0);
            Ok(())
        })?;
        Ok((style, width))
    }
    fn block(
        &self,
        mut axis: usize,
        base: usize,
        style: &FloatStyle,
        width: usize,
        left: &mut usize,
        out: &mut impl Write,
    ) -> fmt::Result {
        let mut singletons = 0;
        while axis + 1 < self.layout.rank() && self.layout.dim(axis) == 1 {
            out.write_char('[')?;
            axis += 1;
            singletons += 1;
        }
        out.write_char('[')?;
        if axis == self.layout.rank() {
            *left -= 1;
            self.at(base).padded(width, style, out)?;
        } else {
            let leaf = axis + 1 == self.layout.rank();
            let per_line = (LINE_WIDTH / (width + 2)).max(1);
            let mut previous_gap = false;
            for (position, i) in self.indices(self.layout.dim(axis)).enumerate() {
                if position != 0 {
                    if leaf || !previous_gap {
                        out.write_char(',')?;
                    }
                    if !leaf || !self.summarize && position.is_multiple_of(per_line) {
                        out.write_char('\n')?;
                        for _ in 0..axis + 1 {
                            out.write_char(' ')?;
                        }
                    } else {
                        out.write_char(' ')?;
                    }
                }
                if *left == 0 {
                    out.write_str("...")?;
                    break;
                }
                previous_gap = i.is_none();
                match i {
                    None => out.write_str("...")?,
                    Some(i) => {
                        let index = base + i * self.layout.stride(axis);
                        if leaf {
                            *left -= 1;
                            self.at(index).padded(width, style, out)?;
                        } else {
                            self.block(axis + 1, index, style, width, left, out)?;
                        }
                    }
                }
            }
        }
        for _ in 0..=singletons {
            out.write_char(']')?;
        }
        Ok(())
    }
}

fn typed<T: Copy>(
    tensor: &Tensor,
    data: &[T],
    convert: impl Fn(T) -> Number,
    dtype: &str,
    debug: bool,
    f: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    let layout = tensor.layout();
    let values = Values {
        layout,
        data,
        offset: 0,
        convert,
        summarize: tensor.numel() > THRESHOLD,
    };
    if debug {
        f.write_str("Tensor[")?;
        if layout.rank() == 0 {
            values.at(values.offset).plain(f)?;
        } else if layout.rank() == 1 && layout.dim(0) < 10 {
            for i in 0..layout.dim(0) {
                if i != 0 {
                    f.write_str(", ")?;
                }
                values.at(values.offset + i * layout.stride(0)).plain(f)?;
            }
        } else {
            f.write_str("dims ")?;
            for (i, dim) in layout.dims().enumerate() {
                if i != 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{dim}")?;
            }
        }
        return write!(f, "; {dtype}]");
    }
    if tensor.is_empty() {
        f.write_str("[]")?;
    } else {
        let (style, width) = values.style(f.precision().unwrap_or(4))?;
        values.block(0, values.offset, &style, width, &mut values.budget(), f)?;
    }
    f.write_str("\nTensor[")?;
    f.debug_list().entries(layout.dims()).finish()?;
    write!(f, ", {dtype}]")
}

fn format(tensor: &Tensor, f: &mut fmt::Formatter<'_>, debug: bool) -> fmt::Result {
    if tensor.quantization().is_some() {
        return f
            .debug_struct("Tensor")
            .field("format", &tensor.format())
            .field("shape", &tensor.layout().dims().collect::<crate::ShapeVec>())
            .field("bytes", &tensor.storage().num_bytes())
            .field("device", &tensor.device())
            .finish();
    }
    cfg_if::cfg_if! {
        if #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))] {
            if !matches!(tensor.device(), crate::DeviceRef::Cpu) {
                return f.debug_struct("Tensor").field("dtype",&tensor.dtype())
                    .field("shape",&tensor.layout().dims().collect::<crate::ShapeVec>())
                    .field("device",&tensor.device()).finish();
            }
        }
    }
    // One dtype match; every subsequent read uses the already-typed slice.
    // Keep integer formatting exact rather than converting u64/i64 to floats.
    macro_rules! dispatch {
        ($($variant:ident => ($name:literal, $convert:expr)),+ $(,)?) => {
            match tensor.dtype() { $(DType::$variant => typed(tensor, &tensor.read_values().map_err(|_| fmt::Error)?, $convert, $name, debug, f),)+
                dtype => write!(f, "Tensor[unsupported dtype: {dtype:?}]"),
            }
        };
    }
    dispatch!(U8 => ("u8", |v: u8| Number::Unsigned(v as u64)), I8 => ("i8", |v: i8| Number::Signed(v as i64)),
        U16 => ("u16", |v: u16| Number::Unsigned(v as u64)), I16 => ("i16", |v: i16| Number::Signed(v as i64)),
        U32 => ("u32", |v: u32| Number::Unsigned(v as u64)), I32 => ("i32", |v: i32| Number::Signed(v as i64)),
        U64 => ("u64", Number::Unsigned), I64 => ("i64", Number::Signed),
        F32 => ("f32", Number::F32), F64 => ("f64", Number::F64),
        DECIMAL128 => ("decimal128", Number::Decimal128), DECIMAL512 => ("decimal512", Number::Decimal512),
        F16 => ("f16", |v: crate::F16| Number::F32(v.to_f32())),
        BF16 => ("bf16", |v: crate::BF16| Number::F32(v.to_f32())),
        F8E4M3FN => ("f8e4m3fn", |v: crate::F8E4M3FN| Number::F32(v.to_f32())),
        F8E5M2 => ("f8e5m2", |v: crate::F8E5M2| Number::F32(v.to_f32())),
        F8E8M0FNU => ("f8e8m0fnu", |v: crate::F8E8M0FNU| Number::F32(v.to_f32())),
        F4E2M1FN => ("f4e2m1fn", |v: crate::F4E2M1FN| Number::F32(v.to_f32())))
}
impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format(self, f, true)
    }
}
impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format(self, f, false)
    }
}
