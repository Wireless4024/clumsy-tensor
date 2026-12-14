//! The chat template's `tojson` filter, implementing the contract in the [`crate::chat`]
//! module documentation. HF replaces Jinja's filter with
//! `json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`.
//! `Json` refuses undefined values, non-finite numbers and `sort_keys` keys Python cannot
//! compare, and serde_json writes the rest through the `Dumps` formatter. Values minijinja can
//! serialize but `json.dumps` cannot, such as a range or bytes, still render.
use minijinja::{
    Error,
    ErrorKind,
    Value,
    value::{
        Kwargs,
        ValueKind,
    },
};
use serde::{
    Serialize,
    ser::{
        Error as _,
        SerializeMap,
        SerializeSeq,
    },
};
use serde_json::{
    Serializer,
    ser::{
        CompactFormatter,
        Formatter,
    },
};
use std::io::{
    self,
    Write,
};

/// HF's `tojson` parameters after the filtered value, in positional order.
const PARAMETERS: [&str; 4] = ["ensure_ascii", "indent", "separators", "sort_keys"];

/// `tojson` arguments bound as Python binds HF's filter, with the `json.dumps`
/// defaults resolved.
struct TojsonArgs {
    /// Escape everything outside printable ASCII.
    ensure_ascii: bool,
    /// Written once per nesting level after each line break; `None` keeps one line.
    indent: Option<Box<str>>,
    item_separator: Box<str>,
    key_separator: Box<str>,
    sort_keys: bool,
}

impl TojsonArgs {
    /// Positionals fill the parameters in order, and keywords fill the rest.
    /// An extra positional, a parameter given twice or an unknown keyword is an
    /// error, as each is a `TypeError` for HF. An omitted argument and `none`
    /// both select the default.
    ///
    /// Every argument is checked before serializing. `json.dumps` checks the
    /// indent and the separator strings only where it uses them, so HF renders a
    /// top-level string with an invalid indent; that call is rejected here.
    fn parse(positional: &[Value], kwargs: &Kwargs) -> Result<Self, Error> {
        if positional.len() > PARAMETERS.len() {
            return Err(Error::new(
                ErrorKind::TooManyArguments,
                format!("tojson takes at most {} arguments after the value", PARAMETERS.len()),
            ));
        }
        let mut bound: [Option<Value>; PARAMETERS.len()] = Default::default();
        for (index, name) in PARAMETERS.into_iter().enumerate() {
            // `has` + `get::<Value>`, not `get::<Option<Value>>`: the latter folds
            // `none` into "absent" and would accept `tojson(none, ensure_ascii=false)`.
            let keyword = kwargs.has(name).then(|| kwargs.get::<Value>(name)).transpose()?;
            bound[index] = match (positional.get(index), keyword) {
                (Some(_), Some(_)) => {
                    return Err(Error::new(
                        ErrorKind::TooManyArguments,
                        format!("tojson got multiple values for argument '{name}'"),
                    ));
                }
                (Some(value), None) => Some(value.clone()),
                (None, keyword) => keyword,
            };
        }
        kwargs.assert_all_used()?;
        let [ensure_ascii, indent, separators, sort_keys] = bound.map(|value| value.filter(|value| !value.is_none()));
        let indent = indent.as_ref().map(parse_indent).transpose()?;
        let (item_separator, key_separator) = match &separators {
            Some(value) => parse_separators(value)?,
            // `json.dumps` drops the space after commas once it breaks lines.
            None => (Box::from(if indent.is_some() { "," } else { ", " }), Box::from(": ")),
        };
        Ok(Self {
            ensure_ascii: ensure_ascii.as_ref().is_some_and(Value::is_true),
            indent,
            item_separator,
            key_separator,
            sort_keys: sort_keys.as_ref().is_some_and(Value::is_true),
        })
    }
}

/// `json.dumps` uses a string indent as given and repeats a space `n` times for
/// an integer `n`. Python's `bool` is an integer, and `n <= 0` breaks lines
/// without indenting.
fn parse_indent(value: &Value) -> Result<Box<str>, Error> {
    if let Some(text) = value.as_str() {
        return Ok(text.into());
    }
    let width = match value.kind() {
        ValueKind::Bool => usize::from(value.is_true()),
        ValueKind::Number if value.is_integer() => usize::try_from(i128::try_from(value.clone())?.max(0))
            .map_err(|_| Error::new(ErrorKind::InvalidOperation, "tojson indent is too large"))?,
        kind => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("tojson indent must be an integer or string, not {kind}"),
            ));
        }
    };
    Ok(" ".repeat(width).into())
}

/// `item_separator, key_separator = separators`: any iterable of exactly two
/// strings, a two-character string included.
fn parse_separators(value: &Value) -> Result<(Box<str>, Box<str>), Error> {
    let mut parts = value.try_iter()?;
    let (Some(item), Some(key), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "tojson separators must unpack to exactly two strings",
        ));
    };
    let text = |part: Value| match part.as_str() {
        Some(text) => Ok(Box::from(text)),
        None => Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("tojson separators must be strings, not {}", part.kind()),
        )),
    };
    Ok((text(item)?, text(key)?))
}

/// CPython `json.dumps` layout, string escaping and float spelling for parsed
/// [`TojsonArgs`]. Integers, booleans and `null` use serde_json's default
/// formatter methods, which spell them as CPython does.
struct Dumps<'a> {
    args: &'a TojsonArgs,
    depth: usize,
    /// Whether the innermost open container has an element; only then does its
    /// close start a new line, so empty containers stay `[]` and `{}`.
    has_value: bool,
}

impl Dumps<'_> {
    /// With an indent, break the line and indent to the current depth.
    fn newline<W: ?Sized + Write>(&self, writer: &mut W) -> io::Result<()> {
        let Some(indent) = &self.args.indent else {
            return Ok(());
        };
        writer.write_all(b"\n")?;
        (0..self.depth).try_for_each(|_| writer.write_all(indent.as_bytes()))
    }

    fn open<W: ?Sized + Write>(&mut self, writer: &mut W, bracket: &[u8]) -> io::Result<()> {
        self.depth += 1;
        self.has_value = false;
        writer.write_all(bracket)
    }

    fn close<W: ?Sized + Write>(&mut self, writer: &mut W, bracket: &[u8]) -> io::Result<()> {
        self.depth -= 1;
        if self.has_value {
            self.newline(writer)?;
        }
        writer.write_all(bracket)
    }

    fn element<W: ?Sized + Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if !first {
            writer.write_all(self.args.item_separator.as_bytes())?;
        }
        self.newline(writer)
    }
}

impl Formatter for Dumps<'_> {
    fn begin_array<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.open(writer, b"[")
    }

    fn end_array<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.close(writer, b"]")
    }

    fn begin_array_value<W: ?Sized + Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        self.element(writer, first)
    }

    fn end_array_value<W: ?Sized + Write>(&mut self, _writer: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }

    fn begin_object<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.open(writer, b"{")
    }

    fn end_object<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.close(writer, b"}")
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        self.element(writer, first)
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(self.args.key_separator.as_bytes())
    }

    fn end_object_value<W: ?Sized + Write>(&mut self, _writer: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }

    fn write_string_fragment<W: ?Sized + Write>(&mut self, writer: &mut W, fragment: &str) -> io::Result<()> {
        if !self.args.ensure_ascii {
            return writer.write_all(fragment.as_bytes());
        }
        // serde_json has already escaped quotes, backslashes and C0 controls the
        // way CPython does. `ensure_ascii` also escapes everything else outside
        // printable ASCII, U+007F included, as lowercase UTF-16 `\uXXXX` units.
        let mut start = 0;
        for (index, character) in fragment.char_indices() {
            if (' '..='~').contains(&character) {
                continue;
            }
            writer.write_all(&fragment.as_bytes()[start..index])?;
            for unit in character.encode_utf16(&mut [0; 2]).iter() {
                write!(writer, "\\u{unit:04x}")?;
            }
            start = index + character.len_utf8();
        }
        writer.write_all(&fragment.as_bytes()[start..])
    }

    fn write_f64<W: ?Sized + Write>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
        write_float_repr(writer, value)
    }
}

/// Writes a finite float as CPython's `float.__repr__`, which `json.dumps` uses:
/// the shortest digits that read back as `value`, in fixed notation when the
/// decimal exponent is in -4..=15 (an integral value ends in `.0`), and otherwise
/// as `d[.ddd]e±XX` with at least two exponent digits.
fn write_float_repr<W: ?Sized + Write>(writer: &mut W, value: f64) -> io::Result<()> {
    // serde_json's default formatter picks CPython's digits, ties to even
    // included; Rust's `{:e}` breaks some ties upward, writing
    // 1.00000762939453125 as 1.0000076293945313e0 where CPython writes
    // 1.0000076293945312. Only the notation differs, so its `[-]int.frac` or
    // `[-]d[.ddd]e±N` output is respelled.
    let mut shortest = Vec::with_capacity(24);
    CompactFormatter.write_f64(&mut shortest, value)?;
    let (mantissa, exponent) = match shortest.iter().position(|&byte| byte == b'e') {
        Some(marker) => {
            let exponent = std::str::from_utf8(&shortest[marker + 1..])
                .ok()
                .and_then(|exponent| exponent.parse::<i32>().ok())
                .ok_or_else(|| io::Error::other("unexpected serde_json float spelling"))?;
            (&shortest[..marker], exponent)
        }
        None => (&shortest[..], 0),
    };
    let (negative, mantissa) = match mantissa.strip_prefix(b"-") {
        Some(unsigned) => (true, unsigned),
        None => (false, mantissa),
    };
    let (integer, fraction) = match mantissa.iter().position(|&byte| byte == b'.') {
        Some(point) => (&mantissa[..point], &mantissa[point + 1..]),
        None => (mantissa, &[][..]),
    };
    let digits: Vec<u8> = integer.iter().chain(fraction).copied().collect();
    if negative {
        writer.write_all(b"-")?;
    }
    let (Some(first), Some(last)) = (
        digits.iter().position(|&digit| digit != b'0'),
        digits.iter().rposition(|&digit| digit != b'0'),
    ) else {
        return writer.write_all(b"0.0");
    };
    let significant = &digits[first..=last];
    // The power of ten of the first significant digit.
    let decimal_exponent = exponent + integer.len() as i32 - 1 - first as i32;
    match decimal_exponent {
        -4..=-1 => {
            writer.write_all(b"0.")?;
            (decimal_exponent..-1).try_for_each(|_| writer.write_all(b"0"))?;
            writer.write_all(significant)
        }
        0..=15 => {
            let integral = decimal_exponent as usize + 1;
            if significant.len() > integral {
                writer.write_all(&significant[..integral])?;
                writer.write_all(b".")?;
                writer.write_all(&significant[integral..])
            } else {
                writer.write_all(significant)?;
                (significant.len()..integral).try_for_each(|_| writer.write_all(b"0"))?;
                writer.write_all(b".0")
            }
        }
        _ => {
            writer.write_all(&significant[..1])?;
            if significant.len() > 1 {
                writer.write_all(b".")?;
                writer.write_all(&significant[1..])?;
            }
            write!(writer, "e{decimal_exponent:+03}")
        }
    }
}

/// A template value as `json.dumps` reads it. An undefined or invalid value is
/// an error, as HF cannot serialize jinja2's `Undefined`. A non-finite number is
/// an error too: `json.dumps` writes `NaN` or `Infinity`, which JSON does not
/// allow. With `sort_keys`, every map's entries are written in key order.
struct Json<'a> {
    value: &'a Value,
    sort_keys: bool,
}

impl Json<'_> {
    fn nested<'v>(&self, value: &'v Value) -> Json<'v> {
        Json {
            value,
            sort_keys: self.sort_keys,
        }
    }
}

impl Serialize for Json<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let value = self.value;
        match value.kind() {
            kind @ (ValueKind::Undefined | ValueKind::Invalid) => {
                Err(S::Error::custom(format!("tojson cannot serialize {kind}")))
            }
            ValueKind::Number if !value.is_integer() => {
                let number = f64::try_from(value.clone()).map_err(S::Error::custom)?;
                if number.is_finite() {
                    serializer.serialize_f64(number)
                } else {
                    Err(S::Error::custom(format!(
                        "tojson cannot serialize the non-finite number {number}"
                    )))
                }
            }
            ValueKind::Map => {
                let pairs = value.as_object().and_then(|object| object.try_iter_pairs());
                let mut entries: Vec<(Value, Value)> = pairs.into_iter().flatten().collect();
                if self.sort_keys {
                    sort_entries(&mut entries).map_err(S::Error::custom)?;
                }
                let mut map = serializer.serialize_map(Some(entries.len()))?;
                for (key, value) in &entries {
                    map.serialize_entry(&Key(key), &self.nested(value))?;
                }
                map.end()
            }
            ValueKind::Seq | ValueKind::Iterable => {
                let items = value.as_object().and_then(|object| object.try_iter());
                let mut sequence = serializer.serialize_seq(None)?;
                for item in items.into_iter().flatten() {
                    sequence.serialize_element(&self.nested(&item))?;
                }
                sequence.end()
            }
            _ => value.serialize(serializer),
        }
    }
}

/// A map key as `json.dumps` writes it. `None` becomes `"null"`. Other keys
/// follow serde_json's key rules, so strings, booleans and integers keep their
/// text, floats take the `Dumps` spelling, and undefined, non-finite, sequence
/// and map keys are an error.
struct Key<'a>(&'a Value);

impl Serialize for Key<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.0.is_none() {
            return serializer.serialize_str("null");
        }
        Json {
            value: self.0,
            sort_keys: false,
        }
        .serialize(serializer)
    }
}

/// Orders map entries as `json.dumps(sort_keys=True)` does with
/// `sorted(dict.items())`. Python compares strings with strings and booleans and
/// numbers with each other, a boolean as 0 or 1, and raises for any other pair.
/// A sort compares every pair that ends up adjacent, so a map whose keys mix those
/// classes, or that holds `None` beside another key, is an error.
fn sort_entries(entries: &mut [(Value, Value)]) -> Result<(), String> {
    if let Some(pair) = entries.windows(2).find(|pair| !comparable(&pair[0].0, &pair[1].0)) {
        return Err(format!(
            "tojson sort_keys cannot compare {} and {} keys",
            pair[0].0.kind(),
            pair[1].0.kind()
        ));
    }
    if entries.first().is_some_and(|(key, _)| key.kind() == ValueKind::String) {
        entries.sort_by(|(left, _), (right, _)| left.cmp(right));
    } else {
        // `Value::cmp` orders every boolean before every number, and it panics
        // between a float and an integer that f64 cannot hold exactly. f64's total
        // order does neither; integers that round to the same f64 keep their input
        // order, which minijinja's own maps already sort.
        entries.sort_by(|(left, _), (right, _)| numeric(left).total_cmp(&numeric(right)));
    }
    Ok(())
}

/// Whether Python's `<` accepts this pair of map keys.
fn comparable(left: &Value, right: &Value) -> bool {
    matches!(
        (left.kind(), right.kind()),
        (ValueKind::String, ValueKind::String)
            | (ValueKind::Bool | ValueKind::Number, ValueKind::Bool | ValueKind::Number)
    )
}

/// A boolean or number key's value, a boolean being 0 or 1.
fn numeric(key: &Value) -> f64 {
    if key.kind() == ValueKind::Bool {
        f64::from(u8::from(key.is_true()))
    } else {
        f64::try_from(key.clone()).unwrap_or(f64::NAN)
    }
}

pub(super) fn tojson(value: &Value, positional: &[Value], kwargs: Kwargs) -> Result<Value, Error> {
    let args = TojsonArgs::parse(positional, &kwargs)?;
    let json = Json {
        value,
        sort_keys: args.sort_keys,
    };
    serialize(&json, &args)
}

fn serialize(value: &impl Serialize, args: &TojsonArgs) -> Result<Value, Error> {
    let mut bytes = Vec::new();
    let formatter = Dumps {
        args,
        depth: 0,
        has_value: false,
    };
    value
        .serialize(&mut Serializer::with_formatter(&mut bytes, formatter))
        .map_err(|error| Error::new(ErrorKind::InvalidOperation, "cannot serialize chat JSON").with_source(error))?;
    let text = String::from_utf8(bytes)
        .map_err(|error| Error::new(ErrorKind::InvalidOperation, "invalid chat JSON UTF-8").with_source(error))?;
    Ok(Value::from(text))
}

#[cfg(test)]
mod tests {
    use super::tojson;
    use minijinja::{
        Environment,
        Error,
        ErrorKind,
        Value,
        context,
        value::{
            Enumerator,
            Object,
        },
    };
    use std::sync::Arc;

    /// Iterates `b` before `a`, as an insertion-ordered map would.
    #[derive(Debug)]
    struct ReverseOrdered {
        nested: bool,
    }

    impl Object for ReverseOrdered {
        fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
            match key.as_str()? {
                "b" => Some(Value::from(1)),
                "a" if self.nested => Some(Value::from(vec![Value::from_object(ReverseOrdered { nested: false })])),
                "a" => Some(Value::from(2)),
                _ => None,
            }
        }

        fn enumerate(self: &Arc<Self>) -> Enumerator {
            Enumerator::Str(&["b", "a"])
        }
    }

    #[test]
    fn sort_keys_orders_maps_that_iterate_unsorted() -> Result<(), Error> {
        let mut environment = Environment::new();
        environment.add_filter("tojson", tojson);
        let context = context! { value => Value::from_object(ReverseOrdered { nested: true }) };
        let render = |template: &str| environment.render_str(template, &context);
        assert_eq!(render("{{ value | tojson }}")?, r#"{"b": 1, "a": [{"b": 1, "a": 2}]}"#);
        assert_eq!(
            render("{{ value | tojson(sort_keys=true) }}")?,
            r#"{"a": [{"a": 2, "b": 1}], "b": 1}"#
        );
        Ok(())
    }

    /// HF writes `NaN` and `Infinity`, which are not JSON; Clumsy refuses them.
    #[test]
    fn non_finite_numbers_are_rejected() {
        let mut environment = Environment::new();
        environment.add_filter("tojson", tojson);
        for template in [
            "{{ 1e400 | tojson }}",
            "{{ [-1e400] | tojson }}",
            "{{ ('nan' | float) | tojson }}",
            "{{ {'a': 1e400} | tojson(sort_keys=true) }}",
            "{{ {1e400: 1} | tojson }}",
        ] {
            let error = environment.render_str(template, context! {}).expect_err(template);
            assert_eq!(error.kind(), ErrorKind::InvalidOperation, "{template}");
        }
    }
}
