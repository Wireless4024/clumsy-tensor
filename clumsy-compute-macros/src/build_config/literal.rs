//! Scalar emission is independent of the destination Rust type. Optional
//! integer constraints compare values without narrowing to a machine integer.
use super::{
    ConfigPath,
    ConfigValue,
    configured,
    record,
};
use proc_macro2::TokenStream;
use quote::{
    quote,
    quote_spanned,
};
use std::cmp::Ordering;
use syn::{
    Expr,
    Lit,
    Token,
    parse::{
        Parse,
        ParseStream,
    },
    punctuated::Punctuated,
};

struct Constraint {
    start: String,
    end: Option<(String, bool)>,
}

fn integer(expression: &Expr) -> syn::Result<String> {
    let (negative, expression) = match expression {
        Expr::Unary(unary) if matches!(unary.op, syn::UnOp::Neg(_)) => (true, &*unary.expr),
        expression => (false, expression),
    };
    let Expr::Lit(syn::ExprLit {
        lit: Lit::Int(value), ..
    }) = expression
    else {
        return Err(syn::Error::new_spanned(
            expression,
            "constraints require integer literals or bounded integer ranges",
        ));
    };
    if !value.suffix().is_empty() {
        return Err(syn::Error::new_spanned(
            value,
            "configuration literals must be unsuffixed",
        ));
    }
    let digits = value.base10_digits().trim_start_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };
    Ok(format!("{}{digits}", if negative && digits != "0" { "-" } else { "" }))
}

fn compare(left: &str, right: &str) -> Ordering {
    fn split(value: &str) -> (bool, &str) {
        let digits = value.trim_start_matches('-').trim_start_matches('0');
        (value.starts_with('-') && !digits.is_empty(), digits)
    }
    let (left_negative, left) = split(left);
    let (right_negative, right) = split(right);
    match (left_negative, right_negative) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        _ => {
            let order = left.len().cmp(&right.len()).then_with(|| left.cmp(right));
            if left_negative { order.reverse() } else { order }
        }
    }
}

impl Constraint {
    fn parse(expression: Expr) -> syn::Result<Self> {
        if let Expr::Range(range) = &expression {
            let (Some(start), Some(end)) = (&range.start, &range.end) else {
                return Err(syn::Error::new_spanned(
                    range,
                    "configuration ranges must have both endpoints",
                ));
            };
            Ok(Self {
                start: integer(start)?,
                end: Some((integer(end)?, matches!(range.limits, syn::RangeLimits::Closed(_)))),
            })
        } else {
            Ok(Self {
                start: integer(&expression)?,
                end: None,
            })
        }
    }

    fn description(&self) -> String {
        match &self.end {
            Some((end, inclusive)) => {
                format!("{}..{}{end}", self.start, if *inclusive { "=" } else { "" })
            }
            None => self.start.clone(),
        }
    }

    fn contains(&self, value: &str) -> bool {
        match &self.end {
            None => compare(value, &self.start) == Ordering::Equal,
            Some((end, inclusive)) => {
                compare(value, &self.start) != Ordering::Less
                    && (compare(value, end) == Ordering::Less || (*inclusive && compare(value, end) == Ordering::Equal))
            }
        }
    }
}

/// Numbers are unsuffixed base-ten tokens, not values in a host machine type.
pub(super) enum Scalar {
    Bool(bool),
    String(String),
    Number(String),
}

impl Scalar {
    pub(super) fn json_token(&self) -> String {
        match self {
            Self::Bool(value) => value.to_string(),
            Self::String(value) => serde_json::json!(value).to_string(),
            Self::Number(text) => text.clone(),
        }
    }
}

fn source_literal(expression: &Expr) -> syn::Result<Scalar> {
    let (negative, expression) = match expression {
        Expr::Unary(unary) if matches!(unary.op, syn::UnOp::Neg(_)) => (true, &*unary.expr),
        expression => (false, expression),
    };
    let error = || syn::Error::new_spanned(expression, "expected a string, boolean, or unsuffixed numeric literal");
    let Expr::Lit(literal) = expression else {
        return Err(error());
    };
    let number = match &literal.lit {
        Lit::Str(value) if !negative => return Ok(Scalar::String(value.value())),
        Lit::Bool(value) if !negative => return Ok(Scalar::Bool(value.value)),
        Lit::Int(value) if value.suffix().is_empty() => {
            let digits = value.base10_digits().trim_start_matches('0');
            if digits.is_empty() { "0".into() } else { digits.into() }
        }
        Lit::Float(value) if value.suffix().is_empty() => {
            // Rust accepts leading zeroes on floats; JSON numbers do not.
            if matches!(value.base10_digits().as_bytes(), [b'0', b'0'..=b'9', ..]) {
                return Err(error());
            }
            let mut number = value.base10_digits().replace(".e", ".0e").replace(".E", ".0E");
            if number.ends_with('.') {
                number.push('0');
            }
            number
        }
        _ => return Err(error()),
    };
    Ok(Scalar::Number(if negative && number != "0" {
        format!("-{number}")
    } else {
        number
    }))
}

pub struct Input {
    path: ConfigPath,
    allowed: Option<Vec<Constraint>>,
    default: Option<Scalar>,
}

impl Parse for Input {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let path = input.parse()?;
        let mut allowed = None;
        let mut default = None;
        if !input.is_empty() {
            input.parse::<Token![,]>()?;
            if !input.is_empty() {
                let choices;
                syn::bracketed!(choices in input);
                let expressions = Punctuated::<Expr, Token![,]>::parse_terminated(&choices)?;
                if expressions.is_empty() {
                    return Err(choices.error("allowed values must not be empty"));
                }
                allowed = Some(
                    expressions
                        .into_iter()
                        .map(Constraint::parse)
                        .collect::<syn::Result<_>>()?,
                );
                if !input.is_empty() {
                    input.parse::<Token![,]>()?;
                    if !input.is_empty() {
                        default = Some(source_literal(&input.parse::<Expr>()?)?);
                        if input.peek(Token![,]) {
                            input.parse::<Token![,]>()?;
                        }
                    }
                }
            }
        }
        Ok(Self { path, allowed, default })
    }
}

pub fn expand(input: Input) -> syn::Result<TokenStream> {
    let descriptions = input
        .allowed
        .as_ref()
        .map(|choices| choices.iter().map(Constraint::description).collect::<Vec<_>>());
    record(
        &input.path,
        "literal",
        input.default.as_ref(),
        false,
        descriptions.as_deref(),
        "",
    )?;
    let selected = configured(&input.path)?;
    let path = selected.map_or(input.path.primary(), |(path, _)| path);
    let name = selected.map_or_else(|| input.path.label(), |(path, _)| path.value());
    let error = |message| syn::Error::new_spanned(path, format!("{name}: {message}"));
    let value = match selected.map(|(_, value)| value) {
        None => input
            .default
            .ok_or_else(|| error("unset or null; a literal value or explicit default is required".into()))?,
        Some(ConfigValue::Bool(value)) => Scalar::Bool(value),
        Some(ConfigValue::String(value)) => Scalar::String(value.into()),
        Some(ConfigValue::Number(value)) => Scalar::Number(value.into()),
        Some(ConfigValue::NonFinite) => return Err(error("invalid numeric literal".into())),
        Some(_) => {
            return Err(error("expected a scalar literal, not an array or object".into()));
        }
    };
    if let Some(allowed) = &input.allowed {
        let integer = match &value {
            Scalar::Number(value) => value,
            _ => {
                return Err(error("integer constraints require an integer literal".into()));
            }
        };
        if !integer
            .trim_start_matches('-')
            .bytes()
            .all(|byte| byte.is_ascii_digit())
        {
            return Err(error("integer constraints require an integer literal".into()));
        }
        if !allowed.iter().any(|constraint| constraint.contains(integer)) {
            return Err(error(format!(
                "value {integer} is not allowed; expected [{}]",
                descriptions.unwrap().join(", ")
            )));
        }
    }
    Ok(match value {
        Scalar::Bool(value) => quote!(#value),
        Scalar::String(value) => {
            let value = syn::LitStr::new(&value, path.span());
            quote!(#value)
        }
        Scalar::Number(number) => {
            let mut value: Lit = syn::parse_str(number.trim_start_matches('-'))
                .map_err(|_| error("cannot emit this Rust numeric literal".into()))?;
            // Attribute overflow diagnostics to the caller, not an external macro.
            let span = path.span();
            value.set_span(span);
            if number.starts_with('-') {
                quote_spanned!(span=> -#value)
            } else {
                quote!(#value)
            }
        }
    })
}
