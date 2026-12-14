//! Values and the optional catalog directory are baked into this host macro.
//! Only expanded consumers validate settings. Catalog output never changes
//! selection, and describes source defaults rather than configured overrides.
use proc_macro2::TokenStream;
use quote::quote;
use serde_json::json;
use std::{
    fs,
    io::{
        self,
        Write,
    },
    sync::atomic::{
        AtomicUsize,
        Ordering,
    },
};
use syn::{
    Ident,
    ItemEnum,
    LitStr,
    Token,
    parse::{
        Parse,
        ParseStream,
    },
};

pub mod condition;
pub mod literal;

// The variants constructed by config.rs depend on the supplied settings.
#[allow(dead_code)]
#[derive(Clone, Copy)]
enum ConfigValue {
    Null,
    Bool(bool),
    Number(&'static str),
    NonFinite,
    String(&'static str),
    Array,
    Object,
}

include!(concat!(env!("OUT_DIR"), "/config.rs"));

pub struct ConfigPath(Vec<LitStr>);
impl Parse for ConfigPath {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let paths: Vec<LitStr> = if input.peek(syn::token::Bracket) {
            let keys;
            syn::bracketed!(keys in input);
            syn::punctuated::Punctuated::<LitStr, Token![,]>::parse_terminated(&keys)?
                .into_iter()
                .collect()
        } else {
            vec![input.parse()?]
        };
        if paths.is_empty() {
            return Err(input.error("expected at least one configuration path"));
        }
        for path in &paths {
            if path.value().split('.').any(str::is_empty) {
                return Err(syn::Error::new_spanned(
                    path,
                    "expected a nonempty dotted configuration path",
                ));
            }
        }
        Ok(Self(paths))
    }
}
impl ConfigPath {
    fn primary(&self) -> &LitStr {
        &self.0[0]
    }
    fn label(&self) -> String {
        if self.0.len() == 1 {
            self.primary().value()
        } else {
            format!("[{}]", self.0.iter().map(LitStr::value).collect::<Vec<_>>().join(", "))
        }
    }
}

fn lookup(segments: &[&str]) -> Option<ConfigValue> {
    CONFIG
        .binary_search_by(|(key, _)| key.cmp(&segments))
        .ok()
        .map(|index| CONFIG[index].1)
}

fn configured(paths: &ConfigPath) -> syn::Result<Option<(&LitStr, ConfigValue)>> {
    'keys: for path in &paths.0 {
        let name = path.value();
        let segments = name.split('.').collect::<Vec<_>>();
        for end in 0..segments.len() {
            match lookup(&segments[..end]) {
                None | Some(ConfigValue::Null) => continue 'keys,
                Some(ConfigValue::Object) => {}
                Some(_) => {
                    return Err(syn::Error::new_spanned(
                        path,
                        format!(
                            "cannot read {name}: configuration prefix {:?} must be an object",
                            segments[..end].join(".")
                        ),
                    ));
                }
            }
        }
        match lookup(&segments) {
            None | Some(ConfigValue::Null) => {}
            Some(value) => return Ok(Some((path, value))),
        }
    }
    Ok(None)
}

fn string_setting(path: &ConfigPath) -> syn::Result<Option<(&LitStr, &'static str)>> {
    match configured(path)? {
        None => Ok(None),
        Some((key, ConfigValue::String(value))) => Ok(Some((key, value))),
        Some((key, _)) => Err(syn::Error::new_spanned(
            key,
            format!("{} must be a string or null", key.value()),
        )),
    }
}

fn unmatched(path: &ConfigPath, value: Option<(&LitStr, &str)>, choices: &[String]) -> syn::Error {
    let (key, name, value) = match value {
        Some((key, value)) => (key, key.value(), format!("{value:?}")),
        None => (path.primary(), path.label(), "unset or null".into()),
    };
    syn::Error::new_spanned(
        key,
        format!("{name} is {value}; expected one of: {}", choices.join(", ")),
    )
}

fn record(
    path: &ConfigPath,
    kind: &str,
    default: Option<&literal::Scalar>,
    default_fallback: bool,
    allowed: Option<&[String]>,
    description: &str,
) -> syn::Result<()> {
    let Some(directory) = GENERATE else {
        return Ok(());
    };
    let fallbacks = path.0[1..].iter().map(LitStr::value).collect::<Vec<_>>();
    // A numeric source default is already a JSON token. Do not narrow it to a
    // machine number; use the JSON encoder for every string and list.
    let description = format!(
        r#"{{"path":{},"fallbacks":{},"kind":{},"default":{},"default_fallback":{},"allowed":{},"description":{}}}"#,
        json!(path.primary().value()),
        json!(fallbacks),
        json!(kind),
        default.map_or_else(|| "null".into(), literal::Scalar::json_token),
        default_fallback,
        json!(allowed),
        json!(description),
    );
    // Independent compiler processes/expansions must not append to a shared file.
    // This counter names files only; it is not a registry of consumed settings.
    static NEXT_FILE: AtomicUsize = AtomicUsize::new(0);
    let write = || -> io::Result<()> {
        fs::create_dir_all(directory)?;
        loop {
            let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
            let file = std::path::Path::new(directory).join(format!("entry-{}-{id}.json", std::process::id()));
            match fs::OpenOptions::new().write(true).create_new(true).open(file) {
                Ok(mut file) => return file.write_all(description.as_bytes()),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
    };
    write().map_err(|error| {
        syn::Error::new_spanned(path.primary(), format!("CLUMSY_CONFIG_GENERATE {directory}: {error}"))
    })
}

fn documentation(attributes: &[syn::Attribute]) -> String {
    attributes
        .iter()
        .filter_map(|attribute| {
            let syn::Meta::NameValue(value) = &attribute.meta else {
                return None;
            };
            if !value.path.is_ident("doc") {
                return None;
            }
            let syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(text),
                ..
            }) = &value.value
            else {
                return None;
            };
            Some(text.value())
        })
        .map(|line| line.strip_prefix(' ').unwrap_or(&line).to_owned())
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn enum_default(path: &ConfigPath, mut item: ItemEnum) -> syn::Result<TokenStream> {
    let choices = item
        .variants
        .iter()
        .filter(|variant| matches!(variant.fields, syn::Fields::Unit))
        .map(|variant| variant.ident.to_string())
        .collect::<Vec<_>>();
    let default = item
        .variants
        .iter()
        .find(|variant| {
            variant
                .attrs
                .iter()
                .any(|attribute| attribute.path().is_ident("default"))
        })
        .map(|variant| literal::Scalar::String(variant.ident.to_string()));
    record(
        path,
        "enum",
        default.as_ref(),
        false,
        Some(&choices),
        &documentation(&item.attrs),
    )?;
    if let Some((key, value)) = string_setting(path)? {
        let selected = item
            .variants
            .iter()
            .position(|variant| variant.ident == value && matches!(variant.fields, syn::Fields::Unit))
            .ok_or_else(|| unmatched(path, Some((key, value)), &choices))?;
        for (index, variant) in item.variants.iter_mut().enumerate() {
            variant.attrs.retain(|attribute| !attribute.path().is_ident("default"));
            if index == selected {
                variant.attrs.push(syn::parse_quote!(#[default]));
            }
        }
    }
    // Unselected variants describe valid choices, not accidental unused code.
    // Keep caller-local lint attributes after this generated default.
    item.attrs.insert(0, syn::parse_quote!(#[allow(dead_code)]));
    Ok(quote!(#item))
}

pub struct Selection {
    path: ConfigPath,
    arms: Vec<(Ident, TokenStream)>,
    default: Option<usize>,
    description: String,
}

impl Parse for Selection {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let attributes = input.call(syn::Attribute::parse_outer)?;
        for attribute in &attributes {
            if !attribute.path().is_ident("doc") {
                return Err(syn::Error::new_spanned(
                    attribute,
                    "only documentation is allowed before the configuration path",
                ));
            }
        }
        let path = input.parse()?;
        input.parse::<Token![;]>()?;
        let mut arms: Vec<(Ident, TokenStream)> = Vec::new();
        let mut default = None;
        while !input.is_empty() {
            for attribute in input.call(syn::Attribute::parse_outer)? {
                if !attribute.path().is_ident("default") || !matches!(attribute.meta, syn::Meta::Path(_)) {
                    return Err(syn::Error::new_spanned(
                        attribute,
                        "only #[default] is supported on selection arms; put documentation before the configuration path",
                    ));
                }
                if default.replace(arms.len()).is_some() {
                    return Err(syn::Error::new_spanned(
                        attribute,
                        "only one #[default] selection arm is allowed",
                    ));
                }
            }
            if input.peek(Token![_]) {
                return Err(
                    input.error("wildcard fallback is not supported; name every configuration choice explicitly")
                );
            }
            let choice: Ident = input.parse()?;
            if arms.iter().any(|(name, _)| *name == choice) {
                return Err(syn::Error::new_spanned(choice, "duplicate configuration choice"));
            }
            input.parse::<Token![=>]>()?;
            let body;
            syn::braced!(body in input);
            arms.push((choice, body.parse()?));
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        if arms.is_empty() {
            return Err(input.error("expected at least one named configuration choice"));
        }
        Ok(Self {
            path,
            arms,
            default,
            description: documentation(&attributes),
        })
    }
}

pub fn select(selection: Selection) -> syn::Result<TokenStream> {
    // A marked Default arm supplies Rust code for absence, not another allowed value.
    let fallback = selection.default.filter(|&index| selection.arms[index].0 == "Default");
    let choices = selection
        .arms
        .iter()
        .enumerate()
        .filter(|(index, _)| Some(*index) != fallback)
        .map(|(_, (choice, _))| choice.to_string())
        .collect::<Vec<_>>();
    let default = selection
        .default
        .filter(|index| Some(*index) != fallback)
        .map(|index| literal::Scalar::String(selection.arms[index].0.to_string()));
    record(
        &selection.path,
        "select",
        default.as_ref(),
        fallback.is_some(),
        Some(&choices),
        &selection.description,
    )?;
    let value = string_setting(&selection.path)?;
    let selected = match value {
        Some((_, value)) => selection
            .arms
            .iter()
            .enumerate()
            .position(|(index, (choice, _))| Some(index) != fallback && choice == value),
        None => selection.default,
    }
    .ok_or_else(|| unmatched(&selection.path, value, &choices))?;
    let body = &selection.arms[selected].1;
    Ok(quote!({ #body }))
}
