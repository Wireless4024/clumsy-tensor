//! Resolve configuration comparisons, leaving target predicates to rustc.
use super::{
    ConfigPath,
    ConfigValue,
    configured,
};
use proc_macro2::TokenStream;
use quote::quote;
use syn::{
    Ident,
    LitStr,
    Meta,
    Path,
    Token,
    parse::{
        Parse,
        ParseStream,
    },
    punctuated::Punctuated,
};

pub enum Condition {
    Setting(ConfigPath, Option<LitStr>),
    Native(Meta),
    Group(Path, Punctuated<Condition, Token![,]>),
}

impl Parse for Condition {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        if input.peek(LitStr) {
            let path = input.parse()?;
            input.parse::<Token![=]>()?;
            let value = if input.peek(LitStr) {
                Some(input.parse()?)
            } else {
                let null: Ident = input.parse()?;
                if null != "null" {
                    return Err(syn::Error::new_spanned(null, "expected a configuration string or null"));
                }
                None
            };
            return Ok(Self::Setting(path, value));
        }
        let meta: Meta = input.parse()?;
        if let Meta::Path(path) = &meta {
            let arch = if path.is_ident("nvptx") {
                Some("nvptx64")
            } else if path.is_ident("amdgcn") {
                Some("amdgpu")
            } else {
                None
            };
            if let Some(arch) = arch {
                return Ok(Self::Native(syn::parse_quote!(target_arch = #arch)));
            }
        }
        if let Meta::List(list) = &meta
            && (list.path.is_ident("all") || list.path.is_ident("any") || list.path.is_ident("not"))
        {
            return Ok(Self::Group(
                list.path.clone(),
                list.parse_args_with(Punctuated::parse_terminated)?,
            ));
        }
        Ok(Self::Native(meta))
    }
}

impl Condition {
    fn expand(&self) -> syn::Result<TokenStream> {
        Ok(match self {
            Self::Setting(path, expected) => {
                let value = configured(path)?;
                let matches = match expected {
                    None => value.is_none(),
                    Some(expected) => {
                        matches!(value, Some((_, ConfigValue::String(actual))) if actual == expected.value())
                    }
                };
                if matches { quote!(all()) } else { quote!(any()) }
            }
            Self::Native(meta) => quote!(#meta),
            Self::Group(path, conditions) => {
                let conditions = conditions.iter().map(Self::expand).collect::<syn::Result<Vec<_>>>()?;
                quote!(#path(#(#conditions),*))
            }
        })
    }
}

pub struct Cfg(Condition);
impl Parse for Cfg {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let condition = input.parse()?;
        let _ = input.parse::<Option<Token![,]>>()?;
        Ok(Self(condition))
    }
}
impl Cfg {
    pub fn expand(self, item: TokenStream) -> syn::Result<TokenStream> {
        let condition = self.0.expand()?;
        Ok(quote!(#[cfg(#condition)] #item))
    }
}

pub struct CfgAttr {
    condition: Condition,
    attributes: Punctuated<Meta, Token![,]>,
}
impl Parse for CfgAttr {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let condition = input.parse()?;
        input.parse::<Token![,]>()?;
        Ok(Self {
            condition,
            attributes: Punctuated::parse_terminated(input)?,
        })
    }
}
impl CfgAttr {
    pub fn expand(self, item: TokenStream) -> syn::Result<TokenStream> {
        let condition = self.condition.expand()?;
        let attributes = self.attributes;
        Ok(quote!(#[cfg_attr(#condition, #attributes)] #item))
    }
}
