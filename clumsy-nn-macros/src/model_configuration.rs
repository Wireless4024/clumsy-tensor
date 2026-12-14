use proc_macro2::TokenStream;
use quote::quote;
use syn::{
    Data,
    DeriveInput,
    Fields,
    LitStr,
    Token,
    parenthesized,
    punctuated::Punctuated,
};

pub(super) fn expand(input: DeriveInput) -> syn::Result<TokenStream> {
    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new_spanned(&input.ident, "expected a config struct"));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(syn::Error::new_spanned(&input.ident, "expected named config fields"));
    };
    if !input.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            input.generics,
            "expected a concrete model config",
        ));
    }
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    for f in &fields.named {
        let id = f.ident.as_ref().unwrap();
        let (mut path, mut keys) = (None, None);
        for attr in f.attrs.iter().filter(|a| a.path().is_ident("config")) {
            attr.parse_nested_meta(|meta| {
                let slot = if meta.path.is_ident("at") {
                    &mut path
                } else if meta.path.is_ident("keys") {
                    &mut keys
                } else {
                    return Err(meta.error("expected at(...) or keys(...)"));
                };
                let args;
                parenthesized!(args in meta.input);
                let names = Punctuated::<LitStr, Token![,]>::parse_terminated(&args)?;
                if names.is_empty() || slot.replace(names.into_iter().collect::<Vec<_>>()).is_some() {
                    return Err(meta.error("empty or repeated config mapping"));
                }
                Ok(())
            })?;
        }
        let path = path.unwrap_or_default();
        let keys = keys.unwrap_or_default();
        reads.push(quote!(#id: ::clumsy_nn::model_configuration::read_part(
            &doc, stringify!(#id), &[#(#path),*], &[#(#keys),*]
        ).map_err(::serde::de::Error::custom)?));
        writes.push(
            quote!(doc.write_part(stringify!(#id), &[#(#path),*], &[#(#keys),*], &self.#id)
            .map_err(::serde::ser::Error::custom)?;),
        );
    }
    let name = input.ident;
    Ok(quote! {
        impl<'de> ::serde::Deserialize<'de> for #name {
            fn deserialize<D: ::serde::Deserializer<'de>>(d: D) -> ::core::result::Result<Self, D::Error> {
                let doc = <::serde_json::Value as ::serde::Deserialize>::deserialize(d)?;
                Ok(Self { #(#reads),* })
            }
        }
        impl ::serde::Serialize for #name {
            fn serialize<S: ::serde::Serializer>(&self, s: S) -> ::core::result::Result<S::Ok, S::Error> {
                let mut doc = ::clumsy_nn::model_configuration::Document::default();
                #(#writes)*
                ::serde::Serialize::serialize(&doc.finish(), s)
            }
        }
    })
}
