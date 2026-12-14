use proc_macro2::TokenStream;
use quote::quote;
use syn::{
    Data,
    DeriveInput,
    Fields,
    parse_quote,
};

pub(super) fn expand(input: DeriveInput) -> syn::Result<TokenStream> {
    if let Some(attribute) = input.attrs.iter().find(|attribute| attribute.path().is_ident("ctor")) {
        return Err(syn::Error::new_spanned(attribute, "put #[ctor(default)] on a field"));
    }
    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "Constructor requires a struct with named fields",
        ));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "Constructor requires a struct with named fields",
        ));
    };
    let mut generics = input.generics.clone();
    let mut arguments = Vec::new();
    let mut initializers = Vec::new();
    for field in &fields.named {
        let name = &field.ident;
        let ty = &field.ty;
        let mut default = false;
        for attribute in field.attrs.iter().filter(|attribute| attribute.path().is_ident("ctor")) {
            if default {
                return Err(syn::Error::new_spanned(attribute, "duplicate #[ctor(default)]"));
            }
            attribute.parse_nested_meta(|meta| {
                if !meta.path.is_ident("default") {
                    return Err(meta.error("expected default"));
                }
                if default {
                    return Err(meta.error("duplicate default"));
                }
                default = true;
                Ok(())
            })?;
            if !default {
                return Err(syn::Error::new_spanned(attribute, "expected #[ctor(default)]"));
            }
        }
        if default {
            generics
                .make_where_clause()
                .predicates
                .push(parse_quote!(#ty: ::core::default::Default));
            initializers.push(quote!(#name: <#ty as ::core::default::Default>::default()));
        } else {
            arguments.push(quote!(#name: #ty));
            initializers.push(quote!(#name));
        }
    }
    let name = &input.ident;
    let (impl_generics, type_generics, where_clause) = generics.split_for_impl();
    Ok(quote! {
        impl #impl_generics #name #type_generics #where_clause {
            /// Construct a value from required fields, defaulting fields marked `#[ctor(default)]`.
            pub fn new(#(#arguments),*) -> Self {
                Self { #(#initializers),* }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unsupported_shapes_and_constructor_attributes() {
        for source in [
            "enum Config { A }",
            "union Config { value: usize }",
            "struct Config(usize);",
            "struct Config;",
            "#[ctor(default)] struct Config { value: usize }",
            "struct Config { #[ctor] value: usize }",
            "struct Config { #[ctor()] value: usize }",
            "struct Config { #[ctor(skip)] value: usize }",
            "struct Config { #[ctor(default = 1)] value: usize }",
            "struct Config { #[ctor(default())] value: usize }",
            "struct Config { #[ctor(default, default)] value: usize }",
            "struct Config { #[ctor(default)] #[ctor(default)] value: usize }",
        ] {
            assert!(expand(syn::parse_str(source).unwrap()).is_err(), "{source}");
        }
    }
}
