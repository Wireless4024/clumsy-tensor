//! Serde adapters generated from the descriptor enum, with caller-owned allocation gates.
use proc_macro2::TokenStream;
use quote::{
    format_ident,
    quote,
};
use syn::ext::IdentExt;
use syn::{
    Data,
    DeriveInput,
    Fields,
    LitStr,
};

fn wire_name(variant: &syn::Variant) -> syn::Result<LitStr> {
    let mut rename = None;
    for attribute in variant.attrs.iter().filter(|a| a.path().is_ident("clumsy_dtype")) {
        attribute.parse_nested_meta(|meta| {
            if !meta.path.is_ident("rename") {
                return Err(meta.error("expected rename = \"wire_name\""));
            }
            if rename.is_some() {
                return Err(meta.error("duplicate dtype rename"));
            }
            rename = Some(meta.value()?.parse::<LitStr>()?);
            Ok(())
        })?;
    }
    if let Some(rename) = rename {
        return Ok(rename);
    }
    let name = variant.ident.unraw().to_string();
    let wire = if matches!(variant.fields, Fields::Unit) {
        name.to_lowercase()
    } else {
        let mut wire = String::new();
        for (i, ch) in name.char_indices() {
            if i != 0 && ch.is_uppercase() {
                wire.push('_');
            }
            wire.push(ch.to_ascii_lowercase());
        }
        wire
    };
    Ok(LitStr::new(&wire, variant.ident.span()))
}

pub fn expand(input: DeriveInput) -> syn::Result<TokenStream> {
    let Data::Enum(data) = &input.data else {
        return Err(syn::Error::new_spanned(&input.ident, "ClumsyDtype requires an enum"));
    };
    if !input.generics.params.is_empty() || input.generics.where_clause.is_some() {
        return Err(syn::Error::new_spanned(
            &input.generics,
            "ClumsyDtype requires a non-generic enum",
        ));
    }
    if let Some(attribute) = input.attrs.iter().find(|a| a.path().is_ident("clumsy_dtype")) {
        return Err(syn::Error::new_spanned(
            attribute,
            "clumsy_dtype attributes belong on variants",
        ));
    }
    let name = &input.ident;
    let mut serialize = Vec::new();
    let mut native = Vec::new();
    let mut native_names = Vec::new();
    let mut kinds = Vec::new();
    let mut tagged = Vec::new();
    let mut convert = Vec::new();
    let mut metadata = Vec::new();
    let mut decode = Vec::new();
    let mut names = std::collections::HashSet::new();
    for (index, variant) in data.variants.iter().enumerate() {
        let id = &variant.ident;
        let wire = wire_name(variant)?;
        if !names.insert((matches!(variant.fields, Fields::Unit), wire.value())) {
            return Err(syn::Error::new_spanned(id, "duplicate dtype wire name"));
        }
        match &variant.fields {
            Fields::Unit => {
                serialize.push(quote!(Self::#id => ::serde::Serializer::serialize_str(__clumsy_serializer, #wire),));
                native.push(quote!(#wire => ::core::result::Result::Ok(#name::#id),));
                native_names.push(wire);
            }
            Fields::Named(fields) => {
                for field in &fields.named {
                    if let Some(attribute) = field.attrs.iter().find(|a| a.path().is_ident("clumsy_dtype")) {
                        return Err(syn::Error::new_spanned(
                            attribute,
                            "clumsy_dtype attributes belong on variants",
                        ));
                    }
                }
                let ids: Vec<_> = fields.named.iter().map(|f| f.ident.as_ref().unwrap()).collect();
                let types: Vec<_> = fields.named.iter().map(|f| &f.ty).collect();
                let bindings: Vec<_> = ids
                    .iter()
                    .enumerate()
                    .map(|(i, _)| format_ident!("__clumsy_field_{i}"))
                    .collect();
                let meta = format_ident!("__ClumsyDtypeMeta{index}");
                let lifetime = if ids.is_empty() { quote!() } else { quote!(<'__clumsy>) };
                serialize.push(quote! {
                    Self::#id { #(#ids: #bindings),* } => {
                        #[derive(::serde::Serialize)]
                        struct __ClumsyDtypeMeta #lifetime { #(#ids: &'__clumsy #types),* }
                        let __clumsy_meta = __ClumsyDtypeMeta { #(#ids: #bindings),* };
                        let mut __clumsy_object = ::serde::Serializer::serialize_struct(__clumsy_serializer, stringify!(#name), 2)?;
                        ::serde::ser::SerializeStruct::serialize_field(&mut __clumsy_object, "kind", #wire)?;
                        ::serde::ser::SerializeStruct::serialize_field(&mut __clumsy_object, "meta", &__clumsy_meta)?;
                        ::serde::ser::SerializeStruct::end(__clumsy_object)
                    },
                });
                kinds.push(quote!(#[serde(rename = #wire)] #id,));
                tagged.push(quote!(#[serde(rename = #wire)] #id { #(#ids: #types),* },));
                convert.push(
                    quote!(__ClumsyDtypeTagged::#id { #(#ids: #bindings),* } => #name::#id { #(#ids: #bindings),* },),
                );
                metadata.push(quote! {
                    #[cfg(not(feature = "alloc"))]
                    #[derive(::serde::Deserialize)]
                    #[serde(deny_unknown_fields)]
                    struct #meta { #(#ids: #types),* }
                });
                decode.push(quote! {
                    __ClumsyDtypeKind::#id => {
                        let __clumsy_meta: #meta = ::serde::de::MapAccess::next_value(&mut __clumsy_map)?;
                        #name::#id { #(#ids: __clumsy_meta.#ids),* }
                    },
                });
            }
            Fields::Unnamed(_) => {
                return Err(syn::Error::new_spanned(
                    &variant.fields,
                    "ClumsyDtype requires unit variants or named metadata fields",
                ));
            }
        }
    }
    let (helpers, visit_map) = if tagged.is_empty() {
        (quote!(), quote!())
    } else {
        let helpers = quote! {
            #[cfg(feature = "alloc")]
            #[derive(::serde::Deserialize)]
            #[serde(tag = "kind", content = "meta", deny_unknown_fields)]
            enum __ClumsyDtypeTagged { #(#tagged)* }

            #[cfg(not(feature = "alloc"))]
            #[derive(Clone, Copy, ::serde::Deserialize)]
            enum __ClumsyDtypeKind { #(#kinds)* }
            #[cfg(not(feature = "alloc"))]
            #[derive(::serde::Deserialize)]
            #[serde(field_identifier, rename_all = "lowercase")]
            enum __ClumsyDtypeField { Kind, Meta }
            #(#metadata)*
        };
        let visit_map = quote! {
            #[cfg(feature = "alloc")]
            fn visit_map<__A: ::serde::de::MapAccess<'__clumsy_de>>(self, __clumsy_map: __A) -> ::core::result::Result<#name, __A::Error> {
                // Serde decodes tag-first content directly and buffers only content-first input.
                let __clumsy_tagged = <__ClumsyDtypeTagged as ::serde::Deserialize>::deserialize(
                    ::serde::de::value::MapAccessDeserializer::new(__clumsy_map))?;
                ::core::result::Result::Ok(match __clumsy_tagged { #(#convert)* })
            }
            #[cfg(not(feature = "alloc"))]
            fn visit_map<__A: ::serde::de::MapAccess<'__clumsy_de>>(self, mut __clumsy_map: __A) -> ::core::result::Result<#name, __A::Error> {
                let mut __clumsy_kind: ::core::option::Option<__ClumsyDtypeKind> = ::core::option::Option::None;
                let mut __clumsy_value = ::core::option::Option::None;
                while let ::core::option::Option::Some(__clumsy_field) = ::serde::de::MapAccess::next_key::<__ClumsyDtypeField>(&mut __clumsy_map)? {
                    match __clumsy_field {
                        __ClumsyDtypeField::Kind => {
                            if __clumsy_kind.is_some() { return ::core::result::Result::Err(::serde::de::Error::duplicate_field("kind")); }
                            __clumsy_kind = ::core::option::Option::Some(::serde::de::MapAccess::next_value(&mut __clumsy_map)?);
                        },
                        __ClumsyDtypeField::Meta => {
                            if __clumsy_value.is_some() { return ::core::result::Result::Err(::serde::de::Error::duplicate_field("meta")); }
                            let __clumsy_kind = __clumsy_kind.ok_or_else(|| ::serde::de::Error::custom(
                                "dtype field \"kind\" must precede \"meta\" when allocation is disabled"))?;
                            __clumsy_value = ::core::option::Option::Some(match __clumsy_kind { #(#decode)* });
                        },
                    }
                }
                if __clumsy_kind.is_none() { return ::core::result::Result::Err(::serde::de::Error::missing_field("kind")); }
                __clumsy_value.ok_or_else(|| ::serde::de::Error::missing_field("meta"))
            }
        };
        (helpers, visit_map)
    };
    Ok(quote! {
        const _: () = {
            #helpers
            impl ::serde::Serialize for #name {
                fn serialize<__S: ::serde::Serializer>(&self, __clumsy_serializer: __S) -> ::core::result::Result<__S::Ok, __S::Error> {
                    match self { #(#serialize)* }
                }
            }
            impl<'__clumsy_de> ::serde::Deserialize<'__clumsy_de> for #name {
                fn deserialize<__D: ::serde::Deserializer<'__clumsy_de>>(__clumsy_deserializer: __D) -> ::core::result::Result<Self, __D::Error> {
                    ::serde::Deserializer::deserialize_any(__clumsy_deserializer, __ClumsyDtypeVisitor)
                }
            }
            struct __ClumsyDtypeVisitor;
            impl<'__clumsy_de> ::serde::de::Visitor<'__clumsy_de> for __ClumsyDtypeVisitor {
                type Value = #name;
                fn expecting(&self, __clumsy_formatter: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                    __clumsy_formatter.write_str("a native dtype name or an object with kind and meta")
                }
                fn visit_str<__E: ::serde::de::Error>(self, __clumsy_name: &str) -> ::core::result::Result<#name, __E> {
                    match __clumsy_name {
                        #(#native)*
                        _ => ::core::result::Result::Err(::serde::de::Error::unknown_variant(__clumsy_name, &[#(#native_names),*])),
                    }
                }
                #visit_map
            }
        };
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_unsupported_shapes_and_ambiguous_names() {
        for input in [
            syn::parse_quote!(
                struct NotAnEnum;
            ),
            syn::parse_quote!(
                enum Generic<T> {
                    Value { value: T },
                }
            ),
            syn::parse_quote!(
                enum Tuple {
                    Value(u32),
                }
            ),
            syn::parse_quote!(
                enum Duplicate {
                    U8,
                    #[clumsy_dtype(rename = "u8")]
                    Other,
                }
            ),
            syn::parse_quote!(
                enum Attribute {
                    #[clumsy_dtype(unknown)]
                    U8,
                }
            ),
        ] {
            assert!(expand(input).is_err());
        }
        assert!(
            expand(syn::parse_quote!(
                enum Native {
                    U8,
                    F64,
                }
            ))
            .is_ok()
        );
    }
}
