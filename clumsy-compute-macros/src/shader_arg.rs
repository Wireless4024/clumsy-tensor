//! `#[derive(ShaderArg)]`: the shader argument format of a `repr(C)` struct, field by
//! field. The format itself is documented in `clumsy_compute::shader_arg`.
use proc_macro2::TokenStream;
use quote::quote;
use syn::{
    Data,
    DeriveInput,
    Fields,
};

fn has_repr_c(input: &DeriveInput) -> syn::Result<bool> {
    let mut found = false;
    for attr in input.attrs.iter().filter(|attr| attr.path().is_ident("repr")) {
        attr.parse_nested_meta(|meta| {
            found |= meta.path.is_ident("C");
            // Skip arguments such as `align(8)`.
            if meta.input.peek(syn::token::Paren) {
                let _ = meta.input.parse::<proc_macro2::Group>()?;
            }
            Ok(())
        })?;
    }
    Ok(found)
}

fn full_width(field: &syn::Field) -> syn::Result<bool> {
    let mut full_width = false;
    for attr in field.attrs.iter().filter(|attr| attr.path().is_ident("shader_arg")) {
        let mut found = false;
        attr.parse_nested_meta(|meta| {
            if !meta.path.is_ident("full_width") {
                return Err(meta.error("expected full_width"));
            }
            if full_width {
                return Err(meta.error("duplicate full_width"));
            }
            found = true;
            full_width = true;
            Ok(())
        })?;
        if !found {
            return Err(syn::Error::new_spanned(attr, "expected full_width"));
        }
    }
    if full_width && !matches!(&field.ty, syn::Type::Path(ty) if ty.qself.is_none() && ty.path.is_ident("u64")) {
        return Err(syn::Error::new_spanned(&field.ty, "full_width requires a u64 field"));
    }
    Ok(full_width)
}

pub fn expand(input: DeriveInput) -> syn::Result<TokenStream> {
    if let Some(attr) = input.attrs.iter().find(|attr| attr.path().is_ident("shader_arg")) {
        return Err(syn::Error::new_spanned(attr, "shader_arg belongs on a u64 field"));
    }
    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new_spanned(&input.ident, "ShaderArg requires a struct"));
    };
    let fields = match &data.fields {
        Fields::Named(fields) => &fields.named,
        Fields::Unnamed(fields) => &fields.unnamed,
        Fields::Unit => return Err(syn::Error::new_spanned(&input.ident, "ShaderArg requires fields")),
    };
    // The host and the shader donor must lay the fields out in the same order.
    if !has_repr_c(&input)? {
        return Err(syn::Error::new_spanned(&input.ident, "ShaderArg requires #[repr(C)]"));
    }
    let name = &input.ident;
    let shader_arg = quote!(::clumsy_compute::shader_arg::ShaderArg);
    let mut generics = input.generics.clone();
    let mut bindings = quote!(0);
    let mut decoded = Vec::new();
    let mut encoded = Vec::new();
    for (index, field) in fields.iter().enumerate() {
        let id = match &field.ident {
            Some(name) => syn::Member::Named(name.clone()),
            None => syn::Member::Unnamed(index.into()),
        };
        let ty = &field.ty;
        // The unused lifetime keeps a bound on a concrete type from being
        // checked eagerly: a field outside the shader argument format leaves the packet
        // without an implementation instead of failing to compile.
        generics
            .make_where_clause()
            .predicates
            .push(syn::parse_quote!(for<'__arg> #ty: #shader_arg));
        let decode = if full_width(field)? {
            quote! {
                unsafe {
                    ::clumsy_compute::shader_arg::decode_full_width_u64(
                        __source,
                        __byte + ::core::mem::offset_of!(Self, #id) as u32,
                    )
                }
            }
        } else {
            quote! {
                unsafe {
                    <#ty as #shader_arg>::decode(
                        __source,
                        __byte + ::core::mem::offset_of!(Self, #id) as u32,
                        __binding + #bindings,
                    )
                }?
            }
        };
        decoded.push(quote! { #id: #decode });
        encoded.push(quote! {
            <#ty as #shader_arg>::encode(&self.#id, __sink, __byte + ::core::mem::offset_of!(Self, #id) as u32);
        });
        bindings = quote!(#bindings + <#ty as #shader_arg>::BINDINGS);
    }
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    Ok(quote! {
        #[automatically_derived]
        #[allow(private_bounds)]
        impl #impl_generics #shader_arg for #name #ty_generics #where_clause {
            const BINDINGS: u32 = #bindings;
            #[inline(always)]
            unsafe fn decode<__S: ::clumsy_compute::shader_arg::ShaderArgSource>(
                __source: &__S,
                __byte: u32,
                __binding: u32,
            ) -> ::core::option::Option<Self> {
                ::core::option::Option::Some(Self { #(#decoded,)* })
            }
            #[inline(always)]
            fn encode<__K: ::clumsy_compute::shader_arg::ShaderArgSink + ?::core::marker::Sized>(
                &self,
                __sink: &mut __K,
                __byte: u32,
            ) {
                #(#encoded)*
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_width_rejects_other_types_and_invalid_options() {
        for field in [
            quote!(#[shader_arg(full_width)] value: u32),
            quote!(#[shader_arg(full_width)] value: i64),
            quote!(#[shader_arg(full_width)] value: Global<u64>),
            quote!(#[shader_arg(other)] value: u64),
            quote!(#[shader_arg()] value: u64),
            quote!(#[shader_arg(full_width = true)] value: u64),
            quote!(#[shader_arg(full_width, full_width)] value: u64),
            quote!(#[shader_arg(full_width)] #[shader_arg(full_width)] value: u64),
            quote!(#[shader_arg(full_width)] #[shader_arg()] value: u64),
        ] {
            let packet = quote!(#[repr(C)] struct Packet { #field });
            assert!(expand(syn::parse2(packet).unwrap()).is_err());
        }
        assert!(
            expand(syn::parse_quote!(
                #[repr(C)]
                #[shader_arg(full_width)]
                struct Packet {
                    value: u64,
                }
            ))
            .is_err()
        );
    }

    #[test]
    fn rejects_packets_without_a_fixed_field_layout() {
        for source in [
            quote!(
                struct Packet {
                    len: u64,
                }
            ),
            quote!(
                #[repr(C)]
                struct Unit;
            ),
            quote!(
                #[repr(C)]
                enum Choice {
                    A,
                }
            ),
            quote!(
                #[repr(align(8))]
                struct Aligned {
                    len: u64,
                }
            ),
        ] {
            assert!(expand(syn::parse2(source).unwrap()).is_err());
        }
    }

    #[test]
    fn positional_fields_decode_by_index() {
        let tokens = expand(syn::parse_quote!(
            #[repr(C)]
            struct Pair(u32, Global<f32>);
        ))
        .unwrap()
        .to_string();
        assert!(tokens.contains("offset_of ! (Self , 1)"));
        assert!(tokens.contains("1 : unsafe"));
    }

    #[test]
    fn bindings_follow_field_order() {
        let tokens = expand(syn::parse_quote!(
            #[repr(C, align(8))]
            struct Packet<T> {
                input: Global<T>,
                len: u64,
                output: Global<T, ReadWrite>,
            }
        ))
        .unwrap()
        .to_string();
        assert!(tokens.contains("for < '__arg > Global < T > : :: clumsy_compute :: shader_arg :: ShaderArg"));
        // The third field's binding counts the two fields before it.
        assert!(tokens.contains(
            "__binding + 0 + < Global < T > as :: clumsy_compute :: shader_arg :: ShaderArg > :: BINDINGS + < u64 as :: clumsy_compute :: shader_arg :: ShaderArg > :: BINDINGS"
        ));
    }
}
