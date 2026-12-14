//! Mechanical field access shared by native pointers, `Global` handles and descriptor arguments.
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
    Type,
};

fn memory_name(name: &syn::Ident) -> syn::Ident {
    let name: String = name
        .unraw()
        .to_string()
        .split('_')
        .map(|part| {
            let mut chars = part.chars();
            chars
                .next()
                .map_or_else(String::new, |first| first.to_uppercase().chain(chars).collect())
        })
        .collect();
    format_ident!("{name}Memory")
}

enum Access<'a> {
    ReadOnly,
    ReadWrite,
    NoAlias,
    Exact(&'a Type),
}

/// The element type and access contract of a raw pointer or `Global<T, Access>` field.
fn memory_field(ty: &Type) -> Option<syn::Result<(&Type, Access<'_>)>> {
    if let Type::Ptr(pointer) = ty {
        return Some(Ok((
            &pointer.elem,
            if matches!(pointer.mutability, syn::PointerMutability::Mut(_)) {
                Access::ReadWrite
            } else {
                Access::ReadOnly
            },
        )));
    }
    let Type::Path(path) = ty else {
        return None;
    };
    let segment = path.path.segments.last()?;
    if segment.ident != "Global" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(arguments) = &segment.arguments else {
        return Some(Err(syn::Error::new_spanned(ty, "Global needs its element type")));
    };
    let mut types = arguments.args.iter().filter_map(|argument| match argument {
        syn::GenericArgument::Type(ty) => Some(ty),
        _ => None,
    });
    let Some(element) = types.next() else {
        return Some(Err(syn::Error::new_spanned(ty, "Global needs its element type")));
    };
    let access = match types.next() {
        None => Access::ReadOnly,
        Some(Type::Path(access)) if access.path.segments.last().is_some_and(|last| last.ident == "ReadOnly") => {
            Access::ReadOnly
        }
        Some(Type::Path(access))
            if access
                .path
                .segments
                .last()
                .is_some_and(|last| last.ident == "ReadWrite") =>
        {
            Access::ReadWrite
        }
        Some(Type::Path(access)) if access.path.segments.last().is_some_and(|last| last.ident == "NoAlias") => {
            Access::NoAlias
        }
        Some(other) => Access::Exact(other),
    };
    Some(Ok((element, access)))
}

pub fn expand(input: DeriveInput) -> syn::Result<TokenStream> {
    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "KernelArg requires a named struct",
        ));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(syn::Error::new_spanned(&input.ident, "KernelArg requires named fields"));
    };
    let name = &input.ident;
    let view = format_ident!("{name}View");
    let vis = &input.vis;
    let mut generics = input.generics.clone();
    let mut declarations = Vec::new();
    let mut implementations = Vec::new();
    for field in &fields.named {
        let id = field.ident.as_ref().unwrap();
        let ty = &field.ty;
        if let Some(handle) = memory_field(ty) {
            let (element, access) = handle?;
            let memory = memory_name(id);
            let access = match access {
                Access::ReadOnly => TokenStream::new(),
                Access::ReadWrite => quote!(, Access: ::clumsy_compute::memory::Writable),
                Access::NoAlias => quote!(, Access = ::clumsy_compute::memory::NoAlias),
                Access::Exact(access) => quote!(, Access = #access),
            };
            declarations.push(quote! {
                type #memory: ::clumsy_compute::memory::Memory<#element #access>;
                fn #id(&self) -> Self::#memory;
            });
            implementations.push(quote! {
                type #memory = #ty;
                #[inline(always)] fn #id(&self) -> Self::#memory { self.#id }
            });
        } else {
            generics
                .make_where_clause()
                .predicates
                .push(syn::parse_quote!(#ty: ::core::marker::Copy));
            declarations.push(quote!(fn #id(&self) -> #ty;));
            implementations.push(quote!(#[inline(always)] fn #id(&self) -> #ty { self.#id }));
        }
    }
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    Ok(quote! {
        /// Field access for the same kernel body with native or descriptor memory.
        #vis trait #view #generics #where_clause { #(#declarations)* }
        impl #impl_generics #view #ty_generics for #name #ty_generics #where_clause { #(#implementations)* }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_shapes_without_named_argument_fields() {
        assert!(
            expand(syn::parse_quote!(
                struct Tuple(u32);
            ))
            .is_err()
        );
        assert!(
            expand(syn::parse_quote!(
                enum Choice {
                    A,
                    B,
                }
            ))
            .is_err()
        );
        let generic = expand(syn::parse_quote!(
            struct Access<A: clumsy_compute::memory::Access> {
                data: Global<u32, A>,
            }
        ))
        .unwrap()
        .to_string();
        assert!(generic.contains("Access = A"));
        assert!(
            expand(syn::parse_quote!(
                struct Handles {
                    input: Global<u32>,
                    output: memory::Global<u32, ReadWrite>,
                }
            ))
            .is_ok()
        );
        assert!(
            expand(syn::parse_quote!(
                struct Pointers<T> {
                    input: *const T,
                    output: *mut T,
                }
            ))
            .is_ok()
        );
    }
}
