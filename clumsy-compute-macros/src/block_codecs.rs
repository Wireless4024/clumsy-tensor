//! Emit the typed wrappers owned by one image, using the compute catalog's ABI stems.
use proc_macro2::TokenStream;
use quote::{
    format_ident,
    quote,
};
use syn::{
    Ident,
    LitBool,
    LitStr,
    Path,
    Token,
    Type,
    parse::{
        Parse,
        ParseStream,
    },
};

pub(crate) fn expand(input: ParseStream<'_>) -> syn::Result<TokenStream> {
    let compute: Path = input.parse()?;
    input.parse::<Token![,]>()?;
    let owner: Type = input.parse()?;
    input.parse::<Token![,]>()?;
    let image: Ident = input.parse()?;
    let custom = if input.peek(Token![,]) {
        input.parse::<Token![,]>()?;
        let entries;
        syn::bracketed!(entries in input);
        entries.parse_terminated(Ident::parse, Token![,])?
    } else {
        Default::default()
    };
    input.parse::<Token![;]>()?;
    let mut entries = TokenStream::new();
    while !input.is_empty() {
        let family: Ident = input.parse()?;
        let stem: Ident = input.parse()?;
        let block: Ident = input.parse()?;
        let direct: LitBool = input.parse()?;
        let exclusion = input
            .parse::<Option<LitStr>>()?
            .map(|reason| quote!(, shader_exclude = #reason));
        input.parse::<Token![;]>()?;
        if family != image {
            continue;
        }
        let codec = quote!(#compute::encoding::codec);
        let block = quote!(#compute::encoding::#block);
        for (suffix, ty) in [
            ("f32", quote!(::core::primitive::f32)),
            ("f16", quote!(#compute::F16)),
            ("bf16", quote!(#compute::BF16)),
        ] {
            let decode = format_ident!("clumsy_dequantize_{stem}_{suffix}");
            entries.extend(quote! {
                #[#compute::kernel(launch = #codec::decode_plan, admit = #codec::decode_jobs)]
                /// # Safety
                /// The packet must satisfy `clumsy_compute::encoding::codec::decode`.
                pub unsafe fn #decode(args: #codec::DecodeArgs<#ty, #block>) { unsafe { #codec::decode(&args) } }
                impl #codec::DecodeKernel<#block, #owner> for #ty {
                    const DECODE: #compute::TypedKernel<#codec::DecodeArgs<Self, #block>> = #decode::TYPED;
                }
            });
            if direct.value {
                let encode = format_ident!("clumsy_quantize_{stem}_{suffix}");
                if !custom.iter().any(|entry| entry == &encode) {
                    let admission = exclusion.is_none().then(|| quote!(, admit = #codec::encode_jobs));
                    entries.extend(quote! {
                        #[#compute::kernel(launch = #codec::encode_plan #admission #exclusion)]
                        /// # Safety
                        /// The packet must satisfy `clumsy_compute::encoding::codec::encode`.
                        pub unsafe fn #encode(args: #codec::EncodeArgs<#ty, #block>) { unsafe { #codec::encode(&args) } }
                    });
                }
                entries.extend(quote! {
                    impl #codec::EncodeKernel<#block, #owner> for #ty {
                        const ENCODE: #compute::TypedKernel<#codec::EncodeArgs<Self, #block>> = #encode::TYPED;
                    }
                });
            }
        }
    }
    if entries.is_empty() {
        return Err(syn::Error::new(image.span(), "no block codecs in this image family"));
    }
    Ok(entries)
}
