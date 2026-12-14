//! Derive configuration constructors and typed module metadata, not numerical behavior or arbitrary Rust graphs.
//! <https://doc.rust-lang.org/reference/procedural-macros.html>
use proc_macro::TokenStream;
use proc_macro2::TokenStream as Tokens;
use quote::quote;
use syn::{
    Expr,
    FnArg,
    GenericArgument,
    ImplItem,
    ItemImpl,
    Lit,
    LitStr,
    Pat,
    Path,
    PathArguments,
    ReturnType,
    Safety,
    Token,
    Type,
    ext::IdentExt,
    parse::{
        Parse,
        ParseStream,
    },
    parse_macro_input,
    parse_quote,
    punctuated::Punctuated,
};

mod constructor;
mod model_configuration;

/// Compose named module configs into one JSON object. Each field independently
/// reads its object (`at("outer", "inner")`, root by default). `keys("a", "b")`
/// selects fields for strict config types. Export merges equal overlapping leaves
/// and rejects conflicting values instead of depending on declaration order.
#[proc_macro_derive(ModelConfiguration, attributes(config))]
pub fn derive_model_configuration(input: TokenStream) -> TokenStream {
    model_configuration::expand(parse_macro_input!(input as syn::DeriveInput))
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Generate `pub fn new(...) -> Self` for a struct with named fields.
///
/// Fields become arguments in declaration order, using their declared types.
/// `#[ctor(default)]` omits a field from the arguments and initializes it with
/// `Default::default()`. Only defaulted field types need to implement `Default`;
/// existing generic parameters and where clauses are preserved.
/// This does not generate loading, validation, or deserialization behavior.
///
/// ```
/// use clumsy_nn_macros::Constructor;
///
/// #[derive(Constructor)]
/// struct Config {
///     hidden_size: usize,
///     intermediate_size: usize,
///     #[ctor(default)]
///     label: String,
/// }
///
/// let config = Config::new(16, 24);
/// assert_eq!((config.hidden_size, config.intermediate_size), (16, 24));
/// assert!(config.label.is_empty());
/// ```
#[proc_macro_derive(Constructor, attributes(ctor))]
pub fn derive_constructor(input: TokenStream) -> TokenStream {
    match constructor::expand(parse_macro_input!(input as syn::DeriveInput)) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

#[derive(Default)]
struct Options {
    state: Option<Expr>,
    outputs: Option<Vec<LitStr>>,
    crate_path: Option<Path>,
}
impl Parse for Options {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut options = Self::default();
        while !input.is_empty() {
            let key = input.call(syn::Ident::parse_any)?;
            if key == "outputs" {
                if options.outputs.is_some() {
                    return Err(syn::Error::new_spanned(key, "duplicate output names"));
                }
                let content;
                syn::parenthesized!(content in input);
                let names = Punctuated::<LitStr, Token![,]>::parse_terminated(&content)?;
                options.outputs = Some(names.into_iter().collect());
            } else {
                input.parse::<Token![=]>()?;
                if key == "state" {
                    if options.state.is_some() {
                        return Err(syn::Error::new_spanned(key, "duplicate state expression"));
                    }
                    options.state = Some(input.parse()?);
                } else if key == "crate_path" {
                    if options.crate_path.is_some() {
                        return Err(syn::Error::new_spanned(key, "duplicate crate path"));
                    }
                    options.crate_path = Some(input.parse()?);
                } else {
                    return Err(syn::Error::new_spanned(
                        key,
                        "expected state, outputs(...), or crate_path",
                    ));
                }
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        Ok(options)
    }
}

/// Infer Parameters, Output and names from an impl ModuleImpl's async forward_impl_t.
/// Use `[xs, mask]: &[Tensor; 2]`, returning `Result<Tensor>` or `Result<[Tensor; N]>`.
/// The primary method takes a third bool parameter and forwards it to child modules.
/// A mode-independent forward_impl shorthand is lowered to forward_impl_t.
/// `outputs("name", ...)` overrides result labels. Builder-created weights supply
/// capture names without retaining a store. `state = self.store` is an optional
/// legacy fallback; `crate_path` supports a renamed NN crate.
#[proc_macro_attribute]
pub fn module(attributes: TokenStream, item: TokenStream) -> TokenStream {
    let options = parse_macro_input!(attributes as Options);
    match expand(parse_macro_input!(item as ItemImpl), options) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}
fn count(expr: &Expr) -> syn::Result<usize> {
    if let Expr::Lit(value) = expr
        && let Lit::Int(value) = &value.lit
    {
        return value.base10_parse();
    }
    Err(syn::Error::new_spanned(
        expr,
        "module arrays need a literal length so their ports can be named",
    ))
}
fn tensor(ty: &Type) -> bool {
    matches!(ty, Type::Path(path) if path.qself.is_none() && path.path.segments.last().is_some_and(|s| s.ident == "Tensor" && matches!(s.arguments, PathArguments::None)))
}
fn unique(names: &[LitStr]) -> syn::Result<()> {
    for (i, name) in names.iter().enumerate() {
        if name.value().is_empty() || names[..i].iter().any(|old| old.value() == name.value()) {
            return Err(syn::Error::new_spanned(
                name,
                "port names must be nonempty and unique on each side",
            ));
        }
    }
    Ok(())
}
fn expand(mut item: ItemImpl, options: Options) -> syn::Result<Tokens> {
    let Some((path, _)) = &item.trait_ else {
        return Err(syn::Error::new_spanned(
            &item.self_ty,
            "apply #[module] to impl ModuleImpl for YourType",
        ));
    };
    if !path
        .segments
        .last()
        .is_some_and(|segment| segment.ident == "ModuleImpl")
    {
        return Err(syn::Error::new_spanned(path, "#[module] requires impl ModuleImpl"));
    }
    let trait_path = path.clone();
    for entry in &item.items {
        let conflict = match entry {
            ImplItem::Type(value) => {
                matches!(value.ident.to_string().as_str(), "Parameters" | "Output")
            }
            ImplItem::Fn(value) => {
                matches!(
                    value.sig.ident.to_string().as_str(),
                    "parameter_names" | "output_names" | "module_name"
                ) || (options.state.is_some() && value.sig.ident == "var_store")
            }
            _ => false,
        };
        if conflict {
            return Err(syn::Error::new_spanned(
                entry,
                "#[module] derives this metadata; remove the duplicate declaration",
            ));
        }
    }
    let positions: Vec<_> = item.items.iter().enumerate().filter_map(|(i, entry)|
        matches!(entry, ImplItem::Fn(value) if value.sig.ident == "forward_impl" || value.sig.ident == "forward_impl_t").then_some(i)).collect();
    if positions.len() != 1 {
        return Err(syn::Error::new_spanned(
            &item.self_ty,
            "#[module] needs one forward_impl_t method (or mode-independent forward_impl shorthand), not both",
        ));
    }
    let ImplItem::Fn(method) = &mut item.items[positions[0]] else {
        unreachable!()
    };
    let sig = &method.sig;
    if matches!(sig.safety, Safety::Unsafe(_))
        || sig.asyncness.is_none()
        || sig.constness.is_some()
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
    {
        return Err(syn::Error::new_spanned(
            sig,
            "forward_impl must be an async safe method without method-level generics",
        ));
    }
    if method
        .attrs
        .iter()
        .any(|attr| attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr"))
    {
        return Err(syn::Error::new_spanned(
            method,
            "put conditional compilation on the whole impl, not forward_impl",
        ));
    }
    if !(2..=3).contains(&sig.inputs.len()) {
        return Err(syn::Error::new_spanned(
            sig,
            "expected &self, a destructured Tensor array, and optionally train: bool",
        ));
    }
    if sig.ident == "forward_impl_t" && sig.inputs.len() != 3 {
        return Err(syn::Error::new_spanned(
            sig,
            "forward_impl_t requires the training flag: train: bool",
        ));
    }
    let Some(FnArg::Receiver(receiver)) = sig.inputs.first() else {
        return Err(syn::Error::new_spanned(sig, "forward_impl needs &self"));
    };
    if !matches!(receiver.kind, syn::ReceiverKind::Reference(_, _, None)) || receiver.mutability.is_some() {
        return Err(syn::Error::new_spanned(
            receiver,
            "forward_impl needs a shared &self receiver",
        ));
    }
    let FnArg::Typed(argument) = &sig.inputs[1] else {
        unreachable!()
    };
    let Type::Reference(reference) = &*argument.ty else {
        return Err(syn::Error::new_spanned(
            &argument.ty,
            "expected &[Tensor; N], not an owned input",
        ));
    };
    let Type::Array(array) = &*reference.elem else {
        return Err(syn::Error::new_spanned(
            reference,
            "expected a fixed &[Tensor; N], not a dynamic slice",
        ));
    };
    if reference.mutability.is_some() || !tensor(&array.elem) {
        return Err(syn::Error::new_spanned(
            reference,
            "parameters must be a shared &[Tensor; N]",
        ));
    }
    let Pat::Slice(pattern) = &*argument.pat else {
        return Err(syn::Error::new_spanned(
            &argument.pat,
            "name each input by destructuring it: [xs, mask]: &[Tensor; 2]",
        ));
    };
    let mut inputs = Vec::new();
    for pat in &pattern.elems {
        let Pat::Ident(binding) = pat else {
            return Err(syn::Error::new_spanned(pat, "each input needs a plain binding name"));
        };
        if binding.by_ref.is_some() || binding.mutability.is_some() || binding.subpat.is_some() {
            return Err(syn::Error::new_spanned(
                binding,
                "use a plain input binding; the array borrow already borrows each Tensor",
            ));
        }
        inputs.push(LitStr::new(&binding.ident.unraw().to_string(), binding.ident.span()));
    }
    if count(&array.len)? != inputs.len() {
        return Err(syn::Error::new_spanned(
            array,
            "array length does not match the number of input names",
        ));
    }
    unique(&inputs)?;
    let parameters = (*reference.elem).clone();
    let ReturnType::Type(_, result) = &sig.output else {
        return Err(syn::Error::new_spanned(
            sig,
            "return Result<Tensor> or Result<[Tensor; N]>",
        ));
    };
    let Type::Path(result) = result.as_ref() else {
        return Err(syn::Error::new_spanned(
            result,
            "expected Result<Tensor> or Result<[Tensor; N]>",
        ));
    };
    let segment = result
        .path
        .segments
        .last()
        .ok_or_else(|| syn::Error::new_spanned(result, "missing Result"))?;
    let PathArguments::AngleBracketed(args) = &segment.arguments else {
        return Err(syn::Error::new_spanned(
            segment,
            "expected Result<Tensor> or Result<[Tensor; N]>",
        ));
    };
    let Some(GenericArgument::Type(output)) = args.args.first() else {
        return Err(syn::Error::new_spanned(args, "missing result type"));
    };
    if segment.ident != "Result" {
        return Err(syn::Error::new_spanned(segment, "forward_impl must return Result"));
    }
    let output = output.clone();
    let (output_len, single) = if tensor(&output) {
        (1, true)
    } else if let Type::Array(array) = &output
        && tensor(&array.elem)
    {
        (count(&array.len)?, false)
    } else {
        return Err(syn::Error::new_spanned(
            &output,
            "return Tensor or [Tensor; N]; use Module directly for dynamic output counts",
        ));
    };
    let outputs = options.outputs.unwrap_or_else(|| {
        (0..output_len)
            .map(|i| {
                LitStr::new(
                    &if single { "output".into() } else { format!("output{i}") },
                    proc_macro2::Span::call_site(),
                )
            })
            .collect()
    });
    if outputs.len() != output_len {
        return Err(syn::Error::new_spanned(
            &output,
            "output name count does not match the return type",
        ));
    }
    unique(&outputs)?;
    let runtime = options.crate_path.unwrap_or_else(|| parse_quote!(::clumsy_nn));
    if sig.inputs.len() == 3 {
        let FnArg::Typed(train) = &sig.inputs[2] else {
            unreachable!()
        };
        if !matches!(&*train.ty, Type::Path(ty) if ty.path.is_ident("bool")) {
            return Err(syn::Error::new_spanned(
                &train.ty,
                "the optional third argument must be train: bool",
            ));
        }
    } else {
        method.sig.inputs.push(parse_quote!(_train: bool));
    }
    method.sig.ident = syn::Ident::new("forward_impl_t", method.sig.ident.span());
    let self_ty = &item.self_ty;
    let metadata: Tokens = quote! {
        type Parameters = #parameters;
        type Output = #output;
        fn parameter_names() -> &'static [&'static str] { &[#(#inputs),*] }
        fn output_names() -> &'static [&'static str] { &[#(#outputs),*] }
        fn module_name() -> &'static str { stringify!(#self_ty) }
    };
    let parsed: ItemImpl = syn::parse2(quote! { impl #trait_path for #self_ty { #metadata } })?;
    item.items.extend(parsed.items);
    if let Some(state) = options.state {
        item.items.push(parse_quote! {
            fn var_store(&self) -> ::core::option::Option<&#runtime::VarStore> { ::core::option::Option::Some(&(#state)) }
        });
    }
    Ok(quote!(#item))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn derives_signature_without_rewriting_the_numerical_body() {
        let item: ItemImpl = parse_quote! {
            impl ModuleImpl for Network {
                async fn forward_impl(&self, [xs, mask]: &[Tensor; 2]) -> Result<Tensor> { xs.add(mask).await }
            }
        };
        let text = expand(item, Options::default()).unwrap().to_string();
        assert_eq!(text.matches("xs . add (mask) . await").count(), 1);
        assert!(text.contains("type Parameters = [Tensor ; 2]"));
        assert!(text.contains("\"xs\" , \"mask\""));
        assert!(!text.contains("unsafe"));
    }
    #[test]
    fn training_arrays_and_state_have_one_body() {
        let options = syn::parse_str("state = self.store, outputs(\"same\", \"scaled\")").unwrap();
        let text = expand(parse_quote! {
            impl<T: Clone> ModuleImpl for Network<T> {
                async fn forward_impl_t(&self, [xs]: &[Tensor; 1], train: bool) -> Result<[Tensor; 2]> { body(xs, train).await }
            }
        }, options).unwrap().to_string();
        assert_eq!(text.matches("body (xs , train) . await").count(), 1);
        assert!(text.contains("fn forward_impl_t"));
        assert!(text.contains("fn var_store"));
        assert!(text.contains("type Output = [Tensor ; 2]"));
        assert!(
            !text.contains("fn forward_impl ("),
            "evaluation is the trait default, not a second generated body"
        );
    }
    #[test]
    fn invalid_authoring_contracts_are_rejected() {
        for method in [
            "async fn forward_impl_t(&self, [xs]: &[Tensor; 1]) -> Result<Tensor> { todo!() }",
            "async fn forward_impl(&self, xs: &[Tensor; 1]) -> Result<Tensor> { todo!() }",
            "async fn forward_impl(&self, [xs]: &[Tensor]) -> Result<Tensor> { todo!() }",
            "async fn forward_impl(&self, [xs]: &[Tensor; 2]) -> Result<Tensor> { todo!() }",
            "async fn forward_impl(&self, [_]: &[Tensor; 1]) -> Result<Tensor> { todo!() }",
            "async fn forward_impl(&mut self, [xs]: &[Tensor; 1]) -> Result<Tensor> { todo!() }",
            "fn forward_impl(&self, [xs]: &[Tensor; 1]) -> Result<Tensor> { todo!() }",
            "async fn forward_impl(&self, [xs]: &[Tensor; 1]) -> Result<Vec<Tensor>> { todo!() }",
            "async fn forward_impl(&self, [xs]: &[Tensor; 1], mode: u8) -> Result<Tensor> { todo!() }",
        ] {
            let item = syn::parse_str(&format!("impl ModuleImpl for Network {{ {method} }}")).unwrap();
            assert!(expand(item, Options::default()).is_err(), "{method}");
        }
        assert!(syn::parse_str::<Options>("outputs(\"a\"), outputs(\"b\")").is_err());
    }
    #[test]
    fn rejects_duplicate_or_inconsistent_derived_metadata() {
        let base: ItemImpl = parse_quote! {
            impl ModuleImpl for Network {
                async fn forward_impl(&self, [xs]: &[Tensor; 1]) -> Result<[Tensor; 2]> { todo!() }
            }
        };
        for options in [
            "outputs(\"same\", \"same\")",
            "outputs(\"one\")",
            "outputs(\"\", \"two\")",
        ] {
            assert!(expand(base.clone(), syn::parse_str(options).unwrap()).is_err());
        }
        let mut explicit = base;
        explicit.items.push(parse_quote!(
            type Parameters = [Tensor; 1];
        ));
        assert!(expand(explicit, Options::default()).is_err());
    }
}
