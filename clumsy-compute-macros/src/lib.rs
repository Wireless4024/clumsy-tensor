//! Shared calling-convention expansion and baked build-time configuration.
//! <https://doc.rust-lang.org/reference/procedural-macros.html>
use proc_macro::TokenStream;
use proc_macro2::TokenStream as Tokens;
use quote::quote;
use syn::{
    FnArg,
    ItemFn,
    Path,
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
};

mod algebraic;
mod block_codecs;
mod build_config;
mod dtype;
mod kernel_arg;
mod scalar_recipe;
mod shader_arg;

/// Implementation of the compute catalog's `register_block_codecs!` macro.
#[doc(hidden)]
#[proc_macro]
pub fn __register_block_codecs(input: TokenStream) -> TokenStream {
    parse_macro_input!(input with block_codecs::expand).into()
}

/// Register a `fn() -> clumsy_kernels::Module` in the linked host catalogue.
/// Use `#[clumsy_kernels::module(default)]` or `#[clumsy_kernels::module(override)]`
/// in downstream crates. Each role applies independently to the module's backend
/// variants; an override replaces the complete variant for that backend.
#[proc_macro_attribute]
pub fn register_module(attribute: TokenStream, item: TokenStream) -> TokenStream {
    let role = parse_macro_input!(attribute with syn::Ident::parse_any);
    let role = match role.to_string().as_str() {
        "default" => quote!(::clumsy_kernels::catalogue::RegistrationRole::Default),
        "override" => quote!(::clumsy_kernels::catalogue::RegistrationRole::Override),
        _ => {
            return syn::Error::new_spanned(role, "expected `default` or `override`")
                .into_compile_error()
                .into();
        }
    };
    let factory = parse_macro_input!(item as ItemFn);
    let name = &factory.sig.ident;
    let register = quote::format_ident!("__clumsy_register_{name}");
    let configuration = factory
        .attrs
        .iter()
        .filter(|attribute| attribute.path().is_ident("cfg") || attribute.path().is_ident("cfg_attr"));
    quote! {
        #factory

        #(#configuration)*
        #[::clumsy_kernels::__linkme::distributed_slice(::clumsy_kernels::catalogue::MODULES)]
        #[linkme(crate = ::clumsy_kernels::__linkme)]
        fn #register() -> ::clumsy_kernels::catalogue::Registration {
            ::clumsy_kernels::catalogue::Registration::new(#role, #name())
        }
    }
    .into()
}

/// Register a `fn() -> clumsy_kernels::backend::DynamicDevice` descriptor factory.
/// Factories run once per thread during discovery; configured device creation
/// remains deferred to the descriptor's `init` call.
#[proc_macro_attribute]
pub fn register_backend(attribute: TokenStream, item: TokenStream) -> TokenStream {
    parse_macro_input!(attribute as syn::parse::Nothing);
    let factory = parse_macro_input!(item as ItemFn);
    let name = &factory.sig.ident;
    let register = quote::format_ident!("__clumsy_register_backend_{name}");
    let configuration = factory
        .attrs
        .iter()
        .filter(|attribute| attribute.path().is_ident("cfg") || attribute.path().is_ident("cfg_attr"));
    quote! {
        #factory

        #(#configuration)*
        #[::clumsy_kernels::__linkme::distributed_slice(::clumsy_kernels::backend::DYNAMIC_DEVICES)]
        #[linkme(crate = ::clumsy_kernels::__linkme)]
        fn #register() -> ::clumsy_kernels::backend::DynamicDevice {
            #name()
        }
    }
    .into()
}

/// Select arithmetic for expressions in a function without changing their dtype.
///
/// F32/F64 use `algebraic_*`; primitive integers retain ordinary operators.
/// Supports `+`, `-`, `*`, `/`, `%` and their compound assignments, including
/// closure bodies. Nested items, const expressions and opaque macro arguments
/// are left alone; method calls such as `sum`, `powi` and `mul_add` are unchanged.
/// Annotate nested functions separately. `F16x2` supports binary `+`, `-`, `*`
/// and `/` through its ordinary packed operators, with the same per-lane rounding.
/// It has no remainder or compound assignment. Downstream numeric types do not opt in.
/// Binary operands may be values or shared references. Compound assignments
/// require primitive-value RHS (`x += *y`, not `x += y` for a reference `y`).
///
/// The generated code requires `clumsy-compute`; use its `algebraic` re-export.
/// Its `strict-math` feature keeps the dispatched F32/F64 arithmetic ordinary.
/// The annotated function must not be `const`.
#[proc_macro_attribute]
pub fn algebraic(attribute: TokenStream, item: TokenStream) -> TokenStream {
    parse_macro_input!(attribute as syn::parse::Nothing);
    match algebraic::rewrite(parse_macro_input!(item as ItemFn)) {
        Ok(function) => quote!(#function).into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Emit the synchronous scalar sibling of an async derivative recipe item.
/// This internal vocabulary keeps scalar kernels and Tensor graphs on one formula.
#[doc(hidden)]
#[proc_macro_attribute]
pub fn scalar_recipe(attribute: TokenStream, item: TokenStream) -> TokenStream {
    parse_macro_input!(attribute as syn::parse::Nothing);
    let item = Tokens::from(item);
    let scalar = scalar_recipe::scalar(item.clone());
    quote!(#item #scalar).into()
}

/// Run a synchronous or asynchronous function as an ordinary Rust test.
///
/// Async bodies run through `clumsy_runtime::run` on the calling thread;
/// synchronous bodies are unchanged. Return types and other attributes,
/// including `cfg`, `ignore` and `should_panic`, retain Rust's test semantics.
/// The built-in test attribute enforces the usual test signature rules.
///
/// Async callers need `clumsy-runtime` as a dependency (normally a dev-dependency).
/// This attribute takes no arguments and inserts no awaits. It always uses the
/// owned local runtime.
///
/// ```no_run
/// use clumsy_compute_macros::test;
///
/// #[test]
/// async fn reads_a_value() -> Result<(), std::io::Error> {
///     let value = async { Ok::<_, std::io::Error>(42) }.await?;
///     assert_eq!(value, 42);
///     Ok(())
/// }
/// ```
///
/// ```compile_fail
/// #[clumsy_compute_macros::test(runtime = "tokio")]
/// async fn no_runtime_selection() {}
/// ```
#[proc_macro_attribute]
pub fn test(attribute: TokenStream, item: TokenStream) -> TokenStream {
    parse_macro_input!(attribute as syn::parse::Nothing);
    let function = blocking_function(
        parse_macro_input!(item as ItemFn),
        parse_quote!(::clumsy_runtime::run),
        true,
    );
    // Qualify the built-in attribute even when the caller imports this as `test`.
    quote!(#[::core::prelude::v1::test] #function).into()
}

/// Run a synchronous or asynchronous function as an ordinary Rust test through
/// `clumsy_tensor::block_on`, which the `clumsy-tensor` crate re-exports as
/// `clumsy_tensor::test`. Callers need only `clumsy-tensor` as a dependency.
/// Signature, return type and attribute semantics follow [`macro@test`].
///
/// ```ignore
/// #[clumsy_tensor::test]
/// async fn adds() -> clumsy_tensor::Result<()> {
///     let x = clumsy_tensor::Tensor::from_slice(&[1.0f32], &[1])?;
///     assert_eq!((&x + &x).await?.as_slice::<f32>()?, &[2.0]);
///     Ok(())
/// }
/// ```
#[proc_macro_attribute]
pub fn tensor_test(attribute: TokenStream, item: TokenStream) -> TokenStream {
    parse_macro_input!(attribute as syn::parse::Nothing);
    let function = blocking_function(
        parse_macro_input!(item as ItemFn),
        parse_quote!(::clumsy_tensor::block_on),
        true,
    );
    quote!(#[::core::prelude::v1::test] #function).into()
}

/// Run an asynchronous entry point through `clumsy_runtime::run`.
///
/// The body runs on the calling thread, without a `Send` requirement. Return
/// types and other attributes are preserved; a `main` returning `Result` uses
/// Rust's ordinary exit status and error reporting. Synchronous bodies are unchanged.
///
/// Callers need `clumsy-runtime` as a dependency. This attribute takes no
/// arguments and inserts no awaits. It creates the owned local runtime.
/// Linux uses io_uring when available; the fallback uses bounded workers with
/// staging storage while buffer owners remain on the calling thread.
///
/// ```
/// #[clumsy_compute_macros::main]
/// async fn main() -> Result<(), std::io::Error> {
///     let value = async { Ok::<_, std::io::Error>(42) }.await?;
///     assert_eq!(value, 42);
///     Ok(())
/// }
/// ```
///
/// ```compile_fail
/// #[clumsy_compute_macros::main(runtime = "tokio")]
/// async fn main() {}
/// ```
#[proc_macro_attribute]
pub fn main(attribute: TokenStream, item: TokenStream) -> TokenStream {
    parse_macro_input!(attribute as syn::parse::Nothing);
    let function = blocking_function(
        parse_macro_input!(item as ItemFn),
        parse_quote!(::clumsy_runtime::run),
        false,
    );
    quote!(#function).into()
}

/// Run an asynchronous entry point through `clumsy_tensor::block_on`, which the
/// `clumsy-tensor` crate re-exports as `clumsy_tensor::main`. Callers need only
/// `clumsy-tensor` as a dependency; with its `fastrace` feature the entry point
/// also owns the trace root. Signature and attribute semantics follow [`macro@main`].
///
/// ```ignore
/// #[clumsy_tensor::main]
/// async fn main() -> clumsy_tensor::Result<()> {
///     let x = clumsy_tensor::Tensor::from_slice(&[1.0f32, 2.0], &[2])?;
///     println!("{:?}", (&x * 2.0f32).await?.as_slice::<f32>()?);
///     Ok(())
/// }
/// ```
#[proc_macro_attribute]
pub fn tensor_main(attribute: TokenStream, item: TokenStream) -> TokenStream {
    parse_macro_input!(attribute as syn::parse::Nothing);
    let function = blocking_function(
        parse_macro_input!(item as ItemFn),
        parse_quote!(::clumsy_tensor::block_on),
        false,
    );
    quote!(#function).into()
}

fn blocking_function(mut function: ItemFn, runner: syn::Path, test: bool) -> ItemFn {
    if function.sig.asyncness.take().is_some() {
        let body = function.block;
        function.block = if test {
            // Pass a pointer across the runtime's by-value calls; unoptimized
            // model test futures can otherwise exhaust libtest's thread stack.
            parse_quote!({
                extern crate std as __clumsy_test_std;
                #runner(__clumsy_test_std::boxed::Box::pin(async #body))
            })
        } else {
            parse_quote!({ #runner(async #body) })
        };
    }
    function
}

/// Move an enum's `#[default]` to the unit variant named by a baked setting.
/// Place this attribute before `derive(Default)`. Missing/null settings preserve
/// the source default; explicit variants, discriminants and other attributes
/// are unchanged. Takes a dotted string path or an ordered nonempty list such as
/// `["local.policy", "global.policy"]`. The first present/non-null value wins;
/// invalid selected values error rather than trying later keys.
/// Adds enum-local `allow(dead_code)` before caller lint attributes. Literal enum
/// doc attributes (`///` or `#[doc = "..."]`) are preserved and exported as the
/// catalog description; ordinary comments and unevaluated doc macros are not collected.
#[proc_macro_attribute]
pub fn clumsy_config(attribute: TokenStream, item: TokenStream) -> TokenStream {
    let path = parse_macro_input!(attribute as build_config::ConfigPath);
    let item = parse_macro_input!(item as syn::ItemEnum);
    match build_config::enum_default(&path, item) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Like Rust's `cfg`, with baked configuration comparisons as additional leaves.
///
/// `"path" = "value"` compares a string setting; `"path" = null` matches missing
/// or explicit null, including missing/null prefixes. Other values do not match
/// a string comparison. Non-object prefixes are errors. No default is assumed.
/// `all`, `any` and `not` can mix these comparisons with native Rust predicates,
/// which are forwarded to rustc, not evaluated on the proc-macro host.
/// Bare aliases: `nvptx` means `target_arch = "nvptx64"` and `amdgcn` means
/// `target_arch = "amdgpu"`.
/// Predicates do not declare allowed choices or defaults for the config catalog.
#[proc_macro_attribute]
pub fn clumsy_config_cfg(attribute: TokenStream, item: TokenStream) -> TokenStream {
    match parse_macro_input!(attribute as build_config::condition::Cfg).expand(item.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Like Rust's `cfg_attr`, using the same predicates as [`clumsy_config_cfg`].
///
/// For example, `#[clumsy_config_cfg_attr("clumsy.math.algebraic_on_accurate" = "On",
/// clumsy_compute::algebraic)]` keeps ordinary arithmetic when the setting is
/// absent. Include `any("path" = "On", "path" = null)` to opt in on absence too.
/// One or more native attributes can follow the condition.
#[proc_macro_attribute]
pub fn clumsy_config_cfg_attr(attribute: TokenStream, item: TokenStream) -> TokenStream {
    match parse_macro_input!(attribute as build_config::condition::CfgAttr).expand(item.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Expand only the configured block in `"path.to.setting"; choice => { ... }, ...`.
/// Choices are case-sensitive identifiers. One arm may have `#[default]`, used
/// only when every key is missing/null. Without it, the setting is required.
/// `#[default] Default => { ... }` is a missing-only fallback, not an allowed value.
/// It can delegate to `Default::default()` without introducing a third choice.
/// Invalid selected values always report the choices; there is no wildcard.
/// The path may also be an ordered list as in [`clumsy_config`]; only when every
/// key is missing/null is the setting absent.
/// Literal documentation before the path supplies the catalog description.
/// The catalog records a source default choice or `default_fallback: true` for
/// the reserved Default arm, not a configured override or evaluated Rust result.
/// Unselected blocks are token streams, not resolved or type-checked Rust.
#[proc_macro]
pub fn clumsy_config_select(input: TokenStream) -> TokenStream {
    match build_config::select(parse_macro_input!(input as build_config::Selection)) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Emit a scalar from `"path"`, optionally followed by `[integers/ranges]`
/// and a source default. The path may be an ordered list as in [`clumsy_config`].
/// When every key is missing/null it requires that default; an explicit value
/// never falls back. Constraints validate only the selected integer. Numeric
/// literals are unsuffixed; Rust, not this macro, checks the destination type.
#[proc_macro]
pub fn clumsy_config_literal(input: TokenStream) -> TokenStream {
    match build_config::literal::expand(parse_macro_input!(input as build_config::literal::Input)) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Generate a memory-based field view without changing the native argument ABI.
///
/// A packet keeps its natural layout, so it may contain implicit padding, and a
/// launch copies the whole packet to the device, padding included. Rust treats
/// padding as uninitialized memory: those bytes are whatever the host stack held,
/// not corrupted data, and kernels read fields only, so they never reach a result.
/// Miri still reports a byte-wise read of such a packet as a use of uninitialized
/// memory. Declaring the gaps as initialized fields, as `SortArgs` does with
/// its `reserved` tail, is what makes a packet's bytes safe to compare, hash or
/// store.
#[proc_macro_derive(KernelArg)]
pub fn kernel_arg(item: TokenStream) -> TokenStream {
    match kernel_arg::expand(parse_macro_input!(item as syn::DeriveInput)) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Implement `clumsy_compute::shader_arg::ShaderArg` for a `repr(C)` struct with named
/// fields: positional storage bindings and host byte offsets, as documented on
/// that module. The implementation exists when every field type implements it.
/// A `u64` field marked `#[shader_arg(full_width)]` preserves all of its bits;
/// unmarked fields retain their ordinary shader range checks.
#[proc_macro_derive(ShaderArg, attributes(shader_arg))]
pub fn shader_arg(item: TokenStream) -> TokenStream {
    match shader_arg::expand(parse_macro_input!(item as syn::DeriveInput)) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Generate Serde for a non-generic descriptor enum with unit or named-field variants.
/// Unit variants use lowercase strings; named variants use snake_case `kind` plus
/// a `meta` object. `#[clumsy_dtype(rename = "name")]` overrides a variant's wire name.
/// The deriving crate supplies `serde` with derive support and declares an `alloc`
/// feature forwarding to `serde/alloc`; its `std` feature should imply `alloc`.
/// Generated code uses that feature, not this macro crate's: with alloc, metadata
/// may precede its tag; without alloc, `kind` must precede `meta`. Serialization
/// emits kind first. Deserialization requires a self-describing format.
/// Unknown/duplicate fields are rejected. No storage or arithmetic traits are added.
#[proc_macro_derive(ClumsyDtype, attributes(clumsy_dtype))]
pub fn clumsy_dtype(item: TokenStream) -> TokenStream {
    match dtype::expand(parse_macro_input!(item as syn::DeriveInput)) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

#[derive(Default)]
struct KernelOptions {
    host_plan: bool,
    entry: Option<Type>,
    launch: Option<Path>,
    admit: Option<Path>,
    work: Option<Type>,
    selection: Option<syn::Ident>,
    cuda_requires: Option<syn::Meta>,
    max_threads: Option<syn::Expr>,
    target_registers_per_thread: Option<syn::Expr>,
    shader_workgroup: Option<syn::Expr>,
    shader_exclude: Option<syn::LitStr>,
}
impl Parse for KernelOptions {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut result = Self::default();
        if input.peek(syn::Ident) && input.fork().parse::<syn::Ident>()? == "plan" {
            input.parse::<syn::Ident>()?;
            if !input.is_empty() {
                return Err(input.error("plan must be used alone"));
            }
            result.host_plan = true;
            return Ok(result);
        }
        while !input.is_empty() {
            let key: syn::Ident = input.parse()?;
            input.parse::<Token![=]>()?;
            if key == "entry" {
                if result.entry.is_some() {
                    return Err(syn::Error::new_spanned(key, "duplicate entry role"));
                }
                result.entry = Some(input.parse()?);
            } else if key == "launch" {
                if result.launch.is_some() {
                    return Err(syn::Error::new_spanned(key, "duplicate launch policy"));
                }
                result.launch = Some(input.parse()?);
            } else if key == "admit" {
                if result.admit.is_some() {
                    return Err(syn::Error::new_spanned(key, "duplicate admission predicate"));
                }
                result.admit = Some(input.parse()?);
            } else if key == "work" {
                if result.work.is_some() {
                    return Err(syn::Error::new_spanned(key, "duplicate work type"));
                }
                result.work = Some(input.parse()?);
            } else if key == "selection" {
                if result.selection.is_some() {
                    return Err(syn::Error::new_spanned(key, "duplicate selection"));
                }
                result.selection = Some(input.parse()?);
            } else if key == "cuda_requires" {
                let predicate: syn::Meta = input.parse()?;
                if !matches!(&predicate, syn::Meta::List(list) if list.path.is_ident("cfg")) {
                    return Err(syn::Error::new_spanned(predicate, "cuda_requires takes cfg(predicate)"));
                }
                if result.cuda_requires.replace(predicate).is_some() {
                    return Err(syn::Error::new_spanned(key, "duplicate CUDA requirement"));
                }
            } else if key == "shader_workgroup" {
                if result.shader_workgroup.replace(input.parse()?).is_some() {
                    return Err(syn::Error::new_spanned(key, "duplicate shader workgroup"));
                }
            } else if key == "shader_exclude" {
                let reason: syn::LitStr = input.parse()?;
                if reason.value().trim().is_empty() {
                    return Err(syn::Error::new_spanned(reason, "shader exclusion needs a reason"));
                }
                if result.shader_exclude.replace(reason).is_some() {
                    return Err(syn::Error::new_spanned(key, "duplicate shader exclusion"));
                }
            } else if key == "max_threads" || key == "target_registers_per_thread" {
                let slot = if key == "max_threads" {
                    &mut result.max_threads
                } else {
                    &mut result.target_registers_per_thread
                };
                if slot.replace(input.parse()?).is_some() {
                    return Err(syn::Error::new_spanned(key, "duplicate launch bound"));
                }
            } else {
                return Err(syn::Error::new_spanned(
                    key,
                    "expected entry, launch, admit, work, selection, cuda_requires, max_threads, target_registers_per_thread, shader_workgroup or shader_exclude",
                ));
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        if result.work.is_some() && result.launch.is_none() {
            return Err(input.error("work requires a launch policy"));
        }
        if result.target_registers_per_thread.is_some() && result.max_threads.is_none() {
            return Err(input.error("target_registers_per_thread requires max_threads"));
        }
        if result.shader_workgroup.is_some() && result.shader_exclude.is_some() {
            return Err(input.error("an excluded shader has no workgroup"));
        }
        Ok(result)
    }
}

/// Export one monomorphic `unsafe fn(Argument)` on CPU, CUDA, AMDGPU and SPIR-V; the
/// annotated function body is identical on every target.
/// The body/signature is shared; CPU uses C ABI, CUDA uses ptx-kernel and AMD uses gpu-kernel ABI.
/// A `clumsy_spirv` build keeps the function inline with its by-value argument
/// and exports a zero-argument shader entry under its name. The entry rebuilds
/// the packet from storage bindings through `clumsy_compute::shader_arg`, then calls
/// the function; for a packet without a shader argument form it is an entry that the
/// artifact builder rejects when selected.
/// `function_name::KERNEL` contains the bare compute descriptor. Its CPU pointer
/// is erased only AFTER coercion to the declared function signature.
/// The consuming crate must depend on clumsy-compute and enable abi_ptx on CUDA or abi_gpu_kernel on AMD.
/// This does not certify the argument's cross-target representation or pointees.
/// Declare exported functions at module scope, not inside another function.
/// `TYPED` carries the exact signature. Optional `launch = path, work = Type`
/// wires a host function (&Argument, &Type, &LaunchContext<'_>) -> PlanResult.
/// Work defaults to (); no launch hook is emitted into device code.
/// The separate `#[kernel(plan)]` form marks a planner or its helper as host-only.
/// It preserves the function's attributes, visibility, signature and body, and
/// excludes it from NVPTX, AMDGPU and SPIR-V builds. Generic safe functions are
/// allowed. Use `plan` alone; entry options belong on the exported function.
/// Optional `entry = Role` implements `Entry<Role, Work>` on the argument type,
/// selecting this same typed descriptor. Use `entry = ()` for a packet with one
/// operation; role types distinguish entries sharing a packet without changing it.
/// Optional `admit = path` names a pure metadata predicate
/// `(&Argument) -> Result<u64, LaunchError>`, returning logical work. It emits
/// a host-only `function_name::dispatch_checked` which rejects before dispatch
/// and returns without calling the raw entry for zero work. The GPU policy
/// must call the same predicate explicitly. Checked CPU dispatch stays unsafe:
/// remaining packet and memory contracts still belong to the caller.
/// `TYPED` carries the predicate too, for a launcher whose device cannot run
/// the launch policy, and the packet's shader argument form when it has one.
/// Admission paths resolve in the annotated function's enclosing module.
/// `max_threads = N` sets the entry's compile-time thread limit.
/// With it, `target_registers_per_thread = R` targets R 32-bit registers per CUDA
/// thread or vector registers per AMD lane (not scalar registers). This compiler
/// hint guarantees neither residency nor spill-free code. Omit it for high-pressure
/// entries. Both take positive integer constant expressions, not launch geometry.
/// Bounded GPU entries require `asm_experimental_arch`; on AMD use the amdgpu plugin.
/// `selection = clumsy_operation_dtype` gates device bodies with `kernel-operation`
/// and `dtype-dtype` Cargo features (underscores become hyphens). Each selector
/// opts into filtering through `selected-kernels` or `selected-dtypes`; `all-kernels`
/// and `all-dtypes` override their respective filters for ordinary dtypes. Decimal
/// kernel bodies are host-only; no device selector enables them. Host bodies and
/// typed descriptors remain available.
/// `cuda_requires = cfg(predicate)` builds the CUDA device body only where the
/// predicate holds, for an entry that is worth exporting only on a processor with
/// some instruction. Every other body and the typed descriptor remain, so the
/// host must not launch the entry on an image built without it.
/// `shader_workgroup = [X, Y, Z]` declares an exact shader worker shape; otherwise
/// the builder chooses its common shape. The shader provider uses a capped
/// one-dimensional grid, so entries must traverse remaining work themselves.
/// `shader_exclude = "reason"` retains the typed descriptor and native bodies but
/// omits the shader body and records its unsupported binding/execution contract.
/// Generated registration constants carry these facts and packet availability
/// to the artifact builder; no manifest symbol list is required.
#[proc_macro_attribute]
pub fn kernel(attributes: TokenStream, item: TokenStream) -> TokenStream {
    let options = parse_macro_input!(attributes as KernelOptions);
    match expand(parse_macro_input!(item as ItemFn), options) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

fn expand(function: ItemFn, options: KernelOptions) -> syn::Result<Tokens> {
    if options.host_plan {
        return Ok(quote! {
            #[cfg(not(any(target_arch = "nvptx64", target_arch = "amdgpu", clumsy_spirv)))]
            #function
        });
    }
    let sig = &function.sig;
    if (!matches!(sig.safety, Safety::Unsafe(_)))
        || sig.asyncness.is_some()
        || sig.constness.is_some()
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
    {
        return Err(syn::Error::new_spanned(
            sig,
            "kernel requires a monomorphic unsafe fn without const, async or an explicit ABI",
        ));
    }
    let unit = match &sig.output {
        ReturnType::Default => true,
        ReturnType::Type(_, ty) => {
            matches!(ty.as_ref(), Type::Tuple(tuple) if tuple.elems.is_empty())
        }
    };
    if !unit || sig.inputs.len() != 1 {
        return Err(syn::Error::new_spanned(
            sig,
            "kernel requires one by-value argument and no return value",
        ));
    }
    let Some(FnArg::Typed(argument)) = sig.inputs.first() else {
        return Err(syn::Error::new_spanned(sig, "kernel cannot have a self receiver"));
    };
    if matches!(argument.ty.as_ref(), Type::Reference(_) | Type::ImplTrait(_)) {
        return Err(syn::Error::new_spanned(
            &argument.ty,
            "kernel argument must be a concrete by-value type",
        ));
    }
    for attr in &function.attrs {
        if attr.path().is_ident("inline") || attr.path().is_ident("no_mangle") || attr.path().is_ident("export_name") {
            return Err(syn::Error::new_spanned(
                attr,
                "kernel owns inline and export attributes",
            ));
        }
    }
    let name = &sig.ident;
    let visibility = &function.vis;
    let ty = &argument.ty;
    let work = options.work.unwrap_or_else(|| parse_quote!(()));
    let policy = match options.launch {
        Some(path) => quote!(::core::option::Option::Some(#path)),
        None => quote!(::core::option::Option::None),
    };
    let guards: Vec<_> = function
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("cfg"))
        .collect();
    let entry = options.entry.map(|role| {
        let guards = function
            .attrs
            .iter()
            .filter(|attr| attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr"));
        quote! {
            #(#guards)*
            impl ::clumsy_compute::Entry<#role, #work> for #ty {
                const KERNEL: ::clumsy_compute::TypedKernel<Self, #work> = #name::TYPED;
            }
        }
    });
    let (admission, checked, admitted) = if let Some(admit) = options.admit {
        let callback = quote::format_ident!("__clumsy_admission_{name}");
        // Keep the complete path, including relative generic arguments, at the
        // annotation's scope. The child wrapper refers only to this typed value.
        let admission = quote! {
            #(#guards)*
            #[doc(hidden)]
            #[allow(non_upper_case_globals)]
            const #callback: fn(&#ty) -> ::core::result::Result<::core::primitive::u64, ::clumsy_compute::launch::LaunchError> = #admit;
        };
        let checked = quote! {
            /// Check the entry's metadata predicate, then dispatch nonempty CPU work.
            /// This does not invoke the GPU policy or inspect pointer contents.
            /// # Safety
            /// The original entry's remaining packet, memory, lifetime, alignment,
            /// initialization and aliasing requirements still apply.
            pub unsafe fn dispatch_checked(args: #ty) -> ::core::result::Result<(), ::clumsy_compute::launch::LaunchError> {
                let work = super::#callback(&args)?;
                if work != 0 {
                    unsafe { TYPED.dispatch(args); }
                }
                Ok(())
            }
        };
        (
            admission,
            checked,
            quote!(::core::option::Option::Some(super::#callback)),
        )
    } else {
        (Tokens::new(), Tokens::new(), quote!(::core::option::Option::None))
    };
    let mut cpu = function.clone();
    cpu.sig.abi = Some(parse_quote!(extern "C"));
    cpu.attrs.push(parse_quote!(#[unsafe(no_mangle)]));
    cpu.attrs.push(parse_quote!(#[inline(always)]));
    let mut spirv = function.clone();
    spirv.attrs.push(parse_quote!(#[inline(always)]));
    // The decoded packet holds shader pointers. Inline its consumer even for
    // large tiles so the packet cannot escape through a closure call.
    let mut shader_entry: syn::ItemFn = {
        let export = name.unraw().to_string();
        let entry = quote::format_ident!("__clumsy_shader_entry_{}", name.unraw());
        parse_quote! {
            #(#guards)*
            #[doc(hidden)]
            #[unsafe(export_name = #export)]
            unsafe extern "C" fn #entry() {
                use ::clumsy_compute::spirv::__entry::{Decoded as _, Undecodable as _};
                unsafe {
                    (&::clumsy_compute::spirv::__entry::Probe::<#ty>::new()).run(
                        #[inline(always)]
                        |args| unsafe { #name(args) }
                    )
                }
            }
        }
    };
    let mut gpu = function.clone();
    let selection: Option<syn::Attribute> = options
        .selection
        .map(|name| {
            let text = name.to_string();
            let Some((operation, dtype)) = text.strip_prefix("clumsy_").and_then(|s| s.rsplit_once('_')) else {
                return Err(syn::Error::new_spanned(
                    name,
                    "selection requires clumsy_operation_dtype",
                ));
            };
            let kernel = format!("kernel-{}", operation.replace('_', "-"));
            let dtype = if matches!(dtype, "decimal128" | "decimal512") {
                quote!(any())
            } else {
                let feature = format!("dtype-{dtype}");
                quote!(any(not(feature="selected-dtypes"),feature="all-dtypes",feature=#feature))
            };
            Ok(parse_quote!(#[cfg(all(
                any(not(feature="selected-kernels"),feature="all-kernels",feature=#kernel),
                #dtype
            ))]))
        })
        .transpose()?;
    if let Some(ref guard) = selection {
        gpu.attrs.push(guard.clone());
        spirv.attrs.push(guard.clone());
        shader_entry.attrs.push(guard.clone());
    }
    let registration = quote::format_ident!("__clumsy_shader_registration_{}", name.unraw());
    let shader = if let Some(reason) = options.shader_exclude {
        let export = format!("__clumsy_spirv_excluded_{}", name.unraw());
        let bytes = syn::LitByteStr::new(reason.value().as_bytes(), reason.span());
        let length = reason.value().len();
        quote! {
            #(#guards)*
            #selection
            #[doc(hidden)]
            #[used]
            #[allow(non_upper_case_globals)]
            #[unsafe(export_name = #export)]
            static #registration: [u8; #length] = *#bytes;
        }
    } else {
        let export = format!("__clumsy_spirv_entry_{}", name.unraw());
        let size = options.shader_workgroup.map_or_else(
            || quote!([0u32; 3]),
            |size| {
                quote!({
                    let size: [u32; 3] = #size;
                    assert!(size[0] > 0 && size[1] > 0 && size[2] > 0);
                    assert!(size[0] as u64 * size[1] as u64 * size[2] as u64 <= 1024);
                    size
                })
            },
        );
        quote! {
            #spirv
            #shader_entry
            #(#guards)*
            #selection
            #[doc(hidden)]
            #[used]
            #[allow(non_upper_case_globals)]
            #[unsafe(export_name = #export)]
            static #registration: [u32; 5] = {
                #[allow(unused_imports)]
                use ::clumsy_compute::spirv::__entry::Unregistered as _;
                let size = #size;
                [1, ::clumsy_compute::spirv::__entry::Probe::<#ty>::BINDINGS, size[0], size[1], size[2]]
            };
        }
    };
    gpu.sig.abi = Some(parse_quote!(extern "ptx-kernel"));
    gpu.attrs.push(parse_quote!(#[unsafe(no_mangle)]));
    if let Some(max) = &options.max_threads {
        // Both native backends consume the same intent. Only the lowering knows
        // the target's register file and allocation granularity.
        let mut marker = "// LAUNCH_BOUNDS: max_threads={threads}".to_owned();
        let registers = options.target_registers_per_thread.as_ref().map(|target| {
            marker.push_str(" target_registers_per_thread={registers}");
            quote!(registers = const {
                let n = #target;
                assert!(n > 0 && (n as u128) <= u32::MAX as u128, "target_registers_per_thread must be a positive u32");
                n
            },)
        });
        gpu.block.stmts.insert(
            0,
            parse_quote!(unsafe {
                ::core::arch::asm!(#marker,
                    threads = const { let n = #max; assert!(n > 0 && (n as u128) <= 1024); n },
                    #registers options(nomem, nostack, preserves_flags));
            }),
        );
    }
    let mut amd = gpu.clone();
    amd.sig.abi = Some(parse_quote!(extern "gpu-kernel"));
    if let Some(predicate) = &options.cuda_requires {
        gpu.attrs.push(parse_quote!(#[#predicate]));
    }
    Ok(quote! {
        #entry
        ::clumsy_compute::__cfg_if! {
            if #[cfg(target_arch = "nvptx64")] {
                #gpu
                #(#guards)*
                #[doc(hidden)]
                #visibility mod #name {
                    #[allow(unused_imports)]
                    use super::*;
                    pub const KERNEL: ::clumsy_compute::Kernel = ::clumsy_compute::Kernel::new(stringify!(#name));
                    pub const TYPED: ::clumsy_compute::TypedKernel<#ty, #work> = unsafe {
                        ::clumsy_compute::TypedKernel::from_raw(KERNEL)
                    };
                }
            } else if #[cfg(target_arch = "amdgpu")] {
                #amd
                #(#guards)*
                #[doc(hidden)]
                #visibility mod #name {
                    #[allow(unused_imports)]
                    use super::*;
                    pub const KERNEL: ::clumsy_compute::Kernel = ::clumsy_compute::Kernel::new(stringify!(#name));
                    pub const TYPED: ::clumsy_compute::TypedKernel<#ty, #work> = unsafe {
                        ::clumsy_compute::TypedKernel::from_raw(KERNEL)
                    };
                }
            } else if #[cfg(clumsy_spirv)] {
                #shader
                #(#guards)*
                #[doc(hidden)]
                #visibility mod #name {
                    #[allow(unused_imports)]
                    use super::*;
                    pub const KERNEL: ::clumsy_compute::Kernel = ::clumsy_compute::Kernel::new(stringify!(#name));
                    pub const TYPED: ::clumsy_compute::TypedKernel<#ty, #work> = unsafe {
                        ::clumsy_compute::TypedKernel::from_raw(KERNEL)
                    };
                }
            } else {
                #cpu
                #admission
                #(#guards)*
                #[doc(hidden)]
                #visibility mod #name {
                    // Resolve the argument type in the annotated function's scope.
                    #[allow(unused_imports)]
                    use super::*;
                    pub const KERNEL: ::clumsy_compute::Kernel = ::clumsy_compute::Kernel::new(stringify!(#name), unsafe {
                        ::core::mem::transmute::<unsafe extern "C" fn(#ty), unsafe extern "C" fn()>(super::#name)
                    });
                    pub const TYPED: ::clumsy_compute::TypedKernel<#ty, #work> = unsafe {
                        ::clumsy_compute::TypedKernel::from_raw(KERNEL, #policy)
                    }
                    .with_admission(#admitted)
                    .with_shader_form({
                        // The inherent constant wins for a packet with a shader
                        // argument form; otherwise this trait's `None` is found.
                        #[allow(unused_imports)]
                        use ::clumsy_compute::shader_arg::__form::Formless as _;
                        ::clumsy_compute::shader_arg::__form::Probe::<#ty>::FORM
                    });
                    #checked
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{
        KernelOptions,
        expand,
        parse_quote,
    };

    #[test]
    fn accepts_aggregate_preserves_body_and_emits_all_abis() {
        let tokens = expand(
            parse_quote! {
                /// Original safety contract.
                pub unsafe fn add(args: BinaryArgs<f32>) { run(args); }
            },
            KernelOptions::default(),
        )
        .unwrap()
        .to_string();
        assert!(tokens.contains("extern \"C\""));
        assert!(tokens.contains("extern \"ptx-kernel\""));
        assert!(tokens.contains("extern \"gpu-kernel\""));
        assert_eq!(tokens.matches("run (args)").count(), 4);
        assert!(tokens.contains("cfg (clumsy_spirv)"));
        assert!(tokens.contains("fn (BinaryArgs < f32 >)"));
        assert!(tokens.contains("pub const KERNEL"));
        assert!(!tokens.contains("LAUNCH_BOUNDS"));
    }

    #[test]
    fn rejects_non_kernel_signatures() {
        for source in [
            "fn f(x: u32) {}",
            "unsafe fn f<T>(x: T) {}",
            "unsafe fn f(x: &u32) {}",
            "unsafe fn f(x: impl Copy) {}",
            "unsafe fn f() {}",
            "unsafe fn f(x: u32, y: u32) {}",
            "unsafe fn f(x: u32) -> u32 { x }",
            "unsafe extern \"C\" fn f(x: u32) {}",
            "async unsafe fn f(x: u32) {}",
            "const unsafe fn f(x: u32) {}",
        ] {
            assert!(
                expand(syn::parse_str(source).unwrap(), KernelOptions::default()).is_err(),
                "{source}"
            );
        }
    }

    #[test]
    fn unknown_options_are_rejected() {
        for attributes in [
            "plan,",
            "plan = policy",
            "plan, launch = policy",
            "entry = (), plan",
            "numthreads=[32,1,1]",
            "launch=a,launch=b",
            "admit=a,admit=b",
            "entry=(),entry=Role",
            "work=T,work=T",
            "max_threads=128,min_blocks=2",
            "target_registers_per_thread=128",
            "max_threads=1,max_threads=2",
            "max_threads=128,target_registers_per_thread=128,target_registers_per_thread=64",
        ] {
            assert!(syn::parse_str::<KernelOptions>(attributes).is_err(), "{attributes}");
        }
    }

    #[test]
    fn host_plan_preserves_generic_function_and_excludes_device_targets() {
        let function: syn::ItemFn = parse_quote! {
            #[doc = "A host planner helper."]
            #[cfg(feature = "enabled")]
            pub(crate) fn choose<T: Copy>(value: T, count: usize) -> host::Result<T>
            where T: host::Item
            {
                host::choose(value, count)
            }
        };
        let mut expanded: syn::ItemFn =
            syn::parse2(expand(function.clone(), syn::parse_str("plan").unwrap()).unwrap()).unwrap();
        let guard = expanded.attrs.remove(0);
        assert_eq!(
            quote::quote!(#guard).to_string(),
            quote::quote!(#[cfg(not(any(target_arch = "nvptx64", target_arch = "amdgpu", clumsy_spirv)))]).to_string(),
        );
        assert_eq!(
            quote::quote!(#expanded).to_string(),
            quote::quote!(#function).to_string()
        );
    }

    #[test]
    fn launch_bounds_are_emitted_only_in_device_entries() {
        for (args, has_target) in [
            ("max_threads=128", false),
            (
                "launch=plan,max_threads=cfg::THREADS,target_registers_per_thread=cfg::REGS",
                true,
            ),
        ] {
            let text = expand(
                parse_quote! {unsafe fn k(x: Args) { run(x); }},
                syn::parse_str(args).unwrap(),
            )
            .unwrap()
            .to_string();
            let (cuda, rest) = text.split_once("extern \"gpu-kernel\"").unwrap();
            let (amd, cpu) = rest.split_once("extern \"C\"").unwrap();
            for entry in [cuda, amd] {
                assert!(entry.contains("LAUNCH_BOUNDS: max_threads={threads}"));
                assert_eq!(entry.contains("target_registers_per_thread={registers}"), has_target);
            }
            assert!(!cpu.contains("LAUNCH_BOUNDS"));
        }
    }

    #[test]
    fn typed_policy_is_host_only_and_disabled_entries_keep_their_guards() {
        let options = syn::parse_str("launch = crate::policy, work = crate::Work,").unwrap();
        let text = expand(
            parse_quote! {
                #[cfg(any())]
                pub unsafe fn entry(args: Args) { body(args); }
            },
            options,
        )
        .unwrap()
        .to_string();
        assert_eq!(text.matches("Option :: Some (crate :: policy)").count(), 1);
        assert_eq!(text.matches("pub const TYPED").count(), 4);
        assert!(text.contains("TypedKernel < Args , crate :: Work >"));
        // Bodies, shader wrapper/registration and descriptors keep the guard.
        assert_eq!(text.matches("cfg (any ())").count(), 10);
    }

    #[test]
    fn checked_cpu_entry_keeps_admission_out_of_device_code() {
        for (path, supplied) in [
            ("admit::<32>", "admit :: < 32 >"),
            ("self::admit::<32>", "self :: admit :: < 32 >"),
            ("super::admit::<32>", "super :: admit :: < 32 >"),
            ("crate::admit::<32>", "crate :: admit :: < 32 >"),
            ("::external::admit::<32>", ":: external :: admit :: < 32 >"),
        ] {
            let options = syn::parse_str(&format!("launch = crate::plan, admit = {path},")).unwrap();
            let text = expand(
                parse_quote! { #[cfg(any())] pub unsafe fn entry(args: Args) { body(args); } },
                options,
            )
            .unwrap()
            .to_string();
            let (devices, host) = text.rsplit_once("else {").unwrap();
            assert!(
                !devices.contains("dispatch_checked")
                    && !devices.contains("admit ::")
                    && !devices.contains("__clumsy_admission")
            );
            assert_eq!(host.matches("pub unsafe fn dispatch_checked").count(), 1);
            assert_eq!(host.matches(&format!("= {supplied} ;")).count(), 1);
            assert!(host.contains("super :: __clumsy_admission_entry (& args) ?"));
            assert!(host.contains("Result < :: core :: primitive :: u64"));
            assert!(host.contains("if work != 0"));
            assert!(host.contains("TYPED . dispatch (args)"));
            assert!(!host.contains("fn admit"));
            assert_eq!(host.matches("cfg (any ())").count(), 3);
        }
    }

    #[test]
    fn selection_filters_device_bodies_without_removing_host_or_descriptors() {
        let options = syn::parse_str("selection=clumsy_udiv_f64").unwrap();
        let text = expand(parse_quote! {pub unsafe fn entry(args:Args) {body(args);}}, options)
            .unwrap()
            .to_string();
        for feature in [
            "kernel-udiv",
            "dtype-f64",
            "selected-kernels",
            "selected-dtypes",
            "all-kernels",
            "all-dtypes",
        ] {
            assert_eq!(text.matches(&format!("feature = \"{feature}\"")).count(), 5);
        }
        assert_eq!(text.matches("body (args)").count(), 4);
        assert_eq!(text.matches("pub const TYPED").count(), 4);
        assert!(!text[text.rfind("extern \"C\"").unwrap()..].contains("selected-kernels"));
        for dtype in ["decimal128", "decimal512"] {
            let options = syn::parse_str(&format!("selection=clumsy_add_{dtype}")).unwrap();
            let text = expand(parse_quote! {pub unsafe fn entry(args:Args) {body(args);}}, options)
                .unwrap()
                .to_string();
            assert_eq!(text.matches("any ()").count(), 5);
            assert!(!text.contains("gpu-dtype"));
            assert!(!text.contains("selected-dtypes") && !text.contains("all-dtypes"));
            assert_eq!(text.matches("body (args)").count(), 4);
            assert_eq!(text.matches("pub const TYPED").count(), 4);
            assert!(!text[text.rfind("extern \"C\"").unwrap()..].contains("cfg (all"));
        }
        let options = syn::parse_str("selection=invalid").unwrap();
        assert!(expand(parse_quote! {unsafe fn entry(args:Args) {}}, options).is_err());
    }

    #[test]
    fn cuda_requirement_gates_only_the_cuda_body() {
        let options = syn::parse_str("cuda_requires=cfg(target_feature=\"sm_89\")").unwrap();
        let text = expand(parse_quote! {pub unsafe fn entry(args:Args) {body(args);}}, options)
            .unwrap()
            .to_string();
        assert_eq!(text.matches("cfg (target_feature = \"sm_89\")").count(), 1);
        let cuda = &text[text.find("extern \"ptx-kernel\"").unwrap()..text.find("extern \"gpu-kernel\"").unwrap()];
        assert!(
            text[..text.find("extern \"ptx-kernel\"").unwrap()]
                .ends_with("# [cfg (target_feature = \"sm_89\")] pub unsafe ")
        );
        assert!(!cuda.contains("sm_89"));
        assert_eq!(text.matches("body (args)").count(), 4);
        assert_eq!(text.matches("pub const TYPED").count(), 4);
        for invalid in [
            "cuda_requires=target_feature",
            "cuda_requires=all(target_feature=\"sm_89\")",
        ] {
            assert!(syn::parse_str::<KernelOptions>(invalid).is_err());
        }
        let twice = "cuda_requires=cfg(target_feature=\"sm_89\"),cuda_requires=cfg(target_feature=\"sm_80\")";
        assert!(syn::parse_str::<KernelOptions>(twice).is_err());
    }

    #[test]
    fn spirv_keeps_original_arguments_without_host_policy_or_native_launch_assembly() {
        let options = syn::parse_str(
            "launch=crate::host_plan,work=crate::HostWork,max_threads=128,target_registers_per_thread=128,selection=clumsy_copy_u32",
        )
        .unwrap();
        let text = expand(
            parse_quote! {pub unsafe fn copy(args: CopyArgs<u32>) { copy_body(&args); }},
            options,
        )
        .unwrap()
        .to_string();
        let shader = text
            .split_once("cfg (clumsy_spirv)")
            .unwrap()
            .1
            .split_once("else {")
            .unwrap()
            .0;
        assert!(shader.contains("pub unsafe fn copy (args : CopyArgs < u32 >)"));
        assert!(shader.contains("inline (always)"));
        // The zero-argument entry takes the export name and decodes the packet.
        assert!(shader.contains("export_name = \"copy\""));
        assert!(shader.contains("extern \"C\" fn __clumsy_shader_entry_copy ()"));
        assert!(shader.contains("Probe :: < CopyArgs < u32 > >"));
        assert_eq!(shader.matches("selected-kernels").count(), 3);
        assert!(shader.contains("copy_body (& args)"));
        assert!(shader.contains("selected-kernels"));
        assert!(shader.contains("TypedKernel < CopyArgs < u32 > , crate :: HostWork >"));
        assert!(shader.contains("from_raw (KERNEL)"));
        assert!(!shader.contains("host_plan"));
        assert!(!shader.contains("transmute"));
        assert!(!shader.contains("LAUNCH_BOUNDS"));
    }

    #[test]
    fn shader_registration_preserves_source_geometry_and_exclusion() {
        let function: syn::ItemFn = parse_quote! { pub unsafe fn entry(args: Args) { body(args); } };
        let text = expand(
            function.clone(),
            syn::parse_str("shader_workgroup=[WORKERS,1,1]").unwrap(),
        )
        .unwrap()
        .to_string();
        assert!(text.contains("__clumsy_spirv_entry_entry"));
        assert!(text.contains("[WORKERS , 1 , 1]"));
        assert!(text.contains("Probe :: < Args > :: BINDINGS"));
        let text = expand(
            function,
            syn::parse_str("shader_exclude=\"requires an exact two-dimensional grid\"").unwrap(),
        )
        .unwrap()
        .to_string();
        assert!(text.contains("__clumsy_spirv_excluded_entry"));
        assert!(!text.contains("__clumsy_shader_entry_entry"));
        assert_eq!(text.matches("body (args)").count(), 3);
        assert_eq!(text.matches("pub const TYPED").count(), 4);
        for invalid in [
            "shader_exclude=\"\"",
            "shader_exclude=\"reason\",shader_workgroup=[32,1,1]",
        ] {
            assert!(syn::parse_str::<KernelOptions>(invalid).is_err());
        }
    }

    #[test]
    fn invalid_policy_attributes_produce_diagnostics() {
        for attributes in [
            "work = Work",
            "launch = f, launch = g",
            "launch = f, work = W, work = X",
            "unknown = f",
            "launch = 3",
            "launch",
            "launch = f work = W",
        ] {
            assert!(syn::parse_str::<KernelOptions>(attributes).is_err(), "{attributes}");
        }
    }
}
