//! Scalar expansion of the compute-owned derivative recipe vocabulary.
use proc_macro2::{
    Group,
    Ident,
    TokenStream,
    TokenTree,
};

pub fn scalar(tokens: TokenStream) -> TokenStream {
    let mut tokens = tokens.into_iter().peekable();
    let mut output = TokenStream::new();
    while let Some(token) = tokens.next() {
        let token = match token {
            TokenTree::Group(group) => {
                let mut scalar = Group::new(group.delimiter(), self::scalar(group.stream()));
                scalar.set_span(group.span());
                TokenTree::Group(scalar)
            }
            TokenTree::Punct(ref punct)
                if punct.as_char() == '.'
                    && matches!(tokens.peek(),Some(TokenTree::Ident(ident)) if ident=="await") =>
            {
                tokens.next();
                continue;
            }
            TokenTree::Ident(ref ident) if ident == "async" => continue,
            TokenTree::Ident(ident) => {
                let name = ident.to_string();
                let scalar = match name.as_str() {
                    "AsyncUnaryVjpAlgebra" => "UnaryVjpAlgebra",
                    "AsyncUnaryVjpRecipe" => "UnaryVjpRecipe",
                    "AsyncRowVjpAlgebra" => "RowVjpAlgebra",
                    "AsyncFnOnce" => "FnOnce",
                    "async_zero_slope" => "zero_slope",
                    "async_f32" => "f32",
                    "async_f64" => "f64",
                    "async_softmax" => "softmax",
                    "async_inverse_std" => "inverse_std",
                    "async_normalized" => "normalized",
                    "async_norm_input" => "norm_input",
                    _ => &name,
                };
                TokenTree::Ident(Ident::new(scalar, ident.span()))
            }
            token => token,
        };
        output.extend([token]);
    }
    output
}
