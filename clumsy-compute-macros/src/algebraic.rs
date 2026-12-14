//! Function-scoped arithmetic rewriting, adapted from reassoc-macros/src/rewrite.rs.
// Copyright (C) 2026 Michael Bryniarski. 0BSD; see ../LICENSE-reassoc.txt.
// Upstream: https://github.com/northbymidwest/reassoc
// Revision: 2c0a77a002c251e1bacd0da659637545327d39fe
// Scope configuration, tracing, macro-argument and method rewriting are omitted.

use proc_macro2::Span;
use syn::spanned::Spanned;
use syn::visit_mut::{
    self,
    VisitMut,
};
use syn::{
    BinOp,
    Expr,
    ItemFn,
    UnOp,
    parse_quote_spanned,
};

pub fn rewrite(mut function: ItemFn) -> syn::Result<ItemFn> {
    if let Some(token) = function.sig.constness {
        return Err(syn::Error::new_spanned(
            token,
            "algebraic arithmetic requires a non-const function; remove the attribute",
        ));
    }
    Rewriter.visit_block_mut(&mut function.block);
    Ok(function)
}

struct Rewriter;
impl VisitMut for Rewriter {
    // Nested items have their own scope; const positions cannot call runtime dispatch.
    fn visit_item_mut(&mut self, _: &mut syn::Item) {}
    fn visit_type_mut(&mut self, _: &mut syn::Type) {}
    fn visit_expr_repeat_mut(&mut self, repeat: &mut syn::ExprRepeat) {
        self.visit_expr_mut(&mut repeat.expr);
    }
    fn visit_generic_argument_mut(&mut self, arg: &mut syn::GenericArgument) {
        if !matches!(arg, syn::GenericArgument::Const(_)) {
            visit_mut::visit_generic_argument_mut(self, arg);
        }
    }
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if matches!(expr, Expr::Macro(_) | Expr::Const(_)) {
            return;
        }
        visit_mut::visit_expr_mut(self, expr);
        reparen_tight_positions(expr);
        let Expr::Binary(binary) = expr else { return };
        let Some((name, compound)) = dispatch(&binary.op) else {
            return;
        };
        // Keep integer constants visible to rustc's overflow lint and inference.
        if is_non_float_constant(&binary.left) || is_non_float_constant(&binary.right) {
            return;
        }
        let span = binary.op.span();
        let Expr::Binary(binary) = core::mem::replace(expr, Expr::PLACEHOLDER) else {
            unreachable!()
        };
        let left = *binary.left;
        let right = *binary.right;
        let name = syn::Ident::new(name, span);
        let function: Expr = parse_quote_spanned!(span=> ::clumsy_compute::__algebraic::#name);
        if !compound {
            *expr = Expr::Call(syn::ExprCall {
                attrs: binary.attrs,
                func: Box::new(function),
                paren_token: syn::token::Paren(span),
                args: [unparen_argument(left), unparen_argument(right)].into_iter().collect(),
            });
        } else if !is_place_expr(&left) {
            *expr = Expr::Verbatim(
                syn::Error::new_spanned(left, "invalid left-hand side of compound assignment").into_compile_error(),
            );
        } else {
            // Primitive compound assignment evaluates RHS before its destination.
            // Match preserves RHS temporary lifetimes until the assignment finishes;
            // borrowing the place once preserves indexed/deref side effects.
            let rhs = syn::Ident::new("__clumsy_algebraic_rhs", Span::mixed_site());
            let attrs = binary.attrs;
            *expr = parse_quote_spanned!(span=>
                #(#attrs)* ::clumsy_compute::__algebraic::unit(match (#right,) {
                    (#rhs,) => {
                        #[allow(static_mut_refs)]
                        #function(&mut #left, #rhs)
                    }
                })
            );
        }
    }
}

// Operator grouping is redundant at a generated call-argument boundary.
fn unparen_argument(mut expr: Expr) -> Expr {
    loop {
        expr = match expr {
            Expr::Paren(inner) if inner.attrs.is_empty() => *inner.expr,
            Expr::Group(inner) if inner.attrs.is_empty() => *inner.expr,
            expr => return expr,
        };
    }
}

fn dispatch(op: &BinOp) -> Option<(&'static str, bool)> {
    Some(match op {
        BinOp::Add(_) => ("add", false),
        BinOp::Sub(_) => ("sub", false),
        BinOp::Mul(_) => ("mul", false),
        BinOp::Div(_) => ("div", false),
        BinOp::Rem(_) => ("rem", false),
        BinOp::AddAssign(_) => ("add_assign", true),
        BinOp::SubAssign(_) => ("sub_assign", true),
        BinOp::MulAssign(_) => ("mul_assign", true),
        BinOp::DivAssign(_) => ("div_assign", true),
        BinOp::RemAssign(_) => ("rem_assign", true),
        _ => return None,
    })
}

// Preserve precedence when macro_rules! expression fragments are re-emitted.
fn reparen_tight_positions(expr: &mut Expr) {
    let slot = match expr {
        Expr::Call(c) => &mut *c.func,
        Expr::MethodCall(m) => &mut *m.receiver,
        Expr::Field(f) => &mut *f.base,
        Expr::Index(i) => &mut *i.expr,
        Expr::Try(t) => &mut *t.expr,
        Expr::Await(a) => &mut *a.base,
        Expr::Cast(c) => &mut *c.expr,
        Expr::Unary(u) => &mut *u.expr,
        Expr::Reference(r) => &mut *r.expr,
        _ => return,
    };
    if !matches!(slot, Expr::Group(_)) {
        return;
    }
    let mut inner = core::mem::replace(slot, Expr::PLACEHOLDER);
    while let Expr::Group(group) = inner {
        if !group.attrs.is_empty() {
            inner = Expr::Group(group);
            break;
        }
        inner = *group.expr;
    }
    *slot = if matches!(
        inner,
        Expr::Closure(_)
            | Expr::Binary(_)
            | Expr::Unary(_)
            | Expr::Cast(_)
            | Expr::Range(_)
            | Expr::Assign(_)
            | Expr::Let(_)
            | Expr::Return(_)
            | Expr::Break(_)
            | Expr::Continue(_)
            | Expr::Yield(_)
            | Expr::Reference(_)
            | Expr::RawAddr(_)
    ) {
        Expr::Paren(syn::ExprParen {
            attrs: Vec::new(),
            paren_token: syn::token::Paren::default(),
            expr: Box::new(inner),
        })
    } else {
        inner
    };
}

fn unparen_all(mut expr: &Expr) -> &Expr {
    loop {
        expr = match expr {
            Expr::Group(inner) => &inner.expr,
            Expr::Paren(inner) => &inner.expr,
            expr => return expr,
        };
    }
}
fn is_place_expr(expr: &Expr) -> bool {
    match unparen_all(expr) {
        Expr::Path(_) | Expr::Field(_) | Expr::Index(_) | Expr::Macro(_) => true,
        Expr::Unary(unary) => matches!(unary.op, UnOp::Deref(_)),
        _ => false,
    }
}
fn is_non_float_constant(expr: &Expr) -> bool {
    match unparen_all(expr) {
        Expr::Lit(lit) => match &lit.lit {
            syn::Lit::Float(_) => false,
            syn::Lit::Int(int) => !int
                .suffix()
                .strip_prefix('f')
                .is_some_and(|width| !width.is_empty() && width.bytes().all(|b| b.is_ascii_digit())),
            _ => true,
        },
        Expr::Cast(cast) => is_integer_type(&cast.ty),
        Expr::Unary(unary) => matches!(unary.op, UnOp::Neg(_)) && is_non_float_constant(&unary.expr),
        Expr::Binary(binary) => {
            matches!(dispatch(&binary.op), Some((_, false)))
                && is_non_float_constant(&binary.left)
                && is_non_float_constant(&binary.right)
        }
        _ => false,
    }
}
fn is_integer_type(mut ty: &syn::Type) -> bool {
    loop {
        ty = match ty {
            syn::Type::Group(inner) => &inner.elem,
            syn::Type::Paren(inner) => &inner.elem,
            _ => break,
        };
    }
    matches!(ty, syn::Type::Path(path) if path.qself.is_none()
        && path.path.get_ident().is_some_and(|name|
            ["i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128", "usize"]
                .iter().any(|integer| name == integer)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use quote::ToTokens;

    #[test]
    fn rejects_const_functions_and_invalid_assignment_destinations() {
        let function = syn::parse_quote!(
            const fn f(a: f32) -> f32 {
                a + a
            }
        );
        assert!(rewrite(function).is_err());
        let function = syn::parse_quote!(
            fn f(a: f32, b: f32) {
                (a + b) += a;
            }
        );
        let tokens = rewrite(function).unwrap().into_token_stream().to_string();
        assert!(tokens.contains("invalid left-hand side of compound assignment"));
    }
}
