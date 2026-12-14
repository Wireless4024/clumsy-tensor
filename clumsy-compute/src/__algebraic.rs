//! Numeric dispatch used only by the algebraic expression attribute.
// Adapted from reassoc's __private/ops.rs, __private/traits.rs and impls/{float,int}.rs.
// Copyright (C) 2026 Michael Bryniarski. 0BSD; see ../LICENSE-reassoc.txt.
// Upstream: https://github.com/northbymidwest/reassoc
// Revision: 2c0a77a002c251e1bacd0da659637545327d39fe
// Downstream type opt-ins, reductions and const dispatch are not included.

mod sealed {
    pub trait Sealed {}
}

// One numeric candidate keeps unsuffixed literals tied to the result type before
// fallback. No dispatch tags are needed without upstream's custom-type blankets.
pub trait Number: sealed::Sealed + Copy {
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn div(self, rhs: Self) -> Self;
    fn rem(self, rhs: Self) -> Self;
}
// The attribute always rewrites; `strict-math` keeps the float dispatch ordinary.
macro_rules! floats {
    ($($ty:ty),+) => {$(
        impl sealed::Sealed for $ty {}
        #[cfg(not(feature = "strict-math"))]
        impl Number for $ty {
            #[inline(always)] fn add(self, rhs: Self) -> Self { self.algebraic_add(rhs) }
            #[inline(always)] fn sub(self, rhs: Self) -> Self { self.algebraic_sub(rhs) }
            #[inline(always)] fn mul(self, rhs: Self) -> Self { self.algebraic_mul(rhs) }
            #[inline(always)] fn div(self, rhs: Self) -> Self { self.algebraic_div(rhs) }
            #[inline(always)] fn rem(self, rhs: Self) -> Self { self.algebraic_rem(rhs) }
        }
        #[cfg(feature = "strict-math")]
        impl Number for $ty {
            #[inline(always)] fn add(self, rhs: Self) -> Self { self + rhs }
            #[inline(always)] fn sub(self, rhs: Self) -> Self { self - rhs }
            #[inline(always)] fn mul(self, rhs: Self) -> Self { self * rhs }
            #[inline(always)] fn div(self, rhs: Self) -> Self { self / rhs }
            #[inline(always)] fn rem(self, rhs: Self) -> Self { self % rhs }
        }
    )+};
}
floats!(f32, f64);
macro_rules! integers {
    ($($ty:ty),+) => {$(
        impl sealed::Sealed for $ty {}
        impl Number for $ty {
            #[inline(always)] #[track_caller] fn add(self, rhs: Self) -> Self { self + rhs }
            #[inline(always)] #[track_caller] fn sub(self, rhs: Self) -> Self { self - rhs }
            #[inline(always)] #[track_caller] fn mul(self, rhs: Self) -> Self { self * rhs }
            #[inline(always)] #[track_caller] fn div(self, rhs: Self) -> Self { self / rhs }
            #[inline(always)] #[track_caller] fn rem(self, rhs: Self) -> Self { self % rhs }
        }
    )+};
}
integers!(i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);

// Output is a type parameter rather than an associated type so expected types
// propagate into unsuffixed literals, including `let mut sum = 0.0` in a dot product.
macro_rules! operator {
    ($op:ident, $method:ident, $assign_method:ident $(, $packed_op:tt)?) => {
        pub trait $op<Lhs, Output> {
            fn apply(self, lhs: Lhs) -> Output;
        }
        impl<N: Number> $op<N, N> for N {
            #[inline(always)]
            #[track_caller]
            fn apply(self, lhs: N) -> N {
                Number::$method(lhs, self)
            }
        }
        // Forward only the pack's existing binary operators; keep their target
        // lowering and per-operation half rounding rather than widening the lanes.
        $(impl $op<crate::F16x2, crate::F16x2> for crate::F16x2 {
            #[inline(always)]
            fn apply(self, lhs: Self) -> Self { lhs $packed_op self }
        })?
        impl<N: Copy + $op<N, N>> $op<N, N> for &N {
            #[inline(always)]
            #[track_caller]
            fn apply(self, lhs: N) -> N {
                $op::apply(*self, lhs)
            }
        }
        impl<N: Copy + $op<N, N>> $op<&N, N> for N {
            #[inline(always)]
            #[track_caller]
            fn apply(self, lhs: &N) -> N {
                $op::apply(self, *lhs)
            }
        }
        impl<N: Copy + $op<N, N>> $op<&N, N> for &N {
            #[inline(always)]
            #[track_caller]
            fn apply(self, lhs: &N) -> N {
                $op::apply(*self, *lhs)
            }
        }
        #[inline(always)]
        #[track_caller]
        pub fn $method<A, B: $op<A, O>, O>(a: A, b: B) -> O {
            $op::apply(b, a)
        }

        // Only primitive-value RHS has the native RHS-first evaluation order.
        // A reference RHS uses trait assignment (LHS first); require explicit
        // dereferencing rather than silently changing observable side effects.
        #[inline(always)]
        #[track_caller]
        pub fn $assign_method<N: Number>(a: &mut N, b: N) {
            *a = Number::$method(*a, b);
        }
    };
}
operator!(AddRhs, add, add_assign, +);
operator!(SubRhs, sub, sub_assign, -);
operator!(MulRhs, mul, mul_assign, *);
operator!(DivRhs, div, div_assign, /);
operator!(RemRhs, rem, rem_assign);

// Keep rewritten compound assignments call-shaped, preserving statement semicolons.
#[inline(always)]
pub const fn unit(_: ()) {}
