//! Production scalar entry helpers must preserve the operation's memory override.
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    memory::{
        Memory,
        ReadWrite,
        Writable,
    },
    ops::{
        BinaryOp,
        Fma,
        TernaryOp,
        UnaryOp,
    },
};
use clumsy_kernels::binary;
use clumsy_kernels::binary::arguments::BinaryArgs;
use clumsy_kernels::ternary::fma;
use clumsy_kernels::ternary::fma::FmaArgs;
use clumsy_kernels::unary;
use clumsy_kernels::unary::UnaryArgs;
use std::cell::Cell;

struct Workspace {
    _word: u32,
}
struct MemoryWords(Cell<usize>);
// Deliberately a representation-level test operation, not decimal addition.
// The scalar body traps; each output word sums the corresponding input words.
macro_rules! operation {($trait:ident;$($arg:ident),+) => {
    impl<const N:usize> $trait<BigDecimal<N>> for MemoryWords {
        type Output=BigDecimal<N>;type Scratch=Workspace;
        fn scalar(&self,$($arg:BigDecimal<N>),+)->Self::Output {
            $(let _=$arg;)+ panic!("entrypoint discarded the memory override")
        }
        unsafe fn scalar_into<A:Writable>(&self,$($arg:impl Memory<BigDecimal<N>>,)+
            output:impl Memory<BigDecimal<N>,Access=A>,scratch:impl Memory<Workspace,Access=ReadWrite>) {
            self.0.set(self.0.get()+1);
            $(let $arg=$arg.cast::<u32>();)+
            let output=output.cast::<u32>();let scratch=scratch.cast::<u32>();
            for i in 0..N+1 {
                let mut value=0u32;
                $(value=value.wrapping_add(unsafe {$arg.clone().offset_elements(i).load::<u32>()});)+
                unsafe {scratch.store(value);output.clone().offset_elements(i).store(scratch.load::<u32>());}
            }
        }
    }
};}
operation!(UnaryOp;a);
operation!(BinaryOp;a,b);
operation!(TernaryOp;a,b,c);
fn words<const N: usize>(value: &BigDecimal<N>) -> Vec<u32> {
    value
        .coefficient()
        .limbs
        .iter()
        .copied()
        .chain([value.scale() as u32])
        .collect()
}
fn entries<const N: usize>() {
    let input: Vec<_> = (0..40)
        .map(|i| {
            BigDecimal::from_parts(
                BigInteger::<N> {
                    limbs: core::array::from_fn(|j| (i as u32 + 1).wrapping_mul(0x8123_4567).wrapping_add(j as u32)),
                },
                i * -7,
            )
        })
        .collect();
    let guard = BigDecimal::<N>::from_parts(BigInteger::from(987i32), -20);
    for count in [0, 1, 15] {
        for kind in 0..3 {
            let dims = [3, 5];
            let strides = if kind == 0 { [5, 1] } else { [7, 1] };
            // The nonempty strided cases have a full 3x5 logical shape.
            if kind != 0 && count != 15 {
                continue;
            }
            let axes = [3u64, 5, strides[0] as u64, 1];
            let binary_axes = [3u64, 5, strides[0] as u64, 1, 0, 1];
            let ternary_axes = [3u64, 5, strides[0] as u64, 1, 0, 1, 0, 0];
            let op = MemoryWords(Cell::new(0));
            let mut output = vec![guard; count + 2];
            let src = input.as_ptr().wrapping_add(1);
            let dest = output.as_mut_ptr().wrapping_add(1);
            let unary = UnaryArgs::new(src, dest, count, ());
            let unary = match kind {
                1 => unary.with_inline(clumsy_compute::element::packet::Axes::<4>::inline(
                    &dims,
                    [&strides],
                    clumsy_compute::element::packet::Dividers::CountAndSpans,
                )),
                2 => unary.with_strides(axes.as_ptr(), 2),
                _ => unary,
            };
            unsafe {
                if kind == 0 {
                    unary::map_contiguous(&op, &unary);
                } else {
                    unary::map_strided(&op, &unary);
                }
            }
            for at in 0..count {
                assert_eq!(
                    words(&output[at + 1]),
                    words(&input[1 + (at / 5) * strides[0] as usize + at % 5])
                );
            }
            let binary = BinaryArgs::new(src, input.as_ptr(), dest, count);
            let binary = match kind {
                1 => binary.with_inline(clumsy_compute::element::packet::Axes::<5>::inline(
                    &dims,
                    [&strides, &[0, 1]],
                    clumsy_compute::element::packet::Dividers::Count,
                )),
                2 => binary.with_strides(binary_axes.as_ptr(), 2),
                _ => binary,
            };
            unsafe {
                binary::map_selected(&op, &binary);
            }
            for at in 0..count {
                let a = words(&input[1 + (at / 5) * strides[0] as usize + at % 5]);
                let b = words(&input[if kind == 0 { at } else { at % 5 }]);
                assert_eq!(
                    words(&output[at + 1]),
                    a.into_iter().zip(b).map(|(a, b)| a.wrapping_add(b)).collect::<Vec<_>>()
                );
            }
            let fma = FmaArgs::new(src, input.as_ptr(), input.as_ptr(), dest, count, Fma::default());
            let fma = match kind {
                1 => fma.with_inline(
                    clumsy_compute::element::packet::Axes::<6>::try_prepared::<3>(&ternary_axes, 2, count).unwrap(),
                ),
                2 => fma.with_strides(ternary_axes.as_ptr(), 2),
                _ => fma,
            };
            unsafe {
                fma::map(&op, &fma);
            }
            for at in 0..count {
                let a = words(&input[1 + (at / 5) * strides[0] as usize + at % 5]);
                let b = words(&input[if kind == 0 { at } else { at % 5 }]);
                let c = words(&input[if kind == 0 { at } else { 0 }]);
                assert_eq!(
                    words(&output[at + 1]),
                    a.into_iter()
                        .zip(b)
                        .zip(c)
                        .map(|((a, b), c)| a.wrapping_add(b).wrapping_add(c))
                        .collect::<Vec<_>>()
                );
            }
            assert_eq!(op.0.get(), count * 3);
            assert_eq!(words(&output[0]), words(&guard));
            assert_eq!(words(&output[count + 1]), words(&guard));
        }
    }
}
#[test]
fn decimal_scalar_entrypoints_dispatch_directly_into_output() {
    entries::<3>();
    entries::<15>();
}
