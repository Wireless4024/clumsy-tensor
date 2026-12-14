//! Compute-only device VJP qualification, not production Tensor CUDA autograd.
//! Six fixture entries; evaluation variant remains a runtime kernel parameter.
#![no_std]
#![feature(abi_ptx, stmt_expr_attributes)]
use clumsy_compute::{
    BF16,
    Cast,
    Contiguous,
    F8E4M3FN,
    F8E5M2,
    F16,
    RawTensor,
    memory::MemoryValue,
    ops::*,
};

#[inline(always)]
unsafe fn map<T: MemoryValue, G: MemoryValue>(
    op: impl UnaryBackward<T, Output = T, InputGrad = G, OutputGrad = G>,
    input: *const T,
    seed: *const G,
    output: *mut G,
    n: usize,
) {
    let output = RawTensor::from_raw_parts_mut(output, Contiguous::new(n));
    op.unswitch(
        #[inline(always)]
        |op| unsafe {
            output.generate(
                #[inline(always)]
                |i| {
                    let x = input.add(i).read();
                    op.backward(x, op.scalar(x), seed.add(i).read())
                },
            );
        },
    );
}
macro_rules! choices {
    ($kind:ident,$v:ident,$input:ident,$seed:ident,$output:ident,$n:ident,$ty:ty,$grad:ty) => {{
        macro_rules! run {
            ($op:expr) => {
                unsafe { map($op, $input, $seed, $output, $n) }
            };
        }
        match $kind {
            0 => run!(Identity),
            1 => run!(Neg),
            2 => run!(Abs),
            3 => run!(Sqr),
            4 => run!(Cube),
            5 => run!(Relu),
            6 => run!(Sign),
            7 => run!(Ceil),
            8 => run!(Floor),
            9 => run!(Round::default()),
            10 => run!(Sqrt(if $v == 0 { Policy::Full } else { Policy::Approx })),
            11 => run!(Rsqrt(Policy::Full)),
            12 => run!(Recip::default()),
            13 => run!(Exp),
            14 => run!(Log),
            15 => run!(Sigmoid::new(match $v {
                0 => SigmoidVariant::Native,
                1 => SigmoidVariant::Accurate,
                _ => panic!("variant"),
            })),
            16 => run!(Silu::new(match $v {
                0 => SiluVariant::Native,
                1 => SiluVariant::Accurate,
                _ => panic!("variant"),
            })),
            17 => run!(Tanh::new(match $v {
                0 => TanhVariant::Native,
                1 => TanhVariant::Accurate,
                _ => panic!("variant"),
            })),
            18 => run!(Gelu::new(match $v {
                0 => GeluVariant::Full,
                1 => GeluVariant::Tanh,
                2 => GeluVariant::Quick,
                _ => panic!("variant"),
            })),
            21 => run!(UPowf(2.5 as $grad)),
            22 => run!(UPowi(3)),
            23 => run!(UAdd(0.75f32.conv::<$ty>())),
            24 => run!(USub(0.75f32.conv::<$ty>())),
            25 => run!(UMul(0.75f32.conv::<$ty>())),
            26 => run!(UDiv(0.75f32.conv::<$ty>())),
            _ => panic!("operation"),
        }
    }};
}
macro_rules! entry {
    ($name:ident,$ty:ty,$grad:ty $(,$wide:ident)?) => {
        /// # Safety
        /// Readable input/seed and disjoint writable output have n values,
        /// remain live, and meet the operation's numerical domain. Launch is 1D.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(input:*const $ty,seed:*const $grad,output:*mut $grad,n:usize,kind:u32,variant:u8) {
            entry!(@trig $($wide,)? kind,input,seed,output,n);
            choices!(kind,variant,input,seed,output,n,$ty,$grad);
        }
    };
    (@trig wide,$kind:ident,$input:ident,$seed:ident,$output:ident,$n:ident) => {
        if $kind==19 {unsafe {map(Sin,$input,$seed,$output,$n)};return;}
        if $kind==20 {unsafe {map(Cos,$input,$seed,$output,$n)};return;}
    };
    (@trig $kind:ident,$input:ident,$seed:ident,$output:ident,$n:ident) => {};
}
entry!(vjp_f32, f32, f32, wide);
entry!(vjp_f64, f64, f64, wide);
entry!(vjp_f16, F16, f32);
entry!(vjp_bf16, BF16, f32);
entry!(vjp_e4m3, F8E4M3FN, f32);
entry!(vjp_e5m2, F8E5M2, f32);
