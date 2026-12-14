//! Production narrow arithmetic consumers; compile separately from compute, without LTO.
#![no_std]
#![allow(unsafe_op_in_unsafe_fn)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, asm_experimental_arch))]
use clumsy_compute::{
    BF16,
    BF16x2,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E4M3FNx4,
    F8E5M2,
    F8E5M2x2,
    F8E5M2x4,
    F16,
    F16x2,
    FusedMulAdd,
    Simd128,
    memory::{
        Global,
        Memory,
    },
    ops::{
        Add,
        BinaryOp,
        Div,
        Fma,
        Mul,
        Sub,
        TernaryOp,
        UnaryOp,
    },
};

#[cfg(target_arch = "nvptx64")]
mod gpu {
    use super::*;
    #[inline(always)]
    fn index() -> usize {
        let (t, b, d): (u32, u32, u32);
        unsafe {
            core::arch::asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x; mov.u32 {d}, %ntid.x;",t=out(reg32)t,b=out(reg32)b,d=out(reg32)d,options(pure,nomem,nostack));
        }
        t as usize + b as usize * d as usize
    }
    macro_rules! math {
        ($name:ident,$ty:ty) => {
            #[unsafe(no_mangle)]
            pub unsafe extern "ptx-kernel" fn $name(
                a: *const $ty,
                b: *const $ty,
                c: *const $ty,
                d: *mut $ty,
                n: u32,
                stride: u32,
            ) {
                let i = index();
                let n = n as usize;
                let stride = stride as usize;
                let width = 16 / core::mem::size_of::<$ty>();
                let aa = Global::from(a);
                let bb = Global::from(b);
                let cc = Global::from(c);
                let dd = Global::from(d);
                if i < n / width {
                    let j = i * width;
                    let x = Simd128::<$ty>::load(&aa.offset_elements(j));
                    let y = Simd128::<$ty>::load(&bb.offset_elements(j));
                    let z = Simd128::<$ty>::load(&cc.offset_elements(j));
                    Simd128::<$ty>::from_buffer(Fma::default().vector128(x, y, z))
                        .store(&dd.offset_elements(j));
                    Simd128::<$ty>::from_buffer(<Add as BinaryOp<$ty>>::vector128(&Add, x, y))
                        .store(&dd.offset_elements(stride + j));
                    Simd128::<$ty>::from_buffer(Sub.vector128(x, y)).store(&dd.offset_elements(2 * stride + j));
                    Simd128::<$ty>::from_buffer(Mul.vector128(x, y)).store(&dd.offset_elements(3 * stride + j));
                    Simd128::<$ty>::from_buffer(Div::default().vector128(x, y))
                        .store(&dd.offset_elements(4 * stride + j));
                    Simd128::<$ty>::from_buffer((|v: $ty| -v).vector128(x))
                        .store(&dd.offset_elements(5 * stride + j));
                    x.map(|v| v.abs())
                        .store(&dd.offset_elements(6 * stride + j));
                    x.mul_add(y, z).store(&dd.offset_elements(7 * stride + j));
                }
                if i < n % width {
                    let j = n / width * width + i;
                    let x = aa.get(j);
                    let y = bb.get(j);
                    let z = cc.get(j);
                    dd.set(j, x.mul_add(y, z));
                    dd.set(stride + j, x + y);
                    dd.set(2 * stride + j, x - y);
                    dd.set(3 * stride + j, x * y);
                    dd.set(4 * stride + j, x / y);
                    dd.set(5 * stride + j, -x);
                    dd.set(6 * stride + j, x.abs());
                    dd.set(7 * stride + j, x.mul_add(y, z));
                }
            }
        };
    }
    math!(half, F16);
    math!(bfloat, BF16);
    math!(e4, F8E4M3FN);
    math!(e5, F8E5M2);
    math!(half2, F16x2);
    math!(bfloat2, BF16x2);
    math!(e4x2, F8E4M3FNx2);
    math!(e5x2, F8E5M2x2);
    math!(e4x4, F8E4M3FNx4);
    math!(e5x4, F8E5M2x4);
    // Isolate FMA from the eight-operation stress consumer above.
    macro_rules! only {
        ($name:ident,$ty:ty,$operation:literal) => {
            #[unsafe(no_mangle)]
            pub unsafe extern "ptx-kernel" fn $name(
                a: *const $ty,
                b: *const $ty,
                c: *const $ty,
                d: *mut $ty,
                n: u32,
                _stride: u32,
            ) {
                let i = index();
                let n = n as usize;
                let width = 16 / core::mem::size_of::<$ty>();
                let aa = Global::from(a);
                let bb = Global::from(b);
                let cc = Global::from(c);
                let dd = Global::from(d);
                if i < n / width {
                    let j = i * width;
                    let x = Simd128::<$ty>::load(&aa.offset_elements(j));
                    let y = Simd128::<$ty>::load(&bb.offset_elements(j));
                    let z = Simd128::<$ty>::load(&cc.offset_elements(j));
                    let v = if $operation {
                        Simd128::<$ty>::from_buffer(Fma::default().vector128(x, y, z))
                    } else {
                        x.mul_add(y, z)
                    };
                    v.store(&dd.offset_elements(j));
                }
                if i < n % width {
                    let j = n / width * width + i;
                    dd.set(j,
                        aa.get(j)
                            .mul_add(bb.get(j), cc.get(j)),
                    );
                }
            }
        };
    }
    only!(fma_half, F16, true);
    only!(packet_half, F16, false);
    only!(fma_bfloat, BF16, true);
    only!(packet_bfloat, BF16, false);
    only!(fma_e4, F8E4M3FN, true);
    only!(packet_e4, F8E4M3FN, false);
    only!(fma_e5, F8E5M2, true);
    only!(packet_e5, F8E5M2, false);
    only!(fma_half2, F16x2, true);
    only!(packet_half2, F16x2, false);
    only!(fma_bfloat2, BF16x2, true);
    only!(packet_bfloat2, BF16x2, false);
    only!(fma_e4x2, F8E4M3FNx2, true);
    only!(packet_e4x2, F8E4M3FNx2, false);
    only!(fma_e5x2, F8E5M2x2, true);
    only!(packet_e5x2, F8E5M2x2, false);
    only!(fma_e4x4, F8E4M3FNx4, true);
    only!(packet_e4x4, F8E4M3FNx4, false);
    only!(fma_e5x4, F8E5M2x4, true);
    only!(packet_e5x4, F8E5M2x4, false);
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn half2_leaf(a: u32, b: u32, c: u32, out: *mut u32) {
        out.write(
            F16x2::from_bits(a)
                .mul_add(F16x2::from_bits(b), F16x2::from_bits(c))
                .to_bits(),
        );
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn half2_control(a: u32, b: u32, c: u32, out: *mut u32) {
        let v: u32;
        core::arch::asm!("fma.rn.f16x2 {v},{a},{b},{c};",v=out(reg32)v,a=in(reg32)a,b=in(reg32)b,c=in(reg32)c,options(pure,nomem,nostack));
        out.write(v);
    }
}
#[cfg(not(any(target_arch = "nvptx64", target_arch = "amdgpu")))]
mod cpu {
    use super::*;
    use clumsy_compute::{
        Simd256,
        Simd512,
    };
    macro_rules! leaf {
        ($name:ident,$ty:ty,$packet:ident,$method:ident) => {
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $name(a: *const $ty, b: *const $ty, c: *const $ty, d: *mut $ty) {
                let x = $packet::<$ty>::load(&Global::from(a));
                let y = $packet::<$ty>::load(&Global::from(b));
                let z = $packet::<$ty>::load(&Global::from(c));
                $packet::<$ty>::from_buffer(Fma.$method(x, y, z)).store(&Global::from(d));
            }
        };
    }
    leaf!(half128, F16, Simd128, vector128);
    leaf!(half256, F16, Simd256, vector256);
    leaf!(half512, F16, Simd512, vector512);
    leaf!(bfloat128, BF16, Simd128, vector128);
    leaf!(bfloat256, BF16, Simd256, vector256);
    leaf!(bfloat512, BF16, Simd512, vector512);
    leaf!(e4_128, F8E4M3FN, Simd128, vector128);
    leaf!(e4_256, F8E4M3FN, Simd256, vector256);
    leaf!(e4_512, F8E4M3FN, Simd512, vector512);
    leaf!(e5_128, F8E5M2, Simd128, vector128);
    leaf!(e5_256, F8E5M2, Simd256, vector256);
    leaf!(e5_512, F8E5M2, Simd512, vector512);
    leaf!(pair128, F16x2, Simd128, vector128);
    leaf!(pair256, F16x2, Simd256, vector256);
    leaf!(pair512, F16x2, Simd512, vector512);
}
