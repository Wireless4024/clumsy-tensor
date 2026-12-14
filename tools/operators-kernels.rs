//! Real compute consumers, built separately without LTO. No tensor executor.
#![no_std]
#![allow(unsafe_op_in_unsafe_fn)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, asm_experimental_arch))]
use clumsy_compute::{
    Simd128,
    memory::{
        Global,
        Memory,
    },
    ops::*,
};

clumsy_compute::__cfg_if! {
    if #[cfg(target_arch="nvptx64")] {
        #[inline(always)] fn index()->usize {
            let (t,b,d):(u32,u32,u32);
            unsafe{core::arch::asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x; mov.u32 {d}, %ntid.x;",
                t=out(reg32)t,b=out(reg32)b,d=out(reg32)d,options(pure,nomem,nostack));}
            t as usize+b as usize*d as usize
        }
        macro_rules! gpu {
            ($name:ident,$t:ty,$op:ident;[$a:ident,$b:ident,$c:ident];$($arg:ident),+) => {
                #[unsafe(no_mangle)] pub unsafe extern "ptx-kernel" fn $name($a:*const $t,$b:*const $t,$c:*const $t,d:*mut $t,n:u32) {
                    let _=($a,$b,$c);let i=index();let n=n as usize;let count=16/core::mem::size_of::<$t>();
                    if i<n/count {
                        let values=$op.vector128($(Global::from($arg).offset_elements(i*count).load::<Simd128<$t>>()),+);
                        Global::from(d).offset_elements(i*count).store(Simd128::<$t>::from_buffer(values));
                    }
                    if i<n%count {
                        let j=n/count*count+i;
                        Global::from(d).set(j, $op.scalar($(Global::from($arg).get(j)),+));
                    }
                }
            };
        }
        gpu!(add_f32,f32,Add;[a,b,c];a,b);gpu!(sub_f32,f32,Sub;[a,b,c];a,b);gpu!(mul_f32,f32,Mul;[a,b,c];a,b);gpu!(div_f32,f32,Div;[a,b,c];a,b);
        gpu!(neg_f32,f32,Neg;[a,b,c];a);gpu!(fma_f32,f32,Fma;[a,b,c];a,b,c);
        gpu!(add_f64,f64,Add;[a,b,c];a,b);gpu!(sub_f64,f64,Sub;[a,b,c];a,b);gpu!(mul_f64,f64,Mul;[a,b,c];a,b);gpu!(div_f64,f64,Div;[a,b,c];a,b);
        gpu!(neg_f64,f64,Neg;[a,b,c];a);gpu!(fma_f64,f64,Fma;[a,b,c];a,b,c);
        gpu!(add_u32,u32,Add;[a,b,c];a,b);gpu!(sub_u32,u32,Sub;[a,b,c];a,b);gpu!(mul_u32,u32,Mul;[a,b,c];a,b);gpu!(div_u32,u32,Div;[a,b,c];a,b);
        gpu!(and_u32,u32,BitAnd;[a,b,c];a,b);gpu!(or_u32,u32,BitOr;[a,b,c];a,b);gpu!(xor_u32,u32,BitXor;[a,b,c];a,b);gpu!(not_u32,u32,Not;[a,b,c];a);
        gpu!(shl_u32,u32,Shl;[a,b,c];a,b);gpu!(shr_u32,u32,Shr;[a,b,c];a,b);

        // Prove the customization seam using the previous qualified half-pair
        // control. This is a fixture, not a new production narrow arithmetic policy.
        struct HalfAdd;
        impl BinaryOp<clumsy_compute::F16> for HalfAdd {
            type Output=clumsy_compute::F16;
            #[inline(always)] fn scalar(&self,a:Self::Output,b:Self::Output)->Self::Output {
                use clumsy_compute::Cast;(a.conv::<f32>()+b.conv::<f32>()).conv()
            }
            #[inline(always)] fn vector128(&self,a:Simd128<Self::Output>,b:Simd128<Self::Output>)->[Self::Output;8] {
                use clumsy_compute::{F16,F16x2};
                a.reinterpret::<F16x2>().map2(b.reinterpret::<F16x2>(),|a,b|{
                    let bits:u32;
                    unsafe{core::arch::asm!("add.rn.f16x2 {d}, {a}, {b};",d=out(reg32)bits,
                        a=in(reg32)a.to_bits(),b=in(reg32)b.to_bits(),options(pure,nomem,nostack));}
                    F16x2::from_bits(bits)
                }).reinterpret::<F16>().into_buffer()
            }
        }
        gpu!(half_override,clumsy_compute::F16,HalfAdd;[a,b,c];a,b);
    } else if #[cfg(not(any(target_arch="nvptx64",target_arch="amdgpu")))] {
        use clumsy_compute::{Contiguous,RawTensor,Simd256,Simd512,FusedMulAdd};
        macro_rules! cpu {
            ($p:ident,$method:ident,$add:ident,$direct:ident,$fma:ident,$fdirect:ident) => {
                #[unsafe(no_mangle)] pub unsafe extern "C" fn $add(a:*const f32,b:*const f32,d:*mut f32) {
                    Global::from(d).store($p::<f32>::from_buffer(Add.$method(Global::from(a).load::<$p<f32>>(),Global::from(b).load::<$p<f32>>())));
                }
                #[unsafe(no_mangle)] pub unsafe extern "C" fn $direct(a:*const f32,b:*const f32,d:*mut f32) {
                    d.cast::<$p<f32>>().write_unaligned(a.cast::<$p<f32>>().read_unaligned()+b.cast::<$p<f32>>().read_unaligned());
                }
                #[unsafe(no_mangle)] pub unsafe extern "C" fn $fma(a:*const f32,b:*const f32,c:*const f32,d:*mut f32) {
                    Global::from(d).store($p::<f32>::from_buffer(Fma::default().$method(Global::from(a).load::<$p<f32>>(),Global::from(b).load::<$p<f32>>(),Global::from(c).load::<$p<f32>>())));
                }
                #[unsafe(no_mangle)] pub unsafe extern "C" fn $fdirect(a:*const f32,b:*const f32,c:*const f32,d:*mut f32) {
                    let x=a.cast::<$p<f32>>().read_unaligned();let y=b.cast::<$p<f32>>().read_unaligned();let z=c.cast::<$p<f32>>().read_unaligned();
                    d.cast::<$p<f32>>().write_unaligned(x.mul_add(y,z));
                }
            };
        }
        cpu!(Simd128,vector128,add128,direct_add128,fma128,direct_fma128);
        cpu!(Simd256,vector256,add256,direct_add256,fma256,direct_fma256);
        cpu!(Simd512,vector512,add512,direct_add512,fma512,direct_fma512);
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn run_add(a: *const f32, b: *const f32, d: *mut f32, n: usize) {
            let layout = Contiguous::new(n);
            RawTensor::new(Global::new(a), layout).map2(
                &RawTensor::new(Global::new(b), layout),
                &RawTensor::new(Global::new_mut(d), layout),
                &Add,
            );
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn run_add31(a: *const f32, b: *const f32, d: *mut f32) {
            let layout = Contiguous::new(31);
            RawTensor::new(Global::new(a), layout).map2(
                &RawTensor::new(Global::new(b), layout),
                &RawTensor::new(Global::new_mut(d), layout),
                &Add,
            );
        }
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn run_fma(a: *const f32, b: *const f32, c: *const f32, d: *mut f32, n: usize) {
            let layout = Contiguous::new(n);
            RawTensor::new(Global::new(a), layout).map3(
                &RawTensor::new(Global::new(b), layout),
                &RawTensor::new(Global::new(c), layout),
                &RawTensor::new(Global::new_mut(d), layout),
                &Fma::default(),
            );
        }
    }
}
