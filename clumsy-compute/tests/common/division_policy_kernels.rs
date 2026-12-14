//! Explicit division-leaf controls. These are test entries, never arity exports.
use clumsy_compute::{
    BF16,
    Division,
    F16,
    Simd128,
    memory::{
        Global,
        Memory,
    },
    ops::{
        BinaryOp,
        Div,
    },
};
macro_rules! entry {
    ($name:ident($($arg:ident:$ty:ty),*) $body:block) => {
        clumsy_compute::__cfg_if! {
            if #[cfg(target_arch="nvptx64")] {
                #[unsafe(no_mangle)] pub unsafe extern "ptx-kernel" fn $name($($arg:$ty),*) $body
            } else {
                #[unsafe(no_mangle)] pub unsafe extern "C" fn $name($($arg:$ty),*) $body
            }
        }
    };
}
macro_rules! controls {
    ($scalar:ident,$packet:ident,$map:ident,$ty:ty) => {
        entry!($scalar(a:*const $ty,b:*const $ty,out:*mut $ty) {
            let a=a.read();let b=b.read();
            let values=[a.div_full(b),a.div_approx(b),a/b,Div::default().scalar(a,b)];
            for (i,value) in values.into_iter().enumerate() {out.add(i).write(value);}
        });
        entry!($packet(a:*const $ty,b:*const $ty,out:*mut $ty) {
            let a=Global::from(a).load::<Simd128<$ty>>();let b=Global::from(b).load::<Simd128<$ty>>();
            let values=[a.div_full(b),a.div_approx(b),a/b,Div::default().scalar(a,b)];
            for (i,value) in values.into_iter().enumerate() {Global::from(out.add(i*Simd128::<$ty>::VALUES)).store(value);}
        });
        entry!($map(a:*const $ty,b:*const $ty,out:*mut $ty,len:usize) {
            use clumsy_compute::{RawTensor,Contiguous};
            let a=RawTensor::from_raw_parts(a,Contiguous::new(len));
            let b=RawTensor::from_raw_parts(b,Contiguous::new(len));
            let output=RawTensor::from_raw_parts_mut(out,Contiguous::new(len));
            a.map2(&b,&output,&|a:$ty,b:$ty|a.div_full(b));
        });
    };
}
controls!(scalar_f32, packet_f32, map_standard_f32, f32);
controls!(scalar_f16, packet_f16, map_standard_f16, F16);
controls!(scalar_bf16, packet_bf16, map_standard_bf16, BF16);
