//! Tiny consumers of production operations; one invocation owns the output buffer.
use clumsy_compute::{
    BF16,
    Division,
    Simd128,
    encoding::{BlockRef, Q8_0, empty},
    memory::Global,
    ops::{
        Add,
        BinaryOp,
        Cube,
        Gelu,
        GeluVariant,
        Mul,
        Powi,
        Silu,
        SiluVariant,
        Sqr,
        Sub,
        UAdd,
        UMul,
        USub,
        UnaryBackward,
        UnaryOp,
    },
};

macro_rules! entry {
    ($symbol:expr, $name:ident($($arg:ident:$ty:ty),*) $body:block) => {
        #[clumsy_compute::clumsy_config_cfg(nvptx)]
        #[unsafe(export_name=$symbol)] pub unsafe extern "ptx-kernel" fn $name($($arg:$ty),*) $body
        #[clumsy_compute::clumsy_config_cfg(not(nvptx))]
        #[unsafe(export_name=$symbol)] pub unsafe extern "C" fn $name($($arg:$ty),*) $body
    };
}
entry!("q8_0_read_f32", q8_0_read_f32(src:*const Q8_0,out:*mut f32) {
    out.write(BlockRef::new(Global::new(src), empty()).get::<f32>(0).unwrap());
});
entry!("q8_0_read_bf16", q8_0_read_bf16(src:*const Q8_0,out:*mut BF16) {
    out.write(BlockRef::new(Global::new(src), empty()).get::<BF16>(0).unwrap());
});
macro_rules! binary {
    ($ty:ty,$name:ident,$op:ident,$bound:ident,$operator:tt,$algebraic:ident) => {
        mod $name {
            use super::*;
            entry!(concat!(stringify!($name),"_ordinary_",stringify!($ty)),ordinary(a:$ty,b:$ty,out:*mut $ty) {
                out.write(a $operator b);
            });
            entry!(concat!(stringify!($name),"_algebraic_",stringify!($ty)),algebraic(a:$ty,b:$ty,out:*mut $ty) {
                out.write(a.$algebraic(b));
            });
            entry!(concat!(stringify!($name),"_scalar_",stringify!($ty)),scalar(a:$ty,b:$ty,out:*mut $ty) {
                out.write($op.scalar(a,b));
            });
            entry!(concat!(stringify!($name),"_scratch_",stringify!($ty)),scratch(a:$ty,b:$ty,out:*mut $ty) {
                out.write($op.scalar_with_scratch(a,b,&mut () as *mut ()));
            });
            entry!(concat!(stringify!($name),"_bound_",stringify!($ty)),bound(a:$ty,b:$ty,out:*mut $ty) {
                out.write($bound(b).scalar(a));
            });
            entry!(concat!(stringify!($name),"_packet_",stringify!($ty)),packet(a:*const Simd128<$ty>,b:*const Simd128<$ty>,out:*mut Simd128<$ty>) {
                out.write(Simd128::from_buffer($op.vector128(a.read(),b.read())));
            });
            entry!(concat!(stringify!($name),"_packet_scalar_",stringify!($ty)),packet_scalar(a:*const Simd128<$ty>,b:*const Simd128<$ty>,out:*mut Simd128<$ty>) {
                out.write($op.scalar(a.read(),b.read()));
            });
            #[clumsy_compute::clumsy_config_cfg_attr(any(nvptx,amdgcn), cfg(any()))]
            mod wide {
                use super::*;
                use clumsy_compute::{Simd256,Simd512};
                entry!(concat!(stringify!($name),"_packet256_",stringify!($ty)),packet256(a:*const Simd256<$ty>,b:*const Simd256<$ty>,out:*mut Simd256<$ty>) {
                    out.write(Simd256::from_buffer($op.vector256(a.read(),b.read())));
                });
                entry!(concat!(stringify!($name),"_packet512_",stringify!($ty)),packet512(a:*const Simd512<$ty>,b:*const Simd512<$ty>,out:*mut Simd512<$ty>) {
                    out.write(Simd512::from_buffer($op.vector512(a.read(),b.read())));
                });
            }
        }
    };
}
macro_rules! dtype {
    ($module:ident,$ty:ty,$word:ty,$radial:ident,$normal:ident) => {
        mod $module {
            use super::*;
            use clumsy_compute::ops::backward::recipe::{ScalarAlgebra,UnaryVjpAlgebra};
            binary!($ty,add,Add,UAdd,+,algebraic_add);
            binary!($ty,sub,Sub,USub,-,algebraic_sub);
            binary!($ty,mul,Mul,UMul,*,algebraic_mul);
            entry!(concat!("div_ordinary_",stringify!($ty)),div_ordinary(a:$ty,b:$ty,out:*mut $ty) {
                out.write(a/b);
            });
            entry!(concat!("div_algebraic_",stringify!($ty)),div_algebraic(a:$ty,b:$ty,out:*mut $ty) {
                out.write(a.algebraic_div(b));
            });
            entry!(concat!("div_recipe_",stringify!($ty)),div_recipe(a:$ty,b:$ty,out:*mut $ty) {
                out.write(<ScalarAlgebra as UnaryVjpAlgebra<$ty>>::div(&ScalarAlgebra,&a,&b).unwrap());
            });
            entry!(concat!("div_full_",stringify!($ty)),div_full(a:$ty,b:$ty,out:*mut $ty) {
                out.write(<ScalarAlgebra as UnaryVjpAlgebra<$ty>>::div_full(&ScalarAlgebra,&a,&b).unwrap());
            });
            entry!(concat!("div_full_packet_",stringify!($ty)),div_full_packet(a:*const Simd128<$ty>,b:*const Simd128<$ty>,out:*mut Simd128<$ty>) {
                out.write(a.read().div_full(b.read()));
            });
            entry!(concat!("accurate_recipe_",stringify!($ty)),accurate_recipe(x:$ty,g:$ty,out:*mut $ty) {
                out.write(Silu::new(SiluVariant::Accurate).backward(x,0.,g));
            });
            entry!(concat!("native_forward_",stringify!($ty)),native_forward(x:$ty,out:*mut $ty) {
                out.write(Silu::new(SiluVariant::Native).scalar(x));
            });
            entry!(concat!("accurate_forward_",stringify!($ty)),accurate_forward(x:$ty,out:*mut $ty) {
                out.write(Silu::new(SiluVariant::Accurate).scalar(x));
            });
            entry!(concat!("full_forward_",stringify!($ty)),full_forward(x:$ty,out:*mut $ty) {
                out.write(Gelu::new(GeluVariant::Full).scalar(x));
            });
            entry!(concat!("radial_",stringify!($ty)),radial(x:$word,out:*mut $ty) {
                out.write(clumsy_compute::rng::$radial(x));
            });
            entry!(concat!("normal_",stringify!($ty)),normal(angle:$word,radius:$word,out:*mut $ty) {
                let pair=clumsy_compute::rng::$normal(angle,radius);
                out.write(pair[0]);out.add(1).write(pair[1]);
            });
            entry!(concat!("polynomial_",stringify!($ty)),polynomial(a:$ty,n:u32,out:*mut $ty) {
                out.write(Sqr.scalar(a));
                out.add(1).write(Cube.scalar(a));
                out.add(2).write(Powi.scalar(a,n));
            });
        }
    };
}
dtype!(float32, f32, u32, radial_f32, normal_f32);
dtype!(float64, f64, u64, radial_f64, normal_f64);
