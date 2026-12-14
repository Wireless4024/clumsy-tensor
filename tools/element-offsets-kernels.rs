//! Production layout mapping versus direct controls, compiled without LTO.
#![no_std]
#![allow(unsafe_op_in_unsafe_fn)]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx))]
use clumsy_compute::{
    Contiguous,
    DType,
    Layout,
    Simd128,
    Strided,
    element::offsets_unchecked,
    execution,
    memory::{
        Global,
        Memory,
    },
    ops::{
        Add,
        BinaryOp,
    },
};
#[path = "../clumsy-compute/tests/common/element_offsets.rs"]
mod consumer;
macro_rules! entry {
    ($name:ident($($arg:ident:$ty:ty),* $(,)?) $body:block) => {
        clumsy_compute::__cfg_if! {
            if #[cfg(target_arch="nvptx64")] {
                #[unsafe(no_mangle)] pub unsafe extern "ptx-kernel" fn $name($($arg:$ty),*) $body
            } else {
                #[unsafe(no_mangle)] pub unsafe extern "C" fn $name($($arg:$ty),*) $body
            }
        }
    };
}
entry!(fixed_offsets(index:usize,dims:*const usize,strides:*const usize,out:*mut usize) {
    let dims=dims.cast::<[usize;3]>().read();let s=strides.cast::<[[usize;3];3]>().read();
    let domain=Strided::new(dims,s[0]);
    out.cast::<[usize;3]>().write(offsets_unchecked(index,&domain,|axis|[s[0][axis],s[1][axis],s[2][axis]]));
});
entry!(fixed_direct(index:usize,dims:*const usize,strides:*const usize,out:*mut usize) {
    let dims=dims.cast::<[usize;3]>().read();let s=strides.cast::<[[usize;3];3]>().read();
    let inner=core::num::NonZeroUsize::new_unchecked(dims[2]).get();
    let middle=core::num::NonZeroUsize::new_unchecked(dims[1]).get();
    let z=index%inner;let q=index/inner;let y=q%middle;let x=q/middle;
    out.cast::<[usize;3]>().write(s.map(|s| x*s[0]+y*s[1]+z*s[2]));
});
entry!(contiguous_offsets(index:usize,len:usize,out:*mut usize) {
    out.write(offsets_unchecked(index,&Contiguous::new(len),|_|[1])[0]);
});
macro_rules! runtime {
    ($name:ident,$ty:ty)=>{entry!($name(index:usize,dims:*const $ty,strides:*const $ty,rank:usize,len:usize,out:*mut usize) {
        let dims=core::slice::from_raw_parts(dims,rank);let first=core::slice::from_raw_parts(strides,rank);
        let domain=(len,dims,first);
        out.cast::<[usize;3]>().write(offsets_unchecked(index,&domain,|axis|[
            strides.add(axis).read() as usize,strides.add(rank+axis).read() as usize,strides.add(2*rank+axis).read() as usize]));
    });};
}
runtime!(runtime_offsets32, u32);
runtime!(runtime_offsets64, u64);
entry!(runtime_add(a:*const f32,b:*const f32,out:*mut f32,dims:*const u32,strides:*const u32,rank:usize,len:usize) {
    let dims=core::slice::from_raw_parts(dims,rank);
    let sa=core::slice::from_raw_parts(strides,rank);let sb=core::slice::from_raw_parts(strides.add(rank),rank);
    consumer::add(&Global::from(a),&Global::from(b),&Global::from(out),&(len,dims,sa),&(len,dims,sb),len);
});
entry!(packet_rows(a:*const f32,b:*const f32,out:*mut f32,rows:usize,pitch_a:usize,pitch_b:usize) {
    let domain=Strided::new([rows,4],[pitch_a,1]);
    for row in (execution::global_id_x()..rows).step_by(execution::global_size_x()) {
        let [x,y]=offsets_unchecked(row*4,&domain,|axis|[domain.stride_unchecked(axis),[pitch_b,1][axis]]);
        let a=Simd128::<f32>::load_aligned(&Global::from(a).offset_elements(x));
        let b=Simd128::<f32>::load_aligned(&Global::from(b).offset_elements(y));
        Simd128::<f32>::from_buffer(Add.vector128(a,b)).store_aligned(&Global::from(out).offset_elements(row*4));
    }
});
entry!(packet_rows_direct(a:*const f32,b:*const f32,out:*mut f32,rows:usize,pitch_a:usize,pitch_b:usize) {
    for row in (execution::global_id_x()..rows).step_by(execution::global_size_x()) {
        let a=Simd128::<f32>::load_aligned(&Global::from(a).offset_elements(row*pitch_a));
        let b=Simd128::<f32>::load_aligned(&Global::from(b).offset_elements(row*pitch_b));
        Simd128::<f32>::from_buffer(Add.vector128(a,b)).store_aligned(&Global::from(out).offset_elements(row*4));
    }
});
entry!(dtype_table(out:*mut u32) {
    out.write(DType::COUNT as u32);
    let mut i=0;
    while i<DType::COUNT {
        let ty=DType::ALL[i];
        out.add(1+2*i).write(ty as u32);out.add(2+2*i).write(ty.size_in_bytes() as u32);
        i+=1;
    }
});
