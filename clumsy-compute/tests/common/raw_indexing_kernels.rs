//! Direct-pointer controls for raw tensor indexing.
//! Both sides share arithmetic/launch contracts; only indexing spelling changes.
use clumsy_compute::{
    BF16,
    BF16x2,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E5M2,
    F8E5M2x2,
    F16,
    F16x2,
    RawTensor,
    Simd128,
    Strided,
    execution::{
        global_id_x,
        global_size_x,
    },
    memory::{
        Global,
        Memory,
    },
    ops::{
        Add,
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
#[inline(always)]
unsafe fn copy3<const INDEXED: bool>(dims: *const usize, strides: *const usize, input: *const f32, output: *mut f32) {
    let dims = dims.cast::<[usize; 3]>().read();
    let strides = strides.cast::<[usize; 3]>().read();
    let n = dims[0] * dims[1] * dims[2];
    let raw = RawTensor::from_raw_parts(input, Strided::new(dims, strides));
    let view = raw.indexed();
    let mut i = global_id_x();
    while i < n {
        let z = i % dims[2];
        let q = i / dims[2];
        let y = q % dims[1];
        let x = q / dims[1];
        let value = if INDEXED {
            view[x][y][z]
        } else {
            *input.add(x * strides[0] + y * strides[1] + z * strides[2])
        };
        output.add(i).write(value);
        i += global_size_x();
    }
}
entry!(index_copy_raw(dims:*const usize,strides:*const usize,input:*const f32,output:*mut f32) {copy3::<false>(dims,strides,input,output);});
entry!(index_copy_chained(dims:*const usize,strides:*const usize,input:*const f32,output:*mut f32) {copy3::<true>(dims,strides,input,output);});

#[inline(always)]
unsafe fn dot<const MODE: u8>(
    dims: *const usize,
    strides: *const usize,
    input: *const f32,
    other: *const f32,
    output: *mut f32,
) {
    let [batches, rows, k] = dims.cast::<[usize; 3]>().read();
    let s = strides.cast::<[usize; 3]>().read();
    let a = RawTensor::from_raw_parts(input, Strided::new([batches, rows, k], s));
    let b = RawTensor::from_raw_parts(other, Strided::new([batches, rows, k], s));
    let mut c = RawTensor::from_raw_parts_mut(output, Strided::new([batches, rows], [rows, 1]));
    let av = a.indexed();
    let bv = b.indexed();
    let cv = c.indexed_mut();
    let mut i = global_id_x();
    while i < batches * rows {
        let batch = i / rows;
        let row = i % rows;
        let mut sum = 0.0;
        if MODE == 0 {
            let base = batch * s[0] + row * s[1];
            for p in 0..k {
                sum += *input.add(base + p * s[2]) * *other.add(base + p * s[2]);
            }
            output.add(i).write(sum);
        } else if MODE == 1 {
            for p in 0..k {
                sum += av[batch][row][p] * bv[batch][row][p];
            }
            cv[batch][row] = sum;
        } else {
            let a_row = &av[batch][row];
            let b_row = &bv[batch][row];
            for p in 0..k {
                sum += a_row[p] * b_row[p];
            }
            cv[batch][row] = sum;
        }
        i += global_size_x();
    }
}
entry!(index_dot_raw(dims:*const usize,strides:*const usize,input:*const f32,other:*const f32,output:*mut f32) {dot::<0>(dims,strides,input,other,output);});
entry!(index_dot_chained(dims:*const usize,strides:*const usize,input:*const f32,other:*const f32,output:*mut f32) {dot::<1>(dims,strides,input,other,output);});
entry!(index_dot_hoisted(dims:*const usize,strides:*const usize,input:*const f32,other:*const f32,output:*mut f32) {dot::<2>(dims,strides,input,other,output);});

macro_rules! arithmetic {
    ($base:ty,$pack:ty,$op:ident,$scalar:ident,$packed:ident,$direct:ident) => {
        entry!($scalar(a:*const $base,b:*const $base,output:*mut $base) {
            // A closure deliberately retains the trait's scalar fallback, unlike
            // a supported concrete specialization. Keep an independent control.
            let scalar=|x:$base,y:$base|<$op>::default().scalar(x,y);
            let values=scalar.vector128(Global::from(a).load::<Simd128<$base>>(),Global::from(b).load::<Simd128<$base>>());
            Global::from(output).store(Simd128::<$base>::from_buffer(values));
        });
        entry!($packed(a:*const $base,b:*const $base,output:*mut $base) {
            let values=<$op as BinaryOp<$base>>::vector128(&<$op>::default(),Global::from(a).load::<Simd128<$base>>(),Global::from(b).load::<Simd128<$base>>());
            Global::from(output).store(Simd128::<$base>::from_buffer(values));
        });
        entry!($direct(a:*const $base,b:*const $base,output:*mut $base) {
            let a=Global::from(a).load::<Simd128<$base>>().reinterpret::<$pack>();
            let b=Global::from(b).load::<Simd128<$base>>().reinterpret::<$pack>();
            Global::from(output).store(a.map2(b,|x,y|<$op>::default().scalar(x,y)).reinterpret::<$base>());
        });
    };
}
arithmetic!(
    F16,
    F16x2,
    Add,
    arithmetic_half_scalar,
    arithmetic_half_packed,
    arithmetic_half_direct
);
arithmetic!(
    F8E4M3FN,
    F8E4M3FNx2,
    Add,
    arithmetic_fp8_scalar,
    arithmetic_fp8_packed,
    arithmetic_fp8_direct
);
arithmetic!(
    F8E5M2,
    F8E5M2x2,
    Add,
    arithmetic_fp8e5_scalar,
    arithmetic_fp8e5_packed,
    arithmetic_fp8e5_direct
);
arithmetic!(
    BF16,
    BF16x2,
    Add,
    arithmetic_bfloat_scalar,
    arithmetic_bfloat_packed,
    arithmetic_bfloat_direct
);
arithmetic!(
    F16,
    F16x2,
    Div,
    arithmetic_half_div_scalar,
    arithmetic_half_div_packed,
    arithmetic_half_div_direct
);
arithmetic!(
    F8E4M3FN,
    F8E4M3FNx2,
    Div,
    arithmetic_fp8_div_scalar,
    arithmetic_fp8_div_packed,
    arithmetic_fp8_div_direct
);
