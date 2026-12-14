//! Shared CPU/device fixtures; each work item owns distinct scalar or packet jobs.
use clumsy_compute::{
    BF16,
    F16,
    Simd128,
    execution,
    memory::{
        Global,
        Memory,
    },
    ops::{
        Policy,
        Sqrt,
        UnaryOp,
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
    ($scalar:ident,$packet:ident,$ty:ty) => {
        entry!($scalar(input:*const $ty,output:*mut $ty,len:usize) {
            for i in (execution::global_id_x()..len).step_by(execution::global_size_x()) {
                output.add(i).write(Sqrt::default().scalar(input.add(i).read()));
            }
        });
        // Caller supplies whole, aligned 128-bit packets.
        entry!($packet(input:*const $ty,output:*mut $ty,len:usize) {
            let lanes=Simd128::<$ty>::VALUES;
            for i in (execution::global_id_x()..len/lanes).step_by(execution::global_size_x()) {
                let values=Sqrt::default().vector128(Global::from(input.add(i*lanes)).load::<Simd128<$ty>>());
                Global::from(output.add(i*lanes)).store(Simd128::<$ty>::from_buffer(values));
            }
        });
    };
}
controls!(sqrt_scalar_f32, sqrt_packet_f32, f32);
controls!(sqrt_scalar_f64, sqrt_packet_f64, f64);
controls!(sqrt_scalar_f16, sqrt_packet_f16, F16);
controls!(sqrt_scalar_bf16, sqrt_packet_bf16, BF16);

#[inline(always)]
unsafe fn selected<T: Copy>(op: Sqrt, input: *const T, output: *mut T, len: usize)
where
    Sqrt: UnaryOp<T, Output = T>,
{
    <Sqrt as UnaryOp<T>>::unswitch(&op, |op| {
        for i in (execution::global_id_x()..len).step_by(execution::global_size_x()) {
            unsafe {
                output.add(i).write(op.scalar(input.add(i).read()));
            }
        }
    });
}
macro_rules! policies {($full:ident,$approx:ident,$runtime:ident,$ty:ty)=>{
    entry!($full(input:*const $ty,output:*mut $ty,len:usize) {selected(Sqrt(Policy::Full),input,output,len);});
    entry!($approx(input:*const $ty,output:*mut $ty,len:usize) {selected(Sqrt(Policy::Approx),input,output,len);});
    entry!($runtime(input:*const $ty,output:*mut $ty,len:usize,policy:Policy) {selected(Sqrt(policy),input,output,len);});
};}
policies!(sqrt_full_f32, sqrt_approx_f32, sqrt_runtime_f32, f32);
policies!(sqrt_full_f64, sqrt_approx_f64, sqrt_runtime_f64, f64);
policies!(sqrt_full_f16, sqrt_approx_f16, sqrt_runtime_f16, F16);
policies!(sqrt_full_bf16, sqrt_approx_bf16, sqrt_runtime_bf16, BF16);

// Constant input makes the F64 FTZ guard observable without a GPU launch.
entry!(sqrt_subnormal_f64(output:*mut f64) {
    output.write(Sqrt(Policy::Approx).scalar(f64::from_bits(1)));
});
