//! Native GPU packet overrides, using existing packed value arithmetic.
//! Only vector128 is specialized: scalar, output type and graph identity are
//! inherited. CPU keeps its existing scalar-first defaults and SIMD lowering.
//! Reinterpret loaded values, not
//! memory pointers. Contiguous/strided scalar traversal never enters this path.
//! CUDA requires SM70; AMD's pair leaves follow the compiled processor's
//! FP16_NATIVE gate, retaining the portable arithmetic on unsupported targets.
//! <https://docs.nvidia.com/cuda/parallel-thread-execution/#half-precision-floating-point-instructions-fma>
use super::{
    Add,
    BinaryOp,
    Mul,
    Sub,
};
use crate::memory::{
    Memory,
    ReadWrite,
};
use crate::{
    F16,
    F16x2,
    Packed,
    Simd128,
    VectorElement,
};

macro_rules! packed_binary {
    ($base:ty, $pack:ty; $($op:ident),+ $(,)?) => {$(
        impl BinaryOp<$base> for $op {
            #[inline(always)]
            unsafe fn vector128_with_scratch<M:Memory<Self::Scratch,Access=ReadWrite>>(
                &self,lhs:Simd128<$base>,rhs:Simd128<$base>,_:M)-><$base as VectorElement<16>>::Mapped<Self::Output> {
                self.vector128(lhs,rhs)
            }
            #[inline(always)]
            fn vector128(&self, lhs: Simd128<$base>, rhs: Simd128<$base>)
                -> <$base as VectorElement<16>>::Mapped<Self::Output> {
                const { assert!(size_of::<$pack>() == <$pack as Packed>::LANES * size_of::<$base>(),
                    "packed words must concatenate full scalar encodings"); }
                lhs.reinterpret::<$pack>().map2(rhs.reinterpret::<$pack>(),
                    #[inline(always)] |a,b| <Self as BinaryOp<$pack>>::scalar(self, a, b))
                    .reinterpret::<$base>().into_buffer()
            }
        }
    )+};
}
packed_binary!(F16, F16x2; Add, Sub, Mul);
// F16x2 division is two scalar F32 divisions, not native pair arithmetic.
// BF16x2 deliberately retains lane-wise F32 working precision on every target;
// BF16 hardware support alone does not make that implementation a packed path.
// Leave both on the blanket packet default without changing numerical rules.
cfg_if::cfg_if! {
    if #[cfg(clumsy_nvvm_sm89)] {
        use crate::{F8E4M3FN, F8E5M2, F8E4M3FNx2, F8E5M2x2};
        // Reuse the paired-value policy: Full uses F32-working FMA; Approx may
        // use native half arithmetic and paired FP8 <-> F16x2 conversion.
        // This does not claim native FP8 arithmetic or packed division.
        // <https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt>
        // Div's default pair path lives with its explicit policy hooks.
        packed_binary!(F8E4M3FN, F8E4M3FNx2; Add, Sub, Mul);
        packed_binary!(F8E5M2, F8E5M2x2; Add, Sub, Mul);
    }
}
