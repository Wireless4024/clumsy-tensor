//! Packed floating MMA atoms. Software execution is a mathematical/layout oracle;
//! hardware reduction order and intermediate rounding remain instruction-defined.
use super::{
    MmaAtom,
    PhantomData,
    SubgroupValue,
};
use crate::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
};
#[derive(Clone, Copy, Debug)]
pub struct FloatMma<S, A>(PhantomData<(S, A)>);

#[cfg(clumsy_hip)]
impl FloatMma<BF16, f32> {
    pub const NATIVE: bool = clumsy_gpu_intrinsics::amdgpu::HALF_WMMA_NATIVE && crate::subgroup::DEFAULT_LANES == 32;
}
#[cfg(clumsy_hip)]
impl FloatMma<F16, f32> {
    /// The single-stage dense product uses whole gfx12 wave tiles, not the portable m16n8 atom.
    pub const NATIVE: bool = FloatMma::<BF16, f32>::NATIVE;
}
#[cfg(clumsy_hip)]
impl FloatMma<F8E4M3FN, f32> {
    pub const NATIVE: bool = clumsy_gpu_intrinsics::amdgpu::FP8_WMMA_NATIVE && crate::subgroup::DEFAULT_LANES == 32;
}
#[cfg(clumsy_hip)]
impl FloatMma<F8E5M2, f32> {
    pub const NATIVE: bool = FloatMma::<F8E4M3FN, f32>::NATIVE;
}

#[cfg(all(clumsy_cuda, target_feature = "sm_75"))]
#[inline(always)]
pub(super) unsafe fn load_matrix_a(pointer: *const u8) -> [u32; 4] {
    unsafe { clumsy_gpu_intrinsics::nvvm::ldmatrix_sync_aligned_m8n8_x4_b16(pointer) }
}
#[cfg(all(clumsy_cuda, target_feature = "sm_75"))]
#[inline(always)]
pub(super) unsafe fn load_matrix_b(pointer: *const u8) -> [u32; 2] {
    unsafe { clumsy_gpu_intrinsics::nvvm::ldmatrix_sync_aligned_m8n8_x2_b16(pointer) }
}
#[cfg(all(clumsy_cuda, target_feature = "sm_75"))]
#[inline(always)]
pub(super) unsafe fn load_matrix_b_transposed(pointer: *const u8) -> [u32; 2] {
    unsafe { clumsy_gpu_intrinsics::nvvm::ldmatrix_sync_aligned_m8n8_x2_trans_b16(pointer) }
}
#[cfg(all(clumsy_cuda, target_feature = "sm_75"))]
#[inline(always)]
pub(super) unsafe fn load_matrix_b_pair<const CONTIGUOUS_K: bool>(pointer: *const u8) -> [u32; 4] {
    if CONTIGUOUS_K {
        unsafe { clumsy_gpu_intrinsics::nvvm::ldmatrix_sync_aligned_m8n8_x4_b16(pointer) }
    } else {
        unsafe { clumsy_gpu_intrinsics::nvvm::ldmatrix_sync_aligned_m8n8_x4_trans_b16(pointer) }
    }
}
macro_rules! accumulator {
    (type f32) => {
        [f32; 4]
    };
    (type f16) => {
        [u32; 2]
    };
    (zero f32) => {
        [0f32; 4]
    };
    (zero f16) => {
        [0u32; 2]
    };
    (output f32,$c:expr) => {
        $c
    };
    (output f16,$c:expr) => {{
        let c = $c;
        core::array::from_fn(
            #[inline(always)]
            |i| F16::from_bits((c[i / 2] >> (16 * (i % 2))) as u16),
        )
    }};
    (pack f32,$c:expr) => {
        $c
    };
    (pack f16,$c:expr) => {{
        let v = $c;
        core::array::from_fn(
            #[inline(always)]
            |i| v[2 * i].to_bits() as u32 | ((v[2 * i + 1].to_bits() as u32) << 16),
        )
    }};
    (native f32,$intrinsic:ident,$a:expr,$b:expr,$c:expr) => {{
        let (a, b, c) = ($a, $b, $c);
        unsafe { clumsy_gpu_intrinsics::nvvm::$intrinsic(a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], c[2], c[3]) }
    }};
    (native f16,$intrinsic:ident,$a:expr,$b:expr,$c:expr) => {{
        let (a, b, c) = ($a, $b, $c);
        unsafe { clumsy_gpu_intrinsics::nvvm::$intrinsic(a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1]) }
    }};
}
#[cfg(clumsy_hip)]
macro_rules! amd_mma {
    (implementation BF16,f32) => { amd_mma!(implementation_native) };
    (implementation F8E4M3FN,f32) => { amd_mma!(implementation_native) };
    (implementation F8E5M2,f32) => { amd_mma!(implementation_native) };
    (implementation_native) => {
        if Self::NATIVE { crate::image::MmaImplementation::Native }
        else { crate::image::MmaImplementation::Software }
    };
    (implementation $storage:ident,$output:ident) => { crate::image::MmaImplementation::Software };
    (BF16,f32,$a:expr,$b:expr,$c:expr) => {
        if Self::NATIVE {
            return unsafe { amdgpu_bf16(amdgpu_bf16_a($a), $b, $c) };
        }
    };
    (F8E4M3FN,f32,$a:expr,$b:expr,$c:expr) => {
        if Self::NATIVE {
            return unsafe { amdgpu_fp8::<false>(amdgpu_fp8_a($a), $b, $c) };
        }
    };
    (F8E5M2,f32,$a:expr,$b:expr,$c:expr) => {
        if Self::NATIVE {
            return unsafe { amdgpu_fp8::<true>(amdgpu_fp8_a($a), $b, $c) };
        }
    };
    ($storage:ident,$output:ident,$a:expr,$b:expr,$c:expr) => {};
    (row BF16,f32) => {
        #[inline(always)]
        unsafe fn mma_row<const NR: usize>(
            a: SubgroupValue<Self::A>,
            b: &[SubgroupValue<Self::B>; NR],
            c: &mut [SubgroupValue<Self::C>; NR],
        ) {
            if Self::NATIVE {
                let an = unsafe { amdgpu_bf16_a(a) };
                for n in 0..NR {
                    c[n] = unsafe { amdgpu_bf16(an, b[n], c[n]) };
                }
            } else {
                for n in 0..NR {
                    c[n] = unsafe { Self::mma(a, b[n], c[n]) };
                }
            }
        }
    };
    (row F8E4M3FN,f32) => { amd_mma!(row_fp8 false); };
    (row F8E5M2,f32) => { amd_mma!(row_fp8 true); };
    (row_fp8 $e5:literal) => {
        #[inline(always)]
        unsafe fn mma_row<const NR: usize>(
            a: SubgroupValue<Self::A>,
            b: &[SubgroupValue<Self::B>; NR],
            c: &mut [SubgroupValue<Self::C>; NR],
        ) {
            if Self::NATIVE {
                let an = unsafe { amdgpu_fp8_a(a) };
                #[rustc_unroll(full)]
                for n in 0..NR {
                    c[n] = unsafe { amdgpu_fp8::<$e5>(an, b[n], c[n]) };
                }
            } else {
                for n in 0..NR {
                    c[n] = unsafe { Self::mma(a, b[n], c[n]) };
                }
            }
        }
    };
    (row $storage:ident,$output:ident) => {};
}
// `$native` is what the atom's own instruction needs on NVPTX. `widened` names
// what the F32-accumulator instruction needs, for an atom whose own accumulator
// arrives at a later PTX level: it then runs that instruction and rounds to its
// accumulator once, at the atom boundary, as the software atom does.
macro_rules! atom {($storage:ident,$output:ident,$acc:ident,$k:literal,$native:meta,$intrinsic:ident
    $(,widened $wide:meta,$wide_intrinsic:ident)?)=>{
    impl MmaAtom for FloatMma<$storage,$output> {
        const IMPLEMENTATION: crate::image::MmaImplementation =
            if cfg!(all(clumsy_cuda,$native)) {
                crate::image::MmaImplementation::Native
            } $(else if cfg!(all(clumsy_cuda,$wide)) {
                crate::image::MmaImplementation::F32ThenF16
            })? else {
                #[cfg(clumsy_hip)]
                { amd_mma!(implementation $storage,$output) }
                #[cfg(not(clumsy_hip))]
                { crate::image::MmaImplementation::Software }
            };
        const M:usize=16;const N:usize=8;const K:usize=$k;
        type Input=$storage;type Output=$output;
        type A=[u32;4];type B=[u32;2];type C=accumulator!(type $acc);
        #[inline(always)] fn a_cell(lane:u32,i:u32)->[u32;2] {
            let p=4/size_of::<$storage>() as u32;
            [lane/4+8*((i/p)%2),p*(lane%4)+i%p+4*p*(i/(2*p))]
        }
        #[inline(always)] fn b_cell(lane:u32,i:u32)->[u32;2] {
            let p=4/size_of::<$storage>() as u32;
            [p*(lane%4)+i%p+4*p*(i/p),lane/4]
        }
        #[inline(always)] fn c_cell(lane:u32,i:u32)->[u32;2] {
            [lane/4+8*(i/2),2*(lane%4)+i%2]
        }
        #[inline(always)] fn from_a(words:[u32;4])->Self::A {words}
        #[inline(always)] fn from_b(words:[u32;2])->Self::B {words}
        #[inline(always)] fn zero()->Self::C {accumulator!(zero $acc)}
        #[inline(always)] fn output(c:Self::C)->[Self::Output;4] {accumulator!(output $acc,c)}
        #[inline(always)] fn unpack(word:u32,element:usize)->f32 {
            <$storage>::from_bits((word>>(element*size_of::<$storage>()*8)) as _).to_f32()
        }
        #[inline(always)]
        unsafe fn mma(a:SubgroupValue<Self::A>,b:SubgroupValue<Self::B>,c:SubgroupValue<Self::C>)->SubgroupValue<Self::C> {
            #[cfg(clumsy_hip)]
            {amd_mma!($storage,$output,a,b,c);}
            #[cfg(all(clumsy_cuda,$native))]
            {a.zip(b,#[inline(always)] |a,b|(a,b)).zip(c,#[inline(always)] |(a,b),c|accumulator!(native $acc,$intrinsic,a,b,c))}
            $(#[cfg(all(clumsy_cuda,$wide,not($native)))]
            {use crate::Cast;
                a.zip(b,#[inline(always)] |a,b|(a,b))
                .zip(c.map(#[inline(always)] |v|Self::output(v).map(#[inline(always)] |x|x.conv::<f32>())),
                    #[inline(always)] |(a,b),c|accumulator!(native f32,$wide_intrinsic,a,b,c))
                .map(#[inline(always)] |v|accumulator!(pack $acc,v.map(#[inline(always)] |x|x.conv::<$output>())))})?
            #[cfg(not(all(clumsy_cuda,any($native $(,$wide)?))))]
            {use crate::Cast;
                super::software::<Self>(a,b,c.map(#[inline(always)] |v|Self::output(v).map(#[inline(always)] |x|x.conv::<f32>())))
                .map(#[inline(always)] |v|accumulator!(pack $acc,v.map(#[inline(always)] |x|x.conv::<$output>())))}
        }
        #[cfg(clumsy_hip)]
        amd_mma!(row $storage,$output);
    }
};}
atom!(
    F16,
    f32,
    f32,
    16,
    target_feature = "sm_80",
    mma_m16n8k16_row_col_f32_f32
);
atom!(
    F16,
    F16,
    f16,
    16,
    target_feature = "sm_80",
    mma_m16n8k16_row_col_f16_f16
);
atom!(BF16, f32, f32, 16, target_feature = "sm_80", mma_m16n8k16_row_col_bf16);
// FP8 operands need PTX 8.4 as well as the processor, and an F16 accumulator
// needs 8.7. Between the two an F16 accumulator runs the F32 instruction, so
// the multiply stays in hardware; below 8.4 every FP8 atom is the software one.
// Every level has the same atoms: the level decides only how one is computed.
atom!(
    F8E4M3FN,
    f32,
    f32,
    32,
    all(target_feature = "sm_89", clumsy_min_ptx = "84"),
    mma_m16n8k32_row_col_f32_e4m3_e4m3_f32
);
atom!(F8E4M3FN, F16, f16, 32, all(target_feature = "sm_89", clumsy_min_ptx = "87"), mma_m16n8k32_row_col_f16_e4m3_e4m3_f16,
    widened all(target_feature = "sm_89", clumsy_min_ptx = "84"), mma_m16n8k32_row_col_f32_e4m3_e4m3_f32);
atom!(
    F8E5M2,
    f32,
    f32,
    32,
    all(target_feature = "sm_89", clumsy_min_ptx = "84"),
    mma_m16n8k32_row_col_f32_e5m2_e5m2_f32
);
atom!(F8E5M2, F16, f16, 32, all(target_feature = "sm_89", clumsy_min_ptx = "87"), mma_m16n8k32_row_col_f16_e5m2_e5m2_f16,
    widened all(target_feature = "sm_89", clumsy_min_ptx = "84"), mma_m16n8k32_row_col_f32_e5m2_e5m2_f32);

// Logical m16n8 fragments are permuted to gfx12's wave32 m16n16 layout.
// Native lane l holds C[8*(l/16)+j,l%16]. The logical atom duplicates
// columns 0..8 into 8..16; operand routing follows each input format's layout.
// Native tile chains use matrix::MatrixEngine without these conversions.
#[cfg(any(clumsy_hip, test))]
#[inline(always)]
unsafe fn swap_register_lane<
    T: crate::subgroup::ShuffleValue,
    const REGISTER_BIT: usize,
    const LANE_BIT: u32,
    const WORDS: usize,
>(
    mut values: SubgroupValue<[T; WORDS]>,
) -> SubgroupValue<[T; WORDS]> {
    let lanes = SubgroupValue::from_prefix::<32>(|lane| lane);
    let members = SubgroupValue::splat_prefix::<32>(super::MEMBERS);
    // Exchange one register-index bit with one lane-index bit. Constant pair
    // indices avoid addressable fragment copies; gather before local mutation.
    macro_rules! exchange {
        ($pair:literal) => {{
            let send = values.zip(
                lanes,
                #[inline(always)]
                |v, l| {
                    let low = const { $pair % REGISTER_BIT + 2 * REGISTER_BIT * ($pair / REGISTER_BIT) };
                    let high = low | REGISTER_BIT;
                    if l & LANE_BIT == 0 { v[high] } else { v[low] }
                },
            );
            let peer = unsafe { send.shuffle_xor::<32>(members, SubgroupValue::splat_prefix::<32>(LANE_BIT)) };
            values.zip_mut(
                peer,
                #[inline(always)]
                |lane, v, x| {
                    let low = const { $pair % REGISTER_BIT + 2 * REGISTER_BIT * ($pair / REGISTER_BIT) };
                    let high = low | REGISTER_BIT;
                    if lane & LANE_BIT == 0 {
                        v[high] = x;
                    } else {
                        v[low] = x;
                    }
                },
            );
        }};
    }
    // Keep indices constant inside callbacks; capturing them prevents scalarization.
    exchange!(0);
    exchange!(1);
    if WORDS == 8 {
        exchange!(2);
        exchange!(3);
    }
    values
}
#[cfg(any(clumsy_hip, test))]
#[inline(always)]
unsafe fn amdgpu_bf16_a(a: SubgroupValue<[u32; 4]>) -> SubgroupValue<[u32; 4]> {
    let lanes = SubgroupValue::from_prefix::<32>(|lane| lane);
    let members = SubgroupValue::splat_prefix::<32>(super::MEMBERS);
    let a = unsafe { swap_register_lane::<_, 2, 2, 4>(swap_register_lane::<_, 1, 1, 4>(a)) };
    let mut an = SubgroupValue::splat_prefix::<32>([0u32; 4]);
    for w in 0..4 {
        let word = unsafe {
            a.map(|v| v[w])
                .shuffle::<32>(members, lanes.map(|l| 4 * (l % 8) + l / 8))
        };
        an.zip_mut(
            word,
            #[inline(always)]
            |_, v, x| v[w] = x,
        );
    }
    an
}
#[cfg(any(clumsy_hip, test))]
#[inline(always)]
unsafe fn amdgpu_bf16_bc(
    mut b: SubgroupValue<[u32; 2]>,
    c: SubgroupValue<[f32; 4]>,
) -> (SubgroupValue<[u32; 4]>, SubgroupValue<[f32; 8]>) {
    let lanes = SubgroupValue::from_prefix::<32>(|lane| lane);
    let members = SubgroupValue::splat_prefix::<32>(super::MEMBERS);
    let send = b.zip(
        lanes,
        #[inline(always)]
        |v, l| if l & 1 == 0 { v[1] } else { v[0] },
    );
    let peer = unsafe { send.shuffle_xor::<32>(members, SubgroupValue::splat_prefix::<32>(1)) };
    b.zip_mut(
        peer,
        #[inline(always)]
        |lane, v, x| {
            if lane & 1 == 0 {
                v[1] = x;
            } else {
                v[0] = x;
            }
        },
    );
    let mut bn = SubgroupValue::splat_prefix::<32>([0u32; 4]);
    for w in 0..4 {
        let source = lanes.map(|l| 4 * (l % 8) + (w as u32 & 2) + l / 16);
        let word = unsafe { b.map(|v| v[w & 1]).shuffle::<32>(members, source) };
        bn.zip_mut(
            word,
            #[inline(always)]
            |_, v, x| v[w] = x,
        );
    }
    (bn, unsafe { amdgpu_wmma_c(c) })
}
#[cfg(any(clumsy_hip, test))]
#[inline(always)]
unsafe fn amdgpu_wmma_c(c: SubgroupValue<[f32; 4]>) -> SubgroupValue<[f32; 8]> {
    let lanes = SubgroupValue::from_prefix::<32>(|lane| lane);
    let members = SubgroupValue::splat_prefix::<32>(super::MEMBERS);
    let c = unsafe { swap_register_lane::<_, 2, 8, 4>(swap_register_lane::<_, 1, 4, 4>(c)) };
    let mut cn = SubgroupValue::splat_prefix::<32>([0f32; 8]);
    for j in 0..8 {
        let source = lanes.map(|l| (l % 8) / 2 + 4 * (2 * (l / 16) + l % 2) + 16 * (j as u32 / 4));
        let word = unsafe { c.map(|v| v[j % 4]).shuffle::<32>(members, source) };
        cn.zip_mut(
            word,
            #[inline(always)]
            |_, v, x| v[j] = x,
        );
    }
    cn
}

// Gfx12 wave32 FP8 A/B pack eight consecutive K values into two words:
// A lane=(k/8)*16+row, B lane=(k/8)*16+column; word=(k/4)%2.
// The two native K16 slices retain the logical m16n8k32 atom. B and C
// duplicate their eight logical columns across the native sixteen columns.
// AMD RDNA4 ISA, section 7.12.2:
// https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf#page=101
#[cfg(any(clumsy_hip, test))]
#[inline(always)]
unsafe fn amdgpu_fp8_a(a: SubgroupValue<[u32; 4]>) -> SubgroupValue<[u32; 4]> {
    let lanes = SubgroupValue::from_prefix::<32>(|lane| lane);
    let members = SubgroupValue::splat_prefix::<32>(super::MEMBERS);
    let a = unsafe { swap_register_lane::<_, 1, 1, 4>(a) };
    let mut native = SubgroupValue::splat_prefix::<32>([0u32; 4]);
    #[rustc_unroll(full)]
    for word in 0..4 {
        let value = unsafe {
            a.map(|v| v[word])
                .shuffle::<32>(members, lanes.map(|lane| 4 * (lane % 8) + lane / 8))
        };
        native.zip_mut(
            value,
            #[inline(always)]
            |_, v, value| v[word] = value,
        );
    }
    native
}
#[cfg(any(clumsy_hip, test))]
#[inline(always)]
unsafe fn amdgpu_fp8_b<const HALF: usize>(b: SubgroupValue<[u32; 2]>) -> SubgroupValue<[u32; 2]> {
    const {
        assert!(HALF < 2);
    }
    let lanes = SubgroupValue::from_prefix::<32>(|lane| lane);
    let members = SubgroupValue::splat_prefix::<32>(super::MEMBERS);
    let word = b.map(|v| v[HALF]);
    let low = unsafe { word.shuffle::<32>(members, lanes.map(|lane| 4 * (lane % 8) + 2 * (lane / 16))) };
    let high = unsafe { word.shuffle::<32>(members, lanes.map(|lane| 4 * (lane % 8) + 2 * (lane / 16) + 1)) };
    low.zip(high, |low, high| [low, high])
}
#[cfg(clumsy_hip)]
#[inline(always)]
unsafe fn amdgpu_fp8_instruction<const E5: bool>(
    a: SubgroupValue<[u32; 2]>,
    b: SubgroupValue<[u32; 2]>,
    c: SubgroupValue<[f32; 8]>,
) -> SubgroupValue<[f32; 8]> {
    a.zip(b, |a, b| (a, b)).zip(c, |(a, b), c| unsafe {
        if E5 {
            clumsy_gpu_intrinsics::amdgpu::wmma_f32_16x16x16_bf8_bf8(a, b, c)
        } else {
            clumsy_gpu_intrinsics::amdgpu::wmma_f32_16x16x16_fp8_fp8(a, b, c)
        }
    })
}
#[cfg(clumsy_hip)]
#[inline(always)]
unsafe fn amdgpu_fp8<const E5: bool>(
    a: SubgroupValue<[u32; 4]>,
    b: SubgroupValue<[u32; 2]>,
    c: SubgroupValue<[f32; 4]>,
) -> SubgroupValue<[f32; 4]> {
    let c = unsafe { amdgpu_wmma_c(c) };
    let c = unsafe { amdgpu_fp8_instruction::<E5>(a.map(|v| [v[0], v[1]]), amdgpu_fp8_b::<0>(b), c) };
    let c = unsafe { amdgpu_fp8_instruction::<E5>(a.map(|v| [v[2], v[3]]), amdgpu_fp8_b::<1>(b), c) };
    unsafe { amdgpu_bf16_result(c) }
}
#[cfg(any(clumsy_hip, test))]
#[inline(always)]
unsafe fn amdgpu_bf16_result(native: SubgroupValue<[f32; 8]>) -> SubgroupValue<[f32; 4]> {
    let lanes = SubgroupValue::from_prefix::<32>(|lane| lane);
    let members = SubgroupValue::splat_prefix::<32>(super::MEMBERS);
    // Select the native column half by lane group before transposing back.
    // Bitwise selection avoids dynamic indexing into the native WMMA vector.
    let packed = native.zip(
        lanes,
        #[inline(always)]
        |v, l| {
            let mask = 0u32.wrapping_sub((l >> 3) & 1);
            core::array::from_fn(
                #[inline(always)]
                |i| f32::from_bits((v[i].to_bits() & !mask) | (v[i + 4].to_bits() & mask)),
            )
        },
    );
    let packed = unsafe { swap_register_lane::<_, 2, 16, 4>(swap_register_lane::<_, 1, 1, 4>(packed)) };
    let source = lanes.map(|l| 2 * (l % 4) + 8 * (l / 16) + (l / 4) % 2 + 16 * ((l / 8) % 2));
    let mut result = SubgroupValue::splat_prefix::<32>([0f32; 4]);
    for i in 0..4 {
        let word = unsafe { packed.map(|v| v[i]).shuffle::<32>(members, source) };
        result.zip_mut(
            word,
            #[inline(always)]
            |_, v, x| v[i] = x,
        );
    }
    result
}
#[cfg(clumsy_hip)]
#[inline(always)]
unsafe fn amdgpu_bf16(
    an: SubgroupValue<[u32; 4]>,
    b: SubgroupValue<[u32; 2]>,
    c: SubgroupValue<[f32; 4]>,
) -> SubgroupValue<[f32; 4]> {
    let (bn, cn) = unsafe { amdgpu_bf16_bc(b, c) };
    let native = an.zip(bn, |a, b| (a, b)).zip(cn, |(a, b), c| unsafe {
        clumsy_gpu_intrinsics::amdgpu::wmma_f32_16x16x16_bf16(a, b, c)
    });
    unsafe { amdgpu_bf16_result(native) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn amdgpu_fp8_routes_match_native_matrix_coordinates() {
        fn check<I: MmaAtom<A = [u32; 4], B = [u32; 2], C = [f32; 4]>>() {
            assert_eq!((I::M, I::N, I::K, size_of::<I::Input>()), (16, 8, 32, 1));
            // Label the two matrix coordinates independently so every raw byte
            // is identified without folding a 512-element matrix into one byte.
            for axis in 0..2 {
                let a = SubgroupValue::from_prefix::<32>(|lane| {
                    core::array::from_fn(|word| {
                        u32::from_le_bytes(core::array::from_fn(|byte| {
                            I::a_cell(lane, (4 * word + byte) as u32)[axis] as u8
                        }))
                    })
                });
                let b = SubgroupValue::from_prefix::<32>(|lane| {
                    core::array::from_fn(|word| {
                        u32::from_le_bytes(core::array::from_fn(|byte| {
                            I::b_cell(lane, (4 * word + byte) as u32)[axis] as u8
                        }))
                    })
                });
                unsafe { amdgpu_fp8_a(a) }.for_each(|lane, words| {
                    for half in 0..2 {
                        for word in 0..2 {
                            for (byte, got) in words[2 * half + word].to_le_bytes().into_iter().enumerate() {
                                // ISA native A: lane selects row and K8 group;
                                // register and byte select consecutive K values.
                                let row = lane as usize % 16;
                                let k = 16 * half + 8 * (lane as usize / 16) + 4 * word + byte;
                                assert_eq!(
                                    got,
                                    [row, k][axis] as u8,
                                    "A axis={axis} lane={lane} half={half} word={word} byte={byte}"
                                );
                            }
                        }
                    }
                });
                for (half, native) in [unsafe { amdgpu_fp8_b::<0>(b) }, unsafe { amdgpu_fp8_b::<1>(b) }]
                    .into_iter()
                    .enumerate()
                {
                    native.for_each(|lane, words| {
                        for (word, packed) in words.into_iter().enumerate() {
                            for (byte, got) in packed.to_le_bytes().into_iter().enumerate() {
                                // Native columns 8..16 duplicate logical 0..8.
                                let column = lane as usize % 8;
                                let k = 16 * half + 8 * (lane as usize / 16) + 4 * word + byte;
                                assert_eq!(
                                    got,
                                    [k, column][axis] as u8,
                                    "B axis={axis} lane={lane} half={half} word={word} byte={byte}"
                                );
                            }
                        }
                    });
                }
            }
            let c = SubgroupValue::from_prefix::<32>(|lane| {
                core::array::from_fn(|i| {
                    let [row, column] = I::c_cell(lane, i as u32);
                    f32::from_bits(0x3f000000 + 8 * row + column)
                })
            });
            let native_c = unsafe { amdgpu_wmma_c(c) };
            native_c.for_each(|lane, values| {
                for (i, value) in values.into_iter().enumerate() {
                    let row = 8 * (lane as usize / 16) + i;
                    let column = lane as usize % 8;
                    assert_eq!(
                        value.to_bits(),
                        0x3f000000 + (8 * row + column) as u32,
                        "C lane={lane} register={i}"
                    );
                }
            });
            unsafe { amdgpu_bf16_result(native_c) }
                .zip(c, |got, expected| {
                    assert_eq!(got.map(f32::to_bits), expected.map(f32::to_bits));
                })
                .for_each(|_, ()| {});
            // Label native D directly from the ISA coordinates, preserving the
            // duplicated N8 columns, to check result routing independently of C.
            let native_d = SubgroupValue::from_prefix::<32>(|lane| {
                core::array::from_fn(|i| {
                    let row = 8 * (lane as usize / 16) + i;
                    let column = lane as usize % 8;
                    f32::from_bits(0x40000000 + (8 * row + column) as u32)
                })
            });
            unsafe { amdgpu_bf16_result(native_d) }.for_each(|lane, values| {
                for (i, value) in values.into_iter().enumerate() {
                    let [row, column] = I::c_cell(lane, i as u32);
                    assert_eq!(
                        value.to_bits(),
                        0x40000000 + 8 * row + column,
                        "D lane={lane} register={i}"
                    );
                }
            });
        }
        check::<FloatMma<F8E4M3FN, f32>>();
        check::<FloatMma<F8E5M2, f32>>();
    }

    #[test]
    fn amdgpu_fragment_routing_preserves_logical_layout() {
        let a = SubgroupValue::from_prefix::<32>(|lane| core::array::from_fn(|i| 4 * lane + i as u32));
        let b = SubgroupValue::from_prefix::<32>(|lane| core::array::from_fn(|i| 2 * lane + i as u32));
        let c = SubgroupValue::from_prefix::<32>(|lane| {
            core::array::from_fn(|i| f32::from_bits(0x3f000000 + 4 * lane + i as u32))
        });
        let an = unsafe { amdgpu_bf16_a(a) };
        let (bn, cn) = unsafe { amdgpu_bf16_bc(b, c) };
        an.for_each(|lane, v| {
            for (w, value) in v.into_iter().enumerate() {
                assert_eq!(value, 4 * (4 * (lane % 8) + w as u32) + lane / 8);
            }
        });
        bn.for_each(|lane, v| {
            for (w, value) in v.into_iter().enumerate() {
                assert_eq!(value, 2 * (4 * (lane % 8) + w as u32) + lane / 16);
            }
        });
        cn.for_each(|lane, v| {
            for (j, value) in v.into_iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    0x3f000000 + 4 * (4 * j as u32 + (lane % 8) / 2) + 2 * (lane / 16) + lane % 2
                );
            }
        });
        unsafe { amdgpu_bf16_result(cn) }
            .zip(c, |actual, expected| {
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits))
            })
            .for_each(|_, ()| {});
        let native = SubgroupValue::from_prefix::<32>(|lane| {
            core::array::from_fn(|i| f32::from_bits(0x40000000 + 8 * (lane & !8) + i as u32))
        });
        unsafe { amdgpu_bf16_result(native) }.for_each(|lane, v| {
            for (i, value) in v.into_iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    0x40000000 + 8 * (16 * (i as u32 / 2) + 2 * (lane % 4) + i as u32 % 2) + lane / 4
                );
            }
        });
    }
}
