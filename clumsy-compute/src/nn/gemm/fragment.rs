//! Pure-ALU FP32 register-level 4x4 outer-product and tiled GEMM worker.
use super::Dense;
use crate::{
    FusedMulAdd,
    Simd128,
    execution,
    layout::{
        ByteOffset,
        Layout,
        Mapping,
    },
    memory::{
        AsyncCopyTarget,
        CpAsync,
        Global,
        Memory,
        ReadWrite,
        TiledCopy,
    },
    workgroup::Workgroup,
};
#[derive(Clone, Copy)]
pub struct Fragment4 {
    c00: f32,
    c01: f32,
    c02: f32,
    c03: f32,
    c10: f32,
    c11: f32,
    c12: f32,
    c13: f32,
    c20: f32,
    c21: f32,
    c22: f32,
    c23: f32,
    c30: f32,
    c31: f32,
    c32: f32,
    c33: f32,
}
impl Fragment4 {
    #[inline(always)]
    pub fn zero() -> Self {
        Self {
            c00: 0.,
            c01: 0.,
            c02: 0.,
            c03: 0.,
            c10: 0.,
            c11: 0.,
            c12: 0.,
            c13: 0.,
            c20: 0.,
            c21: 0.,
            c22: 0.,
            c23: 0.,
            c30: 0.,
            c31: 0.,
            c32: 0.,
            c33: 0.,
        }
    }
    #[inline(always)]
    pub fn step(&mut self, a: [f32; 4], b: [f32; 4]) {
        macro_rules! fma {
            ($dest:ident,$i:literal,$j:literal) => {
                self.$dest = FusedMulAdd::mul_add(a[$i], b[$j], self.$dest);
            };
        }
        fma!(c00, 0, 0);
        fma!(c01, 0, 1);
        fma!(c02, 0, 2);
        fma!(c03, 0, 3);
        fma!(c10, 1, 0);
        fma!(c11, 1, 1);
        fma!(c12, 1, 2);
        fma!(c13, 1, 3);
        fma!(c20, 2, 0);
        fma!(c21, 2, 1);
        fma!(c22, 2, 2);
        fma!(c23, 2, 3);
        fma!(c30, 3, 0);
        fma!(c31, 3, 1);
        fma!(c32, 3, 2);
        fma!(c33, 3, 3);
    }
    /// # Safety
    /// The caller proves a complete, nonaliased 4x4 submatrix inside C.
    #[inline(always)]
    pub unsafe fn write(&self, base: impl Memory<f32, Access = ReadWrite>, n: usize, r: usize, c: usize) {
        macro_rules! store {
            ($field:ident,$i:literal,$j:literal) => {
                unsafe {
                    base.set((r + $i) * n + c + $j, self.$field);
                }
            };
        }
        store!(c00, 0, 0);
        store!(c01, 0, 1);
        store!(c02, 0, 2);
        store!(c03, 0, 3);
        store!(c10, 1, 0);
        store!(c11, 1, 1);
        store!(c12, 1, 2);
        store!(c13, 1, 3);
        store!(c20, 2, 0);
        store!(c21, 2, 1);
        store!(c22, 2, 2);
        store!(c23, 2, 3);
        store!(c30, 3, 0);
        store!(c31, 3, 1);
        store!(c32, 3, 2);
        store!(c33, 3, 3);
    }
    /// Four aligned 128-bit stores instead of sixteen scalar stores.
    /// Used by aligned complete tiles; scalar stores remain available for others.
    /// # Safety
    /// Every output row begins at 16-byte alignment, and c%4==0. The
    /// caller owns a separate complete 4x4 dense matrix subregion of C.
    #[inline(always)]
    pub unsafe fn write_vector(&self, base: impl Memory<f32, Access = ReadWrite>, n: usize, r: usize, c: usize) {
        unsafe {
            base.offset_elements(r * n + c)
                .store(Simd128::<f32>::from_buffer([self.c00, self.c01, self.c02, self.c03]));
            base.offset_elements((r + 1) * n + c)
                .store(Simd128::<f32>::from_buffer([self.c10, self.c11, self.c12, self.c13]));
            base.offset_elements((r + 2) * n + c)
                .store(Simd128::<f32>::from_buffer([self.c20, self.c21, self.c22, self.c23]));
            base.offset_elements((r + 3) * n + c)
                .store(Simd128::<f32>::from_buffer([self.c30, self.c31, self.c32, self.c33]));
        }
    }
}

pub type Shape = super::AluGemm<f32, 8, 2, 16, 32, 8, 2>;
const BK: usize = Shape::K;
const STAGES: usize = Shape::STAGES;
pub const SHARED_WORDS: usize = (Shape::M + Shape::N) * BK * STAGES;
/// # Safety
/// Complete aligned row-major F32 matrices, disjoint output, positive K,
/// 64x64x8 tile multiples and 256 convergent work items on native targets.
/// `scratch` is SHARED_WORDS u32 of private per-workgroup shared memory aligned to
/// 16 bytes and remains exclusive until all participating work items return.
#[inline(always)]
pub unsafe fn run<S: Memory<u32, Access = ReadWrite>>(args: &impl Dense<f32, Dim = u64>, scratch: S)
where
    S::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
    <S::Rebind<u8> as Memory<u8>>::Rebind<u8>: AsyncCopyTarget<Global<u8>>,
{
    const TILE: usize = Shape::M;
    let (m, n, k) = (args.m() as usize, args.n() as usize, args.k() as usize);

    let bytes = scratch.cast::<u8>();
    let source_a = Global::new(args.lhs().as_ptr()).cast::<u8>();
    let source_b = Global::new(args.rhs().as_ptr()).cast::<u8>();
    let output = unsafe { args.output().read_write() };
    let la = Layout::row_major::<u8>([TILE, BK * 4]);
    let lb = Layout::row_major::<u8>([BK, TILE * 4]);
    let copy_a = TiledCopy::<u8, { 256 / crate::subgroup::DEFAULT_LANES }, 16>::new([TILE, BK * 4]);
    let copy_b = TiledCopy::<u8, { 256 / crate::subgroup::DEFAULT_LANES }, 16>::new([BK, TILE * 4]);
    let stage_bytes = TILE * BK * 8;
    let tiles_n = n / TILE;
    let total = m / TILE * tiles_n;
    let mut tile = execution::workgroup_id_x() as usize;
    while tile < total {
        // A zero column count would make total zero and the loop inactive.
        let tiles_n = unsafe { core::num::NonZeroUsize::new_unchecked(tiles_n) }.get();
        let row = tile / tiles_n * TILE;
        let col = tile % tiles_n * TILE;
        let mut workgroup = Workgroup::<_, 256>::new(Fragment4::zero());
        unsafe {
            // An active full tile and positive K use complete, addressable
            // operands. Their byte pitches and affine offsets fit usize.
            // No matrix backing is required when there is no active tile.
            let ga = Layout::strided_bytes_unchecked([m, k * 4], [k * 4, 1]);
            let gb = Layout::strided_bytes_unchecked([k, n * 4], [n * 4, 1]);
            CpAsync::staged_shared::<STAGES>(
                k / BK,
                |step, slot| {
                    let stage = slot * stage_bytes;
                    copy_a.copy_async_with_hint(
                        super::COPY_PREFETCH,
                        &source_a,
                        ga.tile([TILE, BK * 4], [row, step * BK * 4]),
                        &bytes,
                        la.then(ByteOffset(stage)),
                    );
                    copy_b.copy_async_with_hint(
                        super::COPY_PREFETCH,
                        &source_b,
                        gb.tile([BK, TILE * 4], [step * BK, col * 4]),
                        &bytes,
                        lb.then(ByteOffset(stage + TILE * BK * 4)),
                    );
                },
                |_, slot| {
                    workgroup.phase::<256>(
                        #[inline(always)]
                        |work_item, acc00| {
                            let lane = work_item.x % 32;
                            let subgroup = work_item.x / 32;
                            let local_r = ((subgroup / 2) * 16 + (lane / 8) * 4) as usize;
                            let local_c = ((subgroup % 2) * 32 + (lane % 8) * 4) as usize;
                            let words = bytes.cast::<f32>();
                            let a = words.offset_elements(slot * TILE * BK * 2);
                            let b = words.offset_elements(slot * TILE * BK * 2 + TILE * BK);
                            // Read adjacent K values as vectors without depending on scalar-load
                            // combining across the phase. The FMA sequence still advances K in order.
                            for p in (0..BK).step_by(4) {
                                let ar = local_r * BK + p;
                                let a0 = a.offset_elements(ar).load::<Simd128<f32>>().into_buffer();
                                let a1 = a.offset_elements(ar + BK).load::<Simd128<f32>>().into_buffer();
                                let a2 = a.offset_elements(ar + BK * 2).load::<Simd128<f32>>().into_buffer();
                                let a3 = a.offset_elements(ar + BK * 3).load::<Simd128<f32>>().into_buffer();
                                for q in 0..4 {
                                    let b0 = b
                                        .offset_elements((p + q) * TILE + local_c)
                                        .load::<Simd128<f32>>()
                                        .into_buffer();
                                    acc00.step([a0[q], a1[q], a2[q], a3[q]], b0);
                                }
                            }
                        },
                    );
                },
            );
        }
        workgroup.phase::<256>(
            #[inline(always)]
            |work_item, acc00| {
                let lane = work_item.x % 32;
                let subgroup = work_item.x / 32;
                let local_r = ((subgroup / 2) * 16 + (lane / 8) * 4) as usize;
                let local_c = ((subgroup % 2) * 32 + (lane % 8) * 4) as usize;
                unsafe {
                    acc00.write(output, n, row + local_r, col + local_c);
                }
            },
        );

        tile += execution::num_workgroups_x() as usize;
    }
}
