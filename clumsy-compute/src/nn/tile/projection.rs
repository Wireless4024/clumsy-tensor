//! Single-matrix projection for channel planes and basis changes. Callers
//! own their element indexing and final conversion, not a dense GEMM packet.
use super::*;
use crate::{
    execution,
    memory::WorkgroupScratch,
    workgroup::shared_barrier,
};

const SIDE: usize = 32;
const DEPTH: usize = 16;
pub const THREADS: usize = 128;
pub const SIZE: usize = 2 * SIDE * DEPTH;

#[inline(always)]
pub fn tiles(rows: u64, cols: u64) -> u64 {
    rows.div_ceil(SIDE as u64) * cols.div_ceil(SIDE as u64)
}

/// Multiply `[m,k]` by `[k,n]` with F32 accumulation. Loaders are called
/// only for live coordinates; the entire tail panel is initialized.
///
/// # Safety
/// Use a 16×16, 32-lane atom with its expected workgroup memory and
/// `THREADS` convergent participants. `scratch` provides `SIZE` exclusive
/// aligned elements; the callables read valid input elements and write
/// unique, disjoint output elements without collectives. Extents, addresses
/// and tile counts fit usize. The default value of T is zero.
#[inline(always)]
pub unsafe fn run<T: MemoryValue + Default, Op: Atom<A = T, B = T, Acc = [f32; 8]>>(
    [m, n, k]: [usize; 3],
    scratch: WorkgroupScratch<T>,
    left: impl Fn(usize, usize) -> T,
    right: impl Fn(usize, usize) -> T,
    store: impl Fn(usize, usize, f32),
) {
    const { assert!(Op::M == 16 && Op::N == 16 && Op::ITEMS == 32 && DEPTH.is_multiple_of(Op::K)) };
    let a = scratch;
    let b = a.offset_elements(SIDE * DEPTH);
    let mut job = execution::workgroup_id_x() as usize;
    while job < tiles(m as u64, n as u64) as usize {
        let row = job / n.div_ceil(SIDE) * SIDE;
        let col = job % n.div_ceil(SIDE) * SIDE;
        let mut acc = Workgroup::<_, THREADS>::new(Op::zero());
        let origin = |item: u32| (item as usize / 64 * 16, item as usize / 32 % 2 * 16);
        unsafe {
            for chunk in 0..k.div_ceil(DEPTH) {
                let start = chunk * DEPTH;
                acc.phase_linear(
                    #[inline(always)]
                    |item, _| {
                        for i in 0..SIDE * DEPTH / THREADS {
                            let at = i * THREADS + item as usize;
                            let (r, d) = (row + at / DEPTH, start + at % DEPTH);
                            a.set(
                                Op::A_LAYOUT.index::<DEPTH>(at),
                                if r < m && d < k { left(r, d) } else { T::default() },
                            );
                            let (d, c) = (start + at / SIDE, col + at % SIDE);
                            b.set(
                                Op::B_LAYOUT.index::<SIDE>(at),
                                if d < k && c < n { right(d, c) } else { T::default() },
                            );
                        }
                    },
                );
                shared_barrier();
                acc.phase_linear(
                    #[inline(always)]
                    |item, sum| {
                        let (r, c) = origin(item);
                        let mut d = 0;
                        while d < DEPTH {
                            Op::mac(
                                Op::left::<DEPTH>(item % 32, a, r * DEPTH + d),
                                Op::right::<SIDE>(item % 32, b, d * SIDE + c),
                                sum,
                            );
                            d += Op::K;
                        }
                    },
                );
                shared_barrier();
            }
            acc.phase_linear(
                #[inline(always)]
                |item, sum| {
                    let (r, c) = origin(item);
                    for (i, &value) in sum.iter().enumerate() {
                        let (dr, dc) = Op::cell(item % 32, i);
                        let (r, c) = (row + r + dr as usize, col + c + dc as usize);
                        if r < m && c < n {
                            store(r, c, value);
                        }
                    }
                },
            );
        }
        job += execution::num_workgroups_x() as usize;
    }
}
