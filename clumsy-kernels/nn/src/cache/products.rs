//! Share a K/V panel across consecutive causal queries. A packed batch can
//! change table or restart positions anywhere, including inside a tile.
use super::*;
use clumsy_compute::{
    memory::MemoryInfo,
    nn::tile::{
        Fma,
        Registers,
        Tile,
    },
    workgroup::{
        Workgroup,
        shared_barrier,
    },
};

type Dot = Registers<Fma<f32, 2, 16, 4>, 4, 1>;
const THREADS: usize = 128;
pub(super) const ROWS: usize = THREADS / Dot::ITEMS * Dot::M;
const COLS: usize = Dot::N;
const K: usize = 16;
// Keep aligned four-wide reads while spreading the transposed K stores.
const PITCH: usize = COLS + 4;
const SIZE: usize = (ROWS + PITCH) * K;

#[inline(always)]
unsafe fn load4(src: Global<f32>, stride: usize, remaining: usize) -> [f32; 4] {
    if stride == 1 && remaining >= 4 && src.is_aligned_by(16) {
        unsafe { src.load_aligned() }
    } else {
        core::array::from_fn(|i| {
            if i < remaining {
                unsafe { src.get(i * stride) }
            } else {
                0.
            }
        })
    }
}

#[inline(always)]
fn grid<const QK: bool>(a: &Paged) -> (usize, usize) {
    let width = if QK { a.max_len } else { a.dim } as usize;
    let cols = width.div_ceil(COLS);
    (cols, (a.tokens as usize).div_ceil(ROWS) * a.heads as usize * cols)
}

#[cfg(clumsy_host)]
pub(super) fn plan<const QK: bool>(a: &Paged, ctx: &LaunchContext<'_>) -> PlanResult {
    let work = admit::<QK>(a)?;
    LaunchPlan::subgroups(
        work,
        THREADS as u32 / ctx.gpu.lanes()?.get(),
        grid::<QK>(a).1 as u64,
        0,
        ctx,
    )
}

#[inline(always)]
pub(super) unsafe fn prefill<const QK: bool>(a: Paged) {
    let (cols, jobs) = grid::<QK>(&a);
    let (dim, len, heads) = (a.dim as usize, a.max_len as usize, a.heads as usize);
    let width = if QK { len } else { dim };
    clumsy_compute::with_workgroup_scratch!(|scratch: [f32; SIZE]| {
        let right = scratch.offset_elements(ROWS * K);
        let mut job = execution::workgroup_id_x() as usize;
        unsafe {
            while job < jobs {
                let col = job % cols * COLS;
                let head = job / cols % heads;
                let kv = head / (heads / a.kv_heads as usize);
                let mut token = job / cols / heads * ROWS;
                let end = (token + ROWS).min(a.tokens as usize);
                while token < end {
                    let table = a.queries.get(2 * token) as usize;
                    let visible = a.queries.get(2 * token + 1) as usize + 1;
                    let mut count = 1;
                    while token + count < end
                        && a.queries.get(2 * (token + count)) as usize == table
                        && a.queries.get(2 * (token + count) + 1) as usize == visible + count - 1
                    {
                        count += 1;
                    }
                    let base = |key: usize| {
                        let block = key as u32 / a.block_size;
                        let slot = a.tables.get(table + block as usize) as usize * a.block_size as usize
                            + (key as u32 % a.block_size) as usize;
                        (slot * a.kv_heads as usize + kv) * dim
                    };
                    let mut workers = Workgroup::<_, THREADS>::new(Dot::zero());
                    let depth = if QK { dim } else { visible };
                    for panel in 0..depth.div_ceil(K) {
                        let start = panel * K;
                        workers.phase_linear(
                            #[inline(always)]
                            |item, _| {
                                const { assert!(ROWS * K == THREADS * 4) };
                                let at = item as usize * 4;
                                let (r, d) = (at / K, start + at % K);
                                let x = if r < count && d < depth {
                                    let (offset, stride) = if QK {
                                        (offset(a.query_strides, token + r, head, d), a.query_strides[2] as usize)
                                    } else {
                                        (((token + r) * heads + head) * len + d, 1)
                                    };
                                    load4(a.input.offset_elements(offset), stride, depth - d)
                                } else {
                                    [0.; 4]
                                };
                                scratch.offset_elements(at).store_aligned(x);
                                for i in 0..K * COLS / (4 * THREADS) {
                                    let at = (i * THREADS + item as usize) * 4;
                                    let (k, c) = if QK { (at % K, at / K) } else { (at / COLS, at % COLS) };
                                    let (key, channel) = if QK { (col + c, start + k) } else { (start + k, col + c) };
                                    let x = if start + k < depth && key < visible + count - 1 && channel < dim {
                                        load4(a.cache.offset_elements(base(key) + channel), 1, dim - channel)
                                    } else {
                                        [0.; 4]
                                    };
                                    if QK {
                                        for (j, value) in x.into_iter().enumerate() {
                                            right.set((k + j) * PITCH + c, value);
                                        }
                                    } else {
                                        right.offset_elements(k * PITCH + c).store_aligned(x);
                                    }
                                }
                            },
                        );
                        shared_barrier();
                        workers.phase_linear(
                            #[inline(always)]
                            |item, sum| {
                                let row = item as usize / Dot::ITEMS * Dot::M;
                                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                                for d in 0..K {
                                    Dot::step::<K, PITCH>(
                                        item % Dot::ITEMS as u32,
                                        sum,
                                        scratch,
                                        right,
                                        row * K + d,
                                        d * PITCH,
                                    );
                                }
                            },
                        );
                        shared_barrier();
                    }
                    workers.phase_linear(
                        #[inline(always)]
                        |item, sum| {
                            let row = item as usize / Dot::ITEMS * Dot::M;
                            #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                            for i in 0..4 {
                                let (r, c) = Dot::cell(item % Dot::ITEMS as u32, i * 4);
                                let (r, c) = (row + r as usize, col + c as usize);
                                if r < count && c < width {
                                    let query = (token + r) * heads + head;
                                    let mut packet = sum[i][0];
                                    if !QK {
                                        // Only this row's own causal tail: even 0 * NaN
                                        // from another row's future V would poison it.
                                        for key in visible..visible + r {
                                            let weight = a.input.get(query * len + key);
                                            let source = base(key) + c;
                                            for (j, x) in packet.iter_mut().enumerate() {
                                                if c + j < width {
                                                    *x = FusedMulAdd::mul_add(weight, a.cache.get(source + j), *x);
                                                }
                                            }
                                        }
                                    }
                                    if QK {
                                        for (j, x) in packet.iter_mut().enumerate() {
                                            *x = if c + j < visible + r {
                                                *x * a.scale
                                            } else {
                                                f32::NEG_INFINITY
                                            };
                                        }
                                    }
                                    let dst = a.output.offset_elements(query * width + c);
                                    if c + 4 <= width && dst.is_aligned_by(16) {
                                        dst.store_aligned(packet);
                                    } else {
                                        for (j, x) in packet.into_iter().enumerate() {
                                            if c + j < width {
                                                dst.set(j, x);
                                            }
                                        }
                                    }
                                }
                            }
                        },
                    );
                    token += count;
                }
                job += execution::num_workgroups_x() as usize;
            }
        }
    });
}
