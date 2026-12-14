//! Masked dense rotations using the existing Compact TF32 matrix atom layout.
//! The producer converts strided inputs in shared memory; no full F32 copy is
//! allocated. The Tensor caller selects this worker only under Fast; direct
//! tiled entries explicitly round operands to TF32.
use super::TransformArgs;
use clumsy_compute::{
    Cast,
    CastImpl,
    execution,
    layout::{
        Layout,
        Mapping,
        XorSwizzle,
    },
    memory::{
        Memory,
        MemoryValue,
    },
    mma::{
        MmaAtom,
        TiledMma,
    },
    nn::gemm::mma::DenseTf32,
    workgroup::{
        WorkItemDomain,
        WorkgroupValue,
        shared_barrier,
    },
};

pub(super) const ROWS: usize = 64;
pub(super) const COLUMNS: usize = 64;
pub(super) const SUBGROUPS: usize = 4;
const PANEL: usize = 16;
const WORKGROUP_SIZE: usize = SUBGROUPS * 32;
const WORDS: usize = (ROWS + COLUMNS) * PANEL;

/// # Safety
/// Same mapped-region contract as the exported transforms. Native calls use
/// exactly four complete 32-lane subgroups. Every shared panel is initialized and
/// published before consumption, and all consumers finish before its reuse.
#[inline(always)]
#[allow(
    clippy::needless_range_loop,
    reason = "fixed fragment-to-output mapping, as in TiledMma::store"
)]
pub(super) unsafe fn run<I: MemoryValue + CastImpl<f32>, O: MemoryValue, const TRANSPOSE: bool>(
    args: TransformArgs<I, O>,
) where
    f32: CastImpl<O>,
{
    let dim = args.dim as usize;
    let rows = (args.len as usize).div_ceil(dim);
    let columns = dim.div_ceil(COLUMNS);
    let tiles = rows.div_ceil(ROWS) * columns;
    let linear_rows = args.strides[1].checked_mul(u64::from(args.heads)) == Some(args.strides[0]);
    let mma = TiledMma::<DenseTf32, 2, 4>::new();
    let al = Layout::strided_bytes([ROWS, PANEL], [PANEL * 4, 4]).then(XorSwizzle::<2, 4, 3>);
    let bl = if TRANSPOSE {
        Layout::strided_bytes([PANEL, COLUMNS], [COLUMNS * 4, 4])
    } else {
        Layout::strided_bytes([PANEL, COLUMNS], [4, PANEL * 4])
    }
    .then(XorSwizzle::<2, 4, 3>);
    clumsy_compute::with_workgroup_scratch!(|scratch: [f32; WORDS]| {
        let sa = scratch.cast::<u8>();
        let sb = scratch.offset_elements(ROWS * PANEL).cast::<u8>();
        let mut tile = execution::workgroup_id_x() as usize;
        let stride = execution::num_workgroups_x() as usize;
        while tile < tiles {
            let row = tile / columns * ROWS;
            let column = tile % columns * COLUMNS;
            let mut acc = WorkgroupValue::<_, SUBGROUPS, 32>::from_fn(
                #[inline(always)]
                |_| mma.zero(),
            );
            for panel in (0..dim).step_by(PANEL) {
                WorkItemDomain::Full(WORKGROUP_SIZE as u32).for_each_item(
                    #[inline(always)]
                    |local_id| {
                        for pos in (local_id..(ROWS * PANEL) as u32).step_by(WORKGROUP_SIZE) {
                            let m = pos / PANEL as u32;
                            let p = pos % PANEL as u32;
                            let r = row + m as usize;
                            let k = panel + p as usize;
                            let value = if r < rows && k < dim {
                                let base = if linear_rows {
                                    r * args.strides[1] as usize
                                } else {
                                    r / args.heads as usize * args.strides[0] as usize
                                        + r % args.heads as usize * args.strides[1] as usize
                                };
                                unsafe { args.input.get(base + k * args.strides[2] as usize) }.conv::<f32>()
                            } else {
                                0.
                            };
                            unsafe {
                                sa.offset_elements(al.map_unchecked([m as usize, p as usize]))
                                    .cast::<f32>()
                                    .store(value);
                            }
                        }
                        for pos in (local_id..(PANEL * COLUMNS) as u32).step_by(WORKGROUP_SIZE) {
                            // Both orientations read adjacent physical rotation
                            // elements. Query keeps [N,K], inverse keeps [K,N].
                            let (k, n) = if TRANSPOSE {
                                (pos / COLUMNS as u32, pos % COLUMNS as u32)
                            } else {
                                (pos % PANEL as u32, pos / PANEL as u32)
                            };
                            let r = panel + k as usize;
                            let c = column + n as usize;
                            let value = if r < dim && c < dim {
                                unsafe { args.rotation.get(if TRANSPOSE { r * dim + c } else { c * dim + r }) }
                            } else {
                                0.
                            };
                            unsafe {
                                sb.offset_elements(bl.map_unchecked([k as usize, n as usize]))
                                    .cast::<f32>()
                                    .store(value);
                            }
                        }
                    },
                );
                unsafe { shared_barrier() };
                acc.for_each_mut(
                    #[inline(always)]
                    |subgroup, c| {
                        let r = (subgroup / 2 * 32) as usize;
                        let n = (subgroup % 2 * 32) as usize;
                        #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
                        for k in 0..PANEL / DenseTf32::K {
                            unsafe {
                                let a = mma.load_a_mapped(&sa, al, [r, k * DenseTf32::K]);
                                let b = if TRANSPOSE {
                                    mma.load_b_mapped::<false>(&sb, bl, [k * DenseTf32::K, n])
                                } else {
                                    mma.load_b_mapped::<true>(&sb, bl, [k * DenseTf32::K, n])
                                };
                                mma.accumulate(c, a, b);
                            }
                        }
                    },
                );
                unsafe { shared_barrier() };
            }
            acc.for_each(
                #[inline(always)]
                |subgroup, c| {
                    let r = row + (subgroup / 2 * 32) as usize;
                    let n = column + (subgroup % 2 * 32) as usize;
                    #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
                    for m in 0..2 {
                        #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
                        for j in 0..4 {
                            c[m][j].for_each(
                                #[inline(always)]
                                |lane, fragment| {
                                    let values = DenseTf32::output(fragment);
                                    #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
                                    for i in 0..4 {
                                        let [mr, nr] = DenseTf32::c_cell(lane, i);
                                        let row = r + m * DenseTf32::M + mr as usize;
                                        let col = n + j * DenseTf32::N + nr as usize;
                                        let index = row * dim + col;
                                        if row < rows && col < dim && index < args.len as usize {
                                            unsafe { args.output.set(index, values[i as usize].conv::<O>()) };
                                        }
                                    }
                                },
                            );
                        }
                    }
                },
            );
            if tiles - tile <= stride {
                break;
            }
            tile += stride;
        }
    });
}
