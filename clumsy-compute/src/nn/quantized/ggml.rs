//! Dense, unfused GGML integer products. Views are in logical values; temporary
//! operands are in the layout selected by the consuming product. See the GGML
//! b12556 attribution in THIRD_PARTY_NOTICES.md.
use super::Matmul;
pub mod tiled;
use crate::{
    BF16,
    encoding::ggml::{
        activation::{
            self,
            Q8Block,
            Scales,
        },
        vecdot::VectorWeight,
    },
    execution,
    memory::{
        Memory,
        ReadWrite,
        Writable,
    },
    subgroup::{
        DEFAULT_LANES,
        SubgroupValue,
    },
    workgroup::{
        WorkgroupValue,
        shared_barrier,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperandLayout {
    Vector,
    Matrix(Scales),
    Fragment(Scales),
}

/// Packed words per native integer WMMA operand in this wave32 image.
#[cfg(clumsy_hip)]
pub const I8_WMMA_WORDS: u8 = crate::matrix::i8::WORDS;

/// Native integer matrix instruction and operand ABI compiled into this image.
pub const I8_MMQ: crate::image::I8Mmq = crate::matrix::i8::IMPLEMENTATION;

pub const MMQ_WORKGROUP_SIZE: usize = 256;

impl OperandLayout {
    pub fn extent(self, k: usize) -> Option<usize> {
        if matches!(self, Self::Fragment(_)) {
            Some(k)
        } else {
            k.checked_next_multiple_of(512)
        }
    }
    /// Number of bytes including the reference's zero K/column padding.
    pub fn bytes(self, m: usize, k: usize, batches: usize) -> Option<usize> {
        let extent = self.extent(k)?;
        let rows = if matches!(self, Self::Fragment(_)) {
            m.checked_next_multiple_of(8)?
        } else {
            m
        };
        (extent / 32).checked_mul(rows)?.checked_mul(batches)?.checked_mul(36)
    }
}

/// Pack consecutive F32 rows without decoding a linear subgroup index into batch and row.
/// # Safety
/// `x` holds `rows * k` values; `dst` holds disjoint aligned blocks for `rows * extent`
/// values, with `extent` padded to a multiple of 512. CUDA/HIP launches use
/// `workgroup_size = [256, 1, 1]` and `workgroup_count = [extent / 256, rows, 1]`.
/// A shader workgroup is one logical subgroup and strides over whole rows.
/// `extent - 1` fits u32.
#[inline(always)]
pub unsafe fn pack_vector_rows(
    x: impl Memory<f32>,
    dst: impl Memory<Q8Block, Access: Writable>,
    rows: usize,
    k: usize,
    extent: usize,
) {
    let pack_subgroup = |row: usize, col: u32| {
        let v = SubgroupValue::from_fn(|lane| {
            let i = (col + lane) as usize;
            if i < k { unsafe { x.get(row * k + i) } } else { 0.0 }
        });
        unsafe { activation::vector_operand(v, dst.offset_elements((row * extent + col as usize) / 32)) };
    };
    if cfg!(any(clumsy_cuda, clumsy_hip)) {
        let col = execution::workgroup_id_x() * 256 + (execution::local_id_x() & !(DEFAULT_LANES as u32 - 1));
        pack_subgroup(execution::workgroup_id_y() as usize, col);
    } else {
        for row in (execution::workgroup_id_x() as usize..rows).step_by(execution::num_workgroups_x() as usize) {
            for col in (0..extent).step_by(DEFAULT_LANES) {
                pack_subgroup(row, col as u32);
            }
        }
    }
}

/// Write the selected Q8 operand, including logical zeros for padded columns/K.
/// # Safety
/// Full native subgroups, 1-D grid. Initialized BF16 or F32 rows as indicated; `dst` is disjoint,
/// aligned to 16 and sized by `layout.bytes`. Fragment K is divisible by 256.
/// Shaders use one logical subgroup per workgroup for uniform collective loops.
#[inline(always)]
pub unsafe fn pack(
    args: &Matmul<impl Memory<u8>, impl Memory<u8>, impl Memory<u8, Access: Writable>, impl Memory<u64>>,
    bf16: bool,
    layout: OperandLayout,
    extent: usize,
    dst: impl Memory<u8, Access: Writable>,
) {
    let vector = matches!(layout, OperandLayout::Vector);
    let fragment = matches!(layout, OperandLayout::Fragment(_));
    let rows = if fragment { args.m.next_multiple_of(8) } else { args.m };
    let width = DEFAULT_LANES * if vector { 1 } else { 4 };
    let chunks = extent.div_ceil(width);
    if args.n == 0 || args.m == 0 || chunks == 0 {
        return;
    }
    let batches = args.len / args.n / args.m;
    let (first, stride) = if cfg!(any(clumsy_cuda, clumsy_hip)) {
        (
            execution::global_id_x() / DEFAULT_LANES,
            execution::global_size_x() / DEFAULT_LANES,
        )
    } else {
        (
            execution::workgroup_id_x() as usize,
            execution::num_workgroups_x() as usize,
        )
    };
    for subgroup in (first..batches * rows * chunks).step_by(stride) {
        let (batch, chunk, row) = if vector {
            let group = subgroup / chunks;
            (group / rows, subgroup % chunks, group % rows)
        } else {
            let group = subgroup / rows;
            (group / chunks, group % chunks, subgroup % rows)
        };
        let start = chunk * width;
        let left = unsafe { args.offsets(row.min(args.m - 1), 0, batch) }.0;
        let read = |k: usize| {
            if row < args.m && k < args.k {
                let i = left + k * args.lhs_strides[1];
                if bf16 {
                    unsafe { args.lhs.cast::<BF16>().get(i).to_f32() }
                } else {
                    unsafe { args.lhs.cast::<f32>().get(i) }
                }
            } else {
                0.0
            }
        };
        match layout {
            OperandLayout::Vector => {
                let x = SubgroupValue::from_fn(|lane| read(start + lane as usize));
                let block = dst
                    .cast::<Q8Block>()
                    .offset_elements(((batch * rows + row) * extent + start) / 32);
                unsafe {
                    activation::vector_operand(x, block);
                }
            }
            OperandLayout::Matrix(scales) | OperandLayout::Fragment(scales) => {
                let x = SubgroupValue::from_fn(|lane| core::array::from_fn(|j| read(start + 4 * lane as usize + j)));
                unsafe {
                    activation::matrix_operand(x, scales, |lane, q, d, sum| {
                        let k = start + 4 * lane;
                        if k >= extent {
                            return;
                        }
                        if fragment {
                            let group = ((batch * (extent / 256) + k / 256) * (rows / 8) + row / 8) * 576;
                            activation::write_fragment(
                                dst.cast::<u32>().offset_elements(group),
                                scales,
                                row % 8,
                                k % 256,
                                q,
                                d,
                                sum,
                            );
                        } else {
                            let block = ((batch * (extent / 128) + k / 128) * rows + row) * 36;
                            activation::write_matrix(
                                dst.cast::<u32>().offset_elements(block),
                                scales,
                                k % 128,
                                q,
                                d,
                                sum,
                            );
                        }
                    });
                }
            }
        }
    }
}

/// Dense, unfused `mul_mat_vec_q`. Each weight block is partitioned between
/// `B::LANES` work items. Corresponding lanes of all subgroups are added in order
/// before the XOR reduction, independently for every activation and weight row.
/// # Safety
/// Nonzero dimensions, K-contiguous complete aligned blocks and valid batch
/// offsets. `y` contains row-major initialized Q8 blocks with stride `pitch`.
/// `W` full subgroups per workgroup and `(W-1)*M*R*DEFAULT_LANES` shared floats; fresh output
/// of the indicated dtype. `M` and `R` tile the activation and weight rows.
// A host build with debug assertions compiles this worker once per format and
// tile shape, and optimizing every copy dominates that build. There it stays
// out of line and unoptimized; release and device builds inline it.
#[crate::algebraic]
#[cfg_attr(any(not(debug_assertions), clumsy_device), inline(always))]
#[cfg_attr(all(debug_assertions, clumsy_host), optimize(none))]
pub unsafe fn mmvq<B: VectorWeight, const M: usize, const W: usize, const R: usize>(
    args: &Matmul<impl Memory<u8>, impl Memory<u8>, impl Memory<u8, Access: Writable>, impl Memory<u64>>,
    bf16: bool,
    y: impl Memory<Q8Block>,
    pitch: usize,
    shared: impl Memory<f32, Access = ReadWrite>,
) {
    let weight_tiles = args.n.div_ceil(R);
    let columns = args.m.div_ceil(M);
    let matrix = args.n * args.m;
    if weight_tiles == 0 || columns == 0 || matrix == 0 {
        return;
    }
    let single_tile_column = args.m == M && args.len == matrix;
    let tiles = if single_tile_column {
        weight_tiles
    } else {
        weight_tiles * columns * (args.len / matrix)
    };
    let (first, stride) = (
        execution::workgroup_id_x() as usize,
        execution::num_workgroups_x() as usize,
    );
    // Large tile workers can stay out of line, beyond the shader entry's grid guard.
    if stride == 0 {
        return;
    }
    let blocks = args.k / B::ITEMS;
    for tile in (first..tiles).step_by(stride) {
        // One activation tile and one batch need no division or broadcast-axis lookup.
        let (batch, column, row, right) = if single_tile_column {
            let row = tile * R;
            (0, 0, row, args.rhs_offset + row * args.rhs_strides[1])
        } else {
            let group = tile / weight_tiles;
            let batch = group / columns;
            let column = group % columns * M;
            let row = tile % weight_tiles * R;
            (batch, column, row, unsafe { args.offsets(0, row, batch) }.1)
        };
        let x = args.rhs.cast::<B>().offset_elements(right / B::ITEMS);
        let y = y.offset_elements((batch * args.m + column) * pitch);
        let subgroups = WorkgroupValue::<_, W>::from_fn(
            #[inline(always)]
            |subgroup| {
                SubgroupValue::<_, { DEFAULT_LANES }>::from_fn(
                    #[inline(always)]
                    |lane| {
                        let local_id = (subgroup * DEFAULT_LANES as u32 + lane) as usize;
                        let mut sums = [[0.0; R]; M];
                        let mut block = local_id / B::LANES;
                        #[rustc_unroll(2)]
                        while block < blocks {
                            let w = x.offset_elements(block);
                            let q = y.offset_elements(block * (B::ITEMS / 32));
                            #[rustc_unroll(full)]
                            for (j, sums) in sums.iter_mut().enumerate() {
                                #[rustc_unroll(full)]
                                for (r, acc) in sums.iter_mut().enumerate() {
                                    let delta = r.min(args.n - 1 - row) * args.rhs_strides[1] / B::ITEMS;
                                    *acc = unsafe {
                                        B::accumulate(
                                            w.offset_elements(delta),
                                            q.offset_elements(j.min(args.m - 1 - column) * pitch),
                                            local_id % B::LANES,
                                            *acc,
                                        )
                                    };
                                }
                            }
                            block += W * DEFAULT_LANES / B::LANES;
                        }
                        sums
                    },
                )
            },
        );
        let index = |subgroup: usize, j: usize, r: usize, lane: usize| {
            (((subgroup - 1) * M + j) * R + r) * DEFAULT_LANES + lane
        };
        subgroups.for_each(
            #[inline(always)]
            |subgroup, sums| {
                if subgroup != 0 {
                    sums.for_each(
                        #[inline(always)]
                        |lane, s| {
                            // Index the const-sized accumulator tile directly so the unrolled
                            // shared stores read registers, not a dynamically indexed local copy.
                            #[allow(
                                clippy::needless_range_loop,
                                reason = "constant indices expose the accumulator registers"
                            )]
                            #[rustc_unroll(full)]
                            for j in 0..M {
                                #[rustc_unroll(full)]
                                for r in 0..R {
                                    unsafe { shared.set(index(subgroup as usize, j, r, lane as usize), s[j][r]) }
                                }
                            }
                        },
                    );
                }
            },
        );
        unsafe {
            shared_barrier();
        }
        subgroups.for_each(
            #[inline(always)]
            |subgroup, sums| {
                // Portable shuffles synchronize the entire workgroup. All shader
                // subgroups must join the butterfly, but only zero owns the sum.
                if subgroup == 0 || cfg!(clumsy_spirv) {
                    #[rustc_unroll(full)]
                    for j in 0..M {
                        #[rustc_unroll(full)]
                        for r in 0..R {
                            let mut v = sums.map(|s| s[j][r]);
                            #[rustc_unroll(full)]
                            for w in 1..W {
                                v = v.zip(
                                    SubgroupValue::from_fn(|l| unsafe { shared.get(index(w, j, r, l as usize)) }),
                                    |a, b| a + b,
                                );
                            }
                            let total =
                                unsafe { activation::butterfly::<{ DEFAULT_LANES as u32 }, _>(v, |a, b| a + b) };
                            total.for_each(|lane, a| {
                                if subgroup == 0 && lane as usize == r && row + r < args.n && column + j < args.m {
                                    let i = ((batch * args.m + column + j) * args.n) + row + r;
                                    if bf16 {
                                        unsafe { args.output.cast::<BF16>().set(i, BF16::from_f32(a)) }
                                    } else {
                                        unsafe { args.output.cast::<f32>().set(i, a) }
                                    }
                                }
                            });
                        }
                    }
                }
            },
        );
        if tile + stride < tiles {
            unsafe {
                shared_barrier();
            }
        }
    }
}
