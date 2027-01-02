//! KV page writers and full-precision block-table products. F32 cache users
//! can run QK, softmax, then AV without a head limit, or use the fused
//! [`crate::flash::clumsy_flash_full_f32`] forward for widths up to 128.
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    FusedMulAdd,
    execution,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    row::{
        self,
        Value,
    },
};

#[cfg(not(clumsy_spirv))]
pub mod fp8;
#[cfg(not(clumsy_spirv))]
mod products;
#[cfg(feature = "ggml")]
pub mod q8;
#[cfg(not(clumsy_spirv))]
pub mod turboquant;

/// K and V projections `[token, kv_head, channel]` with independent strides in
/// elements. `slots[token]` selects a private tail row in each cache. Dense
/// cache layout is `[slot, kv_head, channel]`; Q8_0 stores whole blocks instead.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Append<I, O = I> {
    pub input: [Global<I>; 2],
    pub cache: [Global<O, ReadWrite>; 2],
    pub slots: Global<u32>,
    pub strides: [[u64; 3]; 2],
    pub tokens: u32,
    pub heads: u32,
    pub dim: u32,
}

#[cfg(clumsy_host)]
fn elements(tokens: u32, heads: u32, dim: u32) -> Result<u64, LaunchError> {
    if heads == 0 || dim == 0 {
        return Err(LaunchError::InvalidWork("empty KV head or channel axis"));
    }
    crate::flash::extent(u64::from(tokens) * u64::from(heads), dim, 1)
}

#[inline(always)]
pub(crate) fn offset(strides: [u64; 3], token: usize, head: usize, channel: usize) -> usize {
    token * strides[0] as usize + head * strides[1] as usize + channel * strides[2] as usize
}

#[clumsy_compute::kernel(plan)]
fn admit_append<I, O>(a: &Append<I, O>) -> Result<u64, LaunchError> {
    elements(a.tokens, a.heads, a.dim)
}

#[clumsy_compute::kernel(plan)]
fn append_plan<I, O>(a: &Append<I, O>, _: &(), ctx: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::elementwise(admit_append(a)?, ctx)
}

#[inline(always)]
unsafe fn append<I: MemoryValue + CastImpl<O>, O: MemoryValue>(a: Append<I, O>) {
    let dim = a.dim as usize;
    let width = a.heads as usize * dim;
    let mut index = execution::global_id_x();
    while index < a.tokens as usize * width {
        // SAFETY: entering the loop implies both factors are nonzero. Make
        // that explicit so shaders need no division-by-zero trap paths.
        let width = unsafe { core::num::NonZeroUsize::new_unchecked(width) }.get();
        let dim = unsafe { core::num::NonZeroUsize::new_unchecked(dim) };
        let (token, column) = (index / width, index % width);
        let slot = unsafe { a.slots.get(token) } as usize;
        let load = |part: usize| {
            let source = offset(a.strides[part], token, column / dim, column % dim);
            unsafe { a.input[part].get(source).conv::<O>() }
        };
        unsafe {
            a.cache[0].set(slot * width + column, load(0));
            a.cache[1].set(slot * width + column, load(1));
        }
        index += execution::global_size_x();
    }
}

#[cfg(not(clumsy_spirv))]
macro_rules! writer {
    ($name:ident, $i:ty, $o:ty) => {
        /// # Safety
        /// Both projections and slots cover the declared domain. Slots are
        /// unique and in bounds, both caches are exclusively writable and
        /// disjoint from each other and all inputs. Address arithmetic fits usize.
        #[clumsy_compute::kernel(admit=admit_append::<$i,$o>, launch=append_plan::<$i,$o>)]
        pub unsafe fn $name(a: Append<$i, $o>) {
            unsafe { append(a) }
        }
    };
}
#[cfg(not(clumsy_spirv))]
writer!(clumsy_cache_f32, f32, f32);
#[cfg(not(clumsy_spirv))]
writer!(clumsy_cache_narrow, f32, BF16);
#[cfg(not(clumsy_spirv))]
writer!(clumsy_cache_bf16, BF16, BF16);

/// A shader cannot bind the same writable slab twice. Resolve the two
/// disjoint regions inside its one binding, not in the host descriptor set.
#[cfg(any(clumsy_host, clumsy_spirv))]
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Slab<I, O> {
    pub key: Global<I>,
    pub value: Global<I>,
    pub cache: Global<O, ReadWrite>,
    pub slots: Global<u32>,
    pub key_offset: u64,
    pub value_offset: u64,
    pub key_strides: [u64; 3],
    pub value_strides: [u64; 3],
    pub tokens: u32,
    pub heads: u32,
    pub dim: u32,
}

#[cfg(any(clumsy_host, clumsy_spirv))]
impl<I, O> From<Slab<I, O>> for Append<I, O> {
    #[inline(always)]
    fn from(a: Slab<I, O>) -> Self {
        Self {
            input: [a.key, a.value],
            cache: [
                a.cache.offset_elements(a.key_offset as usize),
                a.cache.offset_elements(a.value_offset as usize),
            ],
            slots: a.slots,
            strides: [a.key_strides, a.value_strides],
            tokens: a.tokens,
            heads: a.heads,
            dim: a.dim,
        }
    }
}

#[clumsy_compute::kernel(plan)]
fn slab_elements<I, O>(a: &Slab<I, O>) -> Result<u64, LaunchError> {
    elements(a.tokens, a.heads, a.dim)
}

#[cfg(any(clumsy_host, clumsy_spirv))]
macro_rules! slab {
    ($name:ident, $i:ty, $o:ty) => {
        /// # Safety
        /// The projections and slots cover the token domain. Slots are unique
        /// and in range in both disjoint regions of the exclusive output slab.
        #[clumsy_compute::kernel(admit=slab_elements::<$i,$o>, shader_workgroup=[64,1,1])]
        pub unsafe fn $name(a: Slab<$i, $o>) {
            unsafe { append(a.into()) }
        }
    };
}
#[cfg(any(clumsy_host, clumsy_spirv))]
slab!(clumsy_slab_f32, f32, f32);
#[cfg(any(clumsy_host, clumsy_spirv))]
slab!(clumsy_slab_narrow, f32, BF16);
#[cfg(any(clumsy_host, clumsy_spirv))]
slab!(clumsy_slab_bf16, BF16, BF16);

/// Packed causal queries have `[table_offset, position]` per token. The
/// block table maps logical blocks to physical page IDs. For QK, `input` is
/// strided Q, `cache` is K, and `output` is scaled `[tokens, heads, max_len]`
/// scores padded with −∞. For AV, `input` is the contiguous softmax of those
/// scores, `cache` is V, and `output` is `[tokens, heads, dim]`.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Paged {
    pub input: Global<f32>,
    pub cache: Global<f32>,
    pub tables: Global<u32>,
    pub queries: Global<u32>,
    pub output: Global<f32, ReadWrite>,
    pub query_strides: [u64; 3],
    pub tokens: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub dim: u32,
    pub block_size: u32,
    pub max_len: u32,
    pub scale: f32,
}

#[clumsy_compute::kernel(plan)]
fn admit<const QK: bool>(a: &Paged) -> Result<u64, LaunchError> {
    if a.block_size == 0
        || a.kv_heads == 0
        || !a.heads.is_multiple_of(a.kv_heads)
        || (QK && !crate::flash::valid_scale(a.scale))
    {
        return Err(LaunchError::InvalidWork("invalid paged attention geometry or scale"));
    }
    let scores = elements(a.tokens, a.heads, a.max_len)?;
    let values = elements(a.tokens, a.heads, a.dim)?;
    (if QK { scores } else { values })
        .checked_mul(32)
        .ok_or(LaunchError::ArithmeticOverflow)
}

#[clumsy_compute::kernel(plan)]
fn plan<const QK: bool>(a: &Paged, _: &(), ctx: &LaunchContext<'_>) -> PlanResult {
    if a.tokens as usize >= products::ROWS {
        return products::plan::<QK>(a, ctx);
    }
    row::plan(admit::<QK>(a)? / 32, ctx)
}

#[inline(always)]
unsafe fn product<const QK: bool>(a: Paged) {
    #[cfg(not(clumsy_spirv))]
    if a.tokens as usize >= products::ROWS {
        unsafe { products::prefill::<QK>(a) };
        return;
    }
    let (dim, len) = (a.dim as usize, a.max_len as usize);
    let (width, reduce) = if QK { (len, dim) } else { (dim, len) };
    // Short batches do not fill a query tile. Reuse K across a group of
    // sibling heads, or one AV weight across adjacent channels. Keep each
    // output's original lane partition and butterfly sum.
    #[cfg(clumsy_spirv)]
    const PACK: usize = 1;
    #[cfg(not(clumsy_spirv))]
    const PACK: usize = 4;
    #[cfg(clumsy_spirv)]
    if a.block_size == 0 || a.kv_heads == 0 || a.max_len == 0 || a.dim == 0 {
        return;
    }
    let group = (a.heads / a.kv_heads) as usize;
    let per_head = if QK { group.div_ceil(PACK) } else { group };
    #[cfg(clumsy_spirv)]
    if per_head == 0 {
        return;
    }
    let cols = if QK { width } else { width.div_ceil(PACK) };
    let rows = a.tokens as usize * a.kv_heads as usize * per_head;
    unsafe {
        row::each_row(rows * cols, reduce, || {
            #[inline(always)]
            |index, row| {
                let index_row = index / cols;
                let kv_head = index_row / per_head % a.kv_heads as usize;
                let token = index_row / per_head / a.kv_heads as usize;
                let local = index_row % per_head * if QK { PACK } else { 1 };
                let head = kv_head * group + local;
                let query = token * a.heads as usize + head;
                let col = index % cols * if QK { 1 } else { PACK };
                let count = if QK { group - local } else { width - col };
                let position = a.queries.get(2 * token + 1) as usize;
                let base = |key: usize| {
                    let table = a.queries.get(2 * token) as usize;
                    let key = key as u32;
                    let page = a.tables.get(table + (key / a.block_size) as usize);
                    let slot = page as usize * a.block_size as usize + (key % a.block_size) as usize;
                    (slot * a.kv_heads as usize + kv_head) * dim
                };
                let masked = QK && col > position;
                let active = if QK {
                    row.prefix(if masked { 0 } else { dim })
                } else {
                    row.prefix(position + 1)
                };
                #[cfg(clumsy_spirv)]
                let aligned = false;
                #[cfg(not(clumsy_spirv))]
                let aligned = (a.cache.as_ptr() as usize).is_multiple_of(16);
                let partial = if !QK && dim.is_multiple_of(PACK) && aligned {
                    // AV stripes visit widely separated V rows. Load all four
                    // channels together and overlap independent table walks.
                    Value::from_fn(|lane| {
                        let mut sums = [0f32; PACK];
                        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(4))]
                        for k in (lane as usize..=position).step_by(clumsy_compute::subgroup::DEFAULT_LANES) {
                            let x = a.cache.offset_elements(base(k) + col).load_aligned::<[f32; PACK]>();
                            let weight = a.input.get(query * len + k);
                            for i in 0..PACK {
                                sums[i] = FusedMulAdd::mul_add(x[i], weight, sums[i]);
                            }
                        }
                        sums
                    })
                } else {
                    active.fold(
                        Value::splat(()),
                        [0f32; PACK],
                        #[inline(always)]
                        |mut sums, k, _| {
                            let (common, at) = if QK {
                                (a.cache.get(base(col) + k), offset(a.query_strides, token, head, k))
                            } else {
                                (a.input.get(query * len + k), base(k) + col)
                            };
                            for (i, sum) in sums.iter_mut().enumerate() {
                                if i < count {
                                    let x = if QK {
                                        a.input.get(at + i * a.query_strides[1] as usize)
                                    } else {
                                        a.cache.get(at + i)
                                    };
                                    *sum = FusedMulAdd::mul_add(x, common, *sum);
                                }
                            }
                            sums
                        },
                    )
                };
                for i in 0..PACK {
                    if i < count {
                        let result = row.combine_first(partial.map(|s| s[i]), |x, y| x + y);
                        result.for_each(|lane, x| {
                            if lane == 0 {
                                let at = query * width + col + if QK { i * width } else { i };
                                a.output.set(
                                    at,
                                    if masked {
                                        f32::NEG_INFINITY
                                    } else if QK {
                                        x * a.scale
                                    } else {
                                        x
                                    },
                                );
                            }
                        });
                    }
                }
            }
        });
    }
}

/// # Safety
/// Supply the planned workgroup size, valid [`Paged`] buffers, positions below
/// `max_len`, initialized visible K rows and fresh disjoint output. All
/// addressing including table lookup must fit usize.
#[clumsy_compute::kernel(admit=admit::<true>, launch=plan::<true>, shader_workgroup=[32,1,1])]
pub unsafe fn clumsy_cache_qk(a: Paged) {
    unsafe { product::<true>(a) }
}

/// # Safety
/// As for [`clumsy_cache_qk`], with initialized V and contiguous weights.
#[clumsy_compute::kernel(admit=admit::<false>, launch=plan::<false>, shader_workgroup=[32,1,1])]
pub unsafe fn clumsy_cache_av(a: Paged) {
    unsafe { product::<false>(a) }
}
