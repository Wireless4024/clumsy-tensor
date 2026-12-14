//! Q8_0 page append and FA2 staging. The existing GGML codec owns fitting,
//! rounding and block layout; this adapter owns only paged addressing.
#[cfg(not(any(clumsy_cuda, clumsy_hip)))]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    encoding::{
        Decode,
        Q8_0,
        empty,
    },
    execution,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
    subgroup::{
        DEFAULT_LANES,
        SubgroupValue,
    },
};

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Source {
    pub blocks: Global<u8>,
}
impl super::flash::Source for Source {
    const ROUND_OUTPUT: bool = true;
    #[inline(always)]
    unsafe fn stage(
        self,
        _: [u64; 3],
        slot: usize,
        head: u32,
        heads: u32,
        col: u32,
        dim: u32,
        target: super::flash::Scratch<u8>,
    ) {
        let first = (slot * heads as usize + head as usize) * dim.div_ceil(32) as usize;
        // A sixteen-byte segment starts at a multiple of eight coordinates,
        // so all of its values share one Q8_0 block and its F16 scale.
        let block = self.blocks.cast::<Q8_0>().offset_elements(first + (col / 32) as usize);
        let parameters = empty();
        let scale = unsafe { <Q8_0 as Decode<BF16>>::prepare_group(&block, &parameters, 0) };
        let mut values = [0u32; 4];
        #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
        for i in 0..8 {
            if col + i < dim {
                let value = unsafe {
                    <Q8_0 as Decode<BF16>>::read_memory(&block, &parameters, &scale, (col % 32 + i) as usize)
                };
                values[(i / 2) as usize] |= (value.to_bits() as u32) << (16 * (i % 2));
            }
        }
        unsafe {
            target.cast::<u32>().store(values);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct AppendArgs {
    pub input: [Global<BF16>; 2],
    pub cache: [Global<u8, ReadWrite>; 2],
    pub slots: Global<u32>,
    pub strides: [[u64; 3]; 2],
    pub tokens: u32,
    pub heads: u32,
    pub dim: u32,
}
// Buffer adjacent coordinates to amortize paged addressing and scale fitting.
// Code pairs use halfword stores because a 34-byte block is only two-byte aligned.
const VALUES_PER_LANE: usize = 4;
const LANES_PER_BLOCK: usize = 32 / VALUES_PER_LANE;

#[derive(Clone, Copy, Default)]
struct AppendOffsets {
    input: [usize; 2],
    output: usize,
    col: usize,
    valid: bool,
}

#[inline(always)]
unsafe fn append_projection<const PART: usize>(args: AppendArgs, offsets: SubgroupValue<AppendOffsets>) {
    const { assert!(PART < 2) };
    let values = offsets.map(
        #[inline(always)]
        |offsets| {
            let mut values = [0.; VALUES_PER_LANE];
            if offsets.valid {
                #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                for i in 0..VALUES_PER_LANE {
                    if offsets.col + i < args.dim as usize {
                        values[i] = unsafe {
                            args.input[PART]
                                .get(offsets.input[PART] + i * args.strides[PART][2] as usize)
                                .to_f32()
                        };
                    }
                }
            }
            values
        },
    );
    unsafe { Q8_0::encode_lanes(values) }
        .zip(offsets, |encoded, offsets| (encoded, offsets))
        .for_each(
            #[inline(always)]
            |lane, (encoded, offsets)| {
                if !offsets.valid {
                    return;
                }
                let (scale, codes) = encoded.expect("invalid Q8_0 KV projection");
                let output = args.cache[PART].offset_elements(offsets.output);
                unsafe {
                    if (lane as usize).is_multiple_of(LANES_PER_BLOCK) {
                        output.cast::<u16>().store(scale.to_bits().to_le());
                    }
                    let codes_output = output
                        .offset_elements(
                            core::mem::offset_of!(Q8_0, codes) + lane as usize % LANES_PER_BLOCK * VALUES_PER_LANE,
                        )
                        .cast::<u16>();
                    #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
                    for pair in 0..VALUES_PER_LANE / 2 {
                        codes_output.set(
                            pair,
                            u16::from_ne_bytes([codes[pair * 2] as u8, codes[pair * 2 + 1] as u8]),
                        );
                    }
                }
            },
        );
}

#[clumsy_compute::kernel(plan)]
fn append_plan(args: &AppendArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let work = u64::from(args.tokens)
        .checked_mul(u64::from(args.heads))
        .and_then(|n| n.checked_mul(u64::from(args.dim.div_ceil(32))))
        .and_then(|n| n.checked_mul(LANES_PER_BLOCK as u64))
        .ok_or(LaunchError::ArithmeticOverflow)?;
    let decision = LaunchPlan::linear(work, 256, 4, context)?;
    if let LaunchDecision::Run(plan) = &decision
        && !plan.config.workgroup_size[0].is_multiple_of(context.gpu.lanes()?.get())
    {
        return Err(LaunchError::InvalidGeometry(
            "Q8 append requires complete native subgroups",
        ));
    }
    Ok(decision)
}
#[clumsy_compute::kernel(launch=append_plan)]
/// # Safety
/// Slots are unique private tails in range; cache bases are two-byte aligned and
/// regions cover their complete slot/head/block domains. Inputs are disjoint
/// from both cache regions, which are also disjoint from each other. Projections
/// are finite and encodable as Q8_0. A codec error traps rather than publishing
/// an invalid block. Input strides and addressed extents fit usize.
/// Native launches use complete subgroups; each lane group owns matching K/V blocks.
pub unsafe fn clumsy_q8_kv_append(args: AppendArgs) {
    let groups = (args.dim as usize).div_ceil(32);
    let count = args.tokens as usize * args.heads as usize * groups;
    let (mut first, stride) = if cfg!(any(clumsy_cuda, clumsy_hip)) {
        (
            execution::global_id_x() / DEFAULT_LANES * (DEFAULT_LANES / LANES_PER_BLOCK),
            execution::global_size_x() / LANES_PER_BLOCK,
        )
    } else {
        (0, DEFAULT_LANES / LANES_PER_BLOCK)
    };
    assert!(stride != 0, "Q8 append requires a complete logical 32-lane subgroup");
    while first < count {
        // K and V share logical coordinates, slot lookup and destination offset.
        // Keeping both projections explicit also makes their argument loads uniform.
        let offsets = SubgroupValue::<AppendOffsets>::from_fn(
            #[inline(always)]
            |lane| {
                let index = first + lane as usize / LANES_PER_BLOCK;
                if index >= count {
                    return AppendOffsets::default();
                }
                let group = index % groups;
                let vector = index / groups;
                let token = vector / args.heads as usize;
                let head = vector % args.heads as usize;
                let col = group * 32 + lane as usize % LANES_PER_BLOCK * VALUES_PER_LANE;
                // Padded lanes still publish zero codes, but must not form an
                // input offset past the validated extent of either projection.
                let input = if col < args.dim as usize {
                    [
                        token * args.strides[0][0] as usize
                            + head * args.strides[0][1] as usize
                            + col * args.strides[0][2] as usize,
                        token * args.strides[1][0] as usize
                            + head * args.strides[1][1] as usize
                            + col * args.strides[1][2] as usize,
                    ]
                } else {
                    [0; 2]
                };
                let slot = unsafe { args.slots.get(token) } as usize;
                AppendOffsets {
                    input,
                    output: ((slot * args.heads as usize + head) * groups + group) * size_of::<Q8_0>(),
                    col,
                    valid: true,
                }
            },
        );
        unsafe {
            append_projection::<0>(args, offsets);
            append_projection::<1>(args, offsets);
        }
        first = first.saturating_add(stride);
    }
}
