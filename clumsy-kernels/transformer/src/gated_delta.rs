//! Single-token F32 gated-delta update with the dense 128×128 native column-sum order.
use clumsy_compute::{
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

/// A head has 128 keys and 128 values. Query already includes its normalization
/// and scale; decay is already exponentiated. State matrices are key-major.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct GatedDelta128Args {
    pub state: Global<f32>,
    pub key: Global<f32>,
    pub query: Global<f32>,
    pub value: Global<f32>,
    pub decay: Global<f32>,
    pub beta: Global<f32>,
    pub next: Global<f32, ReadWrite>,
    pub output: Global<f32, ReadWrite>,
    pub heads: u64,
}

#[clumsy_compute::kernel(plan)]
fn admit(args: &GatedDelta128Args) -> Result<u64, clumsy_compute::launch::LaunchError> {
    // Sixteen logical subgroups of 32 lanes cover a head, eight columns each.
    args.heads
        .checked_mul(16 * 32)
        .ok_or(clumsy_compute::launch::LaunchError::ArithmeticOverflow)
}

#[clumsy_compute::kernel(plan)]
fn plan(
    args: &GatedDelta128Args,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::row::plan(admit(args)? / 32, context)
}

// The dense F32 column reduction has logical height four. Each Y member folds
// four interleaved streams separately before the Y=2,1 tree combines them.
#[inline(always)]
fn column_part(y: usize, mut product: impl FnMut(usize) -> f32) -> f32 {
    let (mut a, mut b, mut c, mut d) = (0., 0., 0., 0.);
    for i in 0..8 {
        let k = y + 16 * i;
        a += product(k);
        b += product(k + 4);
        c += product(k + 8);
        d += product(k + 12);
    }
    ((a + b) + c) + d
}

#[inline(always)]
unsafe fn combine(parts: SubgroupValue<f32>) -> SubgroupValue<f32> {
    let mask = SubgroupValue::full_mask();
    let pairs = parts + parts.shuffle_xor::<32>(mask, SubgroupValue::splat(16));
    pairs + pairs.shuffle_xor::<32>(mask, SubgroupValue::splat(8))
}

/// One logical subgroup owns eight neighboring value columns. Each of its four
/// groups updates disjoint key rows. Broadcast the canonical (Y=0) memory dot
/// before writing the new state, and return the Y=0 readout after the second dot.
/// # Safety
/// All inputs are initialized contiguous F32: state `[heads,128,128]`, key,
/// query and value `[heads,128]`, decay and beta `[heads]`. The two outputs
/// cover `[heads,128,128]` and `[heads,128]` and are exclusive and disjoint
/// from the inputs. All extents fit usize and the launch uses complete subgroups.
#[clumsy_compute::kernel(launch=plan, admit=admit, shader_workgroup=[32,1,1])]
pub unsafe fn clumsy_gated_delta_step128_f32(args: GatedDelta128Args) {
    unsafe { step(args) }
}

/// Fixed-address recurrent slab with a decoder-selected source slot.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct GatedDeltaSlotsArgs {
    pub slot: Global<u32>,
    pub state: Global<f32, ReadWrite>,
    pub key: Global<f32>,
    pub query: Global<f32>,
    pub value: Global<f32>,
    pub decay: Global<f32>,
    pub beta: Global<f32>,
    pub output: Global<f32, ReadWrite>,
    pub heads: u32,
    pub slots: u32,
}

#[clumsy_compute::kernel(plan)]
fn slots_plan(
    args: &GatedDeltaSlotsArgs,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::row::plan(u64::from(args.heads) * 16, context)
}

/// # Safety
/// As for `clumsy_gated_delta_step128_f32`, but `state` holds a positive
/// even number of initialized, exclusively held state matrices (all heads
/// per slot). `slot` points to one stable u32. Only the other slot is written.
#[clumsy_compute::kernel(launch=slots_plan)]
pub unsafe fn clumsy_gated_delta_slots128_f32(a: GatedDeltaSlotsArgs) {
    let current = (a.slot.get(0) % a.slots) as usize;
    let stride = a.heads as usize * 128 * 128;
    step(GatedDelta128Args {
        state: a.state.offset_elements(current * stride).read_only(),
        key: a.key,
        query: a.query,
        value: a.value,
        decay: a.decay,
        beta: a.beta,
        next: a.state.offset_elements((current ^ 1) * stride),
        output: a.output,
        heads: u64::from(a.heads),
    });
}

#[inline(always)]
unsafe fn step(args: GatedDelta128Args) {
    let (first, stride) = if cfg!(any(target_arch = "nvptx64", target_arch = "amdgpu", clumsy_spirv)) {
        (
            execution::global_id_x() / DEFAULT_LANES * (DEFAULT_LANES / 32),
            execution::global_size_x() / 32,
        )
    } else {
        (0, 1)
    };
    let mut first_group = first;
    while first_group < args.heads as usize * 16 {
        let coords = SubgroupValue::from_fn(
            #[inline(always)]
            |lane| {
                let group = first_group + lane as usize / 32;
                (
                    group / 16,
                    (group % 16) * 8 + lane as usize % 8,
                    (lane as usize % 32) / 8,
                )
            },
        );
        let parts = coords.map(
            #[inline(always)]
            |(h, c, y)| {
                let decay = args.decay.get(h);
                column_part(
                    y,
                    #[inline(always)]
                    |k| {
                        let decayed = args.state.get((h * 128 + k) * 128 + c) * decay;
                        decayed * args.key.get(h * 128 + k)
                    },
                )
            },
        );
        let memory = combine(parts).shuffle::<32>(SubgroupValue::full_mask(), SubgroupValue::from_fn(|lane| lane % 8));
        let updated = coords.zip(
            memory,
            #[inline(always)]
            |(h, c, y), memory| {
                let delta = (args.value.get(h * 128 + c) - memory) * args.beta.get(h);
                let decay = args.decay.get(h);
                column_part(
                    y,
                    #[inline(always)]
                    |k| {
                        let at = (h * 128 + k) * 128 + c;
                        let decayed = args.state.get(at) * decay;
                        let correction = args.key.get(h * 128 + k) * delta;
                        let next = decayed + correction;
                        args.next.set(at, next);
                        next * args.query.get(h * 128 + k)
                    },
                )
            },
        );
        combine(updated).for_each(
            #[inline(always)]
            |lane, value| {
                if lane % 32 < 8 {
                    args.output
                        .set((first_group + lane as usize / 32) * 8 + lane as usize % 8, value);
                }
            },
        );
        first_group = first_group.saturating_add(stride);
    }
}
