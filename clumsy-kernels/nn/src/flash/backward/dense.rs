//! A single causal sequence gives each key panel a unique writer per query
//! head and channel slice. This does not follow from direct addressing alone:
//! different sequences in the general schedule can share physical keys.
use super::*;

/// All three gradients of one direct causal BF16 self-attention sequence.
/// Use the unmasked, unwindowed [`Attention`] of the forward pass, where
/// token i is both query i and physical key i. `input.tiles` and `tables`
/// are not read. Use [`Prepare`] for delta and dQ; finish dQ with
/// [`Finalize`], `group = 1` and `input.scale`.
///
/// dK and dV are already scaled and rounded to BF16 `[tokens, heads, dim]`.
/// For equal head counts these are the final outputs. For shared K/V, run
/// [`clumsy_flash_finalize_bf16`] on each with `rows = tokens * kv_heads`,
/// `group = heads / kv_heads` and `scale = 1`.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct DenseBackward {
    pub input: Attention,
    pub grad: Global<BF16>,
    pub lse: Global<f32>,
    pub delta: Global<f32>,
    pub dq: Global<f32, ReadWrite>,
    pub dk: Global<BF16, ReadWrite>,
    pub dv: Global<BF16, ReadWrite>,
}

#[cfg(clumsy_host)]
impl DenseBackward {
    /// Width 128 requires the resident entry (CPU or CUDA BF16 MMA with
    /// [`RESIDENT_BYTES`] configured). Widths 256 and 512 use 40 KiB.
    pub fn entry(&self) -> TypedKernel<Self> {
        Self::select(self.input.dim)
    }
    pub fn select(dim: u32) -> TypedKernel<Self> {
        if dim == 128 {
            clumsy_flash_backward_dense::TYPED
        } else {
            clumsy_flash_backward_dense_256::TYPED
        }
    }
}

#[clumsy_compute::kernel(plan)]
pub(super) fn jobs(p: &DenseBackward, resident: bool) -> Result<u64, LaunchError> {
    let a = &p.input;
    a.validate()?;
    if a.tokens != a.max_len || a.block_size != 0 || a.causal != 1 || a.window != 0 || a.masked != 0 {
        return Err(LaunchError::InvalidWork("expected direct causal self-attention"));
    }
    let slices = match (resident, a.dim) {
        (true, 128) | (false, 256) => 1,
        (false, 512) => 2,
        _ => {
            return Err(LaunchError::InvalidWork(
                "invalid dense attention width for this schedule",
            ));
        }
    };
    Ok(u64::from(a.tokens.div_ceil(ROWS as u32)) * u64::from(a.heads) * slices)
}

#[clumsy_compute::kernel(plan)]
fn admit(p: &DenseBackward) -> Result<u64, LaunchError> {
    jobs(p, false)
}

#[clumsy_compute::kernel(plan)]
fn launch(p: &DenseBackward, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    wide_plan(admit(p)?, context)
}

/// Dense backward for widths 256 and 512, in 256-channel slices.
/// # Safety
/// Supply the planned geometry and the saved operands, LSE and dense cotangent
/// for the single sequence described by [`DenseBackward`], not packed sequences
/// or a prefix. Prepare delta and zero dQ on each invocation. The three writable
/// destinations must be disjoint from one another and all inputs.
#[clumsy_compute::kernel(admit = admit, launch = launch, max_threads = WIDE_THREADS)]
pub unsafe fn clumsy_flash_backward_dense_256(p: DenseBackward) {
    unsafe {
        LaunchShared::<BF16>::first(SIZE).with_scratch::<SIZE>(
            #[inline(always)]
            |base| {
                if p.input.dim == 256 {
                    run::<ROWS, 2, true, WIDE_STRIPS>(p, base, 256);
                } else {
                    run::<ROWS, 2, true, WIDE_STRIPS>(p, base, 512);
                }
            },
        );
    }
}

// Both schedules publish 64 keys × 128 channels per accumulator strip.
#[inline(always)]
pub(super) unsafe fn run<const D: usize, const C: usize, const COMPACT: bool, const S: usize>(
    p: DenseBackward,
    base: Shared,
    dim: u32,
) {
    let a = Attention {
        dim,
        block_size: 0,
        causal: 1,
        masked: 0,
        window: 0,
        ..p.input
    };
    let sweep = Sweep {
        input: a,
        grad: p.grad,
        lse: p.lse,
        delta: p.delta,
        dq: p.dq,
        requested: 7,
    };
    let s = Panels::new::<COMPACT, ROWS, D>(base);
    let heads = a.heads as usize;
    let tiles = a.tokens.div_ceil(ROWS as u32);
    let slices = a.dim as usize / (S * WIDE_COLS);
    let mut job = execution::workgroup_id_x() as usize;
    while job < tiles as usize * heads * slices {
        let channel = job % slices * S * WIDE_COLS;
        let part = job / slices;
        let head = (part % heads) as u32;
        let kv_head = head / (a.heads / a.kv_heads);
        let first = (part / heads) as u32;
        let panel = first * ROWS as u32;
        let mut state = Workgroup::new(Gradients::zero());
        // The diagonal is exactly one tile. Every query tile at or below
        // it can use the same K/V panel, including a short last panel.
        for index in (first..tiles).rev() {
            let token = index * ROWS as u32;
            let tile = Tile {
                token,
                count: (a.tokens - token).min(ROWS as u32),
                table: 0,
                position: token,
                first: 0,
                end: a.tokens,
                head,
                kv_head,
                grouped: false,
            };
            unsafe {
                step::<WIDE_THREADS, ROWS, D, 2, C, COMPACT, S>(
                    &sweep,
                    &s,
                    &mut state,
                    tile,
                    panel,
                    channel,
                    index + 1 == tiles,
                );
            }
        }
        // Reuse two 64×128 regions for the BF16 packet exchange. On the
        // compact schedule these span Q+K and Pᵀ+dSᵀ respectively.
        #[cfg_attr(any(clumsy_cuda, clumsy_hip), rustc_unroll(full))]
        for strip in 0..S {
            state.phase_linear(
                #[inline(always)]
                |item, g| {
                    let pack = |dst: Shared, acc: &mut Scores, scale| {
                        cells(item, WIDE_COLS, acc, |r, c, _, x| unsafe {
                            dst.set(shared_index::<WIDE_COLS>(r, c), BF16::from_f32(*x * scale));
                        });
                    };
                    pack(s.q, &mut g.dk[strip], a.scale);
                    pack(s.grad, &mut g.dv[strip], 1.);
                },
            );
            unsafe {
                shared_barrier();
                WorkItemDomain::Full(WIDE_THREADS as u32).for_each_item(
                    #[inline(always)]
                    |item| {
                        #[cfg_attr(clumsy_cuda, rustc_unroll(full))]
                        for i in 0..ROWS * WIDE_COLS / (8 * WIDE_THREADS) {
                            let at = (i * WIDE_THREADS + item as usize) * 8;
                            let row = panel as usize + at / WIDE_COLS;
                            if row < a.tokens as usize {
                                let col = channel + strip * WIDE_COLS + at % WIDE_COLS;
                                let offset = (row * heads + head as usize) * a.dim as usize + col;
                                let src = BF16Step::A_LAYOUT.index::<WIDE_COLS>(at);
                                s.q.offset_elements(src).copy_to(&p.dk.offset_elements(offset), 8);
                                s.grad.offset_elements(src).copy_to(&p.dv.offset_elements(offset), 8);
                            }
                        }
                    },
                );
                shared_barrier();
            }
        }
        job += execution::num_workgroups_x() as usize;
    }
}
