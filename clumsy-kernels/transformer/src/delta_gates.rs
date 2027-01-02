//! Pointwise DeltaNet decay and update gates in token-major order.
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    execution,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    ops::{
        Exp,
        Log1p,
        Neg,
        Sigmoid,
        UnaryOp,
    },
};

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct DeltaGatesArgs<B> {
    pub a: Global<BF16>,
    pub b: Global<BF16>,
    pub dt_bias: Global<B>,
    pub decay: Global<f32>,
    pub g: Global<f32, ReadWrite>,
    pub beta: Global<BF16, ReadWrite>,
    pub tokens: u32,
    pub heads: u32,
    /// Nonzero for a log-decay weight; zero for an already signed F32 rate.
    pub log_decay: u32,
    pub sigmoid: Sigmoid,
}

#[clumsy_compute::kernel(plan)]
fn admit<B>(args: &DeltaGatesArgs<B>) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(u64::from(args.tokens) * u64::from(args.heads))
}

#[clumsy_compute::kernel(plan)]
fn plan<B>(
    args: &DeltaGatesArgs<B>,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(admit(args)?, 128, 8, context)
}

/// Compute both gates from the projections and per-head bias and decay.
///
/// # Safety
/// `a`, `b`, `g` and `beta` cover contiguous `[tokens, heads]` and `dt_bias`
/// and `decay` cover `[heads]`. Inputs are initialized and the two outputs are
/// exclusively writable and disjoint from each other and the inputs. Extents
/// fit `usize`. Launch a one-dimensional grid.
#[clumsy_compute::kernel(launch=plan, admit=admit, shader_workgroup=[128,1,1])]
pub unsafe fn clumsy_delta_gates_bf16(args: DeltaGatesArgs<f32>) {
    unsafe { gates(args) }
}

/// # Safety
/// As for [`clumsy_delta_gates_bf16`], with `dt_bias` already stored in BF16.
#[clumsy_compute::kernel(launch=plan, admit=admit, shader_workgroup=[128,1,1])]
pub unsafe fn clumsy_delta_gates_bf16_bias_bf16(args: DeltaGatesArgs<BF16>) {
    unsafe { gates(args) }
}

#[inline(always)]
unsafe fn gates<B: MemoryValue + CastImpl<BF16>>(args: DeltaGatesArgs<B>) {
    let heads = args.heads as usize;
    // No heads means no work. Returning also keeps the remainder below free
    // of a panic path, which a shader cannot retain.
    if heads == 0 {
        return;
    }
    let mut i = execution::global_id_x();
    while i < args.tokens as usize * heads {
        let head = i % heads;
        let decay = args.decay.get(head);
        // Only log weights round through BF16. A signed rate is already final.
        let rate = if args.log_decay != 0 {
            Neg.scalar(Exp.scalar(BF16::from_f32(decay).to_f32()))
        } else {
            decay
        };
        let bias = args.dt_bias.get(head).conv::<BF16>().to_f32();
        let x = args.a.get(i).to_f32() + bias;
        let softplus = if x > 20.0 { x } else { Log1p.scalar(Exp.scalar(x)) };
        args.g.set(i, rate * softplus);
        args.beta.set(i, args.sigmoid.scalar(args.b.get(i)));
        i += execution::global_size_x();
    }
}
