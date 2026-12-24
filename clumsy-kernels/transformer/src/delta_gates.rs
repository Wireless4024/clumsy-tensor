//! Pointwise DeltaNet decay and update gates in token-major order.
use clumsy_compute::{
    BF16,
    execution,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
    ops::{
        Exp,
        Log1p,
        Sigmoid,
        UnaryOp,
    },
};

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct DeltaGatesArgs {
    pub a: Global<BF16>,
    pub b: Global<BF16>,
    pub dt_bias: Global<f32>,
    pub rate: Global<f32>,
    pub g: Global<f32, ReadWrite>,
    pub beta: Global<BF16, ReadWrite>,
    pub tokens: u32,
    pub heads: u32,
    pub sigmoid: Sigmoid,
}

#[clumsy_compute::kernel(plan)]
fn admit(args: &DeltaGatesArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(u64::from(args.tokens) * u64::from(args.heads))
}

#[clumsy_compute::kernel(plan)]
fn plan(
    args: &DeltaGatesArgs,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(admit(args)?, 128, 8, context)
}

/// Compute both gates from the projections and per-head bias and signed rate.
///
/// # Safety
/// `a`, `b`, `g` and `beta` cover contiguous `[tokens, heads]` and `dt_bias`
/// and `rate` cover `[heads]`. Inputs are initialized and the two outputs are
/// exclusively writable and disjoint from each other and the inputs. Extents
/// fit `usize`. Launch a one-dimensional grid.
#[clumsy_compute::kernel(launch=plan, admit=admit, shader_workgroup=[128,1,1])]
pub unsafe fn clumsy_delta_gates_bf16(args: DeltaGatesArgs) {
    let heads = args.heads as usize;
    // No heads means no work. Returning also keeps the remainder below free
    // of a panic path, which a shader cannot retain.
    if heads == 0 {
        return;
    }
    let mut i = execution::global_id_x();
    while i < args.tokens as usize * heads {
        let head = i % heads;
        // Only the bias rounds through BF16; the signed rate stays in F32.
        let bias = BF16::from_f32(args.dt_bias.get(head)).to_f32();
        let x = args.a.get(i).to_f32() + bias;
        let softplus = if x > 20.0 { x } else { Log1p.scalar(Exp.scalar(x)) };
        args.g.set(i, args.rate.get(head) * softplus);
        args.beta.set(i, args.sigmoid.scalar(args.b.get(i)));
        i += execution::global_size_x();
    }
}
