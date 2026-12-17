//! Partial split-half rotary embedding for a single row of 256-channel heads.
use clumsy_compute::{
    BF16,
    execution,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
    ops::{
        Add,
        BinaryOp,
        Mul,
        Neg,
        UnaryOp,
    },
};

/// Packed BF16 heads with one shared row of 32 precomputed cosines and sines.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Rotary64Args {
    pub input: Global<BF16>,
    pub cos: Global<BF16>,
    pub sin: Global<BF16>,
    pub output: Global<BF16, ReadWrite>,
    pub heads: u32,
}

#[clumsy_compute::kernel(plan)]
fn plan(
    args: &Rotary64Args,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(u64::from(args.heads) * 128, 128, 4, context)
}

#[clumsy_compute::kernel(plan)]
fn admit(args: &Rotary64Args) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(u64::from(args.heads) * 128)
}

/// Rotate the first 64 channels; copy the remaining 192 without conversion.
/// Each pair of products rounds to BF16 before addition, just as the separate
/// Tensor operations do. The factor row is reused across heads.
/// # Safety
/// Input and output cover `heads * 256` contiguous BF16 elements; cos and sin
/// each cover 32. All inputs are initialized. Output is exclusively writable
/// and disjoint from all inputs; extents fit usize. Use a one-dimensional launch.
#[clumsy_compute::kernel(launch=plan, admit=admit)]
pub unsafe fn clumsy_rotary64_head256_bf16(args: Rotary64Args) {
    let mut job = execution::global_id_x();
    while job < args.heads as usize * 128 {
        // A group of 32 jobs covers both halves of a 64-channel tile.
        let channel = job % 32;
        let left = job / 32 * 64 + channel;
        let right = left + 32;
        let (l, r) = (args.input.get(left), args.input.get(right));
        let (a, b) = if job % 128 < 32 {
            let (c, s) = (args.cos.get(channel), args.sin.get(channel));
            (
                Add.scalar(Mul.scalar(l, c), Mul.scalar(Neg.scalar(r), s)),
                Add.scalar(Mul.scalar(r, c), Mul.scalar(l, s)),
            )
        } else {
            (l, r)
        };
        args.output.set(left, a);
        args.output.set(right, b);
        job += execution::global_size_x();
    }
}

/// Full F32 output cotangents and the saved, rounded BF16 factor row.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Rotary64BackwardArgs {
    pub gradient: Global<f32>,
    pub cos: Global<BF16>,
    pub sin: Global<BF16>,
    pub output: Global<f32, ReadWrite>,
    pub heads: u32,
}

#[clumsy_compute::kernel(plan)]
fn backward_plan(
    args: &Rotary64BackwardArgs,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(u64::from(args.heads) * 128, 128, 4, context)
}

#[clumsy_compute::kernel(plan)]
fn admit_backward(args: &Rotary64BackwardArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(u64::from(args.heads) * 128)
}

/// First-order adjoint of the staged BF16 forward with frozen factors and F32 cotangents.
/// Products round separately in F32. Addition order follows the eager graph's reverse producer order, including
/// positive-zero additions from narrow-backward initialization and publication of the three channel regions.
/// # Safety
/// Gradient and output cover `heads * 256` contiguous F32 values; cos and sin each cover 32 initialized BF16 values.
/// Output is exclusively writable and disjoint from all inputs; extents fit usize. Use a one-dimensional launch.
#[clumsy_compute::kernel(launch=backward_plan, admit=admit_backward)]
pub unsafe fn clumsy_rotary64_head256_bf16_backward_f32(args: Rotary64BackwardArgs) {
    let mut job = execution::global_id_x();
    while job < args.heads as usize * 128 {
        let channel = job % 32;
        let left = job / 32 * 64 + channel;
        let right = left + 32;
        let (a, b) = (args.gradient.get(left), args.gradient.get(right));
        let (a, b) = if job % 128 < 32 {
            let (c, s) = (args.cos.get(channel).to_f32(), args.sin.get(channel).to_f32());
            let bs = b * s;
            let ac = a * c;
            let bc = b * c;
            let a_s = a * s;
            let l = bs + ac;
            let r = bc + (-a_s);
            ((0f32 + 0f32) + (0f32 + l), (0f32 + (0f32 + r)) + 0f32)
        } else {
            (((0f32 + a) + 0f32) + 0f32, ((0f32 + b) + 0f32) + 0f32)
        };
        args.output.set(left, a);
        args.output.set(right, b);
        job += execution::global_size_x();
    }
}
