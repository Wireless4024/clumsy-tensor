//! Four-tap depthwise cross-correlation on token-major DeltaNet projections.
use clumsy_compute::{
    BF16,
    execution,
    launch::{
        LaunchContext,
        LaunchPlan,
        PlanResult,
    },
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
};

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct DeltaConv4Args {
    pub input: Global<BF16>,
    pub weight: Global<f32>,
    pub past: Global<BF16>,
    pub output: Global<BF16, ReadWrite>,
    pub next: Global<BF16, ReadWrite>,
    pub tokens: u32,
    pub channels: u32,
    pub has_past: u32,
}

#[clumsy_compute::kernel(plan)]
fn plan(args: &DeltaConv4Args, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(u64::from(args.tokens) * u64::from(args.channels), 128, 8, context)
}

/// Adjacent workers read adjacent channels, without transposing the full prompt.
/// The last token's window is also the next history, in channel-major order.
///
/// # Safety
/// Nonempty contiguous input and output `[tokens, channels]`, weights and next
/// history `[channels, 4]`. Past has that same history layout if `has_past` is
/// nonzero and is unused otherwise. Extents fit `usize`. Inputs are initialized;
/// outputs are exclusively writable and disjoint from each other and the inputs.
/// Launch a one-dimensional grid.
#[clumsy_compute::kernel(launch=plan, shader_workgroup=[128,1,1])]
pub unsafe fn clumsy_delta_conv4_bf16(a: DeltaConv4Args) {
    let n = a.tokens as usize;
    let width = a.channels as usize;
    let mut i = execution::global_id_x();
    while i < n * width {
        let row = i / width;
        let channel = i % width;
        let mut sum = 0f32;
        for tap in 0..4 {
            let position = row + tap;
            let x = if position >= 3 {
                a.input.get(i - (3 - tap) * width)
            } else if a.has_past != 0 {
                a.past.get(channel * 4 + position + 1)
            } else if position + 4usize.saturating_sub(n) >= 3 {
                // A short fresh prompt is explicitly left-padded to four rows.
                BF16::from_f32(0.)
            } else {
                // Implicit causal padding omits the tap, even for NaN weights.
                continue;
            };
            if row + 1 == n {
                a.next.set(channel * 4 + tap, x);
            }
            // Match the dense Conv1D weight cast, then accumulate in tap order.
            let w = BF16::from_f32(a.weight.get(channel * 4 + tap));
            sum += x.to_f32() * w.to_f32();
        }
        a.output.set(i, BF16::from_f32(sum));
        i += execution::global_size_x();
    }
}
