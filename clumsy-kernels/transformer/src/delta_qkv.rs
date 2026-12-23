//! Activate packed DeltaNet rows and write their expanded Q, K and V layouts.
use clumsy_compute::{
    BF16,
    execution,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
    ops::{
        Silu,
        UnaryOp,
    },
};

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct DeltaQkvArgs {
    pub input: Global<BF16>,
    pub query: Global<BF16, ReadWrite>,
    pub key: Global<BF16, ReadWrite>,
    pub value: Global<BF16, ReadWrite>,
    pub tokens: u32,
    pub key_width: u32,
    pub width: u32,
    pub group_width: u32,
    pub copies: u32,
    pub silu: Silu,
}

#[clumsy_compute::kernel(plan)]
fn admit(args: &DeltaQkvArgs) -> Result<u64, clumsy_compute::launch::LaunchError> {
    Ok(u64::from(args.tokens) * u64::from(args.width))
}

#[clumsy_compute::kernel(plan)]
fn plan(
    args: &DeltaQkvArgs,
    _: &(),
    context: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    clumsy_compute::launch::LaunchPlan::linear(admit(args)?, 128, 8, context)
}

/// Each worker evaluates one packed input, not one expanded output.
///
/// # Safety
/// Each of `tokens` contiguous input rows holds `width` elements: two
/// `key_width` slices followed by a nonempty V slice. Q and K each hold
/// `key_width * copies` elements per row; V holds `width - 2 * key_width`.
/// `group_width` divides `key_width`.
/// All widths and copies are positive, extents fit `usize`, inputs are initialized,
/// and the three outputs are exclusively writable and disjoint from all other
/// buffers. Launch a one-dimensional grid.
#[clumsy_compute::kernel(launch=plan, admit=admit, shader_workgroup=[128,1,1])]
pub unsafe fn clumsy_delta_silu_qkv_bf16(args: DeltaQkvArgs) {
    let k = args.key_width as usize;
    let width = args.width as usize;
    let group = args.group_width as usize;
    // A zero width is empty work, and the safety contract excludes a zero
    // group. Returning keeps the divisions below free of a panic path, which
    // a shader cannot retain.
    if width == 0 || group == 0 {
        return;
    }
    let v = width - 2 * k;
    let copies = args.copies as usize;
    let mut i = execution::global_id_x();
    while i < args.tokens as usize * width {
        let row = i / width;
        let col = i % width;
        let x = args.silu.scalar(args.input.get(i));
        if col >= 2 * k {
            args.value.set(row * v + (col - 2 * k), x);
        } else {
            let (out, src) = if col < k {
                (args.query, col)
            } else {
                (args.key, col - k)
            };
            // Repeat a whole group, keeping the order of its channels intact.
            let first = (row * k + src / group * group) * copies + src % group;
            for copy in 0..copies {
                out.set(first + copy * group, x);
            }
        }
        i += execution::global_size_x();
    }
}
