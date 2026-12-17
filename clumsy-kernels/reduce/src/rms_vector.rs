//! Single-row F32 RMSNorm with BF16 input/output and the MMVQ vector operand.
use crate::row_execution::phased::{
    Workgroup,
    reduce,
};
use crate::rows::rms;
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchConfig,
    LaunchContext,
    LaunchDecision,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    encoding::ggml::activation::vector_operand,
    execution,
    memory::{
        Global,
        Memory,
        ReadWrite,
    },
    ops::{
        Policy,
        Rsqrt,
        UnaryOp,
    },
    subgroup::{
        DEFAULT_LANES,
        SubgroupValue,
    },
};

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct RmsVectorArgs {
    pub input: Global<BF16>,
    pub weight: Global<f32>,
    pub output: Global<BF16, ReadWrite>,
    pub packed: Global<u8, ReadWrite>,
    pub cols: u32,
    pub epsilon: f32,
}

#[clumsy_compute::kernel(plan)]
fn plan(args: &RmsVectorArgs, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    let config = LaunchConfig {
        workgroup_count: [1, 1, 1],
        workgroup_size: [
            (rms::width(1, u64::from(args.cols)) as u32).max(context.gpu.lanes()?.get()),
            1,
            1,
        ],
        dynamic_shared_bytes: 0,
        cooperative: false,
    };
    context.validate(&config)?;
    Ok(LaunchDecision::Run(LaunchPlan { config, work_items: 1 }))
}

/// Match the aligned F32 row's four partials per worker, reduction tree and
/// affine multiply. Dense consumers and Q8_1 see the same rounded BF16 values.
///
/// # Safety
/// One workgroup per `plan`. `cols` is a multiple of four, at least 128.
/// Input and weight are initialized rows of `cols` values. Output covers
/// `cols` BF16s and `packed` covers `OperandLayout::Vector`'s padded bytes,
/// aligned to four. Both destinations are exclusive and disjoint from inputs.
#[clumsy_compute::kernel(launch=plan)]
pub unsafe fn clumsy_rmsnorm_bf16_q8_1(a: RmsVectorArgs) {
    let cols = a.cols as usize;
    let width = rms::width(1, u64::from(a.cols));
    let active = width.max(DEFAULT_LANES);
    let mut workers = Workgroup::<_, 512>::with_active(0f32, active);
    workers.phase_linear(
        #[inline(always)]
        |worker, sum| {
            let mut at = worker as usize * 4;
            if worker as usize >= width {
                return;
            }
            let mut partials = [0f32; 4];
            while at < cols {
                for (i, partial) in partials.iter_mut().enumerate() {
                    let x = a.input.get(at + i).to_f32();
                    *partial += x * x;
                }
                at += width * 4;
            }
            *sum = ((partials[0] + partials[1]) + partials[2]) + partials[3];
        },
    );
    reduce(&mut workers, active, 0f32, |x| *x, |x, y| x + y, |x, y| *x = y);
    // Every worker has the same total. CPU visits the virtual workers in order.
    let mut total = 0f32;
    workers.phase_linear(|_, sum| total = *sum);
    let inv = Rsqrt(Policy::Full).scalar(total / (cols as f32) + a.epsilon);
    let (mut base, stride) = if cfg!(any(clumsy_cuda, clumsy_hip)) {
        (execution::local_id_x() as usize & !(DEFAULT_LANES - 1), active)
    } else {
        (0, DEFAULT_LANES)
    };
    while base < cols.next_multiple_of(512) {
        let values = SubgroupValue::from_fn(
            #[inline(always)]
            |lane| {
                let col = base + lane as usize;
                if col >= cols {
                    return 0.;
                }
                let scaled = (a.input.get(col).to_f32() * inv) * a.weight.get(col);
                let rounded = BF16::from_f32(scaled);
                a.output.set(col, rounded);
                rounded.to_f32()
            },
        );
        vector_operand(values, a.packed.cast().offset_elements(base / 32));
        base += stride;
    }
}
