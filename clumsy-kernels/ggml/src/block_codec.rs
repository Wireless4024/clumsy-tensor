//! GGML weight format encoders and decoders.
/// Codec registrations exported by this device image.
pub struct Codecs;
#[cfg(clumsy_host)]
use clumsy_compute::encoding::codec;
#[cfg(not(clumsy_spirv))]
use clumsy_compute::encoding::ggml;
use clumsy_compute::{
    BF16,
    encoding::{
        IQ4_XS,
        Q4_K,
        Q5_K,
        Q6_K,
        codec::EncodeArgs,
    },
};
#[cfg(clumsy_host)]
use clumsy_compute::{
    encoding::Block,
    launch::{
        LaunchContext,
        LaunchPlan,
        PlanResult,
    },
};
clumsy_compute::register_block_codecs!(
    Ggml,
    Codecs,
    custom = [
        clumsy_quantize_iq4_xs_bf16,
        clumsy_quantize_q4_k_bf16,
        clumsy_quantize_q5_k_bf16,
        clumsy_quantize_q6_k_bf16
    ]
);

#[clumsy_compute::kernel(plan)]
fn iq4_fit_plan(args: &EncodeArgs<BF16, IQ4_XS>, _: &(), ctx: &LaunchContext<'_>) -> PlanResult {
    let workgroup_size = ggml::IQ4_XS_FIT_WORKGROUP_SIZE;
    let workgroups = args.blocks.min(u64::from(ctx.gpu.max_grid(0, workgroup_size))) as u32;
    LaunchPlan::fixed_workgroup(args.blocks, workgroups, workgroup_size, 0, ctx)
}

#[clumsy_compute::kernel(plan)]
fn affine_fit_plan<B: Block>(args: &EncodeArgs<BF16, B>, _: &(), ctx: &LaunchContext<'_>) -> PlanResult {
    let workgroup_size = ggml::AFFINE_K_FIT_WORKGROUP_SIZE;
    let lanes = ggml::affine_k_fit_width(ctx.gpu.backend, ctx.gpu.subgroup_size) as u32;
    let tiles = args.blocks.div_ceil(u64::from(workgroup_size / (8 * lanes)));
    LaunchPlan::fixed_workgroup(
        args.blocks,
        tiles.min(u64::from(ctx.gpu.max_grid(0, workgroup_size))) as u32,
        workgroup_size,
        0,
        ctx,
    )
}

/// # Safety
/// The packet covers complete BF16/Q4_K blocks. On GPU the full fixed workgroup participates.
#[clumsy_compute::kernel(launch = affine_fit_plan, shader_exclude = "affine K fit requires private byte arrays")]
pub unsafe fn clumsy_quantize_q4_k_bf16(args: EncodeArgs<BF16, Q4_K>) {
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    unsafe {
        ggml::q4_k_bf16(&args)
    }
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    unsafe {
        codec::encode(&args)
    }
}

/// # Safety
/// The packet covers complete BF16/Q5_K blocks. On GPU the full fixed workgroup participates.
#[clumsy_compute::kernel(launch = affine_fit_plan, shader_exclude = "affine K fit requires private byte arrays")]
pub unsafe fn clumsy_quantize_q5_k_bf16(args: EncodeArgs<BF16, Q5_K>) {
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    unsafe {
        ggml::q5_k_bf16(&args)
    }
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    unsafe {
        codec::encode(&args)
    }
}

#[clumsy_compute::kernel(plan)]
fn q6_fit_plan(args: &EncodeArgs<BF16, Q6_K>, _: &(), ctx: &LaunchContext<'_>) -> PlanResult {
    let workgroup_size = ggml::Q6_K_FIT_WORKGROUP_SIZE;
    let workgroups = args.blocks.min(u64::from(ctx.gpu.max_grid(0, workgroup_size))) as u32;
    LaunchPlan::fixed_workgroup(args.blocks, workgroups, workgroup_size, 0, ctx)
}

/// # Safety
/// The packet covers complete BF16/Q6_K blocks. On GPU the full fixed workgroup participates.
#[clumsy_compute::kernel(launch = q6_fit_plan, shader_exclude = "Q6 fit requires private byte arrays")]
pub unsafe fn clumsy_quantize_q6_k_bf16(args: EncodeArgs<BF16, Q6_K>) {
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    unsafe {
        ggml::q6_k_bf16(&args)
    }
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    unsafe {
        codec::encode(&args)
    }
}

/// # Safety
/// Requires a valid IQ4_XS encode packet. On a GPU, the whole 128-work-item workgroup
/// participates, including lanes whose candidate fit fails.
#[clumsy_compute::kernel(launch = iq4_fit_plan, shader_exclude = "IQ4 fit requires private byte arrays")]
pub unsafe fn clumsy_quantize_iq4_xs_bf16(args: EncodeArgs<BF16, IQ4_XS>) {
    #[cfg(any(clumsy_cuda, clumsy_hip))]
    unsafe {
        #[cfg(clumsy_hip)]
        // iq4_fit_plan launches a full 1-D block, including for the last packet.
        clumsy_compute::device_assume!(
            clumsy_compute::execution::local_id_y() == 0
                && clumsy_compute::execution::local_id_z() == 0
                && clumsy_compute::execution::local_id_x() < ggml::IQ4_XS_FIT_WORKGROUP_SIZE,
            "clumsy_quantize_iq4_xs_bf16::workgroup_size"
        );
        ggml::iq4_xs_bf16(&args)
    }
    #[cfg(not(any(clumsy_cuda, clumsy_hip)))]
    unsafe {
        codec::encode(&args)
    }
}
