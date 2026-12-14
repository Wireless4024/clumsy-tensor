//! Cooperative Q4_K/Q5_K block ownership. Each lane group fits one ordered affine group.
use super::{
    affine_header,
    fit_affine_group,
    nearest,
    report_bf16_block_error,
};
use crate::{
    BF16,
    encoding::{
        Decode,
        Q4_K,
        Q5_K,
        codec::EncodeArgsView,
        ggml::{
            AFFINE_K_FIT_WORKGROUP_SIZE,
            affine_k_fit_width,
        },
    },
    execution,
    memory::Memory,
    workgroup::shared_barrier,
};

/// # Safety
/// All lanes of a fixed `AFFINE_K_FIT_WORKGROUP_SIZE` by 1 by 1 workgroup must enter with the
/// same complete encode packet. Output is provisional until status is checked.
#[inline(always)]
pub unsafe fn q4_k_bf16(args: &impl EncodeArgsView<BF16, Q4_K>) {
    unsafe { affine_bf16(args) }
}

/// # Safety
/// Same complete packet and workgroup geometry as [`q4_k_bf16`], with Q5_K output.
#[inline(always)]
pub unsafe fn q5_k_bf16(args: &impl EncodeArgsView<BF16, Q5_K>) {
    unsafe { affine_bf16(args) }
}

#[inline(always)]
unsafe fn affine_bf16<B: Decode<BF16>>(args: &impl EncodeArgsView<BF16, B>) {
    const { assert!(size_of::<B>() == 144 || size_of::<B>() == 176) };
    let q5 = size_of::<B>() == 176;
    let levels = if q5 { 31 } else { 15 };
    const T: usize = AFFINE_K_FIT_WORKGROUP_SIZE as usize;
    const W: usize = affine_k_fit_width(
        if cfg!(clumsy_hip) {
            crate::launch::Backend::Hip
        } else {
            crate::launch::Backend::Cuda
        },
        crate::subgroup::DEFAULT_LANES as u32,
    );
    const GROUPS: usize = T / W;
    const BLOCKS: usize = GROUPS / 8;
    let item = execution::local_id_x();
    let group = item / W as u32;
    let g = (group % 8) as usize;
    let lane = (item % W as u32) as usize;
    let t = item as usize;
    let group = group as usize;
    // Same ordered fit, different scratch costs: CUDA lanes reread adjacent
    // shared words; HIP lanes keep private inputs and cache the projections.
    cfg_if::cfg_if! {
        if #[cfg(clumsy_cuda)] {
            crate::shared_memory!(tile: [f32; 32 * T]);
            let samples = tile.offset_elements(t);
            const STRIDE: usize = T;
        } else {
            let mut values = [0f32; 32];
            let samples = values.as_mut_ptr();
            const STRIDE: usize = 1;
        }
    }
    crate::shared_memory!(s: [f32; GROUPS]);
    crate::shared_memory!(m: [f32; GROUPS]);
    crate::shared_memory!(group_codes: [u8; GROUPS * 32]);
    let count = args.blocks() as usize;
    let mut base = execution::workgroup_id_x() as usize * BLOCKS;
    unsafe {
        crate::device_assume!(t < T, "affine_bf16::local_id");
        while base < count {
            let k = base + group / 8;
            let mut error = 0;
            let mut codes = [0; 32];
            let mut pair = (0., 0.);
            if k < count {
                let input = args.source().offset_elements(k * 256 + g * 32);
                let mut sum_x2 = 0.;
                for i in 0..32 {
                    let v = input.get(i).to_f32();
                    samples.set(i * STRIDE, v);
                    sum_x2 += v * v;
                    if !v.is_finite() {
                        error = 1;
                    }
                }
                if error == 0 {
                    match fit_affine_group::<{ cfg!(clumsy_hip) }, W>(
                        |i| samples.get(i * STRIDE),
                        sum_x2,
                        &mut codes,
                        levels,
                        lane,
                        |v, c| {
                            if W == 1 {
                                return v;
                            }
                            use crate::subgroup::{
                                self,
                                SubgroupValue,
                                SubgroupWidth,
                                Width,
                            };
                            const N: usize = subgroup::DEFAULT_LANES;
                            let mask =
                                Width::<N>::mask_from_bits(((1u64 << W) - 1) << (subgroup::lane_id() as usize / W * W));
                            let mut out = 0.;
                            SubgroupValue::<_, N>::splat(v)
                                .shuffle::<{ W as u32 }>(SubgroupValue::splat(mask), SubgroupValue::splat(c as u32))
                                .for_each(|_, x| out = x);
                            out
                        },
                    ) {
                        Ok(p) => pair = p,
                        Err(_) => error = 2,
                    }
                }
            }
            if lane == 0 {
                s.set(group, pair.0);
                m.set(group, pair.1);
            }
            shared_barrier();
            // One lane owns the header and broadcasts the rounded group parameters
            // in the same slots that held the fits. Groups have disjoint slots.
            if lane == 0 && g == 0 && k < count {
                let scales = core::array::from_fn(|i| s.get(group + i));
                let mins = core::array::from_fn(|i| m.get(group + i));
                let (header, dl, dm) = affine_header(scales, mins).unwrap_or_else(|_| {
                    error |= 2;
                    ([0; 16], [0.; 8], [0.; 8])
                });
                let dst = args.output().offset_elements(k).cast::<u8>();
                for (i, v) in header.into_iter().enumerate() {
                    dst.set(i, v);
                }
                for i in 0..8 {
                    s.set(group + i, dl[i]);
                    m.set(group + i, dm[i]);
                }
            }
            shared_barrier();
            if k < count {
                let dl = s.get(group);
                let dm = m.get(group);
                for i in (lane..32).step_by(W) {
                    let code = &mut codes[i];
                    if dl != 0. && error == 0 {
                        *code = match nearest((samples.get(i * STRIDE) + dm) / dl) {
                            Ok(n) => n.clamp(0, levels) as u8,
                            Err(_) => {
                                error |= 2;
                                0
                            }
                        };
                    }
                    group_codes.set(group * 32 + i, *code);
                }
                if error != 0 {
                    report_bf16_block_error(args, k, error);
                }
            }
            shared_barrier();
            // Each packed byte has a unique writer, even when the last tile contains fewer blocks.
            for j in 0..BLOCKS * 128 / T {
                let byte = j * T + t;
                let block = base + byte / 128;
                if block < count {
                    let lo = byte / 32 * 64 + byte % 32;
                    args.output().offset_elements(block).cast::<u8>().set(
                        size_of::<B>() - 128 + byte % 128,
                        (group_codes.get(lo) & 15) | group_codes.get(lo + 32) << 4,
                    );
                }
            }
            if q5 {
                for j in 0..BLOCKS * 32 / T {
                    let byte = j * T + t;
                    let block = base + byte / 32;
                    if block < count {
                        let i = byte % 32;
                        let mut bits = 0;
                        for group in 0..8 {
                            bits |= (group_codes.get(byte / 32 * 256 + group * 32 + i) >> 4) << group;
                        }
                        args.output().offset_elements(block).cast::<u8>().set(16 + i, bits);
                    }
                }
            }
            base += execution::num_workgroups_x() as usize * BLOCKS;
            if base < count {
                shared_barrier();
            }
        }
    }
}
