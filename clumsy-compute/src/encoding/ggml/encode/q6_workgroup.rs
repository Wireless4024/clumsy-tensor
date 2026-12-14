//! One workgroup fits a Q6_K block. Candidate moments are independent, but the winner
//! and signed peak are chosen in scalar reference order, including ties.
use super::{
    ScaleFit,
    half,
    nearest,
    q6_inverse,
    q6_moments,
    report_bf16_block_error,
};
use crate::{
    BF16,
    F16,
    encoding::{
        Q6_K,
        codec::EncodeArgsView,
    },
    execution,
    memory::Memory,
    workgroup::shared_barrier,
};

/// # Safety
/// All 128 work items of a 1-D workgroup must enter with the same complete packet.
/// The caller must discard provisional output if any lane reports failure.
#[inline(always)]
pub unsafe fn q6_k_bf16(args: &impl EncodeArgsView<BF16, Q6_K>) {
    let item = execution::local_id_x();
    let (g, lane) = ((item / 8) as usize, (item % 8) as usize);
    let t = item as usize;
    crate::shared_memory!(x: [f32; 256]);
    crate::shared_memory!(lx: [f32; 16 * 19]);
    crate::shared_memory!(l2: [f32; 16 * 19]);
    crate::shared_memory!(scales: [f32; 16]);
    crate::shared_memory!(win_inv: [f32; 16]);
    crate::shared_memory!(header: [f32; 2]);
    crate::shared_memory!(codes: [u8; 256]);
    let mut block = execution::workgroup_id_x() as usize;
    unsafe {
        crate::device_assume!(t < 128, "q6_k_bf16::local_id");
        while block < args.blocks() as usize {
            let src = args.source().offset_elements(block * 256);
            let dst = args.output().offset_elements(block).cast::<u8>();
            let mut error = 0;
            for i in [t, t + 128] {
                let v = src.get(i).to_f32();
                if !v.is_finite() {
                    error = 1;
                }
                x.set(i, if v.is_finite() { v } else { 0. });
            }
            shared_barrier();
            let value = |i: usize| x.get(16 * g + i);
            let mut peak = 0f32;
            for i in 0..16 {
                let v = value(i);
                if v.abs() > peak.abs() {
                    peak = v;
                }
            }
            let mut c = lane;
            while c < 19 {
                let (a, b) = if peak.abs() < 1e-15 {
                    (0., 0.)
                } else {
                    q6_moments(q6_inverse(peak, c), value).unwrap_or_else(|_| {
                        error |= 2;
                        (0., 0.)
                    })
                };
                lx.set(g * 19 + c, a);
                l2.set(g * 19 + c, b);
                c += 8;
            }
            shared_barrier();
            if lane == 0 {
                let mut fit = ScaleFit::default();
                for c in 0..19 {
                    fit.consider(c, lx.get(g * 19 + c), l2.get(g * 19 + c));
                }
                scales.set(g, fit.scale);
                win_inv.set(
                    g,
                    if peak.abs() < 1e-15 {
                        0.
                    } else {
                        q6_inverse(peak, fit.candidate)
                    },
                );
            }
            shared_barrier();
            if t == 0 {
                let mut largest = 0f32;
                for i in 0..16 {
                    let s = scales.get(i);
                    if s.abs() > largest.abs() {
                        largest = s;
                    }
                }
                let inv = if largest.abs() < 1e-15 { 0. } else { -128. / largest };
                let h = if inv == 0. {
                    [0; 2]
                } else {
                    half(1. / inv).unwrap_or_else(|_| {
                        error |= 2;
                        [0; 2]
                    })
                };
                dst.set(208, h[0]);
                dst.set(209, h[1]);
                header.set(0, inv);
                header.set(1, F16::from_bits(u16::from_le_bytes(h)).to_f32());
            }
            shared_barrier();
            let inv = header.get(0);
            let sc = nearest(inv * scales.get(g))
                .unwrap_or_else(|_| {
                    error |= 2;
                    0
                })
                .clamp(-128, 127) as i8;
            if lane == 0 {
                dst.set(192 + g, sc as u8);
            }
            let dl = header.get(1) * sc as f32;
            for i in [lane, lane + 8] {
                // A zero superblock has zero bytes. Inside a nonzero superblock,
                // a rounded-zero group keeps its preliminary fit codes instead.
                let q = if inv == 0. || (dl == 0. && peak.abs() < 1e-15) {
                    0
                } else {
                    let v = value(i);
                    let u = if dl != 0. { v / dl } else { v * win_inv.get(g) };
                    (32 + nearest(u)
                        .unwrap_or_else(|_| {
                            error |= 2;
                            0
                        })
                        .clamp(-32, 31)) as u8
                };
                codes.set(g * 16 + i, q);
            }
            if error != 0 {
                report_bf16_block_error(args, block, error);
            }
            shared_barrier();
            let lo = (t / 64) * 128 + t % 64;
            dst.set(t, (codes.get(lo) & 15) | (codes.get(lo + 64) << 4));
            if t < 64 {
                let start = t / 32 * 128 + t % 32;
                let mut byte = 0;
                for stripe in 0..4 {
                    byte |= (codes.get(start + stripe * 32) >> 4) << (2 * stripe);
                }
                dst.set(128 + t, byte);
            }
            block += execution::num_workgroups_x() as usize;
            if block < args.blocks() as usize {
                shared_barrier();
            }
        }
    }
}
