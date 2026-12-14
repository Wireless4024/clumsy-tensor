//! Cooperative schedule for the unweighted IQ4_XS fit (GGML MIT, see ../LICENSE).
use super::{
    IQ4_XS,
    KVALUES_IQ4NL,
    ScaleFit,
    half,
    inverse,
    iq4_index,
    iq4_moments,
    nearest,
    report_bf16_block_error,
};
use crate::{
    BF16,
    encoding::codec::EncodeArgsView,
    execution,
    memory::Memory,
    workgroup::shared_barrier,
};

// Every midpoint is a half-integer. floor(2*x), saturated beyond the outer
// midpoints, therefore selects exactly the same code, including ties.
static FIT: [i8; 512] = {
    let mut out = [0; 512];
    let mut i = 0;
    let mut code = 0;
    while i < out.len() {
        while code < 15 && i as i32 - 256 >= KVALUES_IQ4NL[code] as i32 + KVALUES_IQ4NL[code + 1] as i32 {
            code += 1;
        }
        out[i] = KVALUES_IQ4NL[code];
        i += 1;
    }
    out
};

/// One workgroup owns each complete 256-value block; a lane fits one of sixteen
/// candidates in one of eight groups, preserving the scalar summation and tie order.
/// # Safety
/// All 128 work items must enter with the same valid BF16/IQ4_XS encode packet.
/// Failed blocks are provisional until the caller checks the atomic status.
#[inline(always)]
pub unsafe fn iq4_xs_bf16(args: &impl EncodeArgsView<BF16, IQ4_XS>) {
    let item = execution::local_id_x();
    let (g, c) = ((item / 16) as usize, (item % 16) as usize);
    let t = item as usize;
    crate::shared_memory!(x: [f32; 256]);
    crate::shared_memory!(sx: [f32; 128]);
    crate::shared_memory!(ss: [f32; 128]);
    crate::shared_memory!(sc: [f32; 8]);
    crate::shared_memory!(codes: [u8; 8]);
    crate::shared_memory!(peak_scale: [f32; 1]);
    crate::shared_memory!(fit: [i8; 512]);
    // Keep all lanes on the barrier path even for invalid inputs. A zero
    // substitute only affects a rejected block, never the published output.
    let mut k = execution::workgroup_id_x() as usize;
    unsafe {
        for i in 0..4 {
            fit.set(t + 128 * i, FIT[t + 128 * i]);
        }
        while k < args.blocks() as usize {
            let mut error = 0u32;
            // Both halves are independent; issue the two coalesced reads
            // before their first use instead of carrying a lane-index iterator.
            let input = args.source().offset_elements(k * 256);
            let lo = input.get(t).to_f32();
            let hi = input.get(t + 128).to_f32();
            if !lo.is_finite() || !hi.is_finite() {
                error |= 1;
            }
            x.set(t, if lo.is_finite() { lo } else { 0. });
            x.set(t + 128, if hi.is_finite() { hi } else { 0. });
            shared_barrier();
            let mut peak = 0f32;
            for i in 0..32 {
                let v = x.get(g * 32 + i);
                if v.abs() > peak.abs() {
                    peak = v;
                }
            }
            let (a, b) = iq4_moments(
                peak,
                c,
                |i| x.get(g * 32 + i),
                |v| {
                    let index = core::f32::math::floor((2. * v).clamp(-256., 255.)) as i32 + 256;
                    fit.get(index as usize) as f32
                },
            )
            .unwrap_or_else(|_| {
                error |= 2;
                (0., 0.)
            });
            sx.set(t, a);
            ss.set(t, b);
            shared_barrier();
            if c == 0 {
                let mut winner = ScaleFit::default();
                winner.consider(0, a, b);
                for i in 1..16 {
                    winner.consider(i, sx.get(t + i), ss.get(t + i));
                }
                sc.set(g, winner.scale);
            }
            shared_barrier();
            if t == 0 {
                let mut biggest = 0f32;
                for i in 0..8 {
                    let s = sc.get(i);
                    if s.abs() > biggest.abs() {
                        biggest = s;
                    }
                }
                peak_scale.set(0, -biggest / 32.);
            }
            shared_barrier();
            let d = peak_scale.get(0);
            let l = inverse(d)
                .and_then(|id| nearest(id * sc.get(g)))
                .map(|l| l.clamp(-32, 31));
            if l.is_err() {
                error |= 2;
            }
            let l = l.unwrap_or(0);
            let idl = inverse(d * l as f32);
            if idl.is_err() {
                error |= 2;
            }
            let idl = idl.unwrap_or(0.);
            let out = args.output().offset_elements(k).cast::<u8>();
            out.set(
                8 + t,
                iq4_index(idl * x.get(g * 32 + c)) | (iq4_index(idl * x.get(g * 32 + c + 16)) << 4),
            );
            if c == 0 {
                codes.set(g, (l + 32) as u8);
            }
            shared_barrier();
            if t < 4 {
                out.set(4 + t, (codes.get(2 * t) & 15) | ((codes.get(2 * t + 1) & 15) << 4));
            }
            if t == 0 {
                let mut high = 0u16;
                for i in 0..8 {
                    high |= ((codes.get(i) >> 4) as u16) << (2 * i);
                }
                let h = half(d);
                if h.is_err() {
                    error |= 2;
                }
                let [lo, hi] = h.unwrap_or([0; 2]);
                out.set(0, lo);
                out.set(1, hi);
                let [lo, hi] = high.to_le_bytes();
                out.set(2, lo);
                out.set(3, hi);
            }
            if error != 0 {
                report_bf16_block_error(args, k, error);
            }
            k += execution::num_workgroups_x() as usize;
            if k < args.blocks() as usize {
                shared_barrier();
            }
        }
    }
}
