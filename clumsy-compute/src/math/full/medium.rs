// Adapted from libm 0.2.15 rem_pio2.rs, the scalar medium-size reduction.
// Origin: FreeBSD /usr/src/lib/msun/src/e_rem_pio2.c
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this software is freely
// granted, provided that this notice is preserved.
// Optimized by Bruce D. Evans.

use super::super::constants;

// The source restricts this three-split reducer to a conservative value below
// 2^20*(pi/2). Larger inputs retain the full-domain integer fallback.
pub const LIMIT_BITS: u64 = constants::MEDIUM_LIMIT_BITS;
const TO_INT: f64 = 1.5 / f64::EPSILON;
const INV_PIO2: f64 = constants::FRAC_2_PI_F64;
const PIO2_1: f64 = constants::PIO2_1_F64;
const PIO2_1T: f64 = constants::PIO2_1T_F64;
const PIO2_2: f64 = constants::PIO2_2_F64;
const PIO2_2T: f64 = constants::PIO2_2T_F64;
const PIO2_3: f64 = constants::PIO2_3_F64;
const PIO2_3T: f64 = constants::PIO2_3T_F64;

// Positive finite x between pi/4 and LIMIT_BITS; round-to-nearest arithmetic.
// Cancellation selects additional split terms, preserving the existing source
// algorithm rather than replacing its corrections with an unproved cutoff.
#[inline(always)]
pub fn reduce(x: f64) -> (u32, f64, f64) {
    let tmp = x * INV_PIO2 + TO_INT;
    let f_n = tmp - TO_INT;
    let n = f_n as u32;
    let mut r = x - f_n * PIO2_1;
    let mut w = f_n * PIO2_1T;
    let mut y0 = r - w;
    let ey = (y0.to_bits() >> 52) as i32 & 0x7ff;
    let ex = (x.to_bits() >> 52) as i32 & 0x7ff;
    if ex - ey > 16 {
        let t = r;
        w = f_n * PIO2_2;
        r = t - w;
        w = f_n * PIO2_2T - ((t - r) - w);
        y0 = r - w;
        let ey = (y0.to_bits() >> 52) as i32 & 0x7ff;
        if ex - ey > 49 {
            let t = r;
            w = f_n * PIO2_3;
            r = t - w;
            w = f_n * PIO2_3T - ((t - r) - w);
            y0 = r - w;
        }
    }
    let y1 = (r - y0) - w;
    (n & 3, y0, y1)
}
