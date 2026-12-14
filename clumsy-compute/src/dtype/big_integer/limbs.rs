//! Unsigned little-endian limb arithmetic shared by scalar integers and decimal scratch.
//! Callers own storage and decide whether discarded high limbs are permitted.
use core::cmp::Ordering;

pub(super) fn significant(value: &[u32]) -> usize {
    value.iter().rposition(|&limb| limb != 0).map_or(0, |i| i + 1)
}

pub(in crate::dtype) fn cmp(lhs: &[u32], rhs: &[u32]) -> Ordering {
    let left = significant(lhs);
    let right = significant(rhs);
    left.cmp(&right)
        .then_with(|| lhs[..left].iter().rev().cmp(rhs[..right].iter().rev()))
}

#[inline(never)]
pub(in crate::dtype) fn add(lhs: &mut [u32], rhs: &[u32]) -> bool {
    let mut carry = false;
    #[rustc_unroll(never)]
    for (i, limb) in lhs.iter_mut().enumerate() {
        let (value, first) = limb.overflowing_add(rhs.get(i).copied().unwrap_or(0));
        let (value, second) = value.overflowing_add(carry as u32);
        *limb = value;
        carry = first | second;
    }
    carry
}

#[inline(never)]
pub(in crate::dtype) fn sub(lhs: &mut [u32], rhs: &[u32]) -> bool {
    let mut borrow = false;
    #[rustc_unroll(never)]
    for (i, limb) in lhs.iter_mut().enumerate() {
        let (value, first) = limb.overflowing_sub(rhs.get(i).copied().unwrap_or(0));
        let (value, second) = value.overflowing_sub(borrow as u32);
        *limb = value;
        borrow = first | second;
    }
    borrow
}

#[inline(never)]
pub(in crate::dtype) fn mul(lhs: &[u32], rhs: &[u32], output: &mut [u32]) {
    output.fill(0);
    let left = significant(lhs).min(output.len());
    let right = significant(rhs);
    #[rustc_unroll(never)]
    for i in 0..left {
        let mut carry = 0;
        #[rustc_unroll(never)]
        for j in 0..right.min(output.len() - i) {
            // A U32 product plus one output limb and carry fits U64.
            let value = lhs[i] as u64 * rhs[j] as u64 + output[i + j] as u64 + carry;
            output[i + j] = value as u32;
            carry = value >> 32;
        }
        if right < output.len() - i {
            output[i + right] = carry as u32;
        }
    }
}

#[inline(never)]
pub(in crate::dtype) fn mul_small(value: &mut [u32], multiplier: u32) -> u32 {
    let mut carry = 0;
    #[rustc_unroll(never)]
    for limb in value {
        let product = *limb as u64 * multiplier as u64 + carry;
        *limb = product as u32;
        carry = product >> 32;
    }
    carry as u32
}

#[inline(never)]
pub(in crate::dtype) fn div_small(value: &mut [u32], divisor: u32) -> u32 {
    let mut remainder = 0;
    #[rustc_unroll(never)]
    for limb in value.iter_mut().rev() {
        let pair = (remainder << 32) | *limb as u64;
        *limb = (pair / divisor as u64) as u32;
        remainder = pair % divisor as u64;
    }
    remainder as u32
}

fn shl_small(value: &mut [u32], bits: u32) -> u32 {
    let mut carry = 0;
    if bits != 0 {
        #[rustc_unroll(never)]
        for limb in value {
            let next = *limb >> (32 - bits);
            *limb = (*limb << bits) | carry;
            carry = next;
        }
    }
    carry
}

fn shr_small(value: &mut [u32], bits: u32) {
    let mut carry = 0;
    if bits != 0 {
        #[rustc_unroll(never)]
        for limb in value.iter_mut().rev() {
            let next = *limb << (32 - bits);
            *limb = (*limb >> bits) | carry;
            carry = next;
        }
    }
}

/// Replace dividend by remainder and write the quotient. Divisor is scratch;
/// quotient must have at least dividend.len() limbs, and divisor must be nonzero.
#[inline(never)]
pub(in crate::dtype) fn div_rem(dividend: &mut [u32], divisor: &mut [u32], quotient: &mut [u32]) {
    let n = significant(divisor);
    assert!(n != 0, "attempt to divide UBigInteger by zero");
    let m = significant(dividend);
    quotient.fill(0);
    if m < n {
        return;
    }
    if n == 1 {
        quotient[..m].copy_from_slice(&dividend[..m]);
        let remainder = div_small(&mut quotient[..m], divisor[0]);
        dividend.fill(0);
        dividend[0] = remainder;
        return;
    }

    let shift = divisor[n - 1].leading_zeros();
    // The normalized dividend needs one guard limb beyond its fixed backing.
    let mut extra = shl_small(dividend, shift);
    shl_small(divisor, shift);
    let base = 1u64 << 32;
    let top = divisor[n - 1] as u64;
    #[rustc_unroll(never)]
    for j in (0..=m - n).rev() {
        let high = if j + n == dividend.len() {
            extra
        } else {
            dividend[j + n]
        };
        let pair = ((high as u64) << 32) | dividend[j + n - 1] as u64;
        let mut digit = (pair / top).min(base - 1);
        let mut remainder = pair - digit * top;
        // The top two divisor limbs reject an estimate up to two too large.
        #[rustc_unroll(never)]
        while remainder < base && digit * divisor[n - 2] as u64 > (remainder << 32) | dividend[j + n - 2] as u64 {
            digit -= 1;
            remainder += top;
        }
        let mut borrow = 0;
        #[rustc_unroll(never)]
        for i in 0..n {
            let product = digit * divisor[i] as u64 + borrow;
            let (value, underflow) = dividend[j + i].overflowing_sub(product as u32);
            dividend[j + i] = value;
            borrow = (product >> 32) + u64::from(underflow);
        }
        let (mut high, underflow) = high.overflowing_sub(borrow as u32);
        if underflow {
            // Lower divisor limbs can still make the estimate one too large.
            digit -= 1;
            let mut carry = 0;
            #[rustc_unroll(never)]
            for i in 0..n {
                let value = dividend[j + i] as u64 + divisor[i] as u64 + carry;
                dividend[j + i] = value as u32;
                carry = value >> 32;
            }
            high = high.wrapping_add(carry as u32);
        }
        if j + n == dividend.len() {
            extra = high;
        } else {
            dividend[j + n] = high;
        }
        quotient[j] = digit as u32;
    }
    shr_small(dividend, shift);
}

/// Consume a magnitude into the tail of a caller-owned decimal byte buffer.
/// Ten bytes per limb suffice; returns only initialized ASCII digits.
pub(in crate::dtype) fn decimal<'a>(value: &mut [u32], buffer: &'a mut [u8]) -> &'a str {
    let mut start = buffer.len();
    loop {
        let mut chunk = div_small(value, 1_000_000_000);
        let last = significant(value) == 0;
        for _ in 0..9 {
            start -= 1;
            buffer[start] = b'0' + (chunk % 10) as u8;
            chunk /= 10;
            if last && chunk == 0 {
                break;
            }
        }
        if last {
            break;
        }
    }
    clumsy_simd::utf8::from_utf8(&buffer[start..]).expect("decimal ASCII")
}
