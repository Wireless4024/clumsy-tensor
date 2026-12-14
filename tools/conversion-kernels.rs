//! Standalone conversion-only NVPTX fixture. Built by build-conversions.py.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(unsafe_op_in_unsafe_fn)]
use clumsy_compute::{
    BF16,
    Cast,
    F4E2M1FN,
    F8E4M3FN,
    F8E5M2,
    F8E8M0FNU,
    F16,
};

#[inline(always)]
fn index() -> usize {
    let block: u32;
    let thread: u32;
    let size: u32;
    unsafe {
        core::arch::asm!("mov.u32 {b}, %ctaid.x; mov.u32 {t}, %tid.x; mov.u32 {s}, %ntid.x;",
        b=out(reg32) block,t=out(reg32) thread,s=out(reg32) size, options(pure, nomem, nostack));
    }
    (block * size + thread) as usize
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn encode_f32(input: *const u32, output: *mut u32, count: u32) {
    let i = index();
    if i >= count as usize {
        return;
    }
    let x = f32::from_bits(*input.add(i));
    let values = [
        x.conv::<F16>().to_bits() as u32,
        x.conv::<BF16>().to_bits() as u32,
        F8E4M3FN::from_f32(x).to_bits() as u32,
        x.conv::<F8E4M3FN>().to_bits() as u32,
        F8E5M2::from_f32(x).to_bits() as u32,
        x.conv::<F8E5M2>().to_bits() as u32,
        x.conv::<F4E2M1FN>().to_bits() as u32,
        x.conv::<F8E8M0FNU>().to_bits() as u32,
    ];
    for (j, value) in values.into_iter().enumerate() {
        *output.add(i * 8 + j) = value;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn encode_f64(input: *const u64, output: *mut u32, count: u32) {
    let i = index();
    if i >= count as usize {
        return;
    }
    let x = f64::from_bits(*input.add(i));
    let values = [
        x.conv::<F16>().to_bits() as u32,
        x.conv::<BF16>().to_bits() as u32,
        F8E4M3FN::from_f64(x).to_bits() as u32,
        x.conv::<F8E4M3FN>().to_bits() as u32,
        F8E5M2::from_f64(x).to_bits() as u32,
        x.conv::<F8E5M2>().to_bits() as u32,
        x.conv::<F4E2M1FN>().to_bits() as u32,
        x.conv::<F8E8M0FNU>().to_bits() as u32,
    ];
    for (j, value) in values.into_iter().enumerate() {
        *output.add(i * 8 + j) = value;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn decode_bits(input: *const u32, output: *mut u32, count: u32) {
    let i = index();
    if i >= count as usize {
        return;
    }
    let x = *input.add(i);
    let values = [
        F16::from_bits(x as u16).conv::<f32>().to_bits(),
        BF16::from_bits(x as u16).conv::<f32>().to_bits(),
        F8E4M3FN::from_bits(x as u8).conv::<f32>().to_bits(),
        F8E5M2::from_bits(x as u8).conv::<f32>().to_bits(),
        F4E2M1FN::from_bits(x as u8).conv::<f32>().to_bits(),
        F8E8M0FNU::from_bits(x as u8).conv::<f32>().to_bits(),
    ];
    for (j, value) in values.into_iter().enumerate() {
        *output.add(i * 6 + j) = value;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn cross_narrow(input: *const u32, output: *mut u32, count: u32) {
    let i = index();
    if i >= count as usize {
        return;
    }
    let x = *input.add(i);
    let h = F16::from_bits(x as u16);
    let b = BF16::from_bits(x as u16);
    let values = [
        h.conv::<BF16>().to_bits() as u32,
        h.conv::<F8E4M3FN>().to_bits() as u32,
        h.conv::<F8E5M2>().to_bits() as u32,
        h.conv::<F4E2M1FN>().to_bits() as u32,
        b.conv::<F16>().to_bits() as u32,
        b.conv::<F8E4M3FN>().to_bits() as u32,
        b.conv::<F8E5M2>().to_bits() as u32,
        b.conv::<F4E2M1FN>().to_bits() as u32,
        F8E4M3FN::from_bits(x as u8).conv::<F16>().to_bits() as u32,
        F8E5M2::from_bits(x as u8).conv::<F16>().to_bits() as u32,
        F4E2M1FN::from_bits(x as u8).conv::<F16>().to_bits() as u32,
        b.conv::<F8E8M0FNU>().to_bits() as u32,
    ];
    for (j, value) in values.into_iter().enumerate() {
        *output.add(i * 12 + j) = value;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn integer_narrow(input: *const u64, output: *mut u32, count: u32) {
    let i = index();
    if i >= count as usize {
        return;
    }
    let x = *input.add(i);
    let y = x as i64;
    let values = [
        x.conv::<F16>().to_bits() as u32,
        x.conv::<BF16>().to_bits() as u32,
        x.conv::<F8E4M3FN>().to_bits() as u32,
        x.conv::<F8E5M2>().to_bits() as u32,
        x.conv::<F4E2M1FN>().to_bits() as u32,
        y.conv::<F16>().to_bits() as u32,
        y.conv::<BF16>().to_bits() as u32,
        y.conv::<F8E4M3FN>().to_bits() as u32,
        y.conv::<F8E5M2>().to_bits() as u32,
        y.conv::<F4E2M1FN>().to_bits() as u32,
    ];
    for (j, value) in values.into_iter().enumerate() {
        *output.add(i * 10 + j) = value;
    }
}
