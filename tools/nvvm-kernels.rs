//! ABI and optimization checks for the generated NVVM layer; no tensor operations.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]
#![allow(unsafe_op_in_unsafe_fn)]
use clumsy_compute::F16;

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

// Exercise BOTH vector lanes through the generated ABI, separately from the
// production scalar path that deliberately retains only the low lane.
// These conversions also need PTX 8.1; `tools/build-conversions.py` picks the level.
#[cfg(target_feature = "sm_89")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvvm_packed(input: *const u32, output: *mut u32, count: u32) {
    use clumsy_gpu_intrinsics::nvvm;
    let i = index();
    if i >= count as usize {
        return;
    }
    let bits = *input.add(i);
    let low = F16::from_bits(bits as u16).to_f32();
    let high = F16::from_bits((bits >> 16) as u16).to_f32();
    let values = [
        bits,
        nvvm::f16x2_to_e4m3x2_rn(bits) as u32,
        nvvm::f16x2_to_e5m2x2_rn(bits) as u32,
        nvvm::e4m3x2_to_f16x2_rn(bits as u16),
        nvvm::e5m2x2_to_f16x2_rn(bits as u16),
        nvvm::ff_to_e4m3x2_rn(high, low) as u32,
        nvvm::ff_to_e5m2x2_rn(high, low) as u32,
    ];
    for (j, value) in values.into_iter().enumerate() {
        *output.add(i * 7 + j) = value;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvvm_duplicate_half(input: *const f32, output: *mut u32) {
    let x = *input;
    *output = u32::from(F16::from_f32(x).to_bits()) + u32::from(F16::from_f32(x).to_bits());
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvvm_dead_half(input: *const f32, output: *mut u32) {
    let _ = F16::from_f32(*input);
    *output = 7;
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nvvm_constant_half(output: *mut u16) {
    *output = F16::from_f32(1.0).to_bits();
}
