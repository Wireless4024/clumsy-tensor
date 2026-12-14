//! Real common packet consumers for CPU/NVPTX codegen and device verification.
#![no_std]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, asm_experimental_arch, repr_simd))]
#![cfg_attr(target_arch = "nvptx64", allow(internal_features))]
#![allow(unsafe_op_in_unsafe_fn)]
use clumsy_compute::memory::{
    Global,
    Memory,
    MemoryValue,
};
use clumsy_compute::{
    Cast,
    DenseBlock,
    F8E4M3FNx2,
    F16x2,
    Simd128,
};
#[cfg(not(any(target_arch = "nvptx64", target_arch = "amdgpu")))]
use clumsy_compute::{
    Simd256,
    Simd512,
};

#[inline(always)]
unsafe fn add_auto<V: DenseBlock<Element = f32> + MemoryValue + core::ops::Add<Output = V>>(
    a: *const u8,
    b: *const u8,
    out: *mut u8,
) {
    Global::from(out).store(Global::from(a).load::<V>() + Global::from(b).load::<V>());
}
macro_rules! entries {
    ($abi:literal,$vector:ident,$auto:ident,$aligned:ident,$copy:ident,$swap:ident,$convert:ident) => {
        #[unsafe(no_mangle)]
        pub unsafe extern $abi fn $auto(a:*const u8,b:*const u8,out:*mut u8) { add_auto::<$vector<f32>>(a,b,out); }
        #[unsafe(no_mangle)]
        pub unsafe extern $abi fn $aligned(a:*const u8,b:*const u8,out:*mut u8) {
            let a=$vector::load_aligned(&Global::from(a.cast::<f32>()));let b=$vector::load_aligned(&Global::from(b.cast::<f32>()));
            (a+b).store_aligned(&Global::from(out.cast::<f32>()));
        }
        #[unsafe(no_mangle)]
        pub unsafe extern $abi fn $copy(input:*const u8,out:*mut u8) {
            let p=$vector::load(&Global::from(input.cast::<F16x2>()));
            $vector::<F16x2>::from_buffer(p.into_buffer()).store(&Global::from(out.cast::<F16x2>()));
        }
        #[unsafe(no_mangle)]
        pub unsafe extern $abi fn $swap(input:*const u8,out:*mut u8) {
            $vector::load(&Global::from(input.cast::<F16x2>())).map(|p| {let [a,b]=p.lanes();F16x2::from_lanes([b,a])}).store(&Global::from(out.cast::<F16x2>()));
        }
        #[unsafe(no_mangle)]
        pub unsafe extern $abi fn $convert(input:*const u8,out:*mut u8) {
            $vector::load(&Global::from(input.cast::<F16x2>())).map(|p|p.conv::<F8E4M3FNx2>().conv::<F16x2>()).store(&Global::from(out.cast::<F16x2>()));
        }
    };
}
#[cfg(not(any(target_arch = "nvptx64", target_arch = "amdgpu")))]
mod cpu {
    use super::*;
    entries!(
        "C",
        Simd128,
        simd_auto128,
        simd_aligned128,
        simd_copy128,
        simd_swap128,
        simd_convert128
    );
    entries!(
        "C",
        Simd256,
        simd_auto256,
        simd_aligned256,
        simd_copy256,
        simd_swap256,
        simd_convert256
    );
    entries!(
        "C",
        Simd512,
        simd_auto512,
        simd_aligned512,
        simd_copy512,
        simd_swap512,
        simd_convert512
    );
    #[unsafe(no_mangle)]
    pub extern "C" fn simd_active_bytes() -> usize {
        clumsy_compute::ACTIVE_SIMD_BYTES
    }
}
#[cfg(target_arch = "nvptx64")]
mod gpu {
    use super::*;
    entries!(
        "ptx-kernel",
        Simd128,
        simd_auto128,
        simd_aligned128,
        simd_copy128,
        simd_swap128,
        simd_convert128
    );
    // Independent, transport-only control. This has no packet or byte-copy API;
    // it preserves the same operation and alignment with whole-value bitcasts.
    #[derive(Clone, Copy)]
    #[repr(simd)]
    struct BitcastControl([u64; 2]);
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn simd_convert128_bitcast(input: *const u8, out: *mut u8) {
        let raw = input.cast::<BitcastControl>().read();
        let mut values: [F16x2; 4] = core::mem::transmute(raw);
        for value in &mut values {
            *value = (*value).conv::<F8E4M3FNx2>().conv::<F16x2>();
        }
        out.cast::<BitcastControl>().write(core::mem::transmute(values));
    }
    #[inline(always)]
    fn index() -> usize {
        let b: u32;
        let t: u32;
        let n: u32;
        unsafe {
            core::arch::asm!("mov.u32 {b}, %ctaid.x; mov.u32 {t}, %tid.x; mov.u32 {n}, %ntid.x;",
            b=out(reg32)b,t=out(reg32)t,n=out(reg32)n,options(pure,nomem,nostack));
        }
        (b * n + t) as usize
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn simd_policy(out: *mut u32) {
        *out = clumsy_compute::ACTIVE_SIMD_BYTES as u32;
        *out.add(1) = clumsy_compute::memory::alignment::<Simd128<F16x2>>() as u32;
        *out.add(2) = Simd128::<F16x2>::VALUES as u32;
        *out.add(3) = Simd128::<F16x2>::LOGICAL_ELEMENTS as u32;
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn simd_packets(input: *const u8, out: *mut u8, count: u32) {
        let i = index();
        if i >= count as usize {
            return;
        }
        let p = Simd128::load(&Global::from(input.add(i * 16).cast::<F16x2>()));
        let result = Simd128::<F16x2>::from_buffer(p.into_buffer());
        let swap = p.map(|p| {
            let [a, b] = p.lanes();
            F16x2::from_lanes([b, a])
        });
        let narrow = p.map(|p| p.conv::<F8E4M3FNx2>().conv::<F16x2>());
        let f = p.reinterpret::<f32>();
        let d = p.reinterpret::<f64>();
        let dst = out.add(i * 80);
        result.store(&Global::from(dst.cast::<F16x2>()));
        swap.store(&Global::from(dst.add(16).cast::<F16x2>()));
        narrow.store(&Global::from(dst.add(32).cast::<F16x2>()));
        (f + f).store(&Global::from(dst.add(48).cast::<f32>()));
        (d + d).store(&Global::from(dst.add(64).cast::<f64>()));
    }
}
