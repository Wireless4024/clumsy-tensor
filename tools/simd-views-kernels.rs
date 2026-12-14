//! Production indexed body/tail consumers; direct-pointer controls remain independent.
#![no_std]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx, asm_experimental_arch))]
#![allow(unsafe_op_in_unsafe_fn)]
use clumsy_compute::{
    F16x2,
    Simd128,
    memory::{
        Global,
        Memory,
    },
};
type Packet = Simd128<F16x2>;
#[cfg(target_arch = "nvptx64")]
mod gpu {
    use super::*;
    #[inline(always)]
    fn lane() -> usize {
        let v: u32;
        unsafe {
            core::arch::asm!("mov.u32 {v}, %tid.x;",v=out(reg32)v,options(pure,nomem,nostack));
        }
        v as usize
    }
    #[inline(always)]
    fn block() -> usize {
        let v: u32;
        unsafe {
            core::arch::asm!("mov.u32 {v}, %ctaid.x;",v=out(reg32)v,options(pure,nomem,nostack));
        }
        v as usize
    }
    #[inline(always)]
    unsafe fn barrier() {
        core::arch::asm!("bar.sync 0;", options(nostack));
    }
    #[inline(always)]
    unsafe fn global<const VIEW: bool>(input: *const F16x2, out: *mut F16x2, len: u32) {
        let t = lane();
        let b = block();
        let len = len as usize;
        let memory = Global::from(input);
        if VIEW {
            let (body, tail) = Packet::split_simd::<true>(&memory, len);
            let start = (b * 32).min(body.len());
            let end = (start + 32).min(body.len());
            let job = body.subslice(start..end);
            if t < job.len() {
                job.load(t).store(&Global::from(out).offset_elements((start + t) * 4));
            }
            if b == 0 && t == 0 {
                for i in 0..tail.len() {
                    Global::from(out)
                        .set(body.len() * 4 + i, tail.load(i));
                }
            }
        } else {
            let count = len / 4;
            let start = (b * 32).min(count);
            let end = (start + 32).min(count);
            if t < end - start {
                let v = input.add((start + t) * 4).cast::<Packet>().read();
                out.add((start + t) * 4).cast::<Packet>().write(v);
            }
            if b == 0 && t == 0 {
                for i in 0..len - count * 4 {
                    out.add(count * 4 + i).write(input.add(count * 4 + i).read());
                }
            }
        }
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn global_direct(a: *const F16x2, b: *mut F16x2, n: u32) {
        global::<false>(a, b, n)
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn global_view(a: *const F16x2, b: *mut F16x2, n: u32) {
        global::<true>(a, b, n)
    }
    #[inline(always)]
    unsafe fn shared<const VIEW: bool>(input: *const F16x2, out: *mut F16x2) {
        let t = lane();
        let peer = (t + 1) & 127;
        clumsy_compute::shared_memory!(scratch:[F16x2;512]);
        for phase in 0..2 {
            let value = input.add(phase * 512 + t * 4).cast::<Packet>().read();
            scratch.offset_elements(t * 4).store(value);
            barrier();
            let result: Packet = if VIEW {
                let (body, _) = Packet::split_simd::<true>(&scratch, 512);
                // Non-consuming arbitrary peer access, with no address-space erasure.
                body.load(peer)
            } else {
                scratch.offset_elements(peer * 4).load()
            };
            out.add(phase * 512 + t * 4).cast::<Packet>().write(result);
            barrier();
        }
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn shared_direct(a: *const F16x2, b: *mut F16x2) {
        shared::<false>(a, b)
    }
    #[unsafe(no_mangle)]
    pub unsafe extern "ptx-kernel" fn shared_view(a: *const F16x2, b: *mut F16x2) {
        shared::<true>(a, b)
    }
}
#[cfg(not(any(target_arch = "nvptx64", target_arch = "amdgpu")))]
mod cpu {
    use super::*;
    use clumsy_compute::{
        Simd256,
        Simd512,
    };
    macro_rules! pair {
        ($p:ident,$d:ident,$v:ident) => {
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $d(input: *const f32, out: *mut f32, index: usize) {
                let v = input
                    .add(index * $p::<f32>::VALUES)
                    .cast::<$p<f32>>()
                    .read_unaligned();
                out.cast::<$p<f32>>().write_unaligned(v);
            }
            #[unsafe(no_mangle)]
            pub unsafe extern "C" fn $v(input: *const f32, out: *mut f32, index: usize) {
                let m = Global::from(input);
                let (body, _) = $p::split_simd::<false>(&m, 1024);
                body.load_unchecked(index).store(&Global::from(out));
            }
        };
    }
    pair!(Simd128, direct128, view128);
    pair!(Simd256, direct256, view256);
    pair!(Simd512, direct512, view512);
}
