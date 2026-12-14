//! Standalone compiler probe: no core, Clumsy, GPU, or driver dependency.
#![no_core]
#![feature(no_core, lang_items, abi_gpu_kernel)]
#![allow(internal_features)]

#[lang = "pointee_sized"]
pub trait PointeeSized {}
#[lang = "meta_sized"]
pub trait MetaSized: PointeeSized {}
#[lang = "sized"]
pub trait Sized: MetaSized {}

#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn clumsy_wave_probe() {}
