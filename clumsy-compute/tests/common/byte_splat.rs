//! Runtime byte inputs exercise the production packet constructor on every backend.
use clumsy_compute::{
    Simd128,
    execution::{
        global_id_x,
        global_size_x,
    },
    memory::Global,
};

#[inline(always)]
pub unsafe fn run(input: *const u8, out: *mut u8, count: u32) {
    for i in (global_id_x()..count as usize).step_by(global_size_x()) {
        unsafe {
            Simd128::<u8>::splat_bits(input.add(i).read()).store(&Global::from(out.add(i * 16)));
        }
    }
}
