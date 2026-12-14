//! Native read markers consumed after inlining, inside the executing function.
use super::MemoryValue;
use core::mem::{
    MaybeUninit,
    align_of,
    size_of,
};

unsafe extern "C" {
    fn __clumsy_noalias_load_requires_plugin(output: *mut u8, source: *const u8, bytes: usize, alignment: usize);
}

/// The marker describes only the physical bytes read by this transfer. Its
/// unresolved symbol makes a missing native lowering an explicit build error.
#[inline(always)]
pub(super) unsafe fn load<V: MemoryValue, const ALIGNED: bool>(source: *const u8) -> V {
    super::width::<V>();
    let alignment = const {
        if !ALIGNED {
            1
        } else if cfg!(clumsy_cuda) {
            super::alignment::<V>()
        } else {
            align_of::<V>()
        }
    };
    let mut output = MaybeUninit::<V>::uninit();
    unsafe {
        __clumsy_noalias_load_requires_plugin(output.as_mut_ptr().cast(), source, size_of::<V>(), alignment);
        output.assume_init()
    }
}
