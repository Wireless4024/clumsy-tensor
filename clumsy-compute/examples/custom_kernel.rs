//! Dispatch a custom operation through its typed CPU kernel entry.

use clumsy_compute::{
    execution::{
        global_id_x,
        global_size_x,
    },
    memory::Memory,
};

#[repr(C)]
#[derive(clumsy_compute::KernelArg)]
struct AffineArgs {
    input: *const f32,
    output: *mut f32,
    count: usize,
    scale: f32,
    bias: f32,
}

#[clumsy_compute::kernel]
/// # Safety
/// Input and output cover count live, aligned f32 elements. Input is initialized;
/// output is writable and disjoint from input, with no conflicting accesses.
/// Invoke once on CPU. GPU workers require unit Y/Z grid and block dimensions
/// and identical arguments so the X grid-stride traversal writes each element once.
unsafe fn affine(args: AffineArgs) {
    for index in (global_id_x()..args.count()).step_by(global_size_x()) {
        let value = unsafe { args.input().get(index) };
        unsafe {
            args.output().set(index, value * args.scale() + args.bias());
        }
    }
}

fn main() {
    let input = [1.0f32, 2.0, 3.0, 4.0, 5.0];
    let mut output = [0.0f32; 5];
    let args = AffineArgs {
        input: input.as_ptr(),
        output: output.as_mut_ptr(),
        count: input.len(),
        scale: 2.0,
        bias: 1.0,
    };

    // SAFETY: These initialized, disjoint host arrays remain live throughout
    // the synchronous CPU call and cover every index described by the packet.
    unsafe {
        affine::TYPED.dispatch(args);
    }

    assert_eq!(output, [3.0, 5.0, 7.0, 9.0, 11.0]);
    println!("CUSTOM_KERNEL_PASS {output:?}");
}
