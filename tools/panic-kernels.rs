//! Runtime qualification: link compute's real handler, never a duplicate handler.
//! Run each intentionally failing case in a fresh CUDA context/process.
#![no_std]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx))]
#![allow(unsafe_op_in_unsafe_fn)]
use core::fmt;

#[repr(C)]
pub struct Arguments {
    pub output: *mut u32,
    pub mode: u32,
    pub reserved: u32,
}

struct Long;
impl fmt::Display for Long {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for _ in 0..500 {
            f.write_str("0123456789")?;
        }
        Ok(())
    }
}
struct Unicode;
impl fmt::Display for Unicode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for _ in 0..100 {
            f.write_str("aé€💀")?;
        }
        Ok(())
    }
}
struct Broken;
impl fmt::Display for Broken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("partial")?;
        Err(fmt::Error)
    }
}
#[inline(never)]
#[track_caller]
fn tracked_failure() -> ! {
    clumsy_compute::kernel_panic("tracked helper panic");
}

#[clumsy_compute::kernel]
/// # Safety
/// output covers the launch's thread count. Only one block may write it.
/// All nonzero modes intentionally fail and invalidate their CUDA context.
pub unsafe fn panic_buffer_probe(args: Arguments) {
    let thread = clumsy_compute::execution::local_id_x();
    if args.mode == 11 {
        panic!("thread-local message thread={thread}");
    }
    if thread == 0 {
        let mode = args.mode;
        match mode {
            0 => {}
            1 => panic!("panic-probe dynamic value={mode}"),
            2 => {
                let a = [10, 20];
                args.output.write(a[mode as usize]);
            }
            3 => panic!("{Long}"),
            4 => clumsy_compute::kernel_panic("explicit helper panic"),
            5 => panic!("{Unicode}"),
            6 => panic!("floating value={}", mode as f64 * 0.25),
            7 => panic!("{Broken}"),
            8 => panic!("literal panic"),
            9 => panic!("before\0after"),
            _ => tracked_failure(),
        }
    }
    args.output.add(thread as usize).write(thread + 7);
}

#[clumsy_compute::kernel]
/// # Safety
/// output covers the launch's thread count. Only one block may write it.
pub unsafe fn no_panic_control(args: Arguments) {
    let thread = clumsy_compute::execution::local_id_x();
    args.output.add(thread as usize).write(thread + 7);
}

#[clumsy_compute::kernel]
/// # Safety
/// As above; nonzero mode intentionally panics from a cold branch.
pub unsafe fn conditional_panic_control(args: Arguments) {
    if args.mode != 0 {
        clumsy_compute::kernel_panic("conditional helper panic");
    }
    let thread = clumsy_compute::execution::local_id_x();
    args.output.add(thread as usize).write(thread + 7);
}
