//! Compile/use the public attribute from a separate crate with no std prelude.
#![no_std]
use clumsy_compute::{
    Entry,
    Kernel,
    TypedKernel,
};

#[repr(C)]
struct Arguments {
    input: *const u32,
    output: *mut u32,
    count: usize,
}

#[clumsy_compute::kernel(entry = ())]
/// # Safety
/// Inputs/outputs cover count initialized/readable and writable U32 slots,
/// respectively, without overlap or conflicting accesses.
unsafe fn compute_attribute_copy(args: Arguments) {
    for i in 0..args.count {
        args.output.add(i).write(args.input.add(i).read());
    }
}

// Disabled exports must not leave a descriptor referring to a missing function.
#[clumsy_compute::kernel]
#[cfg(any())]
unsafe fn compute_attribute_disabled(_: MissingType) {}

#[clumsy_compute::kernel(entry = MissingRole, launch = missing_policy, work = MissingWork)]
#[cfg(any())]
unsafe fn compute_attribute_disabled_policy(_: MissingType) {}

#[clumsy_compute::kernel(entry = MissingRole)]
#[cfg_attr(all(), cfg(any()))]
unsafe fn compute_attribute_disabled_role(_: MissingType) {}

enum Add {}
struct Prepared;

#[clumsy_compute::kernel(plan)]
fn add_plan(
    _: &Arguments,
    _: &Prepared,
    _: &clumsy_compute::launch::LaunchContext<'_>,
) -> clumsy_compute::launch::PlanResult {
    Ok(clumsy_compute::launch::LaunchDecision::Skip)
}

#[clumsy_compute::kernel(entry = Add, launch = add_plan, work = Prepared)]
/// # Safety
/// Inputs and initialized outputs cover count U32 slots without overlap or
/// conflicting accesses. Each sum must fit U32.
unsafe fn compute_attribute_add(args: Arguments) {
    for i in 0..args.count {
        let output = args.output.add(i);
        output.write(output.read() + args.input.add(i).read());
    }
}

static TABLE: [Kernel; 1] = [compute_attribute_copy::KERNEL];

#[test]
fn bare_descriptor_is_shared_code_without_argument_ownership() {
    fn traits<T: Send + Sync + Copy>() {}
    traits::<Kernel>();
    traits::<unsafe extern "C" fn()>();
    let descriptor = core::hint::black_box(TABLE[0]);
    assert_eq!(descriptor.name(), "compute_attribute_copy");
    if size_of::<usize>() == 8 {
        assert_eq!(size_of::<Kernel>(), 24);
    }
    let input = [1u32, 2, 3, 4];
    let mut output = [99u32; 6];
    let entry: unsafe extern "C" fn(Arguments) = unsafe { core::mem::transmute(descriptor.cpu()) };
    unsafe {
        entry(Arguments {
            input: input.as_ptr(),
            output: output.as_mut_ptr().add(1),
            count: 4,
        });
    }
    assert_eq!(output, [99, 1, 2, 3, 4, 99]);
}

#[test]
fn generated_cpu_function_has_the_declared_aggregate_abi() {
    let direct: unsafe extern "C" fn(Arguments) = compute_attribute_copy;
    unsafe {
        direct(Arguments {
            input: core::ptr::null(),
            output: core::ptr::null_mut(),
            count: 0,
        });
    }
}

#[test]
fn typed_descriptor_without_policy_can_still_dispatch_on_cpu() {
    let input = [5u32];
    let mut output = [0u32];
    let args = Arguments {
        input: input.as_ptr(),
        output: output.as_mut_ptr(),
        count: 1,
    };
    assert_eq!(compute_attribute_copy::TYPED.parameter_size(), size_of::<Arguments>());
    unsafe {
        compute_attribute_copy::TYPED.dispatch(args);
    }
    assert_eq!(output, input);
}

#[test]
fn packet_entry_preserves_roles_and_prepared_work_types() {
    let copy = <Arguments as Entry>::KERNEL;
    let add: TypedKernel<Arguments, Prepared> = <Arguments as Entry<Add, Prepared>>::KERNEL;
    assert_eq!(copy.name(), "compute_attribute_copy");
    assert_eq!(add.name(), "compute_attribute_add");
    assert_eq!(copy.parameter_size(), add.parameter_size());
    let input = [2u32, 3];
    let mut output = [99u32; 4];
    let output_pointer = output.as_mut_ptr().wrapping_add(1);
    let args = || Arguments {
        input: input.as_ptr(),
        output: output_pointer,
        count: 2,
    };
    // SAFETY: both packets use disjoint live arrays and write only the two
    // initialized interior slots. All additions fit U32.
    unsafe {
        copy.dispatch(args());
        add.dispatch(args());
    }
    assert_eq!(output, [99, 4, 6, 99]);
}
