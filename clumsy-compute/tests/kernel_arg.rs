use clumsy_compute::{
    KernelArg,
    memory::{
        Global,
        Memory,
        NoAlias,
        ReadWrite,
    },
};

#[derive(KernelArg)]
struct Args<T, L> {
    input: Global<T>,
    output: Global<T, ReadWrite>,
    layout: L,
    len: u64,
}

#[repr(C)]
#[derive(KernelArg)]
struct NativeArgs<T> {
    input: *const T,
    output: *mut T,
}

#[derive(KernelArg)]
struct NoAliasArgs<T> {
    input: Global<T, NoAlias>,
    output: Global<T, ReadWrite>,
    len: u64,
}

#[test]
fn noalias_field_preserves_its_contract_in_the_generic_body() {
    fn input(args: &impl NoAliasArgsView<u32>) -> impl Memory<u32, Access = NoAlias> {
        args.input().read_only()
    }
    unsafe fn map(args: &impl NoAliasArgsView<u32>) {
        let first = input(args);
        let second = first;
        for index in 0..args.len() as usize {
            args.output().set(index, first.get(index) + second.get(index));
        }
    }
    let source = [1u32, 3, 9];
    let mut output = [99u32; 5];
    // Input reads overlap each other; output occupies distinct initialized storage.
    unsafe {
        map(&NoAliasArgs {
            input: Global::new_noalias(source.as_ptr()),
            output: Global::from(output.as_mut_ptr().add(1)),
            len: source.len() as u64,
        });
    }
    assert_eq!(output, [99, 2, 6, 18, 99]);
    assert_eq!(source, [1, 3, 9]);
}

#[test]
fn one_body_uses_generated_memory_permissions_and_value_fields() {
    unsafe fn map(args: &impl ArgsView<u32, u32>) {
        for index in 0..args.len() as usize {
            args.output().set(index, args.input().get(index) + args.layout());
        }
    }
    let source = [1, 3, 9];
    let mut output = [0u32; 3];
    unsafe {
        map(&Args {
            input: Global::from(&source),
            output: Global::from(&mut output),
            layout: 7,
            len: 3,
        });
    }
    assert_eq!(output, [8, 10, 16]);
    assert_eq!(source, [1, 3, 9]);
}

#[test]
fn native_pointer_fields_use_the_generated_memory_view() {
    unsafe fn map(args: &impl NativeArgsView<u32>) {
        args.output().set(1, args.input().get(1) + 7);
    }
    let source = [1u32, 3, 9];
    let mut output = [0u32; 3];
    let args = NativeArgs {
        input: source.as_ptr(),
        output: output.as_mut_ptr(),
    };
    unsafe {
        map(&args);
    }
    assert_eq!(output, [0, 10, 0]);
    assert_eq!(args.input(), source.as_ptr());
}

#[test]
fn pointer_pointees_need_not_be_copy() {
    let value = String::from("pointees are not argument values");
    let args = Args {
        input: Global::new(&raw const value),
        output: Global::new_mut(core::ptr::null_mut()),
        layout: 5u32,
        len: 0,
    };
    assert_eq!(args.input().as_ptr(), &raw const value);
    assert_eq!(args.layout(), 5);
    let native = NativeArgs {
        input: &raw const value,
        output: core::ptr::null_mut(),
    };
    assert_eq!(native.input(), &raw const value);
}
