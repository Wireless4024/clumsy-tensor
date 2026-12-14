//! Access transitions, pointer escape, packet inference and fallback API.
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::{
    Simd128,
    Simd256,
    Simd512,
    memory::{
        Completion,
        CpAsync,
        Global,
        Memory,
        MemoryCapabilities,
        MemoryInfo,
        NoAlias,
        ReadOnly,
        ReadWrite,
    },
};
use stack_memory::Buffer;

#[repr(C, align(64))]
struct Aligned<T>(T);

#[test]
fn global_handles_infer_packets_from_the_pointee() {
    let input = Aligned(core::array::from_fn::<_, 32, _>(|i| i as f32));
    let source = Global::from(&input.0);
    assert_eq!(unsafe { Simd128::load(&source) }.into_buffer(), [0.0, 1.0, 2.0, 3.0]);
    let next = source.offset_elements(1);
    assert_eq!(unsafe { Simd128::load(&next) }.into_buffer(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(unsafe { Simd256::load_aligned(&source) }.into_buffer(), input.0[..8]);
    assert_eq!(unsafe { Simd512::load_aligned(&source) }.into_buffer(), input.0[..16]);
    let mut output = Aligned([0.0f32; 32]);
    let target = Global::from(&mut output.0);
    unsafe {
        Simd512::load(&source).store(&target);
    }
    assert_eq!(output.0[..16], input.0[..16]);
    assert_eq!(next.as_ptr(), input.0.as_ptr().wrapping_add(1));
}

#[test]
fn slices_and_arrays_become_element_handles_with_their_permission() {
    let mut values = [1u32, 2, 3, 4];
    let elements: Global<u32, ReadWrite> = Global::from(&mut values);
    unsafe {
        elements.set(3, 9u32);
    }
    assert_eq!(unsafe { Global::from(&values[..]).get(1) }, 2);
    assert_eq!(unsafe { Global::from(&mut values[1..]).load::<u32>() }, 2);
    // One value, or the whole array as one element, is a raw pointer.
    let mut cell = 5u32;
    unsafe {
        Global::from(&raw mut cell).store(6u32);
    }
    assert_eq!(unsafe { Global::from(&raw const cell).load::<u32>() }, 6);
    assert_eq!(
        unsafe { Global::from(&raw const values).load::<[u32; 4]>() },
        [1, 2, 3, 9]
    );
}

#[test]
fn permission_changes_preserve_address_and_need_no_pointer_reconstruction() {
    let mut values = Aligned([0u32; 8]);
    let pointer = values.0.as_mut_ptr();
    let writable = Global::from(pointer).offset_elements(1);
    let readonly: Global<u32, ReadOnly> = writable.read_only();
    assert_eq!(readonly.as_ptr(), pointer.wrapping_add(1));
    // Storage originated from a writable allocation, not an immutable reference.
    let writable: Global<u32, ReadWrite> = unsafe { readonly.read_write() };
    assert_eq!(writable.as_mut_ptr(), pointer.wrapping_add(1));
    unsafe {
        writable.store(19u32);
    }
    let restored: Global<u32, ReadWrite> = unsafe { Global::from(pointer).read_only().read_write() };
    unsafe {
        restored.store(7u32);
    }
    assert_eq!(values.0[..2], [7, 19]);
}

#[test]
fn noalias_copies_and_derived_views_preserve_read_access() {
    let values = Aligned([1u32, 2, 3, 4]);
    // Every access below belongs to a read-only operation over unchanged storage.
    let source = unsafe { Global::<_, NoAlias>::new_noalias(values.0.as_ptr()) };
    let copy = source;
    let readonly: Global<u32, NoAlias> = Memory::read_only(copy);
    let shifted: Global<u32, NoAlias> = readonly.offset_elements(1);
    let bytes: Global<u8, NoAlias> = shifted.cast();
    let next: Global<u32, NoAlias> = unsafe { bytes.offset_bytes(size_of::<u32>()) }.cast();
    assert_eq!(unsafe { source.load::<[u32; 4]>() }, values.0);
    assert_eq!(unsafe { shifted.get(0) }, 2);
    assert_eq!(unsafe { next.load::<u32>() }, 3);
    assert_eq!(Memory::as_ptr(&copy), values.0.as_ptr());
    // Raw escape is permitted; it does not authorize a write during the operation.
    assert_eq!(copy.as_ptr().cast_mut().cast_const(), source.as_ptr());
    assert_eq!(size_of::<Global<u32, NoAlias>>(), size_of::<Global<u32>>());
    assert_eq!(align_of::<Global<u32, NoAlias>>(), align_of::<Global<u32>>());
}

#[test]
fn native_pointers_preserve_pointees_permissions_and_element_units() {
    let mut arrays = Aligned([[1u32, 2, 3, 4], [5, 6, 7, 8]]);
    let pointer = (&raw mut arrays.0).cast::<[u32; 4]>();
    let next = pointer.offset_elements(1);
    assert_eq!(Memory::as_mut_ptr(&next), pointer.wrapping_add(1));
    assert_eq!(next.element_layout(), core::alloc::Layout::new::<[u32; 4]>());
    assert_eq!(next.dtype(), None);
    assert!(next.capabilities().contains(MemoryCapabilities::RAW_POINTER));
    assert!(next.is_aligned_by(16));
    let readonly: *const [u32; 4] = next.read_only();
    assert_eq!(Memory::as_ptr(&readonly), pointer.wrapping_add(1).cast_const());
    assert_eq!(unsafe { readonly.load::<[u32; 4]>() }, [5, 6, 7, 8]);
    let writable: *mut [u32; 4] = unsafe { readonly.read_write() };
    unsafe {
        writable.store([9u32, 10, 11, 12]);
    }
    fn elements<M: Memory<[u32; 4]>>(memory: M) -> M::Rebind<u32> {
        memory.cast()
    }
    let scalar = elements(writable).offset_elements(2);
    assert_eq!(unsafe { scalar.load::<u32>() }, 11);
    assert_eq!(scalar.dtype(), Some(clumsy_compute::DType::U32));
    assert_eq!(
        Memory::as_ptr(&scalar.cast::<u8>().offset_elements(1)),
        scalar.cast::<u8>().wrapping_add(1).cast_const()
    );
    assert_eq!(arrays.0, [[1, 2, 3, 4], [9, 10, 11, 12]]);
}

#[test]
fn completion_is_available_without_alloc_or_native_async_support() {
    assert_eq!(size_of::<Completion>(), 0);
    unsafe {
        CpAsync::commit_raw();
        CpAsync::wait_group::<0>();
        CpAsync::wait_group::<7>();
        CpAsync::commit_group().wait();
        drop(CpAsync::commit_group());
        core::mem::forget(CpAsync::commit_group());
        CpAsync::wait_all();
    }
}

mod scratch {
    use super::*;

    #[test]
    fn scratch_access_transitions_share_payload_but_do_not_revoke_other_handles() {
        let mut storage = Buffer::<u32, 16>::new();
        let memory = storage.memory();
        let reader = memory.offset_elements(4).read_only();
        let pointer = reader.as_ptr();
        unsafe {
            memory.offset_elements(4).store([1u32, 2, 3, 4]);
        }
        assert_eq!(unsafe { reader.load::<[u32; 4]>() }, [1, 2, 3, 4]);
        let writer = unsafe { reader.read_write() };
        assert_eq!(writer.as_ptr(), pointer);
        unsafe {
            writer.store(29u32);
        }
        assert_eq!(unsafe { writer.read_only().load::<u32>() }, 29);
    }

    #[test]
    fn global_and_native_copies_block_and_preserve_exact_prefixes() {
        let input = Aligned(core::array::from_fn::<_, 64, _>(|i| i as u8));
        for bytes in [0, 4, 8, 12, 16, 32, 64] {
            for valid in 0..=bytes {
                let mut storage = Buffer::<u8, 64>::new();
                let target = storage.memory();
                let source = Global::from(if valid == 0 {
                    core::ptr::null()
                } else {
                    input.0.as_ptr()
                });
                unsafe {
                    source.cp_async_zfill(&target, bytes, valid);
                }
                for i in 0..bytes {
                    assert_eq!(unsafe { target.get(i) }, if i < valid { i as u8 } else { 0 });
                }
            }
        }
        let mut source = Aligned([17u32; 4]);
        let pointer = Global::from(&mut source.0);
        let mut storage = Buffer::<u32, 4>::new();
        let target = storage.memory();
        unsafe {
            pointer.cp_async(&target, 4);
        }
        assert_eq!(unsafe { Simd128::load(&target) }.into_buffer(), [17; 4]);
        let pointer = source.0.as_mut_ptr();
        unsafe {
            pointer.cp_async(&target, 4);
        }
        assert_eq!(unsafe { Simd128::load(&target) }.into_buffer(), [17; 4]);
        let native_target = target.as_mut_ptr();
        unsafe {
            pointer.read_only().cp_async_zfill(&native_target, 4, 2);
        }
        assert_eq!(unsafe { Simd128::load(&target) }.into_buffer(), [17, 17, 0, 0]);
        unsafe {
            core::ptr::null::<u32>().cp_async_zfill(&native_target, 4, 0);
            core::ptr::null::<u32>().cp_async(&core::ptr::null_mut::<u32>(), 0);
        }
        assert_eq!(unsafe { Simd128::load(&target) }.into_buffer(), [0; 4]);
    }
}
