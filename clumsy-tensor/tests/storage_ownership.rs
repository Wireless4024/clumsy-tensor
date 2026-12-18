//! Verify the allocator contract, not just numerical contents after erasure.
use clumsy_tensor::operation::creation::from_slice_aligned;
use clumsy_tensor::{
    CpuAllocation,
    Device,
    DeviceRef,
    Storage,
    Tensor,
    TensorError,
};
use core::num::NonZeroU32;
use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
};

struct Tracking;
thread_local! {
    static WATCH: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static POINTER: Cell<usize> = const { Cell::new(0) };
    static FREED: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}
unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if WATCH
            .try_with(|v| v.get() == Some((layout.size(), layout.align())))
            .unwrap_or(false)
        {
            let _ = POINTER.try_with(|v| v.set(pointer.addr()));
        }
        pointer
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        if POINTER.try_with(|v| v.get() == pointer.addr()).unwrap_or(false) {
            let _ = FREED.try_with(|v| v.set(Some((layout.size(), layout.align()))));
        }
        unsafe {
            System.dealloc(pointer, layout);
        }
    }
}
#[global_allocator]
static ALLOCATOR: Tracking = Tracking;

fn watch(pointer: usize) {
    WATCH.with(|v| v.set(None));
    POINTER.with(|v| v.set(pointer));
    FREED.with(|v| v.set(None));
}
fn freed() -> Option<(usize, usize)> {
    FREED.with(Cell::get)
}

#[test]
fn public_cpu_allocation_supports_external_initialization_without_extra_extent() {
    let mut allocation = CpuAllocation::new(68, 64).unwrap();
    assert_eq!((allocation.layout().size(), allocation.layout().align()), (68, 64));
    assert_eq!(allocation.num_bytes(), 68);
    let pointer = allocation.as_mut_ptr();
    assert_eq!(pointer.addr() % 64, 0);
    unsafe {
        for i in 0..17 {
            pointer.cast::<f32>().add(i).write(i as f32);
        }
        assert_eq!(
            allocation.slice::<f32>(),
            &(0..17).map(|i| i as f32).collect::<Vec<_>>()
        );
    }
    watch(pointer.addr());
    drop(allocation);
    assert_eq!(freed(), Some((68, 64)));
    watch(0);
    let copy = CpuAllocation::copy(&[3, 5, 7], 32).unwrap();
    assert_eq!(copy.num_bytes(), 3);
    assert_eq!(unsafe { copy.slice::<u8>() }, &[3, 5, 7]);
}

#[test]
fn adopted_box_frees_its_original_layout_after_last_view() {
    let values: Box<[f32]> = Box::new([1., 2., 3.]);
    let pointer = values.as_ptr();
    let tensor = Tensor::from_boxed_slice(values, &[3]).unwrap();
    assert_eq!(tensor.storage().num_bytes(), 12);
    assert_eq!(tensor.storage().alignment(), align_of::<f32>());
    assert_eq!(tensor.as_slice::<f32>().unwrap().as_ptr(), pointer);
    let view = tensor.reshape(&[1, 3]).unwrap();
    watch(pointer.addr());
    drop(tensor);
    assert_eq!(freed(), None);
    assert_eq!(view.as_slice::<f32>().unwrap(), &[1., 2., 3.]);
    drop(view);
    assert_eq!(freed(), Some((12, align_of::<f32>())));
    watch(0);
}

#[test]
fn reinterpreted_box_retains_the_original_deallocation_layout() {
    let values: Box<[f32]> = Box::new([1., 2., 3., 4.]);
    let pointer = values.as_ptr();
    let tensor = Tensor::from_boxed_slice(values, &[4]).unwrap();
    let view = tensor
        .reinterpret(clumsy_tensor::DType::FloatExpansion32 {
            limbs: NonZeroU32::new(4).unwrap(),
        })
        .unwrap()
        .reinterpret(clumsy_tensor::DType::U8)
        .unwrap();
    assert_eq!(view.as_slice::<u8>().unwrap().as_ptr(), pointer.cast::<u8>());
    watch(pointer.addr());
    drop(tensor);
    assert_eq!(freed(), None);
    assert_eq!(view.storage().alignment(), align_of::<f32>());
    drop(view);
    assert_eq!(freed(), Some((16, align_of::<f32>())));
    watch(0);
}

#[clumsy_compute_macros::test]
async fn alignment_does_not_add_capacity_or_padding_elements() {
    for alignment in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
        for n in [0, 1, 3, 17, 68, 513] {
            let input = vec![37u8; n];
            let tensor = from_slice_aligned(&input, &[n], alignment).unwrap();
            assert_eq!(tensor.storage().num_bytes(), n);
            assert_eq!(tensor.storage().len(), n);
            assert_eq!(tensor.storage().alignment(), alignment);
            let pointer = tensor.as_slice::<u8>().unwrap().as_ptr().addr();
            assert_eq!(pointer % alignment, 0);
            assert_eq!(tensor.as_slice::<u8>().unwrap(), input);
            watch(pointer);
            drop(tensor);
            assert_eq!(freed(), (n != 0).then_some((n, alignment)));
            watch(0);
        }
    }
    let tensor = from_slice_aligned(&[2f32; 17], &[17], 64).unwrap();
    assert_eq!((tensor.storage().num_bytes(), tensor.storage().alignment()), (68, 64));
    let result = tensor.add(&tensor).await.unwrap();
    assert_eq!((result.storage().num_bytes(), result.storage().alignment()), (68, 64));
    assert_eq!(result.as_slice::<f32>().unwrap(), &[4.; 17]);
}

#[test]
fn failed_mapper_frees_unpublished_exact_allocation() {
    struct Fails(Cell<usize>);
    impl clumsy_compute::ops::BinaryOp<f32> for Fails {
        type Output = f32;
        fn scalar(&self, a: f32, b: f32) -> f32 {
            let index = self.0.get();
            self.0.set(index + 1);
            if index == 16 {
                panic!("intentional mapping failure after a full packet")
            }
            a + b
        }
    }
    let tensor = Tensor::from_slice(&[3f32; 17], &[17]).unwrap();
    let op = Fails(Cell::new(0));
    watch(0);
    WATCH.with(|v| v.set(Some((68, 64))));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        clumsy_runtime::block_on(tensor.map_binary(&tensor, &op))
    }));
    WATCH.with(|v| v.set(None));
    assert!(result.is_err());
    assert_eq!(op.0.get(), 17);
    assert_eq!(freed(), Some((68, 64)));
    watch(0);
    assert_eq!(tensor.as_slice::<f32>().unwrap(), &[3.; 17]);
}

#[clumsy_compute_macros::test]
async fn slice_validation_and_same_device_transfer_keep_invariants() {
    let values = [1u32, 2, 3];
    for alignment in [0, 3, 6] {
        let error = from_slice_aligned(&values, &[3], alignment).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<TensorError>(),
            Some(TensorError::AllocationLayout { .. })
        ));
    }
    assert!(Tensor::from_slice(&values, &[4]).is_err());
    let error = from_slice_aligned(&values, &[2], 128).unwrap_err();
    assert_eq!(
        error.downcast_ref::<TensorError>(),
        Some(&TensorError::ElementCount { expected: 2, actual: 3 })
    );
    let storage = Storage::from_slice_aligned(&values, 1).unwrap();
    assert_eq!(storage.alignment(), align_of::<u32>());
    let tensor = Tensor::from_slice_on(&values, &[3], &Device::Cpu).await.unwrap();
    let same = tensor.to_device(&Device::Cpu).await.unwrap();
    assert!(same.shares_storage(&tensor));
    assert_eq!(tensor.device(), DeviceRef::Cpu);
    assert_eq!(tensor.storage().device(), tensor.device());
    assert!(tensor.device().same_device(&Device::Cpu.as_ref()));
    let borrowed = tensor.device();
    assert_eq!(borrowed.to_owned(), Device::Cpu);
    assert_eq!(borrowed.to_owned(), Device::Cpu);
    assert_eq!(borrowed, tensor.device());
    tensor.device().synchronize().await.unwrap();
    assert_eq!(values, [1, 2, 3]);
}
