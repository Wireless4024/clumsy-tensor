//! Exact bytes, uniform scalar alignment, and cross-type backing reuse.
use clumsy_tensor::{
    CpuAllocation,
    DeviceRef,
    DynLayout,
    Result,
    Tensor,
    TensorPool,
};

#[test]
fn eighteen_f32_and_nine_f64_reuse_the_same_exact_block() -> Result<()> {
    let pool = TensorPool::new(4096);
    let mut first = pool.acquire(72, DeviceRef::Cpu)?;
    let pointer = first.cpu_mut()?.as_mut_ptr();
    assert_eq!(first.num_bytes(), 72);
    assert_eq!(first.cpu_mut()?.layout().align(), 16);
    unsafe {
        for i in 0..18 {
            pointer.cast::<f32>().add(i).write(i as f32);
        }
    }
    let a = Tensor::from_storage(
        unsafe { first.into_storage::<f32>()? },
        DynLayout::contiguous(&[3, 6])?,
        0,
    )?;
    assert_eq!(a.as_slice::<f32>()?[17], 17.);
    drop(a);
    let mut second = pool.acquire(72, DeviceRef::Cpu)?;
    assert_eq!(second.cpu_mut()?.as_mut_ptr(), pointer);
    unsafe {
        for i in 0..9 {
            pointer.cast::<f64>().add(i).write((100 + i) as f64);
        }
    }
    let b = Tensor::from_storage(
        unsafe { second.into_storage::<f64>()? },
        DynLayout::contiguous(&[9])?,
        0,
    )?;
    assert_eq!(
        b.as_slice::<f64>()?,
        [100., 101., 102., 103., 104., 105., 106., 107., 108.]
    );
    drop(b);
    assert_eq!(pool.stats().misses, 1);
    assert_eq!(pool.stats().hits, 1);
    assert_eq!(pool.stats().cached_bytes, 72);
    Ok(())
}

#[test]
fn exact_odd_sizes_are_not_rounded_to_alignment_or_another_size_bin() -> Result<()> {
    let pool = TensorPool::new(4096);
    for bytes in [1usize, 3, 7, 8, 17, 63, 64, 65, 68, 71, 72, 73, 127] {
        let mut block = pool.acquire(bytes, DeviceRef::Cpu)?;
        let pointer = block.cpu_mut()?.as_mut_ptr();
        assert_eq!(block.num_bytes(), bytes);
        assert_eq!(block.cpu_mut()?.layout().size(), bytes);
        assert!(pointer.addr().is_multiple_of(16));
        unsafe {
            pointer.write_bytes(0xa5, bytes);
        }
        let storage = unsafe { block.into_storage::<u8>()? };
        assert_eq!(storage.len(), bytes);
        assert_eq!(storage.num_bytes(), bytes);
        let tensor = Tensor::from_storage(storage, DynLayout::contiguous(&[bytes])?, 0)?;
        assert!(tensor.as_slice::<u8>()?.iter().all(|&x| x == 0xa5));
        drop(tensor);
        assert_eq!(pool.acquire(bytes, DeviceRef::Cpu)?.cpu_mut()?.as_mut_ptr(), pointer);
    }
    let mut bad = pool.acquire(68, DeviceRef::Cpu)?;
    unsafe {
        bad.cpu_mut()?.as_mut_ptr().write_bytes(0, 68);
    }
    assert!(
        unsafe { bad.into_storage::<f64>() }.is_err(),
        "whole-element divisibility remains required"
    );
    Ok(())
}

#[test]
fn imported_box_keeps_its_allocation_layout_and_live_owner() -> Result<()> {
    let pool = TensorPool::new(4096);
    let original = CpuAllocation::from_boxed_slice(vec![10u8; 80].into_boxed_slice());
    let layout = original.layout();
    let pointer = original.as_ptr();
    let eligible = pointer.addr().is_multiple_of(16);
    let mut lease = pool.adopt_cpu(original);
    assert_eq!(lease.num_bytes(), 80);
    assert_eq!(lease.cpu_mut()?.layout(), layout);
    assert_eq!(lease.cpu_mut()?.as_ptr(), pointer);
    let t = Tensor::from_storage(unsafe { lease.into_storage::<u8>()? }, DynLayout::contiguous(&[80])?, 0)?;
    assert_eq!(t.as_slice::<u8>()?, [10u8; 80]);
    assert_eq!(pool.stats().cached_blocks, 0);
    drop(t);
    assert_eq!(pool.stats().cached_blocks, usize::from(eligible));
    if eligible {
        let mut again = pool.acquire(80, DeviceRef::Cpu)?;
        assert_eq!(again.cpu_mut()?.as_ptr(), pointer);
        assert_eq!(again.cpu_mut()?.layout(), layout);
        assert!(again.alignment() >= 16);
        unsafe {
            again.cpu_mut()?.as_mut_ptr().cast::<f64>().write_bytes(0, 10);
        }
        let t = Tensor::from_storage(
            unsafe { again.into_storage::<f64>()? },
            DynLayout::contiguous(&[10])?,
            0,
        )?;
        assert_eq!(t.as_slice::<f64>()?, [0f64; 10]);
    }
    Ok(())
}

#[test]
fn every_native_scalar_fits_the_uniform_alignment_contract() {
    use clumsy_tensor::*;
    macro_rules! check {($($t:ty),+)=>{{
        $(const {assert!(align_of::<$t>()<=16);})+
    }}}
    check!(
        u8, i8, u16, i16, u32, i32, u64, i64, f32, f64, F16, BF16, F8E4M3FN, F8E5M2, F8E8M0FNU, F4E2M1FN
    );
}
