//! Count uncached host allocations on this thread, not CUDA/driver activity.
//! Enabled-cache allocation contracts are tested separately in header_cache.rs.
use clumsy_tensor::{
    DynLayout,
    Storage,
    Tensor,
    TensorError,
};
use std::alloc::{
    GlobalAlloc,
    Layout,
    System,
};
use std::cell::Cell;

struct CountAlloc;
thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}
fn note() {
    if ACTIVE.try_with(|active| active.get()).unwrap_or(false) {
        let _ = COUNT.try_with(|n| n.set(n.get() + 1));
    }
}
unsafe impl GlobalAlloc for CountAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}
#[global_allocator]
static ALLOCATOR: CountAlloc = CountAlloc;

struct Uncached;
impl Drop for Uncached {
    fn drop(&mut self) {
        clumsy_tensor::cache::set_enabled(true);
    }
}
fn uncached() -> Uncached {
    clumsy_tensor::cache::set_enabled(false);
    Uncached
}

async fn measured<T>(f: impl AsyncFnOnce() -> T) -> (T, usize) {
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            ACTIVE.with(|v| v.set(false));
        }
    }
    COUNT.with(|n| n.set(0));
    ACTIVE.with(|v| v.set(true));
    let stop = Stop;
    let output = f().await;
    drop(stop);
    (output, COUNT.with(|n| n.get()))
}

#[clumsy_compute_macros::test]
async fn inline_metadata_and_tensor_clones_have_no_hidden_allocations() {
    let _cache = uncached();
    const INLINE_RANK: usize = DynLayout::INLINE_RANK;
    let mut shape = [1; INLINE_RANK];
    for (dim, size) in shape.iter_mut().rev().zip([3, 2]) {
        *dim = size;
    }
    let axes: Vec<_> = (0..INLINE_RANK).rev().collect();
    let (layout, n) = measured(async || DynLayout::contiguous(&shape).unwrap()).await;
    assert_eq!(n, 0);
    let (_, n) = measured(async || std::hint::black_box(layout.clone().permute(&axes).unwrap())).await;
    assert_eq!(n, 0);
    let values = vec![1.0f32; layout.numel()];
    assert_eq!(values.len(), values.capacity());
    let (tensor, construction) = measured(async || Tensor::from_vec(values, &shape).unwrap()).await;
    assert_eq!(
        construction, 2,
        "one storage owner and one tensor header; no backward allocation"
    );
    let (clone, n) = measured(async || tensor.clone()).await;
    assert_eq!(n, 0);
    let (view, views) = measured(async || tensor.permute(&axes).unwrap()).await;
    assert_eq!(views, 1, "new header only; no numerical or metadata allocation");
    let (_, n) = measured(async || tensor.broadcast_as(&shape).unwrap()).await;
    assert_eq!(n, 1, "broadcast only allocates a header");
    if INLINE_RANK > 0 {
        let (_, n) = measured(async || tensor.narrow(0, 0, 1).unwrap()).await;
        assert_eq!(n, 1, "narrow only allocates a header");
    }
    if INLINE_RANK > 1 {
        let (_, n) = measured(async || tensor.transpose(0, 1).unwrap()).await;
        assert_eq!(n, 1, "transpose only allocates a header");
    }
    let (_, n) = measured(async || std::hint::black_box(tensor.as_slice::<f32>().unwrap())).await;
    assert_eq!(n, 0);
    assert!(clone.shares_storage(&view));
    let (large, n) = measured(async || DynLayout::contiguous(&[1; INLINE_RANK + 1]).unwrap()).await;
    assert_eq!(n, 1);
    assert!(!large.is_inline());
    let wide = Tensor::from_slice(&[1f32], &[1; INLINE_RANK + 1]).unwrap();
    assert_eq!(wide.narrow(INLINE_RANK, 0, 1).unwrap().layout(), &large);
    println!(
        "HOST_ALLOCATIONS inline_layout=0 clone=0 small_view={views} from_exact_vec={construction} indirect_layout=1"
    );
}

#[clumsy_compute_macros::test]
async fn boxed_storage_moves_without_reallocation_and_invalid_shapes_fail_before_conversion() {
    let _cache = uncached();
    let values: Box<[u32]> = Box::new([1, 2, 3, 4]);
    let pointer = values.as_ptr();
    let (tensor, n) = measured(async || Tensor::from_boxed_slice(values, &[2, 2]).unwrap()).await;
    assert_eq!(n, 2, "only the storage owner and tensor header are allocated");
    assert_eq!(tensor.as_slice::<u32>().unwrap().as_ptr(), pointer);

    let values: Box<[u32]> = Box::new([5, 6, 7, 8]);
    let pointer = values.as_ptr();
    let (storage, n) = measured(async || Storage::from_boxed_slice(values)).await;
    assert_eq!(n, 0, "enum wrapping does not allocate");
    let layout = DynLayout::contiguous(&[4]).unwrap();
    let (tensor, n) = measured(async || Tensor::from_storage(storage, layout, 0).unwrap()).await;
    assert_eq!(n, 2);
    assert_eq!(tensor.as_slice::<u32>().unwrap().as_ptr(), pointer);

    let mut spare = Vec::with_capacity(128);
    spare.extend_from_slice(&[1u32, 2]);
    let (invalid, n) = measured(async || Tensor::from_vec(spare, &[3])).await;
    assert!(n >= 1, "anyhow owns the error; enabled backtraces can allocate further");
    assert!(matches!(
        invalid.unwrap_err().downcast::<TensorError>().unwrap(),
        TensorError::ElementCount { expected: 3, actual: 2 }
    ));
    println!("BOXED_STORAGE_ALLOCATIONS from_box=2 enum_wrap=0 from_storage=2 invalid_shape_error={n}");
}

#[clumsy_compute_macros::test]
async fn three_fp4_scalars_keep_three_bytes_without_conversion_allocation() {
    let _cache = uncached();
    use clumsy_tensor::F4E2M1FN;
    let values: Box<[F4E2M1FN]> = Box::new([F4E2M1FN::ONE; 3]);
    let pointer = values.as_ptr();
    let (tensor, allocations) = measured(async || Tensor::from_boxed_slice(values, &[3]).unwrap()).await;
    assert_eq!(
        allocations, 2,
        "only header/storage owners, not packed or unpacked data"
    );
    assert_eq!(tensor.storage().num_bytes(), 3);
    assert_eq!(tensor.as_slice::<F4E2M1FN>().unwrap().as_ptr(), pointer);
}

#[clumsy_compute_macros::test]
async fn add_allocates_only_result_and_owners_for_inline_shapes() {
    let _cache = uncached();
    let a = Tensor::from_vec(vec![1.0f32; 12], &[3, 4]).unwrap();
    let row = Tensor::from_vec(vec![2.0f32; 4], &[4]).unwrap();
    for b in [&a, &row] {
        let (out, count) = measured(async || a.add(b).await.unwrap()).await;
        assert_eq!(count, 3, "one result buffer, one storage owner, one tensor header");
        assert_eq!(out.numel(), 12);
    }
    let invalid = Tensor::from_vec(vec![1.0f32; 5], &[5]).unwrap();
    let (result, count) = measured(async || a.add(&invalid).await).await;
    assert!(result.is_err());
    assert!(count >= 2, "owned error plus operation context");
}

#[clumsy_compute_macros::test]
async fn generic_dispatch_keeps_success_allocations_and_structured_errors() {
    let _cache = uncached();
    use clumsy_compute::ops::{
        BinaryOp,
        BitXor,
    };
    struct Wide;
    impl BinaryOp<u32> for Wide {
        type Output = u64;
        fn scalar(&self, a: u32, b: u32) -> u64 {
            u64::from(a) + u64::from(b)
        }
    }
    let a = Tensor::from_vec(vec![2u32; 12], &[3, 4]).unwrap();
    let b = Tensor::from_vec(vec![3u32; 4], &[4]).unwrap();
    let (out, count) = measured(async || a.map_binary(&b, &Wide).await.unwrap()).await;
    assert_eq!(count, 3, "result buffer and existing two owners only");
    assert_eq!(out.as_slice::<u64>().unwrap(), &[5; 12]);
    let f = Tensor::from_vec(vec![2f32; 12], &[3, 4]).unwrap();
    let (unsupported, count) = measured(async || f.map_binary(&f, &BitXor).await).await;
    assert!(matches!(
        unsupported.unwrap_err().downcast::<TensorError>().unwrap(),
        TensorError::UnsupportedOperation { .. }
    ));
    assert!(count >= 2);
    let (mismatch, count) = measured(async || a.map_binary(&f, &Wide).await).await;
    assert!(matches!(
        mismatch.unwrap_err().downcast::<TensorError>().unwrap(),
        TensorError::DType { .. }
    ));
    assert!(count >= 2);
}

#[clumsy_compute_macros::test]
async fn kernel_descriptor_selection_and_invocation_allocate_nothing() {
    let _cache = uncached();
    use clumsy_compute::ops::Add;
    use clumsy_kernels::binary::arguments::BinaryArgs;
    let a = [1.0f32; 19];
    let b = [2.0f32; 19];
    let mut output = [0.0f32; 19];
    let args = BinaryArgs::new(a.as_ptr(), b.as_ptr(), output.as_mut_ptr(), 19).with_parameter(Add);
    let (kernel, count) = measured(async || std::hint::black_box(args.kernel())).await;
    assert_eq!(count, 0);
    let (_, count) = measured(async || unsafe {
        kernel.dispatch(args);
    })
    .await;
    assert_eq!(count, 0);
    assert_eq!(output, [3.0; 19]);
}

#[clumsy_compute_macros::test]
async fn pitched_inline_arguments_need_no_metadata_allocation_or_upload_buffer() {
    let _cache = uncached();
    use clumsy_compute::ops::Add;
    let a_layout = DynLayout::strided(&[3, 17], &[24, 1]).unwrap();
    let b_layout = DynLayout::strided(&[3, 17], &[0, 1]).unwrap();
    let a = [1.0f32; 65];
    let b = [2.0f32; 17];
    let mut out = [0.0f32; 51];
    let (prepared, count) = measured(async || clumsy_kernels::binary::prepare(&a_layout, &b_layout).unwrap()).await;
    assert_eq!(count, 0);
    assert!(prepared.metadata().is_empty());
    let (args, count) = measured(async || {
        prepared
            .bind(a.as_ptr(), b.as_ptr(), out.as_mut_ptr())
            .with_parameter(Add)
    })
    .await;
    assert_eq!(count, 0);
    assert_eq!(args.rank(), 2);
    assert!(!args.is_indirect());
    let (kernel, count) = measured(async || args.kernel()).await;
    assert_eq!(count, 0);
    // Three pointers, the length and layout words, five inline axis planes and
    // the zero-sized `Add` marker: the bound block is exactly the inline transport struct.
    assert_eq!(
        kernel.parameter_size(),
        5 * size_of::<u64>() + 5 * clumsy_compute::element::INLINE_AXIS_CAP * size_of::<u32>()
    );
    let (_, count) = measured(async || unsafe {
        kernel.dispatch(args);
    })
    .await;
    assert_eq!(count, 0);
    assert_eq!(out, [3.0; 51]);
}

#[clumsy_compute_macros::test]
async fn tensor_formatting_streams_without_views_or_temporary_data() {
    let _cache = uncached();
    use std::fmt::Write;
    struct Sink(usize);
    impl Write for Sink {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            self.0 += text.len();
            Ok(())
        }
    }
    let tensor = Tensor::from_vec(vec![1.25f32; 10000], &[100, 100])
        .unwrap()
        .permute(&[1, 0])
        .unwrap();
    let mut sink = Sink(0);
    let (_, count) = measured(async || write!(&mut sink, "{tensor:?}\n{tensor}").unwrap()).await;
    assert_eq!(
        count, 0,
        "formatting may grow the caller's String, but must allocate no tensor/metadata/value buffers"
    );
    assert!(sink.0 > 0 && sink.0 < 2000);
}

#[clumsy_compute_macros::test]
async fn mutable_cpu_updates_reuse_payload_and_allocate_nothing() {
    let _cache = uncached();
    use clumsy_tensor::{
        DynLayout,
        TensorMut,
    };
    let mut target = TensorMut::from_slice(&[1f32; 17], &[17]).unwrap();
    let source = Tensor::from_slice(&[3f32; 17], &[17]).unwrap();
    let alias = target.to_tensor();
    let address = alias.as_slice::<f32>().unwrap().as_ptr();
    let (_, count) = measured(async || {
        for _ in 0..100 {
            target.set(&source).await.unwrap();
            target.add_assign(&source).await.unwrap();
            target.fill(2f32).await.unwrap();
        }
    })
    .await;
    assert_eq!(count, 0);
    assert_eq!(alias.as_slice::<f32>().unwrap().as_ptr(), address);
    assert_eq!(alias.as_slice::<f32>().unwrap(), &[2.; 17]);

    let backing = Tensor::from_vec((0..12).map(|v| v as f32).collect(), &[12]).unwrap();
    let strided = backing.view(DynLayout::strided(&[2, 3], &[6, 2]).unwrap(), 1).unwrap();
    let mut dense = TensorMut::from_slice(&[0f32; 6], &[2, 3]).unwrap();
    let (_, count) = measured(async || dense.set(&strided).await.unwrap()).await;
    assert_eq!(count, 0, "inline strided copy metadata stays in the argument");
    assert_eq!(dense.as_slice::<f32>().unwrap(), &[1., 3., 5., 7., 9., 11.]);
}
