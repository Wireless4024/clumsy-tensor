use clumsy_compute::{
    Contiguous,
    Layout,
    RawTensor,
    memory::{
        Memory,
        Writable,
    },
};
use clumsy_kernels_binary::{
    arguments::BinaryArgs,
    exports::clumsy_add_f32_contiguous,
    mapping::{
        BinaryMapping,
        BinaryTensorConsumer,
    },
};
type Args = BinaryArgs<f32>;

struct Inspect;
struct Views {
    pointers: (*const f32, *const f32, *mut f32),
    counts: [usize; 3],
    axes: Vec<[usize; 3]>,
}
impl BinaryTensorConsumer<f32, f32> for Inspect {
    type Output = Views;
    unsafe fn call<L: Layout, A: Memory<f32>, B: Memory<f32>, O: Memory<f32, Access: Writable>>(
        self,
        lhs: RawTensor<f32, L, A>,
        rhs: RawTensor<f32, L, B>,
        output: RawTensor<f32, Contiguous, O>,
    ) -> Views {
        assert_eq!(lhs.layout().rank(), rhs.layout().rank());
        let axes = (0..lhs.layout().rank())
            .map(|axis| {
                assert_eq!(lhs.layout().dim(axis), rhs.layout().dim(axis));
                [
                    lhs.layout().dim(axis),
                    lhs.layout().stride(axis),
                    rhs.layout().stride(axis),
                ]
            })
            .collect();
        Views {
            pointers: (lhs.as_ptr(), rhs.as_ptr(), output.as_mut_ptr()),
            counts: [lhs.numel(), rhs.numel(), output.numel()],
            axes,
        }
    }
}

#[test]
fn one_parameter_borrows_the_whole_struct_used_by_cpu() {
    let a = [1f32, 2.];
    let b = [3f32, 4.];
    let mut out = [0f32; 2];
    let args = BinaryArgs::new(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), 2).with_parameter(clumsy_compute::ops::Add);
    assert_eq!(args.kernel_params(), [core::ptr::from_ref(&args).cast_mut().cast()]);
    let views = unsafe { args.with_tensors(Inspect) };
    assert_eq!(views.pointers, (a.as_ptr(), b.as_ptr(), out.as_mut_ptr()));
    assert_eq!(views.counts, [2, 2, 2]);
    assert_eq!(views.axes, [[2, 1, 1]]);
    unsafe {
        clumsy_add_f32_contiguous(args);
    }
    assert_eq!(out, [4., 6.]);
}
#[test]
fn all_roles_share_one_initialized_160_byte_parameter() {
    assert_eq!(size_of::<Args>(), 160);
    assert_eq!(align_of::<Args>(), 8);
    assert_eq!(core::mem::offset_of!(Args, lhs), 0);
    assert_eq!(core::mem::offset_of!(Args, rhs), 8);
    assert_eq!(core::mem::offset_of!(Args, output), 16);
    assert_eq!(core::mem::offset_of!(Args, len), 24);
    let args = Args::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), 6).with_inline(
        clumsy_compute::element::packet::Axes::<5>::inline(
            &[2, 3],
            [&[8, 1], &[0, 1]],
            clumsy_compute::element::packet::Dividers::Count,
        ),
    );
    let [dims, a, b] = unsafe { args.inline_axes() };
    assert_eq!(dims, (2, &[2, 3, 0, 0, 0, 0]));
    assert_eq!(a, (2, &[8, 1, 0, 0, 0, 0]));
    assert_eq!(b, (2, &[0, 1, 0, 0, 0, 0]));
    let views = unsafe { args.with_tensors(Inspect) };
    assert_eq!(views.counts, [6, 6, 6]);
    assert_eq!(views.axes, [[2, 8, 0], [3, 1, 1]]);
}
#[test]
fn external_rebinding_changes_only_the_metadata_address() {
    let words = [2u64, 1, 1];
    let other = [2u64, 3, 0];
    let args =
        Args::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), 2).with_strides(words.as_ptr(), 1);
    assert!(args.is_indirect());
    assert!(!args.is_contiguous());
    assert_eq!(args.rank(), 1);
    let rebound = args.with_metadata(other.as_ptr().cast());
    assert_eq!(unsafe { rebound.axes_external() }, [&[2][..], &[3][..], &[0][..]]);
    assert_eq!(unsafe { args.axes_external() }, [&[2][..], &[1][..], &[1][..]]);
    assert_eq!(rebound.len, 2);
    let views = unsafe { rebound.with_tensors(Inspect) };
    assert_eq!(views.counts, [2, 2, 2]);
    assert_eq!(views.axes, [[2, 3, 0]]);
}
#[test]
fn compute_owned_failure_path_is_an_ordinary_cpu_panic() {
    let failure = std::panic::catch_unwind(|| clumsy_compute::kernel_panic("shared kernel failure"));
    let message = failure.unwrap_err();
    let text = message
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| message.downcast_ref::<&str>().copied())
        .unwrap();
    assert_eq!(text, "shared kernel failure");
}

#[test]
#[should_panic(expected = "external axes are not inline")]
fn safe_inline_inspection_rejects_an_external_packet_without_reading_metadata() {
    let args =
        Args::new(core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), 2).with_strides(core::ptr::null(), 1);
    let _ = args.prepared_axes();
}

#[test]
fn the_shares_of_a_launch_write_what_one_call_writes() {
    let a: Vec<f32> = (0..1037).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..1037).map(|i| (i * 3) as f32).collect();
    let mut whole = vec![0f32; 1037];
    let args = Args::new(a.as_ptr(), b.as_ptr(), whole.as_mut_ptr(), 1037);
    unsafe { clumsy_kernels_binary::map_selected(&clumsy_compute::ops::Add, &args) };
    assert_eq!(whole[1036], 4144.);
    for shares in [2u32, 5, 16] {
        let mut split = vec![f32::NAN; 1037];
        // The same packet for every share: nothing in it names a part.
        let args = Args::new(a.as_ptr(), b.as_ptr(), split.as_mut_ptr(), 1037);
        for share in (0..shares).rev() {
            // SAFETY: a contiguous packet is mapped by the flat traversal, which
            // divides its elements by share; every share runs before the comparison.
            unsafe {
                clumsy_compute::execution::with_share(share, shares, || {
                    clumsy_kernels_binary::map_selected(&clumsy_compute::ops::Add, &args);
                });
            }
        }
        assert_eq!(whole, split, "{shares} shares");
    }
    let mut part = vec![f32::NAN; 1037];
    let args = Args::new(a.as_ptr(), b.as_ptr(), part.as_mut_ptr(), 1037);
    // SAFETY: the outputs no share wrote are read as the NaN they already hold.
    unsafe {
        clumsy_compute::execution::with_share(1, 4, || {
            clumsy_kernels_binary::map_selected(&clumsy_compute::ops::Add, &args);
        });
    }
    for (index, value) in part.iter().enumerate() {
        assert_eq!(value.is_nan(), !(260..520).contains(&index), "output {index}");
    }
}
