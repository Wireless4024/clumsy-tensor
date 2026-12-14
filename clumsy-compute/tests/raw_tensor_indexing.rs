use clumsy_compute::{
    Contiguous,
    RawTensor,
    Strided,
};
#[path = "common/raw_indexing_kernels.rs"]
mod kernels;

#[test]
fn chained_and_coordinate_views_share_one_header_and_preserve_strides() {
    let data: Vec<_> = (0..100).collect();
    let raw = RawTensor::from_raw_parts(data.as_ptr(), Strided::new([2, 3, 4], [40, 9, 2]));
    let view = unsafe { raw.indexed() };
    for a in 0..2 {
        for b in 0..3 {
            for c in 0..4 {
                assert_eq!(view[a][b][c], data[a * 40 + b * 9 + c * 2]);
                assert_eq!(view[[a, b, c]], view[a][b][c]);
                assert_eq!(view[a][b].as_ptr(), data.as_ptr().wrapping_add(a * 40 + b * 9));
            }
        }
    }
    // A reduced view's data pointer is adjusted; its descriptor pointer is not.
    assert_eq!(
        core::ptr::from_ref(view).cast::<()>(),
        core::ptr::from_ref(&view[1]).cast::<()>()
    );
}

#[test]
fn chained_writes_and_maybe_uninit_do_not_borrow_a_whole_tensor_allocation() {
    let mut data = [-7i32; 100];
    let mut raw = RawTensor::from_raw_parts_mut(data.as_mut_ptr(), Strided::new([2, 3, 4], [40, 9, 2]));
    let view = unsafe { raw.indexed_mut() };
    view[1][2][3] = 123;
    assert_eq!(data[64], 123);
    assert_eq!(data[63], -7);
    assert_eq!(data[65], -7);
    let mut data = [core::mem::MaybeUninit::<u32>::uninit(); 3];
    let mut raw = RawTensor::from_raw_parts_mut(data.as_mut_ptr(), Contiguous::new(3));
    unsafe {
        raw.indexed_mut()[1].write(55);
    }
    assert_eq!(unsafe { data[1].assume_init() }, 55);
}

#[test]
fn actual_codegen_controls_execute_against_independent_host_offsets() {
    for dims in [[0, 3, 5], [1, 1, 1], [2, 3, 5], [3, 4, 17]] {
        let strides = [211, 43, 2];
        let n = dims.iter().product::<usize>();
        let len = if n == 0 {
            0
        } else {
            (dims[0] - 1) * strides[0] + (dims[1] - 1) * strides[1] + (dims[2] - 1) * strides[2] + 1
        };
        let a: Vec<f32> = (0..len).map(|i| i as f32 * 0.25).collect();
        let b: Vec<f32> = (0..len).map(|i| (i % 13) as f32 * 0.5).collect();
        for function in [kernels::index_copy_raw, kernels::index_copy_chained] {
            let mut output = vec![-1.; n + 2];
            unsafe {
                function(dims.as_ptr(), strides.as_ptr(), a.as_ptr(), output.as_mut_ptr().add(1));
            }
            for i in 0..n {
                let z = i % dims[2];
                let q = i / dims[2];
                let y = q % dims[1];
                let x = q / dims[1];
                assert_eq!(output[i + 1], a[x * 211 + y * 43 + z * 2]);
            }
            assert_eq!((output[0], output[n + 1]), (-1., -1.));
        }
        for function in [
            kernels::index_dot_raw,
            kernels::index_dot_chained,
            kernels::index_dot_hoisted,
        ] {
            let mut output = vec![-1.; dims[0] * dims[1] + 2];
            unsafe {
                function(
                    dims.as_ptr(),
                    strides.as_ptr(),
                    a.as_ptr(),
                    b.as_ptr(),
                    output.as_mut_ptr().add(1),
                );
            }
            for x in 0..dims[0] {
                for y in 0..dims[1] {
                    let want = (0..dims[2]).fold(0.0, |v, z| {
                        v + a[x * 211 + y * 43 + z * 2] * b[x * 211 + y * 43 + z * 2]
                    });
                    assert_eq!(output[1 + x * dims[1] + y], want);
                }
            }
            assert_eq!((output[0], *output.last().unwrap()), (-1., -1.));
        }
    }
}
