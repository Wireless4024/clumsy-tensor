//! These exact bodies are also compiled as the native CUDA review fixture.
#[path = "common/raw_tensor_kernels.rs"]
mod kernels;
use kernels::Args;

#[test]
fn exported_raw_api_fixture_matches_scalar_oracles_on_cpu() {
    let lhs: Vec<f32> = (0..1024).map(|i| i as f32 / 4.).collect();
    let rhs: Vec<f32> = (0..1024).map(|i| i as f32 / 8.).collect();
    let third: Vec<f32> = (0..1024).map(|i| i as f32 / 16.).collect();
    for (dims, sa, sb, sc) in [
        ([0, 17], [32, 1], [32, 1], [32, 1]),
        ([1, 17], [17, 1], [17, 1], [17, 1]),
        ([3, 17], [24, 1], [0, 1], [1, 0]),
        ([17, 3], [1, 24], [1, 0], [1, 32]),
    ] {
        let n = dims[0] * dims[1];
        let mut output = vec![-1234f32; n + 2];
        let args = Args {
            lhs: lhs.as_ptr().wrapping_add(1),
            rhs: rhs.as_ptr().wrapping_add(2),
            third: third.as_ptr().wrapping_add(3),
            output: output.as_mut_ptr().wrapping_add(1),
            dims,
            lhs_strides: sa,
            rhs_strides: sb,
            third_strides: sc,
        };
        for (kind, kernel) in [
            kernels::raw_api_map::TYPED,
            kernels::raw_api_map2::TYPED,
            kernels::raw_api_map3::TYPED,
        ]
        .into_iter()
        .enumerate()
        {
            unsafe {
                kernel.dispatch(args);
            }
            for i in 0..n {
                let r = i / dims[1];
                let c = i % dims[1];
                let a = lhs[1 + r * sa[0] + c * sa[1]];
                let b = rhs[2 + r * sb[0] + c * sb[1]];
                let d = third[3 + r * sc[0] + c * sc[1]];
                let expected = match kind {
                    0 => -a,
                    1 => a + b,
                    _ => a.mul_add(b, d),
                };
                assert_eq!(output[i + 1], expected);
            }
            assert_eq!((output[0], output[n + 1]), (-1234., -1234.));
        }
    }
    let ints: Vec<u32> = (0..259).collect();
    let mut narrow = [0xa5u8; 261];
    let args = Args {
        lhs: ints.as_ptr(),
        rhs: core::ptr::null(),
        third: core::ptr::null(),
        output: narrow.as_mut_ptr().wrapping_add(1),
        dims: [1, 259],
        lhs_strides: [259, 1],
        rhs_strides: [0, 0],
        third_strides: [0, 0],
    };
    unsafe {
        kernels::raw_api_narrow::TYPED.dispatch(args);
    }
    assert_eq!(&narrow[1..260], &(0..259).map(|i| i as u8).collect::<Vec<_>>());
    assert_eq!((narrow[0], narrow[260]), (0xa5, 0xa5));
    let halves = [clumsy_compute::F16::from_f32(1.5); 259];
    let mut wide = [0f32; 259];
    let args = Args {
        lhs: halves.as_ptr(),
        rhs: core::ptr::null(),
        third: core::ptr::null(),
        output: wide.as_mut_ptr(),
        dims: [1, 259],
        lhs_strides: [259, 1],
        rhs_strides: [0, 0],
        third_strides: [0, 0],
    };
    unsafe {
        kernels::raw_api_widen::TYPED.dispatch(args);
    }
    assert_eq!(wide, [1.5; 259]);
    let mut generated = [0u32; 259];
    let args = Args {
        lhs: core::ptr::null(),
        rhs: core::ptr::null(),
        third: core::ptr::null(),
        output: generated.as_mut_ptr(),
        dims: [1, 259],
        lhs_strides: [0, 0],
        rhs_strides: [0, 0],
        third_strides: [0, 0],
    };
    unsafe {
        kernels::raw_api_generate::TYPED.dispatch(args);
    }
    for (i, v) in generated.into_iter().enumerate() {
        assert_eq!(v, (i * 17) as u32);
    }
}
