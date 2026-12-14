#[cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::{
    Contiguous,
    Layout,
    Strided,
    element::{
        MemoryAxes,
        offsets,
        offsets_unchecked,
    },
    memory::Global,
};
#[cfg(feature = "alloc")]
use stack_memory::Buffer;
#[path = "common/element_offsets.rs"]
mod consumer;

#[test]
fn prepared_projection_preserves_division_limits_rank_and_offset_width() {
    use clumsy_compute::element::{
        prepare_divisor,
        prepared_offsets,
    };
    for divisor in [
        1u32,
        2,
        3,
        7,
        31,
        257,
        65535,
        65536,
        (1 << 30) - 1,
        1 << 30,
        i32::MAX as u32,
    ] {
        let (multiplier, shift) = prepare_divisor(divisor);
        let dims = [1, divisor, 0, 0, 0, 0];
        let multipliers = [1, multiplier, 0, 0, 0, 0];
        let shifts = [0, shift, 0, 0, 0, 0];
        for index in [0, 1, divisor - 1, divisor, i32::MAX as u32 - 1, i32::MAX as u32] {
            let strides = |axis| if axis == 0 { [1u32, 0] } else { [0, 1] };
            let dynamic = prepared_offsets::<2, 0, u32>(index, 2, |axis| dims[axis], [&multipliers, &shifts], strides);
            let fixed = prepared_offsets::<2, 2, u32>(index, 2, |axis| dims[axis], [&multipliers, &shifts], strides);
            assert_eq!(dynamic, [index / divisor, index % divisor]);
            assert_eq!(fixed, dynamic);
        }
    }
    let zero = [0; 6];
    assert_eq!(
        prepared_offsets::<3, 0, u32>(
            0,
            0,
            |_| panic!("rank-zero dimension"),
            [&zero, &zero],
            |_| panic!("rank-zero strides")
        ),
        [0; 3]
    );
    #[cfg(target_pointer_width = "64")]
    {
        let dims = [2u32, 3, 1, 1, 1, 1];
        let pairs = dims.map(prepare_divisor);
        let multipliers = pairs.map(|p| p.0);
        let shifts = pairs.map(|p| p.1);
        let wide = u32::MAX as usize + 17;
        assert_eq!(
            prepared_offsets::<1, 0, usize>(
                5,
                2,
                |axis| dims[axis],
                [&multipliers, &shifts],
                |axis| [if axis == 0 { wide } else { 1 }]
            ),
            [wide + 2]
        );
    }
}

fn verify<const R: usize>(dims: [usize; R], strides: [[usize; R]; 3], domain: &impl Layout) -> usize {
    let count: usize = dims.iter().product();
    let mut coordinates = [0; R];
    for i in 0..count {
        // Independent forward odometer: no quotient/remainder index decoder.
        let expected = strides.map(|s| coordinates.iter().zip(s).map(|(&c, s)| c * s).sum());
        let value = offsets(i, domain, |axis| strides.map(|s| s[axis]));
        assert_eq!(value, Some(expected));
        assert_eq!(
            unsafe { offsets_unchecked(i, domain, |axis| strides.map(|s| s[axis])) },
            expected
        );
        for axis in (0..R).rev() {
            coordinates[axis] += 1;
            if coordinates[axis] != dims[axis] {
                break;
            }
            coordinates[axis] = 0;
        }
    }
    assert_eq!(offsets(count, domain, |_| [1]), None);
    count
}

#[test]
fn prepared_layout_matches_independent_coordinates_and_wide_offsets() {
    use clumsy_compute::element::{
        PreparedLayout,
        prepare_divisor,
    };
    let dims = [2, 3, 2, 3, 2, 24];
    let strides = [[4096, 1024, 448, 128, 48, 1], [0, 256, 0, 32, 0, 1], [0; 6]];
    let pairs = dims.map(|dim| prepare_divisor(dim as u32));
    let multipliers = pairs.map(|pair| pair.0);
    let shifts = pairs.map(|pair| pair.1);
    let layout = unsafe { PreparedLayout::new(Strided::new(dims, strides[0]), [&multipliers, &shifts]) };
    assert_eq!(verify(dims, strides, &layout), 1728);

    let zero = [0; 6];
    let scalar = unsafe { PreparedLayout::new(Strided::new([], []), [&zero, &zero]) };
    assert_eq!(verify([], [[], [], []], &scalar), 1);
    let empty = unsafe { PreparedLayout::new(Strided::new([0, 3], [3, 1]), [&zero, &zero]) };
    assert_eq!(offsets(0, &empty, |_| [1]), None);

    #[cfg(target_pointer_width = "64")]
    {
        let dims = [3, 4];
        let wide = u32::MAX as usize - 3;
        let strides = [[wide, 1], [0, 1], [4, 1]];
        let pairs = [3, 4, 1, 1, 1, 1].map(prepare_divisor);
        let multipliers = pairs.map(|pair| pair.0);
        let shifts = pairs.map(|pair| pair.1);
        let layout = unsafe { PreparedLayout::new(Strided::new(dims, strides[0]), [&multipliers, &shifts]) };
        assert_eq!(verify(dims, strides, &layout), 12);
        assert_eq!(offsets(11, &layout, |axis| [strides[0][axis]]), Some([8_589_934_587]));
    }
}

#[test]
fn fixed_and_compact_runtime_layouts_match_independent_coordinates() {
    let mut points = 0;
    for a in 0..5 {
        for b in 0..6 {
            for c in 0..7 {
                let dims = [a, b, c];
                let strides = [[b * c, c, 1], [1, a, a * b], [0, c + 3, 1]];
                points += verify(dims, strides, &Strided::new(dims, strides[0]));
                let d32 = dims.map(|x| x as u32);
                let s32 = strides[0].map(|x| x as u32);
                points += verify(dims, strides, &(a * b * c, &d32[..], &s32[..]));
                let d64 = dims.map(|x| x as u64);
                let s64 = strides[0].map(|x| x as u64);
                points += verify(dims, strides, &(a * b * c, &d64[..], &s64[..]));
                let dmem = Global::new(d64.as_ptr());
                let smem = Global::new(s64.as_ptr());
                points += verify(dims, strides, &unsafe {
                    (a * b * c, MemoryAxes::new(&dmem, 3), MemoryAxes::new(&smem, 3))
                });
                let bounded_dims = [a as u32, b as u32, c as u32, 0, 0];
                let bounded_strides = [strides[0][0] as u32, strides[0][1] as u32, 1, 0, 0];
                points += verify(dims, strides, &(a * b * c, (3, &bounded_dims), (3, &bounded_strides)));
            }
        }
    }
    assert_eq!(points, 15_750);
    assert_eq!(
        verify(
            [2, 1, 3, 1, 2],
            [[27, usize::MAX, 7, usize::MAX, 1], [0, 0, 2, 0, 1], [1, 0, 8, 0, 5]],
            &Strided::new([2, 1, 3, 1, 2], [6, 6, 2, 2, 1])
        ),
        12
    );
}

#[test]
fn scalar_empty_and_malformed_metadata_are_feature_independent() {
    let mut calls = 0;
    let mut check = |_| {
        calls += 1;
        [1usize]
    };
    assert_eq!(offsets(0, &Strided::new([], []), &mut check), Some([0]));
    assert_eq!(offsets(1, &Strided::new([], []), &mut check), None);
    assert_eq!(offsets(0, &Contiguous::new(0), &mut check), None);
    assert_eq!(
        offsets(0, &Strided::new([usize::MAX, 2, 0], [1, 1, 1]), &mut check),
        None
    );
    assert_eq!(offsets(0, &Strided::new([usize::MAX, 2], [1, 1]), &mut check), None);
    let dims = [2u32, 3];
    let strides = [3u32, 1];
    assert_eq!(offsets(0, &(5, &dims[..], &strides[..]), &mut check), None);
    assert_eq!(offsets(0, &(6, &dims[..], &strides[..1]), &mut check), None);
    assert_eq!(offsets(0, &(6, (3, &dims), (2, &strides)), &mut check), None);
    assert_eq!(offsets(6, &(6, &dims[..], &strides[..]), &mut check), None);
    assert_eq!(calls, 0);
    assert_eq!(
        unsafe { offsets_unchecked(0, &Strided::new([], []), |_| [17; 2]) },
        [0; 2]
    );
    assert_eq!(offsets(0, &Contiguous::new(1), |_| []), Some([]));
}

#[test]
fn checked_offsets_reject_selected_arithmetic_overflow_not_unrelated_span() {
    let domain = Contiguous::new(3);
    assert_eq!(offsets(0, &domain, |_| [usize::MAX]), Some([0]));
    assert_eq!(offsets(1, &domain, |_| [usize::MAX]), Some([usize::MAX]));
    assert_eq!(offsets(2, &domain, |_| [usize::MAX]), None);
    let domain = Strided::new([2, 2], [2, 1]);
    assert_eq!(offsets(3, &domain, |_| [usize::MAX / 2 + 1]), None);
    assert_eq!(offsets(3, &domain, |_| [0]), Some([0]));
}

#[test]
fn one_reverse_axis_callback_per_point_serves_all_operands() {
    let layout = Strided::new([2, 3, 5], [15, 5, 1]);
    let mut order = Vec::new();
    assert_eq!(
        offsets(29, &layout, |axis| {
            order.push(axis);
            [layout.stride(axis), 0, 1, 2]
        }),
        Some([29, 0, 7, 14])
    );
    assert_eq!(order, [2, 1, 0]);
    order.clear();
    assert_eq!(
        unsafe {
            offsets_unchecked(29, &layout, |axis| {
                order.push(axis);
                [layout.stride(axis), 0, 1, 2]
            })
        },
        [29, 0, 7, 14]
    );
    assert_eq!(order, [2, 1, 0]);
}

#[test]
fn borrowed_metadata_keeps_large_offsets_and_unbounded_runtime_rank() {
    let dims = [1u32; 129];
    let strides = [u32::MAX; 129];
    assert_eq!(
        offsets(0, &(1, &dims[..], &strides[..]), |a| [strides[a] as usize]),
        Some([0])
    );
    cfg_if::cfg_if! {
        if #[cfg(target_pointer_width="64")] {
            let dims = [2u32,3]; let strides = [u32::MAX,1];
            let domain = (6,&dims[..],&strides[..]);
            let expected = u32::MAX as usize+2;
            assert_eq!(offsets(5,&domain, |a| [domain.stride(a)]),Some([expected]));
            assert_eq!(unsafe { offsets_unchecked(5,&domain, |a| [domain.stride(a)]) },[expected]);
            let dims = [2u64,3]; let strides = [1u64<<40,1];
            let domain = (6,&dims[..],&strides[..]);
            assert_eq!(offsets(5,&domain, |a| [domain.stride(a)]),Some([(1usize<<40)+2]));
            let dmem = Global::new(dims.as_ptr()); let smem = Global::new(strides.as_ptr());
            let domain = unsafe { (6,MemoryAxes::new(&dmem,2),MemoryAxes::new(&smem,2)) };
            assert_eq!(offsets(5,&domain, |a| [domain.stride(a)]),Some([(1usize<<40)+2]));
            for shift in [0,8,40,63] {
                let dim=1usize<<shift;let rows=if shift==63 {1} else {3};
                let domain=Strided::new([rows,dim],[dim,1]);
                for index in [0,dim-1,rows*dim-1] {
                    let strides=|axis| if axis==0 {[dim,0]} else {[1,1]};
                    let expected=[index,if index==0 {0} else {dim-1}];
                    assert_eq!(offsets(index,&domain,strides),Some(expected));
                    assert_eq!(unsafe { offsets_unchecked(index,&domain,strides) },expected);
                }
            }
            let boundary=1usize<<32;
            for count in [boundary-1,boundary,boundary+1] {
                let count=std::hint::black_box(count);
                let domain=Strided::new([1,count],[count,1]);
                let strides=|axis| [domain.stride(axis)];
                assert_eq!(offsets(count-1,&domain,strides),Some([count-1]));
                assert_eq!(unsafe { offsets_unchecked(count-1,&domain,strides) },[count-1]);
            }
            for dim in [1,255,256,257,boundary-1,boundary,boundary+1] {
                let dim=std::hint::black_box(dim);
                let domain=Strided::new([boundary/dim+2,dim],[dim,1]);
                for index in [boundary-1,boundary,boundary+1] {
                    let index=std::hint::black_box(index);
                    let strides=|axis| if axis==0 {[dim,0]} else {[1,1]};
                    let expected=[index,index%dim];
                    assert_eq!(offsets(index,&domain,strides),Some(expected));
                    assert_eq!(unsafe { offsets_unchecked(index,&domain,strides) },expected);
                }
            }
        }
    }
}

#[test]
fn cpu_memory_add_uses_pitched_transposed_and_broadcast_offsets() {
    for m in 0..9 {
        for n in 0..11 {
            for pattern in 0..3 {
                let lhs = Strided::new([m, n], [n + 3, 1]);
                let rhs = Strided::new(
                    [m, n],
                    match pattern {
                        0 => [1, m + 1],
                        1 => [0, 1],
                        _ => [0, 0],
                    },
                );
                let span = |l: &Strided<2>| {
                    if m * n == 0 {
                        0
                    } else {
                        (m - 1) * l.stride(0) + (n - 1) * l.stride(1) + 1
                    }
                };
                let a: Vec<f32> = (0..span(&lhs)).map(|i| i as f32 * 0.25).collect();
                let b: Vec<f32> = (0..span(&rhs)).map(|i| i as f32 * -0.5).collect();
                let mut out = vec![-999.0; m * n + 2];
                unsafe {
                    consumer::add(
                        &Global::from(&a[..]),
                        &Global::from(&b[..]),
                        &Global::from(&mut out[1..]),
                        &lhs,
                        &rhs,
                        m * n,
                    );
                }
                for r in 0..m {
                    for c in 0..n {
                        assert_eq!(
                            out[1 + r * n + c],
                            a[r * (n + 3) + c] + b[r * rhs.stride(0) + c * rhs.stride(1)]
                        );
                    }
                }
                assert_eq!(out[0], -999.0);
                assert_eq!(out[m * n + 1], -999.0);
            }
        }
    }
    unsafe {
        consumer::add(
            &Global::from(core::ptr::null::<f32>()),
            &Global::from(core::ptr::null::<f32>()),
            &Global::from(core::ptr::null_mut::<f32>()),
            &Contiguous::new(0),
            &Contiguous::new(0),
            0,
        );
    }
}

cfg_if::cfg_if! {
    if #[cfg(feature="alloc")] {
        #[test]
        fn dynamic_layout_and_shared_scratch_keep_existing_storage_rules() {
            use clumsy_compute::{DynLayout,memory::Memory};
            let lhs=DynLayout::strided(&[2,3],&[5,1]).unwrap();
            let rhs=DynLayout::strided(&[2,3],&[0,1]).unwrap();
            let mut a_storage=Buffer::<f32,8>::new();let a=a_storage.memory();
            let mut b_storage=Buffer::<f32,3>::new();let b=b_storage.memory();
            let mut out_storage=Buffer::<f32,6>::new();let out=out_storage.memory();
            for i in 0..8 { unsafe { a.set(i, i as f32); } }
            for i in 0..3 { unsafe { b.set(i, 10.0+i as f32); } }
            unsafe { consumer::add(&a,&b,&out,&&lhs,&&rhs,6); }
            for r in 0..2 {for c in 0..3 {
                assert_eq!(unsafe {out.get(r*3+c)},10.0+(r*5+2*c) as f32);
            }}
        }
    }
}
