use clumsy_compute::{
    BF16,
    BF16x2,
    F8E4M3FN,
    F8E4M3FNx2,
    F8E5M2,
    F8E5M2x2,
    F16,
    F16x2,
    memory::Global,
    subgroup::{
        FULL_MASK,
        ShuffleMode as M,
        ShuffleValue,
        SubgroupValue,
    },
};
type W<T> = SubgroupValue<T, 32>;
#[path = "common/subgroup_value.rs"]
mod algorithm;
fn array<T: Copy>(value: W<T>) -> [Option<T>; 32] {
    let mut out = [None; 32];
    value.for_each(|lane, v| out[lane as usize] = Some(v));
    out
}
fn expect_panic(f: impl FnOnce() + std::panic::UnwindSafe) {
    assert!(std::panic::catch_unwind(f).is_err());
}

#[test]
fn same_reduction_and_scan_bodies_run_as_ordinary_cpu_calls() {
    for n in [0, 1, 7, 31, 32, 33, 63, 129, 1027] {
        let input: Vec<_> = (0..n).map(|i| ((i % 7) as i32 - 3) as f32).collect();
        let mut out = [-999.0f32; 3];
        unsafe {
            algorithm::row_sum(input.as_ptr(), n, out.as_mut_ptr().add(1));
        }
        assert_eq!(out, [-999.0, input.iter().sum(), -999.0]);
    }
    let values = core::array::from_fn::<_, 32, _>(|i| i as f32 + 1.0);
    let mut sum = 0.0;
    unsafe {
        algorithm::row_sum(values.as_ptr(), 32, &mut sum);
    }
    assert_eq!(sum, 528.0);
    let input = core::array::from_fn::<_, 32, _>(|i| if i % 3 == 0 { u32::MAX } else { i as u32 });
    let mut out = [0; 32];
    unsafe {
        algorithm::scan(input.as_ptr(), out.as_mut_ptr());
    }
    let mut expected = 0u32;
    for i in 0..32 {
        expected = expected.wrapping_add(input[i]);
        assert_eq!(out[i], expected);
    }
}
#[test]
fn pointwise_domains_are_explicit_and_never_fabricate_missing_values() {
    let lanes = W::lanes();
    let condition = lanes.map(|i| i % 2 == 0);
    let even = lanes.restrict(condition);
    let odd = lanes.restrict(!condition);
    assert_eq!(
        array(condition.select(even + even, odd * odd)),
        core::array::from_fn(|i| Some(if i % 2 == 0 { 2 * i as u32 } else { (i * i) as u32 }))
    );
    let mixed = lanes.zip(W::splat(0.5f32), |a, b| a as f32 + b);
    assert_eq!(array(mixed)[31], Some(31.5));
    let visits = std::cell::Cell::new(0);
    W::from_mask(0x80000001, |lane| {
        visits.set(visits.get() + 1);
        lane
    })
    .for_each(|_, _| ());
    assert_eq!(visits.get(), 2);
    expect_panic(|| {
        let _ = even + lanes;
    });
    expect_panic(|| {
        let mut value = even;
        value.zip_mut(lanes, |_, _, _| {});
    });
    expect_panic(|| {
        let mut value = lanes;
        value.zip_mut(even, |_, _, _| {});
    });
    expect_panic(|| {
        let _ = condition.select(odd, even);
    });
    expect_panic(|| {
        let _ = lanes.restrict(condition.restrict(condition));
    });
    expect_panic(|| unsafe {
        odd.write_lane(Global::from(core::ptr::from_mut(&mut 0)), 0);
    });
}
#[test]
fn masks_votes_matches_and_reductions_keep_independent_groups() {
    for executing in [0, 1, 0x7f, 0x80000001, 0x55555555, 0xaaaaaaaa, FULL_MASK] {
        for keys_kind in 0..4 {
            for predicates in [0, 1, 0xf0f0f0f0, FULL_MASK] {
                let keys = core::array::from_fn::<_, 32, _>(|i| match keys_kind {
                    0 => 7,
                    1 => (i % 3) as u64,
                    2 => (i as u64 % 3) << 40 | 7,
                    _ => [0, 1 << 63, 0x7ff8000000000001, 0x7ff8000000000002][i % 4],
                });
                let input = core::array::from_fn::<_, 32, _>(|i| [i32::MIN, i32::MAX, -7, 0, 1, 9][i % 6]);
                let mut out = [u64::MAX; 32 * 18];
                unsafe {
                    algorithm::groups(keys.as_ptr(), input.as_ptr(), predicates, out.as_mut_ptr(), executing);
                }
                for i in 0..32 {
                    if executing & (1 << i) == 0 {
                        assert_eq!(&out[i * 18..(i + 1) * 18], &[u64::MAX; 18]);
                        continue;
                    }
                    let peers: Vec<_> = (0..32)
                        .filter(|&j| executing & (1 << j) != 0 && keys[i] == keys[j])
                        .collect();
                    let m = peers.iter().fold(0u32, |m, &j| m | 1 << j);
                    let vote = m & predicates;
                    let same = (0..32).all(|j| executing & (1 << j) == 0 || keys[j] == keys[i]);
                    let stats = [
                        peers.iter().fold(0i32, |v, &j| v.wrapping_add(input[j])),
                        peers.iter().map(|&j| input[j]).min().unwrap(),
                        peers.iter().map(|&j| input[j]).max().unwrap(),
                        peers.iter().fold(-1, |v, &j| v & input[j]),
                        peers.iter().fold(0, |v, &j| v | input[j]),
                        peers.iter().fold(0, |v, &j| v ^ input[j]),
                    ];
                    let expected = [
                        m as u64,
                        vote as u64,
                        u64::from(vote != 0),
                        u64::from(vote == m),
                        u64::from(vote == 0 || vote == m),
                        if same { executing as u64 } else { 0 },
                        u64::from(same),
                        m as u64,
                        1,
                        peers[0] as u64,
                        u64::from(i == peers[0]),
                        stats[0] as u32 as u64,
                        stats[1] as u32 as u64,
                        stats[2] as u32 as u64,
                        stats[3] as u32 as u64,
                        stats[4] as u32 as u64,
                        stats[5] as u32 as u64,
                        input[peers[0]] as u32 as u64,
                    ];
                    assert_eq!(&out[i * 18..(i + 1) * 18], &expected);
                }
                let mut filtered = [u32::MAX; 32];
                unsafe {
                    algorithm::filtered(filtered.as_mut_ptr(), executing, predicates);
                }
                let members = executing & predicates;
                let expected: u32 = (0..32).filter(|&i| members & (1 << i) != 0).map(|i| i + 1).sum();
                for (lane, &value) in filtered.iter().enumerate() {
                    assert_eq!(value, if members & (1 << lane) != 0 { expected } else { u32::MAX });
                }
            }
        }
    }
}

#[test]
fn unsigned_reductions_and_bitwise_matching_preserve_storage_not_numeric_equality() {
    let values = W::from_fn(|i| if i % 2 == 0 { u32::MAX } else { i });
    unsafe {
        assert_eq!(array(values.reduce_add(W::splat(FULL_MASK))), [Some(240); 32]);
        assert_eq!(array(values.reduce_min(W::splat(FULL_MASK))), [Some(1); 32]);
        assert_eq!(array(values.reduce_max(W::splat(FULL_MASK))), [Some(u32::MAX); 32]);
        assert_eq!(array(values.reduce_and(W::splat(FULL_MASK))), [Some(1); 32]);
        assert_eq!(array(values.reduce_or(W::splat(FULL_MASK))), [Some(u32::MAX); 32]);
        assert_eq!(array(values.reduce_xor(W::splat(FULL_MASK))), [Some(0); 32]);
    }
    let bits = [0u32, 0x80000000, 0x7fc00001, 0x7fc00002];
    let v = W::from_fn(|i| f32::from_bits(bits[i as usize % 4]));
    let matches = unsafe { v.match_any(W::splat(FULL_MASK)) };
    for (i, m) in array(matches).iter().enumerate() {
        assert_eq!(*m, Some(0x11111111 << (i % 4)));
    }
    let equal = W::splat(f32::from_bits(0x7fc01234));
    let (m, p) = unsafe { equal.match_all(W::splat(FULL_MASK)) };
    assert_eq!(array(m), [Some(FULL_MASK); 32]);
    assert_eq!(array(p), [Some(true); 32]);
}

// Independent width-level expected source; does not call the implementation's PTX decoder.
fn expected(lane: usize, w: usize, m: M, b: usize) -> (usize, bool) {
    let base = lane / w * w;
    match m {
        M::Index => (base + b % w, true),
        M::Up => {
            if b <= lane - base {
                (lane - b, true)
            } else {
                (lane, false)
            }
        }
        M::Down => {
            if b < w - (lane - base) {
                (lane + b, true)
            } else {
                (lane, false)
            }
        }
        M::Xor => {
            let p = lane ^ b;
            if p < base + w { (p, true) } else { (lane, false) }
        }
    }
}
fn transport<T: ShuffleValue>() {
    let mask = u64::MAX >> (64 - size_of::<T>() * 8);
    let input = core::array::from_fn::<_, 32, _>(|i| {
        [
            0,
            u64::MAX,
            0x8000000000000000,
            0x7ff0000000000001,
            0xdeadbeef12345678,
            0x7e558001,
        ][i % 6]
            ^ ((i as u64) << 17)
    });
    for width in [1, 2, 4, 8, 16, 32] {
        for mode in [M::Index, M::Up, M::Down, M::Xor] {
            for b in 0..32 {
                let c = (((32 - width) << 8) | if mode == M::Up { 0 } else { 31 }) as u32;
                let mut output = [0u64; 32];
                let mut flags = [0u32; 32];
                unsafe {
                    algorithm::exchange::<T>(
                        input.as_ptr(),
                        [FULL_MASK; 32].as_ptr(),
                        [b as u32; 32].as_ptr(),
                        [c; 32].as_ptr(),
                        output.as_mut_ptr(),
                        flags.as_mut_ptr(),
                        FULL_MASK,
                        mode,
                    );
                }
                for lane in 0..32 {
                    let (peer, p) = expected(lane, width, mode, b);
                    assert_eq!(output[lane], input[peer] & mask);
                    assert_eq!(flags[lane], u32::from(p));
                }
            }
        }
    }
}
#[test]
fn all_types_shuffle_snapshot_widths_boundaries_and_predicates() {
    transport::<u8>();
    transport::<i8>();
    transport::<u16>();
    transport::<i16>();
    transport::<u32>();
    transport::<i32>();
    transport::<u64>();
    transport::<i64>();
    transport::<f32>();
    transport::<f64>();
    transport::<F16>();
    transport::<BF16>();
    transport::<F8E4M3FN>();
    transport::<F8E5M2>();
    transport::<F16x2>();
    transport::<BF16x2>();
    transport::<F8E4M3FNx2>();
    transport::<F8E5M2x2>();
}
#[test]
fn shuffle_controls_and_lane_varying_groups_are_not_scalarized() {
    let values = W::lanes();
    let masks = W::from_fn(|i| if i % 2 == 0 { 0x55555555 } else { 0xaaaaaaaa });
    let sources = W::from_fn(|i| (i + 2) % 32);
    let (v, p) = unsafe { values.shuffle_control(masks, sources, W::splat(31), M::Index) };
    assert_eq!(array(v), core::array::from_fn(|i| Some((i as u32 + 2) % 32)));
    assert_eq!(array(p), [Some(true); 32]);
    // Extra high b/c bits are ignored as PTX specifies; a low clamp returns self.
    let (v, p) = unsafe {
        values.shuffle_control(
            W::splat(FULL_MASK),
            W::from_fn(|i| i + 0x100),
            W::splat(0xabcd0007),
            M::Index,
        )
    };
    for lane in 0..32 {
        assert_eq!(array(v)[lane], Some(lane as u32));
        assert_eq!(array(p)[lane], Some(lane <= 7));
    }
    unsafe {
        masks.sync();
        W::<u32>::from_mask(0, |_| 0).sync();
    }
}
#[test]
fn bad_membership_missing_sources_and_invalid_result_use_are_diagnosed() {
    expect_panic(|| {
        let _ = unsafe { W::lanes().shuffle::<32>(W::splat(0), W::splat(0)) };
    });
    expect_panic(|| {
        let _ = unsafe { W::from_mask(3, |i| i).shuffle::<32>(W::splat(7), W::splat(0)) };
    });
    expect_panic(|| {
        let _ =
            unsafe { W::from_mask(3, |i| i).shuffle::<32>(W::from_fn(|i| if i == 0 { 3 } else { 2 }), W::splat(0)) };
    });
    expect_panic(|| {
        let _ = unsafe { W::from_mask(0x55555555, |i| i).shuffle_xor::<32>(W::splat(0x55555555), W::splat(1)) };
    });
    expect_panic(|| {
        let _ = unsafe { W::from_mask(3, |_| true).any(W::splat(7)) };
    });
    expect_panic(|| unsafe {
        W::from_mask(3, |_| 7u32).sync();
    });
    expect_panic(|| {
        let _ = unsafe { W::from_mask(3, |_| 7u32).elect_first() };
    });
    // An empty domain has no caller and may pass through any collective untouched.
    let empty = W::<u32>::from_mask(0, |_| panic!("inactive closure ran"));
    let out = unsafe { empty.shuffle::<32>(W::splat(0), W::splat(0)) };
    assert_eq!(array(out), [None; 32]);
}

#[test]
fn shared_memory_phases_and_unsigned_groups_have_independent_cpu_oracles() {
    for active in [0u32, 1, 0x7f, 0x80000001, 0x55555555, u32::MAX] {
        let mut memory = [0xababababu32; 32];
        let mut output = [0xababababu32; 32];
        unsafe {
            algorithm::handoff(memory.as_mut_ptr(), output.as_mut_ptr(), active);
        }
        let members: Vec<_> = (0..32).filter(|&i| active & (1 << i) != 0).collect();
        for (position, &lane) in members.iter().enumerate() {
            let peer = members[(position + 1) % members.len()] as u32;
            assert_eq!(
                output[lane],
                (0..17u32).fold(0u32, |s, r| s.wrapping_add(peer ^ (r * 0x12345)))
            );
        }
        for lane in 0..32 {
            if active & (1 << lane) == 0 {
                assert_eq!(output[lane], 0xabababab);
                assert_eq!(memory[lane], 0xabababab);
            }
        }
        let data = core::array::from_fn::<_, 32, _>(|i| [0, u32::MAX, 1, 0x80000000, 17][i % 5]);
        let masks = core::array::from_fn::<_, 32, _>(|i| active & if i % 2 == 0 { 0x55555555 } else { 0xaaaaaaaa });
        let mut out = [0xa5a5a5a5; 32 * 6];
        unsafe {
            algorithm::unsigned(data.as_ptr(), masks.as_ptr(), out.as_mut_ptr(), active);
        }
        for lane in 0..32 {
            if active & (1 << lane) == 0 {
                assert_eq!(&out[lane * 6..lane * 6 + 6], &[0xa5a5a5a5; 6]);
                continue;
            }
            let v: Vec<_> = (0..32)
                .filter(|&i| masks[lane] & (1 << i) != 0)
                .map(|i| data[i])
                .collect();
            assert_eq!(
                &out[lane * 6..lane * 6 + 6],
                &[
                    v.iter().copied().fold(0, u32::wrapping_add),
                    *v.iter().min().unwrap(),
                    *v.iter().max().unwrap(),
                    v.iter().fold(u32::MAX, |a, &b| a & b),
                    v.iter().fold(0, |a, &b| a | b),
                    v.iter().fold(0, |a, &b| a ^ b)
                ]
            );
        }
    }
}

#[test]
fn matching_fixture_and_new_packed_encodings_share_the_bit_contract() {
    fn check<T: ShuffleValue>() {
        let input = core::array::from_fn::<_, 32, _>(|i| (i % 4) as u64);
        let mut output = [0u64; 96];
        unsafe {
            algorithm::matching::<T>(input.as_ptr(), [FULL_MASK; 32].as_ptr(), output.as_mut_ptr(), FULL_MASK);
        }
        for lane in 0..32 {
            assert_eq!(
                &output[lane * 3..lane * 3 + 3],
                &[(0x11111111u32 << (lane % 4)) as u64, 0, 0]
            );
        }
    }
    check::<clumsy_compute::F8E4M3FNx4>();
    check::<clumsy_compute::F8E5M2x4>();
    check::<clumsy_compute::F4E2M1FNx2>();
    check::<clumsy_compute::F4E2M1FNx4>();
    check::<clumsy_compute::F8E8M0FNU>();
}
