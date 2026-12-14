#![feature(stmt_expr_attributes)]
use clumsy_compute::{
    memory::Global,
    subgroup::{
        ShuffleValue,
        SubgroupValue as V,
        SubgroupWidth,
        Width,
    },
};
#[path = "common/subgroup_width.rs"]
mod algorithm;
const GUARD: u64 = 0xfeedfacecafebeef;
#[test]
fn omitted_widths_keep_the_host_oracle_at_32() {
    assert_eq!(clumsy_compute::subgroup::DEFAULT_LANES, 32);
    assert_eq!(V::<u32>::LANES, 32);
    assert_eq!(V::<u32>::FULL_MASK, u32::MAX);
    assert_eq!(clumsy_compute::memory::TiledCopy::<u64, 2, 8>::new([2, 64]).rounds(), 2);
    let mut output = vec![GUARD; 2 * 32 * 4 + 2];
    unsafe {
        algorithm::default_width(Global::from(&mut output[1..]));
    }
    for w in 0..2 {
        for l in 0..32 {
            assert_eq!(
                &output[1 + (w * 32 + l) * 4..1 + (w * 32 + l + 1) * 4],
                &[w as u64, l as u64, 0x80000001, (l ^ 16) as u64]
            );
        }
    }
    assert_eq!(output[0], GUARD);
    assert_eq!(*output.last().unwrap(), GUARD);
}
#[test]
fn static_prefixes_preserve_native_extent_and_initializer_domain() {
    fn check<const N: usize, const ACTIVE: usize>()
    where
        Width<N>: SubgroupWidth,
    {
        let visits = std::cell::Cell::new(0usize);
        let mut output = [None; N];
        V::<_, N>::from_prefix::<ACTIVE>(|lane| {
            assert!((lane as usize) < ACTIVE);
            visits.set(visits.get() + 1);
            lane
        })
        .for_each(|lane, value| output[lane as usize] = Some(value));
        assert_eq!(visits.get(), ACTIVE);
        assert_eq!(
            output,
            core::array::from_fn(|lane| if lane < ACTIVE { Some(lane as u32) } else { None })
        );
        let mut splats = [None; N];
        V::<u32, N>::splat_prefix::<ACTIVE>(7).for_each(|lane, value| splats[lane as usize] = Some(value));
        assert_eq!(
            splats,
            core::array::from_fn(|lane| if lane < ACTIVE { Some(7) } else { None })
        );
    }
    check::<32, 0>();
    check::<32, 32>();
    check::<64, 0>();
    check::<64, 32>();
    check::<64, 64>();
}
#[test]
fn shuffle_folds_preserve_domains_and_supplied_arithmetic_order() {
    fn check<const N: usize, const ACTIVE: usize>()
    where
        Width<N>: SubgroupWidth,
    {
        let input = core::array::from_fn::<_, N, _>(|lane| [1e20f32, 1., -1e20, 1.][lane % 4]);
        let mask = Width::<N>::mask_from_bits(((1u128 << ACTIVE) - 1) as u64);
        let members = V::<_, N>::splat_prefix::<ACTIVE>(mask);
        let cases: &[(bool, &[u32])] = &[
            (true, &[1, 2, 4, 8, 16]),
            (true, &[16, 8, 4, 2, 1]),
            (true, &[2, 1]),
            (false, &[16, 8, 4, 2, 1]),
            (true, &[]),
        ];
        for &(xor, offsets) in cases {
            let mut expected = input;
            for &offset in offsets {
                let previous = expected;
                for lane in 0..ACTIVE {
                    let peer = if xor {
                        lane ^ offset as usize
                    } else {
                        let next = lane + offset as usize;
                        if next / 32 == lane / 32 { next } else { lane }
                    };
                    expected[lane] = previous[lane] + previous[peer];
                }
            }
            let value = V::<_, N>::from_prefix::<ACTIVE>(|lane| input[lane as usize]);
            let first = offsets.first().copied().unwrap_or(0);
            let next = |offset| {
                if first == 1 {
                    if offset < 16 { offset * 2 } else { 0 }
                } else {
                    offset / 2
                }
            };
            let result = unsafe {
                if xor {
                    value.fold_shuffle_xor::<32>(members, first, next, |a, b| a + b)
                } else {
                    value.fold_shuffle_down::<32>(members, first, next, |a, b| a + b)
                }
            };
            let mut actual = [None; N];
            result.for_each(|lane, value| actual[lane as usize] = Some(value.to_bits()));
            assert_eq!(
                actual,
                core::array::from_fn(|lane| if lane < ACTIVE {
                    Some(expected[lane].to_bits())
                } else {
                    None
                })
            );
        }
    }
    check::<32, 32>();
    check::<64, 32>();
    check::<64, 64>();
}

fn full<const N: usize>() -> u64
where
    Width<N>: SubgroupWidth,
{
    Width::<N>::mask_bits(Width::<N>::FULL_MASK)
}
fn domains<const N: usize>() -> [u64; 9]
where
    Width<N>: SubgroupWidth,
{
    let f = full::<N>();
    [
        0,
        f,
        1,
        1 << (N - 1),
        1 | (1 << (N - 1)),
        f & (u64::MAX << (N / 2)),
        f & 0xffff_ffff,
        f & 0xaaaaaaaaaaaaaaaa,
        f & 0x8000000180000001,
    ]
}
fn exchange<T: ShuffleValue, const N: usize, const S: u32>()
where
    Width<N>: SubgroupWidth,
{
    let input: Vec<_> = (0..N)
        .map(|l| 0x9e3779b9u64.wrapping_mul(l as u64 + 1).rotate_left(19))
        .collect();
    let bits = u64::MAX >> (64 - size_of::<T>() * 8);
    for mode in 0..4 {
        for case in 0..7 {
            let operands: Vec<_> = (0..N)
                .map(|l| match case {
                    0 => 0,
                    1 => 1,
                    2 => N as u32 / 2,
                    3 => N as u32 - 1,
                    4 => N as u32,
                    5 => u32::MAX,
                    _ => l as u32 ^ (N as u32 / 2),
                })
                .collect();
            let mut output = vec![GUARD; N + 2];
            unsafe {
                algorithm::exchange::<T, N, S>(
                    Global::from(&input[..]),
                    Global::from(&operands[..]),
                    Global::from(&mut output[1..]),
                    Width::<N>::FULL_MASK,
                    mode,
                );
            }
            for l in 0..N {
                let b = operands[l] as usize % N;
                let base = l / (S as usize) * S as usize;
                let end = base + S as usize;
                let peer = match mode {
                    0 => base + b % (S as usize),
                    1 => {
                        if b <= l - base {
                            l - b
                        } else {
                            l
                        }
                    }
                    2 => {
                        if l + b < end {
                            l + b
                        } else {
                            l
                        }
                    }
                    _ => {
                        if l ^ b < end {
                            l ^ b
                        } else {
                            l
                        }
                    }
                };
                assert_eq!(
                    output[l + 1],
                    input[peer] & bits,
                    "N={N} S={S} mode={mode} case={case} lane={l}"
                );
            }
            assert_eq!(output[0], GUARD);
            assert_eq!(output[N + 1], GUARD);
        }
    }
}
#[test]
fn shuffle_uses_native_extent_and_preserves_both_words() {
    macro_rules! go {
        ($n:literal,$s:literal) => {
            exchange::<u64, $n, $s>();
            exchange::<i8, $n, $s>();
            exchange::<f64, $n, $s>();
        };
    }
    go!(32, 1);
    go!(32, 2);
    go!(32, 4);
    go!(32, 8);
    go!(32, 16);
    go!(32, 32);
    go!(64, 1);
    go!(64, 2);
    go!(64, 4);
    go!(64, 8);
    go!(64, 16);
    go!(64, 32);
    go!(64, 64);
}
fn groups<T: ShuffleValue, const N: usize, const S: u32>()
where
    Width<N>: SubgroupWidth,
{
    let input: Vec<i32> = (0..N)
        .map(|l| match l % 5 {
            0 => i32::MIN,
            1 => i32::MAX,
            _ => l as i32 * 1234567 - 45000000,
        })
        .collect();
    let bits = u64::MAX >> (64 - size_of::<T>() * 8);
    for executing in domains::<N>() {
        for family in 0..5 {
            let keys:Vec<u64>=(0..N).map(|l|match family {
            0=>7,1=>l as u64,2=>(l%3) as u64,3=>((l%3) as u64)<<32,
            _=>[0,0x80000000,0x7fc00001,0x7fc00002,0x8000000000000000,0x7ff8000000000001,0x7ff8000000000002][l%7],
        } & bits).collect();
            let predicates = 0xa5a5a5a5a5a5a5a5 & full::<N>();
            let mut output = vec![GUARD; N * 18 + 2];
            unsafe {
                algorithm::groups::<T, N, S>(
                    Global::from(&keys[..]),
                    Global::from(&input[..]),
                    predicates,
                    Global::from(&mut output[1..]),
                    Width::<N>::mask_from_bits(executing),
                );
            }
            for l in 0..N {
                if executing & (1 << l) == 0 {
                    assert!(output[1 + l * 18..1 + (l + 1) * 18].iter().all(|v| *v == GUARD));
                    continue;
                }
                let peers: Vec<_> = (0..N)
                    .filter(|&p| executing & (1 << p) != 0 && keys[p] == keys[l])
                    .collect();
                let m = peers.iter().fold(0u64, |m, &p| m | (1 << p));
                let votes = m & predicates;
                let all = m == executing;
                let sum = peers.iter().fold(0i32, |s, &p| s.wrapping_add(input[p]));
                let lo = peers.iter().map(|&p| input[p]).min().unwrap();
                let hi = peers.iter().map(|&p| input[p]).max().unwrap();
                let and = peers.iter().fold(-1i32, |s, &p| s & input[p]);
                let or = peers.iter().fold(0i32, |s, &p| s | input[p]);
                let xor = peers.iter().fold(0i32, |s, &p| s ^ input[p]);
                let want = [
                    m,
                    votes,
                    u64::from(votes != 0),
                    u64::from(votes == m),
                    u64::from(votes == 0 || votes == m),
                    if all { executing } else { 0 },
                    u64::from(all),
                    m,
                    1,
                    peers[0] as u64,
                    u64::from(l == peers[0]),
                    sum as u32 as u64,
                    lo as u32 as u64,
                    hi as u32 as u64,
                    and as u32 as u64,
                    or as u32 as u64,
                    xor as u32 as u64,
                    input[peers[0]] as u32 as u64,
                ];
                assert_eq!(
                    &output[1 + l * 18..1 + (l + 1) * 18],
                    &want,
                    "N={N} family={family} executing={executing:#x} lane={l}"
                );
            }
            assert_eq!(output[0], GUARD);
            assert_eq!(output[N * 18 + 1], GUARD);
        }
    }
}
#[test]
fn sparse_and_disjoint_groups_keep_upper_bits_and_storage_equality() {
    groups::<u64, 32, 32>();
    groups::<i8, 32, 32>();
    groups::<f32, 32, 32>();
    groups::<f64, 32, 32>();
    groups::<u64, 64, 64>();
    groups::<i8, 64, 64>();
    groups::<f32, 64, 64>();
    groups::<f64, 64, 64>();
}
fn phases<const N: usize>()
where
    Width<N>: SubgroupWidth,
{
    let sentinel = 0xdeadbeefu32;
    let input: Vec<_> = (0..N)
        .map(|l| if l % 2 == 0 { u32::MAX - l as u32 } else { l as u32 })
        .collect();
    for executing in domains::<N>() {
        let masks: Vec<_> = (0..N)
            .map(|l| (0..N).filter(|&p| p % 3 == l % 3).fold(0u64, |m, p| m | (1 << p)) & executing)
            .collect();
        let mut scratch = vec![sentinel; N + 2];
        let mut output = vec![sentinel; N + 2];
        let mut unsigned = vec![sentinel; N * 6 + 2];
        unsafe {
            algorithm::handoff::<N>(
                Global::from(&mut scratch[1..]),
                Global::from(&masks[..]),
                Global::from(&mut output[1..]),
                Width::<N>::mask_from_bits(executing),
            );
            algorithm::unsigned::<N>(
                Global::from(&input[..]),
                Global::from(&masks[..]),
                Global::from(&mut unsigned[1..]),
                Width::<N>::mask_from_bits(executing),
            );
        }
        for l in 0..N {
            if executing & (1 << l) == 0 {
                assert_eq!(scratch[l + 1], sentinel);
                assert_eq!(output[l + 1], sentinel);
                assert!(unsigned[1 + l * 6..1 + (l + 1) * 6].iter().all(|v| *v == sentinel));
                continue;
            }
            let peers: Vec<_> = (0..N)
                .filter(|&p| p % 3 == l % 3 && executing & (1 << p) != 0)
                .collect();
            let peer = peers[(peers.iter().position(|&p| p == l).unwrap() + 1) % peers.len()];
            let want = (0..17).map(|r| peer as u32 ^ (r * 0x12345)).sum::<u32>();
            assert_eq!(output[l + 1], want);
            assert_eq!(scratch[l + 1], l as u32 ^ (16 * 0x12345));
            let sum = peers.iter().fold(0u32, |a, &p| a.wrapping_add(input[p]));
            let lo = peers.iter().map(|&p| input[p]).min().unwrap();
            let hi = peers.iter().map(|&p| input[p]).max().unwrap();
            let and = peers.iter().fold(u32::MAX, |a, &p| a & input[p]);
            let or = peers.iter().fold(0, |a, &p| a | input[p]);
            let xor = peers.iter().fold(0, |a, &p| a ^ input[p]);
            assert_eq!(&unsigned[1 + l * 6..1 + (l + 1) * 6], &[sum, lo, hi, and, or, xor]);
        }
        for v in [&scratch, &output, &unsigned] {
            assert_eq!(v[0], sentinel);
            assert_eq!(*v.last().unwrap(), sentinel);
        }
        let predicates = 0xa5a5a5a5a5a5a5a5;
        output.fill(sentinel);
        unsafe {
            algorithm::filtered::<N>(
                Global::from(&mut output[1..]),
                Width::<N>::mask_from_bits(executing),
                predicates,
            );
        }
        let selected = executing & predicates;
        let sum = (0..N)
            .filter(|l| selected & (1 << l) != 0)
            .map(|l| l as u32 + 1)
            .sum::<u32>();
        for l in 0..N {
            assert_eq!(output[l + 1], if selected & (1 << l) != 0 { sum } else { sentinel });
        }
    }
    let mut scratch = vec![sentinel; 3 * N + 2];
    let mut output = vec![sentinel; 3 * N + 2];
    unsafe {
        algorithm::phases::<N>(Global::from(&mut scratch[1..]), Global::from(&mut output[1..]));
    }
    for w in 0..3 {
        for l in 0..N {
            assert_eq!(output[1 + w * N + l], (100 * ((w + 17) % 3) + l + 17) as u32);
        }
    }
    assert_eq!(output[0], sentinel);
    assert_eq!(*output.last().unwrap(), sentinel);
    assert_eq!(scratch[0], sentinel);
    assert_eq!(*scratch.last().unwrap(), sentinel);
}
#[test]
fn width_specific_masks_restrictions_and_publication_phases() {
    phases::<32>();
    phases::<64>();
}
fn selected_stores<const N: usize>()
where
    Width<N>: SubgroupWidth,
{
    let input = (0..N).map(|l| 0x9876543200000000u64 + l as u64).collect::<Vec<_>>();
    for executing in domains::<N>() {
        for predicates in [0, u64::MAX, 0xaaaaaaaaaaaaaaaa] {
            for selected in [0, N / 2, N - 1] {
                let mut output = vec![GUARD; N + 4];
                unsafe {
                    algorithm::lanes::<N>(
                        Global::from(&input[..]),
                        Global::from(&mut output[1..]),
                        Width::<N>::mask_from_bits(executing),
                        predicates,
                        selected as u32,
                    );
                }
                for l in 0..N {
                    let want = if executing & (1 << l) == 0 {
                        GUARD
                    } else if predicates & (1 << l) != 0 {
                        input[l] ^ 0x123456789abcdef0
                    } else {
                        input[l].wrapping_add(0x3141592653589793)
                    };
                    assert_eq!(output[l + 1], want);
                }
                assert_eq!(&output[N + 1..N + 3], &[input[selected]; 2]);
                assert_eq!(output[0], GUARD);
                assert_eq!(*output.last().unwrap(), GUARD);
            }
        }
    }
}
#[test]
fn selected_operands_and_stores_use_generic_memory() {
    selected_stores::<32>();
    selected_stores::<64>();
}
#[test]
fn packed_control_fixture_preserves_self_and_predicate_boundaries() {
    let input = core::array::from_fn::<_, 32, _>(|l| 0x1234567800000000u64 + l as u64);
    for mode in 0..4 {
        let operands = core::array::from_fn::<_, 32, _>(|l| (31u64 << 32) | if mode == 0 { l as u64 } else { 0 });
        let mut output = [GUARD; 66];
        unsafe {
            algorithm::controlled::<u64>(
                Global::from(&input),
                Global::from(&operands),
                Global::from(&mut output[1..]),
                u32::MAX,
                mode,
            );
        }
        for l in 0..32 {
            assert_eq!(output[1 + 2 * l], input[l]);
            assert_eq!(output[2 + 2 * l], u64::from(mode != 1 || l == 31));
        }
        assert_eq!(output[0], GUARD);
        assert_eq!(output[65], GUARD);
    }
}
#[test]
fn invalid_wave64_membership_is_diagnosed_and_empty_values_do_nothing() {
    let last = 1u64 << 63;
    let m = V::<_, 64>::from_mask(last, |_| last);
    let (index, leader) = unsafe { m.elect_first() };
    index.for_each(|l, x| assert_eq!((l, x), (63, 63)));
    leader.for_each(|_, x| assert!(x));
    let missing = std::panic::catch_unwind(|| unsafe {
        V::<_, 64>::from_mask(last, |_| 7u32).reduce_add(V::<_, 64>::splat(last | 1))
    });
    assert!(missing.is_err());
    let empty = V::<_, 64>::from_mask(0, |_| panic!("empty initializer"));
    empty.for_each(|_, (): ()| panic!("empty store"));
}
