use clumsy_compute::{
    element::packet::{
        Axes,
        Dividers,
    },
    memory::Global,
};

#[test]
fn packet_sizes_preserve_inline_and_external_storage_policies() {
    if usize::BITS == 64 {
        assert_eq!(size_of::<Axes<4>>(), 104);
        assert_eq!(size_of::<Axes<5>>(), 128);
        assert_eq!(size_of::<Axes<6>>(), 152);
        assert_eq!(size_of::<Axes<2, 4>>(), 40);
        assert_eq!(size_of::<Axes<4, 0>>(), 16);
    }
}

#[test]
fn count_and_span_admission_remain_distinct() {
    let wide_offset = Axes::<4>::inline(&[2], [&[u32::MAX]], Dividers::Count);
    assert!(wide_offset.has_dividers());
    assert!(!wide_offset.has_narrow_dividers());
    assert!(Axes::<4>::inline(&[2], [&[1]], Dividers::CountAndSpans).has_narrow_dividers());
    let narrow = Axes::<4>::inline(&[2], [&[u32::MAX]], Dividers::CountAndSpans);
    assert!(!narrow.has_dividers());
    let wide_count = Axes::<4>::inline(&[u32::MAX], [&[0]], Dividers::Count);
    assert!(!wide_count.has_dividers());
    assert!(!wide_offset.without_dividers().has_dividers());
    assert!(!Axes::<2, 4>::inline(&[3, 5], [&[7, 1]], Dividers::None).has_dividers());
    // Extra stride planes must never masquerade as prepared multipliers.
    let ordinary = Axes::<5>::inline(&[2], [&[1], &[1], &[1], &[1]], Dividers::None);
    assert!(!ordinary.has_dividers());
    assert!(!ordinary.has_narrow_dividers());
    assert_eq!(ordinary.rank(), 1);
    assert_eq!(unsafe { ordinary.without_dividers().offsets::<4>(1, 2) }, [1; 4]);
}

#[test]
fn inline_and_external_share_joint_projection_without_value_loads() {
    let words = [3u64, 5, 1, 7, 0, 2, 2, 8];
    let external = Axes::<6>::external(Global::new(words.as_ptr()), 2);
    let inline = Axes::<6>::inline(&[3, 5], [&[1, 7], &[0, 2], &[2, 8]], Dividers::CountAndSpans);
    let mut at = 0;
    for outer in 0..3 {
        for inner in 0..5 {
            let expected = [outer + 7 * inner, 2 * inner, 2 * outer + 8 * inner];
            assert_eq!(unsafe { external.offsets::<3>(at, 15) }, expected);
            assert_eq!(unsafe { inline.offsets::<3>(at, 15) }, expected);
            at += 1;
        }
    }
    let replacement = [3u64, 5, 7, 1, 0, 0, 14, 2];
    let rebound = external.with_metadata(Global::new(replacement.as_ptr()));
    assert_eq!(unsafe { rebound.offsets::<3>(7, 15) }, [9, 0, 18]);
    assert!(!external.has_dividers());
}

#[test]
fn prepared_admission_discards_singletons_before_stride_checks() {
    let words = [
        1,
        3,
        1,
        5,
        u64::MAX,
        1,
        u64::MAX,
        7,
        u64::MAX,
        0,
        u64::MAX,
        2,
        u64::MAX,
        2,
        u64::MAX,
        8,
    ];
    let packet = Axes::<6>::try_prepared::<3>(&words, 4, 15).unwrap();
    assert_eq!(packet.rank(), 2);
    assert!(packet.has_dividers());
    assert_eq!(unsafe { packet.offsets::<3>(7, 15) }, [15, 4, 18]);
    assert!(Axes::<6>::try_prepared::<3>(&words, 4, 16).is_none());
    assert!(Axes::<6>::try_prepared::<3>(&words, 4, 0).is_none());
}

#[test]
fn flat_and_scalar_external_domains_do_not_read_metadata() {
    let flat = Axes::<4, 0>::flat();
    assert_eq!(unsafe { flat.offsets::<3>(7, 9) }, [7; 3]);
    let scalar = Axes::<4, 0>::external(Global::new(core::ptr::null()), 0);
    assert_eq!(unsafe { scalar.offsets::<3>(0, 1) }, [0; 3]);
    assert_eq!(unsafe { scalar.external_planes::<4>() }, [&[]; 4]);
    assert!(flat.with_metadata(Global::new(core::ptr::null())).is_contiguous());
}
