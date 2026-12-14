#![cfg(feature = "alloc")]
use clumsy_compute::{
    Axes,
    DynLayout,
    Layout,
    LayoutError,
    Strided,
};

const INLINE_RANK: usize = clumsy_compute::clumsy_config_literal!("clumsy.layout.inline_rank", [0..=255], 6);

#[test]
#[cfg(target_pointer_width = "64")]
fn metadata_keeps_wide_counts_and_offsets() {
    let l = DynLayout::contiguous(&[65536, 65536]).unwrap();
    assert_eq!(l.is_inline(), INLINE_RANK >= 2);
    assert_eq!(l.numel() as u64, 1u64 << 32);
    assert_eq!(l.span_elements(), l.numel());
    assert_eq!(l.offset(&[65535, 65535]).unwrap() as u64, (1u64 << 32) - 1);
    assert_eq!(l.dims().collect::<Vec<_>>(), [65536, 65536]);
    assert_eq!(l.strides().collect::<Vec<_>>(), [65536, 1]);
    let l = DynLayout::strided(&[3, 2], &[u32::MAX as usize, 1]).unwrap();
    assert_eq!(l.is_inline(), INLINE_RANK >= 2);
    assert_eq!(l.offset(&[2, 1]).unwrap() as u64, 2 * u32::MAX as u64 + 1);
    println!(
        "DYNAMIC_LAYOUT bytes={} alignment={}",
        size_of::<DynLayout>(),
        align_of::<DynLayout>()
    );
}

#[test]
#[cfg(target_pointer_width = "64")]
fn wide_and_high_rank_use_real_fallback_without_truncation() {
    let wide = u32::MAX as usize + 1;
    let l = DynLayout::strided(&[2, 2], &[wide, 1]).unwrap();
    assert!(!l.is_inline());
    assert_eq!(l.offset(&[1, 1]).unwrap(), wide + 1);
    assert_eq!(l.clone(), l);
    let dims = [1; INLINE_RANK + 1];
    let l = DynLayout::contiguous(&dims).unwrap();
    assert!(!l.is_inline());
    assert_eq!(l.rank(), INLINE_RANK + 1);
    assert_eq!(l.offset(&[0; INLINE_RANK + 1]).unwrap(), 0);
    let wide_dim = DynLayout::contiguous(&[wide]).unwrap();
    assert!(!wide_dim.is_inline());
    assert_eq!(wide_dim.dim(0), wide);
}

#[test]
fn independent_coordinate_oracle_for_pitches_permutations_and_broadcasts() {
    for rank in 0..=7 {
        let dims: Vec<usize> = (0..rank).map(|i| if i % 3 == 2 { 1 } else { 2 }).collect();
        let strides: Vec<usize> = (0..rank).map(|i| 3usize.pow(i as u32)).collect();
        let contiguous = DynLayout::contiguous(&dims).unwrap();
        assert_eq!(contiguous.is_inline(), rank <= INLINE_RANK);
        let l = DynLayout::strided(&dims, &strides).unwrap();
        assert_eq!(l.is_inline(), rank <= INLINE_RANK);
        let axes: Vec<usize> = (0..rank).rev().collect();
        let p = l.permute(&axes).unwrap();
        assert_eq!(p.is_inline(), rank <= INLINE_RANK);
        assert_eq!(p.permute(&axes).unwrap(), l);
        for linear in 0..l.numel() {
            let mut q = linear;
            let mut coord = vec![0; rank];
            for i in (0..rank).rev() {
                coord[i] = q % dims[i];
                q /= dims[i];
            }
            let expected: usize = coord.iter().zip(&strides).map(|(&c, &s)| c * s).sum();
            assert_eq!(contiguous.offset(&coord).unwrap(), linear);
            assert_eq!(l.offset(&coord).unwrap(), expected);
            coord.reverse();
            assert_eq!(p.offset(&coord).unwrap(), expected);
        }
    }
    let broadcast = DynLayout::strided(&[10, 3], &[0, 1]).unwrap();
    assert_eq!(broadcast.numel(), 30);
    assert_eq!(broadcast.span_elements(), 3);
    assert!(!broadcast.is_contiguous());
    let singleton = DynLayout::strided(&[2, 1, 3], &[3, usize::MAX, 1]).unwrap();
    assert!(singleton.is_contiguous());
    assert_eq!(singleton.span_elements(), 6);
}

#[test]
fn scalar_empty_overflow_and_invalid_domains_are_distinct() {
    let s = DynLayout::contiguous(&[]).unwrap();
    assert_eq!((s.numel(), s.span_elements(), s.offset(&[])), (1, 1, Ok(0)));
    let e = DynLayout::contiguous(&[usize::MAX, 0, usize::MAX]).unwrap();
    assert_eq!((e.numel(), e.span_elements()), (0, 0));
    assert!(e.is_contiguous());
    assert_eq!(e.offset(&[0, 0, 0]), Err(LayoutError::CoordinateOutOfBounds));
    assert!(DynLayout::strided(&[0, usize::MAX], &[usize::MAX; 2]).is_ok());
    assert_eq!(
        DynLayout::contiguous(&[usize::MAX, 2]),
        Err(LayoutError::ArithmeticOverflow)
    );
    assert_eq!(
        DynLayout::strided(&[2], &[usize::MAX]),
        Err(LayoutError::ArithmeticOverflow)
    );
    assert_eq!(DynLayout::strided(&[2, 3], &[1]), Err(LayoutError::RankMismatch));
    let l = DynLayout::contiguous(&[2, 3]).unwrap();
    assert_eq!(l.offset(&[1]), Err(LayoutError::RankMismatch));
    assert_eq!(l.offset(&[2, 0]), Err(LayoutError::CoordinateOutOfBounds));
    assert_eq!(l.permute(&[0, 0]), Err(LayoutError::InvalidPermutation));
    assert_eq!(l.permute(&[1, 2]), Err(LayoutError::InvalidPermutation));
    assert_eq!(l.reshape(&[7]), Err(LayoutError::IncompatibleReshape));
    assert_eq!(
        l.permute(&[1, 0]).unwrap().reshape(&[6]),
        Err(LayoutError::IncompatibleReshape)
    );
    assert_eq!(l.reshape(&[6]).unwrap().numel(), 6);
}

#[test]
fn owned_dynamic_borrows_use_the_existing_kernel_layout_trait() {
    fn facts<L: Layout>(l: L) -> (usize, usize, usize, bool) {
        (l.rank(), l.numel(), l.stride(0), l.is_contiguous())
    }
    let fixed = Strided::new([2, 3], [4, 1]);
    let dynamic = DynLayout::strided(fixed.dims(), fixed.strides()).unwrap();
    assert_eq!(facts(fixed), facts(&dynamic));
    let axes = Layout::dimensions::<0>(&&dynamic);
    let mut visited = Vec::new();
    axes.reverse(|axis, size| visited.push((axis, size)));
    assert_eq!(visited, [(1, 3), (0, 2)]);
}

#[test]
fn reduction_shapes_reuse_dynamic_metadata() {
    let input = DynLayout::strided(&[2, 3, 4], &[1, 8, 2]).unwrap();
    let kept = input.reduced(&[0, 2], true).unwrap();
    let removed = input.reduced(&[0, 2], false).unwrap();
    assert_eq!(kept, DynLayout::contiguous(&[1, 3, 1]).unwrap());
    assert_eq!(removed, DynLayout::contiguous(&[3]).unwrap());
    assert_eq!(DynLayout::contiguous(&kept).unwrap(), kept);
    assert_eq!(kept.reshape(&removed).unwrap(), removed);
    let dims = vec![1, 3, 1];
    assert_eq!(DynLayout::contiguous(&dims).unwrap(), kept);
    assert_eq!(kept.reshape(&dims.into_boxed_slice()).unwrap(), kept);
    assert_eq!(input.reduced(&[3], false), Err(LayoutError::AxisOutOfBounds));
    assert_eq!(input.reduced(&[1, 1], false), Err(LayoutError::InvalidPermutation));
    let empty = DynLayout::contiguous(&[usize::MAX, 0, usize::MAX]).unwrap();
    assert_eq!(empty.reduced(&[1], false), Err(LayoutError::ArithmeticOverflow));
    assert_eq!(empty.reduced(&[0, 2], false).unwrap().numel(), 0);
    let high = DynLayout::contiguous(&[2; 9]).unwrap().reduced(&[0, 8], false).unwrap();
    assert_eq!(high.dims().collect::<Vec<_>>(), [2; 7]);
}
