use clumsy_compute::{
    Layout,
    element::offsets,
};

#[test]
fn bounded_reverse_and_offsets_visit_only_active_axes() {
    let dims = [2u32, 3, 4, 5];
    let lhs = [80u32, 20, 6, 1];
    let rhs = [0u32, 7, 2, 0];
    for rank in 0..=4 {
        let len = dims[..rank].iter().map(|&d| d as usize).product();
        let domain = (len, (rank, &dims), (rank, &lhs));
        let mut visited = Vec::new();
        unsafe {
            domain.reverse_dimensions_unchecked(|axis, dim| visited.push((axis, dim)));
        }
        assert_eq!(
            visited,
            (0..rank)
                .rev()
                .map(|axis| (axis, dims[axis] as usize))
                .collect::<Vec<_>>()
        );
        for index in 0..len {
            let mut rem = index;
            let mut expected = [0usize; 2];
            for axis in (0..rank).rev() {
                let coord = rem % dims[axis] as usize;
                rem /= dims[axis] as usize;
                expected[0] += coord * lhs[axis] as usize;
                expected[1] += coord * rhs[axis] as usize;
            }
            assert_eq!(
                offsets(index, &domain, |axis| [lhs[axis] as usize, rhs[axis] as usize]),
                Some(expected)
            );
        }
    }
    let invalid = (1, (5, &dims), (5, &lhs));
    assert_eq!(offsets(0, &invalid, |_| [0]), None);
}

#[test]
fn checked_overflow_remains_an_early_failure() {
    let dims = [2usize, 2, 2];
    let strides = [1usize, usize::MAX, 1];
    let domain = (8, (3, &dims), (3, &strides));
    let mut visited = Vec::new();
    assert_eq!(
        offsets(7, &domain, |axis| {
            visited.push(axis);
            [strides[axis]]
        }),
        None
    );
    assert_eq!(visited, [2, 1]);
}
