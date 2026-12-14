use clumsy_compute::{
    Axes,
    Layout,
    Strided,
};

#[test]
fn an_empty_axis_list_is_a_scalar_not_an_empty_tensor() {
    let scalar_axes: [usize; 0] = [];
    let zero_extent_axes = [0usize, 3];
    assert!(Axes::is_empty(&scalar_axes));
    assert!(!Axes::is_empty(&zero_extent_axes));
    assert_eq!(Strided::new(scalar_axes, []).numel(), 1);
    assert_eq!(Strided::new(zero_extent_axes, [3, 1]).numel(), 0);
    assert!(Strided::new(zero_extent_axes, [17, 2]).is_contiguous());

    let borrowed: &[u32] = &[];
    assert!(Axes::is_empty(&borrowed));
    let borrowed: &[u32] = &[0];
    assert!(!Axes::is_empty(&borrowed));
}
