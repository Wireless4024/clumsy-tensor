use clumsy_compute::element::{
    Dense4,
    Strides4,
};

#[test]
fn dense_coordinates_follow_forward_nested_domains() {
    for inner in [[2, 3, 5], [4, 1, 7], [1, 1, 1], [1, 5, 1]] {
        let dense = unsafe { Dense4::new_unchecked(inner) };
        assert_eq!(dense.inner(), inner);
        let mut index = 0;
        for outer in 0..3 {
            for channel in 0..inner[0] {
                for y in 0..inner[1] {
                    for x in 0..inner[2] {
                        assert_eq!(dense.unravel(index), [outer, channel, y, x]);
                        index += 1;
                    }
                }
            }
        }
    }
    let scalar_planes = unsafe { Dense4::new_unchecked([1; 3]) };
    assert_eq!(scalar_planes.unravel(usize::MAX), [usize::MAX, 0, 0, 0]);
    let wide = unsafe { Dense4::new_unchecked([usize::MAX, usize::MAX, 1]) };
    assert_eq!(wide.unravel(usize::MAX), [0, 1, 0, 0]);
}

#[test]
fn physical_offsets_preserve_pitches_and_zero_strides() {
    let strides = Strides4::new([101, 1, 17, 3]);
    for b in 0..2 {
        for c in 0..2 {
            for y in 0..3 {
                for x in 0..4 {
                    assert_eq!(strides.offset([b, c, y, x]), 101 * b + c + 17 * y + 3 * x);
                }
            }
        }
    }
    let line = Strides4::new([53, 1, 0, 6]);
    assert_eq!(line.offset([2, 3, usize::MAX, 4]), 133);
    assert_eq!(line.get(2), 0);
}

#[test]
#[cfg(target_pointer_width = "64")]
fn physical_offsets_do_not_narrow_before_products() {
    let stride = 1usize << 33;
    let strides = Strides4::new([stride, 3, 0, 2]);
    assert_eq!(strides.offset([3, 2, 7, 5]), 3 * stride + 16);
}
