use clumsy_compute::element::window::Axis;

#[test]
fn forward_and_inverse_match_independent_signed_coordinates() {
    for stride in 1..=4 {
        for dilation in 1..=3 {
            for padding in 0..5 {
                let axis = unsafe { Axis::new_unchecked(stride, dilation, padding) };
                for bound in 0..9 {
                    for position in 0..15 {
                        for tap in 0..4 {
                            let signed = (position * stride + tap * dilation) as i128 - padding as i128;
                            let want = (0..bound as i128).contains(&signed).then_some(signed as usize);
                            assert_eq!(axis.source_of(position, tap, bound), want);
                            let want = (0..bound).find(|&out| {
                                (out * stride + tap * dilation) as i128 - padding as i128 == position as i128
                            });
                            assert_eq!(axis.output_of(position, tap, bound), want);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn checked_lengths_count_full_windows_and_cropped_expansions() {
    for input in 0..7 {
        for kernel in 1..5 {
            for stride in 1..4 {
                for dilation in 1..4 {
                    for before in 0..4 {
                        for after in 0..4 {
                            let axis = unsafe { Axis::new_unchecked(stride, dilation, before) };
                            let effective = Axis::effective_kernel(kernel, dilation).unwrap();
                            let padded = input + before + after;
                            let windows = (0..=padded)
                                .filter(|&out| (0..kernel).all(|tap| out * stride + tap * dilation < padded))
                                .count();
                            assert_eq!(axis.checked_output_len(input, effective, after), Some(windows));
                            for extra in 0..3 {
                                let want = if input == 0 {
                                    0
                                } else {
                                    let end = (input as i128 - 1) * stride as i128
                                        + (kernel as i128 - 1) * dilation as i128
                                        + 1
                                        + extra as i128;
                                    (end - before as i128 - after as i128).max(0) as usize
                                };
                                assert_eq!(axis.checked_transposed_len(input, effective, after, extra), Some(want));
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn checked_lengths_keep_overflow_distinct_from_empty_and_crop() {
    let plain = unsafe { Axis::new_unchecked(1, 1, 0) };
    assert_eq!(Axis::effective_kernel(0, 1), None);
    assert_eq!(Axis::effective_kernel(usize::MAX, 1), Some(usize::MAX));
    assert_eq!(Axis::effective_kernel(2, usize::MAX), None);
    assert_eq!(plain.checked_output_len(usize::MAX, 1, 0), Some(usize::MAX));
    assert_eq!(plain.checked_output_len(usize::MAX, 0, 0), None);
    assert_eq!(plain.checked_output_len(usize::MAX, 1, 1), None);
    let padded = unsafe { Axis::new_unchecked(1, 1, usize::MAX) };
    assert_eq!(padded.checked_output_len(1, 1, 0), None);
    assert_eq!(padded.checked_transposed_len(0, 1, 1, 0), None);
    assert_eq!(padded.checked_transposed_len(0, 1, 0, 0), Some(0));
    assert_eq!(padded.checked_transposed_len(2, 1, 0, 0), Some(0));
    let expanded = unsafe { Axis::new_unchecked(usize::MAX, 1, usize::MAX) };
    assert_eq!(expanded.checked_transposed_len(2, 1, 0, 0), None);
}

#[test]
#[cfg(target_pointer_width = "64")]
fn coordinates_retain_pointer_width() {
    let wide = 1usize << 33;
    let axis = unsafe { Axis::new_unchecked(3, 2, 1) };
    assert_eq!(axis.source_of(wide, 2, usize::MAX), Some(3 * wide + 3));
    assert_eq!(axis.output_of(3 * wide + 3, 2, usize::MAX), Some(wide));
}
