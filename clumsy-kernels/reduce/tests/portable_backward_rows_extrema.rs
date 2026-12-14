use clumsy_compute::memory::Global;
use clumsy_kernels_reduce::backward::extrema::{
    Args,
    map,
};

#[test]
fn extrema_mask_preserves_numeric_equality_strides_and_guards() {
    for (rows, cols) in [
        (0usize, 0usize),
        (0, 129),
        (1, 1),
        (1, 127),
        (17, 129),
        (33, 131),
        (19, 8161),
    ] {
        for layout in 0..4 {
            let (rs, cs) = match layout {
                0 => (cols, 1),
                1 => (2 * cols + 5, 2),
                2 => (1, rows + 3),
                _ => (0, 0),
            };
            let mut x = vec![99f32; 3 + rows.saturating_sub(1) * rs + cols.saturating_sub(1) * cs + 1];
            let mut y = vec![99f32; 2 + rows * 2];
            for r in 0..rows {
                y[2 + r * 2] = match r % 4 {
                    0 => 0.,
                    1 => 7.,
                    2 => f32::NAN,
                    _ => f32::INFINITY,
                };
                for c in 0..cols {
                    x[3 + r * rs + c * cs] = match r % 4 {
                        0 => {
                            if c % 2 == 0 {
                                0.
                            } else {
                                -0.
                            }
                        }
                        1 => {
                            if c < 3 {
                                7.
                            } else {
                                -1.
                            }
                        }
                        2 => {
                            if c == 0 {
                                f32::NAN
                            } else {
                                1.
                            }
                        }
                        _ => {
                            if c < 3 {
                                f32::INFINITY
                            } else {
                                -1.
                            }
                        }
                    };
                }
            }
            let n = rows * cols;
            let mut actual = vec![37f32; n + 4];
            // SAFETY: independent origins/strides cover every read; guarded
            // output is disjoint. Empty work never evaluates row division.
            unsafe {
                map(&Args {
                    source: Global::new(x.as_ptr().add(3)),
                    values: Global::new(y.as_ptr().add(2)),
                    output: Global::new_mut(actual.as_mut_ptr().add(2)),
                    rows: rows as u64,
                    cols: cols as u64,
                    source_row_stride: rs as u64,
                    source_col_stride: cs as u64,
                    value_row_stride: 2,
                });
            }
            assert_eq!(&actual[..2], &[37.; 2]);
            assert_eq!(&actual[n + 2..], &[37.; 2]);
            for r in 0..rows {
                for c in 0..cols {
                    let selected = u8::from(x[3 + r * rs + c * cs] == y[2 + r * 2]);
                    assert_eq!(
                        actual[2 + r * cols + c].to_bits(),
                        f32::from(selected).to_bits(),
                        "{rows}x{cols}/{layout}/{r}/{c}"
                    );
                }
            }
        }
    }
}
