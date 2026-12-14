//! Independent logical sparse maps; no tensor operations or Prepared* helpers.
use super::{
    DType,
    Op,
};
pub(super) struct Map {
    pub shape: Vec<usize>,
    pub rows: Vec<Vec<(usize, f64)>>,
    pub input: usize,
}
impl Map {
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.input);
        self.rows
            .iter()
            .map(|r| r.iter().map(|&(i, w)| x[i] * w).sum())
            .collect()
    }
    pub fn transpose(&self, g: &[f64]) -> Vec<f64> {
        assert_eq!(g.len(), self.rows.len());
        let mut out = vec![0.; self.input];
        for (r, &g) in self.rows.iter().zip(g) {
            for &(i, w) in r {
                out[i] += g * w;
            }
        }
        out
    }
    fn reversed(self, shape: Vec<usize>) -> Self {
        let mut rows = vec![Vec::new(); self.input];
        for (j, r) in self.rows.iter().enumerate() {
            for &(i, w) in r {
                rows[i].push((j, w));
            }
        }
        Self {
            shape,
            rows,
            input: self.rows.len(),
        }
    }
}
fn round(v: f64, dtype: DType) -> f64 {
    if dtype == DType::F32 { (v as f32) as f64 } else { v }
}
fn parts(at: usize, input: usize, output: usize, align: bool, dtype: DType) -> Vec<(usize, f64)> {
    let c = if align {
        if output > 1 {
            at as f64 * (input - 1) as f64 / (output - 1) as f64
        } else {
            0.
        }
    } else {
        ((at as f64 + 0.5) * input as f64 / output as f64 - 0.5).clamp(0., (input - 1) as f64)
    };
    let lo = c.floor() as usize;
    let hi = (lo + 1).min(input - 1);
    let t = round(c - lo as f64, dtype);
    if t == 0. {
        vec![(lo, 1.)]
    } else if t == 1. {
        vec![(hi, 1.)]
    } else {
        vec![(lo, round(1. - t, dtype)), (hi, t)]
    }
}
pub(super) fn map(op: Op, dtype: DType) -> Map {
    match op {
        Op::Unfold1 => {
            let mut rows = Vec::new();
            for tap in 0..3 {
                for window in 0..4 {
                    let source = window + tap - 1isize;
                    rows.push(if (0..4).contains(&source) {
                        vec![(source as usize, 1.)]
                    } else {
                        Vec::new()
                    });
                }
            }
            Map {
                shape: vec![1, 3, 4],
                rows,
                input: 4,
            }
        }
        Op::Fold1 => map(Op::Unfold1, dtype).reversed(vec![1, 1, 4]),
        Op::Unfold2 => {
            let mut rows = Vec::new();
            for ky in 0..2 {
                for kx in 0..2 {
                    for gy in 0..2 {
                        for gx in 0..3 {
                            let y = gy + ky - 1isize;
                            let x = gx + kx;
                            rows.push(if (0..2).contains(&y) && x < 3 {
                                vec![(y as usize * 3 + x, 1.)]
                            } else {
                                Vec::new()
                            });
                        }
                    }
                }
            }
            Map {
                shape: vec![1, 4, 6],
                rows,
                input: 6,
            }
        }
        Op::Fold2 => map(Op::Unfold2, dtype).reversed(vec![1, 1, 2, 3]),
        Op::Average => Map {
            shape: vec![1, 1, 1, 2],
            rows: vec![
                vec![(0, 0.25), (1, 0.25), (3, 0.25), (4, 0.25)],
                vec![(1, 0.25), (2, 0.25), (4, 0.25), (5, 0.25)],
            ],
            input: 6,
        },
        Op::Nearest => {
            let rows = (0..3)
                .flat_map(|y| (0..5).map(move |x| vec![(y * 2 / 3 * 3 + x * 3 / 5, 1.)]))
                .collect();
            Map {
                shape: vec![1, 1, 3, 5],
                rows,
                input: 6,
            }
        }
        Op::Bilinear(align) => {
            let mut rows = Vec::new();
            for y in 0..3 {
                for x in 0..5 {
                    let mut row = Vec::new();
                    for (iy, wy) in parts(y, 2, 3, align, dtype) {
                        for (ix, wx) in parts(x, 3, 5, align, dtype) {
                            row.push((iy * 3 + ix, wy * wx));
                        }
                    }
                    rows.push(row);
                }
            }
            Map {
                shape: vec![1, 1, 3, 5],
                rows,
                input: 6,
            }
        }
    }
}
